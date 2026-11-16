#include "common.hpp"

#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/center_of_mass_jvp.hpp>
#include <articulus/algorithm/simd/center_of_mass_vjp.hpp>
#include <articulus/algorithm/simd/centroidal_derivatives.hpp>
#include <articulus/algorithm/simd/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/centroidal_vjp.hpp>
#include <articulus/algorithm/simd/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration_jvp.hpp>
#include <articulus/algorithm/simd/configuration_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/coriolis_vjp.hpp>
#include <articulus/algorithm/simd/energy_jvp.hpp>
#include <articulus/algorithm/simd/energy_vjp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/simd.hpp>

#include <random>
#include <type_traits>

// Batch algorithms over the library's native layout: the batch is the LAST axis of every array.
// State arrays are (dim, batch) C-contiguous, which is exactly the coordinate-major, robot-fastest
// storage of the SIMD workspace, so inputs are used in place and outputs are zero-copy views
// (matrices (n, n, batch), Jacobians (rows, cols, batch), motions (bodies, 6, batch), ...).

namespace articulus_py
{

    namespace
    {

        using articulus::ReferenceFrame;

        // SIMD external forces use the same component-major, robot-fastest layout as q, v, a and
        // tau: external_forces[(body * 6 + component) * batch + robot]. A C-contiguous NumPy
        // array with shape (body, 6, batch) is therefore passed to the kernels without a
        // transpose or an intermediate buffer.
        template <class T> const T* external_forces_data(const std::optional<In3<T>>& array)
        {
            return array ? array->data() : nullptr;
        }

        // A batch of robots evaluated together: the packed-SIMD workspace of one model.
        template <class T> struct PyBatch
        {
            static constexpr int width = articulus::simd::native_width_v<T>;
            PyModel<T>& handle;
            int batch_size;
            articulus::simd::Workspace<T, width> workspace;

            PyBatch(PyModel<T>& model, int batch, int threads) :
                handle(model), batch_size(batch), workspace(model.model, batch, threads)
            { }

            PyBatch(PyModel<T>& model, int batch, articulus::simd::ExternalThreadTeam team) :
                handle(model), batch_size(batch), workspace(model.model, batch, team)
            { }

            PyBatch(const PyBatch&) = delete;
            PyBatch& operator=(const PyBatch&) = delete;
            std::mutex mutex; // serializes concurrent use of this workspace (see run_native)
            std::uint64_t parameter_version { }; // counts the per-robot parameter changes
            std::size_t robots() const { return static_cast<std::size_t>(batch_size); }
            const articulus::Model<T>& model() const { return handle.model; }
            std::size_t nq() const { return static_cast<std::size_t>(handle.model.nq()); }
            std::size_t nv() const { return static_cast<std::size_t>(handle.model.nv()); }

            std::size_t bodies() const
            {
                return static_cast<std::size_t>(handle.model.num_bodies());
            }
        };

        // Body-local wrenches (num_bodies, 6, batch) in the batch layout, or null.
        template <class T>
        const T* wrench_data(const PyBatch<T>& b, const std::optional<In3<T>>& array)
        {
            require(!array
                    || (array->shape(0) == b.bodies() && array->shape(1) == 6
                        && array->shape(2) == b.robots()),
                "external forces must have shape (num_bodies, 6, batch)");
            return array ? array->data() : nullptr;
        }

        // A (dim, batch) input, used in place.
        template <class T>
        const T* input(const PyBatch<T>& b, const In2<T>& array, std::size_t dim, const char* name)
        {
            (void)b;
            (void)dim;
            (void)name;
            return array.data();
        }

        // (dim, batch) output owning its buffer.
        template <class T> struct VecOut
        {
            Owned<T> buffer;
            nb::object object;

            VecOut(const PyBatch<T>& b, std::size_t dim) : buffer(dim * b.robots())
            {
                object = make_matrix(buffer, dim, b.robots(), false);
            }

            T* data() { return buffer.data(); }
        };

        // (batch, dim) output owning its buffer, for articulus.torch.
        template <class T> struct RobotMajorOut
        {
            Owned<T> buffer;
            nb::object object;

            RobotMajorOut(const PyBatch<T>& b, std::size_t dim) : buffer(dim * b.robots())
            {
                object = make_matrix(buffer, b.robots(), dim, false);
            }

            T* data() { return buffer.data(); }
        };

        // A (6, nv, batch) Jacobian cotangent, in the column-major storage of the Jacobian
        // outputs below (entry (r, c) of robot k at (6 * c + r) * batch + k).
        template <class T>
        std::vector<T> jacobian_cotangent(
            const PyBatch<T>& b, const In3<T>& bar, const char* name, std::size_t rows = 6)
        {
            const std::size_t nv = b.nv(), robots = b.robots();
            require(bar.shape(0) == rows && bar.shape(1) == nv && bar.shape(2) == robots,
                std::string(name) + " must have shape (" + std::to_string(rows) + ", nv, batch)");
            std::vector<T> columns(rows * nv * robots);
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t c = 0; c < nv; ++c) {
                    std::copy_n(bar.data() + (r * nv + c) * robots, robots,
                        columns.data() + (rows * c + r) * robots);
                }
            }
            return columns;
        }

        // values[i * batch + robot] *= factor[robot], each robot's cotangent scale.
        template <class T>
        void scale_robots(T* values, std::size_t dim, std::size_t robots, const T* factor)
        {
            for (std::size_t i = 0; i < dim; ++i) {
                for (std::size_t robot = 0; robot < robots; ++robot) {
                    values[i * robots + robot] *= factor[robot];
                }
            }
        }

        // The two layouts of the constrained-dynamics bindings.
        template <bool RobotMajor> struct ConstraintLayout
        {
            static constexpr bool robot_major = RobotMajor;
            template <class T>
            using Out = std::conditional_t<RobotMajor, RobotMajorOut<T>, VecOut<T>>;
        };

        // (rows, cols, batch) output where entry (r, c) of robot k is at (rows * c + r) * batch + k
        // (Jacobians), or (row * cols + c) * batch + k when `row_major` (dense matrices).
        template <class T> struct MatOut
        {
            Owned<T> buffer;
            nb::object object;

            MatOut(const PyBatch<T>& b, std::size_t rows, std::size_t cols, bool row_major) :
                buffer(rows * cols * b.robots())
            {
                const auto batch = static_cast<std::int64_t>(b.robots());
                if (row_major) {
                    object = make_tensor(buffer, rows, cols, b.robots());
                } else {
                    object = make_strided3(buffer, rows, cols, b.robots(), batch,
                        static_cast<std::int64_t>(rows) * batch, 1);
                }
            }

            T* data() { return buffer.data(); }
        };

        template <class T> struct MotionOut
        {
            static_assert(
                sizeof(articulus::SpatialMotion<T>) == 6 * sizeof(T), "SpatialMotion layout");
            Owned<T> buffer;
            nb::object object;

            MotionOut(const PyBatch<T>& b, std::size_t count) : buffer(count * 6 * b.robots())
            {
                const auto batch = static_cast<std::int64_t>(b.robots());
                object = make_strided3(buffer, count, 6, b.robots(), 6 * batch, 1, 6);
            }

            articulus::SpatialMotion<T>* data()
            {
                return reinterpret_cast<articulus::SpatialMotion<T>*>(buffer.data());
            }
        };

        template <class T> struct Vec3Out
        {
            static_assert(sizeof(articulus::Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
            Owned<T> buffer;
            nb::object object;

            explicit Vec3Out(const PyBatch<T>& b) : buffer(3 * b.robots())
            {
                object = make_matrix(buffer, 3, b.robots(), /* column_major */ true);
            }

            articulus::Vec3<T>* data()
            {
                return reinterpret_cast<articulus::Vec3<T>*>(buffer.data());
            }
        };

        template <class T>
        nb::object poses_out(const PyBatch<T>& b, const std::vector<articulus::SE3<T>>& poses)
        {
            return pack_poses(b.bodies(), b.robots(), poses);
        }

        template <class T> void bind_batch_precision(nb::module_& sub, const char* suffix)
        {
            using B = PyBatch<T>;
            namespace simd = articulus::simd;
            const auto none = nb::none();
            const ReferenceFrame local = ReferenceFrame::Local;

            nb::class_<B>(sub, (std::string("BatchWorkspace") + suffix).c_str(),
                "A batch of robots of one model evaluated together with packed SIMD. Arrays have "
                "the "
                "batch as their LAST axis (q is (nq, batch), v and tau are (nv, batch)): the "
                "library's "
                "native layout, used in place and returned as views. The workspace also holds the "
                "cached state (poses, velocities, joint Jacobians) used by the cached-state "
                "functions.")
                .def(
                    "__init__",
                    [](B* self, PyModel<T>& model, int batch_size, int threads,
                        std::uintptr_t openmp_parallel) {
                        if (openmp_parallel == 0) {
                            new (self) B(model, batch_size, threads);
                        } else {
                            new (self) B(model, batch_size,
                                articulus::simd::ExternalThreadTeam {
                                    reinterpret_cast<articulus::simd::ExternalThreadTeam::Parallel>(
                                        openmp_parallel),
                                    threads });
                        }
                    },
                    "model"_a, "batch_size"_a, "threads"_a = 1, nb::kw_only(),
                    "openmp_parallel"_a = 0, nb::keep_alive<1, 2>(),
                    "threads: 1 = serial, N = that many threads, 0 = hardware concurrency. "
                    "openmp_parallel: the address of a GOMP_parallel to run on a team of `threads` "
                    "threads instead of starting any; articulus.torch uses it for PyTorch's.")
                .def_prop_ro(
                    "uses_external_team",
                    [](const B& self) { return self.workspace.uses_external_team(); },
                    "Whether the work runs on another runtime's threads.")
                .def_prop_ro("batch_size", [](const B& self) { return self.batch_size; })
                .def_prop_ro(
                    "simd_width", [](const B&) { return B::width; },
                    "Robots per SIMD pack for this precision.")
                .def_prop_ro(
                    "has_body_poses", [](const B& self) { return self.workspace.has_body_poses(); })
                .def_prop_ro("has_body_velocities",
                    [](const B& self) { return self.workspace.has_body_velocities(); })
                .def_prop_ro("has_body_accelerations",
                    [](const B& self) { return self.workspace.has_body_accelerations(); })
                .def_prop_ro(
                    "has_jacobians", [](const B& self) { return self.workspace.has_jacobians(); },
                    "Whether the joint Jacobian cache (compute_jacobians) is valid.")
                .def_prop_ro(
                    "has_jacobian_rates",
                    [](const B& self) { return self.workspace.has_jacobian_rates(); },
                    "Whether the cache of joint-column time derivatives is valid.")
                .def_prop_ro(
                    "parameter_version", [](const B& self) { return self.parameter_version; },
                    "Changes whenever the per-robot parameters change.")
                .def_prop_ro(
                    "parameter_override_bytes",
                    [](const B& self) { return self.workspace.parameter_override_bytes(); },
                    "Bytes held by the per-robot parameters (zero until the first upload).")
                .def(
                    "uses_model",
                    [](const B& self, const PyModel<T>& model) { return &self.handle == &model; },
                    "model"_a, "Whether this workspace was built for this model object.")
                .def(
                    "upload_inertias",
                    [](B& b, const In2<T>& mass, const In3<T>& com, const In4<T>& inertia_com,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<articulus::SpatialInertia<T>> inertias
                            = inertias_from_arrays(mass, com, inertia_com, b.bodies(), count);
                        run_native(b.mutex, release_gil, [&] {
                            if (robots) {
                                b.workspace.upload_inertias(*robots, inertias);
                            } else {
                                b.workspace.upload_inertias(inertias);
                            }
                            ++b.parameter_version;
                        });
                    },
                    "mass"_a, "com"_a, "inertia_com"_a, nb::kw_only(), "robots"_a = none,
                    "release_gil"_a = true,
                    "Give each robot its own body inertias: mass is (num_bodies, batch), com "
                    "(num_bodies, 3, batch) and inertia_com, about the center of mass, "
                    "(num_bodies, "
                    "3, 3, batch). With `robots`, batch is len(robots) and the other robots keep "
                    "their values. The model does not change.")
                .def(
                    "upload_gravity",
                    [](B& b, const In2<T>& gravity, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<articulus::Vec3<T>> vectors
                            = gravity_from_array(gravity, robots ? robots->size() : b.robots());
                        run_native(b.mutex, release_gil, [&] {
                            if (robots) {
                                b.workspace.upload_gravity(*robots, vectors);
                            } else {
                                b.workspace.upload_gravity(vectors);
                            }
                            ++b.parameter_version;
                        });
                    },
                    "gravity"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own gravity: gravity is (3, batch). With `robots`, batch "
                    "is len(robots) and the other robots keep their values.")
                .def(
                    "upload_armature",
                    [](B& b, const In2<T>& armature, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<T> values = joint_values_from_array(
                            armature, b.nv(), robots ? robots->size() : b.robots(), "armature");
                        run_native(b.mutex, release_gil, [&] {
                            if (robots) {
                                b.workspace.upload_armature(*robots, values);
                            } else {
                                b.workspace.upload_armature(values);
                            }
                            ++b.parameter_version;
                        });
                    },
                    "armature"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own armature, (nv, batch). With `robots`, batch is "
                    "len(robots) and the other robots keep their values.")
                .def(
                    "upload_damping",
                    [](B& b, const In2<T>& damping, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<T> values = joint_values_from_array(
                            damping, b.nv(), robots ? robots->size() : b.robots(), "damping");
                        run_native(b.mutex, release_gil, [&] {
                            if (robots) {
                                b.workspace.upload_damping(*robots, values);
                            } else {
                                b.workspace.upload_damping(values);
                            }
                            ++b.parameter_version;
                        });
                    },
                    "damping"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own damping, (nv, batch). With `robots`, batch is "
                    "len(robots) and the other robots keep their values.")
                .def(
                    "upload_friction",
                    [](B& b, const In2<T>& friction, const In2<T>& velocity_scale,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<T> values
                            = joint_values_from_array(friction, b.nv(), count, "friction");
                        const std::vector<T> scales = joint_values_from_array(
                            velocity_scale, b.nv(), count, "velocity_scale");
                        run_native(b.mutex, release_gil, [&] {
                            if (robots) {
                                b.workspace.upload_friction(*robots, values, scales);
                            } else {
                                b.workspace.upload_friction(values, scales);
                            }
                            ++b.parameter_version;
                        });
                    },
                    "friction"_a, "velocity_scale"_a, nb::kw_only(), "robots"_a = none,
                    "release_gil"_a = true,
                    "Give each robot its own joint friction and velocity scale, both (nv, batch). "
                    "With `robots`, batch is len(robots) and the other robots keep their values.")
                .def(
                    "clear_parameter_overrides",
                    [](B& b, bool release_gil) {
                        run_native(b.mutex, release_gil, [&] {
                            b.workspace.clear_parameter_overrides();
                            ++b.parameter_version;
                        });
                    },
                    nb::kw_only(), "release_gil"_a = true,
                    "Back to the model's inertias and gravity for all robots; frees the uploads.");

            // ---- kinematics ----------------------------------------------------------------
            sub.def(
                "forward_kinematics",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    std::vector<articulus::SE3<T>> poses(b.bodies() * b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::forward_kinematics(b.model(), b.workspace, pq, poses.data());
                    });
                    return poses_out(b, poses);
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "World poses, shape (num_bodies, 4, 4, batch); also caches the poses in the "
                "workspace.");
            sub.def(
                "forward_velocities",
                [](B& b, const In2<T>& q, const In2<T>& v, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MotionOut<T> out(b, b.bodies());
                    run_native(b.mutex, release_gil, [&] {
                        simd::forward_velocities(
                            b.model(), b.workspace, pq, pv, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Body spatial velocities, shape (num_bodies, 6, batch); caches poses and "
                "velocities.");
            sub.def(
                "forward_accelerations",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    MotionOut<T> out(b, b.bodies());
                    run_native(b.mutex, release_gil, [&] {
                        simd::forward_accelerations(
                            b.model(), b.workspace, pq, pv, pa, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Body spatial accelerations, shape (num_bodies, 6, batch).");

            // ---- Jacobians: from q, and from the cached state ------------------------------
            sub.def(
                "compute_jacobians",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    run_native(b.mutex, release_gil,
                        [&] { simd::compute_jacobians(b.model(), b.workspace, pq); });
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "Compute the poses and cache the world-frame columns of every joint in the "
                "workspace.");
            sub.def(
                "compute_jacobians",
                [](B& b, bool release_gil) {
                    run_native(b.mutex, release_gil,
                        [&] { simd::compute_jacobians(b.model(), b.workspace); });
                },
                "workspace"_a, nb::kw_only(), "release_gil"_a = true,
                "Cache the joint columns from the poses already in the workspace "
                "(forward_kinematics).");
            sub.def(
                "body_jacobian",
                [](B& b, const In2<T>& q, int body, ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian(
                            b.model(), b.workspace, pq, body, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Body Jacobians, shape (6, nv, batch): computes only the body's support path.");
            sub.def(
                "body_jacobian",
                [](B& b, int body, ReferenceFrame reference, bool release_gil) {
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian(b.model(), b.workspace, body, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Body Jacobians from the cached state: needs the poses (forward_kinematics) and "
                "uses the "
                "joint cache when compute_jacobians was called.");
            sub.def(
                "frame_jacobian",
                [](B& b, const In2<T>& q, int frame, ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian(
                            b.model(), b.workspace, pq, frame, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true, "Frame Jacobians, shape (6, nv, batch).");
            sub.def(
                "frame_jacobian",
                [](B& b, int frame, ReferenceFrame reference, bool release_gil) {
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian(b.model(), b.workspace, frame, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true, "Frame Jacobians from the cached state.");
            sub.def(
                "center_of_mass_jacobian",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> out(b, 3, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jacobian(b.model(), b.workspace, pq, out.data());
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "Center-of-mass Jacobians, shape (3, nv, batch).");
            sub.def(
                "center_of_mass_jacobian",
                [](B& b, bool release_gil) {
                    MatOut<T> out(b, 3, b.nv(), false);
                    run_native(b.mutex, release_gil,
                        [&] { simd::center_of_mass_jacobian(b.model(), b.workspace, out.data()); });
                    return out.object;
                },
                "workspace"_a, nb::kw_only(), "release_gil"_a = true,
                "Center-of-mass Jacobians from the cached state (needs the poses).");

            // ---- Jacobian time derivatives: from (q, v), and from the cached state ---------
            sub.def(
                "compute_jacobians_time_derivative",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    run_native(b.mutex, release_gil, [&] {
                        simd::compute_jacobians_time_derivative(b.model(), b.workspace, pq, pv);
                    });
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true,
                "Compute the poses and velocities, then cache every joint column and its time "
                "derivative.");
            sub.def(
                "compute_jacobians_time_derivative",
                [](B& b, bool release_gil) {
                    run_native(b.mutex, release_gil,
                        [&] { simd::compute_jacobians_time_derivative(b.model(), b.workspace); });
                },
                "workspace"_a, nb::kw_only(), "release_gil"_a = true,
                "The same from the poses and velocities already in the workspace.");
            sub.def(
                "body_jacobian_time_derivative",
                [](B& b, const In2<T>& q, const In2<T>& v, int body, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_time_derivative(
                            b.model(), b.workspace, pq, pv, body, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Time derivative of the body Jacobians, shape (6, nv, batch).");
            sub.def(
                "body_jacobian_time_derivative",
                [](B& b, int body, ReferenceFrame reference, bool release_gil) {
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_time_derivative(
                            b.model(), b.workspace, body, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "From the cached state: needs poses and velocities; uses the joint-rate cache when "
                "compute_jacobians_time_derivative was called.");
            sub.def(
                "frame_jacobian_time_derivative",
                [](B& b, const In2<T>& q, const In2<T>& v, int frame, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_time_derivative(
                            b.model(), b.workspace, pq, pv, frame, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Time derivative of the frame Jacobians, shape (6, nv, batch).");
            sub.def(
                "frame_jacobian_time_derivative",
                [](B& b, int frame, ReferenceFrame reference, bool release_gil) {
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_time_derivative(
                            b.model(), b.workspace, frame, out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "From the cached state (see body_jacobian_time_derivative).");
            sub.def(
                "center_of_mass_jacobian_time_derivative",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MatOut<T> out(b, 3, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jacobian_time_derivative(
                            b.model(), b.workspace, pq, pv, out.data());
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true,
                "Time derivative of the center-of-mass Jacobians, shape (3, nv, batch).");
            sub.def(
                "center_of_mass_jacobian_time_derivative",
                [](B& b, bool release_gil) {
                    MatOut<T> out(b, 3, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jacobian_time_derivative(
                            b.model(), b.workspace, out.data());
                    });
                    return out.object;
                },
                "workspace"_a, nb::kw_only(), "release_gil"_a = true,
                "From the cached state (needs poses and velocities).");

            // ---- center of mass ------------------------------------------------------------
            sub.def(
                "center_of_mass",
                [](B& b, const In2<T>& q, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& a, bool release_gil) -> nb::object {
                    require(!a || v, "center_of_mass needs v when a is given");
                    const T* pq = input(b, q, b.nq(), "q");
                    Vec3Out<T> com(b), vcom(b), acom(b);
                    if (!v) {
                        run_native(b.mutex, release_gil,
                            [&] { simd::center_of_mass(b.model(), b.workspace, pq, com.data()); });
                        return com.object;
                    }
                    const T* pv = input(b, *v, b.nv(), "v");
                    if (!a) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::center_of_mass(
                                b.model(), b.workspace, pq, pv, com.data(), vcom.data());
                        });
                        return nb::make_tuple(com.object, vcom.object);
                    }
                    const T* pa = input(b, *a, b.nv(), "a");
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass(b.model(), b.workspace, pq, pv, pa, com.data(),
                            vcom.data(), acom.data());
                    });
                    return nb::make_tuple(com.object, vcom.object, acom.object);
                },
                "workspace"_a, "q"_a, "v"_a = none, "a"_a = none, nb::kw_only(),
                "release_gil"_a = true,
                "Center of mass, shape (3, batch): com, (com, velocity) or (com, velocity, "
                "classical "
                "acceleration).");

            // The robot-major (batch, dim) algorithms articulus.torch runs on tensor memory.
            // ---- frame kinematics: (frames, entries, batch) -------------------------------
            sub.def(
                "frame_kinematics",
                [](B& b, const In2<T>& q, const std::vector<int>& frames,
                    const std::optional<In2<T>>& v, const std::optional<In2<T>>& a,
                    ReferenceFrame reference, bool release_gil) {
                    require(!a || v, "frame_kinematics needs v when a is given");
                    const std::size_t count = frames.size();
                    Owned<T> pose(count * 12 * b.robots()), velocity(count * 6 * b.robots()),
                        acceleration(count * 6 * b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_kinematics(b.model(), b.workspace, q.data(),
                            v ? v->data() : nullptr, a ? a->data() : nullptr, frames.data(),
                            static_cast<int>(count), pose.data(), v ? velocity.data() : nullptr,
                            a ? acceleration.data() : nullptr, reference);
                    });
                    return nb::make_tuple(make_tensor(pose, count, 12, b.robots()),
                        v ? make_tensor(velocity, count, 6, b.robots()) : nb::none(),
                        a ? make_tensor(acceleration, count, 6, b.robots()) : nb::none());
                },
                "workspace"_a, "q"_a, "frames"_a, "v"_a = none, "a"_a = none, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true,
                "World poses and velocities and accelerations of some frames in `reference` "
                "(local by default): (pose, velocity, acceleration). pose is (frames, 12, batch), "
                "the rotation row-major and then the translation; the others are (frames, 6, "
                "batch), angular first, or None without v or a. Accelerations exclude gravity.");
            sub.def(
                "frame_kinematics_jvp",
                [](B& b, const In2<T>& q, const std::vector<int>& frames, const In2<T>& dq,
                    const std::optional<In2<T>>& v, const std::optional<In2<T>>& dv,
                    const std::optional<In2<T>>& a, const std::optional<In2<T>>& da,
                    bool release_gil) {
                    require(!dv || v, "frame_kinematics_jvp needs v when dv is given");
                    require(!a || (v && dv), "frame_kinematics_jvp needs v and dv when a is given");
                    const std::size_t count = frames.size();
                    Owned<T> pose(count * 6 * b.robots()), velocity(count * 6 * b.robots()),
                        acceleration(count * 6 * b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_kinematics_jvp(b.model(), b.workspace, q.data(),
                            v ? v->data() : nullptr, a ? a->data() : nullptr, dq.data(),
                            dv ? dv->data() : nullptr, da ? da->data() : nullptr, frames.data(),
                            static_cast<int>(count), pose.data(), dv ? velocity.data() : nullptr,
                            a ? acceleration.data() : nullptr);
                    });
                    return nb::make_tuple(make_tensor(pose, count, 6, b.robots()),
                        dv ? make_tensor(velocity, count, 6, b.robots()) : nb::none(),
                        a ? make_tensor(acceleration, count, 6, b.robots()) : nb::none());
                },
                "workspace"_a, "q"_a, "frames"_a, "dq"_a, "v"_a = none, "dv"_a = none, "a"_a = none,
                "da"_a = none, nb::kw_only(), "release_gil"_a = true,
                "Analytical tangents of frame_kinematics, each (frames, 6, batch) or None. A "
                "pose's "
                "tangent is the frame's local twist.");
            sub.def(
                "frame_kinematics_vjp",
                [](B& b, const In2<T>& q, const std::vector<int>& frames,
                    const std::optional<In3<T>>& pose_bar,
                    const std::optional<In3<T>>& velocity_bar,
                    const std::optional<In3<T>>& acceleration_bar, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& a, bool release_gil) {
                    require(!velocity_bar || v, "frame_kinematics_vjp needs v with velocity_bar");
                    require(!acceleration_bar || (v && a),
                        "frame_kinematics_vjp needs v and a with acceleration_bar");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_kinematics_vjp(b.model(), b.workspace, q.data(),
                            v ? v->data() : nullptr, a ? a->data() : nullptr, frames.data(),
                            static_cast<int>(frames.size()), pose_bar ? pose_bar->data() : nullptr,
                            velocity_bar ? velocity_bar->data() : nullptr,
                            acceleration_bar ? acceleration_bar->data() : nullptr, q_bar.data(),
                            v_bar.data(), a_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "q"_a, "frames"_a, "pose_bar"_a = none, "velocity_bar"_a = none,
                "acceleration_bar"_a = none, "v"_a = none, "a"_a = none, nb::kw_only(),
                "release_gil"_a = true,
                "Analytical cotangents of frame_kinematics, each given bar (frames, 6, batch): "
                "(q_bar, v_bar, a_bar), each (nv, batch).");
            sub.def(
                "frame_jacobian_vjp",
                [](B& b, const In2<T>& q, int frame, const In3<T>& jacobian_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const std::vector<T> columns
                        = jacobian_cotangent(b, jacobian_bar, "jacobian_bar");
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_vjp(
                            b.model(), b.workspace, pq, frame, columns.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "frame"_a, "jacobian_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "The q cotangent (nv, batch) of a frame's local Jacobian, for a cotangent "
                "(6, nv, batch) on it, without any second-order tensor.");
            sub.def(
                "body_jacobian_vjp",
                [](B& b, const In2<T>& q, int body, const In3<T>& jacobian_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const std::vector<T> columns
                        = jacobian_cotangent(b, jacobian_bar, "jacobian_bar");
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_vjp(
                            b.model(), b.workspace, pq, body, columns.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "body"_a, "jacobian_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "The q cotangent (nv, batch) of a body's local Jacobian, for a cotangent "
                "(6, nv, batch) on it, without any second-order tensor.");
            sub.def(
                "frame_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, int frame, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    MatOut<T> J(b, 6, b.nv(), false), dJ(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_jvp(
                            b.model(), b.workspace, pq, pdq, frame, J.data(), dJ.data());
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "frame"_a, nb::kw_only(), "release_gil"_a = true,
                "A frame's local Jacobians and their tangents along dq, each (6, nv, batch).");
            sub.def(
                "body_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, int body, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    MatOut<T> J(b, 6, b.nv(), false), dJ(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_jvp(
                            b.model(), b.workspace, pq, pdq, body, J.data(), dJ.data());
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "body"_a, nb::kw_only(), "release_gil"_a = true,
                "A body's local Jacobians and their tangents along dq, each (6, nv, batch).");
            sub.def(
                "center_of_mass_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    Vec3Out<T> com(b), dcom(b);
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass(
                            b.model(), b.workspace, pq, pdq, com.data(), dcom.data());
                    });
                    return nb::make_tuple(com.object, dcom.object);
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "release_gil"_a = true,
                "(com, dcom), each (3, batch): the centers of mass and their tangents J_com dq.");
            sub.def(
                "center_of_mass_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    MatOut<T> J(b, 3, b.nv(), false), dJ(b, 3, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jacobian_jvp(
                            b.model(), b.workspace, pq, pdq, J.data(), dJ.data());
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "release_gil"_a = true,
                "Center-of-mass Jacobians and their tangents along dq, each (3, nv, batch).");
            sub.def(
                "center_of_mass_jacobian_vjp",
                [](B& b, const In2<T>& q, const In3<T>& jacobian_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const std::vector<T> columns
                        = jacobian_cotangent(b, jacobian_bar, "jacobian_bar", 3);
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jacobian_vjp(
                            b.model(), b.workspace, pq, columns.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "jacobian_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "The q cotangent (nv, batch) of the center-of-mass Jacobian, for a cotangent "
                "(3, nv, batch) on it, without any second-order tensor.");
            sub.def(
                "center_of_mass_vjp",
                [](B& b, const In2<T>& q, const In2<T>& com_bar, bool release_gil) {
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_vjp(
                            b.model(), b.workspace, q.data(), com_bar.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "com_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "J_com(q)^T com_bar for a (3, batch) cotangent, without assembling the Jacobian.");
            sub.def(
                "_frame_kinematics_robot_major",
                [](B& b, const In2<T>& q, const std::vector<int>& frames,
                    const std::optional<In2<T>>& v, const std::optional<In2<T>>& a,
                    ReferenceFrame reference, bool release_gil) {
                    const std::size_t count = frames.size();
                    RobotMajorOut<T> pose(b, count * 12), velocity(b, count * 6),
                        acceleration(b, count * 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::frame_kinematics(b.model(), b.workspace, q.data(),
                            v ? v->data() : nullptr, a ? a->data() : nullptr, frames.data(),
                            static_cast<int>(count), pose.data(), v ? velocity.data() : nullptr,
                            a ? acceleration.data() : nullptr, reference);
                    });
                    return nb::make_tuple(pose.object, v ? velocity.object : nb::none(),
                        a ? acceleration.object : nb::none());
                },
                "workspace"_a, "q"_a, "frames"_a, "v"_a = none, "a"_a = none, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true);
            sub.def(
                "_frame_kinematics_jvp_robot_major",
                [](B& b, const In2<T>& q, const std::vector<int>& frames, const In2<T>& dq,
                    const std::optional<In2<T>>& v, const std::optional<In2<T>>& dv,
                    const std::optional<In2<T>>& a, const std::optional<In2<T>>& da,
                    bool release_gil) {
                    const std::size_t count = frames.size();
                    RobotMajorOut<T> pose(b, count * 6), velocity(b, count * 6),
                        acceleration(b, count * 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::frame_kinematics_jvp(b.model(), b.workspace, q.data(),
                            v ? v->data() : nullptr, a ? a->data() : nullptr, dq.data(),
                            dv ? dv->data() : nullptr, da ? da->data() : nullptr, frames.data(),
                            static_cast<int>(count), pose.data(), dv ? velocity.data() : nullptr,
                            a ? acceleration.data() : nullptr);
                    });
                    return nb::make_tuple(pose.object, dv ? velocity.object : nb::none(),
                        a ? acceleration.object : nb::none());
                },
                "workspace"_a, "q"_a, "frames"_a, "dq"_a, "v"_a = none, "dv"_a = none, "a"_a = none,
                "da"_a = none, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_frame_kinematics_vjp_robot_major",
                [](B& b, const In2<T>& q, const std::vector<int>& frames,
                    const std::optional<In2<T>>& pose_bar,
                    const std::optional<In2<T>>& velocity_bar,
                    const std::optional<In2<T>>& acceleration_bar, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& a, bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::frame_kinematics_vjp(b.model(), b.workspace, q.data(),
                            v ? v->data() : nullptr, a ? a->data() : nullptr, frames.data(),
                            static_cast<int>(frames.size()), pose_bar ? pose_bar->data() : nullptr,
                            velocity_bar ? velocity_bar->data() : nullptr,
                            acceleration_bar ? acceleration_bar->data() : nullptr, q_bar.data(),
                            v_bar.data(), a_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "q"_a, "frames"_a, "pose_bar"_a = none, "velocity_bar"_a = none,
                "acceleration_bar"_a = none, "v"_a = none, "a"_a = none, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_frame_jacobian_robot_major",
                [](B& b, const In2<T>& q, int frame, const std::optional<In2<T>>& dq, bool jacobian,
                    bool release_gil) {
                    RobotMajorOut<T> J(b, b.nv() * 6), dJ(b, b.nv() * 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::frame_jacobian_jvp(b.model(), b.workspace, q.data(),
                            dq ? dq->data() : nullptr, frame, jacobian ? J.data() : nullptr,
                            dq ? dJ.data() : nullptr);
                    });
                    return nb::make_tuple(
                        jacobian ? J.object : nb::none(), dq ? dJ.object : nb::none());
                },
                "workspace"_a, "q"_a, "frame"_a, "dq"_a = none, nb::kw_only(), "jacobian"_a = true,
                "release_gil"_a = true);
            sub.def(
                "_frame_jacobian_vjp_robot_major",
                [](B& b, const In2<T>& q, int frame, const In2<T>& jacobian_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::frame_jacobian_vjp(b.model(), b.workspace, q.data(),
                            frame, jacobian_bar.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "frame"_a, "jacobian_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_body_jacobian_robot_major",
                [](B& b, const In2<T>& q, int body, const std::optional<In2<T>>& dq, bool jacobian,
                    bool release_gil) {
                    RobotMajorOut<T> J(b, b.nv() * 6), dJ(b, b.nv() * 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::body_jacobian_jvp(b.model(), b.workspace, q.data(),
                            dq ? dq->data() : nullptr, body, jacobian ? J.data() : nullptr,
                            dq ? dJ.data() : nullptr);
                    });
                    return nb::make_tuple(
                        jacobian ? J.object : nb::none(), dq ? dJ.object : nb::none());
                },
                "workspace"_a, "q"_a, "body"_a, "dq"_a = none, nb::kw_only(), "jacobian"_a = true,
                "release_gil"_a = true);
            sub.def(
                "_body_jacobian_vjp_robot_major",
                [](B& b, const In2<T>& q, int body, const In2<T>& jacobian_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::body_jacobian_vjp(b.model(), b.workspace, q.data(), body,
                            jacobian_bar.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "body"_a, "jacobian_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_center_of_mass_jacobian_robot_major",
                [](B& b, const In2<T>& q, const std::optional<In2<T>>& dq, bool jacobian,
                    bool release_gil) {
                    RobotMajorOut<T> J(b, b.nv() * 3), dJ(b, b.nv() * 3);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::center_of_mass_jacobian_jvp(b.model(), b.workspace,
                            q.data(), dq ? dq->data() : nullptr, jacobian ? J.data() : nullptr,
                            dq ? dJ.data() : nullptr);
                    });
                    return nb::make_tuple(
                        jacobian ? J.object : nb::none(), dq ? dJ.object : nb::none());
                },
                "workspace"_a, "q"_a, "dq"_a = none, nb::kw_only(), "jacobian"_a = true,
                "release_gil"_a = true);
            sub.def(
                "_center_of_mass_jacobian_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& jacobian_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::center_of_mass_jacobian_vjp(
                            b.model(), b.workspace, q.data(), jacobian_bar.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "jacobian_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_center_of_mass_robot_major",
                [](B& b, const In2<T>& q, const std::optional<In2<T>>& dq, bool release_gil) {
                    RobotMajorOut<T> com(b, 3), tangent(b, 3);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::center_of_mass(b.model(), b.workspace, q.data(),
                            dq ? dq->data() : nullptr, com.data(), dq ? tangent.data() : nullptr);
                    });
                    return nb::make_tuple(com.object, dq ? tangent.object : nb::none());
                },
                "workspace"_a, "q"_a, "dq"_a = none, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_center_of_mass_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& com_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::center_of_mass_vjp(
                            b.model(), b.workspace, q.data(), com_bar.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "com_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "nonlinear_effects",
                [](B& b, const In2<T>& q, const In2<T>& v,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    VecOut<T> y_out(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::nonlinear_effects(b.model(), b.workspace, pq, p_v,
                                external_forces_data(external_forces), forces..., y_out.data());
                        });
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "articulus::nonlinear_effects for every robot: RNEA at a=0.");
            sub.def(
                "_nonlinear_effects_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::nonlinear_effects(
                            b.model(), b.workspace, q.data(), v.data(), y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "nonlinear_effects_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dv = input(b, dv, b.nv(), "dv");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> dy_out(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::nonlinear_effects_jvp(b.model(), b.workspace, pq, p_v, p_dq, p_dv,
                                external_forces_data(external_forces), forces..., y_out.data(),
                                dy_out.data());
                        });
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "contact_force_tangents"_a = none, "release_gil"_a = true,
                "h and its tangent along (delta q,delta v).");
            sub.def(
                "_nonlinear_effects_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::nonlinear_effects_jvp(b.model(), b.workspace, q.data(),
                            v.data(), dq.data(), dv.data(), y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "nonlinear_effects_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& y_bar,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_y_bar = input(b, y_bar, b.nv(), "y_bar");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> v_bar_out(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    std::optional<VecOut<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(
                            b, static_cast<std::size_t>(contact.set->force_dimension()));
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::nonlinear_effects_vjp(b.model(), b.workspace, pq, p_v, p_y_bar,
                                external_forces_data(external_forces), forces..., y_out.data(),
                                q_bar_out.data(), v_bar_out.data());
                        });
                    });
                    return contact
                        ? nb::make_tuple(
                              y_out.object, q_bar_out.object, v_bar_out.object, lambda_bar->object)
                        : nb::make_tuple(y_out.object, q_bar_out.object, v_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "y_bar"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "h and the cotangents of bar y in (q,v).");
            sub.def(
                "_nonlinear_effects_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& y_bar, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> v_bar_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::nonlinear_effects_vjp(b.model(), b.workspace, q.data(),
                            v.data(), y_bar.data(), y_out.data(), q_bar_out.data(),
                            v_bar_out.data());
                    });
                    return nb::make_tuple(y_out.object, q_bar_out.object, v_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "y_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "coriolis_matvec",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    VecOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matvec(b.model(), b.workspace, pq, p_v, p_x, y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "release_gil"_a = true,
                "y=C(q,v)x without forming C.");
            sub.def(
                "_coriolis_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_matvec(
                            b.model(), b.workspace, q.data(), v.data(), x.data(), y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "coriolis_transpose_matvec",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    VecOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_transpose_matvec(
                            b.model(), b.workspace, pq, p_v, p_x, y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "release_gil"_a = true,
                "y=C(q,v)^{T}x without forming C.");
            sub.def(
                "_coriolis_transpose_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_transpose_matvec(
                            b.model(), b.workspace, q.data(), v.data(), x.data(), y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "coriolis_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dv = input(b, dv, b.nv(), "dv");
                    const T* p_dx = input(b, dx, b.nv(), "dx");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matvec_jvp(b.model(), b.workspace, pq, p_v, p_x, p_dq, p_dv,
                            p_dx, y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "release_gil"_a = true, "y=Cx and its tangent along (delta q,delta v,delta x).");
            sub.def(
                "_coriolis_matvec_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_matvec_jvp(b.model(), b.workspace, q.data(),
                            v.data(), x.data(), dq.data(), dv.data(), dx.data(), y_out.data(),
                            dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "coriolis_transpose_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dv = input(b, dv, b.nv(), "dv");
                    const T* p_dx = input(b, dx, b.nv(), "dx");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_transpose_matvec_jvp(b.model(), b.workspace, pq, p_v, p_x,
                            p_dq, p_dv, p_dx, y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "release_gil"_a = true,
                "y=C^{T}x and its tangent along (delta q,delta v,delta x).");
            sub.def(
                "_coriolis_transpose_matvec_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_transpose_matvec_jvp(b.model(), b.workspace,
                            q.data(), v.data(), x.data(), dq.data(), dv.data(), dx.data(),
                            y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "coriolis_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& y_bar,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_y_bar = input(b, y_bar, b.nv(), "y_bar");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> v_bar_out(b, b.nv());
                    VecOut<T> x_bar_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matvec_vjp(b.model(), b.workspace, pq, p_v, p_x, p_y_bar,
                            y_out.data(), q_bar_out.data(), v_bar_out.data(), x_bar_out.data());
                    });
                    return nb::make_tuple(
                        y_out.object, q_bar_out.object, v_bar_out.object, x_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "y=Cx and the cotangents of bar y in (q,v,x); bar x=C^{T}bar y.");
            sub.def(
                "_coriolis_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& y_bar,
                    bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> v_bar_out(b, b.nv());
                    RobotMajorOut<T> x_bar_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_matvec_vjp(b.model(), b.workspace, q.data(),
                            v.data(), x.data(), y_bar.data(), y_out.data(), q_bar_out.data(),
                            v_bar_out.data(), x_bar_out.data());
                    });
                    return nb::make_tuple(
                        y_out.object, q_bar_out.object, v_bar_out.object, x_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "coriolis_transpose_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& y_bar,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_y_bar = input(b, y_bar, b.nv(), "y_bar");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> v_bar_out(b, b.nv());
                    VecOut<T> x_bar_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_transpose_matvec_vjp(b.model(), b.workspace, pq, p_v, p_x,
                            p_y_bar, y_out.data(), q_bar_out.data(), v_bar_out.data(),
                            x_bar_out.data());
                    });
                    return nb::make_tuple(
                        y_out.object, q_bar_out.object, v_bar_out.object, x_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "y=C^{T}x and the cotangents of bar y: since bar ycdot C^{T}x=xcdot "
                "Cbar y this is coriolis_matvec_vjp with the two swapped, and bar "
                "x=Cbar y.");
            sub.def(
                "_coriolis_transpose_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& y_bar,
                    bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> v_bar_out(b, b.nv());
                    RobotMajorOut<T> x_bar_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_transpose_matvec_vjp(b.model(), b.workspace,
                            q.data(), v.data(), x.data(), y_bar.data(), y_out.data(),
                            q_bar_out.data(), v_bar_out.data(), x_bar_out.data());
                    });
                    return nb::make_tuple(
                        y_out.object, q_bar_out.object, v_bar_out.object, x_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "centroidal_momentum",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    VecOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum(b.model(), b.workspace, pq, p_v, h_out.data());
                    });
                    return h_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true,
                "The centroidal momentum h=A_G(q)v, 6 values, angular first.");
            sub.def(
                "_centroidal_momentum_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    RobotMajorOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_momentum(
                            b.model(), b.workspace, q.data(), v.data(), h_out.data());
                    });
                    return h_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_matvec",
                [](B& b, const In2<T>& q, const In2<T>& x, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_x = input(b, x, b.nv(), "x");
                    VecOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_matvec(b.model(), b.workspace, pq, p_x, h_out.data());
                    });
                    return h_out.object;
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "release_gil"_a = true,
                "h=A_G(q)x without forming A_G: the momentum of x.");
            sub.def(
                "_centroidal_map_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& x, bool release_gil) {
                    RobotMajorOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_matvec(
                            b.model(), b.workspace, q.data(), x.data(), h_out.data());
                    });
                    return h_out.object;
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_transpose_matvec",
                [](B& b, const In2<T>& q, const In2<T>& f, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_f = input(b, f, 6, "f");
                    VecOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_transpose_matvec(
                            b.model(), b.workspace, pq, p_f, y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "f"_a, nb::kw_only(), "release_gil"_a = true,
                "y=A_G(q)^{T}f for a 6-value f, without forming A_G.");
            sub.def(
                "_centroidal_map_transpose_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& f, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_transpose_matvec(
                            b.model(), b.workspace, q.data(), f.data(), y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "f"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_momentum_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dv = input(b, dv, b.nv(), "dv");
                    VecOut<T> h_out(b, 6);
                    VecOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum_jvp(b.model(), b.workspace, pq, p_v, p_dq, p_dv,
                            h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true,
                "h=A_Gv and its tangent along (delta q,delta v), closed form.");
            sub.def(
                "_centroidal_momentum_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    RobotMajorOut<T> h_out(b, 6);
                    RobotMajorOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_momentum_jvp(b.model(), b.workspace, q.data(),
                            v.data(), dq.data(), dv.data(), h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& dq, const In2<T>& dx,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dx = input(b, dx, b.nv(), "dx");
                    VecOut<T> h_out(b, 6);
                    VecOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_matvec_jvp(b.model(), b.workspace, pq, p_x, p_dq, p_dx,
                            h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "release_gil"_a = true,
                "h=A_Gx and its tangent along (delta q,delta x): dot A_G(q,delta "
                "q)x+A_Gdelta x.");
            sub.def(
                "_centroidal_map_matvec_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& dq, const In2<T>& dx,
                    bool release_gil) {
                    RobotMajorOut<T> h_out(b, 6);
                    RobotMajorOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_matvec_jvp(b.model(), b.workspace,
                            q.data(), x.data(), dq.data(), dx.data(), h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_momentum_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& h_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_h_bar = input(b, h_bar, 6, "h_bar");
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> v_bar_out(b, b.nv());
                    VecOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum_vjp(b.model(), b.workspace, pq, p_v, p_h_bar,
                            q_bar_out.data(), v_bar_out.data(), h_out.data());
                    });
                    return nb::make_tuple(q_bar_out.object, v_bar_out.object, h_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "h_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "h=A_Gv and the cotangents of bar h (6 values): bar q, and bar "
                "v=A_G^{T}bar h.");
            sub.def(
                "_centroidal_momentum_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& h_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> v_bar_out(b, b.nv());
                    RobotMajorOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_momentum_vjp(b.model(), b.workspace, q.data(),
                            v.data(), h_bar.data(), q_bar_out.data(), v_bar_out.data(),
                            h_out.data());
                    });
                    return nb::make_tuple(q_bar_out.object, v_bar_out.object, h_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "h_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& h_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_h_bar = input(b, h_bar, 6, "h_bar");
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> x_bar_out(b, b.nv());
                    VecOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_matvec_vjp(b.model(), b.workspace, pq, p_x, p_h_bar,
                            q_bar_out.data(), x_bar_out.data(), h_out.data());
                    });
                    return nb::make_tuple(q_bar_out.object, x_bar_out.object, h_out.object);
                },
                "workspace"_a, "q"_a, "x"_a, "h_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "h=A_Gx and the cotangents of bar h: bar q, and bar x=A_G^{T}bar h.");
            sub.def(
                "_centroidal_map_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& h_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> x_bar_out(b, b.nv());
                    RobotMajorOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_matvec_vjp(b.model(), b.workspace,
                            q.data(), x.data(), h_bar.data(), q_bar_out.data(), x_bar_out.data(),
                            h_out.data());
                    });
                    return nb::make_tuple(q_bar_out.object, x_bar_out.object, h_out.object);
                },
                "workspace"_a, "q"_a, "x"_a, "h_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_transpose_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, const In2<T>& f, const In2<T>& df,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_f = input(b, f, 6, "f");
                    const T* p_df = input(b, df, 6, "df");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_transpose_matvec_jvp(b.model(), b.workspace, pq, p_dq,
                            p_f, p_df, y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "f"_a, "df"_a, nb::kw_only(), "release_gil"_a = true,
                "y=A_G^{T}f and its tangent along (delta q,delta f): dot A_G(q,delta "
                "q)^{T}f+A_G^{T}delta f.");
            sub.def(
                "_centroidal_map_transpose_matvec_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& dq, const In2<T>& f, const In2<T>& df,
                    bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_transpose_matvec_jvp(b.model(),
                            b.workspace, q.data(), dq.data(), f.data(), df.data(), y_out.data(),
                            dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "f"_a, "df"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_transpose_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& y_bar, const In2<T>& f, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_y_bar = input(b, y_bar, b.nv(), "y_bar");
                    const T* p_f = input(b, f, 6, "f");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> f_bar_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_transpose_matvec_vjp(b.model(), b.workspace, pq,
                            p_y_bar, p_f, y_out.data(), q_bar_out.data(), f_bar_out.data());
                    });
                    return nb::make_tuple(y_out.object, q_bar_out.object, f_bar_out.object);
                },
                "workspace"_a, "q"_a, "y_bar"_a, "f"_a, nb::kw_only(), "release_gil"_a = true,
                "y=A_G^{T}f and the cotangents of bar y: bar q, and bar f=A_Gbar y (6 "
                "values).");
            sub.def(
                "_centroidal_map_transpose_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& y_bar, const In2<T>& f, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> f_bar_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_transpose_matvec_vjp(b.model(),
                            b.workspace, q.data(), y_bar.data(), f.data(), y_out.data(),
                            q_bar_out.data(), f_bar_out.data());
                    });
                    return nb::make_tuple(y_out.object, q_bar_out.object, f_bar_out.object);
                },
                "workspace"_a, "q"_a, "y_bar"_a, "f"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_momentum_time_variation",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_a = input(b, a, b.nv(), "a");
                    VecOut<T> h_out(b, 6);
                    VecOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum_time_variation(
                            b.model(), b.workspace, pq, p_v, p_a, h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "release_gil"_a = true,
                "The momentum h and its time variation dot h=A_Ga+dot A_Gv, 6 values "
                "each, with no gravity.");
            sub.def(
                "_centroidal_momentum_time_variation_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, bool release_gil) {
                    RobotMajorOut<T> h_out(b, 6);
                    RobotMajorOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_momentum_time_variation(b.model(),
                            b.workspace, q.data(), v.data(), a.data(), h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_momentum_time_variation_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& da, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_a = input(b, a, b.nv(), "a");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dv = input(b, dv, b.nv(), "dv");
                    const T* p_da = input(b, da, b.nv(), "da");
                    VecOut<T> dh_out(b, 6);
                    VecOut<T> ddh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum_time_variation_jvp(b.model(), b.workspace, pq,
                            p_v, p_a, p_dq, p_dv, p_da, dh_out.data(), ddh_out.data());
                    });
                    return nb::make_tuple(dh_out.object, ddh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "release_gil"_a = true,
                "dot h and its tangent along (delta q,delta v,delta a), closed form "
                "through RNEA's tangents.");
            sub.def(
                "_centroidal_momentum_time_variation_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& da, bool release_gil) {
                    RobotMajorOut<T> dh_out(b, 6);
                    RobotMajorOut<T> ddh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_momentum_time_variation_jvp(b.model(),
                            b.workspace, q.data(), v.data(), a.data(), dq.data(), dv.data(),
                            da.data(), dh_out.data(), ddh_out.data());
                    });
                    return nb::make_tuple(dh_out.object, ddh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "centroidal_momentum_time_variation_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dh_bar,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_a = input(b, a, b.nv(), "a");
                    const T* p_dh_bar = input(b, dh_bar, 6, "dh_bar");
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> v_bar_out(b, b.nv());
                    VecOut<T> a_bar_out(b, b.nv());
                    VecOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum_time_variation_vjp(b.model(), b.workspace, pq,
                            p_v, p_a, p_dh_bar, q_bar_out.data(), v_bar_out.data(),
                            a_bar_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(
                        q_bar_out.object, v_bar_out.object, a_bar_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dh_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "dot h and the cotangents of bar{dot h} (6 values) in (q,v,a).");
            sub.def(
                "_centroidal_momentum_time_variation_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dh_bar,
                    bool release_gil) {
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> v_bar_out(b, b.nv());
                    RobotMajorOut<T> a_bar_out(b, b.nv());
                    RobotMajorOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_momentum_time_variation_vjp(b.model(),
                            b.workspace, q.data(), v.data(), a.data(), dh_bar.data(),
                            q_bar_out.data(), v_bar_out.data(), a_bar_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(
                        q_bar_out.object, v_bar_out.object, a_bar_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dh_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "centroidal_map_time_variation_matvec",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    VecOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_matvec(
                            b.model(), b.workspace, pq, p_v, p_x, h_out.data());
                    });
                    return h_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "release_gil"_a = true,
                "h=dot A_G(q,v)x without forming dot A_G: the tangent in q of the "
                "momentum of x along v.");
            sub.def(
                "_centroidal_map_time_variation_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, bool release_gil) {
                    RobotMajorOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_matvec(
                            b.model(), b.workspace, q.data(), v.data(), x.data(), h_out.data());
                    });
                    return h_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_time_variation_transpose_matvec",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& f, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_f = input(b, f, 6, "f");
                    VecOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_transpose_matvec(
                            b.model(), b.workspace, pq, p_v, p_f, y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "f"_a, nb::kw_only(), "release_gil"_a = true,
                "y=dot A_G(q,v)^{T}f without forming dot A_G.");
            sub.def(
                "_centroidal_map_time_variation_transpose_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& f, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_transpose_matvec(
                            b.model(), b.workspace, q.data(), v.data(), f.data(), y_out.data());
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "f"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map_time_variation_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dv = input(b, dv, b.nv(), "dv");
                    const T* p_dx = input(b, dx, b.nv(), "dx");
                    VecOut<T> h_out(b, 6);
                    VecOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_matvec_jvp(b.model(), b.workspace, pq,
                            p_v, p_x, p_dq, p_dv, p_dx, h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "release_gil"_a = true,
                "h=dot A_G(q,v)x and its tangent along (delta q,delta v,delta x), "
                "second order in q with no second-order tensor.");
            sub.def(
                "_centroidal_map_time_variation_matvec_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, bool release_gil) {
                    RobotMajorOut<T> h_out(b, 6);
                    RobotMajorOut<T> dh_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_matvec_jvp(b.model(),
                            b.workspace, q.data(), v.data(), x.data(), dq.data(), dv.data(),
                            dx.data(), h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "centroidal_map_time_variation_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& h_bar,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    const T* p_h_bar = input(b, h_bar, 6, "h_bar");
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> v_bar_out(b, b.nv());
                    VecOut<T> x_bar_out(b, b.nv());
                    VecOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_matvec_vjp(b.model(), b.workspace, pq,
                            p_v, p_x, p_h_bar, q_bar_out.data(), v_bar_out.data(), x_bar_out.data(),
                            h_out.data());
                    });
                    return nb::make_tuple(
                        q_bar_out.object, v_bar_out.object, x_bar_out.object, h_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "h_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "h=dot A_G(q,v)x and the cotangents of bar h (6 values) in (q,v,x); bar "
                "x=dot A_G^{T}bar h.");
            sub.def(
                "_centroidal_map_time_variation_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& h_bar,
                    bool release_gil) {
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> v_bar_out(b, b.nv());
                    RobotMajorOut<T> x_bar_out(b, b.nv());
                    RobotMajorOut<T> h_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_matvec_vjp(b.model(),
                            b.workspace, q.data(), v.data(), x.data(), h_bar.data(),
                            q_bar_out.data(), v_bar_out.data(), x_bar_out.data(), h_out.data());
                    });
                    return nb::make_tuple(
                        q_bar_out.object, v_bar_out.object, x_bar_out.object, h_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "h_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "centroidal_map_time_variation_transpose_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    const In2<T>& f, const In2<T>& df, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_dq = input(b, dq, b.nv(), "dq");
                    const T* p_dv = input(b, dv, b.nv(), "dv");
                    const T* p_f = input(b, f, 6, "f");
                    const T* p_df = input(b, df, 6, "df");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_transpose_matvec_jvp(b.model(),
                            b.workspace, pq, p_v, p_dq, p_dv, p_f, p_df, y_out.data(),
                            dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, "f"_a, "df"_a, nb::kw_only(),
                "release_gil"_a = true,
                "y=dot A_G(q,v)^{T}f and its tangent along (delta q,delta v,delta f).");
            sub.def(
                "_centroidal_map_time_variation_transpose_matvec_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    const In2<T>& f, const In2<T>& df, bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> dy_out(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_transpose_matvec_jvp(
                            b.model(), b.workspace, q.data(), v.data(), dq.data(), dv.data(),
                            f.data(), df.data(), y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, "f"_a, "df"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "centroidal_map_time_variation_transpose_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& y_bar, const In2<T>& f,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_y_bar = input(b, y_bar, b.nv(), "y_bar");
                    const T* p_f = input(b, f, 6, "f");
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> q_bar_out(b, b.nv());
                    VecOut<T> v_bar_out(b, b.nv());
                    VecOut<T> f_bar_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_transpose_matvec_vjp(b.model(),
                            b.workspace, pq, p_v, p_y_bar, p_f, y_out.data(), q_bar_out.data(),
                            v_bar_out.data(), f_bar_out.data());
                    });
                    return nb::make_tuple(
                        y_out.object, q_bar_out.object, v_bar_out.object, f_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "y_bar"_a, "f"_a, nb::kw_only(),
                "release_gil"_a = true,
                "y=dot A_G^{T}f and the cotangents of bar y: "
                "centroidal_map_time_variation_matvec_vjp with f and bar y swapped, and "
                "bar f=dot A_Gbar y (6 values).");
            sub.def(
                "_centroidal_map_time_variation_transpose_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& y_bar, const In2<T>& f,
                    bool release_gil) {
                    RobotMajorOut<T> y_out(b, b.nv());
                    RobotMajorOut<T> q_bar_out(b, b.nv());
                    RobotMajorOut<T> v_bar_out(b, b.nv());
                    RobotMajorOut<T> f_bar_out(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_transpose_matvec_vjp(
                            b.model(), b.workspace, q.data(), v.data(), y_bar.data(), f.data(),
                            y_out.data(), q_bar_out.data(), v_bar_out.data(), f_bar_out.data());
                    });
                    return nb::make_tuple(
                        y_out.object, q_bar_out.object, v_bar_out.object, f_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "y_bar"_a, "f"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "coriolis_matrix",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MatOut<T> out(b, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil,
                        [&] { simd::coriolis_matrix(b.model(), b.workspace, pq, pv, out.data()); });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true,
                "Coriolis matrices, shape (nv, nv, batch).");
            sub.def(
                "_coriolis_matrix_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    RobotMajorOut<T> out(b, b.nv() * b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_matrix(
                            b.model(), b.workspace, q.data(), v.data(), out.data());
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "centroidal_map",
                [](B& b, const In2<T>& q, const std::optional<In2<T>>& v,
                    bool release_gil) -> nb::object {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> out(b, 6, b.nv(), false);
                    if (!v) {
                        run_native(b.mutex, release_gil,
                            [&] { simd::centroidal_map(b.model(), b.workspace, pq, out.data()); });
                        return out.object;
                    }
                    const T* pv = input(b, *v, b.nv(), "v");
                    MatOut<T> inertia(b, 6, 6, true);
                    VecOut<T> momentum(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map(b.model(), b.workspace, pq, pv, out.data(),
                            inertia.data(), momentum.data());
                    });
                    return nb::make_tuple(out.object, inertia.object, momentum.object);
                },
                "workspace"_a, "q"_a, "v"_a = none, nb::kw_only(), "release_gil"_a = true,
                "Centroidal maps, shape (6, nv, batch), angular rows first; with v, (maps, the (6, "
                "6, "
                "batch) inertias at the centers of mass, the (6, batch) momenta).");
            sub.def(
                "centroidal_map_time_variation",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MatOut<T> out(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation(
                            b.model(), b.workspace, pq, pv, out.data());
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true,
                "Time variations of the centroidal map, shape (6, nv, batch).");
            sub.def(
                "centroidal_map_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& dv, bool release_gil) -> nb::object {
                    require(!dv || v, "centroidal_map_jvp needs v when dv is given");
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    MatOut<T> map(b, 6, b.nv(), false), dmap(b, 6, b.nv(), false);
                    if (!v) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::centroidal_map_jvp(b.model(), b.workspace, pq, pdq, map.data(),
                                dmap.data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr));
                        });
                        return nb::make_tuple(map.object, dmap.object);
                    }
                    const T* pv = input(b, *v, b.nv(), "v");
                    const std::vector<T> zero(dv ? 0 : b.nv() * b.robots(), T(0));
                    const T* pdv = dv ? input(b, *dv, b.nv(), "dv") : zero.data();
                    MatOut<T> inertia(b, 6, 6, true), dinertia(b, 6, 6, true);
                    VecOut<T> momentum(b, 6), dmomentum(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_jvp(b.model(), b.workspace, pq, pdq, map.data(),
                            dmap.data(), inertia.data(), dinertia.data());
                        simd::centroidal_momentum_jvp(b.model(), b.workspace, pq, pv, pdq, pdv,
                            momentum.data(), dmomentum.data());
                    });
                    return nb::make_tuple(
                        nb::make_tuple(map.object, inertia.object, momentum.object),
                        nb::make_tuple(dmap.object, dinertia.object, dmomentum.object));
                },
                "workspace"_a, "q"_a, "dq"_a, "v"_a = none, "dv"_a = none, nb::kw_only(),
                "release_gil"_a = true,
                "(A, dA), each (6, nv, batch), dA the tangent of the centroidal map along dq; with "
                "v, ((A, inertia, momentum), their tangents) of centroidal_map(q, v) along "
                "(dq, dv), dv zero when None.");
            sub.def(
                "centroidal_map_vjp",
                [](B& b, const In2<T>& q, const std::optional<In3<T>>& map_bar,
                    const std::optional<In2<T>>& v, const std::optional<In3<T>>& inertia_bar,
                    const std::optional<In2<T>>& momentum_bar, bool release_gil) -> nb::object {
                    require(!momentum_bar || v, "momentum_bar needs v");
                    require(!inertia_bar
                            || (inertia_bar->shape(0) == 6 && inertia_bar->shape(1) == 6
                                && inertia_bar->shape(2) == b.robots()),
                        "inertia_bar must have shape (6, 6, batch)");
                    const T* pq = input(b, q, b.nq(), "q");
                    const std::vector<T> columns
                        = map_bar ? jacobian_cotangent(b, *map_bar, "map_bar") : std::vector<T> { };
                    VecOut<T> q_bar(b, b.nv());
                    const bool with_v = v.has_value();
                    VecOut<T> v_bar(b, with_v ? b.nv() : 0);
                    std::vector<T> momentum_q_bar(momentum_bar ? b.nv() * b.robots() : 0);
                    std::vector<T> momentum(momentum_bar ? 6 * b.robots() : 0);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_vjp(b.model(), b.workspace, pq,
                            map_bar ? columns.data() : nullptr,
                            inertia_bar ? inertia_bar->data() : nullptr, q_bar.data());
                        if (momentum_bar) {
                            simd::centroidal_momentum_vjp(b.model(), b.workspace, pq, v->data(),
                                momentum_bar->data(), momentum_q_bar.data(), v_bar.data(),
                                momentum.data());
                            for (std::size_t i = 0; i < momentum_q_bar.size(); ++i) {
                                q_bar.data()[i] += momentum_q_bar[i];
                            }
                        } else if (with_v) {
                            std::fill_n(v_bar.data(), b.nv() * b.robots(), T(0));
                        }
                    });
                    if (!with_v) {
                        return q_bar.object;
                    }
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "map_bar"_a.none(), "v"_a = none, nb::kw_only(),
                "inertia_bar"_a = none, "momentum_bar"_a = none, "release_gil"_a = true,
                "q_bar (nv, batch) of the centroidal map for a (6, nv, batch) cotangent; with v, "
                "(q_bar, v_bar) of centroidal_map(q, v) for cotangents on its (map, inertia, "
                "momentum), inertia_bar (6, 6, batch) and momentum_bar (6, batch). Any cotangent "
                "may be None.");
            sub.def(
                "centroidal_map_time_variation_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> rate(b, 6, b.nv(), false), drate(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_jvp(b.model(), b.workspace, pq,
                            v.data(), dq.data(), dv.data(), rate.data(), drate.data());
                    });
                    return nb::make_tuple(rate.object, drate.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true,
                "(dA, its tangent along (dq, dv)), each (6, nv, batch), in one pass.");
            sub.def(
                "centroidal_map_time_variation_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In3<T>& map_rate_bar,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const std::vector<T> columns
                        = jacobian_cotangent(b, map_rate_bar, "map_rate_bar");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_vjp(b.model(), b.workspace, pq,
                            v.data(), columns.data(), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "map_rate_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "(q_bar, v_bar), each (nv, batch), for a (6, nv, batch) cotangent on dA, in one "
                "pass.");
            sub.def(
                "coriolis_matrix_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> C(b, b.nv(), b.nv(), true), dC(b, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matrix_jvp(b.model(), b.workspace, pq, v.data(), dq.data(),
                            dv.data(), C.data(), dC.data());
                    });
                    return nb::make_tuple(C.object, dC.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true,
                "(C, dC), each (nv, nv, batch): the Coriolis matrices and their tangents along "
                "(dq, dv), in one pass.");
            sub.def(
                "coriolis_matrix_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In3<T>& C_bar, bool release_gil) {
                    require(C_bar.shape(0) == b.nv() && C_bar.shape(1) == b.nv()
                            && C_bar.shape(2) == b.robots(),
                        "C_bar must have shape (nv, nv, batch)");
                    const T* pq = input(b, q, b.nq(), "q");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matrix_vjp(b.model(), b.workspace, pq, v.data(),
                            C_bar.data(), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "C_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar), each (nv, batch), the gradients of sum(C_bar * C(q, v)), in one "
                "pass.");
            sub.def(
                "centroidal_dynamics_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    MatOut<T> dh_dq(b, 6, b.nv(), false), dhdot_dq(b, 6, b.nv(), false),
                        dhdot_dv(b, 6, b.nv(), false), dhdot_da(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_dynamics_derivatives(b.model(), b.workspace, pq, pv, pa,
                            dh_dq.data(), dhdot_dq.data(), dhdot_dv.data(), dhdot_da.data());
                    });
                    return nb::make_tuple(
                        dh_dq.object, dhdot_dq.object, dhdot_dv.object, dhdot_da.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "release_gil"_a = true,
                "(dh_dq, dhdot_dq, dhdot_dv, dhdot_da), each (6, nv, batch).");
            sub.def(
                "generalized_gravity",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    VecOut<T> g(b, b.nv());
                    run_native(b.mutex, release_gil,
                        [&] { simd::generalized_gravity(b.model(), b.workspace, pq, g.data()); });
                    return g.object;
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "g(q) of every robot, shape (nv, batch).");
            sub.def(
                "generalized_gravity_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    VecOut<T> g(b, b.nv()), dg(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::generalized_gravity_jvp(
                            b.model(), b.workspace, pq, dq.data(), g.data(), dg.data());
                    });
                    return nb::make_tuple(g.object, dg.object);
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "release_gil"_a = true,
                "(g, dg), each (nv, batch): g(q) and its tangent along dq.");
            sub.def(
                "generalized_gravity_vjp",
                [](B& b, const In2<T>& q, const In2<T>& g_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    VecOut<T> g(b, b.nv()), q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::generalized_gravity_vjp(
                            b.model(), b.workspace, pq, g_bar.data(), g.data(), q_bar.data());
                    });
                    return nb::make_tuple(g.object, q_bar.object);
                },
                "workspace"_a, "q"_a, "g_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(g, q_bar), each (nv, batch): g(q) and the gradient of g_bar . g(q).");
            sub.def(
                "potential_energy",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    Owned<T> energy(b.robots());
                    run_native(b.mutex, release_gil,
                        [&] { simd::potential_energy(b.model(), b.workspace, pq, energy.data()); });
                    return make_vector(energy, b.robots());
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "The potential energy of every robot, shape (batch,).");
            sub.def(
                "potential_energy_vjp",
                [](B& b, const In2<T>& q, const std::optional<In1<T>>& energy_bar,
                    bool release_gil) {
                    require(!energy_bar || energy_bar->shape(0) == b.robots(),
                        "energy_bar must have shape (batch,)");
                    const T* pq = input(b, q, b.nq(), "q");
                    Owned<T> energy(b.robots());
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::potential_energy(
                            b.model(), b.workspace, pq, energy.data(), q_bar.data());
                        if (energy_bar) {
                            scale_robots(q_bar.data(), b.nv(), b.robots(), energy_bar->data());
                        }
                    });
                    return nb::make_tuple(make_vector(energy, b.robots()), q_bar.object);
                },
                "workspace"_a, "q"_a, "energy_bar"_a = none, nb::kw_only(), "release_gil"_a = true,
                "(V, q_bar): the potential energies (batch,) and energy_bar times their gradients "
                "(nv, batch), energy_bar ones when None.");
            sub.def(
                "kinetic_energy",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    Owned<T> energy(b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::kinetic_energy(b.model(), b.workspace, pq, p_v, energy.data());
                    });
                    return make_vector(energy, b.robots());
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true,
                "The kinetic energy of every robot, shape (batch,).");
            sub.def(
                "kinetic_energy_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const std::optional<In1<T>>& energy_bar,
                    bool release_gil) {
                    require(!energy_bar || energy_bar->shape(0) == b.robots(),
                        "energy_bar must have shape (batch,)");
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    Owned<T> energy(b.robots());
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::kinetic_energy(b.model(), b.workspace, pq, p_v, energy.data(),
                            q_bar.data(), v_bar.data());
                        if (energy_bar) {
                            scale_robots(q_bar.data(), b.nv(), b.robots(), energy_bar->data());
                            scale_robots(v_bar.data(), b.nv(), b.robots(), energy_bar->data());
                        }
                    });
                    return nb::make_tuple(
                        make_vector(energy, b.robots()), q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "energy_bar"_a = none, nb::kw_only(),
                "release_gil"_a = true,
                "(T, q_bar, v_bar): the kinetic energies (batch,) and energy_bar times their "
                "gradients (nv, batch), energy_bar ones when None.");
            sub.def(
                "_generalized_gravity_robot_major",
                [](B& b, const In2<T>& q, bool release_gil) {
                    RobotMajorOut<T> g(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::generalized_gravity(
                            b.model(), b.workspace, q.data(), g.data());
                    });
                    return g.object;
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_generalized_gravity_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& dq, bool release_gil) {
                    RobotMajorOut<T> g(b, b.nv()), dg(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::generalized_gravity_jvp(
                            b.model(), b.workspace, q.data(), dq.data(), g.data(), dg.data());
                    });
                    return nb::make_tuple(g.object, dg.object);
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_generalized_gravity_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& g_bar, bool release_gil) {
                    RobotMajorOut<T> g(b, b.nv()), q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::generalized_gravity_vjp(
                            b.model(), b.workspace, q.data(), g_bar.data(), g.data(), q_bar.data());
                    });
                    return nb::make_tuple(g.object, q_bar.object);
                },
                "workspace"_a, "q"_a, "g_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_potential_energy_vjp_robot_major",
                [](B& b, const In2<T>& q, bool release_gil) {
                    Owned<T> energy(b.robots());
                    RobotMajorOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::potential_energy(
                            b.model(), b.workspace, q.data(), energy.data(), q_bar.data());
                    });
                    return nb::make_tuple(make_vector(energy, b.robots()), q_bar.object);
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_kinetic_energy_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    Owned<T> energy(b.robots());
                    RobotMajorOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::kinetic_energy(b.model(), b.workspace, q.data(),
                            v.data(), energy.data(), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(
                        make_vector(energy, b.robots()), q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_coriolis_matrix_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    RobotMajorOut<T> dC(b, b.nv() * b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_matrix_jvp(b.model(), b.workspace, q.data(),
                            v.data(), dq.data(), dv.data(), static_cast<T*>(nullptr), dC.data());
                    });
                    return dC.object;
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_coriolis_matrix_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& C_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::coriolis_matrix_vjp(b.model(), b.workspace, q.data(),
                            v.data(), C_bar.data(), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "C_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_centroidal_map_vjp_robot_major",
                [](B& b, const In2<T>& q, const std::optional<In2<T>>& map_bar,
                    const std::optional<In2<T>>& v, const std::optional<In2<T>>& inertia_bar,
                    const std::optional<In2<T>>& momentum_bar, bool release_gil) -> nb::object {
                    require(!momentum_bar || v, "momentum_bar needs v");
                    RobotMajorOut<T> q_bar(b, b.nv());
                    RobotMajorOut<T> v_bar(b, v ? b.nv() : 0);
                    std::vector<T> momentum_q_bar(momentum_bar ? b.nv() * b.robots() : 0);
                    std::vector<T> momentum(momentum_bar ? 6 * b.robots() : 0);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_vjp(b.model(), b.workspace, q.data(),
                            map_bar ? map_bar->data() : nullptr,
                            inertia_bar ? inertia_bar->data() : nullptr, q_bar.data());
                        if (momentum_bar) {
                            simd::robot_major::centroidal_momentum_vjp(b.model(), b.workspace,
                                q.data(), v->data(), momentum_bar->data(), momentum_q_bar.data(),
                                v_bar.data(), momentum.data());
                            for (std::size_t i = 0; i < momentum_q_bar.size(); ++i) {
                                q_bar.data()[i] += momentum_q_bar[i];
                            }
                        } else if (v) {
                            std::fill_n(v_bar.data(), b.nv() * b.robots(), T(0));
                        }
                    });
                    if (!v) {
                        return q_bar.object;
                    }
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "map_bar"_a.none(), "v"_a = none, nb::kw_only(),
                "inertia_bar"_a = none, "momentum_bar"_a = none, "release_gil"_a = true);
            sub.def(
                "_centroidal_map_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& dq, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& dv, bool release_gil) -> nb::object {
                    RobotMajorOut<T> map(b, b.nv() * 6), dmap(b, b.nv() * 6);
                    if (!v) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::robot_major::centroidal_map_jvp(b.model(), b.workspace, q.data(),
                                dq.data(), map.data(), dmap.data(), static_cast<T*>(nullptr),
                                static_cast<T*>(nullptr));
                        });
                        return nb::make_tuple(map.object, dmap.object);
                    }
                    const std::vector<T> zero(dv ? 0 : b.nv() * b.robots(), T(0));
                    RobotMajorOut<T> inertia(b, 36), dinertia(b, 36), momentum(b, 6),
                        dmomentum(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_jvp(b.model(), b.workspace, q.data(),
                            dq.data(), map.data(), dmap.data(), inertia.data(), dinertia.data());
                        simd::robot_major::centroidal_momentum_jvp(b.model(), b.workspace, q.data(),
                            v->data(), dq.data(), dv ? dv->data() : zero.data(), momentum.data(),
                            dmomentum.data());
                    });
                    return nb::make_tuple(
                        nb::make_tuple(map.object, inertia.object, momentum.object),
                        nb::make_tuple(dmap.object, dinertia.object, dmomentum.object));
                },
                "workspace"_a, "q"_a, "dq"_a, "v"_a = none, "dv"_a = none, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_centroidal_map_time_variation_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    RobotMajorOut<T> drate(b, b.nv() * 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_jvp(b.model(), b.workspace,
                            q.data(), v.data(), dq.data(), dv.data(), static_cast<T*>(nullptr),
                            drate.data());
                    });
                    return drate.object;
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_centroidal_map_time_variation_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& map_rate_bar,
                    bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation_vjp(b.model(), b.workspace,
                            q.data(), v.data(), map_rate_bar.data(), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "map_rate_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_centroidal_map_robot_major",
                [](B& b, const In2<T>& q, const std::optional<In2<T>>& v,
                    bool release_gil) -> nb::object {
                    RobotMajorOut<T> out(b, b.nv() * 6);
                    if (!v) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::robot_major::centroidal_map(
                                b.model(), b.workspace, q.data(), out.data());
                        });
                        return out.object;
                    }
                    RobotMajorOut<T> inertia(b, 36), momentum(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation(b.model(), b.workspace,
                            q.data(), v->data(), out.data(), static_cast<T*>(nullptr),
                            inertia.data());
                        simd::robot_major::centroidal_momentum(
                            b.model(), b.workspace, q.data(), v->data(), momentum.data());
                    });
                    return nb::make_tuple(out.object, inertia.object, momentum.object);
                },
                "workspace"_a, "q"_a, "v"_a = none, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_centroidal_map_time_variation_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    RobotMajorOut<T> out(b, b.nv() * 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::centroidal_map_time_variation(
                            b.model(), b.workspace, q.data(), v.data(), out.data());
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_rnea_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& da, const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents,
                    const std::optional<In3<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents, bool release_gil) {
                    const T* wrenches = wrench_data(b, external_forces);
                    const T* wrench_tangents = wrench_data(b, external_force_tangents);
                    RobotMajorOut<T> tau(b, b.nv()), dtau(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::rnea_jvp(b.model(), b.workspace, q.data(), v.data(),
                            a.data(), dq.data(), dv.data(), da.data(), wrenches, wrench_tangents,
                            contact ? &contact.forces : nullptr, tau.data(), dtau.data());
                    });
                    return nb::make_tuple(tau.object, dtau.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "contacts"_a = none, "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "external_forces"_a = none, "external_force_tangents"_a = none,
                "release_gil"_a = true);
            sub.def(
                "_aba_jvp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dtau, const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents,
                    const std::optional<In3<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents, bool release_gil) {
                    const T* wrenches = wrench_data(b, external_forces);
                    const T* wrench_tangents = wrench_data(b, external_force_tangents);
                    RobotMajorOut<T> a(b, b.nv()), da(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::aba_jvp(b.model(), b.workspace, q.data(), v.data(),
                            tau.data(), dq.data(), dv.data(), dtau.data(), wrenches,
                            wrench_tangents, contact ? &contact.forces : nullptr, a.data(),
                            da.data());
                    });
                    return nb::make_tuple(a.object, da.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, nb::kw_only(),
                "contacts"_a = none, "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "external_forces"_a = none, "external_force_tangents"_a = none,
                "release_gil"_a = true);
            sub.def(
                "_rnea_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In3<T>>& external_forces, bool release_gil) {
                    const T* wrenches = wrench_data(b, external_forces);
                    RobotMajorOut<T> tau(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::rnea(b.model(), b.workspace, q.data(), v.data(),
                            a.data(), wrenches, contact ? &contact.forces : nullptr, tau.data());
                    });
                    return tau.object;
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "contacts"_a = none,
                "contact_forces"_a = none, "external_forces"_a = none, "release_gil"_a = true);
            sub.def(
                "_aba_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In3<T>>& external_forces, bool release_gil) {
                    const T* wrenches = wrench_data(b, external_forces);
                    RobotMajorOut<T> a(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::aba(b.model(), b.workspace, q.data(), v.data(),
                            tau.data(), wrenches, contact ? &contact.forces : nullptr, a.data());
                    });
                    return a.object;
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "contacts"_a = none,
                "contact_forces"_a = none, "external_forces"_a = none, "release_gil"_a = true);
            sub.def(
                "_rnea_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& tau_bar,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In3<T>>& external_forces, bool release_gil) {
                    const T* wrenches = wrench_data(b, external_forces);
                    RobotMajorOut<T> tau(b, b.nv()), q_bar(b, b.nv()), v_bar(b, b.nv()),
                        a_bar(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    std::optional<RobotMajorOut<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(
                            b, static_cast<std::size_t>(contact.set->force_dimension()));
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::rnea_vjp(b.model(), b.workspace, q.data(), v.data(),
                            a.data(), tau_bar.data(), wrenches, contact ? &contact.forces : nullptr,
                            tau.data(), q_bar.data(), v_bar.data(), a_bar.data());
                    });
                    return contact
                        ? nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object,
                              lambda_bar->object)
                        : nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "tau_bar"_a, nb::kw_only(), "contacts"_a = none,
                "contact_forces"_a = none, "external_forces"_a = none, "release_gil"_a = true);
            sub.def(
                "_aba_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& a_bar,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In3<T>>& external_forces, bool release_gil) {
                    const T* wrenches = wrench_data(b, external_forces);
                    RobotMajorOut<T> a(b, b.nv()), tau_bar(b, b.nv()), q_bar(b, b.nv()),
                        v_bar(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    std::optional<RobotMajorOut<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(
                            b, static_cast<std::size_t>(contact.set->force_dimension()));
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::aba_vjp(b.model(), b.workspace, q.data(), v.data(),
                            tau.data(), a_bar.data(), wrenches, contact ? &contact.forces : nullptr,
                            a.data(), tau_bar.data(), q_bar.data(), v_bar.data());
                    });
                    return contact
                        ? nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object,
                              lambda_bar->object)
                        : nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(), "contacts"_a = none,
                "contact_forces"_a = none, "external_forces"_a = none, "release_gil"_a = true);
            // ---- contacts ------------------------------------------------------------------
            sub.def(
                "contact_jacobian",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> Jc(
                        b, static_cast<std::size_t>(contacts.force_dimension()), b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_jacobian(b.model(), b.workspace, contacts, pq, Jc.data());
                    });
                    return Jc.object;
                },
                "workspace"_a, "contacts"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "The stacked contact Jacobian of every robot, (force_dimension, nv, batch).");
            sub.def(
                "contact_jacobian_transpose_matvec",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const ContactArguments<T> contact(&contacts,
                        std::optional<In2<T>>(contact_forces), std::optional<In2<T>> { },
                        b.robots());
                    VecOut<T> y(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_jacobian_transpose_matvec(
                            b.model(), b.workspace, contact.forces, pq, y.data());
                    });
                    return y.object;
                },
                "workspace"_a, "contacts"_a, "q"_a, "contact_forces"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch), Jc^T "
                "lambda of every robot.");
            sub.def(
                "contact_jacobian_transpose_matvec_jvp",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& dq, const In2<T>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    const ContactArguments<T> contact(&contacts,
                        std::optional<In2<T>>(contact_forces), contact_force_tangents, b.robots());
                    VecOut<T> y(b, b.nv()), dy(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_jacobian_transpose_matvec_jvp(
                            b.model(), b.workspace, contact.forces, pq, pdq, y.data(), dy.data());
                    });
                    return nb::make_tuple(y.object, dy.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "dq"_a, "contact_forces"_a, nb::kw_only(),
                "contact_force_tangents"_a = none, "release_gil"_a = true,
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch), (y, dy).");
            sub.def(
                "contact_jacobian_transpose_matvec_vjp",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& y_bar, const In2<T>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* py_bar = input(b, y_bar, b.nv(), "y_bar");
                    ContactArguments<T> contact(&contacts, std::optional<In2<T>>(contact_forces),
                        std::optional<In2<T>> { }, b.robots());
                    VecOut<T> y(b, b.nv()), q_bar(b, b.nv()),
                        lambda_bar(b, static_cast<std::size_t>(contacts.force_dimension()));
                    contact.forces.cotangents = lambda_bar.data();
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_jacobian_transpose_matvec_vjp(b.model(), b.workspace,
                            contact.forces, pq, py_bar, y.data(), q_bar.data());
                    });
                    return nb::make_tuple(y.object, q_bar.object, lambda_bar.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "y_bar"_a, "contact_forces"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch), (y, q_bar, "
                "lambda_bar).");
            sub.def(
                "contact_acceleration",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                    const In2<T>& a, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    VecOut<T> r(b, static_cast<std::size_t>(contacts.force_dimension()));
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_acceleration(
                            b.model(), b.workspace, contacts, pq, pv, pa, r.data());
                    });
                    return r.object;
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch), Jc a + dJc "
                "v of every robot.");
            sub.def(
                "contact_acceleration_jvp",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                    const In2<T>& a, const In2<T>& dq, const In2<T>& dv, const In2<T>& da,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    const T* pdv = input(b, dv, b.nv(), "dv");
                    const T* pda = input(b, da, b.nv(), "da");
                    VecOut<T> r(b, static_cast<std::size_t>(contacts.force_dimension())),
                        dr(b, static_cast<std::size_t>(contacts.force_dimension()));
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_acceleration_jvp(b.model(), b.workspace, contacts, pq, pv, pa,
                            pdq, pdv, pda, r.data(), dr.data());
                    });
                    return nb::make_tuple(r.object, dr.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a,
                nb::kw_only(), "release_gil"_a = true,
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch), (r, dr).");
            sub.def(
                "contact_acceleration_vjp",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                    const In2<T>& a, const In2<T>& r_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    const T* pr_bar = input(
                        b, r_bar, static_cast<std::size_t>(contacts.force_dimension()), "r_bar");
                    VecOut<T> r(b, static_cast<std::size_t>(contacts.force_dimension())),
                        q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_acceleration_vjp(b.model(), b.workspace, contacts, pq, pv, pa,
                            pr_bar, r.data(), q_bar.data(), v_bar.data(), a_bar.data());
                    });
                    return nb::make_tuple(r.object, q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, "r_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch), (r, q_bar, "
                "v_bar, a_bar).");
            sub.def(
                "_contact_jacobian_transpose_matvec_robot_major",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& contact_forces, bool release_gil) {
                    const T* pq = q.data();
                    const ContactArguments<T> contact(&contacts,
                        std::optional<In2<T>>(contact_forces), std::optional<In2<T>> { },
                        b.robots());
                    RobotMajorOut<T> y(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::contact_jacobian_transpose_matvec(
                            b.model(), b.workspace, contact.forces, pq, y.data());
                    });
                    return y.object;
                },
                "workspace"_a, "contacts"_a, "q"_a, "contact_forces"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_contact_jacobian_transpose_matvec_jvp_robot_major",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& dq, const In2<T>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, bool release_gil) {
                    const T* pq = q.data();
                    const T* pdq = dq.data();
                    const ContactArguments<T> contact(&contacts,
                        std::optional<In2<T>>(contact_forces), contact_force_tangents, b.robots());
                    RobotMajorOut<T> y(b, b.nv()), dy(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::contact_jacobian_transpose_matvec_jvp(
                            b.model(), b.workspace, contact.forces, pq, pdq, y.data(), dy.data());
                    });
                    return nb::make_tuple(y.object, dy.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "dq"_a, "contact_forces"_a, nb::kw_only(),
                "contact_force_tangents"_a = none, "release_gil"_a = true);
            sub.def(
                "_contact_jacobian_transpose_matvec_vjp_robot_major",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& y_bar, const In2<T>& contact_forces, bool release_gil) {
                    const T* pq = q.data();
                    const T* py_bar = y_bar.data();
                    ContactArguments<T> contact(&contacts, std::optional<In2<T>>(contact_forces),
                        std::optional<In2<T>> { }, b.robots());
                    RobotMajorOut<T> y(b, b.nv()), q_bar(b, b.nv()),
                        lambda_bar(b, static_cast<std::size_t>(contacts.force_dimension()));
                    contact.forces.cotangents = lambda_bar.data();
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::contact_jacobian_transpose_matvec_vjp(b.model(),
                            b.workspace, contact.forces, pq, py_bar, y.data(), q_bar.data());
                    });
                    return nb::make_tuple(y.object, q_bar.object, lambda_bar.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "y_bar"_a, "contact_forces"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_contact_acceleration_robot_major",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                    const In2<T>& a, bool release_gil) {
                    const T* pq = q.data();
                    const T* pv = v.data();
                    const T* pa = a.data();
                    RobotMajorOut<T> r(b, static_cast<std::size_t>(contacts.force_dimension()));
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::contact_acceleration(
                            b.model(), b.workspace, contacts, pq, pv, pa, r.data());
                    });
                    return r.object;
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_contact_acceleration_jvp_robot_major",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                    const In2<T>& a, const In2<T>& dq, const In2<T>& dv, const In2<T>& da,
                    bool release_gil) {
                    const T* pq = q.data();
                    const T* pv = v.data();
                    const T* pa = a.data();
                    const T* pdq = dq.data();
                    const T* pdv = dv.data();
                    const T* pda = da.data();
                    RobotMajorOut<T> r(b, static_cast<std::size_t>(contacts.force_dimension())),
                        dr(b, static_cast<std::size_t>(contacts.force_dimension()));
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::contact_acceleration_jvp(b.model(), b.workspace,
                            contacts, pq, pv, pa, pdq, pdv, pda, r.data(), dr.data());
                    });
                    return nb::make_tuple(r.object, dr.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a,
                nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_contact_acceleration_vjp_robot_major",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                    const In2<T>& a, const In2<T>& r_bar, bool release_gil) {
                    const T* pq = q.data();
                    const T* pv = v.data();
                    const T* pa = a.data();
                    const T* pr_bar = r_bar.data();
                    RobotMajorOut<T> r(b, static_cast<std::size_t>(contacts.force_dimension())),
                        q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::contact_acceleration_vjp(b.model(), b.workspace,
                            contacts, pq, pv, pa, pr_bar, r.data(), q_bar.data(), v_bar.data(),
                            a_bar.data());
                    });
                    return nb::make_tuple(r.object, q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, "r_bar"_a, nb::kw_only(),
                "release_gil"_a = true);

            // ---- constrained dynamics: coordinate-major, and robot-major for articulus.torch --
            const auto refs = [](const B& b, const articulus::ContactSet<T>& contacts,
                                  const std::optional<In2<T>>& references) -> const T* {
                require(!references
                        || references->size()
                            == static_cast<std::size_t>(contacts.size()) * 7 * b.robots(),
                    "references must hold 7 values (quaternion w, x, y, z, then position) per "
                    "contact and "
                    "robot");
                return references ? references->data() : nullptr;
            };
            const auto bar_of
                = [](const B& b, const articulus::ContactSet<T>& contacts,
                      const std::optional<In2<T>>& bar, const char* message) -> const T* {
                require(!bar
                        || bar->size()
                            == static_cast<std::size_t>(contacts.force_dimension()) * b.robots(),
                    message);
                return bar ? bar->data() : nullptr;
            };
            const auto rows_of = [](const articulus::ContactSet<T>& contacts) {
                return static_cast<std::size_t>(contacts.force_dimension());
            };
            // The settings, warm-started from `guess` (the output's layout) copied into the
            // forces' output when given.
            const auto with_guess = [](const B& b, const articulus::ContactSet<T>& contacts,
                                        const PyConstraintSettings* settings,
                                        const std::optional<In2<T>>& guess, bool robot, T* output,
                                        const char* message) {
                auto s = constraint_settings<T>(settings);
                if (guess) {
                    const std::size_t rows = static_cast<std::size_t>(contacts.force_dimension());
                    require(guess->shape(0) == (robot ? b.robots() : rows)
                            && guess->shape(1) == (robot ? rows : b.robots()),
                        message);
                    std::copy(guess->data(), guess->data() + guess->size(), output);
                    s.warm_start = true;
                }
                return s;
            };
            // Both layouts of each call: `Out` is VecOut (dim, batch) or RobotMajorOut.
            const auto bind_layout = [&](auto layout, const std::string& prefix,
                                         const std::string& suffix, const char* shapes) {
                using Out = typename decltype(layout)::template Out<T>;
                constexpr bool robot = decltype(layout)::robot_major;
                const auto name = [&](const char* base) { return prefix + base + suffix; };
                sub.def(
                    name("constrained_aba").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces, bool release_gil) {
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* r = refs(b, contacts, references);
                        Out a(b, b.nv()), lambda(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess, robot,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::constrained_aba(b.model(), b.workspace,
                                    contacts, q.data(), v.data(), tau.data(), s, a.data(),
                                    lambda.data(), r, wrenches);
                            } else {
                                result = simd::constrained_aba(b.model(), b.workspace, contacts,
                                    q.data(), v.data(), tau.data(), s, a.data(), lambda.data(), r,
                                    wrenches);
                            }
                        });
                        return nb::make_tuple(a.object, lambda.object, PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(),
                    "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                    "external_forces"_a = none, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (a, lambda, result): see articulus.constrained_aba; the result is the "
                          "largest over the batch. lambda_guess, the shape of lambda, warm-starts "
                          "the recursive solver.")
                        .c_str());
                sub.def(
                    name("constrained_aba_jvp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, const In2<T>& dq, const In2<T>& dv,
                        const In2<T>& dtau, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces,
                        const std::optional<In3<T>>& external_force_tangents, bool release_gil) {
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* wrench_tangents = wrench_data(b, external_force_tangents);
                        const T* r = refs(b, contacts, references);
                        Out a(b, b.nv()), da(b, b.nv()), lambda(b, rows_of(contacts)),
                            dlambda(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess, robot,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::constrained_aba_jvp(b.model(),
                                    b.workspace, contacts, q.data(), v.data(), tau.data(),
                                    dq.data(), dv.data(), dtau.data(), s, a.data(), lambda.data(),
                                    da.data(), dlambda.data(), r, wrenches, wrench_tangents);
                            } else {
                                result = simd::constrained_aba_jvp(b.model(), b.workspace, contacts,
                                    q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                                    dtau.data(), s, a.data(), lambda.data(), da.data(),
                                    dlambda.data(), r, wrenches, wrench_tangents);
                            }
                        });
                        return nb::make_tuple(a.object, lambda.object, da.object, dlambda.object,
                            PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a,
                    nb::kw_only(), "settings"_a = none, "references"_a = none,
                    "lambda_guess"_a = none, "external_forces"_a = none,
                    "external_force_tangents"_a = none, "release_gil"_a = true,
                    (std::string(shapes) + " (a, lambda, da, dlambda, result).").c_str());
                sub.def(
                    name("constrained_aba_vjp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, const In2<T>& a_bar,
                        const std::optional<In2<T>>& lambda_bar,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces, bool release_gil) {
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* r = refs(b, contacts, references);
                        const T* pl = bar_of(b, contacts, lambda_bar,
                            "lambda_bar must hold force_dimension values per robot");
                        Out a(b, b.nv()), lambda(b, rows_of(contacts)), q_bar(b, b.nv()),
                            v_bar(b, b.nv()), tau_bar(b, b.nv());
                        const auto s = with_guess(b, contacts, settings, lambda_guess, robot,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::constrained_aba_vjp(b.model(),
                                    b.workspace, contacts, q.data(), v.data(), tau.data(),
                                    a_bar.data(), pl, s, a.data(), lambda.data(), q_bar.data(),
                                    v_bar.data(), tau_bar.data(), r, wrenches);
                            } else {
                                result = simd::constrained_aba_vjp(b.model(), b.workspace, contacts,
                                    q.data(), v.data(), tau.data(), a_bar.data(), pl, s, a.data(),
                                    lambda.data(), q_bar.data(), v_bar.data(), tau_bar.data(), r,
                                    wrenches);
                            }
                        });
                        return nb::make_tuple(a.object, lambda.object, q_bar.object, v_bar.object,
                            tau_bar.object, PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(),
                    "lambda_bar"_a = none, "settings"_a = none, "references"_a = none,
                    "lambda_guess"_a = none, "external_forces"_a = none, "release_gil"_a = true,
                    (std::string(shapes) + " (a, lambda, q_bar, v_bar, tau_bar, result).").c_str());
                sub.def(
                    name("impulse_dynamics").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, T restitution, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& impulse_guess, bool release_gil) {
                        Out v_plus(b, b.nv()), impulse(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, impulse_guess, robot,
                            impulse.data(), "impulse_guess must have the shape of impulse");
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::impulse_dynamics(b.model(), b.workspace,
                                    contacts, q.data(), v.data(), restitution, s, v_plus.data(),
                                    impulse.data());
                            } else {
                                result = simd::impulse_dynamics(b.model(), b.workspace, contacts,
                                    q.data(), v.data(), restitution, s, v_plus.data(),
                                    impulse.data());
                            }
                        });
                        return nb::make_tuple(
                            v_plus.object, impulse.object, PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, nb::kw_only(),
                    "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                    "release_gil"_a = true,
                    (std::string(shapes)
                        + " (v_plus, impulse, result). impulse_guess, the shape of impulse, "
                          "warm-starts the recursive solver.")
                        .c_str());
                sub.def(
                    name("impulse_dynamics_jvp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& dq, const In2<T>& dv, T restitution,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& impulse_guess, bool release_gil) {
                        Out v_plus(b, b.nv()), dv_plus(b, b.nv()), impulse(b, rows_of(contacts)),
                            dimpulse(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, impulse_guess, robot,
                            impulse.data(), "impulse_guess must have the shape of impulse");
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::impulse_dynamics_jvp(b.model(),
                                    b.workspace, contacts, q.data(), v.data(), restitution,
                                    dq.data(), dv.data(), s, v_plus.data(), impulse.data(),
                                    dv_plus.data(), dimpulse.data());
                            } else {
                                result = simd::impulse_dynamics_jvp(b.model(), b.workspace,
                                    contacts, q.data(), v.data(), restitution, dq.data(), dv.data(),
                                    s, v_plus.data(), impulse.data(), dv_plus.data(),
                                    dimpulse.data());
                            }
                        });
                        return nb::make_tuple(v_plus.object, impulse.object, dv_plus.object,
                            dimpulse.object, PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(),
                    "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                    "release_gil"_a = true,
                    (std::string(shapes) + " (v_plus, impulse, dv_plus, dimpulse, result).")
                        .c_str());
                sub.def(
                    name("impulse_dynamics_vjp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& v_plus_bar,
                        const std::optional<In2<T>>& impulse_bar, T restitution,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& impulse_guess, bool release_gil) {
                        const T* pi = bar_of(b, contacts, impulse_bar,
                            "impulse_bar must hold force_dimension values per robot");
                        Out v_plus(b, b.nv()), impulse(b, rows_of(contacts)), q_bar(b, b.nv()),
                            v_bar(b, b.nv());
                        const auto s = with_guess(b, contacts, settings, impulse_guess, robot,
                            impulse.data(), "impulse_guess must have the shape of impulse");
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::impulse_dynamics_vjp(b.model(),
                                    b.workspace, contacts, q.data(), v.data(), restitution,
                                    v_plus_bar.data(), pi, s, v_plus.data(), impulse.data(),
                                    q_bar.data(), v_bar.data());
                            } else {
                                result
                                    = simd::impulse_dynamics_vjp(b.model(), b.workspace, contacts,
                                        q.data(), v.data(), restitution, v_plus_bar.data(), pi, s,
                                        v_plus.data(), impulse.data(), q_bar.data(), v_bar.data());
                            }
                        });
                        return nb::make_tuple(v_plus.object, impulse.object, q_bar.object,
                            v_bar.object, PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "v_plus_bar"_a, nb::kw_only(),
                    "impulse_bar"_a = none, "restitution"_a = T(0), "settings"_a = none,
                    "impulse_guess"_a = none, "release_gil"_a = true,
                    (std::string(shapes) + " (v_plus, impulse, q_bar, v_bar, result).").c_str());
            };
            bind_layout(ConstraintLayout<false> { }, "", "",
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch), "
                "references (7 * contacts, batch):");
            bind_layout(
                ConstraintLayout<true> { }, "_", "_robot_major", "Robot-major arrays (batch, n):");

            // ---- semi-implicit Euler steps, both layouts ----------------------------------------
            const auto tangent_of = [](const B& b, const std::optional<In2<T>>& values,
                                        const char* message) -> const T* {
                require(!values || values->size() == static_cast<std::size_t>(b.nv()) * b.robots(),
                    message);
                return values ? values->data() : nullptr;
            };
            // Body-local wrenches (num_bodies, 6, batch), in the batch layout in both layouts.
            const auto wrenches_of = [](const B& b, const std::optional<In3<T>>& values,
                                         const char* name) -> const T* {
                require(!values
                        || (values->shape(0) == b.bodies() && values->shape(1) == 6
                            && values->shape(2) == b.robots()),
                    std::string(name) + " must have shape (num_bodies, 6, batch)");
                return values ? values->data() : nullptr;
            };
            const auto bind_steps = [&](auto layout, const std::string& prefix,
                                        const std::string& suffix, const char* shapes) {
                using Out = typename decltype(layout)::template Out<T>;
                constexpr bool robot = decltype(layout)::robot_major;
                const auto name = [&](const char* base) { return prefix + base + suffix; };
                sub.def(
                    name("step").c_str(),
                    [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, T dt,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* contacts,
                        const std::optional<In2<T>>& contact_forces, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        Out q_next(b, b.nq()), v_next(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                        const auto* forces = contact ? &contact.forces : nullptr;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                simd::robot_major::step(b.model(), b.workspace, q.data(), v.data(),
                                    tau.data(), dt, wrenches, forces, q_next.data(), v_next.data());
                            } else {
                                simd::step(b.model(), b.workspace, q.data(), v.data(), tau.data(),
                                    dt, wrenches, forces, q_next.data(), v_next.data());
                            }
                        });
                        return nb::make_tuple(q_next.object, v_next.object);
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                    "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                    "release_gil"_a = true,
                    (std::string(shapes)
                        + " (q_next, v_next): one semi-implicit Euler step, v_next = v + dt aba(q, "
                          "v, tau), q_next = integrate(q, v_next, dt), with the body-local "
                          "external_forces (num_bodies, 6, batch) and the given contact forces.")
                        .c_str());
                sub.def(
                    name("step_jvp").c_str(),
                    [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& dq,
                        const In2<T>& dv, const In2<T>& dtau, T dt,
                        const std::optional<In3<T>>& external_forces,
                        const std::optional<In3<T>>& external_force_tangents,
                        const articulus::ContactSet<T>* contacts,
                        const std::optional<In2<T>>& contact_forces,
                        const std::optional<In2<T>>& contact_force_tangents, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* wrench_tangents
                            = wrenches_of(b, external_force_tangents, "external_force_tangents");
                        Out q_next(b, b.nq()), v_next(b, b.nv()), dq_next(b, b.nv()),
                            dv_next(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, contact_force_tangents, b.robots());
                        const auto* forces = contact ? &contact.forces : nullptr;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                simd::robot_major::step_jvp(b.model(), b.workspace, q.data(),
                                    v.data(), tau.data(), dq.data(), dv.data(), dtau.data(), dt,
                                    wrenches, wrench_tangents, forces, q_next.data(), v_next.data(),
                                    dq_next.data(), dv_next.data());
                            } else {
                                simd::step_jvp(b.model(), b.workspace, q.data(), v.data(),
                                    tau.data(), dq.data(), dv.data(), dtau.data(), dt, wrenches,
                                    wrench_tangents, forces, q_next.data(), v_next.data(),
                                    dq_next.data(), dv_next.data());
                            }
                        });
                        return nb::make_tuple(
                            q_next.object, v_next.object, dq_next.object, dv_next.object);
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, "dt"_a,
                    nb::kw_only(), "external_forces"_a = none, "external_force_tangents"_a = none,
                    "contacts"_a = none, "contact_forces"_a = none,
                    "contact_force_tangents"_a = none, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (q_next, v_next, dq_next, dv_next); dq and dq_next "
                          "in the tangent layout of v.")
                        .c_str());
                sub.def(
                    name("step_vjp").c_str(),
                    [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, T dt,
                        const In2<T>& v_next, const std::optional<In2<T>>& q_next_bar,
                        const std::optional<In2<T>>& v_next_bar,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* contacts,
                        const std::optional<In2<T>>& contact_forces, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* pq_bar
                            = tangent_of(b, q_next_bar, "q_next_bar must hold nv values per robot");
                        const T* pv_bar
                            = tangent_of(b, v_next_bar, "v_next_bar must hold nv values per robot");
                        Out q_bar(b, b.nv()), v_bar(b, b.nv()), tau_bar(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                        std::optional<Out> forces_bar;
                        if (contact) {
                            forces_bar.emplace(
                                b, static_cast<std::size_t>(contact.set->force_dimension()));
                            contact.forces.cotangents = forces_bar->data();
                        }
                        const auto* forces = contact ? &contact.forces : nullptr;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                simd::robot_major::step_vjp(b.model(), b.workspace, q.data(),
                                    v.data(), tau.data(), dt, v_next.data(), pq_bar, pv_bar,
                                    wrenches, forces, q_bar.data(), v_bar.data(), tau_bar.data());
                            } else {
                                simd::step_vjp(b.model(), b.workspace, q.data(), v.data(),
                                    tau.data(), dt, v_next.data(), pq_bar, pv_bar, wrenches, forces,
                                    q_bar.data(), v_bar.data(), tau_bar.data());
                            }
                        });
                        return contact ? nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object,
                                             forces_bar->object)
                                       : nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object);
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, "v_next"_a, nb::kw_only(),
                    "q_next_bar"_a = none, "v_next_bar"_a = none, "external_forces"_a = none,
                    "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (q_bar, v_bar, tau_bar[, contact_forces_bar]); v_next is step's own "
                          "output, q_next_bar and q_bar in the tangent layout of v.")
                        .c_str());
                sub.def(
                    name("constrained_step").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, T dt,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* applied,
                        const std::optional<In2<T>>& applied_forces, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* r = refs(b, contacts, references);
                        Out q_next(b, b.nq()), v_next(b, b.nv()), lambda(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess, robot,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        ContactArguments<T> given(
                            applied, applied_forces, std::optional<In2<T>> { }, b.robots());
                        const auto* forces = given ? &given.forces : nullptr;
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::constrained_step(b.model(), b.workspace,
                                    contacts, q.data(), v.data(), tau.data(), dt, s, q_next.data(),
                                    v_next.data(), lambda.data(), r, forces, wrenches);
                            } else {
                                result = simd::constrained_step(b.model(), b.workspace, contacts,
                                    q.data(), v.data(), tau.data(), dt, s, q_next.data(),
                                    v_next.data(), lambda.data(), r, forces, wrenches);
                            }
                        });
                        return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                            PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                    "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                    "external_forces"_a = none, "applied"_a = none, "applied_forces"_a = none,
                    "release_gil"_a = true,
                    (std::string(shapes)
                        + " (q_next, v_next, lambda, result): one semi-implicit Euler step of "
                          "constrained_aba, with the body-local external_forces (num_bodies, 6, "
                          "batch) and the applied forces (a contact set and its forces) added to "
                          "tau as J_a^T f_a.")
                        .c_str());
                sub.def(
                    name("constrained_step_jvp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, const In2<T>& dq, const In2<T>& dv,
                        const In2<T>& dtau, T dt, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces,
                        const std::optional<In3<T>>& external_force_tangents,
                        const articulus::ContactSet<T>* applied,
                        const std::optional<In2<T>>& applied_forces,
                        const std::optional<In2<T>>& applied_force_tangents, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* wrench_tangents
                            = wrenches_of(b, external_force_tangents, "external_force_tangents");
                        const T* r = refs(b, contacts, references);
                        Out q_next(b, b.nq()), v_next(b, b.nv()), lambda(b, rows_of(contacts)),
                            dq_next(b, b.nv()), dv_next(b, b.nv()), dlambda(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess, robot,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        ContactArguments<T> given(
                            applied, applied_forces, applied_force_tangents, b.robots());
                        const auto* forces = given ? &given.forces : nullptr;
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::constrained_step_jvp(b.model(),
                                    b.workspace, contacts, q.data(), v.data(), tau.data(),
                                    dq.data(), dv.data(), dtau.data(), dt, s, q_next.data(),
                                    v_next.data(), lambda.data(), dq_next.data(), dv_next.data(),
                                    dlambda.data(), r, forces, wrenches, wrench_tangents);
                            } else {
                                result = simd::constrained_step_jvp(b.model(), b.workspace,
                                    contacts, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                                    dtau.data(), dt, s, q_next.data(), v_next.data(), lambda.data(),
                                    dq_next.data(), dv_next.data(), dlambda.data(), r, forces,
                                    wrenches, wrench_tangents);
                            }
                        });
                        return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                            dq_next.object, dv_next.object, dlambda.object,
                            PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a,
                    "dt"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                    "lambda_guess"_a = none, "external_forces"_a = none,
                    "external_force_tangents"_a = none, "applied"_a = none,
                    "applied_forces"_a = none, "applied_force_tangents"_a = none,
                    "release_gil"_a = true,
                    (std::string(shapes)
                        + " (q_next, v_next, lambda, dq_next, dv_next, dlambda, result).")
                        .c_str());
                sub.def(
                    name("constrained_step_vjp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, T dt, const In2<T>& v_next,
                        const std::optional<In2<T>>& q_next_bar,
                        const std::optional<In2<T>>& v_next_bar,
                        const std::optional<In2<T>>& lambda_bar,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* applied,
                        const std::optional<In2<T>>& applied_forces, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* r = refs(b, contacts, references);
                        const T* pq_bar
                            = tangent_of(b, q_next_bar, "q_next_bar must hold nv values per robot");
                        const T* pv_bar
                            = tangent_of(b, v_next_bar, "v_next_bar must hold nv values per robot");
                        const T* pl = bar_of(b, contacts, lambda_bar,
                            "lambda_bar must hold force_dimension values per robot");
                        Out lambda(b, rows_of(contacts)), q_bar(b, b.nv()), v_bar(b, b.nv()),
                            tau_bar(b, b.nv());
                        const auto s = with_guess(b, contacts, settings, lambda_guess, robot,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        ContactArguments<T> given(
                            applied, applied_forces, std::optional<In2<T>> { }, b.robots());
                        std::optional<Out> forces_bar;
                        if (given) {
                            forces_bar.emplace(
                                b, static_cast<std::size_t>(given.set->force_dimension()));
                            given.forces.cotangents = forces_bar->data();
                        }
                        const auto* forces = given ? &given.forces : nullptr;
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if constexpr (robot) {
                                result = simd::robot_major::constrained_step_vjp(b.model(),
                                    b.workspace, contacts, q.data(), v.data(), tau.data(), dt,
                                    v_next.data(), pq_bar, pv_bar, pl, s, lambda.data(),
                                    q_bar.data(), v_bar.data(), tau_bar.data(), r, forces,
                                    wrenches);
                            } else {
                                result = simd::constrained_step_vjp(b.model(), b.workspace,
                                    contacts, q.data(), v.data(), tau.data(), dt, v_next.data(),
                                    pq_bar, pv_bar, pl, s, lambda.data(), q_bar.data(),
                                    v_bar.data(), tau_bar.data(), r, forces, wrenches);
                            }
                        });
                        return given
                            ? nb::make_tuple(lambda.object, q_bar.object, v_bar.object,
                                  tau_bar.object, forces_bar->object, PyConstraintResult(result))
                            : nb::make_tuple(lambda.object, q_bar.object, v_bar.object,
                                  tau_bar.object, PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, "v_next"_a,
                    nb::kw_only(), "q_next_bar"_a = none, "v_next_bar"_a = none,
                    "lambda_bar"_a = none, "settings"_a = none, "references"_a = none,
                    "lambda_guess"_a = none, "external_forces"_a = none, "applied"_a = none,
                    "applied_forces"_a = none, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (lambda, q_bar, v_bar, tau_bar[, applied_forces_bar], result).")
                        .c_str());
            };
            bind_steps(ConstraintLayout<false> { }, "", "",
                "Coordinate arrays (n, batch), contact arrays (force_dimension, batch):");
            bind_steps(
                ConstraintLayout<true> { }, "_", "_robot_major", "Robot-major arrays (batch, n):");
            sub.def(
                "constrained_aba_derivatives",
                [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& v, const In2<T>& tau, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& references,
                    const std::optional<In3<T>>& external_forces, bool release_gil) {
                    const auto s = constraint_settings<T>(settings);
                    const T* r = refs(b, contacts, references);
                    const T* wrenches = wrench_data(b, external_forces);
                    const std::size_t n = b.nv(), rows = rows_of(contacts);
                    MatOut<T> da_dq(b, n, n, true), da_dv(b, n, n, true), da_dtau(b, n, n, true),
                        dl_dq(b, rows, n, true), dl_dv(b, rows, n, true), dl_dtau(b, rows, n, true);
                    VecOut<T> a(b, n), lambda(b, rows);
                    articulus::ConstraintResult<T> result;
                    run_native(b.mutex, release_gil, [&] {
                        result = simd::constrained_aba_derivatives(b.model(), b.workspace, contacts,
                            q.data(), v.data(), tau.data(), s, a.data(), lambda.data(),
                            da_dq.data(), da_dv.data(), da_dtau.data(), dl_dq.data(), dl_dv.data(),
                            dl_dtau.data(), r, wrenches);
                    });
                    return nb::make_tuple(da_dq.object, da_dv.object, da_dtau.object, dl_dq.object,
                        dl_dv.object, dl_dtau.object, a.object, lambda.object,
                        PyConstraintResult(result));
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(),
                "settings"_a = none, "references"_a = none, "external_forces"_a = none,
                "release_gil"_a = true,
                "(da/dq, da/dv, da/dtau, dlambda/dq, dlambda/dv, dlambda/dtau, a, lambda, "
                "result): matrices (rows, nv, batch).");
            sub.def(
                "impulse_dynamics_derivatives",
                [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& v, T restitution, const PyConstraintSettings* settings,
                    bool release_gil) {
                    const auto s = constraint_settings<T>(settings);
                    const std::size_t n = b.nv(), rows = rows_of(contacts);
                    MatOut<T> dv_dq(b, n, n, true), dv_dv(b, n, n, true), di_dq(b, rows, n, true),
                        di_dv(b, rows, n, true);
                    VecOut<T> v_plus(b, n), impulse(b, rows);
                    articulus::ConstraintResult<T> result;
                    run_native(b.mutex, release_gil, [&] {
                        result = simd::impulse_dynamics_derivatives(b.model(), b.workspace,
                            contacts, q.data(), v.data(), restitution, s, v_plus.data(),
                            impulse.data(), dv_dq.data(), dv_dv.data(), di_dq.data(), di_dv.data());
                    });
                    return nb::make_tuple(dv_dq.object, dv_dv.object, di_dq.object, di_dv.object,
                        v_plus.object, impulse.object, PyConstraintResult(result));
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, nb::kw_only(), "restitution"_a = T(0),
                "settings"_a = none, "release_gil"_a = true,
                "(dv_plus/dq, dv_plus/dv, dimpulse/dq, dimpulse/dv, v_plus, impulse, result): "
                "matrices (rows, nv, batch).");
            sub.def(
                "delassus",
                [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, T damping,
                    bool release_gil) {
                    const std::size_t rows = rows_of(contacts);
                    // Column-major per robot, which is the same array: G is symmetric.
                    MatOut<T> G(b, rows, rows, true);
                    run_native(b.mutex, release_gil, [&] {
                        simd::delassus(
                            b.model(), b.workspace, contacts, q.data(), G.data(), damping);
                    });
                    return G.object;
                },
                "workspace"_a, "contacts"_a, "q"_a, nb::kw_only(), "damping"_a = T(0),
                "release_gil"_a = true,
                "Every robot's Delassus matrix plus damping I, (force_dimension, force_dimension, "
                "batch).");
            sub.def(
                "_mass_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& x, bool release_gil) {
                    RobotMajorOut<T> y(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::mass_matvec(
                            b.model(), b.workspace, q.data(), x.data(), y.data());
                    });
                    return y.object;
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_inverse_mass_matvec_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& x, bool release_gil) {
                    RobotMajorOut<T> z(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::inverse_mass_matvec(
                            b.model(), b.workspace, q.data(), x.data(), z.data());
                    });
                    return z.object;
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_mass_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& y_bar, bool release_gil) {
                    RobotMajorOut<T> y(b, b.nv()), q_bar(b, b.nv()), x_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::mass_matvec_vjp(b.model(), b.workspace, q.data(),
                            x.data(), y_bar.data(), y.data(), q_bar.data(), x_bar.data());
                    });
                    return nb::make_tuple(y.object, q_bar.object, x_bar.object);
                },
                "workspace"_a, "q"_a, "x"_a, "y_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_inverse_mass_matvec_vjp_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& z_bar, bool release_gil) {
                    RobotMajorOut<T> z(b, b.nv()), q_bar(b, b.nv()), x_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::inverse_mass_matvec_vjp(b.model(), b.workspace, q.data(),
                            x.data(), z_bar.data(), z.data(), q_bar.data(), x_bar.data());
                    });
                    return nb::make_tuple(z.object, q_bar.object, x_bar.object);
                },
                "workspace"_a, "q"_a, "x"_a, "z_bar"_a, nb::kw_only(), "release_gil"_a = true);

            // ---- dynamics ------------------------------------------------------------------
            sub.def(
                "rnea",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    VecOut<T> tau(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::rnea(b.model(), b.workspace, pq, pv, pa,
                                external_forces_data(external_forces), forces..., tau.data());
                        });
                    });
                    return tau.object;
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "Inverse dynamics, shape (nv, batch). external_forces: (num_bodies, 6, batch), "
                "matching the native C++ SIMD component-major layout.");
            sub.def(
                "aba",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    VecOut<T> a(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::aba(b.model(), b.workspace, pq, pv, ptau,
                                external_forces_data(external_forces), forces..., a.data());
                        });
                    });
                    return a.object;
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "Forward dynamics, shape (nv, batch).");
            sub.def(
                "crba",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> mass(b, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil,
                        [&] { simd::crba(b.model(), b.workspace, pq, mass.data()); });
                    return mass.object;
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "Mass matrices, shape (nv, nv, batch).");
            sub.def(
                "inverse_mass_matrix",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> inverse(b, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil, [&] {
                        simd::inverse_mass_matrix(b.model(), b.workspace, pq, inverse.data());
                    });
                    return inverse.object;
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "Inverse mass matrices, shape (nv, nv, batch).");
            sub.def(
                "rnea_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    MatOut<T> dq(b, b.nv(), b.nv(), true), dv(b, b.nv(), b.nv(), true);
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::rnea_derivatives(b.model(), b.workspace, pq, pv, pa,
                                external_forces_data(external_forces), forces..., dq.data(),
                                dv.data());
                        });
                    });
                    return nb::make_tuple(dq.object, dv.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "(dtau/dq, dtau/dv), each (nv, nv, batch).");
            sub.def(
                "aba_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    MatOut<T> dq(b, b.nv(), b.nv(), true), dv(b, b.nv(), b.nv(), true),
                        dtau(b, b.nv(), b.nv(), true);
                    VecOut<T> a(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::aba_derivatives(b.model(), b.workspace, pq, pv, ptau,
                                external_forces_data(external_forces), forces..., dq.data(),
                                dv.data(), dtau.data(), a.data());
                        });
                    });
                    return nb::make_tuple(dq.object, dv.object, dtau.object, a.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "(da/dq, da/dv, da/dtau, a): each matrix (nv, nv, batch), a (nv, batch).");

            // ---- forward-mode (JVP) and reverse-mode (VJP) companions ----------------------
            sub.def(
                "rnea_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& da,
                    const std::optional<In3<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    const T* pdv = input(b, dv, b.nv(), "dv");
                    const T* pda = input(b, da, b.nv(), "da");
                    VecOut<T> tau(b, b.nv()), dtau(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::rnea_jvp(b.model(), b.workspace, pq, pv, pa, pdq, pdv, pda,
                                external_forces_data(external_forces),
                                external_forces_data(external_force_tangents), forces...,
                                tau.data(), dtau.data());
                        });
                    });
                    return nb::make_tuple(tau.object, dtau.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "release_gil"_a = true,
                "Forward-mode (JVP) companion to rnea: (tau, dtau), each (nv, batch).");
            sub.def(
                "mass_matvec",
                [](B& b, const In2<T>& q, const In2<T>& x, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* px = input(b, x, b.nv(), "x");
                    VecOut<T> Mx(b, b.nv());
                    run_native(b.mutex, release_gil,
                        [&] { simd::mass_matvec(b.model(), b.workspace, pq, px, Mx.data()); });
                    return Mx.object;
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "release_gil"_a = true,
                "M(q) @ x directly, without assembling M, shape (nv, batch).");
            sub.def(
                "aba_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dtau,
                    const std::optional<In3<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    const T* pdv = input(b, dv, b.nv(), "dv");
                    const T* pdtau = input(b, dtau, b.nv(), "dtau");
                    VecOut<T> a(b, b.nv()), da(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::aba_jvp(b.model(), b.workspace, pq, pv, ptau, pdq, pdv, pdtau,
                                external_forces_data(external_forces),
                                external_forces_data(external_force_tangents), forces..., a.data(),
                                da.data());
                        });
                    });
                    return nb::make_tuple(a.object, da.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "release_gil"_a = true,
                "Forward-mode (JVP) companion to aba: (a, da), each (nv, batch).");
            sub.def(
                "inverse_mass_matvec",
                [](B& b, const In2<T>& q, const In2<T>& x, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* px = input(b, x, b.nv(), "x");
                    VecOut<T> z(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::inverse_mass_matvec(b.model(), b.workspace, pq, px, z.data());
                    });
                    return z.object;
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "release_gil"_a = true,
                "M(q)^-1 @ x directly, without assembling the inverse mass matrix, shape (nv, "
                "batch).");
            sub.def(
                "rnea_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& tau_bar,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    const T* ptau_bar = input(b, tau_bar, b.nv(), "tau_bar");
                    VecOut<T> tau(b, b.nv()), q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    std::optional<VecOut<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(
                            b, static_cast<std::size_t>(contact.set->force_dimension()));
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::rnea_vjp(b.model(), b.workspace, pq, pv, pa, ptau_bar,
                                external_forces_data(external_forces), forces..., tau.data(),
                                q_bar.data(), v_bar.data(), a_bar.data());
                        });
                    });
                    return contact
                        ? nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object,
                              lambda_bar->object)
                        : nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "tau_bar"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "release_gil"_a = true,
                "Reverse-mode (VJP) companion to rnea: (tau, q_bar, v_bar, a_bar), each (nv, "
                "batch).");
            sub.def(
                "aba_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& a_bar,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    const T* pa_bar = input(b, a_bar, b.nv(), "a_bar");
                    VecOut<T> a(b, b.nv()), tau_bar(b, b.nv()), q_bar(b, b.nv()), v_bar(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    std::optional<VecOut<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(
                            b, static_cast<std::size_t>(contact.set->force_dimension()));
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::aba_vjp(b.model(), b.workspace, pq, pv, ptau, pa_bar,
                                external_forces_data(external_forces), forces..., a.data(),
                                tau_bar.data(), q_bar.data(), v_bar.data());
                        });
                    });
                    return contact
                        ? nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object,
                              lambda_bar->object)
                        : nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "release_gil"_a = true,
                "Reverse-mode (VJP) companion to aba: (a, tau_bar, q_bar, v_bar), each (nv, "
                "batch).");
            sub.def(
                "mass_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& y_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* px = input(b, x, b.nv(), "x");
                    const T* py_bar = input(b, y_bar, b.nv(), "y_bar");
                    VecOut<T> y(b, b.nv()), q_bar(b, b.nv()), x_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::mass_matvec_vjp(b.model(), b.workspace, pq, px, py_bar, y.data(),
                            q_bar.data(), x_bar.data());
                    });
                    return nb::make_tuple(y.object, q_bar.object, x_bar.object);
                },
                "workspace"_a, "q"_a, "x"_a, "y_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to mass_matvec: (y, q_bar, x_bar), each (nv, "
                "batch).");
            sub.def(
                "inverse_mass_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& z_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* px = input(b, x, b.nv(), "x");
                    const T* pz_bar = input(b, z_bar, b.nv(), "z_bar");
                    VecOut<T> z(b, b.nv()), q_bar(b, b.nv()), x_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::inverse_mass_matvec_vjp(b.model(), b.workspace, pq, px, pz_bar,
                            z.data(), q_bar.data(), x_bar.data());
                    });
                    return nb::make_tuple(z.object, q_bar.object, x_bar.object);
                },
                "workspace"_a, "q"_a, "x"_a, "z_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to inverse_mass_matvec: (z, q_bar, x_bar), each (nv, "
                "batch).");

            // ---- configuration -------------------------------------------------------------
            sub.def(
                "integrate",
                [](B& b, const In2<T>& q, const In2<T>& v, T dt, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    VecOut<T> next(b, b.nq());
                    run_native(b.mutex, release_gil,
                        [&] { simd::integrate(b.model(), b.workspace, pq, pv, dt, next.data()); });
                    return next.object;
                },
                "workspace"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(), "release_gil"_a = true,
                "Integrate every robot along v, shape (nq, batch).");
            sub.def(
                "interpolate",
                [](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, bool release_gil) {
                    const T* p0 = input(b, q0, b.nq(), "q0");
                    const T* p1 = input(b, q1, b.nq(), "q1");
                    VecOut<T> result(b, b.nq());
                    run_native(b.mutex, release_gil, [&] {
                        simd::interpolate(b.model(), b.workspace, p0, p1, alpha, result.data());
                    });
                    return result.object;
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, nb::kw_only(), "release_gil"_a = true,
                "Geodesic interpolation, shape (nq, batch).");
            sub.def(
                "difference",
                [](B& b, const In2<T>& q0, const In2<T>& q1, bool release_gil) {
                    const T* p0 = input(b, q0, b.nq(), "q0");
                    const T* p1 = input(b, q1, b.nq(), "q1");
                    VecOut<T> v(b, b.nv());
                    run_native(b.mutex, release_gil,
                        [&] { simd::difference(b.model(), b.workspace, p0, p1, v.data()); });
                    return v.object;
                },
                "workspace"_a, "q0"_a, "q1"_a, nb::kw_only(), "release_gil"_a = true,
                "The tangents v with integrate(q0, v, 1) = q1, shape (nv, batch).");
            sub.def(
                "integrate_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, T dt, const In2<T>& dq, const In2<T>& dv,
                    bool release_gil) {
                    VecOut<T> next(b, b.nq()), dnext(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::integrate_jvp(b.model(), b.workspace, input(b, q, b.nq(), "q"),
                            input(b, v, b.nv(), "v"), dt, input(b, dq, b.nv(), "dq"),
                            input(b, dv, b.nv(), "dv"), next.data(), dnext.data());
                    });
                    return nb::make_tuple(next.object, dnext.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dt"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Forward-mode (JVP) companion to integrate: (q_next, dq_next), shapes (nq, batch) "
                "and (nv, batch); dq and dq_next in the tangent layout of v.");
            sub.def(
                "integrate_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, T dt, const In2<T>& q_next_bar,
                    bool release_gil) {
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::integrate_vjp(b.model(), b.workspace, input(b, q, b.nq(), "q"),
                            input(b, v, b.nv(), "v"), dt,
                            input(b, q_next_bar, b.nv(), "q_next_bar"), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dt"_a, "q_next_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Reverse-mode (VJP) companion to integrate: (q_bar, v_bar), each (nv, batch).");
            sub.def(
                "integrate_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, T dt, bool release_gil) {
                    MatOut<T> dq(b, b.nv(), b.nv(), true), dv(b, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil, [&] {
                        simd::integrate_derivatives(b.model(), b.workspace,
                            input(b, q, b.nq(), "q"), input(b, v, b.nv(), "v"), dt, dq.data(),
                            dv.data());
                    });
                    return nb::make_tuple(dq.object, dv.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(), "release_gil"_a = true,
                "(dq_next/dq, dq_next/dv), each (nv, nv, batch).");
            sub.def(
                "difference_jvp",
                [](B& b, const In2<T>& q0, const In2<T>& q1, const In2<T>& dq0, const In2<T>& dq1,
                    bool release_gil) {
                    VecOut<T> v(b, b.nv()), dv(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::difference_jvp(b.model(), b.workspace, input(b, q0, b.nq(), "q0"),
                            input(b, q1, b.nq(), "q1"), input(b, dq0, b.nv(), "dq0"),
                            input(b, dq1, b.nv(), "dq1"), v.data(), dv.data());
                    });
                    return nb::make_tuple(v.object, dv.object);
                },
                "workspace"_a, "q0"_a, "q1"_a, "dq0"_a, "dq1"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Forward-mode (JVP) companion to difference: (v, dv), each (nv, batch).");
            sub.def(
                "difference_vjp",
                [](B& b, const In2<T>& q0, const In2<T>& q1, const In2<T>& v_bar,
                    bool release_gil) {
                    VecOut<T> q0_bar(b, b.nv()), q1_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::difference_vjp(b.model(), b.workspace, input(b, q0, b.nq(), "q0"),
                            input(b, q1, b.nq(), "q1"), input(b, v_bar, b.nv(), "v_bar"),
                            q0_bar.data(), q1_bar.data());
                    });
                    return nb::make_tuple(q0_bar.object, q1_bar.object);
                },
                "workspace"_a, "q0"_a, "q1"_a, "v_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to difference: (q0_bar, q1_bar), each (nv, batch).");
            sub.def(
                "difference_derivatives",
                [](B& b, const In2<T>& q0, const In2<T>& q1, bool release_gil) {
                    MatOut<T> dq0(b, b.nv(), b.nv(), true), dq1(b, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil, [&] {
                        simd::difference_derivatives(b.model(), b.workspace,
                            input(b, q0, b.nq(), "q0"), input(b, q1, b.nq(), "q1"), dq0.data(),
                            dq1.data());
                    });
                    return nb::make_tuple(dq0.object, dq1.object);
                },
                "workspace"_a, "q0"_a, "q1"_a, nb::kw_only(), "release_gil"_a = true,
                "(dv/dq0, dv/dq1), each (nv, nv, batch).");
            sub.def(
                "interpolate_jvp",
                [](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, const In2<T>& dq0,
                    const In2<T>& dq1, T dalpha, bool release_gil) {
                    VecOut<T> q(b, b.nq()), dq(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::interpolate_jvp(b.model(), b.workspace, input(b, q0, b.nq(), "q0"),
                            input(b, q1, b.nq(), "q1"), alpha, input(b, dq0, b.nv(), "dq0"),
                            input(b, dq1, b.nv(), "dq1"), dalpha, q.data(), dq.data());
                    });
                    return nb::make_tuple(q.object, dq.object);
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, "dq0"_a, "dq1"_a, "dalpha"_a = T(0),
                nb::kw_only(), "release_gil"_a = true,
                "Forward-mode (JVP) companion to interpolate: (q, dq), shapes (nq, batch) and "
                "(nv, batch); alpha and dalpha are shared by the batch.");
            sub.def(
                "interpolate_vjp",
                [](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, const In2<T>& q_bar,
                    bool release_gil) {
                    VecOut<T> q0_bar(b, b.nv()), q1_bar(b, b.nv());
                    Owned<T> alpha_bar(b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::interpolate_vjp(b.model(), b.workspace, input(b, q0, b.nq(), "q0"),
                            input(b, q1, b.nq(), "q1"), alpha, input(b, q_bar, b.nv(), "q_bar"),
                            q0_bar.data(), q1_bar.data(), alpha_bar.data());
                    });
                    return nb::make_tuple(
                        q0_bar.object, q1_bar.object, make_vector(alpha_bar, b.robots()));
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, "q_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "Reverse-mode (VJP) companion to interpolate: (q0_bar, q1_bar, alpha_bar), the "
                "first two (nv, batch) and alpha_bar (batch,), each robot's cotangent of the "
                "shared "
                "alpha.");
            sub.def(
                "interpolate_derivatives",
                [](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, bool release_gil) {
                    MatOut<T> dq0(b, b.nv(), b.nv(), true), dq1(b, b.nv(), b.nv(), true);
                    VecOut<T> dalpha(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::interpolate_derivatives(b.model(), b.workspace,
                            input(b, q0, b.nq(), "q0"), input(b, q1, b.nq(), "q1"), alpha,
                            dq0.data(), dq1.data(), dalpha.data());
                    });
                    return nb::make_tuple(dq0.object, dq1.object, dalpha.object);
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, nb::kw_only(), "release_gil"_a = true,
                "(dq/dq0, dq/dq1, dq/dalpha): (nv, nv, batch) twice and (nv, batch).");
            // articulus.torch: robot-major (batch, n) arrays; a tangent left out is zero.
            const auto optional_rows = [](const std::optional<In2<T>>& values) -> const T* {
                return values ? values->data() : nullptr;
            };
            sub.def(
                "_integrate_robot_major",
                [](B& b, const In2<T>& q, const In2<T>& v, T dt, bool release_gil) {
                    RobotMajorOut<T> next(b, b.nq());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::integrate(
                            b.model(), b.workspace, q.data(), v.data(), dt, next.data());
                    });
                    return next.object;
                },
                "workspace"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_integrate_jvp_robot_major",
                [=](B& b, const In2<T>& v, T dt, const std::optional<In2<T>>& dq,
                    const std::optional<In2<T>>& dv, bool release_gil) {
                    RobotMajorOut<T> dnext(b, b.nv());
                    const T* pdq = optional_rows(dq);
                    const T* pdv = optional_rows(dv);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::integrate_jvp(b.model(), b.workspace,
                            static_cast<const T*>(nullptr), v.data(), dt, pdq, pdv,
                            static_cast<T*>(nullptr), dnext.data());
                    });
                    return dnext.object;
                },
                "workspace"_a, "v"_a, "dt"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_integrate_vjp_robot_major",
                [](B& b, const In2<T>& v, T dt, const In2<T>& q_next_bar, bool release_gil) {
                    RobotMajorOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::integrate_vjp(b.model(), b.workspace,
                            static_cast<const T*>(nullptr), v.data(), dt, q_next_bar.data(),
                            q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "v"_a, "dt"_a, "q_next_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_difference_robot_major",
                [](B& b, const In2<T>& q0, const In2<T>& q1, bool release_gil) {
                    RobotMajorOut<T> v(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::difference(
                            b.model(), b.workspace, q0.data(), q1.data(), v.data());
                    });
                    return v.object;
                },
                "workspace"_a, "q0"_a, "q1"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_difference_jvp_robot_major",
                [=](B& b, const In2<T>& q0, const In2<T>& q1, const std::optional<In2<T>>& dq0,
                    const std::optional<In2<T>>& dq1, bool release_gil) {
                    RobotMajorOut<T> dv(b, b.nv());
                    const T* p0 = optional_rows(dq0);
                    const T* p1 = optional_rows(dq1);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::difference_jvp(b.model(), b.workspace, q0.data(),
                            q1.data(), p0, p1, static_cast<T*>(nullptr), dv.data());
                    });
                    return dv.object;
                },
                "workspace"_a, "q0"_a, "q1"_a, "dq0"_a, "dq1"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_difference_vjp_robot_major",
                [](B& b, const In2<T>& q0, const In2<T>& q1, const In2<T>& v_bar,
                    bool release_gil) {
                    RobotMajorOut<T> q0_bar(b, b.nv()), q1_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::difference_vjp(b.model(), b.workspace, q0.data(),
                            q1.data(), v_bar.data(), q0_bar.data(), q1_bar.data());
                    });
                    return nb::make_tuple(q0_bar.object, q1_bar.object);
                },
                "workspace"_a, "q0"_a, "q1"_a, "v_bar"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_interpolate_robot_major",
                [](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, bool release_gil) {
                    RobotMajorOut<T> q(b, b.nq());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::interpolate(
                            b.model(), b.workspace, q0.data(), q1.data(), alpha, q.data());
                    });
                    return q.object;
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_interpolate_jvp_robot_major",
                [=](B& b, const In2<T>& q0, const In2<T>& q1, T alpha,
                    const std::optional<In2<T>>& dq0, const std::optional<In2<T>>& dq1, T dalpha,
                    bool release_gil) {
                    RobotMajorOut<T> dq(b, b.nv());
                    const T* p0 = optional_rows(dq0);
                    const T* p1 = optional_rows(dq1);
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::interpolate_jvp(b.model(), b.workspace, q0.data(),
                            q1.data(), alpha, p0, p1, dalpha, static_cast<T*>(nullptr), dq.data());
                    });
                    return dq.object;
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, "dq0"_a, "dq1"_a, "dalpha"_a,
                nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_interpolate_vjp_robot_major",
                [](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, const In2<T>& q_bar,
                    bool release_gil) {
                    RobotMajorOut<T> q0_bar(b, b.nv()), q1_bar(b, b.nv());
                    Owned<T> alpha_bar(b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        simd::robot_major::interpolate_vjp(b.model(), b.workspace, q0.data(),
                            q1.data(), alpha, q_bar.data(), q0_bar.data(), q1_bar.data(),
                            alpha_bar.data());
                    });
                    return nb::make_tuple(
                        q0_bar.object, q1_bar.object, make_vector(alpha_bar, b.robots()));
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, "q_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "distance",
                [](B& b, const In2<T>& q0, const In2<T>& q1, bool release_gil) {
                    const T* p0 = input(b, q0, b.nq(), "q0");
                    const T* p1 = input(b, q1, b.nq(), "q1");
                    Owned<T> out(b.robots());
                    run_native(b.mutex, release_gil,
                        [&] { simd::distance(b.model(), b.workspace, p0, p1, out.data()); });
                    return make_vector(out, b.robots());
                },
                "workspace"_a, "q0"_a, "q1"_a, nb::kw_only(), "release_gil"_a = true,
                "Geodesic distance of every robot, shape (batch,).");
            sub.def(
                "random_configuration",
                [](B& b, std::optional<std::uint64_t> seed, T unbounded_range, bool release_gil) {
                    VecOut<T> q(b, b.nq());
                    std::mt19937_64 generator(seed ? *seed : std::random_device { }());
                    run_native(b.mutex, release_gil, [&] {
                        simd::random_configuration(
                            b.model(), b.workspace, generator, q.data(), unbounded_range);
                    });
                    return q.object;
                },
                "workspace"_a, nb::kw_only(), "seed"_a = none, "unbounded_range"_a = T(1),
                "release_gil"_a = true, "Random valid configurations, shape (nq, batch).");
            sub.def(
                "is_configuration_valid",
                [](B& b, const In2<T>& q, std::optional<T> tolerance, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    std::vector<std::uint8_t> valid(b.robots());
                    run_native(b.mutex, release_gil, [&] {
                        if (tolerance) {
                            simd::is_configuration_valid(
                                b.model(), b.workspace, pq, valid.data(), *tolerance);
                        } else {
                            simd::is_configuration_valid(b.model(), b.workspace, pq, valid.data());
                        }
                    });
                    return make_bool_vector(valid);
                },
                "workspace"_a, "q"_a, nb::kw_only(), "tolerance"_a = none, "release_gil"_a = true,
                "Validity of every robot's configuration, shape (batch,), bool.");
        }

    } // namespace

    void bind_simd(nb::module_& m)
    {
        nb::module_ batch = m.def_submodule("batch",
            "Batched (packed SIMD) algorithms: many robots of one model in one call. Create a "
            "BatchWorkspace; arrays have the batch as their last axis.");
        bind_batch_precision<double>(batch, "");
        bind_batch_precision<float>(batch, "32");
    }

} // namespace articulus_py
