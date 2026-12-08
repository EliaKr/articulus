// Benchmark-only Python module `_articulus_loops`: Articulus's CPU-<N>T scheme (every robot of a
// batch through the scalar algorithms on N workers, each with its own workspaces, as the C++
// harness's loop rows; benchmarks/host/rows.hpp) for the Python problem benchmarks. Not part of
// the `articulus` package and never installed.
//
// LoopWorkspace(model, batch_size, threads) takes an `articulus.Model` (the type is shared with
// `articulus._core` through nanobind's registry); the functions take it first and mirror the
// `articulus.batch` functions of the same names on (batch, dim) C-contiguous arrays, returning
// new arrays. A step is composed per robot as a scalar caller would: aba (or constrained_aba)
// then integrate, and its VJP integrate_vjp then aba_vjp.

#include "../../python/src/common.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/batch/simd/workspace.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace
{

    namespace nb = nanobind;
    using namespace nb::literals;
    using articulus_py::PyConstraintSettings;
    using articulus_py::PyModel;

    // Inputs C-contiguous like articulus.batch's, converted by nanobind otherwise.
    template <class T> using In2 = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    template <class T> using In3 = nb::ndarray<const T, nb::ndim<3>, nb::device::cpu>;
    template <class T> using In4 = nb::ndarray<const T, nb::ndim<4>, nb::device::cpu>;

    // Robots per job: a SIMD pack's worth, as the C++ loop rows.
    constexpr int loop_chunk = 4;

    template <class T> struct Worker
    {
        explicit Worker(const articulus::Model<T>& model) :
            workspace(model),
            derivatives(model),
            vjp(model),
            scratch(6 * static_cast<std::size_t>(model.nv()) + 36)
        { }

        articulus::Workspace<T> workspace;
        articulus::DerivativeWorkspace<T> derivatives;
        articulus::VjpWorkspace<T> vjp;
        std::vector<T> scratch;
    };

    template <class T> struct LoopWorkspace
    {
        PyModel<T>& handle;
        int robots;
        articulus::simd::detail::ThreadPool pool;
        std::vector<std::unique_ptr<Worker<T>>> workers;
        std::vector<articulus::Model<T>> models; // per-robot inertias, empty without them

        LoopWorkspace(PyModel<T>& model, int batch_size, int threads) :
            handle(model), robots(batch_size), pool(std::max(threads, 1))
        {
            for (int worker = 0; worker < pool.thread_count(); ++worker) {
                workers.push_back(std::make_unique<Worker<T>>(model.model));
            }
        }

        const articulus::Model<T>& model(int robot) const
        {
            return models.empty() ? handle.model : models[static_cast<std::size_t>(robot)];
        }

        std::size_t nq() const { return static_cast<std::size_t>(handle.model.nq()); }
        std::size_t nv() const { return static_cast<std::size_t>(handle.model.nv()); }

        // job(robot, worker) for every robot, without the GIL.
        template <class Job> void run(Job&& job)
        {
            nb::gil_scoped_release release;
            pool.parallel_for((robots + loop_chunk - 1) / loop_chunk, [&](int chunk, int worker) {
                const int last = std::min(robots, (chunk + 1) * loop_chunk);
                for (int robot = chunk * loop_chunk; robot < last; ++robot) {
                    job(robot, *workers[static_cast<std::size_t>(worker)]);
                }
            });
        }
    };

    void require(bool condition, const char* message)
    {
        if (!condition) {
            throw nb::value_error(message);
        }
    }

    template <class T>
    const T* rows(const LoopWorkspace<T>& w, const In2<T>& array, std::size_t dim, const char* name)
    {
        if (array.shape(0) != static_cast<std::size_t>(w.robots) || array.shape(1) != dim) {
            throw nb::value_error(
                (std::string(name) + " must have shape (batch, " + std::to_string(dim) + ")")
                    .c_str());
        }
        return array.data();
    }

    // A new C-contiguous NumPy array of this shape.
    template <class T> struct Output
    {
        T* data { };
        nb::object object;

        explicit Output(std::initializer_list<std::size_t> shape)
        {
            std::size_t size = 1;
            for (const std::size_t extent : shape) {
                size *= extent;
            }
            data = new T[std::max<std::size_t>(size, 1)]();
            nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
            object = nb::cast(nb::ndarray<nb::numpy, T>(data, shape.size(), shape.begin(), owner));
        }
    };

    template <class T> void bind(nb::module_& m, const char* suffix)
    {
        using W = LoopWorkspace<T>;
        const auto none = nb::none();

        nb::class_<W>(m, (std::string("LoopWorkspace") + suffix).c_str())
            .def(nb::init<PyModel<T>&, int, int>(), "model"_a, "batch_size"_a, "threads"_a = 1,
                nb::keep_alive<1, 2>())
            .def_prop_ro("batch_size", [](const W& w) { return w.robots; })
            .def(
                "upload_inertias",
                [](W& w, const articulus_py::In2<T>& mass, const articulus_py::In3<T>& com,
                    const articulus_py::In4<T>& inertia_com) {
                    const auto& model = w.handle.model;
                    const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
                    const std::vector<articulus::SpatialInertia<T>> all
                        = articulus_py::inertias_from_arrays(
                            mass, com, inertia_com, bodies, static_cast<std::size_t>(w.robots));
                    w.models.clear();
                    for (std::size_t robot = 0; robot < static_cast<std::size_t>(w.robots);
                        ++robot) {
                        w.models.push_back(model.with_inertias(
                            { all.begin() + robot * bodies, all.begin() + (robot + 1) * bodies }));
                    }
                },
                "mass"_a, "com"_a, "inertia_com"_a,
                "Every robot its own body inertias (one model copy per robot).");

        m.def(
            "aba",
            [](W& w, const In2<T>& q, const In2<T>& v, const In2<T>& tau) {
                const std::size_t nq = w.nq(), nv = w.nv();
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pt = rows(w, tau, nv, "tau");
                Output<T> a({ static_cast<std::size_t>(w.robots), nv });
                w.run([&](int r, Worker<T>& k) {
                    articulus::aba(w.model(r), k.workspace, pq + r * nq, pv + r * nv, pt + r * nv,
                        a.data + r * nv);
                });
                return a.object;
            },
            "workspace"_a, "q"_a, "v"_a, "tau"_a);
        m.def(
            "rnea",
            [](W& w, const In2<T>& q, const In2<T>& v, const In2<T>& a) {
                const std::size_t nq = w.nq(), nv = w.nv();
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pa = rows(w, a, nv, "a");
                Output<T> tau({ static_cast<std::size_t>(w.robots), nv });
                w.run([&](int r, Worker<T>& k) {
                    articulus::rnea(w.model(r), k.workspace, pq + r * nq, pv + r * nv, pa + r * nv,
                        tau.data + r * nv);
                });
                return tau.object;
            },
            "workspace"_a, "q"_a, "v"_a, "a"_a);
        m.def(
            "crba",
            [](W& w, const In2<T>& q) {
                const std::size_t nq = w.nq(), nv = w.nv();
                const T* pq = rows(w, q, nq, "q");
                Output<T> mass({ static_cast<std::size_t>(w.robots), nv, nv });
                w.run([&](int r, Worker<T>& k) {
                    articulus::crba(w.model(r), k.workspace, pq + r * nq, mass.data + r * nv * nv);
                });
                return mass.object;
            },
            "workspace"_a, "q"_a);
        m.def(
            "rnea_derivatives",
            [](W& w, const In2<T>& q, const In2<T>& v, const In2<T>& a) {
                const std::size_t nq = w.nq(), nv = w.nv(), robots = w.robots;
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pa = rows(w, a, nv, "a");
                Output<T> dq({ robots, nv, nv }), dv({ robots, nv, nv });
                w.run([&](int r, Worker<T>& k) {
                    articulus::rnea_derivatives(w.model(r), k.workspace, k.derivatives, pq + r * nq,
                        pv + r * nv, pa + r * nv,
                        static_cast<const articulus::SpatialForce<T>*>(nullptr),
                        dq.data + r * nv * nv, dv.data + r * nv * nv);
                });
                return nb::make_tuple(dq.object, dv.object);
            },
            "workspace"_a, "q"_a, "v"_a, "a"_a);
        m.def(
            "aba_derivatives",
            [](W& w, const In2<T>& q, const In2<T>& v, const In2<T>& tau) {
                const std::size_t nq = w.nq(), nv = w.nv(), robots = w.robots;
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pt = rows(w, tau, nv, "tau");
                Output<T> dq({ robots, nv, nv }), dv({ robots, nv, nv }), dtau({ robots, nv, nv }),
                    a({ robots, nv });
                w.run([&](int r, Worker<T>& k) {
                    const std::size_t m2 = r * nv * nv;
                    articulus::aba_derivatives(w.model(r), k.workspace, k.derivatives, pq + r * nq,
                        pv + r * nv, pt + r * nv, dq.data + m2, dv.data + m2, dtau.data + m2,
                        a.data + r * nv);
                });
                return nb::make_tuple(dq.object, dv.object, dtau.object, a.object);
            },
            "workspace"_a, "q"_a, "v"_a, "tau"_a,
            "(da/dq, da/dv, da/dtau, a), as articulus.batch.aba_derivatives.");
        m.def(
            "integrate",
            [](W& w, const In2<T>& q, const In2<T>& v, T dt) {
                const std::size_t nq = w.nq(), nv = w.nv();
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v");
                Output<T> next({ static_cast<std::size_t>(w.robots), nq });
                w.run([&](int r, Worker<T>&) {
                    articulus::integrate(
                        w.model(r), pq + r * nq, pv + r * nv, dt, next.data + r * nq);
                });
                return next.object;
            },
            "workspace"_a, "q"_a, "v"_a, "dt"_a);
        m.def(
            "integrate_vjp",
            [](W& w, const In2<T>& q, const In2<T>& v, T dt, const In2<T>& q_next_bar) {
                const std::size_t nq = w.nq(), nv = w.nv(), robots = w.robots;
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pb = rows(w, q_next_bar, nv, "q_next_bar");
                Output<T> q_bar({ robots, nv }), v_bar({ robots, nv });
                w.run([&](int r, Worker<T>&) {
                    articulus::integrate_vjp(w.model(r), pq + r * nq, pv + r * nv, dt, pb + r * nv,
                        q_bar.data + r * nv, v_bar.data + r * nv);
                });
                return nb::make_tuple(q_bar.object, v_bar.object);
            },
            "workspace"_a, "q"_a, "v"_a, "dt"_a, "q_next_bar"_a);
        m.def(
            "step",
            [](W& w, const In2<T>& q, const In2<T>& v, const In2<T>& tau, T dt) {
                const std::size_t nq = w.nq(), nv = w.nv(), robots = w.robots;
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pt = rows(w, tau, nv, "tau");
                Output<T> q_next({ robots, nq }), v_next({ robots, nv });
                w.run([&](int r, Worker<T>& k) {
                    T* vn = v_next.data + r * nv;
                    articulus::aba(
                        w.model(r), k.workspace, pq + r * nq, pv + r * nv, pt + r * nv, vn);
                    for (std::size_t i = 0; i < nv; ++i) {
                        vn[i] = pv[r * nv + i] + dt * vn[i];
                    }
                    articulus::integrate(w.model(r), pq + r * nq, vn, dt, q_next.data + r * nq);
                });
                return nb::make_tuple(q_next.object, v_next.object);
            },
            "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a,
            "(q_next, v_next): v_next = v + dt aba(q, v, tau), q_next = integrate(q, v_next, dt).");
        m.def(
            "step_vjp",
            [](W& w, const In2<T>& q, const In2<T>& v, const In2<T>& tau, T dt,
                const In2<T>& v_next, const In2<T>& q_next_bar, const In2<T>& v_next_bar) {
                const std::size_t nq = w.nq(), nv = w.nv(), robots = w.robots;
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pt = rows(w, tau, nv, "tau"), *pn = rows(w, v_next, nv, "v_next"),
                        *pqb = rows(w, q_next_bar, nv, "q_next_bar"),
                        *pvb = rows(w, v_next_bar, nv, "v_next_bar");
                Output<T> q_bar({ robots, nv }), v_bar({ robots, nv }), tau_bar({ robots, nv });
                w.run([&](int r, Worker<T>& k) {
                    T* integrate_v_bar = k.scratch.data();
                    T* a_bar = integrate_v_bar + nv;
                    T* a = a_bar + nv;
                    T* aba_q_bar = a + nv;
                    T* qb = q_bar.data + r * nv;
                    T* vb = v_bar.data + r * nv;
                    articulus::integrate_vjp(w.model(r), pq + r * nq, pn + r * nv, dt, pqb + r * nv,
                        qb, integrate_v_bar);
                    for (std::size_t i = 0; i < nv; ++i) {
                        integrate_v_bar[i] += pvb[r * nv + i]; // the cotangent of v_next
                        a_bar[i] = dt * integrate_v_bar[i];
                    }
                    articulus::aba_vjp(w.model(r), k.workspace, k.vjp, pq + r * nq, pv + r * nv,
                        pt + r * nv, a_bar, a, tau_bar.data + r * nv, aba_q_bar, vb);
                    for (std::size_t i = 0; i < nv; ++i) {
                        qb[i] += aba_q_bar[i];
                        vb[i] += integrate_v_bar[i];
                    }
                });
                return nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object);
            },
            "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, "v_next"_a, nb::kw_only(), "q_next_bar"_a,
            "v_next_bar"_a, "(q_bar, v_bar, tau_bar), as articulus.batch.step_vjp.");
        m.def(
            "constrained_step",
            [](W& w, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                const In2<T>& tau, T dt, const PyConstraintSettings* settings,
                const std::optional<In2<T>>& lambda_guess) {
                const std::size_t nq = w.nq(), nv = w.nv(), robots = w.robots;
                const std::size_t nc = static_cast<std::size_t>(contacts.force_dimension());
                const T *pq = rows(w, q, nq, "q"), *pv = rows(w, v, nv, "v"),
                        *pt = rows(w, tau, nv, "tau");
                const T* guess
                    = lambda_guess ? rows(w, *lambda_guess, nc, "lambda_guess") : nullptr;
                auto s = articulus_py::constraint_settings<T>(settings);
                s.warm_start = guess != nullptr;
                Output<T> q_next({ robots, nq }), v_next({ robots, nv }), lambda({ robots, nc });
                w.run([&](int r, Worker<T>& k) {
                    T* vn = v_next.data + r * nv;
                    T* forces = lambda.data + r * nc;
                    if (guess != nullptr) {
                        std::copy(guess + r * nc, guess + (r + 1) * nc, forces);
                    }
                    articulus::constrained_aba(w.model(r), k.workspace, contacts, pq + r * nq,
                        pv + r * nv, pt + r * nv, s, vn, forces, static_cast<const T*>(nullptr),
                        static_cast<const articulus::SpatialForce<T>*>(nullptr));
                    for (std::size_t i = 0; i < nv; ++i) {
                        vn[i] = pv[r * nv + i] + dt * vn[i];
                    }
                    articulus::integrate(w.model(r), pq + r * nq, vn, dt, q_next.data + r * nq);
                });
                return nb::make_tuple(q_next.object, v_next.object, lambda.object);
            },
            "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
            "settings"_a = none, "lambda_guess"_a = none,
            "(q_next, v_next, lambda): constrained_aba, then integrate, per robot.");
        m.def(
            "frame_kinematics",
            [](W& w, const In2<T>& q, const std::vector<int>& frames) {
                const std::size_t nq = w.nq(), count = frames.size();
                const T* pq = rows(w, q, nq, "q");
                Output<T> pose({ static_cast<std::size_t>(w.robots), count, 12 });
                w.run([&](int r, Worker<T>& k) {
                    articulus::frame_kinematics(w.model(r), k.workspace, pq + r * nq,
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                        frames.data(), static_cast<int>(count), pose.data + r * count * 12,
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr));
                });
                return nb::make_tuple(pose.object, nb::none(), nb::none());
            },
            "workspace"_a, "q"_a, "frames"_a, "(pose, None, None), as articulus.batch.");
        m.def(
            "frame_poses_and_jacobians",
            [](W& w, const In2<T>& q, const std::vector<int>& frames,
                articulus::ReferenceFrame reference) {
                const std::size_t nq = w.nq(), nv = w.nv(), count = frames.size();
                const std::size_t robots = w.robots;
                const T* pq = rows(w, q, nq, "q");
                Output<T> pose({ robots, count, 12 }), jacobian({ robots, count, 6, nv });
                w.run([&](int r, Worker<T>& k) {
                    const auto& model = w.model(r);
                    articulus::frame_kinematics(model, k.workspace, pq + r * nq,
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                        frames.data(), static_cast<int>(count), pose.data + r * count * 12,
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr));
                    articulus::compute_jacobians(model, k.workspace, pq + r * nq);
                    T* columns = k.scratch.data();
                    for (std::size_t f = 0; f < count; ++f) {
                        articulus::frame_jacobian(
                            model, k.workspace, frames[f], columns, reference);
                        T* out = jacobian.data + (r * count + f) * 6 * nv;
                        for (std::size_t row = 0; row < 6; ++row) {
                            for (std::size_t col = 0; col < nv; ++col) {
                                out[row * nv + col] = columns[col * 6 + row];
                            }
                        }
                    }
                });
                return nb::make_tuple(pose.object, jacobian.object);
            },
            "workspace"_a, "q"_a, "frames"_a, "reference"_a = articulus::ReferenceFrame::Local,
            "(pose (batch, frames, 12), Jacobians (batch, frames, 6, nv) in `reference`), from "
            "one forward-kinematics pass per robot.");
        m.def(
            "frame_jacobian_vjp",
            [](W& w, const In2<T>& q, int frame, const In3<T>& jacobian_bar,
                articulus::ReferenceFrame reference) {
                const std::size_t nq = w.nq(), nv = w.nv();
                const T* pq = rows(w, q, nq, "q");
                require(jacobian_bar.shape(0) == static_cast<std::size_t>(w.robots)
                        && jacobian_bar.shape(1) == 6 && jacobian_bar.shape(2) == nv,
                    "jacobian_bar must have shape (batch, 6, nv)");
                std::vector<T> columns(static_cast<std::size_t>(w.robots) * 6 * nv);
                for (std::size_t r = 0; r < static_cast<std::size_t>(w.robots); ++r) {
                    for (std::size_t row = 0; row < 6; ++row) {
                        for (std::size_t col = 0; col < nv; ++col) {
                            columns[(r * nv + col) * 6 + row] = jacobian_bar(r, row, col);
                        }
                    }
                }
                Output<T> q_bar({ static_cast<std::size_t>(w.robots), nv });
                w.run([&](int r, Worker<T>& k) {
                    articulus::frame_jacobian_vjp(w.model(r), k.workspace, pq + r * nq, frame,
                        columns.data() + r * 6 * nv, q_bar.data + r * nv, reference);
                });
                return q_bar.object;
            },
            "workspace"_a, "q"_a, "frame"_a, "jacobian_bar"_a,
            "reference"_a = articulus::ReferenceFrame::Local);
        m.def(
            "frame_jacobian_vjp",
            [](W& w, const In2<T>& q, const std::vector<int>& frames, const In4<T>& jacobian_bar,
                articulus::ReferenceFrame reference) {
                const std::size_t nq = w.nq(), nv = w.nv(), count = frames.size();
                const std::size_t robots = w.robots;
                const T* pq = rows(w, q, nq, "q");
                require(jacobian_bar.shape(0) == robots && jacobian_bar.shape(1) == count
                        && jacobian_bar.shape(2) == 6 && jacobian_bar.shape(3) == nv,
                    "jacobian_bar must have shape (batch, frames, 6, nv)");
                std::vector<T> columns(robots * count * 6 * nv);
                for (std::size_t r = 0; r < robots; ++r) {
                    for (std::size_t f = 0; f < count; ++f) {
                        for (std::size_t row = 0; row < 6; ++row) {
                            for (std::size_t col = 0; col < nv; ++col) {
                                columns[((r * count + f) * nv + col) * 6 + row]
                                    = jacobian_bar(r, f, row, col);
                            }
                        }
                    }
                }
                Output<T> q_bar({ robots, nv });
                w.run([&](int r, Worker<T>& k) {
                    articulus::frame_jacobian_vjp(w.model(r), k.workspace, pq + r * nq,
                        frames.data(), static_cast<int>(count), columns.data() + r * count * 6 * nv,
                        q_bar.data + r * nv, reference);
                });
                return q_bar.object;
            },
            "workspace"_a, "q"_a, "frames"_a, "jacobian_bar"_a,
            "reference"_a = articulus::ReferenceFrame::Local);
        m.def(
            "frame_kinematics_vjp",
            [](W& w, const In2<T>& q, const std::vector<int>& frames, const In3<T>& pose_bar) {
                const std::size_t nq = w.nq(), nv = w.nv(), count = frames.size();
                const T* pq = rows(w, q, nq, "q");
                require(pose_bar.shape(0) == static_cast<std::size_t>(w.robots)
                        && pose_bar.shape(1) == count && pose_bar.shape(2) == 6,
                    "pose_bar must have shape (batch, frames, 6)");
                std::vector<T> bars(static_cast<std::size_t>(w.robots) * count * 6);
                for (std::size_t r = 0; r < static_cast<std::size_t>(w.robots); ++r) {
                    for (std::size_t f = 0; f < count; ++f) {
                        for (std::size_t i = 0; i < 6; ++i) {
                            bars[(r * count + f) * 6 + i] = pose_bar(r, f, i);
                        }
                    }
                }
                Output<T> q_bar({ static_cast<std::size_t>(w.robots), nv });
                w.run([&](int r, Worker<T>& k) {
                    T* unused = k.scratch.data();
                    articulus::frame_kinematics_vjp(w.model(r), k.workspace, k.vjp, pq + r * nq,
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                        frames.data(), static_cast<int>(count), bars.data() + r * count * 6,
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                        q_bar.data + r * nv, unused, unused + nv);
                });
                return nb::make_tuple(q_bar.object, nb::none(), nb::none());
            },
            "workspace"_a, "q"_a, "frames"_a, nb::kw_only(), "pose_bar"_a,
            "(q_bar, None, None), as articulus.batch.");
    }

} // namespace

NB_MODULE(_articulus_loops, m)
{
    // The Model, ContactSet and ConstraintSettings types are articulus._core's.
    nb::module_::import_("articulus");
    bind<double>(m, "");
    bind<float>(m, "32");
}
