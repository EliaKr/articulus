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
#include <articulus/algorithm/simd/detail/aba_factors.hpp>
#include <articulus/algorithm/simd/detail/centroidal_center.hpp>
#include <articulus/algorithm/simd/detail/constrained_factors.hpp>
#include <articulus/algorithm/simd/detail/inverse_mass_matvec_factors.hpp>
#include <articulus/algorithm/simd/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/simd/detail/rnea_state.hpp>
#include <articulus/algorithm/simd/detail/step_factors.hpp>
#include <articulus/algorithm/simd/energy_jvp.hpp>
#include <articulus/algorithm/simd/energy_vjp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/simd/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/parameter_regressor.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/algorithm/simd/step_derivatives.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <type_traits>

// Batch algorithms over the library's native layout: the batch is the FIRST axis of every array,
// each robot's block in the single-robot API's entry order. State arrays are (batch, dim)
// C-contiguous, used in place, and outputs are zero-copy views (matrices (batch, n, n), Jacobians
// (batch, rows, cols) over each robot's column-major block, motions (batch, bodies, 6), ...).

namespace articulus_py
{

    namespace
    {

        using articulus::ReferenceFrame;

        // External forces are robot-major like q, v, a and tau:
        // external_forces[(robot * bodies + body) * 6 + component]. A C-contiguous NumPy array
        // with shape (batch, bodies, 6) is therefore passed to the kernels as it is.
        // A batch of robots evaluated together: the packed-SIMD workspace of one model.
        template <class T> struct PyBatch
        {
            static constexpr int width = articulus::simd::native_width_v<T>;
            PyModel<T>& handle;
            int batch_size;
            articulus::simd::Workspace<T, width> workspace;
            std::uint64_t topology; // the model's when the workspace was sized

            PyBatch(PyModel<T>& model, int batch, int threads) :
                handle(model),
                batch_size(batch),
                workspace(model.model, batch, threads),
                topology(model.topology)
            { }

            PyBatch(PyModel<T>& model, int batch, articulus::simd::ExternalThreadTeam team) :
                handle(model),
                batch_size(batch),
                workspace(model.model, batch, team),
                topology(model.topology)
            { }

            PyBatch(const PyBatch&) = delete;
            PyBatch& operator=(const PyBatch&) = delete;
            std::mutex mutex; // serializes concurrent use of this workspace (see run_native)
            std::uint64_t parameter_version { }; // counts the per-robot parameter changes
            std::size_t robots() const { return static_cast<std::size_t>(batch_size); }

            // Every use goes through these, so a batch whose model has since changed structure
            // (its workspace sized for the old one) throws instead of overrunning it.
            const articulus::Model<T>& model() const
            {
                require_topology(topology, handle.topology, "BatchWorkspace");
                return handle.model;
            }

            std::size_t nq() const { return static_cast<std::size_t>(model().nq()); }
            std::size_t nv() const { return static_cast<std::size_t>(model().nv()); }

            std::size_t bodies() const { return static_cast<std::size_t>(model().num_bodies()); }
        };

        // Body-local wrenches (batch, num_bodies, 6) in the batch layout, or null.
        template <class T>
        const T* wrench_data(const PyBatch<T>& b, const std::optional<In3<T>>& array)
        {
            require(!array
                    || (array->shape(0) == b.robots() && array->shape(1) == b.bodies()
                        && array->shape(2) == 6),
                "external forces must have shape (batch, num_bodies, 6)");
            return array ? array->data() : nullptr;
        }

        // A (batch, dim) input, used in place.
        template <class T>
        const T* input(const PyBatch<T>& b, const In2<T>& array, std::size_t dim, const char* name)
        {
            require_shape(array, b.robots(), dim, name);
            return array.data();
        }

        // A (batch * count, dim) grouped tangent input, used in place.
        template <class T>
        const T* group_input(
            const PyBatch<T>& b, int count, const In2<T>& array, std::size_t dim, const char* name)
        {
            require(count >= 1, "tangent_group must be >= 1");
            require_shape(array, b.robots() * static_cast<std::size_t>(count), dim, name);
            return array.data();
        }

        // Body-local wrenches (batch, num_bodies, 6) in the batch layout, or null; the shape is
        // checked only with runtime validation (wrench_data always checks it).
        template <class T>
        const T* external_forces_data(
            const PyBatch<T>& b, const std::optional<In3<T>>& array, const char* name)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require(!array
                    || (array->shape(0) == b.robots() && array->shape(1) == b.bodies()
                        && array->shape(2) == 6),
                std::string(name) + " must have shape (batch, num_bodies, 6)");
#else
            (void)b;
            (void)name;
#endif
            return array ? array->data() : nullptr;
        }

        // Body-local wrench tangents (batch * count, num_bodies, 6), or null.
        template <class T>
        const T* group_external_forces_data(
            const PyBatch<T>& b, int count, const std::optional<In3<T>>& array, const char* name)
        {
            require(!array
                    || (array->shape(0) == b.robots() * static_cast<std::size_t>(count)
                        && array->shape(1) == b.bodies() && array->shape(2) == 6),
                std::string(name) + " must have shape (batch * tangent_group, num_bodies, 6)");
            return array ? array->data() : nullptr;
        }

        // The kept ABA factors of a batch (simd/detail/aba_factors.hpp), in one 1-D array of the
        // precision: the factors (aligned for their packs), then the batch's a (batch x nv),
        // then the workspace's parameter version (an int64 in the last 8 bytes).
        template <class T>
        using Factors = articulus::simd::detail::AbaFactors<T, PyBatch<T>::width>;
        template <class T>
        using FactorStorage = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

        template <class T> constexpr std::size_t version_entries = 8 / sizeof(T);

        // RNEA's kept state of a batch (simd/detail/rnea_state.hpp), then the parameter version.
        template <class T>
        using RneaState = articulus::simd::detail::RneaState<T, PyBatch<T>::width>;

        template <class T>
        std::size_t kept_entries(std::size_t packs, std::size_t robots, std::size_t nv)
        {
            return packs * PyBatch<T>::width + robots * nv + version_entries<T>;
        }

        // An uninitialized, pack-aligned buffer of `count` entries owned by a capsule.
        // Small thread-safe pool of large 64-byte-aligned kept buffers so repeated forward/backward
        // iterations avoid glibc mmap/munmap and multi-threaded kernel page-fault contention.
        struct KeptPool
        {
            static constexpr std::align_val_t alignment { 64 };
            static constexpr std::size_t min_bytes = 64 * 1024;
            static constexpr std::size_t max_bytes = 256 * 1024 * 1024;
            static constexpr std::size_t max_blocks = 8;

            struct Block
            {
                std::size_t bytes;
                void* raw;
            };

            std::mutex mutex;
            std::vector<Block> blocks;
            std::size_t total_bytes { 0 };
            bool alive { true };

            ~KeptPool()
            {
                std::lock_guard<std::mutex> lock(mutex);
                alive = false;
                for (const Block& b : blocks) {
                    ::operator delete[](b.raw, alignment);
                }
                blocks.clear();
                total_bytes = 0;
            }

            void* acquire(std::size_t bytes)
            {
                if (bytes >= min_bytes && bytes <= max_bytes) {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (alive) {
                        for (std::size_t i = blocks.size(); i-- > 0;) {
                            if (blocks[i].bytes == bytes) {
                                void* raw = blocks[i].raw;
                                total_bytes -= bytes;
                                blocks[i] = blocks.back();
                                blocks.pop_back();
                                return raw;
                            }
                        }
                    }
                }
                return ::operator new[](bytes + 64, alignment);
            }

            void release(void* raw, std::size_t bytes) noexcept
            {
                if (bytes < min_bytes || bytes > max_bytes) {
                    ::operator delete[](raw, alignment);
                    return;
                }
                std::vector<void*> evict;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!alive) {
                        ::operator delete[](raw, alignment);
                        return;
                    }
                    while (!blocks.empty()
                        && (blocks.size() >= max_blocks || total_bytes + bytes > max_bytes)) {
                        evict.push_back(blocks.front().raw);
                        total_bytes -= blocks.front().bytes;
                        blocks.erase(blocks.begin());
                    }
                    blocks.push_back({ bytes, raw });
                    total_bytes += bytes;
                }
                for (void* old : evict) {
                    ::operator delete[](old, alignment);
                }
            }
        };

        inline KeptPool& kept_pool()
        {
            static KeptPool& pool = *new KeptPool();
            return pool;
        }

        template <class T> struct KeptBuffer
        {
            T* values { };
            nb::capsule owner;

            explicit KeptBuffer(std::size_t count)
            {
                const std::size_t bytes = count * sizeof(T);
                char* raw = static_cast<char*>(kept_pool().acquire(bytes));
                *reinterpret_cast<std::size_t*>(raw) = bytes;
                values = reinterpret_cast<T*>(raw + 64);
                owner = nb::capsule(values, [](void* pointer) noexcept {
                    char* base = static_cast<char*>(pointer) - 64;
                    const std::size_t size = *reinterpret_cast<const std::size_t*>(base);
                    kept_pool().release(base, size);
                });
            }
        };

        // Opaque handle holding a kept ABA factorization (and acceleration `a`) for reuse in
        // `aba_vjp(..., factors=...)` and `step_vjp(..., factors=...)`. Backed by the 64-byte-
        // aligned `kept_pool()` so repeated rollouts/BPTT do not allocate on the heap.
        template <class T> struct KeptFactorsHandle
        {
            KeptBuffer<T> storage;
            std::size_t packs { };
            std::size_t robots { };
            std::size_t nv { };
            std::uint64_t parameter_version { };

            KeptFactorsHandle(std::size_t entries, std::size_t p, std::size_t r, std::size_t n,
                std::uint64_t ver)
                : storage(entries), packs(p), robots(r), nv(n), parameter_version(ver)
            {
            }
        };

        // Opaque handle holding a kept constrained ABA factorization (Recursive or Direct),
        // acceleration `a`, and contact forces `lambda` for reuse in `constrained_aba_vjp` and
        // `constrained_step_vjp`.
        template <class T> struct ConstrainedKeptFactorsHandle
        {
            KeptBuffer<T> storage;
            std::vector<T> lambda;
            std::size_t packs { };
            std::size_t robots { };
            std::size_t nv { };
            std::size_t force_dimension { };
            bool direct { false };
            std::uint64_t parameter_version { };
            articulus::ConstraintResult<T> result { };

            ConstrainedKeptFactorsHandle(std::size_t entries, std::size_t p, std::size_t r,
                std::size_t n, std::size_t fdim, bool is_direct, std::uint64_t ver)
                : storage(entries), lambda(r * fdim), packs(p), robots(r), nv(n),
                  force_dimension(fdim), direct(is_direct), parameter_version(ver)
            {
            }
        };

        // A pack-aligned view of `kept`: borrows `kept.data()` when already aligned and copies into
        // a temporary aligned buffer only when a caller passed less-aligned storage (e.g. a NumPy
        // copy).
        template <class T, class Pack> struct AlignedStorage
        {
            static constexpr std::align_val_t alignment { alignof(Pack) };
            T* copied { nullptr };
            const T* pointer { nullptr };

            explicit AlignedStorage(const FactorStorage<T>& kept)
            {
                const T* raw = kept.data();
                if (reinterpret_cast<std::uintptr_t>(raw) % alignof(Pack) == 0) {
                    pointer = raw;
                    return;
                }
                const std::size_t count = kept.shape(0);
                copied = static_cast<T*>(::operator new[](count * sizeof(T), alignment));
                std::memcpy(copied, raw, count * sizeof(T));
                pointer = copied;
            }

            ~AlignedStorage()
            {
                if (copied != nullptr) {
                    ::operator delete[](copied, alignment);
                }
            }

            AlignedStorage(const AlignedStorage&) = delete;
            AlignedStorage& operator=(const AlignedStorage&) = delete;

            Pack* packs() const { return reinterpret_cast<Pack*>(const_cast<T*>(pointer)); }
            const T* data() const { return pointer; }
        };

        template <class T> std::uint64_t stored_version(const T* tail)
        {
            std::uint64_t version;
            std::memcpy(&version, tail, sizeof(version));
            return version;
        }

        // (batch, dim) output owning its buffer.
        template <class T> struct VecOut
        {
            Owned<T> buffer;
            nb::object object;

            VecOut(const PyBatch<T>& b, std::size_t dim) : VecOut(b.robots(), dim) { }

            VecOut(std::size_t rows, std::size_t dim) : buffer(dim * rows)
            {
                object = make_matrix(buffer, rows, dim, false);
            }

            T* data() { return buffer.data(); }
        };

        // A (batch, rows, nv) Jacobian cotangent, any strides.
        template <class T> using JacobianIn = nb::ndarray<const T, nb::ndim<3>, nb::device::cpu>;
        template <class T> using Jacobian4In = nb::ndarray<const T, nb::ndim<4>, nb::device::cpu>;

        // A Jacobian cotangent in the column-major storage of each robot's Jacobian outputs below
        // (entry (r, c) of robot k at (k * nv + c) * rows + r): the array's own memory when it
        // already has that layout (e.g. the transpose of contiguous (batch, nv, rows) columns, or
        // a Jacobian output itself), else a copy.
        template <class T> struct JacobianColumns
        {
            std::vector<T> copy;
            const T* pointer { nullptr };

            JacobianColumns(const PyBatch<T>& b, const JacobianIn<T>& bar, const char* name,
                std::size_t rows = 6)
            {
                const std::size_t nv = b.nv(), robots = b.robots();
                require(bar.shape(0) == robots && bar.shape(1) == rows && bar.shape(2) == nv,
                    std::string(name) + " must have shape (batch, " + std::to_string(rows)
                        + ", nv)");
                const std::int64_t s0 = bar.stride(0), s1 = bar.stride(1), s2 = bar.stride(2);
                const auto row_stride = static_cast<std::int64_t>(rows);
                if ((robots <= 1 || s0 == row_stride * static_cast<std::int64_t>(nv))
                    && (rows <= 1 || s1 == 1) && (nv <= 1 || s2 == row_stride)) {
                    pointer = bar.data();
                    return;
                }
                copy.resize(rows * nv * robots);
                for (std::size_t k = 0; k < robots; ++k) {
                    for (std::size_t r = 0; r < rows; ++r) {
                        for (std::size_t c = 0; c < nv; ++c) {
                            copy[(k * nv + c) * rows + r] = bar(k, r, c);
                        }
                    }
                }
                pointer = copy.data();
            }

            const T* data() const { return pointer; }
        };

        template <class T> struct FramesJacobianColumns
        {
            std::vector<T> copy;
            const T* pointer { nullptr };

            FramesJacobianColumns(const PyBatch<T>& b, std::size_t count, const Jacobian4In<T>& bar,
                const char* name, std::size_t rows = 6)
            {
                const std::size_t nv = b.nv(), robots = b.robots();
                require(bar.shape(0) == robots && bar.shape(1) == count && bar.shape(2) == rows
                        && bar.shape(3) == nv,
                    std::string(name) + " must have shape (batch, frames, " + std::to_string(rows)
                        + ", nv)");
                const std::int64_t s0 = bar.stride(0), s1 = bar.stride(1), s2 = bar.stride(2),
                                   s3 = bar.stride(3);
                const auto row_stride = static_cast<std::int64_t>(rows);
                const auto frame_stride = row_stride * static_cast<std::int64_t>(nv);
                if ((robots <= 1 || s0 == static_cast<std::int64_t>(count) * frame_stride)
                    && (count <= 1 || s1 == frame_stride) && (rows <= 1 || s2 == 1)
                    && (nv <= 1 || s3 == row_stride)) {
                    pointer = bar.data();
                    return;
                }
                copy.resize(rows * nv * count * robots);
                for (std::size_t k = 0; k < robots; ++k) {
                    for (std::size_t f = 0; f < count; ++f) {
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t c = 0; c < nv; ++c) {
                                copy[((k * count + f) * nv + c) * rows + r] = bar(k, f, r, c);
                            }
                        }
                    }
                }
                pointer = copy.data();
            }

            const T* data() const { return pointer; }
        };

        // values[robot * dim + i] *= factor[robot], each robot's cotangent scale.
        template <class T>
        void scale_robots(T* values, std::size_t dim, std::size_t robots, const T* factor)
        {
            for (std::size_t robot = 0; robot < robots; ++robot) {
                for (std::size_t i = 0; i < dim; ++i) {
                    values[robot * dim + i] *= factor[robot];
                }
            }
        }

        // (batch, rows, cols) output: each robot's matrix row-major when `row_major` (dense
        // matrices), or column-major (Jacobians, entry (r, c) of robot k at (k * cols + c) * rows
        // + r) presented with its (rows, cols) axes.
        template <class T> struct MatOut
        {
            Owned<T> buffer;
            nb::object object;

            MatOut(const PyBatch<T>& b, std::size_t rows, std::size_t cols, bool row_major) :
                MatOut(b.robots(), rows, cols, row_major)
            { }

            MatOut(std::size_t batch, std::size_t rows, std::size_t cols, bool row_major) :
                buffer(rows * cols * batch)
            {
                if (row_major) {
                    object = make_tensor(buffer, batch, rows, cols);
                } else {
                    object = make_strided3(buffer, batch, rows, cols,
                        static_cast<std::int64_t>(rows * cols), 1, static_cast<std::int64_t>(rows));
                }
            }

            T* data() { return buffer.data(); }
        };

        template <class T> struct FramesMatOut
        {
            Owned<T> buffer;
            nb::object object;

            FramesMatOut(
                const PyBatch<T>& b, std::size_t count, std::size_t rows, std::size_t cols) :
                FramesMatOut(b.robots(), count, rows, cols)
            { }

            FramesMatOut(std::size_t batch, std::size_t count, std::size_t rows, std::size_t cols) :
                buffer(count * rows * cols * batch)
            {
                const auto frame_stride = static_cast<std::int64_t>(rows * cols);
                object = make_strided4(buffer, batch, count, rows, cols,
                    static_cast<std::int64_t>(count) * frame_stride, frame_stride, 1,
                    static_cast<std::int64_t>(rows));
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
                object = make_tensor(buffer, b.robots(), count, 6);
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
                object = make_matrix(buffer, b.robots(), 3, /* column_major */ false);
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

            nb::class_<KeptFactorsHandle<T>>(sub, (std::string("AbaFactors") + suffix).c_str(),
                "Opaque ABA factorization returned by `aba(..., keep_factors=True)` or "
                "`step(..., keep_factors=True)` for reuse in `aba_vjp` / `step_vjp`.")
                .def_ro("robots", &KeptFactorsHandle<T>::robots)
                .def_ro("nv", &KeptFactorsHandle<T>::nv);

            nb::class_<ConstrainedKeptFactorsHandle<T>>(
                sub, (std::string("ConstrainedAbaFactors") + suffix).c_str(),
                "Opaque constrained ABA factorization returned by "
                "`constrained_aba(..., keep_factors=True)` or "
                "`constrained_step(..., keep_factors=True)` for reuse in "
                "`constrained_aba_vjp` / `constrained_step_vjp`.")
                .def_ro("robots", &ConstrainedKeptFactorsHandle<T>::robots)
                .def_ro("nv", &ConstrainedKeptFactorsHandle<T>::nv)
                .def_ro("force_dimension", &ConstrainedKeptFactorsHandle<T>::force_dimension);

            nb::class_<B>(sub, (std::string("BatchWorkspace") + suffix).c_str(),
                "A batch of robots of one model evaluated together with packed SIMD. Arrays have "
                "the batch as their FIRST axis (q is (batch, nq), v and tau are (batch, nv)): the "
                "library's native layout, used in place and returned as views. The workspace also "
                "holds the "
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
                    "threads: 1 = serial, N = that many threads, 0 = one per physical core. "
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
                    "Give each robot its own body inertias: mass is (batch, num_bodies), com "
                    "(batch, num_bodies, 3) and inertia_com, about the center of mass, "
                    "(batch, num_bodies, 3, 3). With `robots`, batch is len(robots) and the other "
                    "robots keep "
                    "their values. The model does not change.")
                .def(
                    "upload_placements",
                    [](B& b, const In3<T>& placements,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        if (placements.shape(2) == 3) {
                            const std::vector<articulus::Vec3<T>> offsets
                                = translations_from_array(placements, b.bodies(), count);
                            run_native(b.mutex, release_gil, [&] {
                                if (robots) {
                                    b.workspace.upload_translations(*robots, offsets);
                                } else {
                                    b.workspace.upload_translations(offsets);
                                }
                                ++b.parameter_version;
                            });
                            return;
                        }
                        const std::vector<articulus::SE3<T>> poses
                            = placements_from_array(placements, b.bodies(), count);
                        run_native(b.mutex, release_gil, [&] {
                            if (robots) {
                                b.workspace.upload_placements(*robots, poses);
                            } else {
                                b.workspace.upload_placements(poses);
                            }
                            ++b.parameter_version;
                        });
                    },
                    "placements"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own body placements: (batch, num_bodies, 7) in "
                    "[qw, qx, qy, qz, tx, ty, tz] order, or (batch, num_bodies, 3) for "
                    "translations only (keeping current rotations).")
                .def(
                    "upload_translations",
                    [](B& b, const In3<T>& translations,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<articulus::Vec3<T>> offsets
                            = translations_from_array(translations, b.bodies(), count);
                        run_native(b.mutex, release_gil, [&] {
                            if (robots) {
                                b.workspace.upload_translations(*robots, offsets);
                            } else {
                                b.workspace.upload_translations(offsets);
                            }
                            ++b.parameter_version;
                        });
                    },
                    "translations"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own body placement translations: (batch, num_bodies, 3), "
                    "keeping current placement rotations unchanged.")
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
                    "Give each robot its own gravity: gravity is (batch, 3). With `robots`, batch "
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
                    "Give each robot its own armature, (batch, nv). With `robots`, batch is "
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
                    "Give each robot its own damping, (batch, nv). With `robots`, batch is "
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
                    "Give each robot its own joint friction and velocity scale, both (batch, nv). "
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
                "World poses, shape (batch, num_bodies, 4, 4); also caches the poses in the "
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
                "Body spatial velocities, shape (batch, num_bodies, 6); caches poses and "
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
                "Body spatial accelerations, shape (batch, num_bodies, 6).");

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
                "Body Jacobians, shape (batch, 6, nv): computes only the body's support path.");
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
                "release_gil"_a = true, "Frame Jacobians, shape (batch, 6, nv).");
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
                "Center-of-mass Jacobians, shape (batch, 3, nv).");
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
                "Time derivative of the body Jacobians, shape (batch, 6, nv).");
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
                "Time derivative of the frame Jacobians, shape (batch, 6, nv).");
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
                "body_jacobian_time_derivative",
                [](B& b, const In2<T>& q, const In2<T>& v, const std::vector<int>& bodies,
                    ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    FramesMatOut<T> out(b, bodies.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_time_derivative(b.model(), b.workspace, pq, pv,
                            bodies.data(), static_cast<int>(bodies.size()), out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "bodies"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Time derivatives of several bodies' Jacobians in one pass, shape (batch, bodies, "
                "6, nv).");
            sub.def(
                "body_jacobian_time_derivative",
                [](B& b, const std::vector<int>& bodies, ReferenceFrame reference,
                    bool release_gil) {
                    FramesMatOut<T> out(b, bodies.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_time_derivative(b.model(), b.workspace, bodies.data(),
                            static_cast<int>(bodies.size()), out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "bodies"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Multi-body Jacobian time derivatives from the cached state, shape (batch, bodies, "
                "6, nv).");
            sub.def(
                "frame_jacobian_time_derivative",
                [](B& b, const In2<T>& q, const In2<T>& v, const std::vector<int>& frames,
                    ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    FramesMatOut<T> out(b, frames.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_time_derivative(b.model(), b.workspace, pq, pv,
                            frames.data(), static_cast<int>(frames.size()), out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "q"_a, "v"_a, "frames"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Time derivatives of several frames' Jacobians in one pass, shape (batch, frames, "
                "6, nv).");
            sub.def(
                "frame_jacobian_time_derivative",
                [](B& b, const std::vector<int>& frames, ReferenceFrame reference,
                    bool release_gil) {
                    FramesMatOut<T> out(b, frames.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_time_derivative(b.model(), b.workspace, frames.data(),
                            static_cast<int>(frames.size()), out.data(), reference);
                    });
                    return out.object;
                },
                "workspace"_a, "frames"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Multi-frame Jacobian time derivatives from the cached state, shape (batch, "
                "frames, 6, nv).");
            sub.def(
                "body_velocity_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, int body, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MatOut<T> dv_dq(b, 6, b.nv(), false);
                    MatOut<T> dv_dv(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_velocity_derivatives(b.model(), b.workspace, pq, pv, body,
                            dv_dq.data(), dv_dv.data(), reference);
                    });
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "workspace"_a, "q"_a, "v"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Dense body velocity derivatives (dV/dq, dV/dv), each shape (batch, 6, nv).");
            sub.def(
                "body_velocity_derivatives",
                [](B& b, int body, ReferenceFrame reference, bool release_gil) {
                    MatOut<T> dv_dq(b, 6, b.nv(), false);
                    MatOut<T> dv_dv(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_velocity_derivatives(
                            b.model(), b.workspace, body, dv_dq.data(), dv_dv.data(), reference);
                    });
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "workspace"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "From the cached state (needs poses and velocities; reuses cached Jacobians).");
            sub.def(
                "frame_velocity_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, int frame, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    MatOut<T> dv_dq(b, 6, b.nv(), false);
                    MatOut<T> dv_dv(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_velocity_derivatives(b.model(), b.workspace, pq, pv, frame,
                            dv_dq.data(), dv_dv.data(), reference);
                    });
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "workspace"_a, "q"_a, "v"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true,
                "Dense frame velocity derivatives (dV/dq, dV/dv), each shape (batch, 6, nv).");
            sub.def(
                "frame_velocity_derivatives",
                [](B& b, int frame, ReferenceFrame reference, bool release_gil) {
                    MatOut<T> dv_dq(b, 6, b.nv(), false);
                    MatOut<T> dv_dv(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_velocity_derivatives(
                            b.model(), b.workspace, frame, dv_dq.data(), dv_dv.data(), reference);
                    });
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "workspace"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "release_gil"_a = true, "From the cached state (see body_velocity_derivatives).");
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
                "Time derivative of the center-of-mass Jacobians, shape (batch, 3, nv).");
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
                "Center of mass, shape (batch, 3): com, (com, velocity) or (com, velocity, "
                "classical "
                "acceleration).");

            // The robot-major (batch, dim) algorithms articulus.torch runs on tensor memory.
            // ---- frame kinematics: (batch, frames, entries) -------------------------------
            sub.def(
                "frame_kinematics",
                [](B& b, const In2<T>& q, const std::vector<int>& frames,
                    const std::optional<In2<T>>& v, const std::optional<In2<T>>& a,
                    ReferenceFrame reference, bool release_gil) {
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(a, b.robots(), b.nv(), "a");
                    require_shape(q, b.robots(), b.nq(), "q");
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
                    return nb::make_tuple(make_tensor(pose, b.robots(), count, 12),
                        v ? make_tensor(velocity, b.robots(), count, 6) : nb::none(),
                        a ? make_tensor(acceleration, b.robots(), count, 6) : nb::none());
                },
                "workspace"_a, "q"_a, "frames"_a, "v"_a = none, "a"_a = none, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true,
                "World poses and velocities and accelerations of some frames in `reference` "
                "(local by default): (pose, velocity, acceleration). pose is (batch, frames, 12), "
                "the rotation row-major and then the translation; the others are (batch, frames, "
                "6), angular first, or None without v or a. Accelerations exclude gravity.");
            sub.def(
                "frame_kinematics_jvp",
                [](B& b, const In2<T>& q, const std::vector<int>& frames, const In2<T>& dq,
                    const std::optional<In2<T>>& v, const std::optional<In2<T>>& dv,
                    const std::optional<In2<T>>& a, const std::optional<In2<T>>& da,
                    ReferenceFrame reference, bool primals, int tangent_group,
                    bool release_gil) -> nb::object {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(dv, rows, b.nv(), "dv");
                    require_shape(a, b.robots(), b.nv(), "a");
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    require_shape(da, rows, b.nv(), "da");
                    require(!dv || v, "frame_kinematics_jvp needs v when dv is given");
                    require(!a || (v && dv), "frame_kinematics_jvp needs v and dv when a is given");
                    const std::size_t count = frames.size();
                    Owned<T> pose_t(count * 6 * rows), velocity_t(dv ? count * 6 * rows : 0),
                        acceleration_t(a ? count * 6 * rows : 0);
                    Owned<T> pose(primals ? count * 12 * b.robots() : 0),
                        velocity(primals && v ? count * 6 * b.robots() : 0),
                        acceleration(primals && a ? count * 6 * b.robots() : 0);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_kinematics_jvp(b.model(), b.workspace, q.data(),
                            v ? v->data() : nullptr, a ? a->data() : nullptr, dq.data(),
                            dv ? dv->data() : nullptr, da ? da->data() : nullptr, frames.data(),
                            static_cast<int>(count), pose_t.data(),
                            dv ? velocity_t.data() : nullptr, a ? acceleration_t.data() : nullptr,
                            primals ? pose.data() : nullptr,
                            primals && v ? velocity.data() : nullptr,
                            primals && a ? acceleration.data() : nullptr, reference, tangent_group);
                    });
                    nb::tuple tangents = nb::make_tuple(make_tensor(pose_t, rows, count, 6),
                        dv ? make_tensor(velocity_t, rows, count, 6) : nb::none(),
                        a ? make_tensor(acceleration_t, rows, count, 6) : nb::none());
                    if (!primals) {
                        return tangents;
                    }
                    nb::tuple values = nb::make_tuple(make_tensor(pose, b.robots(), count, 12),
                        v ? make_tensor(velocity, b.robots(), count, 6) : nb::none(),
                        a ? make_tensor(acceleration, b.robots(), count, 6) : nb::none());
                    return nb::make_tuple(values, tangents);
                },
                "workspace"_a, "q"_a, "frames"_a, "dq"_a, "v"_a = none, "dv"_a = none, "a"_a = none,
                "da"_a = none, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "primals"_a = false, "tangent_group"_a = 1, "release_gil"_a = true,
                "Analytical tangents of frame_kinematics, each (batch, frames, 6) or None. A "
                "pose's tangent is the frame's local twist; motions are expressed in `reference`. "
                "With primals=True, returns ((pose, velocity, acceleration), tangents) in one "
                "pass.");
            sub.def(
                "frame_kinematics_vjp",
                [](B& b, const In2<T>& q, const std::vector<int>& frames,
                    const std::optional<In3<T>>& pose_bar,
                    const std::optional<In3<T>>& velocity_bar,
                    const std::optional<In3<T>>& acceleration_bar, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& a, ReferenceFrame reference, bool release_gil) {
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(a, b.robots(), b.nv(), "a");
                    require_shape(q, b.robots(), b.nq(), "q");
                    const auto check_bar = [&](const std::optional<In3<T>>& bar, std::size_t width,
                                               const char* name) {
                        require(!bar
                                || (bar->shape(0) == b.robots() && bar->shape(1) == frames.size()
                                    && bar->shape(2) == width),
                            std::string(name) + " must have shape (batch, frames, "
                                + std::to_string(width) + ")");
                    };
                    check_bar(pose_bar, 6, "pose_bar");
                    check_bar(velocity_bar, 6, "velocity_bar");
                    check_bar(acceleration_bar, 6, "acceleration_bar");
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
                            v_bar.data(), a_bar.data(), reference);
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "q"_a, "frames"_a, "pose_bar"_a = none, "velocity_bar"_a = none,
                "acceleration_bar"_a = none, "v"_a = none, "a"_a = none, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true,
                "Analytical cotangents of frame_kinematics in `reference`, each given bar (batch, "
                "frames, 6), a pose's on its local twist: (q_bar, v_bar, a_bar), each (batch, "
                "nv).");
            sub.def(
                "frame_jacobian",
                [](B& b, const In2<T>& q, const std::vector<int>& frames, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    FramesMatOut<T> J(b, frames.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_jvp(b.model(), b.workspace, pq,
                            static_cast<const T*>(nullptr), frames.data(),
                            static_cast<int>(frames.size()), J.data(), static_cast<T*>(nullptr),
                            reference);
                    });
                    return J.object;
                },
                "workspace"_a, "q"_a, "frames"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "release_gil"_a = true,
                "Several frames' Jacobians in `reference` in one support pass, (batch, frames, 6, "
                "nv).");
            sub.def(
                "frame_velocity_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, const std::vector<int>& frames,
                    ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    FramesMatOut<T> dv_dq(b, frames.size(), 6, b.nv()),
                        dv_dv(b, frames.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_velocity_derivatives(b.model(), b.workspace, pq, pv,
                            frames.data(), static_cast<int>(frames.size()), dv_dq.data(),
                            dv_dv.data(), static_cast<T*>(nullptr), reference);
                    });
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "workspace"_a, "q"_a, "v"_a, "frames"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "release_gil"_a = true,
                "Dense velocity derivatives (dV/dq, dV/dv) of several frames, each (batch, frames, "
                "6, nv).");
            sub.def(
                "frame_acceleration_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, int frame,
                    ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    MatOut<T> da_dq(b, 6, b.nv(), false), da_dv(b, 6, b.nv(), false),
                        da_da(b, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_acceleration_derivatives(b.model(), b.workspace, pq, pv, pa,
                            frame, da_dq.data(), da_dv.data(), da_da.data(),
                            static_cast<T*>(nullptr), reference);
                    });
                    return nb::make_tuple(da_dq.object, da_dv.object, da_da.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "frame"_a,
                "reference"_a = ReferenceFrame::Local, nb::kw_only(), "release_gil"_a = true,
                "Dense acceleration derivatives (dA/dq, dA/dv, dA/da) of a frame, each (batch, 6, "
                "nv).");
            sub.def(
                "frame_acceleration_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    const std::vector<int>& frames, ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    FramesMatOut<T> da_dq(b, frames.size(), 6, b.nv()),
                        da_dv(b, frames.size(), 6, b.nv()), da_da(b, frames.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_acceleration_derivatives(b.model(), b.workspace, pq, pv, pa,
                            frames.data(), static_cast<int>(frames.size()), da_dq.data(),
                            da_dv.data(), da_da.data(), static_cast<T*>(nullptr), reference);
                    });
                    return nb::make_tuple(da_dq.object, da_dv.object, da_da.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "frames"_a,
                "reference"_a = ReferenceFrame::Local, nb::kw_only(), "release_gil"_a = true,
                "Dense acceleration derivatives (dA/dq, dA/dv, dA/da) of several frames, each "
                "(batch, frames, 6, nv).");
            sub.def(
                "frame_jacobian_vjp",
                [](B& b, const In2<T>& q, int frame, const JacobianIn<T>& jacobian_bar,
                    ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const JacobianColumns<T> columns(b, jacobian_bar, "jacobian_bar");
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_vjp(b.model(), b.workspace, pq, frame, columns.data(),
                            q_bar.data(), reference);
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "frame"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true,
                "The q cotangent (batch, nv) of a frame's Jacobian in `reference`, for a "
                "cotangent (batch, 6, nv) on it, without any second-order tensor.");
            sub.def(
                "frame_jacobian_vjp",
                [](B& b, const In2<T>& q, const std::vector<int>& frames,
                    const Jacobian4In<T>& jacobian_bar, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const FramesJacobianColumns<T> columns(
                        b, frames.size(), jacobian_bar, "jacobian_bar");
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_vjp(b.model(), b.workspace, pq, frames.data(),
                            static_cast<int>(frames.size()), columns.data(), q_bar.data(),
                            reference);
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "frames"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true,
                "The q cotangent (batch, nv) of several frames' Jacobians in `reference`, for a "
                "cotangent (batch, frames, 6, nv).");
            sub.def(
                "body_jacobian",
                [](B& b, const In2<T>& q, const std::vector<int>& bodies, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    FramesMatOut<T> J(b, bodies.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_jvp(b.model(), b.workspace, pq,
                            static_cast<const T*>(nullptr), bodies.data(),
                            static_cast<int>(bodies.size()), J.data(), static_cast<T*>(nullptr),
                            reference);
                    });
                    return J.object;
                },
                "workspace"_a, "q"_a, "bodies"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "release_gil"_a = true,
                "Several bodies' Jacobians in `reference` in one support pass, (batch, bodies, 6, "
                "nv).");
            sub.def(
                "body_jacobian_vjp",
                [](B& b, const In2<T>& q, int body, const JacobianIn<T>& jacobian_bar,
                    ReferenceFrame reference, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const JacobianColumns<T> columns(b, jacobian_bar, "jacobian_bar");
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_vjp(b.model(), b.workspace, pq, body, columns.data(),
                            q_bar.data(), reference);
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "body"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true,
                "The q cotangent (batch, nv) of a body's Jacobian in `reference`, for a cotangent "
                "(batch, 6, nv) on it, without any second-order tensor.");
            sub.def(
                "body_jacobian_vjp",
                [](B& b, const In2<T>& q, const std::vector<int>& bodies,
                    const Jacobian4In<T>& jacobian_bar, ReferenceFrame reference,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const FramesJacobianColumns<T> columns(
                        b, bodies.size(), jacobian_bar, "jacobian_bar");
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_vjp(b.model(), b.workspace, pq, bodies.data(),
                            static_cast<int>(bodies.size()), columns.data(), q_bar.data(),
                            reference);
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "bodies"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "release_gil"_a = true,
                "The q cotangent (batch, nv) of several bodies' Jacobians in `reference`, for a "
                "cotangent (batch, bodies, 6, nv).");
            sub.def(
                "frame_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, int frame, ReferenceFrame reference,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    MatOut<T> J(b, 6, b.nv(), false), dJ(rows, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_jvp(b.model(), b.workspace, pq, dq.data(), frame,
                            J.data(), dJ.data(), reference, tangent_group);
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "frame"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "tangent_group"_a = 1,
                "release_gil"_a = true,
                "A frame's Jacobians in `reference` and their tangents along dq, each (batch, 6, "
                "nv).");
            sub.def(
                "frame_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, const std::vector<int>& frames,
                    ReferenceFrame reference, int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    FramesMatOut<T> J(b, frames.size(), 6, b.nv()),
                        dJ(rows, frames.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::frame_jacobian_jvp(b.model(), b.workspace, pq, dq.data(),
                            frames.data(), static_cast<int>(frames.size()), J.data(), dJ.data(),
                            reference, tangent_group);
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "frames"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "tangent_group"_a = 1,
                "release_gil"_a = true,
                "Several frames' Jacobians in `reference` and their tangents along dq, each "
                "(batch, frames, 6, nv).");
            sub.def(
                "body_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, int body, ReferenceFrame reference,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    MatOut<T> J(b, 6, b.nv(), false), dJ(rows, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_jvp(b.model(), b.workspace, pq, dq.data(), body,
                            J.data(), dJ.data(), reference, tangent_group);
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "body"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "tangent_group"_a = 1,
                "release_gil"_a = true,
                "A body's Jacobians in `reference` and their tangents along dq, each (batch, 6, "
                "nv).");
            sub.def(
                "body_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, const std::vector<int>& bodies,
                    ReferenceFrame reference, int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    FramesMatOut<T> J(b, bodies.size(), 6, b.nv()),
                        dJ(rows, bodies.size(), 6, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::body_jacobian_jvp(b.model(), b.workspace, pq, dq.data(),
                            bodies.data(), static_cast<int>(bodies.size()), J.data(), dJ.data(),
                            reference, tangent_group);
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "bodies"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "tangent_group"_a = 1,
                "release_gil"_a = true,
                "Several bodies' Jacobians in `reference` and their tangents along dq, each "
                "(batch, bodies, 6, nv).");
            sub.def(
                "center_of_mass_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& a, const std::optional<In2<T>>& dv,
                    const std::optional<In2<T>>& da, int tangent_group,
                    bool release_gil) -> nb::object {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    require(!a || v, "center_of_mass_jvp needs v when a is given");
                    const T* pq = input(b, q, b.nq(), "q");
                    if (!v && tangent_group == 1) {
                        const T* pdq = input(b, dq, b.nv(), "dq");
                        Vec3Out<T> com(b), dcom(b);
                        run_native(b.mutex, release_gil, [&] {
                            simd::center_of_mass(
                                b.model(), b.workspace, pq, pdq, com.data(), dcom.data());
                        });
                        return nb::make_tuple(com.object, dcom.object);
                    }
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    require_shape(dq, rows, b.nv(), "dq");
                    const T* pv = v ? input(b, *v, b.nv(), "v") : nullptr;
                    const T* pa = a ? input(b, *a, b.nv(), "a") : nullptr;
                    if (dv) {
                        require_shape(*dv, rows, b.nv(), "dv");
                    }
                    if (da) {
                        require_shape(*da, rows, b.nv(), "da");
                    }
                    VecOut<T> com(b, 3);
                    VecOut<T> dcom(rows, 3);
                    if (!v) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::center_of_mass_jvp(b.model(), b.workspace, pq,
                                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
                                dq.data(), static_cast<const T*>(nullptr),
                                static_cast<const T*>(nullptr), com.data(), dcom.data(),
                                static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                                static_cast<T*>(nullptr), static_cast<T*>(nullptr), tangent_group);
                        });
                        return nb::make_tuple(com.object, dcom.object);
                    }
                    VecOut<T> vel(b, 3);
                    VecOut<T> dvel(rows, 3);
                    if (!a) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::center_of_mass_jvp(b.model(), b.workspace, pq, pv,
                                static_cast<const T*>(nullptr), dq.data(),
                                dv ? dv->data() : static_cast<const T*>(nullptr),
                                static_cast<const T*>(nullptr), com.data(), dcom.data(), vel.data(),
                                dvel.data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                                tangent_group);
                        });
                        return nb::make_tuple(nb::make_tuple(com.object, vel.object),
                            nb::make_tuple(dcom.object, dvel.object));
                    }
                    VecOut<T> acc(b, 3);
                    VecOut<T> dacc(rows, 3);
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jvp(b.model(), b.workspace, pq, pv, pa, dq.data(),
                            dv ? dv->data() : static_cast<const T*>(nullptr),
                            da ? da->data() : static_cast<const T*>(nullptr), com.data(),
                            dcom.data(), vel.data(), dvel.data(), acc.data(), dacc.data(),
                            tangent_group);
                    });
                    return nb::make_tuple(nb::make_tuple(com.object, vel.object, acc.object),
                        nb::make_tuple(dcom.object, dvel.object, dacc.object));
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "v"_a = nb::none(), "a"_a = nb::none(),
                "dv"_a = nb::none(), "da"_a = nb::none(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "(com, dcom) or ((com, vel[, acc]), (dcom, dvel[, dacc])) along (dq[, dv[, da]]).");
            sub.def(
                "center_of_mass_jacobian_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    MatOut<T> J(b, 3, b.nv(), false), dJ(rows, 3, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jacobian_jvp(b.model(), b.workspace, pq, dq.data(),
                            J.data(), dJ.data(), tangent_group);
                    });
                    return nb::make_tuple(J.object, dJ.object);
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "Center-of-mass Jacobians and their tangents along dq, each (batch, 3, nv).");
            sub.def(
                "center_of_mass_jacobian_vjp",
                [](B& b, const In2<T>& q, const JacobianIn<T>& jacobian_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const JacobianColumns<T> columns(b, jacobian_bar, "jacobian_bar", 3);
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_jacobian_vjp(
                            b.model(), b.workspace, pq, columns.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "jacobian_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "The q cotangent (batch, nv) of the center-of-mass Jacobian, for a cotangent "
                "(batch, 3, nv) on it, without any second-order tensor.");
            sub.def(
                "center_of_mass_vjp",
                [](B& b, const In2<T>& q, const In2<T>& com_bar, bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(com_bar, b.robots(), 3, "com_bar");
                    VecOut<T> q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_vjp(
                            b.model(), b.workspace, q.data(), com_bar.data(), q_bar.data());
                    });
                    return q_bar.object;
                },
                "workspace"_a, "q"_a, "com_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "J_com(q)^T com_bar for a (batch, 3) cotangent, without assembling the Jacobian.");
            sub.def(
                "center_of_mass_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const std::optional<In2<T>>& com_bar,
                    const std::optional<In2<T>>& velocity_bar, bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(v, b.robots(), b.nv(), "v");
                    if (com_bar) {
                        require_shape(*com_bar, b.robots(), 3, "com_bar");
                    }
                    if (velocity_bar) {
                        require_shape(*velocity_bar, b.robots(), 3, "velocity_bar");
                    }
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_vjp(b.model(), b.workspace, q.data(), v.data(),
                            com_bar ? com_bar->data() : nullptr,
                            velocity_bar ? velocity_bar->data() : nullptr, q_bar.data(),
                            v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "com_bar"_a = nb::none(),
                "velocity_bar"_a = nb::none(), nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar) cotangents of (com, com_velocity) in (q, v).");
            sub.def(
                "center_of_mass_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    const std::optional<In2<T>>& com_bar, const std::optional<In2<T>>& velocity_bar,
                    const std::optional<In2<T>>& acceleration_bar, bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(a, b.robots(), b.nv(), "a");
                    if (com_bar) {
                        require_shape(*com_bar, b.robots(), 3, "com_bar");
                    }
                    if (velocity_bar) {
                        require_shape(*velocity_bar, b.robots(), 3, "velocity_bar");
                    }
                    if (acceleration_bar) {
                        require_shape(*acceleration_bar, b.robots(), 3, "acceleration_bar");
                    }
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::center_of_mass_vjp(b.model(), b.workspace, q.data(), v.data(),
                            a.data(), com_bar ? com_bar->data() : nullptr,
                            velocity_bar ? velocity_bar->data() : nullptr,
                            acceleration_bar ? acceleration_bar->data() : nullptr, q_bar.data(),
                            v_bar.data(), a_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "com_bar"_a = nb::none(),
                "velocity_bar"_a = nb::none(), "acceleration_bar"_a = nb::none(), nb::kw_only(),
                "release_gil"_a = true,
                "(q_bar, v_bar, a_bar) cotangents of (com, com_velocity, com_acceleration) in "
                "(q, v, a).");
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
                                external_forces_data(b, external_forces, "external_forces"),
                                forces..., y_out.data());
                        });
                    });
                    return y_out.object;
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "articulus::nonlinear_effects for every robot: RNEA at a=0.");
            sub.def(
                "nonlinear_effects_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, int tangent_group,
                    bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_dv = input(b, dv, b.nv(), "dv");
                        VecOut<T> y_out(b, b.nv());
                        VecOut<T> dy_out(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, contact_force_tangents, b.robots());
                        run_native(b.mutex, release_gil, [&] {
                            contact.call([&](const auto&... forces) {
                                simd::nonlinear_effects_jvp(b.model(), b.workspace, pq, p_v, p_dq,
                                    p_dv,
                                    external_forces_data(b, external_forces, "external_forces"),
                                    forces..., y_out.data(), dy_out.data());
                            });
                        });
                        return nb::make_tuple(y_out.object, dy_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> y_out(b, b.nv());
                    VecOut<T> dy_out(rows, b.nv());
                    ContactArguments<T> contact(contacts, contact_forces, contact_force_tangents,
                        b.robots(), static_cast<std::size_t>(tangent_group));
                    auto group
                        = articulus::TangentGroup<T>(tangent_group)
                              .with_dq(p_dq)
                              .with_dv(p_dv)
                              .with_contact_forces(contact ? contact.forces.tangents : nullptr);
                    const auto* c_ptr = contact ? &contact.forces : nullptr;
                    run_native(b.mutex, release_gil, [&] {
                        simd::nonlinear_effects_jvp(b.model(), b.workspace, pq, p_v, group,
                            external_forces_data(b, external_forces, "external_forces"),
                            y_out.data(), dy_out.data(), c_ptr);
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "contact_force_tangents"_a = none, "tangent_group"_a = 1, "release_gil"_a = true,
                "h and its tangent along (delta q,delta v).");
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
                                external_forces_data(b, external_forces, "external_forces"),
                                forces..., y_out.data(), q_bar_out.data(), v_bar_out.data());
                        });
                    });
                    return contact
                        ? nb::make_tuple(
                              y_out.object, q_bar_out.object, v_bar_out.object, lambda_bar->object)
                        : nb::make_tuple(y_out.object, q_bar_out.object, v_bar_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "y_bar"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "h and the cotangents of y_bar in (q, v).");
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
                "coriolis_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_dv = input(b, dv, b.nv(), "dv");
                        const T* p_dx = input(b, dx, b.nv(), "dx");
                        VecOut<T> y_out(b, b.nv());
                        VecOut<T> dy_out(b, b.nv());
                        run_native(b.mutex, release_gil, [&] {
                            simd::coriolis_matvec_jvp(b.model(), b.workspace, pq, p_v, p_x, p_dq,
                                p_dv, p_dx, y_out.data(), dy_out.data());
                        });
                        return nb::make_tuple(y_out.object, dy_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const T* p_dx = group_input(b, tangent_group, dx, b.nv(), "dx");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> y_out(b, b.nv()), dy_out(rows, b.nv());
                    auto group = articulus::TangentGroup<T>(tangent_group)
                                     .with_dq(p_dq)
                                     .with_dv(p_dv)
                                     .with_dx(p_dx);
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matvec_jvp(b.model(), b.workspace, pq, p_v, p_x, group,
                            y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "y=Cx and its tangent along (delta q,delta v,delta x).");
            sub.def(
                "coriolis_transpose_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_dv = input(b, dv, b.nv(), "dv");
                        const T* p_dx = input(b, dx, b.nv(), "dx");
                        VecOut<T> y_out(b, b.nv());
                        VecOut<T> dy_out(b, b.nv());
                        run_native(b.mutex, release_gil, [&] {
                            simd::coriolis_transpose_matvec_jvp(b.model(), b.workspace, pq, p_v,
                                p_x, p_dq, p_dv, p_dx, y_out.data(), dy_out.data());
                        });
                        return nb::make_tuple(y_out.object, dy_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const T* p_dx = group_input(b, tangent_group, dx, b.nv(), "dx");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> y_out(b, b.nv()), dy_out(rows, b.nv());
                    auto group = articulus::TangentGroup<T>(tangent_group)
                                     .with_dq(p_dq)
                                     .with_dv(p_dv)
                                     .with_dx(p_dx);
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_transpose_matvec_jvp(b.model(), b.workspace, pq, p_v, p_x,
                            group, y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "y=C^{T}x and its tangent along (delta q,delta v,delta x).");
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
                "y = C x and the cotangents of y_bar in (q, v, x); x_bar = C^T y_bar.");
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
                "y = C^T x and the cotangents of y_bar: since y_bar . (C^T x) = x . (C y_bar), "
                "this is coriolis_matvec_vjp with x and y_bar swapped, and x_bar = C y_bar.");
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
                "centroidal_momentum_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_dv = input(b, dv, b.nv(), "dv");
                        VecOut<T> h_out(b, 6);
                        VecOut<T> dh_out(b, 6);
                        run_native(b.mutex, release_gil, [&] {
                            simd::centroidal_momentum_jvp(b.model(), b.workspace, pq, p_v, p_dq,
                                p_dv, h_out.data(), dh_out.data());
                        });
                        return nb::make_tuple(h_out.object, dh_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> h_out(b, 6), dh_out(rows, 6);
                    auto group
                        = articulus::TangentGroup<T>(tangent_group).with_dq(p_dq).with_dv(p_dv);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum_jvp(
                            b.model(), b.workspace, pq, p_v, group, h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "h=A_Gv and its tangent along (delta q,delta v), closed form.");
            sub.def(
                "centroidal_map_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& dq, const In2<T>& dx,
                    int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_x = input(b, x, b.nv(), "x");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_dx = input(b, dx, b.nv(), "dx");
                        VecOut<T> h_out(b, 6);
                        VecOut<T> dh_out(b, 6);
                        run_native(b.mutex, release_gil, [&] {
                            simd::centroidal_map_matvec_jvp(b.model(), b.workspace, pq, p_x, p_dq,
                                p_dx, h_out.data(), dh_out.data());
                        });
                        return nb::make_tuple(h_out.object, dh_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dx = group_input(b, tangent_group, dx, b.nv(), "dx");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> h_out(b, 6), dh_out(rows, 6);
                    auto group
                        = articulus::TangentGroup<T>(tangent_group).with_dq(p_dq).with_dx(p_dx);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_matvec_jvp(
                            b.model(), b.workspace, pq, p_x, group, h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "h = A_G x and its tangent along (dq, dx): dA_G(q, dq) x + A_G dx.");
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
                "h = A_G v and the cotangents of h_bar (6 values): q_bar and v_bar = A_G^T h_bar.");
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
                "h = A_G x and the cotangents of h_bar: q_bar and x_bar = A_G^T h_bar.");
            sub.def(
                "centroidal_map_transpose_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, const In2<T>& f, const In2<T>& df,
                    int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_f = input(b, f, 6, "f");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_df = input(b, df, 6, "df");
                        VecOut<T> y_out(b, b.nv());
                        VecOut<T> dy_out(b, b.nv());
                        run_native(b.mutex, release_gil, [&] {
                            simd::centroidal_map_transpose_matvec_jvp(b.model(), b.workspace, pq,
                                p_dq, p_f, p_df, y_out.data(), dy_out.data());
                        });
                        return nb::make_tuple(y_out.object, dy_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_df = group_input(b, tangent_group, df, 6, "df");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> y_out(b, b.nv()), dy_out(rows, b.nv());
                    auto group
                        = articulus::TangentGroup<T>(tangent_group).with_dq(p_dq).with_df(p_df);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_transpose_matvec_jvp(
                            b.model(), b.workspace, pq, p_f, group, y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "dq"_a, "f"_a, "df"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "y = A_G^T f and its tangent along (dq, df): dA_G(q, dq)^T f + A_G^T df.");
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
                "y = A_G^T f and the cotangents of y_bar: q_bar and f_bar = A_G y_bar (6 values).");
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
                "centroidal_momentum_time_variation_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& da, int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_a = input(b, a, b.nv(), "a");
                    if (tangent_group == 1) {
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
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const T* p_da = group_input(b, tangent_group, da, b.nv(), "da");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> dh_out(b, 6), ddh_out(rows, 6);
                    auto group = articulus::TangentGroup<T>(tangent_group)
                                     .with_dq(p_dq)
                                     .with_dv(p_dv)
                                     .with_da(p_da);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_momentum_time_variation_jvp(b.model(), b.workspace, pq,
                            p_v, p_a, group, dh_out.data(), ddh_out.data());
                    });
                    return nb::make_tuple(dh_out.object, ddh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "dot h and its tangent along (delta q,delta v,delta a), closed form "
                "through RNEA's tangents.");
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
                "release_gil"_a = true, "dh and the cotangents of dh_bar (6 values) in (q, v, a).");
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
                "centroidal_map_time_variation_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& x, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dx, int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_x = input(b, x, b.nv(), "x");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_dv = input(b, dv, b.nv(), "dv");
                        const T* p_dx = input(b, dx, b.nv(), "dx");
                        VecOut<T> h_out(b, 6);
                        VecOut<T> dh_out(b, 6);
                        run_native(b.mutex, release_gil, [&] {
                            simd::centroidal_map_time_variation_matvec_jvp(b.model(), b.workspace,
                                pq, p_v, p_x, p_dq, p_dv, p_dx, h_out.data(), dh_out.data());
                        });
                        return nb::make_tuple(h_out.object, dh_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const T* p_dx = group_input(b, tangent_group, dx, b.nv(), "dx");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> h_out(b, 6), dh_out(rows, 6);
                    auto group = articulus::TangentGroup<T>(tangent_group)
                                     .with_dq(p_dq)
                                     .with_dv(p_dv)
                                     .with_dx(p_dx);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_matvec_jvp(b.model(), b.workspace, pq,
                            p_v, p_x, group, h_out.data(), dh_out.data());
                    });
                    return nb::make_tuple(h_out.object, dh_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "h=dot A_G(q,v)x and its tangent along (delta q,delta v,delta x), "
                "second order in q with no second-order tensor.");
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
                "h = dA_G(q, v) x and the cotangents of h_bar (6 values) in (q, v, x); "
                "x_bar = dA_G^T h_bar.");
            sub.def(
                "centroidal_map_time_variation_transpose_matvec_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    const In2<T>& f, const In2<T>& df, int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* p_v = input(b, v, b.nv(), "v");
                    const T* p_f = input(b, f, 6, "f");
                    if (tangent_group == 1) {
                        const T* p_dq = input(b, dq, b.nv(), "dq");
                        const T* p_dv = input(b, dv, b.nv(), "dv");
                        const T* p_df = input(b, df, 6, "df");
                        VecOut<T> y_out(b, b.nv());
                        VecOut<T> dy_out(b, b.nv());
                        run_native(b.mutex, release_gil, [&] {
                            simd::centroidal_map_time_variation_transpose_matvec_jvp(b.model(),
                                b.workspace, pq, p_v, p_dq, p_dv, p_f, p_df, y_out.data(),
                                dy_out.data());
                        });
                        return nb::make_tuple(y_out.object, dy_out.object);
                    }
                    const T* p_dq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* p_dv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const T* p_df = group_input(b, tangent_group, df, 6, "df");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> y_out(b, b.nv()), dy_out(rows, b.nv());
                    auto group = articulus::TangentGroup<T>(tangent_group)
                                     .with_dq(p_dq)
                                     .with_dv(p_dv)
                                     .with_df(p_df);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_transpose_matvec_jvp(b.model(),
                            b.workspace, pq, p_v, p_f, group, y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(y_out.object, dy_out.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, "f"_a, "df"_a, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "y=dot A_G(q,v)^{T}f and its tangent along (delta q,delta v,delta f).");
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
                "y = dA_G^T f and the cotangents of y_bar: "
                "centroidal_map_time_variation_matvec_vjp with f and y_bar swapped, and "
                "f_bar = dA_G y_bar (6 values).");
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
                "Coriolis matrices, shape (batch, nv, nv).");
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
                "Centroidal maps, shape (batch, 6, nv), angular rows first; with v, (maps, the "
                "(batch, 6, 6) inertias at the centers of mass, the (batch, 6) momenta).");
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
                "Time variations of the centroidal map, shape (batch, 6, nv).");
            sub.def(
                "centroidal_map_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, const std::optional<In2<T>>& v,
                    const std::optional<In2<T>>& dv, int tangent_group,
                    bool release_gil) -> nb::object {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    require(!dv || v, "centroidal_map_jvp needs v when dv is given");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    MatOut<T> map(b, 6, b.nv(), false), dmap(rows, 6, b.nv(), false);
                    if (!v) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::centroidal_map_jvp(b.model(), b.workspace, pq, dq.data(),
                                map.data(), dmap.data(), static_cast<T*>(nullptr),
                                static_cast<T*>(nullptr), tangent_group);
                        });
                        return nb::make_tuple(map.object, dmap.object);
                    }
                    const T* pv = input(b, *v, b.nv(), "v");
                    const std::vector<T> zero(dv ? 0 : b.nv() * rows, T(0));
                    if (dv) {
                        require_shape(*dv, rows, b.nv(), "dv");
                    }
                    const T* pdv = dv ? dv->data() : zero.data();
                    MatOut<T> inertia(b, 6, 6, true), dinertia(rows, 6, 6, true);
                    VecOut<T> momentum(b, 6);
                    Owned<T> dmomentum(rows * 6);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_jvp(b.model(), b.workspace, pq, dq.data(), map.data(),
                            dmap.data(), inertia.data(), dinertia.data(), tangent_group);
                        if (tangent_group > 1) {
                            articulus::TangentGroup<T> group;
                            group.count = tangent_group;
                            group.dq = dq.data();
                            group.dv = pdv;
                            simd::centroidal_momentum_jvp(b.model(), b.workspace, pq, pv, group,
                                momentum.data(), dmomentum.data());
                        } else {
                            simd::centroidal_momentum_jvp(b.model(), b.workspace, pq, pv, dq.data(),
                                pdv, momentum.data(), dmomentum.data());
                        }
                    });
                    return nb::make_tuple(
                        nb::make_tuple(map.object, inertia.object, momentum.object),
                        nb::make_tuple(
                            dmap.object, dinertia.object, make_matrix(dmomentum, rows, 6, false)));
                },
                "workspace"_a, "q"_a, "dq"_a, "v"_a = none, "dv"_a = none, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "(A, dA), each (batch, 6, nv), dA the tangent of the centroidal map along dq; with "
                "v, ((A, inertia, momentum), their tangents) of centroidal_map(q, v) along "
                "(dq, dv), dv zero when None.");
            sub.def(
                "centroidal_map_vjp",
                [](B& b, const In2<T>& q, const std::optional<JacobianIn<T>>& map_bar,
                    const std::optional<In2<T>>& v, const std::optional<In3<T>>& inertia_bar,
                    const std::optional<In2<T>>& momentum_bar, bool release_gil) -> nb::object {
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(momentum_bar, b.robots(), 6, "momentum_bar");
                    require(!momentum_bar || v, "momentum_bar needs v");
                    require(!inertia_bar
                            || (inertia_bar->shape(0) == b.robots() && inertia_bar->shape(1) == 6
                                && inertia_bar->shape(2) == 6),
                        "inertia_bar must have shape (batch, 6, 6)");
                    const T* pq = input(b, q, b.nq(), "q");
                    std::optional<JacobianColumns<T>> columns;
                    if (map_bar) {
                        columns.emplace(b, *map_bar, "map_bar");
                    }
                    VecOut<T> q_bar(b, b.nv());
                    const bool with_v = v.has_value();
                    VecOut<T> v_bar(b, with_v ? b.nv() : 0);
                    std::vector<T> momentum_q_bar(momentum_bar ? b.nv() * b.robots() : 0);
                    std::vector<T> momentum(momentum_bar ? 6 * b.robots() : 0);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_vjp(b.model(), b.workspace, pq,
                            columns ? columns->data() : nullptr,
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
                "q_bar (batch, nv) of the centroidal map for a (batch, 6, nv) cotangent; with v, "
                "(q_bar, v_bar) of centroidal_map(q, v) for cotangents on its (map, inertia, "
                "momentum), inertia_bar (batch, 6, 6) and momentum_bar (batch, 6). Any cotangent "
                "may be None.");
            sub.def(
                "centroidal_map_time_variation_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(dq, rows, b.nv(), "dq");
                    require_shape(dv, rows, b.nv(), "dv");
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> rate(b, 6, b.nv(), false), drate(rows, 6, b.nv(), false);
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_jvp(b.model(), b.workspace, pq,
                            v.data(), dq.data(), dv.data(), rate.data(), drate.data(),
                            tangent_group);
                    });
                    return nb::make_tuple(rate.object, drate.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "(dA, its tangent along (dq, dv)), each (batch, 6, nv), in one pass.");
            sub.def(
                "centroidal_map_time_variation_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const JacobianIn<T>& map_rate_bar,
                    bool release_gil) {
                    require_shape(v, b.robots(), b.nv(), "v");
                    const T* pq = input(b, q, b.nq(), "q");
                    const JacobianColumns<T> columns(b, map_rate_bar, "map_rate_bar");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::centroidal_map_time_variation_vjp(b.model(), b.workspace, pq,
                            v.data(), columns.data(), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "map_rate_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "(q_bar, v_bar), each (batch, nv), for a (batch, 6, nv) cotangent on dA, in one "
                "pass.");
            sub.def(
                "coriolis_matrix_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(dq, rows, b.nv(), "dq");
                    require_shape(dv, rows, b.nv(), "dv");
                    const T* pq = input(b, q, b.nq(), "q");
                    MatOut<T> C(b, b.nv(), b.nv(), true), dC(rows, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matrix_jvp(b.model(), b.workspace, pq, v.data(), dq.data(),
                            dv.data(), C.data(), dC.data(), tangent_group);
                    });
                    return nb::make_tuple(C.object, dC.object);
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "(C, dC), each (batch, nv, nv): the Coriolis matrices and their tangents along "
                "(dq, dv), in one pass.");
            sub.def(
                "coriolis_matrix_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In3<T>& C_bar, bool release_gil) {
                    require_shape(v, b.robots(), b.nv(), "v");
                    require(C_bar.shape(0) == b.robots() && C_bar.shape(1) == b.nv()
                            && C_bar.shape(2) == b.nv(),
                        "C_bar must have shape (batch, nv, nv)");
                    const T* pq = input(b, q, b.nq(), "q");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::coriolis_matrix_vjp(b.model(), b.workspace, pq, v.data(),
                            C_bar.data(), q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "C_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar), each (batch, nv), the gradients of sum(C_bar * C(q, v)), in one "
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
                "(dh_dq, dhdot_dq, dhdot_dv, dhdot_da), each (batch, 6, nv).");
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
                "g(q) of every robot, shape (batch, nv).");
            sub.def(
                "generalized_gravity_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, int tangent_group, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    if (tangent_group == 1) {
                        require_shape(dq, b.robots(), b.nv(), "dq");
                        VecOut<T> g(b, b.nv()), dg(b, b.nv());
                        run_native(b.mutex, release_gil, [&] {
                            simd::generalized_gravity_jvp(
                                b.model(), b.workspace, pq, dq.data(), g.data(), dg.data());
                        });
                        return nb::make_tuple(g.object, dg.object);
                    }
                    const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    VecOut<T> g(b, b.nv()), dg(rows, b.nv());
                    auto group = articulus::TangentGroup<T>(tangent_group).with_dq(pdq);
                    run_native(b.mutex, release_gil, [&] {
                        simd::generalized_gravity_jvp(
                            b.model(), b.workspace, pq, group, g.data(), dg.data());
                    });
                    return nb::make_tuple(g.object, dg.object);
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "(g, dg), each (batch, nv): g(q) and its tangent along dq.");
            sub.def(
                "generalized_gravity_vjp",
                [](B& b, const In2<T>& q, const In2<T>& g_bar, bool release_gil) {
                    require_shape(g_bar, b.robots(), b.nv(), "g_bar");
                    const T* pq = input(b, q, b.nq(), "q");
                    VecOut<T> g(b, b.nv()), q_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::generalized_gravity_vjp(
                            b.model(), b.workspace, pq, g_bar.data(), g.data(), q_bar.data());
                    });
                    return nb::make_tuple(g.object, q_bar.object);
                },
                "workspace"_a, "q"_a, "g_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(g, q_bar), each (batch, nv): g(q) and the gradient of g_bar . g(q).");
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
                "(batch, nv), energy_bar ones when None.");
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
                "gradients (batch, nv), energy_bar ones when None.");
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
                "The stacked contact Jacobian of every robot, (batch, force_dimension, nv).");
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
                "Coordinate arrays (batch, n), contact arrays (batch, force_dimension), Jc^T "
                "lambda of every robot.");
            sub.def(
                "contact_jacobian_transpose_matvec_jvp",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& dq, const In2<T>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, int tangent_group,
                    const nb::object& param_tangents, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    require_shape(dq, rows, b.nv(), "dq");
                    const std::size_t m = static_cast<std::size_t>(contacts.force_dimension());
                    require_shape(contact_forces, b.robots(), m, "contact_forces");
                    require_shape(contact_force_tangents, rows, m, "contact_force_tangents");
                    articulus::ContactForces<T> cf { &contacts, contact_forces.data(),
                        contact_force_tangents ? contact_force_tangents->data() : nullptr };
                    HostParameterTangents<T> params(param_tangents, rows, b.bodies(), b.nv(), true);
                    VecOut<T> y(b, b.nv());
                    Owned<T> dy(rows * b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        if (params.active()) {
                            auto group = articulus::TangentGroup<T>(tangent_group)
                                             .with_dq(dq.data())
                                             .with_contact_forces(cf.tangents)
                                             .with_parameters(params.get());
                            simd::contact_jacobian_transpose_matvec_jvp(
                                b.model(), b.workspace, cf, pq, group, y.data(), dy.data());
                        } else {
                            simd::contact_jacobian_transpose_matvec_jvp(b.model(), b.workspace, cf,
                                pq, dq.data(), y.data(), dy.data(), tangent_group);
                        }
                    });
                    return nb::make_tuple(y.object, make_matrix(dy, rows, b.nv(), false));
                },
                "workspace"_a, "contacts"_a, "q"_a, "dq"_a, "contact_forces"_a, nb::kw_only(),
                "contact_force_tangents"_a = none, "tangent_group"_a = 1, "param_tangents"_a = none,
                "release_gil"_a = true,
                "Coordinate arrays (batch, n), contact arrays (batch, force_dimension), (y, dy).");
            sub.def(
                "contact_jacobian_transpose_matvec_vjp",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& y_bar, const In2<T>& contact_forces,
                    const nb::object& param_grads, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* py_bar = input(b, y_bar, b.nv(), "y_bar");
                    ContactArguments<T> contact(&contacts, std::optional<In2<T>>(contact_forces),
                        std::optional<In2<T>> { }, b.robots());
                    VecOut<T> y(b, b.nv()), q_bar(b, b.nv()),
                        lambda_bar(b, static_cast<std::size_t>(contacts.force_dimension()));
                    contact.forces.cotangents = lambda_bar.data();
                    HostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), b.nv(), true);
                    run_native(b.mutex, release_gil, [&] {
                        if (pgrads.active()) {
                            simd::contact_jacobian_transpose_matvec_vjp(b.model(), b.workspace,
                                contact.forces, pq, py_bar, y.data(), q_bar.data(), pgrads.get());
                        } else {
                            simd::contact_jacobian_transpose_matvec_vjp(b.model(), b.workspace,
                                contact.forces, pq, py_bar, y.data(), q_bar.data());
                        }
                    });
                    nb::object out = nb::make_tuple(y.object, q_bar.object, lambda_bar.object);
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "workspace"_a, "contacts"_a, "q"_a, "y_bar"_a, "contact_forces"_a, nb::kw_only(),
                "param_grads"_a = none, "release_gil"_a = true,
                "Coordinate arrays (batch, n), contact arrays (batch, force_dimension), (y, q_bar, "
                "lambda_bar[, param_grads]).");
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
                "Coordinate arrays (batch, n), contact arrays (batch, force_dimension), Jc a + dJc "
                "v of every robot.");
            sub.def(
                "contact_acceleration_jvp",
                [](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, const In2<T>& v,
                    const In2<T>& a, const In2<T>& dq, const In2<T>& dv, const In2<T>& da,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    require_shape(dq, rows, b.nv(), "dq");
                    require_shape(dv, rows, b.nv(), "dv");
                    require_shape(da, rows, b.nv(), "da");
                    const std::size_t m = static_cast<std::size_t>(contacts.force_dimension());
                    VecOut<T> r(b, m);
                    Owned<T> dr(rows * m);
                    run_native(b.mutex, release_gil, [&] {
                        simd::contact_acceleration_jvp(b.model(), b.workspace, contacts, pq, pv, pa,
                            dq.data(), dv.data(), da.data(), r.data(), dr.data(), tangent_group);
                    });
                    return nb::make_tuple(r.object, make_matrix(dr, rows, m, false));
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a,
                nb::kw_only(), "tangent_group"_a = 1, "release_gil"_a = true,
                "Coordinate arrays (batch, n), contact arrays (batch, force_dimension), (r, dr).");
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
                "Coordinate arrays (batch, n), contact arrays (batch, force_dimension), (r, q_bar, "
                "v_bar, a_bar).");

            // ---- constrained dynamics -----------------------------------------------------------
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
            // The settings, warm-started from `guess` ((batch, force_dimension), the output's
            // shape) copied into the forces' output when given.
            const auto with_guess = [](const B& b, const articulus::ContactSet<T>& contacts,
                                        const PyConstraintSettings* settings,
                                        const std::optional<In2<T>>& guess, T* output,
                                        const char* message) {
                auto s = constraint_settings<T>(settings);
                if (guess) {
                    const std::size_t rows = static_cast<std::size_t>(contacts.force_dimension());
                    require(guess->shape(0) == b.robots() && guess->shape(1) == rows, message);
                    std::copy(guess->data(), guess->data() + guess->size(), output);
                    s.warm_start = true;
                }
                return s;
            };
            // `shapes` opens each docstring.
            const auto bind_layout = [&](const char* shapes) {
                using Out = VecOut<T>;
                const auto name = [](const char* base) { return std::string(base); };
                sub.def(
                    name("constrained_aba").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces, bool keep_factors,
                        bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* r = refs(b, contacts, references);
                        const std::size_t fdim = rows_of(contacts);
                        Out a(b, b.nv()), lambda(b, fdim);
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        articulus::ConstraintResult<T> result;
                        if (!keep_factors) {
                            run_native(b.mutex, release_gil, [&] {
                                result = simd::constrained_aba(b.model(), b.workspace, contacts, pq,
                                    pv, ptau, s, a.data(), lambda.data(), r, wrenches);
                            });
                            return nb::make_tuple(
                                a.object, lambda.object, PyConstraintResult(result));
                        }
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        std::size_t packs { };
                        run_native(b.mutex, release_gil, [&] {
                            packs = direct ? DirectKept::packs(b.model(), contacts, b.workspace)
                                           : Kept::packs(b.model(), b.workspace);
                        });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        auto handle = std::make_unique<ConstrainedKeptFactorsHandle<T>>(entries,
                            packs, b.robots(), b.nv(), fdim, direct, b.parameter_version);
                        run_native(b.mutex, release_gil, [&] {
                            if (direct) {
                                DirectKept factors(b.model(), contacts, b.workspace,
                                    reinterpret_cast<typename DirectKept::pack_type*>(
                                        handle->storage.values));
                                result = simd::detail::direct_constrained_aba_keep_factors(
                                    b.model(), b.workspace, contacts, pq, pv, ptau, s, factors,
                                    a.data(), lambda.data(), r,
                                    simd::detail::ConstraintExternal<T> { wrenches });
                            } else {
                                Kept factors(b.model(), b.workspace,
                                    reinterpret_cast<typename Kept::pack_type*>(
                                        handle->storage.values));
                                result = simd::detail::constrained_aba_keep_factors(b.model(),
                                    b.workspace, contacts, pq, pv, ptau, s, factors, a.data(),
                                    lambda.data(), r,
                                    simd::detail::ConstraintExternal<T> { wrenches });
                            }
                            T* tail = handle->storage.values + packs * B::width;
                            std::copy_n(a.data(), b.robots() * b.nv(), tail);
                            std::copy_n(lambda.data(), b.robots() * fdim, handle->lambda.data());
                            handle->parameter_version = b.parameter_version;
                            handle->result = result;
                        });
                        return nb::make_tuple(a.object, lambda.object, PyConstraintResult(result),
                            nb::cast(std::move(handle)));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(),
                    "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                    "external_forces"_a = none, "keep_factors"_a = false, "release_gil"_a = true,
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
                        const std::optional<In3<T>>& external_force_tangents, int tangent_group,
                        const nb::object& param_tangents, bool release_gil) {
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* r = refs(b, contacts, references);
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        if (tangent_group == 1) {
                            const T* pdq = input(b, dq, b.nv(), "dq");
                            const T* pdv = input(b, dv, b.nv(), "dv");
                            const T* pdtau = input(b, dtau, b.nv(), "dtau");
                            const T* wrench_tangents = wrench_data(b, external_force_tangents);
                            Out a(b, b.nv()), da(b, b.nv()), lambda(b, rows_of(contacts)),
                                dlambda(b, rows_of(contacts));
                            const auto s = with_guess(b, contacts, settings, lambda_guess,
                                lambda.data(), "lambda_guess must have the shape of lambda");
                            HostParameterTangents<T> params(
                                param_tangents, b.robots(), b.bodies(), b.nv(), true);
                            articulus::ConstraintResult<T> result;
                            run_native(b.mutex, release_gil, [&] {
                                if (params.active()) {
                                    result = simd::constrained_aba_jvp(b.model(), b.workspace,
                                        contacts, pq, pv, ptau, pdq, pdv, pdtau, params.get(), s,
                                        a.data(), lambda.data(), da.data(), dlambda.data(), r,
                                        wrenches, wrench_tangents);
                                } else {
                                    result = simd::constrained_aba_jvp(b.model(), b.workspace,
                                        contacts, pq, pv, ptau, pdq, pdv, pdtau, s, a.data(),
                                        lambda.data(), da.data(), dlambda.data(), r, wrenches,
                                        wrench_tangents);
                                }
                            });
                            return nb::make_tuple(a.object, lambda.object, da.object,
                                dlambda.object, PyConstraintResult(result));
                        }
                        const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                        const T* pdv = group_input(b, tangent_group, dv, b.nv(), "dv");
                        const T* pdtau = group_input(b, tangent_group, dtau, b.nv(), "dtau");
                        const T* dw = group_external_forces_data(
                            b, tangent_group, external_force_tangents, "external_force_tangents");
                        const std::size_t rows
                            = b.robots() * static_cast<std::size_t>(tangent_group);
                        HostParameterTangents<T> params(
                            param_tangents, rows, b.bodies(), b.nv(), true);
                        Out a(b, b.nv()), da(rows, b.nv()), lambda(b, rows_of(contacts)),
                            dlambda(rows, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        auto group = articulus::TangentGroup<T>(tangent_group)
                                         .with_dq(pdq)
                                         .with_dv(pdv)
                                         .with_dtau(pdtau)
                                         .with_external_forces(dw)
                                         .with_parameters(params.get());
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            result = simd::constrained_aba_jvp(b.model(), b.workspace, contacts, pq,
                                pv, ptau, group, s, a.data(), lambda.data(), da.data(),
                                dlambda.data(), r, wrenches);
                        });
                        return nb::make_tuple(a.object, lambda.object, da.object, dlambda.object,
                            PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a,
                    nb::kw_only(), "settings"_a = none, "references"_a = none,
                    "lambda_guess"_a = none, "external_forces"_a = none,
                    "external_force_tangents"_a = none, "tangent_group"_a = 1,
                    "param_tangents"_a = none, "release_gil"_a = true,
                    (std::string(shapes) + " (a, lambda, da, dlambda, result).").c_str());
                sub.def(
                    name("constrained_aba_vjp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, const In2<T>& a_bar,
                        const std::optional<In2<T>>& lambda_bar,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces, const nb::object& param_grads,
                        const ConstrainedKeptFactorsHandle<T>* kept_factors, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* pa_bar = input(b, a_bar, b.nv(), "a_bar");
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* r = refs(b, contacts, references);
                        const T* pl = bar_of(b, contacts, lambda_bar,
                            "lambda_bar must hold force_dimension values per robot");
                        const std::size_t fdim = rows_of(contacts);
                        Out a(b, b.nv()), lambda(b, fdim), q_bar(b, b.nv()), v_bar(b, b.nv()),
                            tau_bar(b, b.nv());
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        HostParameterCotangents<T> pgrads(
                            param_grads, b.robots(), b.bodies(), b.nv(), true);
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if (kept_factors && !pgrads.active()) {
                                const bool direct
                                    = s.solver == articulus::ConstraintSolver::Direct;
                                const std::size_t packs = direct
                                    ? DirectKept::packs(b.model(), contacts, b.workspace)
                                    : Kept::packs(b.model(), b.workspace);
                                require(kept_factors->robots == b.robots()
                                        && kept_factors->nv == b.nv()
                                        && kept_factors->force_dimension == fdim
                                        && kept_factors->direct == direct
                                        && kept_factors->packs == packs,
                                    "factors: does not match this workspace, contacts, or solver");
                                if (kept_factors->parameter_version != b.parameter_version) {
                                    throw std::runtime_error(
                                        "the workspace's per-robot parameters changed between "
                                        "forward and backward; run backward before uploading new "
                                        "ones");
                                }
                                const T* saved_a = kept_factors->storage.values + packs * B::width;
                                std::copy_n(saved_a, b.robots() * b.nv(), a.data());
                                std::copy_n(
                                    kept_factors->lambda.data(), b.robots() * fdim, lambda.data());
                                if (direct) {
                                    DirectKept factors(b.model(), contacts, b.workspace,
                                        reinterpret_cast<typename DirectKept::pack_type*>(
                                            kept_factors->storage.values));
                                    simd::detail::direct_constrained_aba_vjp_from_factors(
                                        b.model(), b.workspace, contacts, pq, pv, saved_a,
                                        lambda.data(), pa_bar, pl, s, factors, q_bar.data(),
                                        v_bar.data(), tau_bar.data(), r,
                                        simd::detail::ConstraintExternal<T> { wrenches });
                                } else {
                                    Kept factors(b.model(), b.workspace,
                                        reinterpret_cast<typename Kept::pack_type*>(
                                            kept_factors->storage.values));
                                    simd::detail::constrained_aba_vjp_from_factors(b.model(),
                                        b.workspace, contacts, pq, pv, saved_a, lambda.data(),
                                        pa_bar, pl, s, factors, q_bar.data(), v_bar.data(),
                                        tau_bar.data(), r,
                                        simd::detail::ConstraintExternal<T> { wrenches });
                                }
                                result = kept_factors->result;
                            } else if (pgrads.active()) {
                                result = simd::constrained_aba_vjp(b.model(), b.workspace, contacts,
                                    pq, pv, ptau, pa_bar, pl, s, a.data(), lambda.data(),
                                    q_bar.data(), v_bar.data(), tau_bar.data(), pgrads.get(), r,
                                    wrenches);
                            } else {
                                result = simd::constrained_aba_vjp(b.model(), b.workspace, contacts,
                                    pq, pv, ptau, pa_bar, pl, s, a.data(), lambda.data(),
                                    q_bar.data(), v_bar.data(), tau_bar.data(), r, wrenches);
                            }
                        });
                        nb::object out = nb::make_tuple(a.object, lambda.object, q_bar.object,
                            v_bar.object, tau_bar.object, PyConstraintResult(result));
                        return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(),
                    "lambda_bar"_a = none, "settings"_a = none, "references"_a = none,
                    "lambda_guess"_a = none, "external_forces"_a = none, "param_grads"_a = none,
                    "factors"_a = none, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (a, lambda, q_bar, v_bar, tau_bar, result[, param_grads]).")
                        .c_str());
                sub.def(
                    "_direct_factors_layout",
                    [](B& b, const articulus::ContactSet<T>& contacts) {
                        std::size_t packs { };
                        {
                            nb::gil_scoped_release release;
                            std::lock_guard<std::mutex> lock(b.mutex);
                            packs = simd::detail::DirectFactors<T, B::width>::packs_per_group(
                                b.model(), contacts);
                        }
                        return nb::make_tuple(packs * B::width, B::width);
                    },
                    "workspace"_a, "contacts"_a);
                sub.def(
                    "_direct_factors_layout",
                    [](PyModel<T>& model, const articulus::ContactSet<T>& contacts) {
                        const std::size_t packs
                            = simd::detail::DirectFactors<T, B::width>::packs_per_group(
                                model.model, contacts);
                        return nb::make_tuple(packs * B::width, B::width);
                    },
                    "model"_a, "contacts"_a);
                // Private (articulus.torch): constrained_aba (recursive or direct) also returning
                // its kept factors, a, and the parameter version in one array (as
                // _aba_keep_factors), and constrained_aba_vjp from it.
                sub.def(
                    "_constrained_aba_keep_factors",
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* r = refs(b, contacts, references);
                        Out a(b, b.nv()), lambda(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        std::size_t packs { };
                        run_native(b.mutex, release_gil, [&] {
                            packs = direct ? DirectKept::packs(b.model(), contacts, b.workspace)
                                           : Kept::packs(b.model(), b.workspace);
                        });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        // The capsule is a Python object: made before the GIL is released.
                        auto kept = std::make_unique<KeptBuffer<T>>(entries);
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if (direct) {
                                DirectKept factors(b.model(), contacts, b.workspace,
                                    reinterpret_cast<typename DirectKept::pack_type*>(
                                        kept->values));
                                result = simd::detail::direct_constrained_aba_keep_factors(
                                    b.model(), b.workspace, contacts, pq, pv, ptau, s, factors,
                                    a.data(), lambda.data(), r,
                                    simd::detail::ConstraintExternal<T> { wrenches });
                            } else {
                                Kept factors(b.model(), b.workspace,
                                    reinterpret_cast<typename Kept::pack_type*>(kept->values));
                                result = simd::detail::constrained_aba_keep_factors(b.model(),
                                    b.workspace, contacts, pq, pv, ptau, s, factors, a.data(),
                                    lambda.data(), r,
                                    simd::detail::ConstraintExternal<T> { wrenches });
                            }
                            T* tail = kept->values + packs * B::width;
                            std::copy_n(a.data(), b.robots() * b.nv(), tail);
                            const std::uint64_t version = b.parameter_version;
                            std::memcpy(tail + b.robots() * b.nv(), &version, sizeof(version));
                        });
                        return nb::make_tuple(a.object, lambda.object,
                            nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                                kept->values, { entries }, kept->owner)),
                            PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(),
                    "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                    "external_forces"_a = none, "release_gil"_a = true);
                sub.def(
                    "_constrained_aba_vjp_from_factors",
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const FactorStorage<T>& kept, const In2<T>& lambda,
                        const In2<T>& a_bar, const std::optional<In2<T>>& lambda_bar,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In3<T>>& external_forces, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        using pack_type = typename Kept::pack_type;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* pa_bar = input(b, a_bar, b.nv(), "a_bar");
                        const T* wrenches = wrench_data(b, external_forces);
                        const T* r = refs(b, contacts, references);
                        const T* pl = bar_of(b, contacts, lambda_bar,
                            "lambda_bar must hold force_dimension values per robot");
                        require(lambda.size()
                                == static_cast<std::size_t>(contacts.force_dimension())
                                    * b.robots(),
                            "lambda must hold force_dimension values per robot");
                        const T* plambda = lambda.data();
                        const auto s = constraint_settings<T>(settings);
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        Out q_bar(b, b.nv()), v_bar(b, b.nv()), tau_bar(b, b.nv());
                        run_native(b.mutex, release_gil, [&] {
                            const std::size_t packs = direct
                                ? DirectKept::packs(b.model(), contacts, b.workspace)
                                : Kept::packs(b.model(), b.workspace);
                            require(kept.shape(0) == kept_entries<T>(packs, b.robots(), b.nv()),
                                "factors: wrong size for this workspace");
                            const AlignedStorage<T, pack_type> aligned(kept);
                            const T* a = aligned.data() + packs * B::width;
                            if (stored_version(a + b.robots() * b.nv()) != b.parameter_version) {
                                throw std::runtime_error(
                                    "the workspace's per-robot parameters changed between forward "
                                    "and backward; run backward before uploading new ones");
                            }
                            if (direct) {
                                DirectKept factors(
                                    b.model(), contacts, b.workspace, aligned.packs());
                                simd::detail::direct_constrained_aba_vjp_from_factors(b.model(),
                                    b.workspace, contacts, pq, pv, a, plambda, pa_bar, pl, s,
                                    factors, q_bar.data(), v_bar.data(), tau_bar.data(), r,
                                    simd::detail::ConstraintExternal<T> { wrenches });
                            } else {
                                Kept factors(b.model(), b.workspace, aligned.packs());
                                simd::detail::constrained_aba_vjp_from_factors(b.model(),
                                    b.workspace, contacts, pq, pv, a, plambda, pa_bar, pl, s,
                                    factors, q_bar.data(), v_bar.data(), tau_bar.data(), r,
                                    simd::detail::ConstraintExternal<T> { wrenches });
                            }
                        });
                        return nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object);
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "factors"_a, "lambda"_a, "a_bar"_a,
                    nb::kw_only(), "lambda_bar"_a = none, "settings"_a = none,
                    "references"_a = none, "external_forces"_a = none, "release_gil"_a = true);
                sub.def(
                    name("impulse_dynamics").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, T restitution, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& impulse_guess, bool keep_factors,
                        bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const std::size_t fdim = rows_of(contacts);
                        Out v_plus(b, b.nv()), impulse(b, fdim);
                        const auto s = with_guess(b, contacts, settings, impulse_guess,
                            impulse.data(), "impulse_guess must have the shape of impulse");
                        articulus::ConstraintResult<T> result;
                        if (!keep_factors) {
                            run_native(b.mutex, release_gil, [&] {
                                result = simd::impulse_dynamics(b.model(), b.workspace, contacts,
                                    pq, pv, restitution, s, v_plus.data(), impulse.data());
                            });
                            return nb::make_tuple(
                                v_plus.object, impulse.object, PyConstraintResult(result));
                        }
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        std::size_t packs { };
                        run_native(b.mutex, release_gil, [&] {
                            packs = direct ? DirectKept::packs(b.model(), contacts, b.workspace)
                                           : Kept::packs(b.model(), b.workspace);
                        });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        auto handle = std::make_unique<ConstrainedKeptFactorsHandle<T>>(entries,
                            packs, b.robots(), b.nv(), fdim, direct, b.parameter_version);
                        run_native(b.mutex, release_gil, [&] {
                            T* tail = handle->storage.values + packs * B::width;
                            if (direct) {
                                DirectKept factors(b.model(), contacts, b.workspace,
                                    reinterpret_cast<typename DirectKept::pack_type*>(
                                        handle->storage.values));
                                result = simd::detail::direct_impulse_dynamics_keep_factors(
                                    b.model(), b.workspace, contacts, pq, pv, restitution, s,
                                    factors, v_plus.data(), impulse.data(), tail);
                            } else {
                                Kept factors(b.model(), b.workspace,
                                    reinterpret_cast<typename Kept::pack_type*>(
                                        handle->storage.values));
                                result = simd::detail::impulse_dynamics_keep_factors(b.model(),
                                    b.workspace, contacts, pq, pv, restitution, s, factors,
                                    v_plus.data(), impulse.data(), tail);
                            }
                            std::copy_n(impulse.data(), b.robots() * fdim, handle->lambda.data());
                            handle->parameter_version = b.parameter_version;
                            handle->result = result;
                        });
                        return nb::make_tuple(v_plus.object, impulse.object,
                            PyConstraintResult(result), nb::cast(std::move(handle)));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, nb::kw_only(),
                    "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                    "keep_factors"_a = false, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (v_plus, impulse, result). impulse_guess, the shape of impulse, "
                          "warm-starts the recursive solver.")
                        .c_str());
                sub.def(
                    name("impulse_dynamics_jvp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& dq, const In2<T>& dv, T restitution,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& impulse_guess, int tangent_group,
                        const nb::object& param_tangents, bool release_gil) {
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        if (tangent_group == 1) {
                            const T* pdq = input(b, dq, b.nv(), "dq");
                            const T* pdv = input(b, dv, b.nv(), "dv");
                            Out v_plus(b, b.nv()), dv_plus(b, b.nv()),
                                impulse(b, rows_of(contacts)), dimpulse(b, rows_of(contacts));
                            const auto s = with_guess(b, contacts, settings, impulse_guess,
                                impulse.data(), "impulse_guess must have the shape of impulse");
                            HostParameterTangents<T> params(
                                param_tangents, b.robots(), b.bodies(), b.nv(), true);
                            articulus::ConstraintResult<T> result;
                            run_native(b.mutex, release_gil, [&] {
                                if (params.active()) {
                                    result = simd::impulse_dynamics_jvp(b.model(), b.workspace,
                                        contacts, pq, pv, restitution, pdq, pdv, params.get(), s,
                                        v_plus.data(), impulse.data(), dv_plus.data(),
                                        dimpulse.data());
                                } else {
                                    result = simd::impulse_dynamics_jvp(b.model(), b.workspace,
                                        contacts, pq, pv, restitution, pdq, pdv, s, v_plus.data(),
                                        impulse.data(), dv_plus.data(), dimpulse.data());
                                }
                            });
                            return nb::make_tuple(v_plus.object, impulse.object, dv_plus.object,
                                dimpulse.object, PyConstraintResult(result));
                        }
                        const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                        const T* pdv = group_input(b, tangent_group, dv, b.nv(), "dv");
                        const std::size_t rows
                            = b.robots() * static_cast<std::size_t>(tangent_group);
                        HostParameterTangents<T> params(
                            param_tangents, rows, b.bodies(), b.nv(), true);
                        Out v_plus(b, b.nv()), dv_plus(rows, b.nv()), impulse(b, rows_of(contacts)),
                            dimpulse(rows, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, impulse_guess,
                            impulse.data(), "impulse_guess must have the shape of impulse");
                        auto group = articulus::TangentGroup<T>(tangent_group)
                                         .with_dq(pdq)
                                         .with_dv(pdv)
                                         .with_parameters(params.get());
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            result = simd::impulse_dynamics_jvp(b.model(), b.workspace, contacts,
                                pq, pv, restitution, group, s, v_plus.data(), impulse.data(),
                                dv_plus.data(), dimpulse.data());
                        });
                        return nb::make_tuple(v_plus.object, impulse.object, dv_plus.object,
                            dimpulse.object, PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(),
                    "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                    "tangent_group"_a = 1, "param_tangents"_a = none, "release_gil"_a = true,
                    (std::string(shapes) + " (v_plus, impulse, dv_plus, dimpulse, result).")
                        .c_str());
                sub.def(
                    name("impulse_dynamics_vjp").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& v_plus_bar,
                        const std::optional<In2<T>>& impulse_bar, T restitution,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& impulse_guess, const nb::object& param_grads,
                        const ConstrainedKeptFactorsHandle<T>* kept_factors, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* pv_plus_bar = input(b, v_plus_bar, b.nv(), "v_plus_bar");
                        const T* pi = bar_of(b, contacts, impulse_bar,
                            "impulse_bar must hold force_dimension values per robot");
                        const std::size_t fdim = rows_of(contacts);
                        Out v_plus(b, b.nv()), impulse(b, fdim), q_bar(b, b.nv()),
                            v_bar(b, b.nv());
                        const auto s = with_guess(b, contacts, settings, impulse_guess,
                            impulse.data(), "impulse_guess must have the shape of impulse");
                        HostParameterCotangents<T> pgrads(
                            param_grads, b.robots(), b.bodies(), b.nv(), true);
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if (kept_factors && !pgrads.active()) {
                                const bool direct
                                    = s.solver == articulus::ConstraintSolver::Direct;
                                const std::size_t packs = direct
                                    ? DirectKept::packs(b.model(), contacts, b.workspace)
                                    : Kept::packs(b.model(), b.workspace);
                                require(kept_factors->robots == b.robots()
                                        && kept_factors->nv == b.nv()
                                        && kept_factors->force_dimension == fdim
                                        && kept_factors->direct == direct
                                        && kept_factors->packs == packs,
                                    "factors: does not match this workspace, contacts, or solver");
                                if (kept_factors->parameter_version != b.parameter_version) {
                                    throw std::runtime_error(
                                        "the workspace's per-robot parameters changed between "
                                        "forward and backward; run backward before uploading new "
                                        "ones");
                                }
                                const T* jump = kept_factors->storage.values + packs * B::width;
                                const std::size_t total = b.robots() * b.nv();
                                for (std::size_t i = 0; i < total; ++i) {
                                    v_plus.data()[i] = pv[i] + jump[i];
                                }
                                std::copy_n(kept_factors->lambda.data(), b.robots() * fdim,
                                    impulse.data());
                                if (direct) {
                                    DirectKept factors(b.model(), contacts, b.workspace,
                                        reinterpret_cast<typename DirectKept::pack_type*>(
                                            kept_factors->storage.values));
                                    simd::detail::direct_impulse_dynamics_vjp_from_factors(
                                        b.model(), b.workspace, contacts, pq, pv, jump,
                                        impulse.data(), restitution, pv_plus_bar, pi, s, factors,
                                        q_bar.data(), v_bar.data());
                                } else {
                                    Kept factors(b.model(), b.workspace,
                                        reinterpret_cast<typename Kept::pack_type*>(
                                            kept_factors->storage.values));
                                    simd::detail::impulse_dynamics_vjp_from_factors(b.model(),
                                        b.workspace, contacts, pq, pv, jump, impulse.data(),
                                        restitution, pv_plus_bar, pi, s, factors, q_bar.data(),
                                        v_bar.data());
                                }
                                result = kept_factors->result;
                            } else if (pgrads.active()) {
                                result
                                    = simd::impulse_dynamics_vjp(b.model(), b.workspace, contacts,
                                        pq, pv, restitution, pv_plus_bar, pi, s, v_plus.data(),
                                        impulse.data(), q_bar.data(), v_bar.data(), pgrads.get());
                            } else {
                                result = simd::impulse_dynamics_vjp(b.model(), b.workspace,
                                    contacts, pq, pv, restitution, pv_plus_bar, pi, s,
                                    v_plus.data(), impulse.data(), q_bar.data(), v_bar.data());
                            }
                        });
                        nb::object out = nb::make_tuple(v_plus.object, impulse.object, q_bar.object,
                            v_bar.object, PyConstraintResult(result));
                        return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "v_plus_bar"_a, nb::kw_only(),
                    "impulse_bar"_a = none, "restitution"_a = T(0), "settings"_a = none,
                    "impulse_guess"_a = none, "param_grads"_a = none, "factors"_a = none,
                    "release_gil"_a = true,
                    (std::string(shapes)
                        + " (v_plus, impulse, q_bar, v_bar, result[, param_grads]).")
                        .c_str());
                // Private (articulus.torch): impulse_dynamics (recursive or direct) also
                // returning its kept factors, the velocity jump (in a's place) and the parameter
                // version in one array, and impulse_dynamics_vjp from it.
                sub.def(
                    "_impulse_dynamics_keep_factors",
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, T restitution, const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& impulse_guess, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        Out v_plus(b, b.nv()), impulse(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, impulse_guess,
                            impulse.data(), "impulse_guess must have the shape of impulse");
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        std::size_t packs { };
                        run_native(b.mutex, release_gil, [&] {
                            packs = direct ? DirectKept::packs(b.model(), contacts, b.workspace)
                                           : Kept::packs(b.model(), b.workspace);
                        });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        // The capsule is a Python object: made before the GIL is released.
                        auto kept = std::make_unique<KeptBuffer<T>>(entries);
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            T* tail = kept->values + packs * B::width;
                            if (direct) {
                                DirectKept factors(b.model(), contacts, b.workspace,
                                    reinterpret_cast<typename DirectKept::pack_type*>(
                                        kept->values));
                                result = simd::detail::direct_impulse_dynamics_keep_factors(
                                    b.model(), b.workspace, contacts, pq, pv, restitution, s,
                                    factors, v_plus.data(), impulse.data(), tail);
                            } else {
                                Kept factors(b.model(), b.workspace,
                                    reinterpret_cast<typename Kept::pack_type*>(kept->values));
                                result = simd::detail::impulse_dynamics_keep_factors(b.model(),
                                    b.workspace, contacts, pq, pv, restitution, s, factors,
                                    v_plus.data(), impulse.data(), tail);
                            }
                            const std::uint64_t version = b.parameter_version;
                            std::memcpy(tail + b.robots() * b.nv(), &version, sizeof(version));
                        });
                        return nb::make_tuple(v_plus.object, impulse.object,
                            nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                                kept->values, { entries }, kept->owner)),
                            PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, nb::kw_only(),
                    "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                    "release_gil"_a = true);
                sub.def(
                    "_impulse_dynamics_vjp_from_factors",
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const FactorStorage<T>& kept, const In2<T>& impulse,
                        const In2<T>& v_plus_bar, const std::optional<In2<T>>& impulse_bar,
                        T restitution, const PyConstraintSettings* settings, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        using pack_type = typename Kept::pack_type;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* pv_plus_bar = input(b, v_plus_bar, b.nv(), "v_plus_bar");
                        const T* pi = bar_of(b, contacts, impulse_bar,
                            "impulse_bar must hold force_dimension values per robot");
                        require(impulse.size()
                                == static_cast<std::size_t>(contacts.force_dimension())
                                    * b.robots(),
                            "impulse must hold force_dimension values per robot");
                        const auto s = constraint_settings<T>(settings);
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        Out q_bar(b, b.nv()), v_bar(b, b.nv());
                        run_native(b.mutex, release_gil, [&] {
                            const std::size_t packs = direct
                                ? DirectKept::packs(b.model(), contacts, b.workspace)
                                : Kept::packs(b.model(), b.workspace);
                            require(kept.shape(0) == kept_entries<T>(packs, b.robots(), b.nv()),
                                "factors: wrong size for this workspace");
                            const AlignedStorage<T, pack_type> aligned(kept);
                            const T* jump = aligned.data() + packs * B::width;
                            if (stored_version(jump + b.robots() * b.nv()) != b.parameter_version) {
                                throw std::runtime_error(
                                    "the workspace's per-robot parameters changed between forward "
                                    "and backward; run backward before uploading new ones");
                            }
                            if (direct) {
                                DirectKept factors(
                                    b.model(), contacts, b.workspace, aligned.packs());
                                simd::detail::direct_impulse_dynamics_vjp_from_factors(b.model(),
                                    b.workspace, contacts, pq, pv, jump, impulse.data(),
                                    restitution, pv_plus_bar, pi, s, factors, q_bar.data(),
                                    v_bar.data());
                            } else {
                                Kept factors(b.model(), b.workspace, aligned.packs());
                                simd::detail::impulse_dynamics_vjp_from_factors(b.model(),
                                    b.workspace, contacts, pq, pv, jump, impulse.data(),
                                    restitution, pv_plus_bar, pi, s, factors, q_bar.data(),
                                    v_bar.data());
                            }
                        });
                        return nb::make_tuple(q_bar.object, v_bar.object);
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "factors"_a, "impulse"_a,
                    "v_plus_bar"_a, nb::kw_only(), "impulse_bar"_a = none, "restitution"_a = T(0),
                    "settings"_a = none, "release_gil"_a = true);
            };
            bind_layout("Coordinate arrays (batch, n), contact arrays (batch, force_dimension), "
                        "references (batch, 7 * contacts):");

            // ---- semi-implicit Euler steps ---------------------------------------------------
            const auto tangent_of = [](const B& b, const std::optional<In2<T>>& values,
                                        const char* message) -> const T* {
                require(!values || values->size() == static_cast<std::size_t>(b.nv()) * b.robots(),
                    message);
                return values ? values->data() : nullptr;
            };
            // Body-local wrenches (batch, num_bodies, 6), or null.
            const auto wrenches_of = [](const B& b, const std::optional<In3<T>>& values,
                                         const char* name) -> const T* {
                require(!values
                        || (values->shape(0) == b.robots() && values->shape(1) == b.bodies()
                            && values->shape(2) == 6),
                    std::string(name) + " must have shape (batch, num_bodies, 6)");
                return values ? values->data() : nullptr;
            };
            const auto bind_steps = [&](const char* shapes) {
                using Out = VecOut<T>;
                const auto name = [](const char* base) { return std::string(base); };
                sub.def(
                    name("step").c_str(),
                    [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, T dt,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* contacts,
                        const std::optional<In2<T>>& contact_forces, bool keep_factors,
                        bool release_gil) {
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        Out q_next(b, b.nq()), v_next(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                        const auto* forces = contact ? &contact.forces : nullptr;
                        if (!keep_factors) {
                            run_native(b.mutex, release_gil, [&] {
                                simd::step(b.model(), b.workspace, pq, pv, ptau, dt, wrenches,
                                    forces, q_next.data(), v_next.data());
                            });
                            return nb::make_tuple(q_next.object, v_next.object);
                        }
                        std::size_t packs { };
                        run_native(b.mutex, release_gil,
                            [&] { packs = Factors<T>::packs(b.model(), b.workspace); });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        auto handle = std::make_unique<KeptFactorsHandle<T>>(
                            entries, packs, b.robots(), b.nv(), b.parameter_version);
                        run_native(b.mutex, release_gil, [&] {
                            Factors<T> factors(b.model(), b.workspace,
                                reinterpret_cast<typename Factors<T>::pack_type*>(
                                    handle->storage.values));
                            T* a = handle->storage.values + packs * B::width;
                            simd::detail::step_keep_factors(b.model(), b.workspace, factors, pq, pv,
                                ptau, dt, wrenches, forces, q_next.data(), v_next.data(), a);
                            handle->parameter_version = b.parameter_version;
                        });
                        return nb::make_tuple(
                            q_next.object, v_next.object, nb::cast(std::move(handle)));
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                    "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                    "keep_factors"_a = false, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (q_next, v_next): one semi-implicit Euler step, v_next = v + dt aba(q, "
                          "v, tau), q_next = integrate(q, v_next, dt), with the body-local "
                          "external_forces (batch, num_bodies, 6) and the given contact forces.")
                        .c_str());
                sub.def(
                    name("step_jvp").c_str(),
                    [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& dq,
                        const In2<T>& dv, const In2<T>& dtau, T dt,
                        const std::optional<In3<T>>& external_forces,
                        const std::optional<In3<T>>& external_force_tangents,
                        const articulus::ContactSet<T>* contacts,
                        const std::optional<In2<T>>& contact_forces,
                        const std::optional<In2<T>>& contact_force_tangents, int tangent_group,
                        const nb::object& param_tangents, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        if (tangent_group == 1) {
                            const T* pdq = input(b, dq, b.nv(), "dq");
                            const T* pdv = input(b, dv, b.nv(), "dv");
                            const T* pdtau = input(b, dtau, b.nv(), "dtau");
                            const T* wrench_tangents = wrenches_of(
                                b, external_force_tangents, "external_force_tangents");
                            Out q_next(b, b.nq()), v_next(b, b.nv()), dq_next(b, b.nv()),
                                dv_next(b, b.nv());
                            ContactArguments<T> contact(
                                contacts, contact_forces, contact_force_tangents, b.robots());
                            const auto* forces = contact ? &contact.forces : nullptr;
                            HostParameterTangents<T> params(
                                param_tangents, b.robots(), b.bodies(), b.nv(), true);
                            run_native(b.mutex, release_gil, [&] {
                                if (params.active()) {
                                    simd::step_jvp(b.model(), b.workspace, pq, pv, ptau, pdq, pdv,
                                        pdtau, params.get(), dt, q_next.data(), v_next.data(),
                                        dq_next.data(), dv_next.data(), wrenches, wrench_tangents,
                                        forces);
                                } else {
                                    simd::step_jvp(b.model(), b.workspace, pq, pv, ptau, pdq, pdv,
                                        pdtau, dt, wrenches, wrench_tangents, forces, q_next.data(),
                                        v_next.data(), dq_next.data(), dv_next.data());
                                }
                            });
                            return nb::make_tuple(
                                q_next.object, v_next.object, dq_next.object, dv_next.object);
                        }
                        const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                        const T* pdv = group_input(b, tangent_group, dv, b.nv(), "dv");
                        const T* pdtau = group_input(b, tangent_group, dtau, b.nv(), "dtau");
                        const T* dw = group_external_forces_data(
                            b, tangent_group, external_force_tangents, "external_force_tangents");
                        const std::size_t rows
                            = b.robots() * static_cast<std::size_t>(tangent_group);
                        HostParameterTangents<T> params(
                            param_tangents, rows, b.bodies(), b.nv(), true);
                        Out q_next(b, b.nq()), v_next(b, b.nv()), dq_next(rows, b.nv()),
                            dv_next(rows, b.nv());
                        ContactArguments<T> contact(contacts, contact_forces,
                            contact_force_tangents, b.robots(),
                            static_cast<std::size_t>(tangent_group));
                        auto group
                            = articulus::TangentGroup<T>(tangent_group)
                                  .with_dq(pdq)
                                  .with_dv(pdv)
                                  .with_dtau(pdtau)
                                  .with_external_forces(dw)
                                  .with_contact_forces(contact ? contact.forces.tangents : nullptr)
                                  .with_parameters(params.get());
                        const auto* forces = contact ? &contact.forces : nullptr;
                        run_native(b.mutex, release_gil, [&] {
                            simd::step_jvp(b.model(), b.workspace, pq, pv, ptau, group, dt,
                                wrenches, forces, q_next.data(), v_next.data(), dq_next.data(),
                                dv_next.data());
                        });
                        return nb::make_tuple(
                            q_next.object, v_next.object, dq_next.object, dv_next.object);
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, "dt"_a,
                    nb::kw_only(), "external_forces"_a = none, "external_force_tangents"_a = none,
                    "contacts"_a = none, "contact_forces"_a = none,
                    "contact_force_tangents"_a = none, "tangent_group"_a = 1,
                    "param_tangents"_a = none, "release_gil"_a = true,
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
                        const std::optional<In2<T>>& contact_forces, const nb::object& param_grads,
                        const KeptFactorsHandle<T>* kept_factors, bool release_gil) {
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* pv_next = input(b, v_next, b.nv(), "v_next");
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
                        HostParameterCotangents<T> pgrads(
                            param_grads, b.robots(), b.bodies(), b.nv(), true);
                        run_native(b.mutex, release_gil, [&] {
                            if (kept_factors && !pgrads.active()) {
                                const std::size_t packs = Factors<T>::packs(b.model(), b.workspace);
                                require(kept_factors->robots == b.robots()
                                        && kept_factors->nv == b.nv()
                                        && kept_factors->packs == packs,
                                    "factors: does not match this workspace");
                                if (kept_factors->parameter_version != b.parameter_version) {
                                    throw std::runtime_error(
                                        "the workspace's per-robot parameters changed between "
                                        "forward and backward; run backward before uploading new "
                                        "ones");
                                }
                                using pack_type = typename Factors<T>::pack_type;
                                const T* a = kept_factors->storage.values + packs * B::width;
                                Factors<T> factors(b.model(), b.workspace,
                                    reinterpret_cast<pack_type*>(kept_factors->storage.values));
                                simd::detail::step_vjp_from_factors(b.model(), b.workspace, factors,
                                    pq, pv, ptau, a, dt, pv_next, pq_bar, pv_bar, wrenches, forces,
                                    q_bar.data(), v_bar.data(), tau_bar.data());
                            } else if (pgrads.active()) {
                                simd::step_vjp(b.model(), b.workspace, pq, pv, ptau, dt, pv_next,
                                    pq_bar, pv_bar, q_bar.data(), v_bar.data(), tau_bar.data(),
                                    pgrads.get(), wrenches, forces);
                            } else {
                                simd::step_vjp(b.model(), b.workspace, pq, pv, ptau, dt, pv_next,
                                    pq_bar, pv_bar, wrenches, forces, q_bar.data(), v_bar.data(),
                                    tau_bar.data());
                            }
                        });
                        nb::object out = contact
                            ? nb::make_tuple(
                                  q_bar.object, v_bar.object, tau_bar.object, forces_bar->object)
                            : nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object);
                        return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, "v_next"_a, nb::kw_only(),
                    "q_next_bar"_a = none, "v_next_bar"_a = none, "external_forces"_a = none,
                    "contacts"_a = none, "contact_forces"_a = none, "param_grads"_a = none,
                    "factors"_a = none, "release_gil"_a = true,
                    (std::string(shapes)
                        + " `(q_bar, v_bar, tau_bar[, contact_forces_bar][, param_grads])`.")
                        .c_str());
                // Private (articulus.torch): step also returning ABA's kept factorization, a
                // and the parameter version in one array (as _aba_keep_factors), and step_vjp
                // from it.
                sub.def(
                    "_step_keep_factors",
                    [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, T dt,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* contacts,
                        const std::optional<In2<T>>& contact_forces, bool release_gil) {
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        Out q_next(b, b.nq()), v_next(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                        const auto* forces = contact ? &contact.forces : nullptr;
                        std::size_t packs { };
                        run_native(b.mutex, release_gil,
                            [&] { packs = Factors<T>::packs(b.model(), b.workspace); });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        // The capsule is a Python object: made before the GIL is released.
                        auto kept = std::make_unique<KeptBuffer<T>>(entries);
                        run_native(b.mutex, release_gil, [&] {
                            Factors<T> factors(b.model(), b.workspace,
                                reinterpret_cast<typename Factors<T>::pack_type*>(kept->values));
                            T* a = kept->values + packs * B::width;
                            simd::detail::step_keep_factors(b.model(), b.workspace, factors, pq, pv,
                                ptau, dt, wrenches, forces, q_next.data(), v_next.data(), a);
                            const std::uint64_t version = b.parameter_version;
                            std::memcpy(a + b.robots() * b.nv(), &version, sizeof(version));
                        });
                        return nb::make_tuple(q_next.object, v_next.object,
                            nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                                kept->values, { entries }, kept->owner)));
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                    "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                    "release_gil"_a = true);
                sub.def(
                    "_step_vjp_from_factors",
                    [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau,
                        const FactorStorage<T>& kept, T dt, const In2<T>& v_next,
                        const std::optional<In2<T>>& q_next_bar,
                        const std::optional<In2<T>>& v_next_bar,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* contacts,
                        const std::optional<In2<T>>& contact_forces, bool release_gil) {
                        using pack_type = typename Factors<T>::pack_type;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* pv_next = input(b, v_next, b.nv(), "v_next");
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
                            const std::size_t packs = Factors<T>::packs(b.model(), b.workspace);
                            require(kept.shape(0) == kept_entries<T>(packs, b.robots(), b.nv()),
                                "factors: wrong size for this workspace");
                            const AlignedStorage<T, pack_type> aligned(kept);
                            const T* a = aligned.data() + packs * B::width;
                            if (stored_version(a + b.robots() * b.nv()) != b.parameter_version) {
                                throw std::runtime_error(
                                    "the workspace's per-robot parameters changed between forward "
                                    "and backward; run backward before uploading new ones");
                            }
                            Factors<T> factors(b.model(), b.workspace, aligned.packs());
                            simd::detail::step_vjp_from_factors(b.model(), b.workspace, factors, pq,
                                pv, ptau, a, dt, pv_next, pq_bar, pv_bar, wrenches, forces,
                                q_bar.data(), v_bar.data(), tau_bar.data());
                        });
                        return contact ? nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object,
                                             forces_bar->object)
                                       : nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object);
                    },
                    "workspace"_a, "q"_a, "v"_a, "tau"_a, "factors"_a, "dt"_a, "v_next"_a,
                    nb::kw_only(), "q_next_bar"_a = none, "v_next_bar"_a = none,
                    "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                    "release_gil"_a = true);
                sub.def(
                    name("constrained_step").c_str(),
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, T dt,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* applied,
                        const std::optional<In2<T>>& applied_forces, bool keep_factors,
                        bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* r = refs(b, contacts, references);
                        const std::size_t fdim = rows_of(contacts);
                        Out q_next(b, b.nq()), v_next(b, b.nv()), lambda(b, fdim);
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        ContactArguments<T> given(
                            applied, applied_forces, std::optional<In2<T>> { }, b.robots());
                        const auto* forces = given ? &given.forces : nullptr;
                        articulus::ConstraintResult<T> result;
                        if (!keep_factors) {
                            run_native(b.mutex, release_gil, [&] {
                                result = simd::constrained_step(b.model(), b.workspace, contacts,
                                    pq, pv, ptau, dt, s, q_next.data(), v_next.data(),
                                    lambda.data(), r, forces, wrenches);
                            });
                            return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                                PyConstraintResult(result));
                        }
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        std::size_t packs { };
                        run_native(b.mutex, release_gil, [&] {
                            packs = direct ? DirectKept::packs(b.model(), contacts, b.workspace)
                                           : Kept::packs(b.model(), b.workspace);
                        });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        auto handle = std::make_unique<ConstrainedKeptFactorsHandle<T>>(entries,
                            packs, b.robots(), b.nv(), fdim, direct, b.parameter_version);
                        run_native(b.mutex, release_gil, [&] {
                            if (direct) {
                                DirectKept factors(b.model(), contacts, b.workspace,
                                    reinterpret_cast<typename DirectKept::pack_type*>(
                                        handle->storage.values));
                                result = simd::detail::direct_constrained_step_keep_factors(
                                    b.model(), b.workspace, contacts, pq, pv, ptau, dt, s, factors,
                                    q_next.data(), v_next.data(), lambda.data(), r, forces,
                                    wrenches);
                            } else {
                                Kept factors(b.model(), b.workspace,
                                    reinterpret_cast<typename Kept::pack_type*>(
                                        handle->storage.values));
                                result = simd::detail::constrained_step_keep_factors(b.model(),
                                    b.workspace, contacts, pq, pv, ptau, dt, s, factors,
                                    q_next.data(), v_next.data(), lambda.data(), r, forces,
                                    wrenches);
                            }
                            T* tail = handle->storage.values + packs * B::width;
                            std::copy_n(
                                b.workspace.step_storage().a.data(), b.robots() * b.nv(), tail);
                            std::copy_n(lambda.data(), b.robots() * fdim, handle->lambda.data());
                            handle->parameter_version = b.parameter_version;
                            handle->result = result;
                        });
                        return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                            PyConstraintResult(result), nb::cast(std::move(handle)));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                    "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                    "external_forces"_a = none, "applied"_a = none, "applied_forces"_a = none,
                    "keep_factors"_a = false, "release_gil"_a = true,
                    (std::string(shapes)
                        + " (q_next, v_next, lambda, result): one semi-implicit Euler step of "
                          "constrained_aba, with the body-local external_forces (batch, "
                          "num_bodies, 6) and the applied forces (a contact set and its forces) "
                          "added to "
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
                        const std::optional<In2<T>>& applied_force_tangents, int tangent_group,
                        const nb::object& param_tangents, bool release_gil) {
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* r = refs(b, contacts, references);
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        if (tangent_group == 1) {
                            const T* pdq = input(b, dq, b.nv(), "dq");
                            const T* pdv = input(b, dv, b.nv(), "dv");
                            const T* pdtau = input(b, dtau, b.nv(), "dtau");
                            const T* wrench_tangents = wrenches_of(
                                b, external_force_tangents, "external_force_tangents");
                            Out q_next(b, b.nq()), v_next(b, b.nv()), lambda(b, rows_of(contacts)),
                                dq_next(b, b.nv()), dv_next(b, b.nv()),
                                dlambda(b, rows_of(contacts));
                            const auto s = with_guess(b, contacts, settings, lambda_guess,
                                lambda.data(), "lambda_guess must have the shape of lambda");
                            ContactArguments<T> given(
                                applied, applied_forces, applied_force_tangents, b.robots());
                            const auto* forces = given ? &given.forces : nullptr;
                            HostParameterTangents<T> params(
                                param_tangents, b.robots(), b.bodies(), b.nv(), true);
                            articulus::ConstraintResult<T> result;
                            run_native(b.mutex, release_gil, [&] {
                                if (params.active()) {
                                    result = simd::constrained_step_jvp(b.model(), b.workspace,
                                        contacts, pq, pv, ptau, pdq, pdv, pdtau, params.get(), dt,
                                        s, q_next.data(), v_next.data(), lambda.data(),
                                        dq_next.data(), dv_next.data(), dlambda.data(), r, forces,
                                        wrenches, wrench_tangents);
                                } else {
                                    result = simd::constrained_step_jvp(b.model(), b.workspace,
                                        contacts, pq, pv, ptau, pdq, pdv, pdtau, dt, s,
                                        q_next.data(), v_next.data(), lambda.data(), dq_next.data(),
                                        dv_next.data(), dlambda.data(), r, forces, wrenches,
                                        wrench_tangents);
                                }
                            });
                            return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                                dq_next.object, dv_next.object, dlambda.object,
                                PyConstraintResult(result));
                        }
                        const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                        const T* pdv = group_input(b, tangent_group, dv, b.nv(), "dv");
                        const T* pdtau = group_input(b, tangent_group, dtau, b.nv(), "dtau");
                        const T* dw = group_external_forces_data(
                            b, tangent_group, external_force_tangents, "external_force_tangents");
                        const std::size_t rows
                            = b.robots() * static_cast<std::size_t>(tangent_group);
                        HostParameterTangents<T> params(
                            param_tangents, rows, b.bodies(), b.nv(), true);
                        Out q_next(b, b.nq()), v_next(b, b.nv()), lambda(b, rows_of(contacts)),
                            dq_next(rows, b.nv()), dv_next(rows, b.nv()),
                            dlambda(rows, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        ContactArguments<T> given(applied, applied_forces, applied_force_tangents,
                            b.robots(), static_cast<std::size_t>(tangent_group));
                        auto group
                            = articulus::TangentGroup<T>(tangent_group)
                                  .with_dq(pdq)
                                  .with_dv(pdv)
                                  .with_dtau(pdtau)
                                  .with_external_forces(dw)
                                  .with_contact_forces(given ? given.forces.tangents : nullptr)
                                  .with_parameters(params.get());
                        const auto* forces = given ? &given.forces : nullptr;
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            result = simd::constrained_step_jvp(b.model(), b.workspace, contacts,
                                pq, pv, ptau, group, dt, s, q_next.data(), v_next.data(),
                                lambda.data(), dq_next.data(), dv_next.data(), dlambda.data(), r,
                                forces, wrenches);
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
                    "tangent_group"_a = 1, "param_tangents"_a = none, "release_gil"_a = true,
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
                        const std::optional<In2<T>>& applied_forces, const nb::object& param_grads,
                        const ConstrainedKeptFactorsHandle<T>* kept_factors, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* pv_next = input(b, v_next, b.nv(), "v_next");
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* r = refs(b, contacts, references);
                        const T* pq_bar
                            = tangent_of(b, q_next_bar, "q_next_bar must hold nv values per robot");
                        const T* pv_bar
                            = tangent_of(b, v_next_bar, "v_next_bar must hold nv values per robot");
                        const T* pl = bar_of(b, contacts, lambda_bar,
                            "lambda_bar must hold force_dimension values per robot");
                        const std::size_t fdim = rows_of(contacts);
                        Out lambda(b, fdim), q_bar(b, b.nv()), v_bar(b, b.nv()),
                            tau_bar(b, b.nv());
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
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
                        HostParameterCotangents<T> pgrads(
                            param_grads, b.robots(), b.bodies(), b.nv(), true);
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if (kept_factors && !pgrads.active()) {
                                const bool direct
                                    = s.solver == articulus::ConstraintSolver::Direct;
                                const std::size_t packs = direct
                                    ? DirectKept::packs(b.model(), contacts, b.workspace)
                                    : Kept::packs(b.model(), b.workspace);
                                require(kept_factors->robots == b.robots()
                                        && kept_factors->nv == b.nv()
                                        && kept_factors->force_dimension == fdim
                                        && kept_factors->direct == direct
                                        && kept_factors->packs == packs,
                                    "factors: does not match this workspace, contacts, or solver");
                                if (kept_factors->parameter_version != b.parameter_version) {
                                    throw std::runtime_error(
                                        "the workspace's per-robot parameters changed between "
                                        "forward and backward; run backward before uploading new "
                                        "ones");
                                }
                                const T* saved_a = kept_factors->storage.values + packs * B::width;
                                std::copy_n(
                                    kept_factors->lambda.data(), b.robots() * fdim, lambda.data());
                                if (direct) {
                                    DirectKept factors(b.model(), contacts, b.workspace,
                                        reinterpret_cast<typename DirectKept::pack_type*>(
                                            kept_factors->storage.values));
                                    simd::detail::direct_constrained_step_vjp_from_factors(
                                        b.model(), b.workspace, contacts, pq, pv, saved_a,
                                        lambda.data(), dt, pv_next, pq_bar, pv_bar, pl, s, factors,
                                        q_bar.data(), v_bar.data(), tau_bar.data(), r, forces,
                                        wrenches);
                                } else {
                                    Kept factors(b.model(), b.workspace,
                                        reinterpret_cast<typename Kept::pack_type*>(
                                            kept_factors->storage.values));
                                    simd::detail::constrained_step_vjp_from_factors(b.model(),
                                        b.workspace, contacts, pq, pv, saved_a, lambda.data(), dt,
                                        pv_next, pq_bar, pv_bar, pl, s, factors, q_bar.data(),
                                        v_bar.data(), tau_bar.data(), r, forces, wrenches);
                                }
                                result = kept_factors->result;
                            } else if (pgrads.active()) {
                                result = simd::constrained_step_vjp(b.model(), b.workspace,
                                    contacts, pq, pv, ptau, dt, pv_next, pq_bar, pv_bar, pl, s,
                                    lambda.data(), q_bar.data(), v_bar.data(), tau_bar.data(),
                                    pgrads.get(), r, forces, wrenches);
                            } else {
                                result = simd::constrained_step_vjp(b.model(), b.workspace,
                                    contacts, pq, pv, ptau, dt, pv_next, pq_bar, pv_bar, pl, s,
                                    lambda.data(), q_bar.data(), v_bar.data(), tau_bar.data(), r,
                                    forces, wrenches);
                            }
                        });
                        nb::object out = given
                            ? nb::make_tuple(lambda.object, q_bar.object, v_bar.object,
                                  tau_bar.object, forces_bar->object, PyConstraintResult(result))
                            : nb::make_tuple(lambda.object, q_bar.object, v_bar.object,
                                  tau_bar.object, PyConstraintResult(result));
                        return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, "v_next"_a,
                    nb::kw_only(), "q_next_bar"_a = none, "v_next_bar"_a = none,
                    "lambda_bar"_a = none, "settings"_a = none, "references"_a = none,
                    "lambda_guess"_a = none, "external_forces"_a = none, "applied"_a = none,
                    "applied_forces"_a = none, "param_grads"_a = none, "factors"_a = none,
                    "release_gil"_a = true,
                    (std::string(shapes)
                        + " (lambda, q_bar, v_bar, tau_bar[, applied_forces_bar], result[, "
                          "param_grads]).")
                        .c_str());
                // Private (articulus.torch): constrained_step (recursive or direct) also returning
                // its dynamics' kept factors, a, and the parameter version in one array (as
                // _constrained_aba_keep_factors), and constrained_step_vjp from it.
                sub.def(
                    "_constrained_step_keep_factors",
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const In2<T>& tau, T dt,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In2<T>>& lambda_guess,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* applied,
                        const std::optional<In2<T>>& applied_forces, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* ptau = input(b, tau, b.nv(), "tau");
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* r = refs(b, contacts, references);
                        Out q_next(b, b.nq()), v_next(b, b.nv()), lambda(b, rows_of(contacts));
                        const auto s = with_guess(b, contacts, settings, lambda_guess,
                            lambda.data(), "lambda_guess must have the shape of lambda");
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        ContactArguments<T> given(
                            applied, applied_forces, std::optional<In2<T>> { }, b.robots());
                        const auto* forces = given ? &given.forces : nullptr;
                        std::size_t packs { };
                        run_native(b.mutex, release_gil, [&] {
                            packs = direct ? DirectKept::packs(b.model(), contacts, b.workspace)
                                           : Kept::packs(b.model(), b.workspace);
                        });
                        const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                        // The capsule is a Python object: made before the GIL is released.
                        auto kept = std::make_unique<KeptBuffer<T>>(entries);
                        articulus::ConstraintResult<T> result;
                        run_native(b.mutex, release_gil, [&] {
                            if (direct) {
                                DirectKept factors(b.model(), contacts, b.workspace,
                                    reinterpret_cast<typename DirectKept::pack_type*>(
                                        kept->values));
                                result = simd::detail::direct_constrained_step_keep_factors(
                                    b.model(), b.workspace, contacts, pq, pv, ptau, dt, s, factors,
                                    q_next.data(), v_next.data(), lambda.data(), r, forces,
                                    wrenches);
                            } else {
                                Kept factors(b.model(), b.workspace,
                                    reinterpret_cast<typename Kept::pack_type*>(kept->values));
                                result = simd::detail::constrained_step_keep_factors(b.model(),
                                    b.workspace, contacts, pq, pv, ptau, dt, s, factors,
                                    q_next.data(), v_next.data(), lambda.data(), r, forces,
                                    wrenches);
                            }
                            T* tail = kept->values + packs * B::width;
                            std::copy_n(
                                b.workspace.step_storage().a.data(), b.robots() * b.nv(), tail);
                            const std::uint64_t version = b.parameter_version;
                            std::memcpy(tail + b.robots() * b.nv(), &version, sizeof(version));
                        });
                        return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                            nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                                kept->values, { entries }, kept->owner)),
                            PyConstraintResult(result));
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                    "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                    "external_forces"_a = none, "applied"_a = none, "applied_forces"_a = none,
                    "release_gil"_a = true);
                sub.def(
                    "_constrained_step_vjp_from_factors",
                    [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                        const In2<T>& v, const FactorStorage<T>& kept, const In2<T>& lambda, T dt,
                        const In2<T>& v_next, const std::optional<In2<T>>& q_next_bar,
                        const std::optional<In2<T>>& v_next_bar,
                        const std::optional<In2<T>>& lambda_bar,
                        const PyConstraintSettings* settings,
                        const std::optional<In2<T>>& references,
                        const std::optional<In3<T>>& external_forces,
                        const articulus::ContactSet<T>* applied,
                        const std::optional<In2<T>>& applied_forces, bool release_gil) {
                        using Kept = simd::detail::ConstrainedFactors<T, B::width>;
                        using DirectKept = simd::detail::DirectFactors<T, B::width>;
                        using pack_type = typename Kept::pack_type;
                        const T* pq = input(b, q, b.nq(), "q");
                        const T* pv = input(b, v, b.nv(), "v");
                        const T* pv_next = input(b, v_next, b.nv(), "v_next");
                        const T* wrenches = wrenches_of(b, external_forces, "external_forces");
                        const T* r = refs(b, contacts, references);
                        const T* pq_bar
                            = tangent_of(b, q_next_bar, "q_next_bar must hold nv values per robot");
                        const T* pv_bar
                            = tangent_of(b, v_next_bar, "v_next_bar must hold nv values per robot");
                        const T* pl = bar_of(b, contacts, lambda_bar,
                            "lambda_bar must hold force_dimension values per robot");
                        require(lambda.size()
                                == static_cast<std::size_t>(contacts.force_dimension())
                                    * b.robots(),
                            "lambda must hold force_dimension values per robot");
                        const auto s = constraint_settings<T>(settings);
                        const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                        Out q_bar(b, b.nv()), v_bar(b, b.nv()), tau_bar(b, b.nv());
                        ContactArguments<T> given(
                            applied, applied_forces, std::optional<In2<T>> { }, b.robots());
                        std::optional<Out> forces_bar;
                        if (given) {
                            forces_bar.emplace(
                                b, static_cast<std::size_t>(given.set->force_dimension()));
                            given.forces.cotangents = forces_bar->data();
                        }
                        const auto* forces = given ? &given.forces : nullptr;
                        run_native(b.mutex, release_gil, [&] {
                            const std::size_t packs = direct
                                ? DirectKept::packs(b.model(), contacts, b.workspace)
                                : Kept::packs(b.model(), b.workspace);
                            require(kept.shape(0) == kept_entries<T>(packs, b.robots(), b.nv()),
                                "factors: wrong size for this workspace");
                            const AlignedStorage<T, pack_type> aligned(kept);
                            const T* a = aligned.data() + packs * B::width;
                            if (stored_version(a + b.robots() * b.nv()) != b.parameter_version) {
                                throw std::runtime_error(
                                    "the workspace's per-robot parameters changed between forward "
                                    "and backward; run backward before uploading new ones");
                            }
                            if (direct) {
                                DirectKept factors(
                                    b.model(), contacts, b.workspace, aligned.packs());
                                simd::detail::direct_constrained_step_vjp_from_factors(b.model(),
                                    b.workspace, contacts, pq, pv, a, lambda.data(), dt, pv_next,
                                    pq_bar, pv_bar, pl, s, factors, q_bar.data(), v_bar.data(),
                                    tau_bar.data(), r, forces, wrenches);
                            } else {
                                Kept factors(b.model(), b.workspace, aligned.packs());
                                simd::detail::constrained_step_vjp_from_factors(b.model(),
                                    b.workspace, contacts, pq, pv, a, lambda.data(), dt, pv_next,
                                    pq_bar, pv_bar, pl, s, factors, q_bar.data(), v_bar.data(),
                                    tau_bar.data(), r, forces, wrenches);
                            }
                        });
                        return given ? nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object,
                                           forces_bar->object)
                                     : nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object);
                    },
                    "workspace"_a, "contacts"_a, "q"_a, "v"_a, "factors"_a, "lambda"_a, "dt"_a,
                    "v_next"_a, nb::kw_only(), "q_next_bar"_a = none, "v_next_bar"_a = none,
                    "lambda_bar"_a = none, "settings"_a = none, "references"_a = none,
                    "external_forces"_a = none, "applied"_a = none, "applied_forces"_a = none,
                    "release_gil"_a = true);
            };
            bind_steps("Coordinate arrays (batch, n), contact arrays (batch, force_dimension):");
            sub.def(
                "constrained_aba_derivatives",
                [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& v, const In2<T>& tau, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& references,
                    const std::optional<In3<T>>& external_forces, bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(tau, b.robots(), b.nv(), "tau");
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
                "result): matrices (batch, rows, nv).");
            sub.def(
                "step_derivatives",
                [=](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, T dt,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(tau, b.robots(), b.nv(), "tau");
                    const T* wrenches = wrench_data(b, external_forces);
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    const std::size_t n = b.nv();
                    MatOut<T> dq_dq(b, n, n, true), dq_dv(b, n, n, true), dq_dtau(b, n, n, true),
                        dv_dq(b, n, n, true), dv_dv(b, n, n, true), dv_dtau(b, n, n, true);
                    VecOut<T> q_next(b, b.nq()), v_next(b, n);
                    run_native(b.mutex, release_gil, [&] {
                        simd::step_derivatives(b.model(), b.workspace, q.data(), v.data(),
                            tau.data(), dt, wrenches, contact ? &contact.forces : nullptr,
                            q_next.data(), v_next.data(), dq_dq.data(), dq_dv.data(),
                            dq_dtau.data(), dv_dq.data(), dv_dv.data(), dv_dtau.data());
                    });
                    return nb::make_tuple(dq_dq.object, dq_dv.object, dq_dtau.object, dv_dq.object,
                        dv_dv.object, dv_dtau.object, q_next.object, v_next.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "release_gil"_a = true,
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "q_next, v_next): dense (batch, nv, nv) Jacobians of step.");
            sub.def(
                "constrained_step_derivatives",
                [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& v, const In2<T>& tau, T dt, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& references,
                    const std::optional<In3<T>>& external_forces, bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(v, b.robots(), b.nv(), "v");
                    require_shape(tau, b.robots(), b.nv(), "tau");
                    const auto s = constraint_settings<T>(settings);
                    const T* r = refs(b, contacts, references);
                    const T* wrenches = wrench_data(b, external_forces);
                    const std::size_t n = b.nv(), rows = rows_of(contacts);
                    MatOut<T> dq_dq(b, n, n, true), dq_dv(b, n, n, true), dq_dtau(b, n, n, true),
                        dv_dq(b, n, n, true), dv_dv(b, n, n, true), dv_dtau(b, n, n, true),
                        dl_dq(b, rows, n, true), dl_dv(b, rows, n, true), dl_dtau(b, rows, n, true);
                    VecOut<T> q_next(b, b.nq()), v_next(b, n), lambda(b, rows);
                    articulus::ConstraintResult<T> result;
                    run_native(b.mutex, release_gil, [&] {
                        result = simd::constrained_step_derivatives(b.model(), b.workspace,
                            contacts, q.data(), v.data(), tau.data(), dt, s, q_next.data(),
                            v_next.data(), lambda.data(), dq_dq.data(), dq_dv.data(),
                            dq_dtau.data(), dv_dq.data(), dv_dv.data(), dv_dtau.data(),
                            dl_dq.data(), dl_dv.data(), dl_dtau.data(), r, wrenches);
                    });
                    return nb::make_tuple(dq_dq.object, dq_dv.object, dq_dtau.object, dv_dq.object,
                        dv_dv.object, dv_dtau.object, dl_dq.object, dl_dv.object, dl_dtau.object,
                        q_next.object, v_next.object, lambda.object, PyConstraintResult(result));
                },
                "workspace"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                "settings"_a = none, "references"_a = none, "external_forces"_a = none,
                "release_gil"_a = true,
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "dlambda/dq, dlambda/dv, dlambda/dtau, q_next, v_next, lambda, result): dense "
                "Jacobians of constrained_step.");
            sub.def(
                "impulse_dynamics_derivatives",
                [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q,
                    const In2<T>& v, T restitution, const PyConstraintSettings* settings,
                    bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
                    require_shape(v, b.robots(), b.nv(), "v");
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
                "matrices (batch, rows, nv).");
            sub.def(
                "delassus",
                [=](B& b, const articulus::ContactSet<T>& contacts, const In2<T>& q, T damping,
                    bool release_gil) {
                    require_shape(q, b.robots(), b.nq(), "q");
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
                "Every robot's Delassus matrix plus damping I, (batch, force_dimension, "
                "force_dimension).");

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
                                external_forces_data(b, external_forces, "external_forces"),
                                forces..., tau.data());
                        });
                    });
                    return tau.object;
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "Inverse dynamics, shape (batch, nv). external_forces: (batch, num_bodies, 6), "
                "matching the native C++ SIMD robot-major layout.");
            sub.def(
                "aba",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool keep_factors,
                    bool release_gil) -> nb::object {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    VecOut<T> a(b, b.nv());
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    const T* ext = external_forces_data(b, external_forces, "external_forces");
                    if (!keep_factors) {
                        run_native(b.mutex, release_gil, [&] {
                            contact.call([&](const auto&... forces) {
                                simd::aba(b.model(), b.workspace, pq, pv, ptau, ext, forces...,
                                    a.data());
                            });
                        });
                        return a.object;
                    }
                    require(!contact, "aba(..., keep_factors=True) does not support contacts");
                    std::size_t packs { };
                    run_native(b.mutex, release_gil,
                        [&] { packs = Factors<T>::packs(b.model(), b.workspace); });
                    const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                    auto handle = std::make_unique<KeptFactorsHandle<T>>(
                        entries, packs, b.robots(), b.nv(), b.parameter_version);
                    run_native(b.mutex, release_gil, [&] {
                        Factors<T> factors(b.model(), b.workspace,
                            reinterpret_cast<typename Factors<T>::pack_type*>(
                                handle->storage.values));
                        simd::detail::aba_keep_factors(
                            b.model(), b.workspace, factors, pq, pv, ptau, ext, a.data());
                        T* tail = handle->storage.values + packs * B::width;
                        std::copy_n(a.data(), b.robots() * b.nv(), tail);
                        handle->parameter_version = b.parameter_version;
                    });
                    return nb::make_tuple(a.object, nb::cast(std::move(handle)));
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "keep_factors"_a = false,
                "release_gil"_a = true,
                "Forward dynamics, shape (batch, nv).");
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
                "Mass matrices, shape (batch, nv, nv).");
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
                "Inverse mass matrices, shape (batch, nv, nv).");
            sub.def(
                "rnea_derivatives",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, bool mass_matrix,
                    bool release_gil) -> nb::object {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    MatOut<T> dq(b, b.nv(), b.nv(), true), dv(b, b.nv(), b.nv(), true);
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In2<T>> { }, b.robots());
                    if (!mass_matrix) {
                        run_native(b.mutex, release_gil, [&] {
                            contact.call([&](const auto&... forces) {
                                simd::rnea_derivatives(b.model(), b.workspace, pq, pv, pa,
                                    external_forces_data(b, external_forces, "external_forces"),
                                    forces..., dq.data(), dv.data());
                            });
                        });
                        return nb::make_tuple(dq.object, dv.object);
                    }
                    MatOut<T> mass(b, b.nv(), b.nv(), true);
                    run_native(b.mutex, release_gil, [&] {
                        contact.call([&](const auto&... forces) {
                            simd::rnea_derivatives(b.model(), b.workspace, pq, pv, pa,
                                external_forces_data(b, external_forces, "external_forces"),
                                forces..., dq.data(), dv.data(), mass.data());
                        });
                    });
                    return nb::make_tuple(dq.object, dv.object, mass.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "mass_matrix"_a = false,
                "release_gil"_a = true,
                "(dtau/dq, dtau/dv), each (batch, nv, nv), or (dtau/dq, dtau/dv, M) when "
                "mass_matrix=True.");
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
                                external_forces_data(b, external_forces, "external_forces"),
                                forces..., dq.data(), dv.data(), dtau.data(), a.data());
                        });
                    });
                    return nb::make_tuple(dq.object, dv.object, dtau.object, a.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "release_gil"_a = true,
                "(da/dq, da/dv, da/dtau, a): each matrix (batch, nv, nv), a (batch, nv).");

            // ---- forward-mode (JVP) and reverse-mode (VJP) companions ----------------------
            sub.def(
                "rnea_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& da,
                    const std::optional<In3<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, int tangent_group,
                    const nb::object& param_tangents, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    if (tangent_group == 1) {
                        const T* pdq = input(b, dq, b.nv(), "dq");
                        const T* pdv = input(b, dv, b.nv(), "dv");
                        const T* pda = input(b, da, b.nv(), "da");
                        VecOut<T> tau(b, b.nv()), dtau(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, contact_force_tangents, b.robots());
                        HostParameterTangents<T> params(
                            param_tangents, b.robots(), b.bodies(), b.nv(), true);
                        const T* ext = external_forces_data(b, external_forces, "external_forces");
                        const T* dext = external_forces_data(
                            b, external_force_tangents, "external_force_tangents");
                        run_native(b.mutex, release_gil, [&] {
                            if (params.active()) {
                                simd::rnea_jvp(b.model(), b.workspace, pq, pv, pa, pdq, pdv, pda,
                                    params.get(), tau.data(), dtau.data(), ext, dext,
                                    contact ? &contact.forces : nullptr);
                            } else {
                                contact.call([&](const auto&... forces) {
                                    simd::rnea_jvp(b.model(), b.workspace, pq, pv, pa, pdq, pdv,
                                        pda, ext, dext, forces..., tau.data(), dtau.data());
                                });
                            }
                        });
                        return nb::make_tuple(tau.object, dtau.object);
                    }
                    const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* pdv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const T* pda = group_input(b, tangent_group, da, b.nv(), "da");
                    const T* dw = group_external_forces_data(
                        b, tangent_group, external_force_tangents, "external_force_tangents");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    HostParameterTangents<T> params(param_tangents, rows, b.bodies(), b.nv(), true);
                    VecOut<T> tau(b, b.nv()), dtau(rows, b.nv());
                    ContactArguments<T> contact(contacts, contact_forces, contact_force_tangents,
                        b.robots(), static_cast<std::size_t>(tangent_group));
                    auto group
                        = articulus::TangentGroup<T>(tangent_group)
                              .with_dq(pdq)
                              .with_dv(pdv)
                              .with_da(pda)
                              .with_external_forces(dw)
                              .with_contact_forces(contact ? contact.forces.tangents : nullptr)
                              .with_parameters(params.get());
                    const auto* c_ptr = contact ? &contact.forces : nullptr;
                    run_native(b.mutex, release_gil, [&] {
                        simd::rnea_jvp(b.model(), b.workspace, pq, pv, pa, group,
                            external_forces_data(b, external_forces, "external_forces"), tau.data(),
                            dtau.data(), c_ptr);
                    });
                    return nb::make_tuple(tau.object, dtau.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none, "tangent_group"_a = 1,
                "param_tangents"_a = none, "release_gil"_a = true,
                "Forward-mode (JVP) companion to rnea: (tau, dtau), each (batch, nv).");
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
                "M(q) @ x directly, without assembling M, shape (batch, nv).");
            sub.def(
                "aba_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dtau,
                    const std::optional<In3<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, int tangent_group,
                    const nb::object& param_tangents, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    if (tangent_group == 1) {
                        const T* pdq = input(b, dq, b.nv(), "dq");
                        const T* pdv = input(b, dv, b.nv(), "dv");
                        const T* pdtau = input(b, dtau, b.nv(), "dtau");
                        VecOut<T> a(b, b.nv()), da(b, b.nv());
                        ContactArguments<T> contact(
                            contacts, contact_forces, contact_force_tangents, b.robots());
                        HostParameterTangents<T> params(
                            param_tangents, b.robots(), b.bodies(), b.nv(), true);
                        const T* ext = external_forces_data(b, external_forces, "external_forces");
                        const T* dext = external_forces_data(
                            b, external_force_tangents, "external_force_tangents");
                        run_native(b.mutex, release_gil, [&] {
                            if (params.active()) {
                                simd::aba_jvp(b.model(), b.workspace, pq, pv, ptau, pdq, pdv, pdtau,
                                    params.get(), a.data(), da.data(), ext, dext,
                                    contact ? &contact.forces : nullptr);
                            } else {
                                contact.call([&](const auto&... forces) {
                                    simd::aba_jvp(b.model(), b.workspace, pq, pv, ptau, pdq, pdv,
                                        pdtau, ext, dext, forces..., a.data(), da.data());
                                });
                            }
                        });
                        return nb::make_tuple(a.object, da.object);
                    }
                    const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* pdv = group_input(b, tangent_group, dv, b.nv(), "dv");
                    const T* pdtau = group_input(b, tangent_group, dtau, b.nv(), "dtau");
                    const T* dw = group_external_forces_data(
                        b, tangent_group, external_force_tangents, "external_force_tangents");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    HostParameterTangents<T> params(param_tangents, rows, b.bodies(), b.nv(), true);
                    VecOut<T> a(b, b.nv()), da(rows, b.nv());
                    ContactArguments<T> contact(contacts, contact_forces, contact_force_tangents,
                        b.robots(), static_cast<std::size_t>(tangent_group));
                    auto group
                        = articulus::TangentGroup<T>(tangent_group)
                              .with_dq(pdq)
                              .with_dv(pdv)
                              .with_dtau(pdtau)
                              .with_external_forces(dw)
                              .with_contact_forces(contact ? contact.forces.tangents : nullptr)
                              .with_parameters(params.get());
                    const auto* c_ptr = contact ? &contact.forces : nullptr;
                    run_native(b.mutex, release_gil, [&] {
                        simd::aba_jvp(b.model(), b.workspace, pq, pv, ptau, group,
                            external_forces_data(b, external_forces, "external_forces"), a.data(),
                            da.data(), c_ptr);
                    });
                    return nb::make_tuple(a.object, da.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none, "tangent_group"_a = 1,
                "param_tangents"_a = none, "release_gil"_a = true,
                "Forward-mode (JVP) companion to aba: (a, da), each (batch, nv).");
            sub.def(
                "inverse_mass_matvec",
                [](B& b, const In2<T>& q, const In2<T>& x, bool keep_factors,
                    bool release_gil) -> nb::object {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* px = input(b, x, b.nv(), "x");
                    VecOut<T> z(b, b.nv());
                    if (!keep_factors) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::inverse_mass_matvec(b.model(), b.workspace, pq, px, z.data());
                        });
                        return z.object;
                    }
                    std::size_t packs { };
                    run_native(b.mutex, release_gil,
                        [&] { packs = Factors<T>::packs(b.model(), b.workspace); });
                    const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                    auto handle = std::make_unique<KeptFactorsHandle<T>>(
                        entries, packs, b.robots(), b.nv(), b.parameter_version);
                    run_native(b.mutex, release_gil, [&] {
                        Factors<T> factors(b.model(), b.workspace,
                            reinterpret_cast<typename Factors<T>::pack_type*>(
                                handle->storage.values));
                        simd::detail::inverse_mass_matvec_keep_factors(
                            b.model(), b.workspace, factors, pq, px, z.data());
                        T* tail = handle->storage.values + packs * B::width;
                        std::copy_n(z.data(), b.robots() * b.nv(), tail);
                        handle->parameter_version = b.parameter_version;
                    });
                    return nb::make_tuple(z.object, nb::cast(std::move(handle)));
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "keep_factors"_a = false,
                "release_gil"_a = true,
                "M(q)^-1 @ x directly, without assembling the inverse mass matrix, shape (batch, "
                "nv).");
            sub.def(
                "rnea_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, const In2<T>& tau_bar,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, const nb::object& param_grads,
                    bool release_gil) {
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
                    HostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), b.nv(), true);
                    const T* ext = external_forces_data(b, external_forces, "external_forces");
                    run_native(b.mutex, release_gil, [&] {
                        if (pgrads.active()) {
                            simd::rnea_vjp(b.model(), b.workspace, pq, pv, pa, ptau_bar, tau.data(),
                                q_bar.data(), v_bar.data(), a_bar.data(), pgrads.get(), ext,
                                contact ? &contact.forces : nullptr);
                        } else {
                            contact.call([&](const auto&... forces) {
                                simd::rnea_vjp(b.model(), b.workspace, pq, pv, pa, ptau_bar, ext,
                                    forces..., tau.data(), q_bar.data(), v_bar.data(),
                                    a_bar.data());
                            });
                        }
                    });
                    nb::object out = contact
                        ? nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object,
                              lambda_bar->object)
                        : nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object);
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "tau_bar"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "param_grads"_a = none, "release_gil"_a = true,
                "Reverse-mode (VJP) companion to rnea: `(tau, q_bar, v_bar, a_bar[, lambda_bar][, "
                "param_grads])`.");
            sub.def(
                "aba_vjp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, const In2<T>& a_bar,
                    const std::optional<In3<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In2<T>>& contact_forces, const nb::object& param_grads,
                    const KeptFactorsHandle<T>* kept_factors, bool release_gil) {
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
                    HostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), b.nv(), true);
                    const T* ext = external_forces_data(b, external_forces, "external_forces");
                    run_native(b.mutex, release_gil, [&] {
                        if (kept_factors && !pgrads.active() && !contact) {
                            const std::size_t packs = Factors<T>::packs(b.model(), b.workspace);
                            require(kept_factors->robots == b.robots()
                                    && kept_factors->nv == b.nv()
                                    && kept_factors->packs == packs,
                                "factors: does not match this workspace");
                            if (kept_factors->parameter_version != b.parameter_version) {
                                throw std::runtime_error(
                                    "the workspace's per-robot parameters changed between forward "
                                    "and backward; run backward before uploading new ones");
                            }
                            using pack_type = typename Factors<T>::pack_type;
                            const T* saved_a = kept_factors->storage.values + packs * B::width;
                            std::copy_n(saved_a, b.robots() * b.nv(), a.data());
                            Factors<T> factors(b.model(), b.workspace,
                                reinterpret_cast<pack_type*>(kept_factors->storage.values));
                            simd::detail::aba_vjp_from_factors(b.model(), b.workspace, factors, pq,
                                pv, ptau, saved_a, pa_bar, ext, tau_bar.data(), q_bar.data(),
                                v_bar.data());
                        } else if (pgrads.active()) {
                            simd::aba_vjp(b.model(), b.workspace, pq, pv, ptau, pa_bar, a.data(),
                                tau_bar.data(), q_bar.data(), v_bar.data(), pgrads.get(), ext,
                                contact ? &contact.forces : nullptr);
                        } else {
                            contact.call([&](const auto&... forces) {
                                simd::aba_vjp(b.model(), b.workspace, pq, pv, ptau, pa_bar, ext,
                                    forces..., a.data(), tau_bar.data(), q_bar.data(),
                                    v_bar.data());
                            });
                        }
                    });
                    nb::object out = contact
                        ? nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object,
                              lambda_bar->object)
                        : nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object);
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "param_grads"_a = none, "factors"_a = none, "release_gil"_a = true,
                "Reverse-mode (VJP) companion to aba: `(a, tau_bar, q_bar, v_bar[, lambda_bar][, "
                "param_grads])`.");
            // Private (articulus.torch): aba also returning its factorization, a and the
            // parameter version in one array (see KeptBuffer; _aba_factors_layout gives the
            // factors' entries per group of `width` robots, and `width`), and aba_vjp from it.
            sub.def(
                "_aba_factors_layout",
                [](B& b) {
                    std::size_t packs { };
                    {
                        nb::gil_scoped_release release;
                        std::lock_guard<std::mutex> lock(b.mutex);
                        const std::size_t groups = static_cast<std::size_t>(
                            std::max(b.workspace.packed_batch_size(), 1));
                        packs = Factors<T>::packs(b.model(), b.workspace) / groups;
                    }
                    return nb::make_tuple(packs * B::width, B::width);
                },
                "workspace"_a);
            sub.def(
                "_aba_factors_layout",
                [](PyModel<T>& model) {
                    articulus::simd::Workspace<T, B::width> workspace(model.model, 1, 1);
                    const std::size_t packs = Factors<T>::packs(model.model, workspace);
                    return nb::make_tuple(packs * B::width, B::width);
                },
                "model"_a);
            sub.def(
                "_aba_keep_factors",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    VecOut<T> a(b, b.nv());
                    std::size_t packs { };
                    run_native(b.mutex, release_gil,
                        [&] { packs = Factors<T>::packs(b.model(), b.workspace); });
                    const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                    // The capsule is a Python object: made before the GIL is released.
                    auto kept = std::make_unique<KeptBuffer<T>>(entries);
                    run_native(b.mutex, release_gil, [&] {
                        Factors<T> factors(b.model(), b.workspace,
                            reinterpret_cast<typename Factors<T>::pack_type*>(kept->values));
                        simd::detail::aba_keep_factors(b.model(), b.workspace, factors, pq, pv,
                            ptau, static_cast<const T*>(nullptr), a.data());
                        T* tail = kept->values + packs * B::width;
                        std::copy_n(a.data(), b.robots() * b.nv(), tail);
                        const std::uint64_t version = b.parameter_version;
                        std::memcpy(tail + b.robots() * b.nv(), &version, sizeof(version));
                    });
                    return nb::make_tuple(a.object,
                        nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                            kept->values, { entries }, kept->owner)));
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_aba_vjp_from_factors",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& tau,
                    const FactorStorage<T>& kept, const In2<T>& a_bar, bool release_gil) {
                    using pack_type = typename Factors<T>::pack_type;
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ptau = input(b, tau, b.nv(), "tau");
                    const T* pa_bar = input(b, a_bar, b.nv(), "a_bar");
                    VecOut<T> tau_bar(b, b.nv()), q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        const std::size_t packs = Factors<T>::packs(b.model(), b.workspace);
                        require(kept.shape(0) == kept_entries<T>(packs, b.robots(), b.nv()),
                            "factors: wrong size for this workspace");
                        const AlignedStorage<T, pack_type> aligned(kept);
                        const T* a = aligned.data() + packs * B::width;
                        if (stored_version(a + b.robots() * b.nv()) != b.parameter_version) {
                            throw std::runtime_error(
                                "the workspace's per-robot parameters changed between forward "
                                "and backward; run backward before uploading new ones");
                        }
                        Factors<T> factors(b.model(), b.workspace, aligned.packs());
                        simd::detail::aba_vjp_from_factors(b.model(), b.workspace, factors, pq, pv,
                            ptau, a, pa_bar, static_cast<const T*>(nullptr), tau_bar.data(),
                            q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(tau_bar.object, q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "tau"_a, "factors"_a, "a_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            const auto mass_matvec_jvp_fn = [](B& b, const In2<T>& q, const In2<T>& x,
                                                const In2<T>& dq, const In2<T>& dx,
                                                int tangent_group, bool release_gil) {
                const T* pq = input(b, q, b.nq(), "q");
                const T* px = input(b, x, b.nv(), "x");
                if (tangent_group == 1) {
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    const T* pdx = input(b, dx, b.nv(), "dx");
                    VecOut<T> y(b, b.nv()), dy(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::detail::mass_matvec_jvp(
                            b.model(), b.workspace, pq, px, pdq, pdx, y.data(), dy.data());
                    });
                    return nb::make_tuple(y.object, dy.object);
                }
                const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                const T* pdx = group_input(b, tangent_group, dx, b.nv(), "dx");
                const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                VecOut<T> y(b, b.nv()), dy(rows, b.nv());
                auto group = articulus::TangentGroup<T>(tangent_group).with_dq(pdq).with_dx(pdx);
                run_native(b.mutex, release_gil, [&] {
                    simd::detail::mass_matvec_jvp(
                        b.model(), b.workspace, pq, px, group, y.data(), dy.data());
                });
                return nb::make_tuple(y.object, dy.object);
            };
            sub.def("_mass_matvec_jvp", mass_matvec_jvp_fn, "workspace"_a, "q"_a, "x"_a, "dq"_a,
                "dx"_a, nb::kw_only(), "tangent_group"_a = 1, "release_gil"_a = true);
            sub.def("mass_matvec_jvp", mass_matvec_jvp_fn, "workspace"_a, "q"_a, "x"_a, "dq"_a,
                "dx"_a, nb::kw_only(), "tangent_group"_a = 1, "release_gil"_a = true,
                "(y, dy) for y = M(q) x along (dq, dx); supports tangent_group >= 1.");
            const auto inverse_mass_matvec_jvp_fn = [](B& b, const In2<T>& q, const In2<T>& x,
                                                        const In2<T>& dq, const In2<T>& dx,
                                                        int tangent_group, bool release_gil) {
                const T* pq = input(b, q, b.nq(), "q");
                const T* px = input(b, x, b.nv(), "x");
                if (tangent_group == 1) {
                    const T* pdq = input(b, dq, b.nv(), "dq");
                    const T* pdx = input(b, dx, b.nv(), "dx");
                    VecOut<T> z(b, b.nv()), dz(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::detail::inverse_mass_matvec_jvp(
                            b.model(), b.workspace, pq, px, pdq, pdx, z.data(), dz.data());
                    });
                    return nb::make_tuple(z.object, dz.object);
                }
                const T* pdq = group_input(b, tangent_group, dq, b.nv(), "dq");
                const T* pdx = group_input(b, tangent_group, dx, b.nv(), "dx");
                const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                VecOut<T> z(b, b.nv()), dz(rows, b.nv());
                auto group = articulus::TangentGroup<T>(tangent_group).with_dq(pdq).with_dx(pdx);
                run_native(b.mutex, release_gil, [&] {
                    simd::detail::inverse_mass_matvec_jvp(
                        b.model(), b.workspace, pq, px, group, z.data(), dz.data());
                });
                return nb::make_tuple(z.object, dz.object);
            };
            sub.def("_inverse_mass_matvec_jvp", inverse_mass_matvec_jvp_fn, "workspace"_a, "q"_a,
                "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true);
            sub.def("inverse_mass_matvec_jvp", inverse_mass_matvec_jvp_fn, "workspace"_a, "q"_a,
                "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "tangent_group"_a = 1, "release_gil"_a = true,
                "(z, dz) for z = M(q)^-1 x along (dq, dx); supports tangent_group >= 1.");
            sub.def(
                "potential_energy_jvp",
                [](B& b, const In2<T>& q, const In2<T>& dq, int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pdq = tangent_group == 1
                        ? input(b, dq, b.nv(), "dq")
                        : group_input(b, tangent_group, dq, b.nv(), "dq");
                    const std::size_t robots = b.robots();
                    const std::size_t nv = b.nv();
                    const std::size_t tg = static_cast<std::size_t>(tangent_group);
                    Owned<T> energy(robots);
                    std::vector<T> q_bar(robots * nv);
                    run_native(b.mutex, release_gil, [&] {
                        simd::potential_energy(
                            b.model(), b.workspace, pq, energy.data(), q_bar.data());
                    });
                    Owned<T> denergy(robots * tg);
                    for (std::size_t r = 0; r < robots; ++r) {
                        for (std::size_t k = 0; k < tg; ++k) {
                            T acc = T(0);
                            const T* g = q_bar.data() + r * nv;
                            const T* d = pdq + (r * tg + k) * nv;
                            for (std::size_t j = 0; j < nv; ++j) {
                                acc += g[j] * d[j];
                            }
                            denergy.data()[r * tg + k] = acc;
                        }
                    }
                    return nb::make_tuple(
                        make_vector(energy, robots), make_vector(denergy, robots * tg));
                },
                "workspace"_a, "q"_a, "dq"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "(V, dV): potential energy (batch,) and directional derivative (batch * "
                "tangent_group,).");
            sub.def(
                "kinetic_energy_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& dq, const In2<T>& dv,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pdq = tangent_group == 1
                        ? input(b, dq, b.nv(), "dq")
                        : group_input(b, tangent_group, dq, b.nv(), "dq");
                    const T* pdv = tangent_group == 1
                        ? input(b, dv, b.nv(), "dv")
                        : group_input(b, tangent_group, dv, b.nv(), "dv");
                    const std::size_t robots = b.robots();
                    const std::size_t nv = b.nv();
                    const std::size_t tg = static_cast<std::size_t>(tangent_group);
                    Owned<T> energy(robots);
                    std::vector<T> q_bar(robots * nv), v_bar(robots * nv);
                    run_native(b.mutex, release_gil, [&] {
                        simd::kinetic_energy(b.model(), b.workspace, pq, pv, energy.data(),
                            q_bar.data(), v_bar.data());
                    });
                    Owned<T> denergy(robots * tg);
                    for (std::size_t r = 0; r < robots; ++r) {
                        for (std::size_t k = 0; k < tg; ++k) {
                            T acc = T(0);
                            const T* gq = q_bar.data() + r * nv;
                            const T* gv = v_bar.data() + r * nv;
                            const T* dq_r = pdq + (r * tg + k) * nv;
                            const T* dv_r = pdv + (r * tg + k) * nv;
                            for (std::size_t j = 0; j < nv; ++j) {
                                acc += gq[j] * dq_r[j] + gv[j] * dv_r[j];
                            }
                            denergy.data()[r * tg + k] = acc;
                        }
                    }
                    return nb::make_tuple(
                        make_vector(energy, robots), make_vector(denergy, robots * tg));
                },
                "workspace"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "tangent_group"_a = 1,
                "release_gil"_a = true,
                "(T, dT): kinetic energy (batch,) and directional derivative (batch * "
                "tangent_group,).");
            // Private (articulus.torch): inverse_mass_matvec also returning its factorization,
            // z and the parameter version in one array (as _aba_keep_factors, with z for a), and
            // inverse_mass_matvec_vjp from it.
            sub.def(
                "_inverse_mass_matvec_keep_factors",
                [](B& b, const In2<T>& q, const In2<T>& x, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* px = input(b, x, b.nv(), "x");
                    VecOut<T> z(b, b.nv());
                    std::size_t packs { };
                    run_native(b.mutex, release_gil,
                        [&] { packs = Factors<T>::packs(b.model(), b.workspace); });
                    const std::size_t entries = kept_entries<T>(packs, b.robots(), b.nv());
                    // The capsule is a Python object: made before the GIL is released.
                    auto kept = std::make_unique<KeptBuffer<T>>(entries);
                    run_native(b.mutex, release_gil, [&] {
                        Factors<T> factors(b.model(), b.workspace,
                            reinterpret_cast<typename Factors<T>::pack_type*>(kept->values));
                        simd::detail::inverse_mass_matvec_keep_factors(
                            b.model(), b.workspace, factors, pq, px, z.data());
                        T* tail = kept->values + packs * B::width;
                        std::copy_n(z.data(), b.robots() * b.nv(), tail);
                        const std::uint64_t version = b.parameter_version;
                        std::memcpy(tail + b.robots() * b.nv(), &version, sizeof(version));
                    });
                    return nb::make_tuple(z.object,
                        nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                            kept->values, { entries }, kept->owner)));
                },
                "workspace"_a, "q"_a, "x"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_inverse_mass_matvec_vjp_from_factors",
                [](B& b, const In2<T>& q, const FactorStorage<T>& kept, const In2<T>& z_bar,
                    bool release_gil) {
                    using pack_type = typename Factors<T>::pack_type;
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pz_bar = input(b, z_bar, b.nv(), "z_bar");
                    VecOut<T> q_bar(b, b.nv()), x_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        const std::size_t packs = Factors<T>::packs(b.model(), b.workspace);
                        require(kept.shape(0) == kept_entries<T>(packs, b.robots(), b.nv()),
                            "factors: wrong size for this workspace");
                        const AlignedStorage<T, pack_type> aligned(kept);
                        const T* z = aligned.data() + packs * B::width;
                        if (stored_version(z + b.robots() * b.nv()) != b.parameter_version) {
                            throw std::runtime_error(
                                "the workspace's per-robot parameters changed between forward "
                                "and backward; run backward before uploading new ones");
                        }
                        Factors<T> factors(b.model(), b.workspace, aligned.packs());
                        simd::detail::inverse_mass_matvec_vjp_from_factors(b.model(), b.workspace,
                            factors, pq, z, pz_bar, q_bar.data(), x_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, x_bar.object);
                },
                "workspace"_a, "q"_a, "factors"_a, "z_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            // Private (articulus.torch): centroidal_momentum also returning the center of mass
            // and its velocity (6 values per robot) and the parameter version in one array, and
            // centroidal_momentum_vjp from it.
            sub.def(
                "_centroidal_momentum_keep_center",
                [](B& b, const In2<T>& q, const In2<T>& v, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    VecOut<T> h(b, 6);
                    const std::size_t entries = b.robots() * 6 + version_entries<T>;
                    // The capsule is a Python object: made before the GIL is released.
                    auto kept = std::make_unique<KeptBuffer<T>>(entries);
                    run_native(b.mutex, release_gil, [&] {
                        simd::detail::centroidal_momentum_keep_center(
                            b.model(), b.workspace, pq, pv, h.data(), kept->values);
                        const std::uint64_t version = b.parameter_version;
                        std::memcpy(kept->values + b.robots() * 6, &version, sizeof(version));
                    });
                    return nb::make_tuple(h.object,
                        nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                            kept->values, { entries }, kept->owner)));
                },
                "workspace"_a, "q"_a, "v"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_centroidal_momentum_vjp_from_center",
                [](B& b, const In2<T>& q, const In2<T>& v, const FactorStorage<T>& kept,
                    const In2<T>& h_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* ph_bar = input(b, h_bar, 6, "h_bar");
                    require(kept.shape(0) == b.robots() * 6 + version_entries<T>,
                        "center: wrong size for this workspace");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        if (stored_version(kept.data() + b.robots() * 6) != b.parameter_version) {
                            throw std::runtime_error(
                                "the workspace's per-robot parameters changed between forward "
                                "and backward; run backward before uploading new ones");
                        }
                        simd::detail::centroidal_momentum_vjp_from_center(b.model(), b.workspace,
                            pq, pv, kept.data(), ph_bar, q_bar.data(), v_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "center"_a, "h_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_centroidal_map_transpose_matvec_keep_center",
                [](B& b, const In2<T>& q, const In2<T>& f, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pf = input(b, f, 6, "f");
                    VecOut<T> y(b, b.nv());
                    const std::size_t entries = b.robots() * 6 + version_entries<T>;
                    auto kept = std::make_unique<KeptBuffer<T>>(entries);
                    run_native(b.mutex, release_gil, [&] {
                        simd::detail::centroidal_map_transpose_matvec_keep_center(
                            b.model(), b.workspace, pq, pf, y.data(), kept->values);
                        const std::uint64_t version = b.parameter_version;
                        std::memcpy(kept->values + b.robots() * 6, &version, sizeof(version));
                    });
                    return nb::make_tuple(y.object,
                        nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                            kept->values, { entries }, kept->owner)));
                },
                "workspace"_a, "q"_a, "f"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_centroidal_map_transpose_matvec_vjp_from_center",
                [](B& b, const In2<T>& q, const In2<T>& f, const FactorStorage<T>& kept,
                    const In2<T>& y_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pf = input(b, f, 6, "f");
                    const T* py_bar = input(b, y_bar, b.nv(), "y_bar");
                    require(kept.shape(0) == b.robots() * 6 + version_entries<T>,
                        "center: wrong size for this workspace");
                    VecOut<T> q_bar(b, b.nv()), f_bar(b, 6);
                    run_native(b.mutex, release_gil, [&] {
                        if (stored_version(kept.data() + b.robots() * 6) != b.parameter_version) {
                            throw std::runtime_error(
                                "the workspace's per-robot parameters changed between forward "
                                "and backward; run backward before uploading new ones");
                        }
                        simd::detail::centroidal_map_transpose_matvec_vjp_from_center(b.model(),
                            b.workspace, pq, kept.data(), pf, py_bar, q_bar.data(), f_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, f_bar.object);
                },
                "workspace"_a, "q"_a, "f"_a, "center"_a, "y_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            sub.def(
                "_centroidal_momentum_time_variation_keep_center",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    VecOut<T> dh(b, 6);
                    const std::size_t entries = b.robots() * 6 + version_entries<T>;
                    auto kept = std::make_unique<KeptBuffer<T>>(entries);
                    run_native(b.mutex, release_gil, [&] {
                        simd::detail::centroidal_momentum_time_variation_keep_center(
                            b.model(), b.workspace, pq, pv, pa, dh.data(), kept->values);
                        const std::uint64_t version = b.parameter_version;
                        std::memcpy(kept->values + b.robots() * 6, &version, sizeof(version));
                    });
                    return nb::make_tuple(dh.object,
                        nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                            kept->values, { entries }, kept->owner)));
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_centroidal_momentum_time_variation_vjp_from_center",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a,
                    const FactorStorage<T>& kept, const In2<T>& dh_bar, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    const T* pdh_bar = input(b, dh_bar, 6, "dh_bar");
                    require(kept.shape(0) == b.robots() * 6 + version_entries<T>,
                        "center: wrong size for this workspace");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        if (stored_version(kept.data() + b.robots() * 6) != b.parameter_version) {
                            throw std::runtime_error(
                                "the workspace's per-robot parameters changed between forward "
                                "and backward; run backward before uploading new ones");
                        }
                        simd::detail::centroidal_momentum_time_variation_vjp_from_center(b.model(),
                            b.workspace, pq, pv, pa, kept.data(), pdh_bar, q_bar.data(),
                            v_bar.data(), a_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, "center"_a, "dh_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
            // Private (articulus.torch): rnea also returning its kept state and the parameter
            // version in one array (the state's packs, then the version, as for aba above), and
            // rnea_vjp from it.
            sub.def(
                "_rnea_state_layout",
                [](PyModel<T>& model) {
                    articulus::simd::Workspace<T, B::width> workspace(model.model, 1, 1);
                    return nb::make_tuple(
                        RneaState<T>::packs(model.model, workspace) * B::width, B::width);
                },
                "model"_a);
            sub.def(
                "_rnea_keep_state",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    VecOut<T> tau(b, b.nv());
                    const std::size_t packs = RneaState<T>::packs(b.model(), b.workspace);
                    const std::size_t entries = packs * B::width + version_entries<T>;
                    // The capsule is a Python object: made before the GIL is released.
                    auto kept = std::make_unique<KeptBuffer<T>>(entries);
                    run_native(b.mutex, release_gil, [&] {
                        RneaState<T> state(b.model(), b.workspace,
                            reinterpret_cast<typename RneaState<T>::pack_type*>(kept->values));
                        simd::detail::rnea_keep_state(b.model(), b.workspace, state, pq, pv, pa,
                            static_cast<const T*>(nullptr), tau.data());
                        const std::uint64_t version = b.parameter_version;
                        std::memcpy(kept->values + packs * B::width, &version, sizeof(version));
                    });
                    return nb::make_tuple(tau.object,
                        nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(
                            kept->values, { entries }, kept->owner)));
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "release_gil"_a = true);
            sub.def(
                "_rnea_vjp_from_state",
                [](B& b, const In2<T>& v, const In2<T>& a, const FactorStorage<T>& kept,
                    const In2<T>& tau_bar, bool release_gil) {
                    using pack_type = typename RneaState<T>::pack_type;
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    const T* ptau_bar = input(b, tau_bar, b.nv(), "tau_bar");
                    const std::size_t packs = RneaState<T>::packs(b.model(), b.workspace);
                    require(kept.shape(0) == packs * B::width + version_entries<T>,
                        "state: wrong size for this workspace");
                    VecOut<T> q_bar(b, b.nv()), v_bar(b, b.nv()), a_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        const AlignedStorage<T, pack_type> aligned(kept);
                        if (stored_version(aligned.data() + packs * B::width)
                            != b.parameter_version) {
                            throw std::runtime_error(
                                "the workspace's per-robot parameters changed between forward and "
                                "backward; run backward before uploading new ones");
                        }
                        const RneaState<T> state(b.model(), b.workspace, aligned.packs());
                        simd::detail::rnea_vjp_from_state(b.model(), b.workspace, state, pv, pa,
                            ptau_bar, static_cast<const T*>(nullptr), q_bar.data(), v_bar.data(),
                            a_bar.data());
                    });
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "workspace"_a, "v"_a, "a"_a, "state"_a, "tau_bar"_a, nb::kw_only(),
                "release_gil"_a = true);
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
                "Reverse-mode (VJP) companion to mass_matvec: (y, q_bar, x_bar), each (batch, "
                "nv).");
            sub.def(
                "inverse_mass_matvec_vjp",
                [](B& b, const In2<T>& q, const In2<T>& x, const In2<T>& z_bar,
                    const KeptFactorsHandle<T>* kept_factors, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* px = input(b, x, b.nv(), "x");
                    const T* pz_bar = input(b, z_bar, b.nv(), "z_bar");
                    VecOut<T> z(b, b.nv()), q_bar(b, b.nv()), x_bar(b, b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        if (kept_factors) {
                            const std::size_t packs = Factors<T>::packs(b.model(), b.workspace);
                            require(kept_factors->robots == b.robots()
                                    && kept_factors->nv == b.nv()
                                    && kept_factors->packs == packs,
                                "factors: does not match this workspace");
                            if (kept_factors->parameter_version != b.parameter_version) {
                                throw std::runtime_error(
                                    "the workspace's per-robot parameters changed between forward "
                                    "and backward; run backward before uploading new ones");
                            }
                            using pack_type = typename Factors<T>::pack_type;
                            const T* saved_z = kept_factors->storage.values + packs * B::width;
                            std::copy_n(saved_z, b.robots() * b.nv(), z.data());
                            Factors<T> factors(b.model(), b.workspace,
                                reinterpret_cast<pack_type*>(kept_factors->storage.values));
                            simd::detail::inverse_mass_matvec_vjp_from_factors(b.model(),
                                b.workspace, factors, pq, saved_z, pz_bar, q_bar.data(),
                                x_bar.data());
                        } else {
                            simd::inverse_mass_matvec_vjp(b.model(), b.workspace, pq, px, pz_bar,
                                z.data(), q_bar.data(), x_bar.data());
                        }
                    });
                    return nb::make_tuple(z.object, q_bar.object, x_bar.object);
                },
                "workspace"_a, "q"_a, "x"_a, "z_bar"_a, nb::kw_only(), "factors"_a = none,
                "release_gil"_a = true,
                "Reverse-mode (VJP) companion to inverse_mass_matvec: (z, q_bar, x_bar), each "
                "(batch, nv).");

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
                "Integrate every robot along v, shape (batch, nq).");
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
                "Geodesic interpolation, shape (batch, nq).");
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
                "The tangents v with integrate(q0, v, 1) = q1, shape (batch, nv).");
            sub.def(
                "integrate_jvp",
                [](B& b, const In2<T>& q, const In2<T>& v, T dt, const In2<T>& dq, const In2<T>& dv,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    require_shape(dq, rows, b.nv(), "dq");
                    require_shape(dv, rows, b.nv(), "dv");
                    VecOut<T> next(b, b.nq());
                    Owned<T> dnext(rows * b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::integrate_jvp(b.model(), b.workspace, input(b, q, b.nq(), "q"),
                            input(b, v, b.nv(), "v"), dt, dq.data(), dv.data(), next.data(),
                            dnext.data(), tangent_group);
                    });
                    return nb::make_tuple(next.object, make_matrix(dnext, rows, b.nv(), false));
                },
                "workspace"_a, "q"_a, "v"_a, "dt"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "Forward-mode (JVP) companion to integrate: (q_next, dq_next), shapes (batch, nq) "
                "and (batch, nv); dq and dq_next in the tangent layout of v.");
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
                "Reverse-mode (VJP) companion to integrate: (q_bar, v_bar), each (batch, nv).");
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
                "(dq_next/dq, dq_next/dv), each (batch, nv, nv).");
            sub.def(
                "difference_jvp",
                [](B& b, const In2<T>& q0, const In2<T>& q1, const In2<T>& dq0, const In2<T>& dq1,
                    int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    require_shape(dq0, rows, b.nv(), "dq0");
                    require_shape(dq1, rows, b.nv(), "dq1");
                    VecOut<T> v(b, b.nv());
                    Owned<T> dv(rows * b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::difference_jvp(b.model(), b.workspace, input(b, q0, b.nq(), "q0"),
                            input(b, q1, b.nq(), "q1"), dq0.data(), dq1.data(), v.data(), dv.data(),
                            tangent_group);
                    });
                    return nb::make_tuple(v.object, make_matrix(dv, rows, b.nv(), false));
                },
                "workspace"_a, "q0"_a, "q1"_a, "dq0"_a, "dq1"_a, nb::kw_only(),
                "tangent_group"_a = 1, "release_gil"_a = true,
                "Forward-mode (JVP) companion to difference: (v, dv), each (batch, nv).");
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
                "Reverse-mode (VJP) companion to difference: (q0_bar, q1_bar), each (batch, nv).");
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
                "(dv/dq0, dv/dq1), each (batch, nv, nv).");
            sub.def(
                "interpolate_jvp",
                [](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, const In2<T>& dq0,
                    const In2<T>& dq1, T dalpha, int tangent_group, bool release_gil) {
                    require(tangent_group >= 1, "tangent_group must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(tangent_group);
                    require_shape(dq0, rows, b.nv(), "dq0");
                    require_shape(dq1, rows, b.nv(), "dq1");
                    VecOut<T> q(b, b.nq());
                    Owned<T> dq(rows * b.nv());
                    run_native(b.mutex, release_gil, [&] {
                        simd::interpolate_jvp(b.model(), b.workspace, input(b, q0, b.nq(), "q0"),
                            input(b, q1, b.nq(), "q1"), alpha, dq0.data(), dq1.data(), dalpha,
                            q.data(), dq.data(), tangent_group);
                    });
                    return nb::make_tuple(q.object, make_matrix(dq, rows, b.nv(), false));
                },
                "workspace"_a, "q0"_a, "q1"_a, "alpha"_a, "dq0"_a, "dq1"_a, "dalpha"_a = T(0),
                nb::kw_only(), "tangent_group"_a = 1, "release_gil"_a = true,
                "Forward-mode (JVP) companion to interpolate: (q, dq), shapes (batch, nq) and "
                "(batch, nv); alpha and dalpha are shared by the batch.");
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
                "first two (batch, nv) and alpha_bar (batch,), each robot's cotangent of the "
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
                "(dq/dq0, dq/dq1, dq/dalpha): (batch, nv, nv) twice and (batch, nv).");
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
                "release_gil"_a = true, "Random valid configurations, shape (batch, nq).");
            sub.def(
                "neutral",
                [](B& b, bool release_gil) {
                    VecOut<T> q(b, b.nq());
                    run_native(b.mutex, release_gil,
                        [&] { simd::neutral(b.model(), b.workspace, q.data()); });
                    return q.object;
                },
                "workspace"_a, nb::kw_only(), "release_gil"_a = true,
                "The neutral configuration (the middle of the joint limits where they exist) of "
                "every robot, shape (batch, nq).");
            sub.def(
                "zero",
                [](B& b, bool release_gil) {
                    VecOut<T> q(b, b.nq());
                    run_native(b.mutex, release_gil,
                        [&] { simd::zero(b.model(), b.workspace, q.data()); });
                    return q.object;
                },
                "workspace"_a, nb::kw_only(), "release_gil"_a = true,
                "The all-zero configuration of every robot, shape (batch, nq).");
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
            // ---- dense RNEA parameter regressors & Jacobians -------------------------------
            sub.def(
                "joint_torque_regressor",
                [](B& b, const In2<T>& q, const In2<T>& v, const In2<T>& a, bool placements,
                    bool gravity, bool armature, bool damping, bool friction, bool joint_dynamics,
                    const std::optional<In3<T>>& external_forces, bool release_gil) -> nb::object {
                    const T* pq = input(b, q, b.nq(), "q");
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    const T* ext = external_forces_data(b, external_forces, "external_forces");
                    if (joint_dynamics) {
                        armature = true;
                        damping = true;
                        friction = true;
                    }
                    const bool multi = placements || gravity || armature || damping || friction;
                    auto Y = tensor_output<T>(nb::none(), b.robots(), b.nv(), b.bodies() * 10);
                    articulus::ParameterRegressorOutputs<T> outs { };
                    outs.inertial_params = Y.data;
                    if (!multi) {
                        run_native(b.mutex, release_gil, [&] {
                            simd::joint_torque_regressor(
                                b.model(), b.workspace, pq, pv, pa, outs, ext);
                        });
                        return Y.object;
                    }
                    nb::dict dict;
                    dict["inertial_params"] = Y.object;
                    std::optional<Output<T, Out3C<T>>> p_out, g_out;
                    std::optional<VecOut<T>> arm_out, damp_out, fric_out;
                    if (placements) {
                        p_out.emplace(nb::none(),
                            std::vector<std::size_t> { b.robots(), b.nv(), b.bodies() * 6 },
                            "placements");
                        outs.placements = p_out->data;
                        dict["placements"] = p_out->object;
                    }
                    if (gravity) {
                        g_out.emplace(nb::none(),
                            std::vector<std::size_t> { b.robots(), b.nv(), 3 }, "gravity");
                        outs.gravity = g_out->data;
                        dict["gravity"] = g_out->object;
                    }
                    if (armature) {
                        arm_out.emplace(b, b.nv());
                        outs.armature = arm_out->data();
                        dict["armature"] = arm_out->object;
                    }
                    if (damping) {
                        damp_out.emplace(b, b.nv());
                        outs.damping = damp_out->data();
                        dict["damping"] = damp_out->object;
                    }
                    if (friction) {
                        fric_out.emplace(b, b.nv());
                        outs.friction = fric_out->data();
                        dict["friction"] = fric_out->object;
                    }
                    run_native(b.mutex, release_gil, [&] {
                        simd::joint_torque_regressor(b.model(), b.workspace, pq, pv, pa, outs, ext);
                    });
                    return dict;
                },
                "workspace"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "placements"_a = false,
                "gravity"_a = false, "armature"_a = false, "damping"_a = false,
                "friction"_a = false, "joint_dynamics"_a = false, "external_forces"_a = none,
                "release_gil"_a = true,
                "Batched dense RNEA inertial regressor Y of shape (batch, nv, 10 * num_bodies), "
                "or a dict when any optional Jacobian flag is True.");
            sub.def(
                "rnea_gravity_jacobian",
                [](B& b, const In2<T>& q, bool release_gil) {
                    const T* pq = input(b, q, b.nq(), "q");
                    auto Jg = tensor_output<T>(nb::none(), b.robots(), b.nv(), 3);
                    run_native(b.mutex, release_gil,
                        [&] { simd::rnea_gravity_jacobian(b.model(), b.workspace, pq, Jg.data); });
                    return Jg.object;
                },
                "workspace"_a, "q"_a, nb::kw_only(), "release_gil"_a = true,
                "Lightweight O(N_b) batched gravity Jacobian d(tau)/d(g) of shape (batch, nv, 3).");
            sub.def(
                "rnea_joint_dynamics_jacobian",
                [](B& b, const In2<T>& v, const In2<T>& a, bool armature, bool damping,
                    bool friction, bool release_gil) {
                    const T* pv = input(b, v, b.nv(), "v");
                    const T* pa = input(b, a, b.nv(), "a");
                    std::optional<VecOut<T>> arm_out, damp_out, fric_out;
                    if (armature) {
                        arm_out.emplace(b, b.nv());
                    }
                    if (damping) {
                        damp_out.emplace(b, b.nv());
                    }
                    if (friction) {
                        fric_out.emplace(b, b.nv());
                    }
                    run_native(b.mutex, release_gil, [&] {
                        simd::rnea_joint_dynamics_jacobian(b.model(), b.workspace, pv, pa,
                            arm_out ? arm_out->data() : nullptr,
                            damp_out ? damp_out->data() : nullptr,
                            fric_out ? fric_out->data() : nullptr);
                    });
                    return nb::make_tuple(arm_out ? arm_out->object : nb::none(),
                        damp_out ? damp_out->object : nb::none(),
                        fric_out ? fric_out->object : nb::none());
                },
                "workspace"_a, "v"_a, "a"_a, nb::kw_only(), "armature"_a = true, "damping"_a = true,
                "friction"_a = true, "release_gil"_a = true,
                "Batched O(nv) joint-dynamics Jacobian diagonals: (d_armature, d_damping, "
                "d_friction), each (batch, nv) or None when disabled.");
        }

    } // namespace

    void bind_simd(nb::module_& m)
    {
        nb::module_ batch = m.def_submodule("batch",
            "Batched (packed SIMD) algorithms: many robots of one model in one call. Create a "
            "BatchWorkspace; arrays have the batch as their first axis.");
        bind_batch_precision<double>(batch, "");
        bind_batch_precision<float>(batch, "32");
    }

} // namespace articulus_py
