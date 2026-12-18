#pragma once

#include "common.hpp"

#include <articulus/cuda.hpp>

#include <articulus/algorithm/cuda/detail/aba_factors.hpp>
#include <articulus/algorithm/cuda/detail/centroidal_center.hpp>
#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>
#include <articulus/algorithm/cuda/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/cuda/detail/rnea_state.hpp>
#include <articulus/algorithm/cuda/detail/step_factors.hpp>

#include <cuda_runtime_api.h>

#include <map>
#include <random>

// The CUDA batch API. Same conventions as `articulus.batch`: the batch is the FIRST axis of every
// array ((batch, dim), which is the device layout). State is uploaded from numpy arrays into
// device memory, algorithms run there, and results are either downloaded (`download=True`, the
// default: the call synchronizes and returns numpy arrays) or kept on the device and fetched later
// with the Batch.download_* methods.

namespace articulus_py
{

    inline namespace cuda_detail
    {

        // (batch, dims) device rows from `source` into `destination`, enqueued on `stream`: the
        // Batch's arrays and torch tensors share the robot-major layout.
        template <class T>
        void copy_rows(T* destination, const T* source, int dims, int batch, cudaStream_t stream)
        {
            articulus::cuda::detail::check(cudaMemcpyAsync(destination, source,
                                               sizeof(T) * static_cast<std::size_t>(dims) * batch,
                                               cudaMemcpyDeviceToDevice, stream),
                "device row copy");
        }

        // A read-only CUDA input: accepted directly from a torch CUDA tensor's existing device
        // memory (no copy to access it -- nanobind imports it via DLPack), ordinary (batch, dims)
        // row-major, the Batch's own layout. Its caster (below) never converts a tensor of the
        // other precision: the float64 and float32 overloads of a call would otherwise both take
        // it, the one registered first would win and quietly compute in its own precision.
        template <class T>
        struct CudaIn2 : nb::ndarray<const T, nb::ndim<2>, nb::device::cuda, nb::c_contig>
        {
            using Base = nb::ndarray<const T, nb::ndim<2>, nb::device::cuda, nb::c_contig>;
            CudaIn2() = default;
            CudaIn2(const Base& base) : Base(base) { }
        };

        // A caller's CUDA output, written in place: (rows, dims) row-major of exactly T, never
        // converted (a converted copy would be written and dropped).
        template <class T>
        struct CudaOut2 : nb::ndarray<T, nb::ndim<2>, nb::device::cuda, nb::c_contig>
        {
            using Base = nb::ndarray<T, nb::ndim<2>, nb::device::cuda, nb::c_contig>;
            CudaOut2() = default;
            CudaOut2(const Base& base) : Base(base) { }
        };

        // The robot indices of a device-side parameter upload: a CUDA int32 vector.
        using CudaRobots
            = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::device::cuda, nb::c_contig>;

        inline const int* robot_data(const std::optional<CudaRobots>& robots)
        {
            return robots ? reinterpret_cast<const int*>(robots->data()) : nullptr;
        }

        template <class Array>
        inline void require_cuda_device(const Array& arr, int expected_device, const char* name)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            require(arr.device_id() == expected_device,
                std::string(name) + " must be on CUDA device " + std::to_string(expected_device)
                    + ", got device " + std::to_string(arr.device_id()));
#else
            (void)arr;
            (void)expected_device;
            (void)name;
#endif
        }

        // The rows of a device-side upload: one per given robot, or the whole batch.
        template <class Bound>
        std::size_t device_rows(const Bound& b, const std::optional<CudaRobots>& robots)
        {
            if (robots) {
                require_cuda_device(*robots, b.model.device_id, "robots");
                return robots->shape(0);
            }
            return b.robots();
        }

    } // namespace cuda_detail

} // namespace articulus_py

namespace nanobind::detail
{

    // A CudaIn2 takes a tensor of its precision only. With conversion allowed, that tensor may
    // still be made contiguous (as a plain ndarray argument would be); one of another dtype never
    // matches, so that overload resolution moves on to the overload of the tensor's own dtype.
    template <class T> struct type_caster<articulus_py::CudaIn2<T>>
    {
        using Base = typename articulus_py::CudaIn2<T>::Base;

        NB_TYPE_CASTER(articulus_py::CudaIn2<T>, make_caster<Base>::Name)

        bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept
        {
            const auto exact
                = static_cast<uint32_t>(flags & ~static_cast<uint32_t>(cast_flags::convert));
            make_caster<Base> base;
            if (base.from_python(src, exact, cleanup)) {
                value = articulus_py::CudaIn2<T>(base.value);
                return true;
            }
            if (!(flags & static_cast<uint32_t>(cast_flags::convert))) {
                return false;
            }
            make_caster<ndarray<>> any;
            if (!any.from_python(src, exact, cleanup) || any.value.dtype() != dtype<T>()) {
                return false;
            }
            if (!base.from_python(src, flags, cleanup)) {
                return false;
            }
            value = articulus_py::CudaIn2<T>(base.value);
            return true;
        }

        static handle from_cpp(
            const articulus_py::CudaIn2<T>& array, rv_policy policy, cleanup_list* cleanup) noexcept
        {
            return make_caster<Base>::from_cpp(array, policy, cleanup);
        }
    };

    template <class T> struct type_caster<articulus_py::CudaOut2<T>>
    {
        using Base = typename articulus_py::CudaOut2<T>::Base;

        NB_TYPE_CASTER(articulus_py::CudaOut2<T>, make_caster<Base>::Name)

        bool from_python(handle src, uint32_t flags, cleanup_list* cleanup) noexcept
        {
            const auto exact
                = static_cast<uint32_t>(flags & ~static_cast<uint32_t>(cast_flags::convert));
            make_caster<Base> base;
            if (!base.from_python(src, exact, cleanup)) {
                return false;
            }
            value = articulus_py::CudaOut2<T>(base.value);
            return true;
        }

        static handle from_cpp(const articulus_py::CudaOut2<T>& array, rv_policy policy,
            cleanup_list* cleanup) noexcept
        {
            return make_caster<Base>::from_cpp(array, policy, cleanup);
        }
    };

} // namespace nanobind::detail

namespace articulus_py
{

    inline namespace cuda_detail
    {

        namespace cu = articulus::cuda;
        using articulus::ReferenceFrame;

        inline void synchronize()
        {
            cu::detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        }

        // `stream` is the raw cudaStream_t handle as a Python int (e.g.
        // torch.cuda.current_stream().cuda_stream); 0 means the null/legacy stream.
        inline cudaStream_t to_stream(std::uintptr_t stream)
        {
            return stream == 0 ? nullptr : reinterpret_cast<cudaStream_t>(stream);
        }

        inline int current_device_id()
        {
            int device = 0;
            cu::detail::check(cudaGetDevice(&device), "cudaGetDevice");
            return device;
        }

        // Every binding that touches a PyDeviceModel/PyCudaBatch holds one: each records the
        // device it was built on (device_id below), but CUDA's "current device" is a per-thread
        // global the caller (or unrelated code running on the same thread in between calls) could
        // have changed since. The guard makes `device_id` current for its scope and gives the
        // caller's back after, so a call never changes the device PyTorch sees as current
        // (torch.cuda.current_device()).
        class DeviceGuard
        {
        public:
            explicit DeviceGuard(int device_id) : previous_(current_device_id())
            {
                if (previous_ != device_id) {
                    cu::detail::check(cudaSetDevice(device_id), "cudaSetDevice");
                    switched_ = true;
                }
            }

            ~DeviceGuard()
            {
                if (switched_) {
                    cudaSetDevice(previous_);
                }
            }

            DeviceGuard(const DeviceGuard&) = delete;
            DeviceGuard& operator=(const DeviceGuard&) = delete;

        private:
            int previous_;
            bool switched_ { false };
        };

        // run_native on a batch, on its device: the guard is taken after the GIL is released,
        // on the thread that runs the call (CUDA's current device is per thread).
        template <class Batch, class Function>
        void run_on_device(Batch& b, bool release_gil, Function&& function)
        {
            run_native(b.mutex, release_gil, [&] {
                const DeviceGuard device_guard(b.model.device_id);
                function();
            });
        }

        template <class T> struct PyCudaBatch;

        // The device copy of a model.
        template <class T> struct PyDeviceModel
        {
            int device_id;
            cu::DeviceModel<T> device;
            int nq, nv, bodies, frames;
            // The scratch batches of the calls given a DeviceModel, one per batch size (see
            // scratch_batch); last, so that they go before the device model they use.
            std::mutex scratch_mutex;
            std::map<std::size_t, std::unique_ptr<PyCudaBatch<T>>> scratch;

            explicit PyDeviceModel(PyModel<T>& model) :
                device_id(current_device_id()),
                device(model.model),
                nq(model.model.nq()),
                nv(model.model.nv()),
                bodies(model.model.num_bodies()),
                frames(model.model.num_frames())
            { }

            PyDeviceModel(const PyDeviceModel&) = delete;
            PyDeviceModel& operator=(const PyDeviceModel&) = delete;
        };

        // A batch of robots resident on the GPU.
        template <class T> struct PyCudaBatch
        {
            PyDeviceModel<T>& model;
            int batch_size;
            cu::Batch<T> batch;
            std::mutex mutex; // serializes concurrent use of this batch (see run_native)
            const PyModel<T>* host_handle; // nullptr for a DeviceModel's scratch batch
            std::uint64_t parameter_version { }; // counts the per-robot parameter changes

            // Built under a DeviceGuard of the DeviceModel's device (scratch_batch, Batch's
            // __init__): cu::Batch's own constructor cudaMalloc's its scratch buffers, which must
            // land on the same device as the DeviceModel it is paired with.
            static cu::DeviceModel<T>& selected(PyDeviceModel<T>& m) { return m.device; }

            static cu::LaunchConfig::Regime parse_regime(const std::string& name)
            {
                if (name == "auto" || name == "automatic") {
                    return cu::LaunchConfig::Regime::automatic;
                }
                if (name == "thread") {
                    return cu::LaunchConfig::Regime::thread;
                }
                if (name == "warp") {
                    return cu::LaunchConfig::Regime::warp;
                }
                if (name == "block") {
                    return cu::LaunchConfig::Regime::block;
                }
                throw std::invalid_argument(
                    "regime must be 'auto', 'thread', 'warp', or 'block', got '" + name + "'");
            }

            static const char* regime_name(cu::LaunchConfig::Regime r)
            {
                switch (r) {
                case cu::LaunchConfig::Regime::thread:
                    return "thread";
                case cu::LaunchConfig::Regime::warp:
                    return "warp";
                case cu::LaunchConfig::Regime::block:
                    return "block";
                default:
                    return "auto";
                }
            }

            static cu::LaunchConfig make_launch_config(int threads_per_block,
                cu::LaunchConfig::Regime regime, int cooperative_batch_limit = 0,
                int cooperative_block_threads = 0)
            {
                cu::LaunchConfig cfg;
                cfg.threads_per_block = threads_per_block;
                cfg.regime = regime;
                cfg.cooperative_batch_limit
                    = cooperative_batch_limit > 0 ? cooperative_batch_limit : 0;
                cfg.cooperative_block_threads
                    = cooperative_block_threads > 0 ? cooperative_block_threads : 0;
                return cfg;
            }

            PyCudaBatch(PyDeviceModel<T>& device_model, int size, int threads_per_block,
                const PyModel<T>* host,
                cu::LaunchConfig::Regime regime = cu::LaunchConfig::Regime::automatic,
                int cooperative_batch_limit = 0, int cooperative_block_threads = 0) :
                model(device_model),
                batch_size(size),
                batch(selected(device_model), size,
                    make_launch_config(threads_per_block, regime, cooperative_batch_limit,
                        cooperative_block_threads)),
                host_handle(host)
            {
                // The device state starts at q neutral and v, a, tau zero, so that an upload of
                // only some arrays leaves the others well defined.
                const articulus::BatchState<T> initial(device_model.device.host_model(), size);
                batch.upload_state(initial);
                batch.upload_tau(initial);
            }

            PyCudaBatch(const PyCudaBatch&) = delete;
            PyCudaBatch& operator=(const PyCudaBatch&) = delete;

            // A call's lock. With an input bound (Batch.bind), the computed state is dropped
            // first: the batch cannot see writes into the caller's tensor.
            std::unique_lock<std::mutex> lock_call()
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (bound_inputs) {
                    batch.invalidate_body_state();
                }
                return lock;
            }

            // Serializes a multi-step host-NumPy wrapper (scratch allocation, upload, launch,
            // download) on this batch; releases the GIL while waiting to avoid GIL/mutex deadlock.
            std::unique_lock<std::mutex> lock_scratch_call()
            {
                std::unique_lock<std::mutex> lock(scratch_call, std::defer_lock);
                {
                    nb::gil_scoped_release release;
                    lock.lock();
                }
                return lock;
            }

            T* scratch_device_locked(int slot, std::size_t count)
            {
                std::lock_guard<std::mutex> lock(mutex);
                return batch.scratch_device(slot, count);
            }

            std::size_t robots() const { return static_cast<std::size_t>(batch_size); }
            std::size_t nq() const { return static_cast<std::size_t>(model.nq); }
            std::size_t nv() const { return static_cast<std::size_t>(model.nv); }
            std::size_t bodies() const { return static_cast<std::size_t>(model.bodies); }

            // The tensors bound to the batch's arrays (Batch.bind), kept alive while bound.
            std::map<cu::BatchArray, nb::object> bound;
            bool bound_inputs { false };
            // Held by a call given a DeviceModel for the whole call on its scratch batch.
            std::mutex scratch_call;
        };

        // The batch of `robots` robots a call given a DeviceModel computes in: created at the
        // first such call, then reused (its scratch is the model's, so one stream at a time).
        template <class T>
        PyCudaBatch<T>& scratch_batch(PyDeviceModel<T>& model, std::size_t robots)
        {
            std::lock_guard<std::mutex> lock(model.scratch_mutex);
            std::unique_ptr<PyCudaBatch<T>>& entry = model.scratch[robots];
            if (entry == nullptr) {
                const DeviceGuard device_guard(model.device_id);
                entry = std::make_unique<PyCudaBatch<T>>(
                    model, static_cast<int>(robots), cu::LaunchConfig::automatic, nullptr);
            }
            return *entry;
        }

        // The arrays Batch.bind takes, by keyword.
        struct BindableArray
        {
            const char* name;
            cu::BatchArray array;
        };

        inline constexpr BindableArray bindable_arrays[] {
            { "q", cu::BatchArray::q },
            { "v", cu::BatchArray::v },
            { "a", cu::BatchArray::a },
            { "tau", cu::BatchArray::tau },
            { "dq", cu::BatchArray::dq },
            { "dv", cu::BatchArray::dv },
            { "da", cu::BatchArray::da },
            { "dtau", cu::BatchArray::dtau },
            { "tau_bar", cu::BatchArray::tau_bar },
            { "a_bar", cu::BatchArray::a_bar },
            { "mass_matrix", cu::BatchArray::mass_matrix },
            { "inverse_mass_matrix", cu::BatchArray::inverse_mass_matrix },
            { "dtau_dq", cu::BatchArray::dtau_dq },
            { "dtau_dv", cu::BatchArray::dtau_dv },
            { "ddq_dq", cu::BatchArray::ddq_dq },
            { "ddq_dv", cu::BatchArray::ddq_dv },
            { "rnea_jvp_dtau", cu::BatchArray::rnea_jvp_dtau },
            { "aba_jvp_da", cu::BatchArray::aba_jvp_da },
            { "rnea_vjp_q_bar", cu::BatchArray::rnea_vjp_q_bar },
            { "rnea_vjp_v_bar", cu::BatchArray::rnea_vjp_v_bar },
            { "rnea_vjp_a_bar", cu::BatchArray::rnea_vjp_a_bar },
            { "aba_vjp_tau_bar", cu::BatchArray::aba_vjp_tau_bar },
            { "aba_vjp_q_bar", cu::BatchArray::aba_vjp_q_bar },
            { "aba_vjp_v_bar", cu::BatchArray::aba_vjp_v_bar },
            { "jacobian", cu::BatchArray::jacobian },
            { "jacobian_time_derivative", cu::BatchArray::jacobian_time_derivative },
            { "center_of_mass", cu::BatchArray::center_of_mass },
            { "center_of_mass_velocity", cu::BatchArray::center_of_mass_velocity },
            { "center_of_mass_acceleration", cu::BatchArray::center_of_mass_acceleration },
            { "center_of_mass_jacobian_time_derivative",
                cu::BatchArray::center_of_mass_jacobian_time_derivative },
            { "mass_matvec_Mx", cu::BatchArray::mass_matvec_Mx },
            { "inverse_mass_matvec_z", cu::BatchArray::inverse_mass_matvec_z },
            { "mass_matvec_vjp_q_bar", cu::BatchArray::mass_matvec_vjp_q_bar },
            { "mass_matvec_vjp_x_bar", cu::BatchArray::mass_matvec_vjp_x_bar },
            { "inverse_mass_matvec_vjp_q_bar", cu::BatchArray::inverse_mass_matvec_vjp_q_bar },
            { "inverse_mass_matvec_vjp_x_bar", cu::BatchArray::inverse_mass_matvec_vjp_x_bar },
            { "y_bar", cu::BatchArray::y_bar },
            { "external_forces", cu::BatchArray::external_forces },
            { "external_force_tangents", cu::BatchArray::external_force_tangents },
            { "contact_forces", cu::BatchArray::contact_forces },
            { "contact_force_tangents", cu::BatchArray::contact_force_tangents },
            { "contact_force_bar", cu::BatchArray::contact_force_bar },
        };

        inline const char* bindable_name(cu::BatchArray array)
        {
            return bindable_arrays[static_cast<std::size_t>(array)].name;
        }

        // The inputs, read by the calls (q to a_bar, and y_bar); the others are outputs.
        inline bool is_input(cu::BatchArray array)
        {
            return static_cast<int>(array) <= static_cast<int>(cu::BatchArray::a_bar)
                || array == cu::BatchArray::y_bar || array == cu::BatchArray::external_forces
                || array == cu::BatchArray::external_force_tangents
                || array == cu::BatchArray::contact_forces
                || array == cu::BatchArray::contact_force_tangents;
        }

        inline bool is_contact_array(cu::BatchArray array)
        {
            return array == cu::BatchArray::contact_forces
                || array == cu::BatchArray::contact_force_tangents
                || array == cu::BatchArray::contact_force_bar;
        }

        // The external wrenches, also taken as (batch, num_bodies, 6).
        inline bool is_wrench_array(cu::BatchArray array)
        {
            return array == cu::BatchArray::external_forces
                || array == cu::BatchArray::external_force_tangents;
        }

        // Values per robot of `array`.
        template <class T> std::size_t array_dims(const PyCudaBatch<T>& b, cu::BatchArray array)
        {
            require(!is_contact_array(array) || b.batch.has_contacts(), "upload_contacts first");
            return b.batch.array_dims(array);
        }

        // After the batch unbound its contact arrays (a new or no contact set).
        template <class T> void forget_contact_bindings(PyCudaBatch<T>& b)
        {
            for (auto entry = b.bound.begin(); entry != b.bound.end();) {
                entry = is_contact_array(entry->first) ? b.bound.erase(entry) : std::next(entry);
            }
            b.bound_inputs = std::any_of(b.bound.begin(), b.bound.end(),
                [](const auto& entry) { return is_input(entry.first); });
        }

        // `rows` values per robot, robot-major: (batch, rows).
        template <class T, template <class> class Buffer>
        nb::object rows_by_batch(Buffer<T>& d, std::size_t rows, std::size_t batch)
        {
            return nb::cast(
                nb::ndarray<nb::numpy, T, nb::ndim<2>>(d.data(), { batch, rows }, d.owner));
        }

        template <class T, template <class> class Buffer>
        nb::object matrices_by_batch(
            Buffer<T>& d, std::size_t batch, std::size_t rows, std::size_t cols)
        {
            return nb::cast(
                nb::ndarray<nb::numpy, T, nb::ndim<3>>(d.data(), { batch, rows, cols }, d.owner));
        }

        // A fresh (batch, dims) CUDA tensor, allocated by calling back into torch.empty rather
        // than cudaMalloc directly: a raw cudaMalloc'd buffer wrapped as a tensor would bypass
        // PyTorch's own caching allocator, so PyTorch would have no record of which stream last
        // wrote it -- a later cross-stream consumer (e.g. a plain .cpu() called from the default
        // stream after this was produced on a side stream) could then race the producing kernel
        // and read stale memory, since nothing would tell PyTorch to wait first. Allocating via
        // torch.empty keeps the tensor inside PyTorch's own allocator/stream-tracking, exactly
        // like a native PyTorch CUDA op's output, so every consumer waits correctly.
        template <class T>
        nb::object new_cuda_tensor(
            std::size_t batch, std::size_t dims, int device_id, cudaStream_t stream)
        {
            static nb::object* torch_module = new nb::object(nb::module_::import_("torch"));
            static nb::object* empty = new nb::object(torch_module->attr("empty"));
            static nb::object* dtype = new nb::object(
                torch_module->attr(std::is_same_v<T, double> ? "float64" : "float32"));
            static nb::object* current_stream = new nb::object(
                nb::module_::import_("torch._C").attr("_cuda_getCurrentRawStream"));
            nb::object device = torch_module->attr("device")("cuda", device_id);
            const auto allocate = [&] {
                return (*empty)(
                    nb::make_tuple(batch, dims), "dtype"_a = *dtype, "device"_a = device);
            };
            const auto handle = reinterpret_cast<std::uintptr_t>(stream);
            if (nb::cast<std::uintptr_t>((*current_stream)(device_id)) == handle) {
                return allocate();
            }
            // PyTorch's caching allocator hands out memory free on its current stream, and frees
            // a tensor after the work of that stream. Made current for the allocation, the call's
            // stream gets memory no pending work on another stream still uses.
            static nb::object* cuda = new nb::object(torch_module->attr("cuda"));
            nb::object target = stream == nullptr
                ? cuda->attr("default_stream")(device)
                : cuda->attr("ExternalStream")(handle, "device"_a = device);
            nb::object context = cuda->attr("stream")(target);
            context.attr("__enter__")();
            nb::object tensor;
            try {
                tensor = allocate();
            } catch (...) {
                context.attr("__exit__")(nb::none(), nb::none(), nb::none());
                throw;
            }
            context.attr("__exit__")(nb::none(), nb::none(), nb::none());
            return tensor;
        }

        template <class T>
        nb::object new_cuda_tensor_1d(std::size_t batch, int device_id, cudaStream_t stream)
        {
            static nb::object* torch_module = new nb::object(nb::module_::import_("torch"));
            static nb::object* empty = new nb::object(torch_module->attr("empty"));
            static nb::object* dtype
                = new nb::object(torch_module->attr(std::is_same_v<T, double> ? "float64"
                        : std::is_same_v<T, float>                            ? "float32"
                                                                              : "bool"));
            static nb::object* current_stream = new nb::object(
                nb::module_::import_("torch._C").attr("_cuda_getCurrentRawStream"));
            nb::object device = torch_module->attr("device")("cuda", device_id);
            const auto allocate = [&] {
                return (*empty)(nb::make_tuple(batch), "dtype"_a = *dtype, "device"_a = device);
            };
            const auto handle = reinterpret_cast<std::uintptr_t>(stream);
            if (nb::cast<std::uintptr_t>((*current_stream)(device_id)) == handle) {
                return allocate();
            }
            static nb::object* cuda = new nb::object(torch_module->attr("cuda"));
            nb::object target = stream == nullptr
                ? cuda->attr("default_stream")(device)
                : cuda->attr("ExternalStream")(handle, "device"_a = device);
            nb::object context = cuda->attr("stream")(target);
            context.attr("__enter__")();
            nb::object tensor;
            try {
                tensor = allocate();
            } catch (...) {
                context.attr("__exit__")(nb::none(), nb::none(), nb::none());
                throw;
            }
            context.attr("__exit__")(nb::none(), nb::none(), nb::none());
            return tensor;
        }

        template <class T> T* cuda_tensor_data(nb::handle tensor)
        {
            return reinterpret_cast<T*>(nb::cast<std::uintptr_t>(tensor.attr("data_ptr")()));
        }

        inline bool is_tensor(nb::handle object)
        {
            static nb::object* torch_is_tensor
                = new nb::object(nb::module_::import_("torch").attr("is_tensor"));
            return nb::cast<bool>((*torch_is_tensor)(object));
        }

        // `given` is a contiguous CUDA tensor of dtype T on `device_id`, with `batch` * `dims`
        // values and the batch first (a (batch, nv, nv) one serves nv * nv values).
        template <class T>
        void check_cuda_tensor(const nb::handle& given, const std::string& what, std::size_t batch,
            std::size_t dims, int device_id)
        {
            static nb::object* dtype = new nb::object(
                nb::module_::import_("torch").attr(std::is_same_v<T, double> ? "float64"
                        : std::is_same_v<T, float>                           ? "float32"
                                                                             : "bool"));
            const char* dtype_name = std::is_same_v<T, double> ? "float64"
                : std::is_same_v<T, float>                     ? "float32"
                                                               : "bool";
            require(is_tensor(given), what + " must be a tensor or None");
            require(nb::cast<bool>(given.attr("is_cuda"))
                    && nb::cast<int>(given.attr("get_device")()) == device_id,
                what + " must be on CUDA device " + std::to_string(device_id));
            require(given.attr("dtype").equal(*dtype), what + " must be " + dtype_name);
            require(nb::cast<bool>(given.attr("is_contiguous")()), what + " must be contiguous");
            require(nb::cast<int>(given.attr("dim")()) >= 1
                    && nb::cast<std::size_t>(given.attr("shape")[0]) == batch
                    && nb::cast<std::size_t>(given.attr("numel")()) == batch * dims,
                what + " must have " + std::to_string(batch) + " rows of " + std::to_string(dims)
                    + " values");
        }

        // An input of a call given a DeviceModel: a contiguous (batch, dims) CUDA tensor of dtype T
        // on `device_id`, read through its attributes and data_ptr(), cheaper than a DLPack import
        // (CudaIn2).
        // With `wrench`, (batch, dims / 6, 6) is taken too.
        template <class T>
        void check_cuda_input(nb::handle given, const char* name, std::size_t batch,
            std::size_t dims, int device_id, bool wrench = false)
        {
            static nb::object* dtype = new nb::object(nb::module_::import_("torch").attr(
                std::is_same_v<T, double> ? "float64" : "float32"));
            const std::string what(name);
            require(is_tensor(given), what + " must be a torch tensor");
            require(nb::cast<bool>(given.attr("is_cuda"))
                    && nb::cast<int>(given.attr("get_device")()) == device_id,
                what + " must be on CUDA device " + std::to_string(device_id));
            require(given.attr("dtype").equal(*dtype),
                what + " must be " + (std::is_same_v<T, double> ? "float64" : "float32"));
            require(nb::cast<bool>(given.attr("is_contiguous")()), what + " must be contiguous");
            const nb::tuple shape = nb::tuple(given.attr("shape"));
            if (wrench && nb::len(shape) == 3) {
                require(nb::cast<std::size_t>(shape[0]) == batch
                        && nb::cast<std::size_t>(shape[1]) == dims / 6
                        && nb::cast<std::size_t>(shape[2]) == 6,
                    what + " must have shape (batch, " + std::to_string(dims / 6) + ", 6)");
                return;
            }
            require(nb::len(shape) == 2 && nb::cast<std::size_t>(shape[0]) == batch
                    && nb::cast<std::size_t>(shape[1]) == dims,
                what + " must have shape (batch, " + std::to_string(dims) + ")");
        }

        template <class T>
        nb::object new_cuda_tensor_shape(
            const std::vector<std::size_t>& shape, int device_id, cudaStream_t stream)
        {
            static nb::object* torch_module = new nb::object(nb::module_::import_("torch"));
            static nb::object* empty = new nb::object(torch_module->attr("empty"));
            static nb::object* dtype = new nb::object(
                torch_module->attr(std::is_same_v<T, double> ? "float64" : "float32"));
            static nb::object* current_stream = new nb::object(
                nb::module_::import_("torch._C").attr("_cuda_getCurrentRawStream"));
            nb::object device = torch_module->attr("device")("cuda", device_id);
            PyObject* raw_dims = PyTuple_New(static_cast<Py_ssize_t>(shape.size()));
            if (raw_dims == nullptr) {
                throw nb::python_error();
            }
            nb::object dims_tuple = nb::steal(raw_dims);
            for (std::size_t i = 0; i < shape.size(); ++i) {
                PyObject* extent = PyLong_FromSize_t(shape[i]);
                if (extent == nullptr) {
                    throw nb::python_error();
                }
                PyTuple_SET_ITEM(dims_tuple.ptr(), static_cast<Py_ssize_t>(i), extent);
            }
            const auto allocate
                = [&] { return (*empty)(dims_tuple, "dtype"_a = *dtype, "device"_a = device); };
            const auto handle = reinterpret_cast<std::uintptr_t>(stream);
            if (nb::cast<std::uintptr_t>((*current_stream)(device_id)) == handle) {
                return allocate();
            }
            static nb::object* cuda = new nb::object(torch_module->attr("cuda"));
            nb::object target = stream == nullptr
                ? cuda->attr("default_stream")(device)
                : cuda->attr("ExternalStream")(handle, "device"_a = device);
            nb::object context = cuda->attr("stream")(target);
            context.attr("__enter__")();
            nb::object tensor;
            try {
                tensor = allocate();
            } catch (...) {
                context.attr("__exit__")(nb::none(), nb::none(), nb::none());
                throw;
            }
            context.attr("__exit__")(nb::none(), nb::none(), nb::none());
            return tensor;
        }

        template <class T>
        void check_cuda_tensor_shape(nb::handle given, const std::string& what,
            const std::vector<std::size_t>& expected, int device_id)
        {
            static nb::object* dtype = new nb::object(nb::module_::import_("torch").attr(
                std::is_same_v<T, double> ? "float64" : "float32"));
            require(is_tensor(given), what + " must be a torch tensor");
            require(nb::cast<bool>(given.attr("is_cuda"))
                    && nb::cast<int>(given.attr("get_device")()) == device_id,
                what + " must be on CUDA device " + std::to_string(device_id));
            require(given.attr("dtype").equal(*dtype),
                what + " must be " + (std::is_same_v<T, double> ? "float64" : "float32"));
            require(nb::cast<bool>(given.attr("is_contiguous")()), what + " must be contiguous");
            const nb::tuple shape = nb::tuple(given.attr("shape"));
            require(nb::len(shape) == expected.size(),
                what + " has wrong rank, expected " + std::to_string(expected.size()));
            for (std::size_t i = 0; i < expected.size(); ++i) {
                require(nb::cast<std::size_t>(shape[i]) == expected[i],
                    what + " has wrong shape along axis " + std::to_string(i));
            }
        }

        template <class T> struct CudaParameterTangents
        {
            articulus::ParameterTangents<T> tangents { };

            CudaParameterTangents() = default;

            CudaParameterTangents(
                nb::handle spec, std::size_t rows, std::size_t nb, std::size_t nv, int device_id)
            {
                if (!spec.is_valid() || spec.is_none()) {
                    return;
                }
                require(nb::isinstance<nb::dict>(spec),
                    "param_tangents must be a dict mapping parameter names to CUDA tensors, or "
                    "None");
                const nb::dict dict = nb::borrow<nb::dict>(spec);
                for (const auto item : dict) {
                    if (item.second.is_none()) {
                        continue;
                    }
                    const std::string name = nb::cast<std::string>(item.first);
                    const std::vector<std::size_t> expected
                        = parameter_field_shape(name, rows, nb, nv, true);
                    check_cuda_tensor_shape<T>(item.second, name, expected, device_id);
                    parameter_tangent_slot(tangents, name) = cuda_tensor_data<T>(item.second);
                }
                require(!(tangents.inertial_params != nullptr
                            && (tangents.mass != nullptr || tangents.com != nullptr
                                || tangents.inertia_com != nullptr)),
                    "param_tangents cannot specify both inertial_params and physical "
                    "(mass/com/inertia_com)");
            }

            bool active() const { return !tangents.empty(); }
            const articulus::ParameterTangents<T>& get() const { return tangents; }
        };

        template <class T> struct CudaParameterCotangents
        {
            articulus::ParameterCotangents<T> cotangents { };
            nb::dict result;
            bool requested { false };

            CudaParameterCotangents() = default;

            CudaParameterCotangents(nb::handle spec, std::size_t rows, std::size_t nb,
                std::size_t nv, int device_id, cudaStream_t stream)
            {
                if (!spec.is_valid() || spec.is_none()) {
                    return;
                }
                if (nb::isinstance<nb::bool_>(spec)) {
                    if (!nb::cast<bool>(spec)) {
                        return;
                    }
                    throw nb::value_error(
                        "param_grads must be a sequence/set of parameter names, a dict of CUDA "
                        "output tensors, or None");
                }
                requested = true;
                if (nb::isinstance<nb::dict>(spec)) {
                    const nb::dict dict = nb::borrow<nb::dict>(spec);
                    for (const auto item : dict) {
                        const std::string name = nb::cast<std::string>(item.first);
                        const std::vector<std::size_t> expected
                            = parameter_field_shape(name, rows, nb, nv, true);
                        nb::object tensor;
                        if (item.second.is_none()) {
                            tensor = new_cuda_tensor_shape<T>(expected, device_id, stream);
                        } else {
                            check_cuda_tensor_shape<T>(item.second, name, expected, device_id);
                            tensor = nb::borrow(item.second);
                        }
                        parameter_cotangent_slot(cotangents, name) = cuda_tensor_data<T>(tensor);
                        result[item.first] = std::move(tensor);
                    }
                    return;
                }
                require(!nb::isinstance<nb::str>(spec),
                    "param_grads must be a sequence/set of parameter names (e.g. ['mass']), not "
                    "a bare string");
                for (const auto item : nb::iter(spec)) {
                    const std::string name = nb::cast<std::string>(item);
                    const std::vector<std::size_t> expected
                        = parameter_field_shape(name, rows, nb, nv, true);
                    nb::object tensor = new_cuda_tensor_shape<T>(expected, device_id, stream);
                    parameter_cotangent_slot(cotangents, name) = cuda_tensor_data<T>(tensor);
                    result[nb::str(name.c_str())] = std::move(tensor);
                }
            }

            bool active() const { return requested; }
            articulus::ParameterCotangents<T> get() const { return cotangents; }
        };

        template <class T> struct CudaHostParameterTangents
        {
            articulus::ParameterTangents<T> tangents { };
            std::vector<cu::detail::DeviceBuffer<T>> buffers;

            CudaHostParameterTangents() = default;

            CudaHostParameterTangents(
                nb::handle spec, std::size_t rows, std::size_t nb, std::size_t nv, int device_id)
            {
                if (!spec.is_valid() || spec.is_none()) {
                    return;
                }
                HostParameterTangents<T> host(spec, rows, nb, nv, true);
                if (!host.active()) {
                    return;
                }
                const DeviceGuard device_guard(device_id);
                const auto upload = [&](const T* src, std::size_t count) -> const T* {
                    if (src == nullptr) {
                        return nullptr;
                    }
                    cu::detail::DeviceBuffer<T> buf = cu::detail::allocate_buffer<T>(count);
                    cu::detail::copy_to_device(buf.get(), src, count);
                    const T* ptr = buf.get();
                    buffers.push_back(std::move(buf));
                    return ptr;
                };
                const auto& h = host.get();
                tangents.mass = upload(h.mass, rows * nb);
                tangents.com = upload(h.com, rows * nb * 3);
                tangents.inertia_com = upload(h.inertia_com, rows * nb * 6);
                tangents.inertial_params = upload(h.inertial_params, rows * nb * 10);
                tangents.placements = upload(h.placements, rows * nb * 6);
                tangents.translations = upload(h.translations, rows * nb * 3);
                tangents.gravity = upload(h.gravity, rows * 3);
                tangents.armature = upload(h.armature, rows * nv);
                tangents.damping = upload(h.damping, rows * nv);
                tangents.friction = upload(h.friction, rows * nv);
            }

            bool active() const { return !tangents.empty(); }
            const articulus::ParameterTangents<T>& get() const { return tangents; }
        };

        template <class T> struct CudaHostParameterCotangents
        {
            articulus::ParameterCotangents<T> cotangents { };
            HostParameterCotangents<T> host;
            struct Entry
            {
                cu::detail::DeviceBuffer<T> device;
                T* host_dst { };
                std::size_t count { };
            };
            std::vector<Entry> entries;

            CudaHostParameterCotangents() = default;

            CudaHostParameterCotangents(
                nb::handle spec, std::size_t rows, std::size_t nb, std::size_t nv, int device_id) :
                host(spec, rows, nb, nv, true)
            {
                if (!host.active()) {
                    return;
                }
                const DeviceGuard device_guard(device_id);
                const auto alloc = [&](T* dst, std::size_t count) -> T* {
                    if (dst == nullptr) {
                        return nullptr;
                    }
                    cu::detail::DeviceBuffer<T> buf = cu::detail::allocate_buffer<T>(count);
                    T* ptr = buf.get();
                    entries.push_back(Entry { std::move(buf), dst, count });
                    return ptr;
                };
                const auto& h = host.get();
                cotangents.mass = alloc(h.mass, rows * nb);
                cotangents.com = alloc(h.com, rows * nb * 3);
                cotangents.inertia_com = alloc(h.inertia_com, rows * nb * 6);
                cotangents.inertial_params = alloc(h.inertial_params, rows * nb * 10);
                cotangents.placements = alloc(h.placements, rows * nb * 6);
                cotangents.translations = alloc(h.translations, rows * nb * 3);
                cotangents.gravity = alloc(h.gravity, rows * 3);
                cotangents.armature = alloc(h.armature, rows * nv);
                cotangents.damping = alloc(h.damping, rows * nv);
                cotangents.friction = alloc(h.friction, rows * nv);
            }

            bool active() const { return host.active(); }
            articulus::ParameterCotangents<T> get() const { return cotangents; }

            template <class Batch> void download(Batch& b, bool release)
            {
                if (!active()) {
                    return;
                }
                run_on_device(b, release, [&] {
                    for (const auto& entry : entries) {
                        cu::detail::check(cudaMemcpy(entry.host_dst, entry.device.get(),
                                              sizeof(T) * entry.count, cudaMemcpyDeviceToHost),
                            "parameter cotangent download");
                    }
                });
            }
        };

        // The batch size of a call given a DeviceModel: the rows of its first input.
        inline std::size_t input_rows(nb::handle q)
        {
            require(is_tensor(q) && nb::cast<int>(q.attr("dim")()) == 2,
                "q must be a (batch, nq) torch tensor");
            return nb::cast<std::size_t>(q.attr("shape")[0]);
        }

        // A call's outputs: fresh CUDA (batch, dims) tensors, or the caller's own from `out=`, a
        // tensor for a call with one output or a sequence with an entry per output, None for a
        // fresh one. A tensor given must be a contiguous CUDA tensor of the call's dtype on its
        // device, with batch * dims elements and the batch first (a (batch, nv, nv) one serves an
        // nv * nv output); it is written in place and returned. Entries for outputs a call does
        // not compute (an optional output switched off) are ignored.
        template <class T> class Outputs
        {
        public:
            Outputs(nb::handle out, std::size_t count, std::size_t batch, int device_id,
                cudaStream_t stream) :
                batch_(batch), device_id_(device_id), stream_(stream), given_(count, nb::none())
            {
                if (out.is_none()) {
                    return;
                }
                if (is_tensor(out)) {
                    require(count == 1,
                        "out= of a call with " + std::to_string(count)
                            + " outputs must be a sequence with an entry per output");
                    given_[0] = nb::borrow(out);
                    return;
                }
                require(nb::isinstance<nb::tuple>(out) || nb::isinstance<nb::list>(out),
                    "out= must be a tensor, a tuple or list of tensors and None, or None");
                const nb::sequence entries = nb::borrow<nb::sequence>(out);
                require(nb::len(entries) == count,
                    "out= must have " + std::to_string(count) + " entries, one per output");
                for (std::size_t k = 0; k < count; ++k) {
                    given_[k] = entries[k];
                }
            }

            // Whether out= has a tensor for output `index`.
            bool given(std::size_t index) const
            {
                return index < given_.size() && !given_[index].is_none();
            }

            // Output `index` of `dims` values per robot: the caller's tensor, checked, or a fresh
            // one.
            nb::object tensor(std::size_t index, std::size_t dims) const
            {
                const nb::object& given = given_.at(index);
                if (given.is_none()) {
                    return new_cuda_tensor<T>(batch_, dims, device_id_, stream_);
                }
                check_cuda_tensor<T>(
                    given, "out[" + std::to_string(index) + "]", batch_, dims, device_id_);
                return given;
            }

            // Output `index` filled from a (batch, dims) device array.
            nb::object to_batch(
                std::size_t index, const T* source, std::size_t dims, cudaStream_t stream) const
            {
                nb::object result = tensor(index, dims);
                copy_rows(cuda_tensor_data<T>(result), source, static_cast<int>(dims),
                    static_cast<int>(batch_), stream);
                return result;
            }

        private:
            std::size_t batch_;
            int device_id_;
            cudaStream_t stream_;
            std::vector<nb::object> given_;
        };

        // The arrays of one call of rnea, aba, crba, ... (the calls whose inputs and outputs are
        // all cu::BatchArray). Inputs given to the call (torch tensors) are bound for it alone:
        // read in place, and then its outputs (out= or fresh) are bound too, written in place.
        // Without inputs given, the call reads the batch's arrays, uploaded or bound (Batch.bind);
        // an output bound with Batch.bind is written there and returned, unless out= has a tensor
        // for it, which is then bound for the call; any other output is computed in the batch's
        // own array, which keeps it, and copied out. An input overlapping one bound before it (one
        // tensor for both v and a) is copied into the batch's own array instead, and an output
        // overlapping an input (out= aliasing an input) is computed in the batch and copied out.
        template <class T> class CallArrays
        {
        public:
            CallArrays(PyCudaBatch<T>& b, const Outputs<T>& outputs, cudaStream_t stream) :
                b_(b), outputs_(outputs), stream_(stream)
            { }

            CallArrays(const CallArrays&) = delete;
            CallArrays& operator=(const CallArrays&) = delete;

            // Restores what Batch.bind bound, or the batch's own arrays.
            ~CallArrays()
            {
                for (auto range = bound_.rbegin(); range != bound_.rend(); ++range) {
                    const auto found = b_.bound.find(range->array);
                    if (found == b_.bound.end()) {
                        b_.batch.unbind(range->array);
                    } else {
                        nb::object tensor = found->second;
                        b_.batch.bind(range->array, cuda_tensor_data<T>(tensor));
                    }
                }
            }

            void input(cu::BatchArray array, nb::handle tensor, const char* name)
            {
                if (!tensor.is_valid() || tensor.is_none()) {
                    return;
                }
                const std::size_t robots = b_.robots();
                const std::size_t dims = array_dims(b_, array);
                check_cuda_input<T>(
                    tensor, name, robots, dims, b_.model.device_id, is_wrench_array(array));
                given_inputs_ = true;
                T* data = cuda_tensor_data<T>(tensor);
                if (overlaps(data, robots * dims)) {
                    T* own = b_.batch.array_data(array);
                    copy_rows(own, data, static_cast<int>(dims), static_cast<int>(robots), stream_);
                    if (is_wrench_array(array)) {
                        bind(array, own, robots * dims); // present for this call only
                    }
                    return;
                }
                bind(array, data, robots * dims);
            }

            // Before the call: output `index`, computed in `array`.
            void output(std::size_t index, cu::BatchArray array)
            {
                Output& entry = outputs_by_index(index);
                entry = { array, array_dims(b_, array), nb::none(), false };
                const auto found = b_.bound.find(array);
                if (!given_inputs_ && found == b_.bound.end()) {
                    return;
                }
                if (!given_inputs_ && !outputs_.given(index)) {
                    entry.tensor = found->second;
                    entry.bound = true;
                    return;
                }
                entry.tensor = outputs_.tensor(index, entry.dims);
                T* data = cuda_tensor_data<T>(entry.tensor);
                const std::size_t size = b_.robots() * entry.dims;
                if (overlaps(data, size) || overlaps_bound(array, data, size)) {
                    return;
                }
                bind(array, data, size);
                entry.bound = true;
            }

            // After the call: output `index`.
            nb::object result(std::size_t index)
            {
                Output& entry = outputs_by_index(index);
                if (entry.bound) {
                    return entry.tensor;
                }
                const T* source = b_.batch.array_data(entry.array);
                if (entry.tensor.is_none()) {
                    return outputs_.to_batch(index, source, entry.dims, stream_);
                }
                copy_rows(cuda_tensor_data<T>(entry.tensor), source, static_cast<int>(entry.dims),
                    b_.batch_size, stream_);
                return entry.tensor;
            }

        private:
            struct Range
            {
                cu::BatchArray array;
                const T* begin;
                std::size_t size;
            };

            struct Output
            {
                cu::BatchArray array { };
                std::size_t dims { };
                nb::object tensor;
                bool bound { false };
            };

            Output& outputs_by_index(std::size_t index)
            {
                if (index >= results_.size()) {
                    results_.resize(index + 1);
                }
                return results_[index];
            }

            bool overlaps(const T* data, std::size_t size) const
            {
                return std::any_of(bound_.begin(), bound_.end(), [&](const Range& range) {
                    return size != 0 && range.size != 0 && data < range.begin + range.size
                        && range.begin < data + size;
                });
            }

            // Overlaps an array Batch.bind bound (other than `array`, which it replaces).
            bool overlaps_bound(cu::BatchArray array, const T* data, std::size_t size)
            {
                for (auto& [other, tensor] : b_.bound) {
                    if (other == array || size == 0) {
                        continue;
                    }
                    const T* begin = b_.batch.array_data(other);
                    if (data < begin + b_.batch.array_size(other) && begin < data + size) {
                        return true;
                    }
                }
                return false;
            }

            void bind(cu::BatchArray array, T* data, std::size_t size)
            {
                b_.batch.bind(array, data);
                bound_.push_back({ array, data, size });
            }

            PyCudaBatch<T>& b_;
            const Outputs<T>& outputs_;
            cudaStream_t stream_;
            bool given_inputs_ { false };
            std::vector<Range> bound_;
            std::vector<Output> results_;
        };

        // The arrays of a call whose C++ function takes its input and output device arrays
        // (contacts, constrained dynamics, step, configuration, ...): the input tensors are read in
        // place and the outputs (out= or fresh) written in place, with no copy in or out. An output
        // overlapping an input of the call, another output or a bound array (Batch.bind) is
        // computed in the batch's scratch `slot` and copied out after the call; an input
        // overlapping an output chosen before it is copied into its scratch slot.
        template <class T> class DirectArrays
        {
        public:
            DirectArrays(PyCudaBatch<T>& b, const Outputs<T>& outputs, cudaStream_t stream) :
                b_(b), outputs_(outputs), stream_(stream)
            { }

            DirectArrays(const DirectArrays&) = delete;
            DirectArrays& operator=(const DirectArrays&) = delete;

            // A (batch, dims) input tensor.
            const T* input(int slot, const CudaIn2<T>& tensor, std::size_t dims,
                const char* message = "contact cotangents must have shape (batch, dims)")
            {
                require_cuda_device(tensor, b_.model.device_id, "input");
                require(tensor.shape(0) == b_.robots() && tensor.shape(1) == dims, message);
                const T* data = tensor.data();
                const std::size_t size = b_.robots() * dims;
                if (overlaps(outputs_ranges_, data, size)) {
                    T* scratch = b_.batch.scratch_device(slot, size);
                    copy_rows(scratch, data, static_cast<int>(dims), static_cast<int>(b_.robots()),
                        stream_);
                    return scratch;
                }
                inputs_.push_back({ data, size });
                return data;
            }

            const T* optional_input(
                int slot, const std::optional<CudaIn2<T>>& tensor, std::size_t dims)
            {
                return tensor ? input(slot, *tensor, dims) : nullptr;
            }

            // The constraint references, (batch, 7 * contacts), when given.
            const T* references(int slot, const std::optional<CudaIn2<T>>& tensor)
            {
                return tensor
                    ? input(slot, *tensor, static_cast<std::size_t>(b_.batch.contact_count()) * 7,
                          "references must have shape (batch, 7 * contacts)")
                    : nullptr;
            }

            // Before the call: the device array of output `index`, `dims` values per robot.
            T* output(std::size_t index, int slot, std::size_t dims)
            {
                Entry& entry = entry_of(index);
                entry.tensor = outputs_.tensor(index, dims);
                entry.dims = dims;
                T* data = cuda_tensor_data<T>(entry.tensor);
                const std::size_t size = b_.robots() * dims;
                if (overlaps(inputs_, data, size) || overlaps(outputs_ranges_, data, size)
                    || overlaps_bound(data, size)) {
                    entry.scratch = b_.batch.scratch_device(slot, size);
                    return entry.scratch;
                }
                outputs_ranges_.push_back({ data, size });
                return data;
            }

            // Output `index`, holding the guess (and so a warm start) when one is given.
            T* guessed(std::size_t index, int slot, articulus::ConstraintSettings<T>& settings,
                const std::optional<CudaIn2<T>>& guess, std::size_t rows)
            {
                T* data = output(index, slot, rows);
                if (guess) {
                    require_cuda_device(*guess, b_.model.device_id, "guess");
                    require(guess->shape(0) == b_.robots() && guess->shape(1) == rows,
                        "contact cotangents must have shape (batch, dims)");
                    settings.warm_start = true;
                    if (guess->data() != data) {
                        copy_rows(data, guess->data(), static_cast<int>(rows),
                            static_cast<int>(b_.robots()), stream_);
                    }
                }
                return data;
            }

            // After the call: output `index`.
            nb::object result(std::size_t index)
            {
                Entry& entry = entry_of(index);
                if (entry.scratch != nullptr) {
                    copy_rows(cuda_tensor_data<T>(entry.tensor), entry.scratch,
                        static_cast<int>(entry.dims), static_cast<int>(b_.robots()), stream_);
                }
                return entry.tensor;
            }

        private:
            struct Range
            {
                const T* begin;
                std::size_t size;
            };

            struct Entry
            {
                nb::object tensor;
                std::size_t dims { };
                T* scratch { };
            };

            Entry& entry_of(std::size_t index)
            {
                if (index >= entries_.size()) {
                    entries_.resize(index + 1);
                }
                return entries_[index];
            }

            static bool overlaps(const std::vector<Range>& ranges, const T* data, std::size_t size)
            {
                return std::any_of(ranges.begin(), ranges.end(), [&](const Range& range) {
                    return size != 0 && range.size != 0 && data < range.begin + range.size
                        && range.begin < data + size;
                });
            }

            bool overlaps_bound(const T* data, std::size_t size)
            {
                for (const auto& entry : b_.bound) {
                    const T* begin = b_.batch.array_data(entry.first);
                    if (overlaps({ { begin, b_.batch.array_size(entry.first) } }, data, size)) {
                        return true;
                    }
                }
                return false;
            }

            PyCudaBatch<T>& b_;
            const Outputs<T>& outputs_;
            cudaStream_t stream_;
            std::vector<Range> inputs_;
            std::vector<Range> outputs_ranges_;
            std::vector<Entry> entries_;
        };

        // A call given a DeviceModel on its scratch batch `b`, for a call implemented on a batch:
        // the input tensors (torch, read in place) and the outputs (out= entries or fresh tensors)
        // bound to `b` for the call (as Batch.bind does), unbound at the end. An input overlapping
        // one bound before it is copied into the batch's own array instead; an output overlapping
        // an input is left to the call (computed in the batch and copied out). out() is the out=
        // to hand to the call: None at the bound outputs.
        template <class T> class ScratchCall
        {
        public:
            ScratchCall(PyCudaBatch<T>& b,
                std::initializer_list<std::pair<cu::BatchArray, nb::handle>> inputs,
                std::initializer_list<std::pair<std::size_t, cu::BatchArray>> outputs,
                nb::handle out, std::uintptr_t stream) :
                b_(b), guard_(b.scratch_call), out_(nb::borrow(out))
            {
                try {
                    prepare(inputs, outputs, out, stream);
                } catch (...) {
                    release();
                    throw;
                }
            }

            ScratchCall(const ScratchCall&) = delete;
            ScratchCall& operator=(const ScratchCall&) = delete;

            ~ScratchCall() { release(); }

            nb::handle out() const { return out_; }

        private:
            void prepare(std::initializer_list<std::pair<cu::BatchArray, nb::handle>> inputs,
                std::initializer_list<std::pair<std::size_t, cu::BatchArray>> outputs,
                nb::handle out, std::uintptr_t stream)
            {
                PyCudaBatch<T>& b = b_;
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                std::lock_guard<std::mutex> lock(b.mutex);
                for (const auto& [array, tensor] : inputs) {
                    if (!tensor.is_valid() || tensor.is_none()) {
                        continue;
                    }
                    const std::size_t dims = array_dims(b, array);
                    check_cuda_input<T>(tensor, bindable_name(array), b.robots(), dims,
                        b.model.device_id, is_wrench_array(array));
                    T* data = cuda_tensor_data<T>(tensor);
                    if (overlaps(data, b.robots() * dims)) {
                        T* own = b.batch.array_data(array);
                        copy_rows(own, data, static_cast<int>(dims), static_cast<int>(b.robots()),
                            cuda_stream);
                        if (is_wrench_array(array)) {
                            b.batch.bind(array, own); // present until release()
                        }
                        continue;
                    }
                    bind(array, nb::borrow(tensor), data, b.robots() * dims);
                }
                b.bound_inputs = !b.bound.empty();
                const bool single = !out.is_none() && is_tensor(out);
                std::vector<nb::object> entries;
                if (!out.is_none() && !single) {
                    for (const auto& item : nb::borrow<nb::sequence>(out)) {
                        entries.push_back(nb::borrow(item));
                    }
                }
                for (const auto& [index, array] : outputs) {
                    const std::size_t dims = array_dims(b, array);
                    nb::object tensor = single && index == 0 ? out_
                        : index < entries.size()             ? entries[index]
                                                             : nb::none();
                    if (tensor.is_none()) {
                        tensor
                            = new_cuda_tensor<T>(b.robots(), dims, b.model.device_id, cuda_stream);
                    } else {
                        check_cuda_tensor<T>(tensor, "out[" + std::to_string(index) + "]",
                            b.robots(), dims, b.model.device_id);
                    }
                    T* data = cuda_tensor_data<T>(tensor);
                    if (overlaps(data, b.robots() * dims)) {
                        continue;
                    }
                    bind(array, tensor, data, b.robots() * dims);
                    if (single) {
                        out_ = nb::none();
                    } else if (index < entries.size()) {
                        entries[index] = nb::none();
                    }
                }
                if (!entries.empty()) {
                    nb::list list;
                    for (const auto& entry : entries) {
                        list.append(entry);
                    }
                    out_ = nb::tuple(list);
                }
            }

            void release()
            {
                std::lock_guard<std::mutex> lock(b_.mutex);
                b_.batch.unbind_all();
                b_.bound.clear();
                b_.bound_inputs = false;
            }

            struct Range
            {
                const T* begin;
                std::size_t size;
            };

            bool overlaps(const T* data, std::size_t size) const
            {
                return std::any_of(ranges_.begin(), ranges_.end(), [&](const Range& range) {
                    return size != 0 && range.size != 0 && data < range.begin + range.size
                        && range.begin < data + size;
                });
            }

            void bind(cu::BatchArray array, nb::object tensor, T* data, std::size_t size)
            {
                b_.batch.bind(array, data);
                b_.bound[array] = std::move(tensor);
                ranges_.push_back({ data, size });
            }

            PyCudaBatch<T>& b_;
            std::lock_guard<std::mutex> guard_;
            nb::object out_;
            std::vector<Range> ranges_;
        };

        // One call of rnea, aba, crba, ... on `b` (see CallArrays): the given inputs, then the
        // outputs, then `kernel`; its one result, or the tuple of them.
        template <class T, class Kernel>
        nb::object run_given(PyCudaBatch<T>& b,
            std::initializer_list<std::pair<cu::BatchArray, nb::handle>> inputs,
            std::initializer_list<cu::BatchArray> outputs, Kernel kernel, std::uintptr_t stream,
            nb::handle out)
        {
            const cudaStream_t cuda_stream = to_stream(stream);
            const DeviceGuard device_guard(b.model.device_id);
            const auto lock = b.lock_call();
            const Outputs<T> results(
                out, outputs.size(), b.robots(), b.model.device_id, to_stream(stream));
            CallArrays<T> arrays(b, results, cuda_stream);
            for (const auto& [array, tensor] : inputs) {
                arrays.input(array, tensor, bindable_name(array));
            }
            std::size_t index = 0;
            for (const cu::BatchArray array : outputs) {
                arrays.output(index++, array);
            }
            kernel(b.model.device, b.batch, cuda_stream);
            if (outputs.size() == 1) {
                return arrays.result(0);
            }
            nb::list values;
            for (std::size_t k = 0; k < outputs.size(); ++k) {
                values.append(arrays.result(k));
            }
            return nb::tuple(values);
        }

        // Entry (r, c) of robot k at (k * cols + c) * rows + r: (batch, rows, cols) strided view.
        template <class T, template <class> class Buffer>
        nb::object column_major_batch(
            Buffer<T>& d, std::size_t rows, std::size_t cols, std::size_t batch)
        {
            return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(d.data(), { batch, rows, cols },
                d.owner,
                { static_cast<std::int64_t>(rows * cols), 1, static_cast<std::int64_t>(rows) }));
        }

        // Entry (r, c) of robot k at (k * rows + r) * cols + c: C-contiguous (batch, rows, cols).
        template <class T, template <class> class Buffer>
        nb::object row_major_batch(
            Buffer<T>& d, std::size_t rows, std::size_t cols, std::size_t batch)
        {
            return nb::cast(
                nb::ndarray<nb::numpy, T, nb::ndim<3>>(d.data(), { batch, rows, cols }, d.owner));
        }

        template <class T> nb::object download_poses(PyCudaBatch<T>& b, bool release)
        {
            std::vector<articulus::SE3<T>> poses(b.bodies() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_body_poses(poses); });
            return pack_poses(b.bodies(), b.robots(), poses);
        }

        template <class T>
        nb::object download_motions(
            PyCudaBatch<T>& b, bool accelerations, ReferenceFrame reference, bool release)
        {
            static_assert(
                sizeof(articulus::SpatialMotion<T>) == 6 * sizeof(T), "SpatialMotion layout");
            Owned<articulus::SpatialMotion<T>> d(b.bodies() * b.robots());
            run_on_device(b, release, [&] {
                if (accelerations) {
                    b.batch.download_body_accelerations(*d.storage, reference);
                } else {
                    b.batch.download_body_velocities(*d.storage, reference);
                }
            });
            return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(
                reinterpret_cast<T*>(d.data()), { b.robots(), b.bodies(), 6 }, d.owner));
        }

        // ---- shared precision-parameterized CUDA binding helpers -------------------------------

        template <class T> void cuda_sync(PyCudaBatch<T>& b, bool release)
        {
            run_on_device(b, release, [] { synchronize(); });
        }

        template <class T, class Function>
        void cuda_launch(PyCudaBatch<T>& b, bool release, Function&& function)
        {
            run_on_device(b, release, [&] { function(); });
        }

        // Binds `name(batch, download=True, *, release_gil=True)`: runs `launcher(batch)` and, with
        // `download`, synchronizes and returns `fetch(batch, release)`, else None.
        template <class T, class Launcher, class Fetch>
        void def_batch_call(
            nb::module_& m, const char* name, Launcher launcher, Fetch fetch, const char* doc)
        {
            m.def(
                name,
                [=](PyCudaBatch<T>& b, bool download, bool release) -> nb::object {
                    cuda_launch(b, release, [&] { launcher(b); });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    return fetch(b, release);
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true, doc);
        }

        template <class T> nb::object fetch_tau(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_tau(d.data()); });
            return rows_by_batch(d, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_acc(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_accelerations(d.data()); });
            return rows_by_batch(d, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_mass(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.nv() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_mass_matrix(d.data()); });
            return row_major_batch(d, b.nv(), b.nv(), b.robots());
        }

        template <class T> nb::object fetch_minv(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.nv() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_inverse_mass_matrix(d.data()); });
            return row_major_batch(d, b.nv(), b.nv(), b.robots());
        }

        template <class T> nb::object fetch_jac(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(6 * b.nv() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_jacobian(d.data()); });
            return column_major_batch(d, 6, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_jdot(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(6 * b.nv() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_jacobian_time_derivative(d.data()); });
            return column_major_batch(d, 6, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_com_jac(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(3 * b.nv() * b.robots());
            run_on_device(b, release, [&] { b.batch.download_center_of_mass_jacobian(d.data()); });
            return column_major_batch(d, 3, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_com_jdot(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(3 * b.nv() * b.robots());
            run_on_device(b, release,
                [&] { b.batch.download_center_of_mass_jacobian_time_derivative(d.data()); });
            return column_major_batch(d, 3, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_com(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(3 * b.robots());
            run_on_device(b, release, [&] { b.batch.download_center_of_mass(d.data()); });
            return rows_by_batch(d, 3, b.robots());
        }

        template <class T> nb::object fetch_vcom(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(3 * b.robots());
            run_on_device(b, release, [&] { b.batch.download_center_of_mass_velocity(d.data()); });
            return rows_by_batch(d, 3, b.robots());
        }

        template <class T> nb::object fetch_acom(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(3 * b.robots());
            run_on_device(
                b, release, [&] { b.batch.download_center_of_mass_acceleration(d.data()); });
            return rows_by_batch(d, 3, b.robots());
        }

        template <class T> nb::object fetch_rnea_derivatives(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> dq(b.nv() * b.nv() * b.robots()), dv(b.nv() * b.nv() * b.robots());
            run_on_device(
                b, release, [&] { b.batch.download_rnea_derivatives(dq.data(), dv.data()); });
            return nb::make_tuple(row_major_batch(dq, b.nv(), b.nv(), b.robots()),
                row_major_batch(dv, b.nv(), b.nv(), b.robots()));
        }

        template <class T> nb::object fetch_rnea_jvp_dtau(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.robots());
            run_on_device(
                b, release, [&] { b.batch.download(b.batch.rnea_jvp_dtau_device(), d.data()); });
            return rows_by_batch(d, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_mass_matvec_Mx(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.robots());
            run_on_device(
                b, release, [&] { b.batch.download(b.batch.mass_matvec_Mx_device(), d.data()); });
            return rows_by_batch(d, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_aba_jvp_da(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.robots());
            run_on_device(
                b, release, [&] { b.batch.download(b.batch.aba_jvp_da_device(), d.data()); });
            return rows_by_batch(d, b.nv(), b.robots());
        }

        template <class T> nb::object fetch_inverse_mass_matvec_z(PyCudaBatch<T>& b, bool release)
        {
            Uninitialized<T> d(b.nv() * b.robots());
            run_on_device(b, release,
                [&] { b.batch.download(b.batch.inverse_mass_matvec_z_device(), d.data()); });
            return rows_by_batch(d, b.nv(), b.robots());
        }

        template <class T, class Array>
        void check_group_2d(const PyCudaBatch<T>& b, std::size_t rows, std::size_t dims,
            const Array& array, const char* name)
        {
            require_cuda_device(array, b.model.device_id, name);
            require(array.shape(0) == rows && array.shape(1) == dims,
                std::string(name) + " must have shape (batch * count, dims)");
        }

        template <class T> std::size_t contact_dimension(PyCudaBatch<T>& b)
        {
            require(b.batch.has_contacts(), "upload_contacts first");
            return static_cast<std::size_t>(b.batch.contact_force_dimension());
        }

        template <class T>
        Owned<T> download_device(
            PyCudaBatch<T>& b, const T* source, std::size_t count, bool release)
        {
            Owned<T> d(count);
            run_on_device(b, release, [&] {
                synchronize();
                cu::detail::check(
                    cudaMemcpy(d.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost),
                    "cudaMemcpy D2H");
            });
            return d;
        }

        template <class T>
        std::size_t constrained_kept_entries(
            PyCudaBatch<T>& b, const articulus::ConstraintSettings<T>& s)
        {
            return s.solver == articulus::ConstraintSolver::Direct
                ? cu::detail::direct_factor_layout(b.model.device, b.batch).entries()
                : cu::detail::aba_factor_layout(b.batch).entries() + b.robots();
        }

        template <class T>
        std::vector<T> transpose_jacobian_bar(const In3<T>& bar, std::size_t robots,
            std::size_t rows, std::size_t cols, const char* name)
        {
            require(bar.shape(0) == robots && bar.shape(1) == rows && bar.shape(2) == cols, name);
            std::vector<T> transposed(robots * rows * cols);
            const T* src = bar.data();
            for (std::size_t r = 0; r < robots; ++r) {
                for (std::size_t i = 0; i < rows; ++i) {
                    for (std::size_t j = 0; j < cols; ++j) {
                        transposed[r * (rows * cols) + j * rows + i]
                            = src[r * (rows * cols) + i * cols + j];
                    }
                }
            }
            return transposed;
        }

        template <class T>
        T* upload_optional_bar(PyCudaBatch<T>& b, int slot, const std::optional<In2<T>>& bar,
            std::size_t cols, const char* msg)
        {
            if (!bar) {
                return nullptr;
            }
            require(bar->shape(0) == b.robots() && bar->shape(1) == cols, msg);
            std::lock_guard<std::mutex> lock(b.mutex);
            T* dst = b.batch.scratch_device(slot, bar->size());
            cu::detail::copy_to_device(dst, bar->data(), bar->size());
            return dst;
        }

        template <class T>
        T* upload_required_bar(
            PyCudaBatch<T>& b, int slot, const In2<T>& bar, std::size_t cols, const char* msg)
        {
            require(bar.shape(0) == b.robots() && bar.shape(1) == cols, msg);
            std::lock_guard<std::mutex> lock(b.mutex);
            T* dst = b.batch.scratch_device(slot, bar.size());
            cu::detail::copy_to_device(dst, bar.data(), bar.size());
            return dst;
        }

        template <class T>
        void maybe_upload_tau_bar(PyCudaBatch<T>& b, const std::optional<In2<T>>& y_bar)
        {
            if (y_bar) {
                require(y_bar->shape(0) == b.robots() && y_bar->shape(1) == b.nv(),
                    "y_bar must be (batch, nv)");
                b.batch.upload_tau_bar(
                    std::vector<T>(y_bar->data(), y_bar->data() + y_bar->size()));
            }
        }

        template <class T> nb::object download_nv(PyCudaBatch<T>& b, const T* ptr, bool release)
        {
            Owned<T> host = download_device(b, ptr, b.nv() * b.robots(), release);
            return rows_by_batch(host, b.nv(), b.robots());
        }

        template <class T>
        nb::object as_3d(Owned<T>& d, std::size_t b0, std::size_t b1, std::size_t b2)
        {
            return nb::cast(
                nb::ndarray<nb::numpy, T, nb::ndim<3>>(d.data(), { b0, b1, b2 }, d.owner));
        }

        template <class T> T* zero_scratch(PyCudaBatch<T>& b, int slot, std::size_t count)
        {
            std::lock_guard<std::mutex> lock(b.mutex);
            T* dst = b.batch.scratch_device(slot, count);
            if (count > 0) {
                cu::detail::check(cudaMemset(dst, 0, count * sizeof(T)), "cudaMemset scratch");
            }
            return dst;
        }

    } // namespace cuda_detail

    void bind_cuda_dynamics(nb::module_& m);
    void bind_cuda_contacts(nb::module_& m);
    void bind_cuda_kinematics(nb::module_& m);
    void bind_cuda_manifold(nb::module_& m);

} // namespace articulus_py
