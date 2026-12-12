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

    namespace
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

    } // namespace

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

    namespace
    {

        namespace cu = articulus::cuda;
        using articulus::ReferenceFrame;

        void synchronize() { cu::detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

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

            PyCudaBatch(PyDeviceModel<T>& device_model, int size, int threads_per_block,
                const PyModel<T>* host) :
                model(device_model),
                batch_size(size),
                batch(selected(device_model), size, cu::LaunchConfig { threads_per_block }),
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

        constexpr BindableArray bindable_arrays[] {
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

        template <class T> void bind_cuda_precision(nb::module_& m, const char* suffix)
        {
            using DM = PyDeviceModel<T>;
            using B = PyCudaBatch<T>;
            const auto none = nb::none();
            const ReferenceFrame local = ReferenceFrame::Local;
            const auto name = [&](const char* base) { return std::string(base) + suffix; };
            // Every call that launches, transfers or waits has a keyword-only `release_gil`
            // (default True): the GIL is released while the native work runs so other Python
            // threads proceed. A batch is used by one thread at a time; a lock only keeps
            // concurrent misuse from crashing.
            const auto sync
                = [](B& b, bool release) { run_on_device(b, release, [] { synchronize(); }); };

            nb::class_<DM>(m, name("DeviceModel").c_str(),
                "A model copied to the GPU. It is a snapshot: later changes to the host Model are "
                "not seen.")
                .def(nb::init<PyModel<T>&>(), "model"_a)
                .def(
                    "clear_scratch",
                    [](DM& self) {
                        std::lock_guard<std::mutex> lock(self.scratch_mutex);
                        self.scratch.clear();
                    },
                    "Free the batches the calls given this DeviceModel compute in (one per batch "
                    "size, kept for the next call).")
                .def_prop_ro("nq", [](const DM& self) { return self.nq; })
                .def_prop_ro("nv", [](const DM& self) { return self.nv; });

            nb::class_<B> cls(m, name("Batch").c_str(),
                "A batch of robots resident on the GPU. Arrays have the batch as their FIRST axis: "
                "q is (batch, nq), v and tau (batch, nv). Upload the state, run algorithms "
                "(asynchronous until a "
                "download or synchronize()), and download results. Calls that transfer, launch or "
                "wait take "
                "release_gil=True: the GIL is released meanwhile (use one batch per thread).");
            cls.def(
                   "__init__",
                   [](B* self, DM& model, PyModel<T>& host, int batch_size, int threads_per_block) {
                       const DeviceGuard device_guard(model.device_id);
                       new (self) B(model, batch_size, threads_per_block, &host);
                   },
                   "device_model"_a, "model"_a, "batch_size"_a, "threads_per_block"_a = 0,
                   nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(),
                   "`model` is the host Model the DeviceModel was made from (for the state "
                   "dimensions). "
                   "threads_per_block: 0 = choose by occupancy.")
                .def_prop_ro("batch_size", [](const B& self) { return self.batch_size; })
                .def(
                    "bind",
                    [](B& b, nb::kwargs arrays) {
                        std::vector<std::pair<cu::BatchArray, nb::object>> given;
                        for (const auto& [key, value] : arrays) {
                            const std::string name = nb::cast<std::string>(key);
                            const auto found = std::find_if(std::begin(bindable_arrays),
                                std::end(bindable_arrays),
                                [&](const BindableArray& entry) { return name == entry.name; });
                            require(
                                found != std::end(bindable_arrays), "bind: no array named " + name);
                            if (!value.is_none()) {
                                check_cuda_tensor<T>(value, name, b.robots(),
                                    array_dims(b, found->array), b.model.device_id);
                            }
                            given.emplace_back(found->array, nb::borrow(value));
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        std::lock_guard<std::mutex> lock(b.mutex);
                        for (auto& [array, tensor] : given) {
                            if (tensor.is_none()) {
                                b.batch.unbind(array);
                                b.bound.erase(array);
                                continue;
                            }
                            b.batch.bind(array, cuda_tensor_data<T>(tensor));
                            b.bound[array] = tensor;
                        }
                        b.bound_inputs = std::any_of(b.bound.begin(), b.bound.end(),
                            [](const auto& entry) { return is_input(entry.first); });
                    },
                    "Use the given CUDA tensors as the batch's arrays, with no copy: the inputs "
                    "(q, v, a, tau, dq, dv, da, dtau, tau_bar, a_bar) are read where they are, "
                    "and the outputs (mass_matrix, inverse_mass_matrix, dtau_dq, dtau_dv, ddq_dq, "
                    "ddq_dv, rnea_jvp_dtau, aba_jvp_da, rnea_vjp_q_bar, rnea_vjp_v_bar, "
                    "rnea_vjp_a_bar, aba_vjp_tau_bar, aba_vjp_q_bar, aba_vjp_v_bar, and a and tau "
                    "as the results of aba and rnea) are written there: rnea_cuda(batch), "
                    "crba_cuda(batch), ... then return the bound tensor (or write into out= if "
                    "given). external_forces and external_force_tangents ((batch, num_bodies * "
                    "6)) count as uploaded while bound; contact_forces, contact_force_tangents "
                    "(inputs) and contact_force_bar (the VJPs' lambda_bar) are (batch, "
                    "force_dimension) of the attached set, and upload_contacts/clear_contacts "
                    "unbind them. Each a contiguous tensor of the batch's dtype and device with "
                    "batch * dims values, the batch first; bound tensors must not overlap. None "
                    "unbinds. With an input bound, every *_cuda call recomputes from it (no state "
                    "is cached between calls); uploads write into the bound tensors.")
                .def(
                    "unbind",
                    [](B& b, nb::args names) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        if (nb::len(names) == 0) {
                            b.batch.unbind_all();
                            b.bound.clear();
                        }
                        for (const auto& item : names) {
                            const std::string name = nb::cast<std::string>(item);
                            const auto found = std::find_if(std::begin(bindable_arrays),
                                std::end(bindable_arrays),
                                [&](const BindableArray& entry) { return name == entry.name; });
                            require(found != std::end(bindable_arrays),
                                "unbind: no array named " + name);
                            b.batch.unbind(found->array);
                            b.bound.erase(found->array);
                        }
                        b.bound_inputs = std::any_of(b.bound.begin(), b.bound.end(),
                            [](const auto& entry) { return is_input(entry.first); });
                    },
                    "Restore the batch's own arrays for the names given (every bound array "
                    "without names). They hold what they held before the binding.")
                .def_prop_ro(
                    "bound",
                    [](B& b) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        nb::dict arrays;
                        for (const auto& [array, tensor] : b.bound) {
                            arrays[bindable_name(array)] = tensor;
                        }
                        return arrays;
                    },
                    "The bound tensors, by name.")
                .def_prop_ro("device_index", [](const B& self) { return self.model.device_id; })
                .def_prop_ro(
                    "parameter_version", [](const B& self) { return self.parameter_version; },
                    "Changes whenever the per-robot parameters change.")
                .def_prop_ro(
                    "parameter_override_bytes",
                    [](const B& self) { return self.batch.parameter_override_bytes(); },
                    "Device bytes held by the per-robot parameters (zero until the first upload).")
                .def(
                    "uses_model",
                    [](const B& self, const PyModel<T>& model) {
                        return self.host_handle == &model;
                    },
                    "model"_a, "Whether this batch was built for this host model object.")
                .def(
                    "upload_inertias",
                    [](B& b, const In2<T>& mass, const In3<T>& com, const In4<T>& inertia_com,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<articulus::SpatialInertia<T>> inertias
                            = inertias_from_arrays(mass, com, inertia_com, b.bodies(), count);
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_inertias(*robots, inertias);
                            } else {
                                b.batch.upload_inertias(inertias);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "mass"_a, "com"_a, "inertia_com"_a, nb::kw_only(), "robots"_a = none,
                    "release_gil"_a = true,
                    "Give each robot its own body inertias: mass is (batch, num_bodies), com "
                    "(batch, num_bodies, 3) and inertia_com, about the center of mass, "
                    "(batch, num_bodies, 3, 3). With `robots`, batch is len(robots), the other "
                    "robots keep "
                    "their "
                    "values, and the changed values reach the device in one transfer. Waits for "
                    "the "
                    "device on every stream. The model does not change.")
                .def(
                    "upload_placements",
                    [](B& b, const In3<T>& placements,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        if (placements.shape(2) == 3) {
                            const std::vector<articulus::Vec3<T>> offsets
                                = translations_from_array(placements, b.bodies(), count);
                            run_on_device(b, release_gil, [&] {
                                const DeviceGuard device_guard(b.model.device_id);
                                synchronize();
                                if (robots) {
                                    b.batch.upload_translations(*robots, offsets);
                                } else {
                                    b.batch.upload_translations(offsets);
                                }
                                synchronize();
                                ++b.parameter_version;
                            });
                            return;
                        }
                        const std::vector<articulus::SE3<T>> poses
                            = placements_from_array(placements, b.bodies(), count);
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_placements(*robots, poses);
                            } else {
                                b.batch.upload_placements(poses);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "placements"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own body placements: (batch, num_bodies, 7) in "
                    "[qw, qx, qy, qz, tx, ty, tz] order, or (batch, num_bodies, 3) for "
                    "translations only (keeping current rotations). Waits for the device on "
                    "every stream.")
                .def(
                    "upload_translations",
                    [](B& b, const In3<T>& translations,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<articulus::Vec3<T>> offsets
                            = translations_from_array(translations, b.bodies(), count);
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_translations(*robots, offsets);
                            } else {
                                b.batch.upload_translations(offsets);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "translations"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own body placement translations: (batch, num_bodies, 3), "
                    "keeping current placement rotations unchanged. Waits for the device on "
                    "every stream.")
                .def(
                    "upload_gravity",
                    [](B& b, const In2<T>& gravity, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<articulus::Vec3<T>> vectors
                            = gravity_from_array(gravity, robots ? robots->size() : b.robots());
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_gravity(*robots, vectors);
                            } else {
                                b.batch.upload_gravity(vectors);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "gravity"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own gravity: gravity is (batch, 3). With `robots`, batch "
                    "is len(robots) and the other robots keep their values. Waits for the device "
                    "on every stream.")
                .def(
                    "upload_armature",
                    [](B& b, const In2<T>& armature, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<T> values = joint_values_from_array(
                            armature, b.nv(), robots ? robots->size() : b.robots(), "armature");
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_armature(*robots, values);
                            } else {
                                b.batch.upload_armature(values);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "armature"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own armature, (batch, nv). With `robots`, batch is "
                    "len(robots) and the other robots keep their values. Waits for the device on "
                    "every stream.")
                .def(
                    "upload_damping",
                    [](B& b, const In2<T>& damping, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<T> values = joint_values_from_array(
                            damping, b.nv(), robots ? robots->size() : b.robots(), "damping");
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_damping(*robots, values);
                            } else {
                                b.batch.upload_damping(values);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "damping"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own damping, (batch, nv). With `robots`, batch is "
                    "len(robots) and the other robots keep their values. Waits for the device on "
                    "every stream.")
                .def(
                    "upload_friction",
                    [](B& b, const In2<T>& friction, const In2<T>& velocity_scale,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<T> values
                            = joint_values_from_array(friction, b.nv(), count, "friction");
                        const std::vector<T> scales = joint_values_from_array(
                            velocity_scale, b.nv(), count, "velocity_scale");
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_friction(*robots, values, scales);
                            } else {
                                b.batch.upload_friction(values, scales);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "friction"_a, "velocity_scale"_a, nb::kw_only(), "robots"_a = none,
                    "release_gil"_a = true,
                    "Give each robot its own joint friction and velocity scale, both (batch, nv). "
                    "With `robots`, batch is len(robots) and the other robots keep their values. "
                    "Waits for the device on every stream.")
                .def(
                    "upload_inertias_cuda",
                    [](B& b, const CudaIn2<T>& mass, const CudaIn2<T>& com,
                        const CudaIn2<T>& inertia_com, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        const std::size_t bodies = b.bodies();
                        require_cuda_device(mass, b.model.device_id, "mass");
                        require_cuda_device(com, b.model.device_id, "com");
                        require_cuda_device(inertia_com, b.model.device_id, "inertia_com");
                        require(mass.shape(0) == count && mass.shape(1) == bodies
                                && com.shape(0) == count && com.shape(1) == bodies * 3
                                && inertia_com.shape(0) == count
                                && inertia_com.shape(1) == bodies * 9,
                            "inertias must be CUDA (count, num_bodies), (count, num_bodies * 3) "
                            "and "
                            "(count, num_bodies * 9) tensors");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_inertias_device(mass.data(), com.data(), inertia_com.data(),
                            robot_data(robots), static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "mass"_a, "com"_a, "inertia_com"_a, nb::kw_only(), "robots"_a = nb::none(),
                    "stream"_a = 0,
                    "upload_inertias from CUDA tensors, batch first: mass (count, num_bodies), com "
                    "(count, num_bodies * 3), inertia_com about the center of mass (count, "
                    "num_bodies * 9), for the robots of a CUDA int32 `robots` (all of them when "
                    "None, count then the batch size). Enqueued on `stream`, no host round trip "
                    "and "
                    "no synchronization; the values are not checked.")
                .def(
                    "upload_placements_cuda",
                    [](B& b, const CudaIn2<T>& poses, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        const std::size_t bodies = b.bodies();
                        require_cuda_device(poses, b.model.device_id, "placements");
                        require(poses.shape(0) == count && poses.shape(1) == bodies * 7,
                            "placements must be a CUDA (count, num_bodies * 7) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_placements_device(poses.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "placements"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_placements from a CUDA (count, num_bodies * 7) tensor in "
                    "[qw, qx, qy, qz, tx, ty, tz] order; see upload_inertias_cuda.")
                .def(
                    "upload_translations_cuda",
                    [](B& b, const CudaIn2<T>& translations,
                        const std::optional<CudaRobots>& robots, std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        const std::size_t bodies = b.bodies();
                        require_cuda_device(translations, b.model.device_id, "translations");
                        require(
                            translations.shape(0) == count && translations.shape(1) == bodies * 3,
                            "translations must be a CUDA (count, num_bodies * 3) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_translations_device(translations.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "translations"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_translations from a CUDA (count, num_bodies * 3) tensor; see "
                    "upload_inertias_cuda.")
                .def(
                    "upload_gravity_cuda",
                    [](B& b, const CudaIn2<T>& gravity, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(gravity, b.model.device_id, "gravity");
                        require(gravity.shape(0) == count && gravity.shape(1) == 3,
                            "gravity must be a CUDA (count, 3) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_gravity_device(gravity.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "gravity"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_gravity from a CUDA (count, 3) tensor; see upload_inertias_cuda.")
                .def(
                    "upload_armature_cuda",
                    [](B& b, const CudaIn2<T>& armature, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(armature, b.model.device_id, "armature");
                        require(armature.shape(0) == count && armature.shape(1) == b.nv(),
                            "armature must be a CUDA (count, nv) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_armature_device(armature.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "armature"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_armature from a CUDA (count, nv) tensor; see upload_inertias_cuda.")
                .def(
                    "upload_damping_cuda",
                    [](B& b, const CudaIn2<T>& damping, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(damping, b.model.device_id, "damping");
                        require(damping.shape(0) == count && damping.shape(1) == b.nv(),
                            "damping must be a CUDA (count, nv) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_damping_device(damping.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "damping"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_damping from a CUDA (count, nv) tensor; see upload_inertias_cuda.")
                .def(
                    "upload_friction_cuda",
                    [](B& b, const CudaIn2<T>& friction, const CudaIn2<T>& velocity_scale,
                        const std::optional<CudaRobots>& robots, std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(friction, b.model.device_id, "friction");
                        require_cuda_device(velocity_scale, b.model.device_id, "velocity_scale");
                        require(friction.shape(0) == count && friction.shape(1) == b.nv()
                                && velocity_scale.shape(0) == count
                                && velocity_scale.shape(1) == b.nv(),
                            "friction and velocity_scale must be CUDA (count, nv) tensors");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_friction_device(friction.data(), velocity_scale.data(),
                            robot_data(robots), static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "friction"_a, "velocity_scale"_a, nb::kw_only(), "robots"_a = nb::none(),
                    "stream"_a = 0,
                    "upload_friction from CUDA (count, nv) tensors; see upload_inertias_cuda.")
                .def(
                    "clear_parameter_overrides",
                    [](B& b, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            b.batch.clear_parameter_overrides();
                            ++b.parameter_version;
                        });
                    },
                    nb::kw_only(), "release_gil"_a = true,
                    "Back to the model's inertias and gravity for all robots; frees the uploads.")
                .def(
                    "upload",
                    [](B& b, const std::optional<In2<T>>& q, const std::optional<In2<T>>& v,
                        const std::optional<In2<T>>& a, const std::optional<In2<T>>& tau,
                        bool release_gil) {
                        require_shape(q, b.robots(), b.nq(), "q");
                        require_shape(v, b.robots(), b.nv(), "v");
                        require_shape(a, b.robots(), b.nv(), "a");
                        require_shape(tau, b.robots(), b.nv(), "tau");
                        // Only the arrays given, straight from them: an algorithm that reads only
                        // q (CRBA, the kinematics) costs one transfer.
                        run_on_device(b, release_gil, [&] {
                            if (q) {
                                b.batch.upload_q(q->data());
                            }
                            if (v) {
                                b.batch.upload_v(v->data());
                            }
                            if (a) {
                                b.batch.upload_a(a->data());
                            }
                            if (tau) {
                                b.batch.upload_tau(tau->data());
                            }
                        });
                    },
                    "q"_a = none, "v"_a = none, "a"_a = none, "tau"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Upload the given arrays; the others keep their last uploaded values (zero at "
                    "first). "
                    "Uploading q, v or a invalidates the computed state.")
                .def(
                    "upload_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& q, const std::optional<CudaIn2<T>>& v,
                        const std::optional<CudaIn2<T>>& a, const std::optional<CudaIn2<T>>& tau,
                        std::uintptr_t stream) {
                        // Ordinary (batch, dims) row-major tensors (e.g. straight from PyTorch),
                        // copied into the Batch's arrays (the same layout) on the device,
                        // enqueued on the caller's stream (e.g.
                        // torch.cuda.current_stream().cuda_stream) for correct ordering against
                        // whatever produced these tensors.
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const auto check_shape = [&](const CudaIn2<T>& array, std::size_t dims,
                                                     const char* name) {
                            require_cuda_device(array, b.model.device_id, name);
                            require(array.shape(0) == b.robots() && array.shape(1) == dims,
                                std::string(name) + " must have shape (batch, " + name + "_dim)");
                        };
                        if (q) {
                            check_shape(*q, b.nq(), "q");
                        }
                        if (v) {
                            check_shape(*v, b.nv(), "v");
                        }
                        if (a) {
                            check_shape(*a, b.nv(), "a");
                        }
                        if (tau) {
                            check_shape(*tau, b.nv(), "tau");
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (q) {
                            copy_rows(b.batch.q_data(), q->data(), static_cast<int>(b.nq()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (v) {
                            copy_rows(b.batch.v_data(), v->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (a) {
                            copy_rows(b.batch.a_data(), a->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (tau) {
                            copy_rows(b.batch.tau_data(), tau->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (q || v || a) {
                            // No synchronize: every kernel this batch launches is enqueued on
                            // `cuda_stream`, so stream order alone guarantees correctness against
                            // whatever else the caller has also enqueued there (the whole point
                            // of threading a stream through at all).
                            b.batch.invalidate_body_state();
                        }
                    },
                    "q"_a = none, "v"_a = none, "a"_a = none, "tau"_a = none, nb::kw_only(),
                    "stream"_a = 0,
                    "Upload CUDA-resident (batch, dims) tensors directly into the batch's own "
                    "device buffers (device-to-device copy, no host round trip), enqueued "
                    "on `stream` (a raw cudaStream_t, e.g. "
                    "torch.cuda.current_stream().cuda_stream; 0 = the null/legacy stream).")
                .def(
                    "upload_tangents_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& da,
                        const std::optional<CudaIn2<T>>& dtau, const std::optional<CudaIn2<T>>& dq,
                        const std::optional<CudaIn2<T>>& dv, std::uintptr_t stream) {
                        const cudaStream_t cuda_stream = to_stream(stream);
                        if (dq) {
                            require_cuda_device(*dq, b.model.device_id, "dq");
                            require(dq->shape(0) == b.robots() && dq->shape(1) == b.nv(),
                                "dq must have shape (batch, nv)");
                        }
                        if (dv) {
                            require_cuda_device(*dv, b.model.device_id, "dv");
                            require(dv->shape(0) == b.robots() && dv->shape(1) == b.nv(),
                                "dv must have shape (batch, nv)");
                        }
                        if (da) {
                            require_cuda_device(*da, b.model.device_id, "da");
                            require(da->shape(0) == b.robots() && da->shape(1) == b.nv(),
                                "da must have shape (batch, nv)");
                        }
                        if (dtau) {
                            require_cuda_device(*dtau, b.model.device_id, "dtau");
                            require(dtau->shape(0) == b.robots() && dtau->shape(1) == b.nv(),
                                "dtau must have shape (batch, nv)");
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (dq) {
                            copy_rows(b.batch.dq_data(), dq->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (dv) {
                            copy_rows(b.batch.dv_data(), dv->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (da) {
                            copy_rows(b.batch.da_data(), da->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (dtau) {
                            copy_rows(b.batch.dtau_data(), dtau->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                    },
                    "da"_a = none, "dtau"_a = none, "dq"_a = none, "dv"_a = none, nb::kw_only(),
                    "stream"_a = 0,
                    "Tangent inputs, CUDA-resident, enqueued on `stream`: dq, dv and da for the "
                    "JVPs, "
                    "da also being mass_matvec_cuda's x and dtau inverse_mass_matvec_cuda's x.")
                .def(
                    "upload_cotangents_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& tau_bar,
                        const std::optional<CudaIn2<T>>& a_bar,
                        const std::optional<CudaIn2<T>>& y_bar, std::uintptr_t stream) {
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const auto check_shape = [&](const CudaIn2<T>& array, const char* name) {
                            require_cuda_device(array, b.model.device_id, name);
                            require(array.shape(0) == b.robots() && array.shape(1) == b.nv(),
                                std::string(name) + " must have shape (batch, nv)");
                        };
                        if (tau_bar) {
                            check_shape(*tau_bar, "tau_bar");
                        }
                        if (a_bar) {
                            check_shape(*a_bar, "a_bar");
                        }
                        if (y_bar) {
                            check_shape(*y_bar, "y_bar");
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (tau_bar) {
                            copy_rows(b.batch.vjp_tau_bar_data(), tau_bar->data(),
                                static_cast<int>(b.nv()), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                        if (a_bar) {
                            copy_rows(b.batch.vjp_a_bar_data(), a_bar->data(),
                                static_cast<int>(b.nv()), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                        if (y_bar) {
                            copy_rows(b.batch.inverse_mass_matvec_vjp_y_bar_data(), y_bar->data(),
                                static_cast<int>(b.nv()), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                    },
                    "tau_bar"_a = none, "a_bar"_a = none, "y_bar"_a = none, nb::kw_only(),
                    "stream"_a = 0,
                    "Cotangent inputs for the VJP (reverse-mode) calls (CUDA-resident, "
                    "(batch, nv), no host round trip), enqueued on `stream`: tau_bar for "
                    "rnea_vjp_cuda, a_bar for aba_vjp_cuda, y_bar for mass_matvec_vjp_cuda "
                    "(cotangent on M(q) @ x) and inverse_mass_matvec_vjp_cuda (cotangent on "
                    "M(q)^-1 @ x).")
                .def(
                    "upload_external_forces",
                    [](B& b, const In3<T>& forces, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            std::vector<T> values(forces.data(), forces.data() + forces.size());
                            b.batch.upload_external_forces(values);
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "Body-local wrenches (moment, force) of shape (batch, num_bodies, 6).")
                .def(
                    "upload_external_forces_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& forces,
                        const std::optional<CudaIn2<T>>& tangents, std::uintptr_t stream) {
                        const std::size_t dims = b.bodies() * 6;
                        for (const auto* array : { &forces, &tangents }) {
                            if (*array) {
                                require_cuda_device(**array, b.model.device_id, "external_forces");
                            }
                            require(!*array
                                    || ((*array)->shape(0) == b.robots()
                                        && (*array)->shape(1) == dims),
                                "external forces must have shape (batch, num_bodies * 6)");
                        }
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (forces) {
                            copy_rows(b.batch.external_forces_upload_device(), forces->data(),
                                static_cast<int>(dims), static_cast<int>(b.robots()), cuda_stream);
                        } else {
                            b.batch.clear_external_forces();
                        }
                        if (tangents) {
                            copy_rows(b.batch.external_force_tangent_upload_device(),
                                tangents->data(), static_cast<int>(dims),
                                static_cast<int>(b.robots()), cuda_stream);
                        } else {
                            b.batch.clear_external_force_tangent();
                        }
                    },
                    "forces"_a.none(), "tangents"_a = nb::none(), nb::kw_only(), "stream"_a = 0,
                    "Body-local wrenches (moment, force) as a CUDA (batch, num_bodies * 6) tensor, "
                    "and optionally their tangents, enqueued on `stream`; None clears them.")
                .def("clear_external_forces",
                    [](B& b) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        b.batch.clear_external_forces();
                    })
                .def(
                    "upload_contacts",
                    [](B& b, const articulus::ContactSet<T>& contacts, bool reallocate) {
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_contacts(contacts, reallocate);
                        forget_contact_bindings(b);
                    },
                    "contacts"_a, nb::kw_only(), "reallocate"_a = false,
                    "Attach a contact set: rnea, aba, their JVPs, VJPs and derivatives, and "
                    "nonlinear_effects then take its forces (zero until uploaded), and the VJPs "
                    "write lambda_bar (download_contact_force_bar). The contact arrays are kept "
                    "across sets and grow only for a set larger than any before; reallocate=True "
                    "frees them first and allocates them for this set, to give back what a "
                    "larger earlier set took.")
                .def("clear_contacts",
                    [](B& b) {
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.clear_contacts();
                        forget_contact_bindings(b);
                    })
                .def_prop_ro("has_contacts", [](B& b) { return b.batch.has_contacts(); })
                .def(
                    "download_constraint_status",
                    [](B& b, bool release_gil) {
                        std::vector<int> iterations;
                        std::vector<T> residuals;
                        run_on_device(b, release_gil, [&] {
                            synchronize();
                            b.batch.download_constraint_status(iterations, residuals);
                        });
                        return nb::make_tuple(iterations, residuals);
                    },
                    nb::kw_only(), "release_gil"_a = true,
                    "(iterations, residuals): each robot's refinements and final residual in the "
                    "last constrained call, as lists.")
                .def_prop_ro("contact_force_dimension",
                    [](B& b) { return b.batch.contact_force_dimension(); })
                .def(
                    "upload_contact_forces",
                    [](B& b, const In2<T>& forces, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            b.batch.upload_contact_forces(
                                std::vector<T>(forces.data(), forces.data() + forces.size()));
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "The contact forces, (batch, force_dimension).")
                .def(
                    "upload_contact_force_tangents",
                    [](B& b, const In2<T>& tangents, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            b.batch.upload_contact_force_tangent(
                                std::vector<T>(tangents.data(), tangents.data() + tangents.size()));
                        });
                    },
                    "tangents"_a, nb::kw_only(), "release_gil"_a = true,
                    "The JVPs' contact force tangents, (batch, force_dimension).")
                .def("clear_contact_force_tangents",
                    [](B& b) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        b.batch.clear_contact_force_tangent();
                    })
                .def(
                    "download_contact_force_bar",
                    [](B& b, bool release_gil) {
                        const std::size_t dimension
                            = static_cast<std::size_t>(b.batch.contact_force_dimension());
                        Owned<T> d(dimension * b.robots());
                        run_on_device(b, release_gil,
                            [&] { b.batch.download_contact_force_bar(*d.storage); });
                        return rows_by_batch(d, dimension, b.robots());
                    },
                    nb::kw_only(), "release_gil"_a = true,
                    "The last VJP's lambda_bar, (batch, force_dimension).")
                .def(
                    "upload_contact_forces_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& forces,
                        const std::optional<CudaIn2<T>>& tangents, std::uintptr_t stream) {
                        const std::size_t dimension
                            = static_cast<std::size_t>(b.batch.contact_force_dimension());
                        require(b.batch.has_contacts(), "upload_contacts first");
                        for (const auto* array :
                            { forces ? &*forces : nullptr, tangents ? &*tangents : nullptr }) {
                            if (array != nullptr) {
                                require_cuda_device(*array, b.model.device_id, "contact_forces");
                            }
                            require(array == nullptr
                                    || (array->shape(0) == b.robots()
                                        && array->shape(1) == dimension),
                                "contact arrays must have shape (batch, force_dimension)");
                        }
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (forces) {
                            copy_rows(b.batch.contact_forces_data(), forces->data(),
                                static_cast<int>(dimension), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                        if (tangents) {
                            copy_rows(b.batch.contact_force_tangent_data(), tangents->data(),
                                static_cast<int>(dimension), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                    },
                    "forces"_a = none, "tangents"_a = none, nb::kw_only(), "stream"_a = 0,
                    "CUDA-resident (batch, force_dimension) contact forces and their tangents, "
                    "enqueued on `stream`.")
                .def(
                    "contact_force_bar_cuda",
                    [](B& b, std::uintptr_t stream, nb::handle out) {
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        const Outputs<T> outputs(
                            out, 1, b.robots(), b.model.device_id, to_stream(stream));
                        return outputs.to_batch(0, b.batch.contact_force_bar_device(),
                            static_cast<std::size_t>(b.batch.contact_force_dimension()),
                            to_stream(stream));
                    },
                    nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                    "The last VJP's lambda_bar as a fresh CUDA (batch, force_dimension) tensor.")
                .def(
                    "upload_tangents",
                    [](B& b, const std::optional<In2<T>>& dq, const std::optional<In2<T>>& dv,
                        const std::optional<In2<T>>& da, const std::optional<In2<T>>& dtau,
                        bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            if (dq) {
                                b.batch.upload_dq(
                                    std::vector<T>(dq->data(), dq->data() + dq->size()));
                            }
                            if (dv) {
                                b.batch.upload_dv(
                                    std::vector<T>(dv->data(), dv->data() + dv->size()));
                            }
                            if (da) {
                                b.batch.upload_da(
                                    std::vector<T>(da->data(), da->data() + da->size()));
                            }
                            if (dtau) {
                                b.batch.upload_dtau(
                                    std::vector<T>(dtau->data(), dtau->data() + dtau->size()));
                            }
                        });
                    },
                    "dq"_a = none, "dv"_a = none, "da"_a = none, "dtau"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Tangent directions for the JVP (forward-mode) calls below: dq/dv for "
                    "rnea_jvp/aba_jvp; da is also mass_matvec's own x; dtau is also "
                    "inverse_mass_matvec's own "
                    "x. The others keep their last uploaded values.")
                .def(
                    "upload_external_force_tangents",
                    [](B& b, const In3<T>& forces, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            b.batch.upload_external_force_tangent(
                                std::vector<T>(forces.data(), forces.data() + forces.size()));
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "Tangent direction for the external wrenches, shape (batch, num_bodies, 6) "
                    "(used by rnea_jvp/aba_jvp when external_forces are also uploaded).")
                .def(
                    "upload_cotangents",
                    [](B& b, const std::optional<In2<T>>& tau_bar,
                        const std::optional<In2<T>>& a_bar, const std::optional<In2<T>>& y_bar,
                        bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            if (tau_bar) {
                                b.batch.upload_tau_bar(std::vector<T>(
                                    tau_bar->data(), tau_bar->data() + tau_bar->size()));
                            }
                            if (a_bar) {
                                b.batch.upload_a_bar(
                                    std::vector<T>(a_bar->data(), a_bar->data() + a_bar->size()));
                            }
                            if (y_bar) {
                                b.batch.upload_inverse_mass_matvec_vjp_y_bar(
                                    std::vector<T>(y_bar->data(), y_bar->data() + y_bar->size()));
                            }
                        });
                    },
                    "tau_bar"_a = none, "a_bar"_a = none, "y_bar"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Cotangent inputs for the VJP (reverse-mode) calls below: tau_bar for "
                    "rnea_vjp, a_bar for aba_vjp, y_bar for mass_matvec_vjp (cotangent on "
                    "M(q) @ x) and inverse_mass_matvec_vjp (cotangent on M(q)^-1 @ x). The others "
                    "keep their "
                    "last uploaded values.");

            // ---- result fetchers: allocate (GIL), download (native, GIL released), wrap (GIL)
            // ---- Each raises RuntimeError if its result was not computed.
            const auto fetch_tau = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.robots());
                run_on_device(b, release, [&] { b.batch.download_tau(d.data()); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_acc = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.robots());
                run_on_device(b, release, [&] { b.batch.download_accelerations(d.data()); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_mass = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.nv() * b.robots());
                run_on_device(b, release, [&] { b.batch.download_mass_matrix(d.data()); });
                return row_major_batch(d, b.nv(), b.nv(), b.robots());
            };
            const auto fetch_minv = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.nv() * b.robots());
                run_on_device(b, release, [&] { b.batch.download_inverse_mass_matrix(d.data()); });
                return row_major_batch(d, b.nv(), b.nv(), b.robots());
            };
            const auto fetch_jac = [](B& b, bool release) {
                Uninitialized<T> d(6 * b.nv() * b.robots());
                run_on_device(b, release, [&] { b.batch.download_jacobian(d.data()); });
                return column_major_batch(d, 6, b.nv(), b.robots());
            };
            const auto fetch_jdot = [](B& b, bool release) {
                Uninitialized<T> d(6 * b.nv() * b.robots());
                run_on_device(
                    b, release, [&] { b.batch.download_jacobian_time_derivative(d.data()); });
                return column_major_batch(d, 6, b.nv(), b.robots());
            };
            const auto fetch_com_jac = [](B& b, bool release) {
                Uninitialized<T> d(3 * b.nv() * b.robots());
                run_on_device(
                    b, release, [&] { b.batch.download_center_of_mass_jacobian(d.data()); });
                return column_major_batch(d, 3, b.nv(), b.robots());
            };
            const auto fetch_com_jdot = [](B& b, bool release) {
                Uninitialized<T> d(3 * b.nv() * b.robots());
                run_on_device(b, release,
                    [&] { b.batch.download_center_of_mass_jacobian_time_derivative(d.data()); });
                return column_major_batch(d, 3, b.nv(), b.robots());
            };
            const auto fetch_com = [](B& b, bool release) {
                Uninitialized<T> d(3 * b.robots());
                run_on_device(b, release, [&] { b.batch.download_center_of_mass(d.data()); });
                return rows_by_batch(d, 3, b.robots());
            };
            const auto fetch_vcom = [](B& b, bool release) {
                Uninitialized<T> d(3 * b.robots());
                run_on_device(
                    b, release, [&] { b.batch.download_center_of_mass_velocity(d.data()); });
                return rows_by_batch(d, 3, b.robots());
            };
            const auto fetch_acom = [](B& b, bool release) {
                Uninitialized<T> d(3 * b.robots());
                run_on_device(
                    b, release, [&] { b.batch.download_center_of_mass_acceleration(d.data()); });
                return rows_by_batch(d, 3, b.robots());
            };
            const auto fetch_rnea_derivatives = [](B& b, bool release) {
                Uninitialized<T> dq(b.nv() * b.nv() * b.robots()), dv(b.nv() * b.nv() * b.robots());
                run_on_device(
                    b, release, [&] { b.batch.download_rnea_derivatives(dq.data(), dv.data()); });
                return nb::make_tuple(row_major_batch(dq, b.nv(), b.nv(), b.robots()),
                    row_major_batch(dv, b.nv(), b.nv(), b.robots()));
            };
            const auto fetch_rnea_jvp_dtau = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.robots());
                run_on_device(b, release,
                    [&] { b.batch.download(b.batch.rnea_jvp_dtau_device(), d.data()); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_mass_matvec_Mx = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.robots());
                run_on_device(b, release,
                    [&] { b.batch.download(b.batch.mass_matvec_Mx_device(), d.data()); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_aba_jvp_da = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.robots());
                run_on_device(
                    b, release, [&] { b.batch.download(b.batch.aba_jvp_da_device(), d.data()); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_inverse_mass_matvec_z = [](B& b, bool release) {
                Uninitialized<T> d(b.nv() * b.robots());
                run_on_device(b, release,
                    [&] { b.batch.download(b.batch.inverse_mass_matvec_z_device(), d.data()); });
                return rows_by_batch(d, b.nv(), b.robots());
            };

            // Downloads as methods of the batch (results kept on the device by download=False).
            const auto download_method = [&](const char* method, auto fetch, const char* doc) {
                cls.def(
                    method,
                    [=](B& b, bool release) {
                        sync(b, release);
                        return fetch(b, release);
                    },
                    nb::kw_only(), "release_gil"_a = true, doc);
            };
            download_method(
                "download_tau", fetch_tau, "Joint torques of the last rnea, (batch, nv).");
            download_method("download_accelerations", fetch_acc,
                "Accelerations of the last aba / aba_derivatives, (batch, nv).");
            download_method("download_mass_matrix", fetch_mass, "Mass matrices, (batch, nv, nv).");
            download_method("download_inverse_mass_matrix", fetch_minv,
                "Inverse mass matrices, (batch, nv, nv).");
            download_method(
                "download_rnea_derivatives", fetch_rnea_derivatives, "(dtau/dq, dtau/dv).");
            download_method(
                "download_rnea_jvp_dtau", fetch_rnea_jvp_dtau, "rnea_jvp's dtau, (batch, nv).");
            download_method("download_mass_matvec", fetch_mass_matvec_Mx,
                "mass_matvec's M(q) @ x, (batch, nv).");
            download_method("download_aba_jvp_da", fetch_aba_jvp_da, "aba_jvp's da, (batch, nv).");
            download_method("download_inverse_mass_matvec", fetch_inverse_mass_matvec_z,
                "inverse_mass_matvec's M(q)^-1 @ x, (batch, nv).");
            download_method(
                "download_jacobian", fetch_jac, "The last body/frame Jacobian, (batch, 6, nv).");
            download_method("download_jacobian_time_derivative", fetch_jdot,
                "The last Jacobian time derivative, (batch, 6, nv).");
            download_method("download_center_of_mass", fetch_com, "(batch, 3).");
            download_method("download_center_of_mass_velocity", fetch_vcom, "(batch, 3).");
            download_method("download_center_of_mass_acceleration", fetch_acom, "(batch, 3).");
            download_method("download_center_of_mass_jacobian", fetch_com_jac, "(batch, 3, nv).");
            download_method("download_center_of_mass_jacobian_time_derivative", fetch_com_jdot,
                "(batch, 3, nv).");
            cls.def(
                   "download_body_poses",
                   [sync](B& b, bool release) {
                       sync(b, release);
                       return download_poses(b, release);
                   },
                   nb::kw_only(), "release_gil"_a = true, "Body poses, (batch, num_bodies, 4, 4).")
                .def(
                    "download_body_velocities",
                    [sync](B& b, ReferenceFrame reference, bool release) {
                        sync(b, release);
                        return download_motions(b, false, reference, release);
                    },
                    "reference"_a = local, nb::kw_only(), "release_gil"_a = true)
                .def(
                    "download_body_accelerations",
                    [sync](B& b, ReferenceFrame reference, bool release) {
                        sync(b, release);
                        return download_motions(b, true, reference, release);
                    },
                    "reference"_a = local, nb::kw_only(), "release_gil"_a = true);

            // ---- algorithms: launch, and download the result unless download=False --------
            const auto launch = [](B& b, bool release, auto&& function) {
                run_on_device(b, release, [&] { function(); });
            };
            const auto simple = [&](const char* fn, auto launcher, auto fetch, const char* doc) {
                m.def(
                    fn,
                    [=](B& b, bool download, bool release) -> nb::object {
                        launch(b, release, [&] { launcher(b); });
                        if (!download) {
                            return nb::none();
                        }
                        sync(b, release);
                        return fetch(b, release);
                    },
                    "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true, doc);
            };
            simple(
                "rnea", [](B& b) { cu::rnea(b.model.device, b.batch); }, fetch_tau,
                "Inverse dynamics (uses q, v, a and any uploaded external forces): torques (batch, "
                "nv).");
            m.def(
                "rnea_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::rnea(device, batch, s);
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Inverse dynamics, entirely on the device (uses q/v/a uploaded via "
                "upload_cuda): a fresh CUDA (batch, nv) tensor, enqueued on `stream` (no "
                "backward yet).");
            m.def(
                "rnea_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle a, nb::handle external_forces,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, a },
                            { cu::BatchArray::external_forces, external_forces } },
                        { cu::BatchArray::tau },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::rnea(device, batch, s);
                        },
                        stream, out);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The torques (batch, nv) of the given q, v and a, read in place, written into out= "
                "or fresh tensors (no copy in or out); computed in a batch the DeviceModel keeps "
                "per batch size (shared parameters). external_forces, (batch, num_bodies * 6) or "
                "(batch, num_bodies, 6) body-local wrenches, are read in place too.");
            m.def(
                "rnea_vjp_cuda",
                [](B& b, nb::handle param_grads, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    nb::object res = run_given<T>(
                        b, { },
                        { cu::BatchArray::tau, cu::BatchArray::rnea_vjp_q_bar,
                            cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (pgrads.active()) {
                                cu::rnea_vjp(device, batch, pgrads.get(), s);
                            } else {
                                cu::rnea_vjp(device, batch, s);
                            }
                        },
                        stream, out);
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, nb::kw_only(), nb::arg("param_grads").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to rnea_cuda, entirely on the device: "
                "(tau, q_bar, v_bar, a_bar[, param_grads]).");
            m.def(
                "rnea_vjp_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle a, nb::handle tau_bar,
                    nb::handle external_forces, nb::handle param_grads, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    const cudaStream_t cuda_stream = to_stream(stream);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    nb::object res = run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, a }, { cu::BatchArray::tau_bar, tau_bar },
                            { cu::BatchArray::external_forces, external_forces } },
                        { cu::BatchArray::tau, cu::BatchArray::rnea_vjp_q_bar,
                            cu::BatchArray::rnea_vjp_v_bar, cu::BatchArray::rnea_vjp_a_bar },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (pgrads.active()) {
                                cu::rnea_vjp(device, batch, pgrads.get(), s);
                            } else {
                                cu::rnea_vjp(device, batch, s);
                            }
                        },
                        stream, out);
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "tau_bar"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(),
                nb::arg("param_grads").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(tau, q_bar, v_bar, a_bar[, param_grads]) of the given q, v, a and tau_bar.");
            simple(
                "aba", [](B& b) { cu::aba(b.model.device, b.batch); }, fetch_acc,
                "Forward dynamics (uses q, v, tau and any external forces): accelerations (batch, "
                "nv).");
            m.def(
                "aba_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::a },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::aba(device, batch, s);
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Forward dynamics, entirely on the device (uses q/v/tau uploaded via "
                "upload_cuda): a fresh CUDA (batch, nv) tensor, enqueued on `stream` (no "
                "backward yet).");
            m.def(
                "aba_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle tau,
                    nb::handle external_forces, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::tau, tau },
                            { cu::BatchArray::external_forces, external_forces } },
                        { cu::BatchArray::a },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::aba(device, batch, s);
                        },
                        stream, out);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The accelerations (batch, nv) of the given q, v and tau, read in place, written "
                "into out= or fresh tensors (no copy in or out); computed in a batch the "
                "DeviceModel keeps per batch size (shared parameters). external_forces, (batch, "
                "num_bodies * 6) or (batch, num_bodies, 6) body-local wrenches, are read in place "
                "too.");
            m.def(
                "rnea_jvp_cuda",
                [](B& b, nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    return run_given<T>(
                        b, { }, { cu::BatchArray::rnea_jvp_dtau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (params.active()) {
                                cu::rnea_jvp(device, batch, params.get(), s);
                            } else {
                                cu::rnea_jvp(device, batch, s);
                            }
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Analytical tangent of rnea along uploaded tangents and optional param_tangents.");
            m.def(
                "rnea_jvp_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle a, nb::handle dq,
                    nb::handle dv, nb::handle da, nb::handle external_forces,
                    nb::handle external_force_tangents, nb::handle param_tangents,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    return run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, a }, { cu::BatchArray::dq, dq },
                            { cu::BatchArray::dv, dv }, { cu::BatchArray::da, da },
                            { cu::BatchArray::external_forces, external_forces },
                            { cu::BatchArray::external_force_tangents, external_force_tangents } },
                        { cu::BatchArray::rnea_jvp_dtau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (params.active()) {
                                cu::rnea_jvp(device, batch, params.get(), s);
                            } else {
                                cu::rnea_jvp(device, batch, s);
                            }
                        },
                        stream, out);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(),
                nb::arg("external_force_tangents").none() = nb::none(),
                nb::arg("param_tangents").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The tangent of the torques (batch, nv) of the given q, v, a, dq, dv, da and "
                "optional param_tangents.");
            m.def(
                "aba_jvp_cuda",
                [](B& b, nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    return run_given<T>(
                        b, { }, { cu::BatchArray::aba_jvp_da },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (params.active()) {
                                cu::aba_jvp(device, batch, params.get(), s);
                            } else {
                                cu::aba_jvp(device, batch, s);
                            }
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Analytical tangent of aba along uploaded tangents and optional param_tangents.");
            m.def(
                "aba_jvp_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle tau, nb::handle dq,
                    nb::handle dv, nb::handle dtau, nb::handle external_forces,
                    nb::handle external_force_tangents, nb::handle param_tangents,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    return run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::tau, tau }, { cu::BatchArray::dq, dq },
                            { cu::BatchArray::dv, dv }, { cu::BatchArray::dtau, dtau },
                            { cu::BatchArray::external_forces, external_forces },
                            { cu::BatchArray::external_force_tangents, external_force_tangents } },
                        { cu::BatchArray::aba_jvp_da },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (params.active()) {
                                cu::aba_jvp(device, batch, params.get(), s);
                            } else {
                                cu::aba_jvp(device, batch, s);
                            }
                        },
                        stream, out);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(),
                nb::arg("external_force_tangents").none() = nb::none(),
                nb::arg("param_tangents").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The tangent of the accelerations (batch, nv) of the given q, v, tau, dq, dv, "
                "dtau and optional param_tangents.");
            const auto check_group_2d = [](const B& b, std::size_t rows, std::size_t dims,
                                            const auto& array, const char* name) {
                require_cuda_device(array, b.model.device_id, name);
                require(array.shape(0) == rows && array.shape(1) == dims,
                    std::string(name) + " must have shape (batch * count, dims)");
            };
            m.def(
                "rnea_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& da, CudaOut2<T> dtau,
                    const std::optional<CudaIn2<T>>& external_force_tangents,
                    const std::optional<CudaIn2<T>>& contact_force_tangents,
                    nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), da, "da");
                    check_group_2d(b, rows, b.nv(), dtau, "dtau");
                    if (external_force_tangents) {
                        check_group_2d(b, rows, static_cast<std::size_t>(b.model.bodies) * 6,
                            *external_force_tangents, "external_force_tangents");
                    }
                    if (contact_force_tangents) {
                        require(b.batch.has_contacts(),
                            "contact_force_tangents requires contacts attached to the batch");
                        check_group_2d(b, rows,
                            static_cast<std::size_t>(b.batch.contact_force_dimension()),
                            *contact_force_tangents, "contact_force_tangents");
                    }
                    CudaParameterTangents<T> params(
                        param_tangents, rows, b.bodies(), b.nv(), b.model.device_id);
                    auto group
                        = articulus::TangentGroup<T>(count)
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_da(da.data())
                              .with_external_forces(external_force_tangents
                                      ? external_force_tangents->data()
                                      : nullptr)
                              .with_contact_forces(
                                  contact_force_tangents ? contact_force_tangents->data() : nullptr)
                              .with_parameters(params.get());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::rnea_jvp(device, batch, group, dtau.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "da"_a, "dtau"_a, nb::kw_only(),
                "external_force_tangents"_a = none, "contact_force_tangents"_a = none,
                nb::arg("param_tangents").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Multi-tangent RNEA JVP: returns primal tau (batch, nv) and writes dtau "
                "(batch * count, nv) in place.");
            m.def(
                "aba_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& dtau, CudaOut2<T> da,
                    const std::optional<CudaIn2<T>>& external_force_tangents,
                    const std::optional<CudaIn2<T>>& contact_force_tangents,
                    nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), dtau, "dtau");
                    check_group_2d(b, rows, b.nv(), da, "da");
                    if (external_force_tangents) {
                        check_group_2d(b, rows, static_cast<std::size_t>(b.model.bodies) * 6,
                            *external_force_tangents, "external_force_tangents");
                    }
                    if (contact_force_tangents) {
                        require(b.batch.has_contacts(),
                            "contact_force_tangents requires contacts attached to the batch");
                        check_group_2d(b, rows,
                            static_cast<std::size_t>(b.batch.contact_force_dimension()),
                            *contact_force_tangents, "contact_force_tangents");
                    }
                    CudaParameterTangents<T> params(
                        param_tangents, rows, b.bodies(), b.nv(), b.model.device_id);
                    auto group
                        = articulus::TangentGroup<T>(count)
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_dtau(dtau.data())
                              .with_external_forces(external_force_tangents
                                      ? external_force_tangents->data()
                                      : nullptr)
                              .with_contact_forces(
                                  contact_force_tangents ? contact_force_tangents->data() : nullptr)
                              .with_parameters(params.get());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::a },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::aba_jvp(device, batch, group, da.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "dtau"_a, "da"_a, nb::kw_only(),
                "external_force_tangents"_a = none, "contact_force_tangents"_a = none,
                nb::arg("param_tangents").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Multi-tangent ABA JVP: returns primal a (batch, nv) and writes da "
                "(batch * count, nv) in place.");
            // ---- contacts (the batch's set; see Batch.upload_contacts) ------------------------
            // numpy: (batch, dims) arrays, through a device scratch array.
            const auto contact_dimension = [](B& b) {
                require(b.batch.has_contacts(), "upload_contacts first");
                return static_cast<std::size_t>(b.batch.contact_force_dimension());
            };
            const auto download_device = [](B& b, const T* source, std::size_t count,
                                             bool release) {
                Owned<T> d(count);
                run_on_device(b, release, [&] {
                    synchronize();
                    cu::detail::check(
                        cudaMemcpy(d.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost),
                        "cudaMemcpy D2H");
                });
                return d;
            };
            m.def(
                "contact_jacobian",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b);
                    const std::size_t count = rows * b.nv() * b.robots();
                    T* Jc = b.scratch_device_locked(0, count);
                    launch(b, release, [&] { cu::contact_jacobian(b.model.device, b.batch, Jc); });
                    Owned<T> d = download_device(b, Jc, count, release);
                    return column_major_batch(d, rows, b.nv(), b.robots());
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "The stacked contact Jacobian, (batch, force_dimension, nv).");
            m.def(
                "contact_jacobian_transpose_matvec",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    contact_dimension(b);
                    const std::size_t count = b.nv() * b.robots();
                    T* y = b.scratch_device_locked(0, count);
                    launch(b, release,
                        [&] { cu::contact_jacobian_transpose_matvec(b.model.device, b.batch, y); });
                    Owned<T> d = download_device(b, y, count, release);
                    return rows_by_batch(d, b.nv(), b.robots());
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "Jc^T lambda of the uploaded contact forces, (batch, nv).");
            m.def(
                "contact_jacobian_transpose_matvec_jvp",
                [=](B& b, nb::handle param_tangents, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    contact_dimension(b);
                    const std::size_t count = b.nv() * b.robots();
                    T* y = b.scratch_device_locked(0, count);
                    T* dy = b.scratch_device_locked(1, count);
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    launch(b, release, [&] {
                        if (params.active()) {
                            cu::contact_jacobian_transpose_matvec_jvp(
                                b.model.device, b.batch, params.get(), y, dy);
                        } else {
                            cu::contact_jacobian_transpose_matvec_jvp(
                                b.model.device, b.batch, y, dy);
                        }
                    });
                    Owned<T> y_host = download_device(b, y, count, release);
                    Owned<T> dy_host = download_device(b, dy, count, release);
                    return nb::make_tuple(rows_by_batch(y_host, b.nv(), b.robots()),
                        rows_by_batch(dy_host, b.nv(), b.robots()));
                },
                "batch"_a, nb::kw_only(), nb::arg("param_tangents").none() = nb::none(),
                "release_gil"_a = true,
                "(y, dy): Jc^T lambda and its tangent along uploaded dq, contact force tangents "
                "and optional param_tangents.");
            m.def(
                "contact_jacobian_transpose_matvec_vjp",
                [=](B& b, const In2<T>& y_bar, nb::handle param_grads, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b);
                    require(y_bar.size() == b.nv() * b.robots(), "y_bar must be (batch, nv)");
                    const std::size_t count = b.nv() * b.robots();
                    T* y = b.scratch_device_locked(0, count);
                    T* bar = b.scratch_device_locked(1, y_bar.size());
                    CudaHostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    launch(b, release, [&] {
                        cu::detail::copy_to_device(bar, y_bar.data(), y_bar.size());
                        if (pgrads.active()) {
                            cu::contact_jacobian_transpose_matvec_vjp(
                                b.model.device, b.batch, bar, y, pgrads.get());
                        } else {
                            cu::contact_jacobian_transpose_matvec_vjp(
                                b.model.device, b.batch, bar, y);
                        }
                    });
                    Owned<T> y_host = download_device(b, y, count, release);
                    Owned<T> q_bar = download_device(
                        b, b.batch.rnea_vjp_q_bar_device(), b.nv() * b.robots(), release);
                    Owned<T> lambda_bar = download_device(
                        b, b.batch.contact_force_bar_device(), rows * b.robots(), release);
                    pgrads.download(b, release);
                    nb::object out = nb::make_tuple(rows_by_batch(y_host, b.nv(), b.robots()),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(lambda_bar, rows, b.robots()));
                    return pgrads.active() ? append_to_tuple(out, pgrads.host.result) : out;
                },
                "batch"_a, "y_bar"_a, nb::kw_only(), nb::arg("param_grads").none() = nb::none(),
                "release_gil"_a = true,
                "(y, q_bar, lambda_bar[, param_grads]) for the cotangent y_bar (batch, nv).");
            m.def(
                "contact_acceleration",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b);
                    const std::size_t count = rows * b.robots();
                    T* r = b.scratch_device_locked(0, count);
                    launch(
                        b, release, [&] { cu::contact_acceleration(b.model.device, b.batch, r); });
                    Owned<T> d = download_device(b, r, count, release);
                    return rows_by_batch(d, rows, b.robots());
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "The contact accelerations (see articulus.contact_acceleration) at the uploaded q, "
                "v, a, "
                "(batch, force_dimension).");
            m.def(
                "contact_acceleration_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b);
                    const std::size_t count = rows * b.robots();
                    T* r = b.scratch_device_locked(0, count);
                    T* dr = b.scratch_device_locked(1, count);
                    launch(b, release,
                        [&] { cu::contact_acceleration_jvp(b.model.device, b.batch, r, dr); });
                    Owned<T> r_host = download_device(b, r, count, release);
                    Owned<T> dr_host = download_device(b, dr, count, release);
                    return nb::make_tuple(rows_by_batch(r_host, rows, b.robots()),
                        rows_by_batch(dr_host, rows, b.robots()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(r, dr) along the uploaded dq, dv, da.");
            m.def(
                "contact_acceleration_vjp",
                [=](B& b, const In2<T>& r_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b);
                    require(r_bar.size() == rows * b.robots(),
                        "r_bar must be (batch, force_dimension)");
                    const std::size_t count = rows * b.robots();
                    T* r = b.scratch_device_locked(0, count);
                    T* bar = b.scratch_device_locked(1, r_bar.size());
                    launch(b, release, [&] {
                        cu::detail::copy_to_device(bar, r_bar.data(), r_bar.size());
                        cu::contact_acceleration_vjp(b.model.device, b.batch, bar, r);
                    });
                    const std::size_t n = b.nv() * b.robots();
                    Owned<T> r_host = download_device(b, r, count, release);
                    Owned<T> q_bar
                        = download_device(b, b.batch.rnea_vjp_q_bar_device(), n, release);
                    Owned<T> v_bar
                        = download_device(b, b.batch.rnea_vjp_v_bar_device(), n, release);
                    Owned<T> a_bar
                        = download_device(b, b.batch.rnea_vjp_a_bar_device(), n, release);
                    return nb::make_tuple(rows_by_batch(r_host, rows, b.robots()),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(v_bar, b.nv(), b.robots()),
                        rows_by_batch(a_bar, b.nv(), b.robots()));
                },
                "batch"_a, "r_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(r, q_bar, v_bar, a_bar) for the cotangent r_bar (batch, force_dimension).");

            // torch: CUDA (batch, dims) tensors, read and written in place (DirectArrays).
            m.def(
                "contact_jacobian_cuda",
                [=](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t dims = contact_dimension(b) * b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object Jc = outputs.tensor(0, dims);
                    cu::contact_jacobian(
                        b.model.device, b.batch, cuda_tensor_data<T>(Jc), cuda_stream);
                    return Jc;
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The stacked contact Jacobian, a CUDA (batch, nv * force_dimension) tensor with "
                "columns contiguous.");
            m.def(
                "contact_jacobian_transpose_matvec_cuda",
                [=](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* y = direct.output(0, 0, b.nv());
                    cu::contact_jacobian_transpose_matvec(b.model.device, b.batch, y, cuda_stream);
                    return direct.result(0);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Jc^T lambda, a CUDA (batch, nv) tensor.");
            m.def(
                "contact_jacobian_transpose_matvec_jvp_cuda",
                [=](B& b, nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    contact_dimension(b);
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* y = direct.output(0, 0, b.nv());
                    T* dy = direct.output(1, 1, b.nv());
                    if (params.active()) {
                        cu::contact_jacobian_transpose_matvec_jvp(
                            b.model.device, b.batch, params.get(), y, dy, cuda_stream);
                    } else {
                        cu::contact_jacobian_transpose_matvec_jvp(
                            b.model.device, b.batch, y, dy, cuda_stream);
                    }
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, nb::kw_only(), nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(y, dy) as CUDA (batch, nv) tensors.");
            m.def(
                "contact_jacobian_transpose_matvec_jvp_group_cuda",
                [=](B& b, const CudaIn2<T>& dq,
                    const std::optional<CudaIn2<T>>& contact_force_tangents, int count,
                    nb::handle param_tangents, std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t m = contact_dimension(b);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    if (contact_force_tangents) {
                        check_group_2d(
                            b, rows, m, *contact_force_tangents, "contact_force_tangents");
                    }
                    CudaParameterTangents<T> params(
                        param_tangents, rows, b.bodies(), b.nv(), b.model.device_id);
                    nb::object y
                        = new_cuda_tensor<T>(b.robots(), b.nv(), b.model.device_id, cuda_stream);
                    nb::object dy
                        = new_cuda_tensor<T>(rows, b.nv(), b.model.device_id, cuda_stream);
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    tangents.parameters = params.get();
                    cu::contact_jacobian_transpose_matvec_jvp(b.model.device, b.batch, tangents,
                        contact_force_tangents ? contact_force_tangents->data() : nullptr,
                        cuda_tensor_data<T>(y), cuda_tensor_data<T>(dy), cuda_stream);
                    return nb::make_tuple(y, dy);
                },
                "batch"_a, "dq"_a, nb::arg("contact_force_tangents").none(), "count"_a,
                nb::kw_only(), nb::arg("param_tangents").none() = nb::none(), "stream"_a = 0,
                "Multi-tangent JVP of contact_jacobian_transpose_matvec on CUDA.");
            m.def(
                "contact_jacobian_transpose_matvec_vjp_cuda",
                [=](B& b, const CudaIn2<T>& y_bar, nb::handle param_grads, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* bar = direct.input(1, y_bar, b.nv());
                    T* y = direct.output(0, 0, b.nv());
                    if (pgrads.active()) {
                        cu::contact_jacobian_transpose_matvec_vjp(
                            b.model.device, b.batch, bar, y, pgrads.get(), cuda_stream);
                    } else {
                        cu::contact_jacobian_transpose_matvec_vjp(
                            b.model.device, b.batch, bar, y, cuda_stream);
                    }
                    nb::object res = nb::make_tuple(direct.result(0), arrays.result(1),
                        outputs.to_batch(2, b.batch.contact_force_bar_device(), rows, cuda_stream));
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, "y_bar"_a, nb::kw_only(), nb::arg("param_grads").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(y, q_bar, lambda_bar[, param_grads]) for a CUDA (batch, nv) cotangent y_bar.");
            m.def(
                "contact_acceleration_cuda",
                [=](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* r = direct.output(0, 0, rows);
                    cu::contact_acceleration(b.model.device, b.batch, r, cuda_stream);
                    return direct.result(0);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The contact accelerations, a CUDA (batch, force_dimension) tensor.");
            m.def(
                "contact_acceleration_jvp_cuda",
                [=](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* r = direct.output(0, 0, rows);
                    T* dr = direct.output(1, 1, rows);
                    cu::contact_acceleration_jvp(b.model.device, b.batch, r, dr, cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(r, dr) as CUDA (batch, force_dimension) tensors.");
            m.def(
                "contact_acceleration_jvp_group_cuda",
                [=](B& b, const CudaIn2<T>& dq, const CudaIn2<T>& dv, const CudaIn2<T>& da,
                    int count, std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t m = contact_dimension(b);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), da, "da");
                    nb::object r
                        = new_cuda_tensor<T>(b.robots(), m, b.model.device_id, cuda_stream);
                    nb::object dr = new_cuda_tensor<T>(rows, m, b.model.device_id, cuda_stream);
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    tangents.dv = dv.data();
                    tangents.da = da.data();
                    cu::contact_acceleration_jvp(b.model.device, b.batch, tangents,
                        cuda_tensor_data<T>(r), cuda_tensor_data<T>(dr), cuda_stream);
                    return nb::make_tuple(r, dr);
                },
                "batch"_a, "dq"_a, "dv"_a, "da"_a, "count"_a, nb::kw_only(), "stream"_a = 0,
                "Multi-tangent JVP of contact_acceleration on CUDA.");
            m.def(
                "contact_acceleration_vjp_cuda",
                [=](B& b, const CudaIn2<T>& r_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(2, cu::BatchArray::rnea_vjp_v_bar);
                    arrays.output(3, cu::BatchArray::rnea_vjp_a_bar);
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* bar = direct.input(1, r_bar, rows);
                    T* r = direct.output(0, 0, rows);
                    cu::contact_acceleration_vjp(b.model.device, b.batch, bar, r, cuda_stream);
                    return nb::make_tuple(
                        direct.result(0), arrays.result(1), arrays.result(2), arrays.result(3));
                },
                "batch"_a, "r_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(r, q_bar, v_bar, a_bar) for a CUDA (batch, force_dimension) cotangent r_bar.");

            // ---- constrained dynamics (the batch's set and state; CUDA (batch, dims) tensors) --
            m.def(
                "constrained_aba_cuda",
                [=](B& b, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    auto s = constraint_settings<T>(settings);
                    T* a = direct.output(0, 1, n);
                    T* lambda = direct.guessed(1, 2, s, lambda_guess, rows);
                    cu::constrained_aba(b.model.device, b.batch, s, a, lambda, refs, cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(a, lambda): the constrained dynamics of the uploaded q, v and tau, CUDA (batch, "
                "nv) and (batch, force_dimension) tensors; each robot's status is in "
                "Batch.download_constraint_status. lambda_guess, a CUDA (batch, force_dimension) "
                "tensor, warm-starts the recursive solver.");
            m.def(
                "constrained_aba_jvp_cuda",
                [=](B& b, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, nb::handle param_tangents,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), n, b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    auto s = constraint_settings<T>(settings);
                    T* a = direct.output(0, 1, n);
                    T* da = direct.output(2, 2, n);
                    T* lambda = direct.guessed(1, 3, s, lambda_guess, rows);
                    T* dlambda = direct.output(3, 4, rows);
                    if (params.active()) {
                        cu::constrained_aba_jvp(b.model.device, b.batch, s, params.get(), a, lambda,
                            da, dlambda, refs, cuda_stream);
                    } else {
                        cu::constrained_aba_jvp(
                            b.model.device, b.batch, s, a, lambda, da, dlambda, refs, cuda_stream);
                    }
                    return nb::make_tuple(
                        direct.result(0), direct.result(1), direct.result(2), direct.result(3));
                },
                "batch"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(a, lambda, da, dlambda) along uploaded tangents and optional param_tangents.");
            m.def(
                "constrained_aba_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& dtau, CudaOut2<T> da, CudaOut2<T> dlambda,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess,
                    const std::optional<CudaIn2<T>>& external_force_tangents,
                    nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const std::size_t tangent_rows = b.robots() * static_cast<std::size_t>(count);
                    require(count >= 1, "the tangent count must be >= 1");
                    check_group_2d(b, tangent_rows, b.nv(), dq, "dq");
                    check_group_2d(b, tangent_rows, b.nv(), dv, "dv");
                    check_group_2d(b, tangent_rows, b.nv(), dtau, "dtau");
                    check_group_2d(b, tangent_rows, b.nv(), da, "da");
                    check_group_2d(b, tangent_rows, rows, dlambda, "dlambda");
                    if (external_force_tangents) {
                        check_group_2d(b, tangent_rows,
                            static_cast<std::size_t>(b.model.bodies) * 6, *external_force_tangents,
                            "external_force_tangents");
                    }
                    CudaParameterTangents<T> params(
                        param_tangents, tangent_rows, b.bodies(), b.nv(), b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    auto s = constraint_settings<T>(settings);
                    T* a = direct.output(0, 1, b.nv());
                    T* lambda = direct.guessed(1, 2, s, lambda_guess, rows);
                    auto tangents = cu::TangentGroup<T>(count)
                                        .with_dq(dq.data())
                                        .with_dv(dv.data())
                                        .with_dtau(dtau.data())
                                        .with_external_forces(external_force_tangents
                                                ? external_force_tangents->data()
                                                : nullptr)
                                        .with_parameters(params.get());
                    cu::constrained_aba_jvp(b.model.device, b.batch, s, tangents, a, lambda,
                        da.data(), dlambda.data(), refs, cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "dtau"_a, "da"_a, "dlambda"_a, nb::kw_only(),
                "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                "external_force_tangents"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Multi-tangent constrained_aba_jvp.");
            m.def(
                "constrained_aba_vjp_cuda",
                [=](B& b, const CudaIn2<T>& a_bar, const std::optional<CudaIn2<T>>& lambda_bar,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, nb::handle param_grads,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    CudaParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), n, b.model.device_id, cuda_stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 5, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    const T* abar = direct.input(1, a_bar, n);
                    const T* lbar = lambda_bar ? direct.input(2, *lambda_bar, rows) : nullptr;
                    auto s = constraint_settings<T>(settings);
                    T* a = direct.output(0, 3, n);
                    T* lambda = direct.guessed(1, 4, s, lambda_guess, rows);
                    T* q_bar = direct.output(2, 5, n);
                    T* v_bar = direct.output(3, 6, n);
                    T* tau_bar = direct.output(4, 7, n);
                    if (pgrads.active()) {
                        cu::constrained_aba_vjp(b.model.device, b.batch, s, abar, lbar, a, lambda,
                            q_bar, v_bar, tau_bar, pgrads.get(), refs, cuda_stream);
                    } else {
                        cu::constrained_aba_vjp(b.model.device, b.batch, s, abar, lbar, a, lambda,
                            q_bar, v_bar, tau_bar, refs, cuda_stream);
                    }
                    nb::object res = nb::make_tuple(direct.result(0), direct.result(1),
                        direct.result(2), direct.result(3), direct.result(4));
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, "a_bar"_a, nb::kw_only(), "lambda_bar"_a = none, "settings"_a = none,
                "references"_a = none, "lambda_guess"_a = none,
                nb::arg("param_grads").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(a, lambda, q_bar, v_bar, tau_bar[, param_grads]) for CUDA cotangents.");
            const auto constrained_kept_entries
                = [](B& b, const articulus::ConstraintSettings<T>& s) -> std::size_t {
                return s.solver == articulus::ConstraintSolver::Direct
                    ? cu::detail::direct_factor_layout(b.model.device, b.batch).entries()
                    : cu::detail::aba_factor_layout(b.batch).entries() + b.robots();
            };
            // Private (articulus.torch): constrained_aba_cuda (recursive or direct) also writing
            // its kept factors and a into a caller-owned device array, and
            // constrained_aba_vjp_cuda's cotangents from it.
            m.def(
                "_constrained_aba_keep_factors_cuda",
                [=](B& b, std::uintptr_t kept, std::size_t entries,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    auto s = constraint_settings<T>(settings);
                    require(constrained_kept_entries(b, s) == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    T* a = direct.output(0, 1, n);
                    T* lambda = direct.guessed(1, 2, s, lambda_guess, rows);
                    cu::detail::constrained_aba_keep_factors(b.model.device, b.batch, s, a, lambda,
                        refs, reinterpret_cast<T*>(kept), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "settings"_a = none,
                "references"_a = none, "lambda_guess"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_constrained_aba_vjp_from_factors_cuda",
                [=](B& b, std::uintptr_t kept, std::size_t entries, const CudaIn2<T>& lambda,
                    const CudaIn2<T>& a_bar, const std::optional<CudaIn2<T>>& lambda_bar,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    auto s = constraint_settings<T>(settings);
                    require(constrained_kept_entries(b, s) == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    const T* abar = direct.input(1, a_bar, n);
                    const T* lbar = lambda_bar ? direct.input(2, *lambda_bar, rows) : nullptr;
                    const T* lam = direct.input(3, lambda, rows);
                    T* q_bar = direct.output(0, 5, n);
                    T* v_bar = direct.output(1, 6, n);
                    T* tau_bar = direct.output(2, 7, n);
                    cu::detail::constrained_aba_vjp_from_factors(b.model.device, b.batch, s, abar,
                        lbar, lam, q_bar, v_bar, tau_bar, refs, reinterpret_cast<const T*>(kept),
                        cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                },
                "batch"_a, "kept"_a, "entries"_a, "lambda"_a, "a_bar"_a, nb::kw_only(),
                "lambda_bar"_a = none, "settings"_a = none, "references"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            // Private (articulus.torch): impulse_dynamics_cuda (recursive or direct) also keeping
            // its factors and velocity jump, and impulse_dynamics_vjp_cuda from it.
            m.def(
                "_impulse_dynamics_keep_factors_cuda",
                [=](B& b, std::uintptr_t kept, std::size_t entries, T restitution,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& impulse_guess, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    auto s = constraint_settings<T>(settings);
                    require(constrained_kept_entries(b, s) == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* v_plus = direct.output(0, 1, n);
                    T* impulse = direct.guessed(1, 2, s, impulse_guess, rows);
                    cu::detail::impulse_dynamics_keep_factors(b.model.device, b.batch, restitution,
                        s, v_plus, impulse, reinterpret_cast<T*>(kept), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "restitution"_a = T(0),
                "settings"_a = none, "impulse_guess"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_impulse_dynamics_vjp_from_factors_cuda",
                [=](B& b, std::uintptr_t kept, std::size_t entries, const CudaIn2<T>& impulse,
                    const CudaIn2<T>& v_plus_bar, const std::optional<CudaIn2<T>>& impulse_bar,
                    T restitution, const PyConstraintSettings* settings, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    auto s = constraint_settings<T>(settings);
                    require(constrained_kept_entries(b, s) == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* vbar = direct.input(1, v_plus_bar, n);
                    const T* ibar = impulse_bar ? direct.input(2, *impulse_bar, rows) : nullptr;
                    const T* imp = direct.input(3, impulse, rows);
                    T* q_bar = direct.output(0, 5, n);
                    T* v_bar = direct.output(1, 6, n);
                    cu::detail::impulse_dynamics_vjp_from_factors(b.model.device, b.batch,
                        restitution, s, vbar, ibar, imp, q_bar, v_bar,
                        reinterpret_cast<const T*>(kept), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "kept"_a, "entries"_a, "impulse"_a, "v_plus_bar"_a, nb::kw_only(),
                "impulse_bar"_a = none, "restitution"_a = T(0), "settings"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            // ---- semi-implicit Euler steps (cu::step, cu::constrained_step) ------------------
            m.def(
                "step_cuda",
                [=](B& b, T dt, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* q_next = direct.output(0, 0, b.nq());
                    T* v_next = direct.output(1, 1, b.nv());
                    cu::step(b.model.device, b.batch, dt, q_next, v_next, cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q_next, v_next), CUDA (batch, nq) and (batch, nv) tensors: one semi-implicit "
                "Euler "
                "step of aba (with the forces of the batch's contact set) from the uploaded q, v "
                "and tau.");
            m.def(
                "step_jvp_cuda",
                [=](B& b, T dt, nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* q_next = direct.output(0, 0, b.nq());
                    T* v_next = direct.output(1, 1, b.nv());
                    T* dq_next = direct.output(2, 2, b.nv());
                    T* dv_next = direct.output(3, 3, b.nv());
                    if (params.active()) {
                        cu::step_jvp(b.model.device, b.batch, dt, params.get(), q_next, v_next,
                            dq_next, dv_next, cuda_stream);
                    } else {
                        cu::step_jvp(b.model.device, b.batch, dt, q_next, v_next, dq_next, dv_next,
                            cuda_stream);
                    }
                    return nb::make_tuple(
                        direct.result(0), direct.result(1), direct.result(2), direct.result(3));
                },
                "batch"_a, "dt"_a, nb::kw_only(), nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_next, v_next, dq_next, dv_next) along uploaded tangents and optional "
                "param_tangents.");
            m.def(
                "step_jvp_group_cuda",
                [=](B& b, T dt, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& dtau, CudaOut2<T> dq_next, CudaOut2<T> dv_next,
                    const std::optional<CudaIn2<T>>& external_force_tangents,
                    const std::optional<CudaIn2<T>>& contact_force_tangents,
                    nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), dtau, "dtau");
                    check_group_2d(b, rows, b.nv(), dq_next, "dq_next");
                    check_group_2d(b, rows, b.nv(), dv_next, "dv_next");
                    if (external_force_tangents) {
                        check_group_2d(b, rows, static_cast<std::size_t>(b.model.bodies) * 6,
                            *external_force_tangents, "external_force_tangents");
                    }
                    if (contact_force_tangents) {
                        require(b.batch.has_contacts(),
                            "contact_force_tangents requires contacts attached to the batch");
                        check_group_2d(b, rows,
                            static_cast<std::size_t>(b.batch.contact_force_dimension()),
                            *contact_force_tangents, "contact_force_tangents");
                    }
                    CudaParameterTangents<T> params(
                        param_tangents, rows, b.bodies(), b.nv(), b.model.device_id);
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* q_next = direct.output(0, 0, b.nq());
                    T* v_next = direct.output(1, 1, b.nv());
                    auto group
                        = articulus::TangentGroup<T>(count)
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_dtau(dtau.data())
                              .with_external_forces(external_force_tangents
                                      ? external_force_tangents->data()
                                      : nullptr)
                              .with_contact_forces(
                                  contact_force_tangents ? contact_force_tangents->data() : nullptr)
                              .with_parameters(params.get());
                    cu::step_jvp(b.model.device, b.batch, dt, group, q_next, v_next, dq_next.data(),
                        dv_next.data(), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "dt"_a, "count"_a, "dq"_a, "dv"_a, "dtau"_a, "dq_next"_a, "dv_next"_a,
                nb::kw_only(), "external_force_tangents"_a = none,
                "contact_force_tangents"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Multi-tangent step JVP: returns (q_next, v_next) and writes dq_next, dv_next "
                "(batch * count, nv) in place.");
            m.def(
                "step_vjp_cuda",
                [=](B& b, T dt, const CudaIn2<T>& v_next,
                    const std::optional<CudaIn2<T>>& q_next_bar,
                    const std::optional<CudaIn2<T>>& v_next_bar, nb::handle param_grads,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* next = direct.input(0, v_next, b.nv());
                    const T* pq = direct.optional_input(1, q_next_bar, b.nv());
                    const T* pv = direct.optional_input(2, v_next_bar, b.nv());
                    T* q_bar = direct.output(0, 3, b.nv());
                    T* v_bar = direct.output(1, 4, b.nv());
                    T* tau_bar = direct.output(2, 5, b.nv());
                    if (pgrads.active()) {
                        cu::step_vjp(b.model.device, b.batch, dt, next, pq, pv, q_bar, v_bar,
                            tau_bar, pgrads.get(), cuda_stream);
                    } else {
                        cu::step_vjp(b.model.device, b.batch, dt, next, pq, pv, q_bar, v_bar,
                            tau_bar, cuda_stream);
                    }
                    nb::object res
                        = nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, "dt"_a, "v_next"_a, nb::kw_only(), "q_next_bar"_a = none,
                "v_next_bar"_a = none, nb::arg("param_grads").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar, tau_bar[, param_grads]) for the CUDA cotangents of q_next and "
                "v_next.");
            // Private (articulus.torch): step_cuda also writing its ABA's factorization and a into
            // a caller-owned device array (as _aba_keep_factors_cuda), and step_vjp_cuda from it.
            m.def(
                "_step_keep_factors_cuda",
                [=](B& b, T dt, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    require(cu::detail::aba_factor_layout(b.batch).entries() == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* q_next = direct.output(0, 0, b.nq());
                    T* v_next = direct.output(1, 1, b.nv());
                    cu::detail::step_keep_factors(b.model.device, b.batch, dt, q_next, v_next,
                        reinterpret_cast<T*>(kept), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "dt"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_step_vjp_from_factors_cuda",
                [=](B& b, T dt, const CudaIn2<T>& v_next,
                    const std::optional<CudaIn2<T>>& q_next_bar,
                    const std::optional<CudaIn2<T>>& v_next_bar, std::uintptr_t kept,
                    std::size_t entries, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    require(cu::detail::aba_factor_layout(b.batch).entries() == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* next = direct.input(0, v_next, b.nv());
                    const T* pq = direct.optional_input(1, q_next_bar, b.nv());
                    const T* pv = direct.optional_input(2, v_next_bar, b.nv());
                    T* q_bar = direct.output(0, 3, b.nv());
                    T* v_bar = direct.output(1, 4, b.nv());
                    T* tau_bar = direct.output(2, 5, b.nv());
                    cu::detail::step_vjp_from_factors(b.model.device, b.batch, dt, next, pq, pv,
                        q_bar, v_bar, tau_bar, reinterpret_cast<const T*>(kept), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                },
                "batch"_a, "dt"_a, "v_next"_a, nb::kw_only(), "q_next_bar"_a = none,
                "v_next_bar"_a = none, "kept"_a, "entries"_a, "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            // ---- configuration: integrate, difference, interpolate and their derivatives ----
            // CUDA (batch, nq) configurations and (batch, nv) tangents, transposed on the device
            // through the scratch slots; tangents of a configuration in the tangent layout of v.
            const auto integrate_impl = [=](B& b, const CudaIn2<T>& q, const CudaIn2<T>& v, T dt,
                                            std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* pq = direct.input(0, q, b.nq());
                const T* pv = direct.input(1, v, b.nv());
                T* next = direct.output(0, 2, b.nq());
                cu::integrate(b.model.device, b.batch, pq, pv, dt, next, cuda_stream);
                return direct.result(0);
            };
            m.def("integrate_cuda", integrate_impl, "batch"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "q integrated along v for a time dt, a CUDA (batch, nq) tensor.");
            m.def(
                "integrate_cuda",
                [=](DM& model, const CudaIn2<T>& q, const CudaIn2<T>& v, T dt,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return integrate_impl(b, q, v, dt, stream, out);
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "q integrated along v for a time dt, a CUDA (batch, nq) tensor. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto integrate_jvp_impl = [=](B& b, const CudaIn2<T>& q, const CudaIn2<T>& v,
                                                T dt, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                                                std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* pq = direct.input(0, q, b.nq());
                const T* pv = direct.input(1, v, b.nv());
                const T* pdq = direct.input(2, dq, b.nv());
                const T* pdv = direct.input(3, dv, b.nv());
                T* next = direct.output(0, 4, b.nq());
                T* dnext = direct.output(1, 5, b.nv());
                cu::integrate_jvp(
                    b.model.device, b.batch, pq, pv, dt, pdq, pdv, next, dnext, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1));
            };
            m.def("integrate_jvp_cuda", integrate_jvp_impl, "batch"_a, "q"_a, "v"_a, "dt"_a, "dq"_a,
                "dv"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_next, dq_next), CUDA (batch, nq) and (batch, nv) tensors: integrate and its "
                "tangent along (dq, dv).");
            m.def(
                "integrate_jvp_cuda",
                [=](DM& model, const CudaIn2<T>& q, const CudaIn2<T>& v, T dt, const CudaIn2<T>& dq,
                    const CudaIn2<T>& dv, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return integrate_jvp_impl(b, q, v, dt, dq, dv, stream, out);
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, "dq"_a, "dv"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q_next, dq_next), CUDA (batch, nq) and (batch, nv) tensors: integrate and its "
                "tangent along (dq, dv). "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto integrate_vjp_impl = [=](B& b, const CudaIn2<T>& q, const CudaIn2<T>& v,
                                                T dt, const CudaIn2<T>& q_next_bar,
                                                std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* pq = direct.input(0, q, b.nq());
                const T* pv = direct.input(1, v, b.nv());
                const T* bar = direct.input(2, q_next_bar, b.nv());
                T* q_bar = direct.output(0, 3, b.nv());
                T* v_bar = direct.output(1, 4, b.nv());
                cu::integrate_vjp(
                    b.model.device, b.batch, pq, pv, dt, bar, q_bar, v_bar, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1));
            };
            m.def("integrate_vjp_cuda", integrate_vjp_impl, "batch"_a, "q"_a, "v"_a, "dt"_a,
                "q_next_bar"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar), CUDA (batch, nv) tensors, for the cotangent q_next_bar of "
                "integrate.");
            m.def(
                "integrate_vjp_cuda",
                [=](DM& model, const CudaIn2<T>& q, const CudaIn2<T>& v, T dt,
                    const CudaIn2<T>& q_next_bar, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return integrate_vjp_impl(b, q, v, dt, q_next_bar, stream, out);
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, "q_next_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar), CUDA (batch, nv) tensors, for the cotangent q_next_bar of "
                "integrate. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto integrate_derivatives_impl = [=](B& b, const CudaIn2<T>& q,
                                                        const CudaIn2<T>& v, T dt,
                                                        std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const std::size_t dims = b.nv() * b.nv();
                const T* pq = direct.input(0, q, b.nq());
                const T* pv = direct.input(1, v, b.nv());
                T* dq = direct.output(0, 2, dims);
                T* dv = direct.output(1, 3, dims);
                cu::integrate_derivatives(b.model.device, b.batch, pq, pv, dt, dq, dv, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1));
            };
            m.def("integrate_derivatives_cuda", integrate_derivatives_impl, "batch"_a, "q"_a, "v"_a,
                "dt"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dq_next/dq, dq_next/dv), each a CUDA (batch, nv * nv) tensor, row-major per "
                "robot.");
            m.def(
                "integrate_derivatives_cuda",
                [=](DM& model, const CudaIn2<T>& q, const CudaIn2<T>& v, T dt,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return integrate_derivatives_impl(b, q, v, dt, stream, out);
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dq_next/dq, dq_next/dv), each a CUDA (batch, nv * nv) tensor, row-major per "
                "robot. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto difference_impl = [=](B& b, const CudaIn2<T>& q0, const CudaIn2<T>& q1,
                                             std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                T* v = direct.output(0, 2, b.nv());
                cu::difference(b.model.device, b.batch, p0, p1, v, cuda_stream);
                return direct.result(0);
            };
            m.def("difference_cuda", difference_impl, "batch"_a, "q0"_a, "q1"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The tangents v with integrate(q0, v, 1) = q1, a CUDA (batch, nv) tensor.");
            m.def(
                "difference_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return difference_impl(b, q0, q1, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The tangents v with integrate(q0, v, 1) = q1, a CUDA (batch, nv) tensor. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto difference_jvp_impl = [=](B& b, const CudaIn2<T>& q0, const CudaIn2<T>& q1,
                                                 const CudaIn2<T>& dq0, const CudaIn2<T>& dq1,
                                                 std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                const T* pd0 = direct.input(2, dq0, b.nv());
                const T* pd1 = direct.input(3, dq1, b.nv());
                T* v = direct.output(0, 4, b.nv());
                T* dv = direct.output(1, 5, b.nv());
                cu::difference_jvp(b.model.device, b.batch, p0, p1, pd0, pd1, v, dv, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1));
            };
            m.def("difference_jvp_cuda", difference_jvp_impl, "batch"_a, "q0"_a, "q1"_a, "dq0"_a,
                "dq1"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(v, dv), CUDA (batch, nv) tensors: difference and its tangent along (dq0, dq1).");
            m.def(
                "difference_jvp_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, const CudaIn2<T>& dq0,
                    const CudaIn2<T>& dq1, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return difference_jvp_impl(b, q0, q1, dq0, dq1, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, "dq0"_a, "dq1"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(v, dv), CUDA (batch, nv) tensors: difference and its tangent along (dq0, dq1). "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto difference_vjp_impl = [=](B& b, const CudaIn2<T>& q0, const CudaIn2<T>& q1,
                                                 const CudaIn2<T>& v_bar, std::uintptr_t stream,
                                                 nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                const T* bar = direct.input(2, v_bar, b.nv());
                T* q0_bar = direct.output(0, 3, b.nv());
                T* q1_bar = direct.output(1, 4, b.nv());
                cu::difference_vjp(
                    b.model.device, b.batch, p0, p1, bar, q0_bar, q1_bar, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1));
            };
            m.def("difference_vjp_cuda", difference_vjp_impl, "batch"_a, "q0"_a, "q1"_a, "v_bar"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q0_bar, q1_bar), CUDA (batch, nv) tensors, for the cotangent v_bar of "
                "difference.");
            m.def(
                "difference_vjp_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, const CudaIn2<T>& v_bar,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return difference_vjp_impl(b, q0, q1, v_bar, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, "v_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q0_bar, q1_bar), CUDA (batch, nv) tensors, for the cotangent v_bar of "
                "difference. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto difference_derivatives_impl = [=](B& b, const CudaIn2<T>& q0,
                                                         const CudaIn2<T>& q1,
                                                         std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const std::size_t dims = b.nv() * b.nv();
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                T* d0 = direct.output(0, 2, dims);
                T* d1 = direct.output(1, 3, dims);
                cu::difference_derivatives(b.model.device, b.batch, p0, p1, d0, d1, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1));
            };
            m.def("difference_derivatives_cuda", difference_derivatives_impl, "batch"_a, "q0"_a,
                "q1"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dv/dq0, dv/dq1), each a CUDA (batch, nv * nv) tensor, row-major per robot.");
            m.def(
                "difference_derivatives_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return difference_derivatives_impl(b, q0, q1, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dv/dq0, dv/dq1), each a CUDA (batch, nv * nv) tensor, row-major per robot. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto interpolate_impl = [=](B& b, const CudaIn2<T>& q0, const CudaIn2<T>& q1,
                                              T alpha, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                T* q = direct.output(0, 2, b.nq());
                cu::interpolate(b.model.device, b.batch, p0, p1, alpha, q, cuda_stream);
                return direct.result(0);
            };
            m.def("interpolate_cuda", interpolate_impl, "batch"_a, "q0"_a, "q1"_a, "alpha"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The configurations a fraction alpha of the way from q0 to q1, a CUDA (batch, nq) "
                "tensor.");
            m.def(
                "interpolate_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, T alpha,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return interpolate_impl(b, q0, q1, alpha, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The configurations a fraction alpha of the way from q0 to q1, a CUDA (batch, nq) "
                "tensor. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto interpolate_jvp_impl = [=](B& b, const CudaIn2<T>& q0, const CudaIn2<T>& q1,
                                                  T alpha, const CudaIn2<T>& dq0,
                                                  const CudaIn2<T>& dq1, T dalpha,
                                                  std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                const T* pd0 = direct.input(2, dq0, b.nv());
                const T* pd1 = direct.input(3, dq1, b.nv());
                T* q = direct.output(0, 4, b.nq());
                T* dq = direct.output(1, 5, b.nv());
                cu::interpolate_jvp(
                    b.model.device, b.batch, p0, p1, alpha, pd0, pd1, dalpha, q, dq, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1));
            };
            m.def("interpolate_jvp_cuda", interpolate_jvp_impl, "batch"_a, "q0"_a, "q1"_a,
                "alpha"_a, "dq0"_a, "dq1"_a, "dalpha"_a = T(0), nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q, dq), CUDA (batch, nq) and (batch, nv) tensors: interpolate and its tangent "
                "along (dq0, dq1, dalpha).");
            m.def(
                "interpolate_jvp_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, T alpha,
                    const CudaIn2<T>& dq0, const CudaIn2<T>& dq1, T dalpha, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return interpolate_jvp_impl(b, q0, q1, alpha, dq0, dq1, dalpha, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a, "dq0"_a, "dq1"_a, "dalpha"_a = T(0),
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q, dq), CUDA (batch, nq) and (batch, nv) tensors: interpolate and its tangent "
                "along (dq0, dq1, dalpha). "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto interpolate_vjp_impl = [=](B& b, const CudaIn2<T>& q0, const CudaIn2<T>& q1,
                                                  T alpha, const CudaIn2<T>& q_bar,
                                                  std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                const T* bar = direct.input(2, q_bar, b.nv());
                T* q0_bar = direct.output(0, 3, b.nv());
                T* q1_bar = direct.output(1, 4, b.nv());
                nb::object alpha_bar = outputs.tensor(2, 1);
                cu::interpolate_vjp(b.model.device, b.batch, p0, p1, alpha, bar, q0_bar, q1_bar,
                    cuda_tensor_data<T>(alpha_bar), cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1), alpha_bar);
            };
            m.def("interpolate_vjp_cuda", interpolate_vjp_impl, "batch"_a, "q0"_a, "q1"_a,
                "alpha"_a, "q_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q0_bar, q1_bar, alpha_bar) for the cotangent q_bar of interpolate: CUDA (batch, "
                "nv) tensors and a (batch, 1) one, each robot's cotangent of the shared alpha.");
            m.def(
                "interpolate_vjp_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, T alpha,
                    const CudaIn2<T>& q_bar, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return interpolate_vjp_impl(b, q0, q1, alpha, q_bar, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a, "q_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q0_bar, q1_bar, alpha_bar) for the cotangent q_bar of interpolate: CUDA (batch, "
                "nv) tensors and a (batch, 1) one, each robot's cotangent of the shared alpha. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto interpolate_derivatives_impl = [=](B& b, const CudaIn2<T>& q0,
                                                          const CudaIn2<T>& q1, T alpha,
                                                          std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                DirectArrays<T> direct(b, outputs, cuda_stream);
                const std::size_t dims = b.nv() * b.nv();
                const T* p0 = direct.input(0, q0, b.nq());
                const T* p1 = direct.input(1, q1, b.nq());
                T* d0 = direct.output(0, 2, dims);
                T* d1 = direct.output(1, 3, dims);
                T* dalpha = direct.output(2, 4, b.nv());
                cu::interpolate_derivatives(
                    b.model.device, b.batch, p0, p1, alpha, d0, d1, dalpha, cuda_stream);
                return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
            };
            m.def("interpolate_derivatives_cuda", interpolate_derivatives_impl, "batch"_a, "q0"_a,
                "q1"_a, "alpha"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dq/dq0, dq/dq1, dq/dalpha): CUDA (batch, nv * nv) tensors, row-major per robot, "
                "and a (batch, nv) one.");
            m.def(
                "interpolate_derivatives_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, T alpha,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return interpolate_derivatives_impl(b, q0, q1, alpha, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dq/dq0, dq/dq1, dq/dalpha): CUDA (batch, nv * nv) tensors, row-major per robot, "
                "and a (batch, nv) one. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto distance_impl = [=](B& b, const CudaIn2<T>& q0, const CudaIn2<T>& q1,
                                           std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const T* p0 = [&] {
                    require(q0.shape(0) == b.robots() && q0.shape(1) == b.nq(),
                        "q0 must have shape (batch, nq)");
                    require(q0.device_id() == b.model.device_id,
                        "q0 must be on CUDA device " + std::to_string(b.model.device_id));
                    return q0.data();
                }();
                const T* p1 = [&] {
                    require(q1.shape(0) == b.robots() && q1.shape(1) == b.nq(),
                        "q1 must have shape (batch, nq)");
                    require(q1.device_id() == b.model.device_id,
                        "q1 must be on CUDA device " + std::to_string(b.model.device_id));
                    return q1.data();
                }();
                nb::object result;
                if (out.is_none()) {
                    result = new_cuda_tensor_1d<T>(b.robots(), b.model.device_id, cuda_stream);
                } else {
                    check_cuda_tensor<T>(out, "out", b.robots(), 1, b.model.device_id);
                    result = nb::borrow(out);
                }
                cu::distance(
                    b.model.device, b.batch, p0, p1, cuda_tensor_data<T>(result), cuda_stream);
                return result;
            };
            m.def("distance_cuda", distance_impl, "batch"_a, "q0"_a, "q1"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Geodesic distance between q0 and q1 for every robot, a CUDA (batch,) tensor.");
            m.def(
                "distance_cuda",
                [=](DM& model, const CudaIn2<T>& q0, const CudaIn2<T>& q1, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q0.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return distance_impl(b, q0, q1, stream, out);
                },
                "model"_a, "q0"_a, "q1"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Geodesic distance between q0 and q1 for every robot, a CUDA (batch,) tensor. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            const auto zero_impl = [=](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, cuda_stream);
                nb::object result = outputs.tensor(0, b.nq());
                cu::zero(b.model.device, b.batch, cuda_tensor_data<T>(result), cuda_stream);
                return result;
            };
            m.def("zero_cuda", zero_impl, "batch"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "All-zero configurations for the batch, a CUDA (batch, nq) tensor.");
            m.def(
                "zero_cuda",
                [=](DM& model, std::size_t batch_size, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, batch_size);
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return zero_impl(b, stream, out);
                },
                "model"_a, "batch_size"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "All-zero configurations for `batch_size` robots, a CUDA (batch, nq) tensor.");
            const auto neutral_impl = [=](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, cuda_stream);
                nb::object result = outputs.tensor(0, b.nq());
                cu::neutral(b.model.device, b.batch, cuda_tensor_data<T>(result), cuda_stream);
                return result;
            };
            m.def("neutral_cuda", neutral_impl, "batch"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Neutral (identity) configurations for the batch, a CUDA (batch, nq) tensor.");
            m.def(
                "neutral_cuda",
                [=](DM& model, std::size_t batch_size, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, batch_size);
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return neutral_impl(b, stream, out);
                },
                "model"_a, "batch_size"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Neutral (identity) configurations for `batch_size` robots, a CUDA (batch, nq) "
                "tensor.");
            const auto random_configuration_impl
                = [=](B& b, std::optional<std::uint64_t> seed, T unbounded_range,
                      std::uintptr_t stream, nb::handle out) {
                      const cudaStream_t cuda_stream = to_stream(stream);
                      const DeviceGuard device_guard(b.model.device_id);
                      const auto lock = b.lock_call();
                      const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, cuda_stream);
                      nb::object result = outputs.tensor(0, b.nq());
                      const std::uint64_t resolved_seed = seed ? *seed : std::random_device { }();
                      cu::random_configuration(b.model.device, b.batch, resolved_seed,
                          cuda_tensor_data<T>(result), unbounded_range, cuda_stream);
                      return result;
                  };
            m.def("random_configuration_cuda", random_configuration_impl, "batch"_a, nb::kw_only(),
                "seed"_a = none, "unbounded_range"_a = T(1), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Random valid configurations for the batch, a CUDA (batch, nq) tensor.");
            m.def(
                "random_configuration_cuda",
                [=](DM& model, std::size_t batch_size, std::optional<std::uint64_t> seed,
                    T unbounded_range, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, batch_size);
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return random_configuration_impl(b, seed, unbounded_range, stream, out);
                },
                "model"_a, "batch_size"_a, nb::kw_only(), "seed"_a = none,
                "unbounded_range"_a = T(1), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Random valid configurations for `batch_size` robots, a CUDA (batch, nq) tensor.");
            const auto is_configuration_valid_impl = [=](B& b, const CudaIn2<T>& q,
                                                         std::optional<T> tolerance,
                                                         std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const T* pq = [&] {
                    require(q.shape(0) == b.robots() && q.shape(1) == b.nq(),
                        "q must have shape (batch, nq)");
                    require(q.device_id() == b.model.device_id,
                        "q must be on CUDA device " + std::to_string(b.model.device_id));
                    return q.data();
                }();
                nb::object result;
                if (out.is_none()) {
                    result = new_cuda_tensor_1d<std::uint8_t>(
                        b.robots(), b.model.device_id, cuda_stream);
                } else {
                    check_cuda_tensor<std::uint8_t>(out, "out", b.robots(), 1, b.model.device_id);
                    result = nb::borrow(out);
                }
                const T tol
                    = tolerance ? *tolerance : T(10) * articulus::math::constants<T>::sqrt_epsilon;
                cu::is_configuration_valid(b.model.device, b.batch, pq, tol,
                    cuda_tensor_data<std::uint8_t>(result), cuda_stream);
                return result;
            };
            m.def("is_configuration_valid_cuda", is_configuration_valid_impl, "batch"_a, "q"_a,
                nb::kw_only(), "tolerance"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Whether each robot configuration is valid, a CUDA (batch,) bool tensor.");
            m.def(
                "is_configuration_valid_cuda",
                [=](DM& model, const CudaIn2<T>& q, std::optional<T> tolerance,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, q.shape(0));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return is_configuration_valid_impl(b, q, tolerance, stream, out);
                },
                "model"_a, "q"_a, nb::kw_only(), "tolerance"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Whether each robot configuration is valid, a CUDA (batch,) bool tensor. "
                "Given a DeviceModel: computed in a batch it keeps per batch size.");
            m.def(
                "constrained_step_cuda",
                [=](B& b, T dt, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    auto s = constraint_settings<T>(settings);
                    T* q_next = direct.output(0, 1, b.nq());
                    T* v_next = direct.output(1, 2, b.nv());
                    T* lambda = direct.guessed(2, 3, s, lambda_guess, rows);
                    cu::constrained_step(
                        b.model.device, b.batch, s, dt, q_next, v_next, lambda, refs, cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_next, v_next, lambda): one semi-implicit Euler step of constrained_aba from "
                "the "
                "uploaded q, v and tau (add external forces to tau first: J_e^T f_e from "
                "contact_jacobian_transpose_matvec_cuda on a batch holding their set).");
            m.def(
                "constrained_step_jvp_cuda",
                [=](B& b, T dt, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, nb::handle param_tangents,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 6, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    auto s = constraint_settings<T>(settings);
                    T* q_next = direct.output(0, 1, b.nq());
                    T* v_next = direct.output(1, 2, b.nv());
                    T* lambda = direct.guessed(2, 3, s, lambda_guess, rows);
                    T* dq_next = direct.output(3, 4, b.nv());
                    T* dv_next = direct.output(4, 5, b.nv());
                    T* dlambda = direct.output(5, 6, rows);
                    if (params.active()) {
                        cu::constrained_step_jvp(b.model.device, b.batch, s, dt, params.get(),
                            q_next, v_next, lambda, dq_next, dv_next, dlambda, refs, cuda_stream);
                    } else {
                        cu::constrained_step_jvp(b.model.device, b.batch, s, dt, q_next, v_next,
                            lambda, dq_next, dv_next, dlambda, refs, cuda_stream);
                    }
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2),
                        direct.result(3), direct.result(4), direct.result(5));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_next, v_next, lambda, dq_next, dv_next, dlambda) along uploaded tangents and "
                "optional param_tangents.");
            m.def(
                "constrained_step_jvp_group_cuda",
                [=](B& b, T dt, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& dtau, CudaOut2<T> da, CudaOut2<T> dq_next,
                    CudaOut2<T> dv_next, CudaOut2<T> dlambda, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess,
                    const std::optional<CudaIn2<T>>& external_force_tangents,
                    nb::handle param_tangents, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const std::size_t tangent_rows = b.robots() * static_cast<std::size_t>(count);
                    require(count >= 1, "the tangent count must be >= 1");
                    const auto check = [&](const auto& array, std::size_t dims, const char* name) {
                        require(array.shape(0) == tangent_rows && array.shape(1) == dims,
                            std::string(name) + " must have shape (batch * count, dims)");
                    };
                    check(dq, b.nv(), "dq");
                    check(dv, b.nv(), "dv");
                    check(dtau, b.nv(), "dtau");
                    check(da, b.nv(), "da");
                    check(dq_next, b.nv(), "dq_next");
                    check(dv_next, b.nv(), "dv_next");
                    check(dlambda, rows, "dlambda");
                    if (external_force_tangents) {
                        check(*external_force_tangents,
                            static_cast<std::size_t>(b.model.bodies) * 6,
                            "external_force_tangents");
                    }
                    CudaParameterTangents<T> params(
                        param_tangents, tangent_rows, b.bodies(), b.nv(), b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    auto s = constraint_settings<T>(settings);
                    T* q_next = direct.output(0, 1, b.nq());
                    T* v_next = direct.output(1, 2, b.nv());
                    T* lambda = direct.guessed(2, 3, s, lambda_guess, rows);
                    auto tangents = cu::TangentGroup<T>(count)
                                        .with_dq(dq.data())
                                        .with_dv(dv.data())
                                        .with_dtau(dtau.data())
                                        .with_external_forces(external_force_tangents
                                                ? external_force_tangents->data()
                                                : nullptr)
                                        .with_parameters(params.get());
                    cu::constrained_step_jvp(b.model.device, b.batch, s, dt, tangents, q_next,
                        v_next, lambda, da.data(), dq_next.data(), dv_next.data(), dlambda.data(),
                        refs, cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                },
                "batch"_a, "dt"_a, "count"_a, "dq"_a, "dv"_a, "dtau"_a, "da"_a, "dq_next"_a,
                "dv_next"_a, "dlambda"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, "external_force_tangents"_a = none,
                nb::arg("param_tangents").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(), "Multi-tangent constrained_step_jvp.");
            m.def(
                "constrained_step_vjp_cuda",
                [=](B& b, T dt, const CudaIn2<T>& v_next,
                    const std::optional<CudaIn2<T>>& q_next_bar,
                    const std::optional<CudaIn2<T>>& v_next_bar,
                    const std::optional<CudaIn2<T>>& lambda_bar,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, nb::handle param_grads,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    const T* next = direct.input(1, v_next, b.nv());
                    const T* pq = direct.optional_input(2, q_next_bar, b.nv());
                    const T* pv = direct.optional_input(3, v_next_bar, b.nv());
                    const T* pl = direct.optional_input(4, lambda_bar, rows);
                    auto s = constraint_settings<T>(settings);
                    T* lambda = direct.guessed(0, 5, s, lambda_guess, rows);
                    T* q_bar = direct.output(1, 6, b.nv());
                    T* v_bar = direct.output(2, 7, b.nv());
                    T* tau_bar = direct.output(3, 8, b.nv());
                    if (pgrads.active()) {
                        cu::constrained_step_vjp(b.model.device, b.batch, s, dt, next, pq, pv, pl,
                            lambda, q_bar, v_bar, tau_bar, pgrads.get(), refs, cuda_stream);
                    } else {
                        cu::constrained_step_vjp(b.model.device, b.batch, s, dt, next, pq, pv, pl,
                            lambda, q_bar, v_bar, tau_bar, refs, cuda_stream);
                    }
                    nb::object res = nb::make_tuple(
                        direct.result(0), direct.result(1), direct.result(2), direct.result(3));
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, "dt"_a, "v_next"_a, nb::kw_only(), "q_next_bar"_a = none,
                "v_next_bar"_a = none, "lambda_bar"_a = none, "settings"_a = none,
                "references"_a = none, "lambda_guess"_a = none,
                nb::arg("param_grads").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(lambda, q_bar, v_bar, tau_bar[, param_grads]) for CUDA cotangents.");
            // Private (articulus.torch): constrained_step_cuda (recursive or direct) also keeping
            // its dynamics' factors and a in a caller-owned device array, and
            // constrained_step_vjp_cuda from it.
            m.def(
                "_constrained_step_keep_factors_cuda",
                [=](B& b, std::uintptr_t kept, std::size_t entries, T dt,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    auto s = constraint_settings<T>(settings);
                    require(constrained_kept_entries(b, s) == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    T* q_next = direct.output(0, 1, b.nq());
                    T* v_next = direct.output(1, 2, b.nv());
                    T* lambda = direct.guessed(2, 3, s, lambda_guess, rows);
                    cu::detail::constrained_step_keep_factors(b.model.device, b.batch, s, dt,
                        q_next, v_next, lambda, refs, reinterpret_cast<T*>(kept), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                },
                "batch"_a, "kept"_a, "entries"_a, "dt"_a, nb::kw_only(), "settings"_a = none,
                "references"_a = none, "lambda_guess"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_constrained_step_vjp_from_factors_cuda",
                [=](B& b, std::uintptr_t kept, std::size_t entries, T dt, const CudaIn2<T>& v_next,
                    const CudaIn2<T>& lambda, const std::optional<CudaIn2<T>>& q_next_bar,
                    const std::optional<CudaIn2<T>>& v_next_bar,
                    const std::optional<CudaIn2<T>>& lambda_bar,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    auto s = constraint_settings<T>(settings);
                    require(constrained_kept_entries(b, s) == entries,
                        "kept factors: wrong size for this batch");
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    const T* next = direct.input(1, v_next, b.nv());
                    const T* pq = direct.optional_input(2, q_next_bar, b.nv());
                    const T* pv = direct.optional_input(3, v_next_bar, b.nv());
                    const T* pl = direct.optional_input(4, lambda_bar, rows);
                    const T* lam = direct.input(5, lambda, rows);
                    T* q_bar = direct.output(0, 6, b.nv());
                    T* v_bar = direct.output(1, 7, b.nv());
                    T* tau_bar = direct.output(2, 8, b.nv());
                    cu::detail::constrained_step_vjp_from_factors(b.model.device, b.batch, s, dt,
                        next, pq, pv, pl, lam, q_bar, v_bar, tau_bar, refs,
                        reinterpret_cast<const T*>(kept), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                },
                "batch"_a, "kept"_a, "entries"_a, "dt"_a, "v_next"_a, "lambda"_a, nb::kw_only(),
                "q_next_bar"_a = none, "v_next_bar"_a = none, "lambda_bar"_a = none,
                "settings"_a = none, "references"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "constrained_aba_derivatives_cuda",
                [=](B& b, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 8, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    T* a = direct.output(6, 1, n);
                    T* lambda = direct.output(7, 2, rows);
                    T* matrices[6];
                    for (int k = 0; k < 6; ++k) {
                        matrices[k] = direct.output(
                            static_cast<std::size_t>(k), 3 + k, (k < 3 ? n : rows) * n);
                    }
                    cu::constrained_aba_derivatives(b.model.device, b.batch,
                        constraint_settings<T>(settings), a, lambda, matrices[0], matrices[1],
                        matrices[2], matrices[3], matrices[4], matrices[5], refs, cuda_stream);
                    nb::list result;
                    for (int k = 0; k < 6; ++k) {
                        result.append(direct.result(static_cast<std::size_t>(k)));
                    }
                    result.append(direct.result(6));
                    result.append(direct.result(7));
                    return nb::tuple(result);
                },
                "batch"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(da/dq, da/dv, da/dtau, dlambda/dq, dlambda/dv, dlambda/dtau, a, lambda): CUDA "
                "(batch, nv * nv) and (batch, force_dimension * nv) row-major matrices.");
            m.def(
                "step_derivatives_cuda",
                [=](B& b, T dt, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t nq = b.nq(), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 8, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* matrices[6];
                    for (int k = 0; k < 6; ++k) {
                        matrices[k] = direct.output(static_cast<std::size_t>(k), k, n * n);
                    }
                    T* q_next = direct.output(6, 6, nq);
                    T* v_next = direct.output(7, 7, n);
                    cu::step_derivatives(b.model.device, b.batch, dt, q_next, v_next, matrices[0],
                        matrices[1], matrices[2], matrices[3], matrices[4], matrices[5],
                        cuda_stream);
                    nb::list result;
                    for (int k = 0; k < 8; ++k) {
                        result.append(direct.result(static_cast<std::size_t>(k)));
                    }
                    return nb::tuple(result);
                },
                "batch"_a, "dt"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "q_next, v_next): CUDA dense step Jacobians, each (batch, nv * nv) row-major.");
            m.def(
                "constrained_step_derivatives_cuda",
                [=](B& b, T dt, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), nq = b.nq(), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 12, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* refs = direct.references(0, references);
                    T* matrices[9];
                    for (int k = 0; k < 9; ++k) {
                        matrices[k] = direct.output(
                            static_cast<std::size_t>(k), 1 + k, (k < 6 ? n : rows) * n);
                    }
                    T* q_next = direct.output(9, 10, nq);
                    T* v_next = direct.output(10, 11, n);
                    T* lambda = direct.output(11, 12, rows);
                    cu::constrained_step_derivatives(b.model.device, b.batch,
                        constraint_settings<T>(settings), dt, q_next, v_next, lambda, matrices[0],
                        matrices[1], matrices[2], matrices[3], matrices[4], matrices[5],
                        matrices[6], matrices[7], matrices[8], refs, cuda_stream);
                    nb::list result;
                    for (int k = 0; k < 12; ++k) {
                        result.append(direct.result(static_cast<std::size_t>(k)));
                    }
                    return nb::tuple(result);
                },
                "batch"_a, "dt"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "dlambda/dq, dlambda/dv, dlambda/dtau, q_next, v_next, lambda): CUDA dense "
                "constrained_step Jacobians.");
            m.def(
                "impulse_dynamics_cuda",
                [=](B& b, T restitution, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& impulse_guess, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    auto s = constraint_settings<T>(settings);
                    T* v_plus = direct.output(0, 0, n);
                    T* impulse = direct.guessed(1, 1, s, impulse_guess, rows);
                    cu::impulse_dynamics(
                        b.model.device, b.batch, restitution, s, v_plus, impulse, cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, nb::kw_only(), "restitution"_a = T(0), "settings"_a = none,
                "impulse_guess"_a = none, "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(v_plus, impulse) of the uploaded q and v; impulse_guess, a CUDA (batch, "
                "force_dimension) tensor, warm-starts the recursive solver.");
            m.def(
                "impulse_dynamics_jvp_cuda",
                [=](B& b, T restitution, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& impulse_guess, nb::handle param_tangents,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    CudaParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), n, b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    auto s = constraint_settings<T>(settings);
                    T* v_plus = direct.output(0, 0, n);
                    T* dv_plus = direct.output(2, 1, n);
                    T* impulse = direct.guessed(1, 2, s, impulse_guess, rows);
                    T* dimpulse = direct.output(3, 3, rows);
                    if (params.active()) {
                        cu::impulse_dynamics_jvp(b.model.device, b.batch, restitution, s,
                            params.get(), v_plus, impulse, dv_plus, dimpulse, cuda_stream);
                    } else {
                        cu::impulse_dynamics_jvp(b.model.device, b.batch, restitution, s, v_plus,
                            impulse, dv_plus, dimpulse, cuda_stream);
                    }
                    return nb::make_tuple(
                        direct.result(0), direct.result(1), direct.result(2), direct.result(3));
                },
                "batch"_a, nb::kw_only(), "restitution"_a = T(0), "settings"_a = none,
                "impulse_guess"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(v_plus, impulse, dv_plus, dimpulse) along uploaded tangents and optional "
                "param_tangents.");
            m.def(
                "impulse_dynamics_jvp_group_cuda",
                [=](B& b, T restitution, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    CudaOut2<T> dv_plus, CudaOut2<T> dimpulse, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& impulse_guess, nb::handle param_tangents,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const std::size_t tangent_rows = b.robots() * static_cast<std::size_t>(count);
                    require(count >= 1, "the tangent count must be >= 1");
                    check_group_2d(b, tangent_rows, b.nv(), dq, "dq");
                    check_group_2d(b, tangent_rows, b.nv(), dv, "dv");
                    check_group_2d(b, tangent_rows, b.nv(), dv_plus, "dv_plus");
                    check_group_2d(b, tangent_rows, rows, dimpulse, "dimpulse");
                    CudaParameterTangents<T> params(
                        param_tangents, tangent_rows, b.bodies(), b.nv(), b.model.device_id);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    auto s = constraint_settings<T>(settings);
                    T* v_plus = direct.output(0, 0, b.nv());
                    T* impulse = direct.guessed(1, 1, s, impulse_guess, rows);
                    auto tangents = cu::TangentGroup<T>(count)
                                        .with_dq(dq.data())
                                        .with_dv(dv.data())
                                        .with_parameters(params.get());
                    cu::impulse_dynamics_jvp(b.model.device, b.batch, restitution, s, tangents,
                        v_plus, impulse, dv_plus.data(), dimpulse.data(), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1));
                },
                "batch"_a, "restitution"_a, "count"_a, "dq"_a, "dv"_a, "dv_plus"_a, "dimpulse"_a,
                nb::kw_only(), "settings"_a = none, "impulse_guess"_a = none,
                nb::arg("param_tangents").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(), "Multi-tangent impulse_dynamics_jvp.");
            m.def(
                "impulse_dynamics_vjp_cuda",
                [=](B& b, const CudaIn2<T>& v_plus_bar,
                    const std::optional<CudaIn2<T>>& impulse_bar, T restitution,
                    const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& impulse_guess, nb::handle param_grads,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    CudaParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), n, b.model.device_id, cuda_stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    const T* vbar = direct.input(0, v_plus_bar, n);
                    const T* ibar = impulse_bar ? direct.input(1, *impulse_bar, rows) : nullptr;
                    auto s = constraint_settings<T>(settings);
                    T* v_plus = direct.output(0, 2, n);
                    T* impulse = direct.guessed(1, 3, s, impulse_guess, rows);
                    T* q_bar = direct.output(2, 4, n);
                    T* v_bar = direct.output(3, 5, n);
                    if (pgrads.active()) {
                        cu::impulse_dynamics_vjp(b.model.device, b.batch, restitution, s, vbar,
                            ibar, v_plus, impulse, q_bar, v_bar, pgrads.get(), cuda_stream);
                    } else {
                        cu::impulse_dynamics_vjp(b.model.device, b.batch, restitution, s, vbar,
                            ibar, v_plus, impulse, q_bar, v_bar, cuda_stream);
                    }
                    nb::object res = nb::make_tuple(
                        direct.result(0), direct.result(1), direct.result(2), direct.result(3));
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, "v_plus_bar"_a, nb::kw_only(), "impulse_bar"_a = none,
                "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                nb::arg("param_grads").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(v_plus, impulse, q_bar, v_bar[, param_grads]) for CUDA cotangents.");
            m.def(
                "impulse_dynamics_derivatives_cuda",
                [=](B& b, T restitution, const PyConstraintSettings* settings,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 6, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* v_plus = direct.output(4, 0, n);
                    T* impulse = direct.output(5, 1, rows);
                    T* matrices[4];
                    for (int k = 0; k < 4; ++k) {
                        matrices[k] = direct.output(
                            static_cast<std::size_t>(k), 2 + k, (k < 2 ? n : rows) * n);
                    }
                    cu::impulse_dynamics_derivatives(b.model.device, b.batch, restitution,
                        constraint_settings<T>(settings), v_plus, impulse, matrices[0], matrices[1],
                        matrices[2], matrices[3], cuda_stream);
                    nb::list result;
                    for (int k = 0; k < 4; ++k) {
                        result.append(direct.result(static_cast<std::size_t>(k)));
                    }
                    result.append(direct.result(4));
                    result.append(direct.result(5));
                    return nb::tuple(result);
                },
                "batch"_a, nb::kw_only(), "restitution"_a = T(0), "settings"_a = none,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dv_plus/dq, dv_plus/dv, dimpulse/dq, dimpulse/dv, v_plus, impulse): CUDA "
                "row-major (batch, rows * nv) matrices.");
            m.def(
                "delassus_cuda",
                [=](B& b, T damping, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = contact_dimension(b);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* G = direct.output(0, 0, rows * rows);
                    cu::delassus(b.model.device, b.batch, G, damping, cuda_stream);
                    return direct.result(0);
                },
                "batch"_a, nb::kw_only(), "damping"_a = T(0), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Every robot's Delassus matrix of the uploaded q plus damping I, a CUDA (batch, "
                "force_dimension * force_dimension) tensor (symmetric).");
            m.def(
                "frame_kinematics_cuda",
                [](B& b, const std::vector<int>& frames, bool velocity, bool acceleration,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    const std::size_t count = frames.size();
                    nb::object pose_out = outputs.tensor(0, count * 12);
                    nb::object velocity_out = velocity ? outputs.tensor(1, count * 6) : nb::none();
                    nb::object acceleration_out
                        = acceleration ? outputs.tensor(2, count * 6) : nb::none();
                    cu::frame_kinematics(b.model.device, b.batch, frames,
                        cuda_tensor_data<T>(pose_out),
                        velocity ? cuda_tensor_data<T>(velocity_out) : nullptr,
                        acceleration ? cuda_tensor_data<T>(acceleration_out) : nullptr, reference,
                        cuda_stream);
                    return nb::make_tuple(pose_out, velocity_out, acceleration_out);
                },
                "batch"_a, "frames"_a, nb::kw_only(), "velocity"_a = false,
                "acceleration"_a = false, "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "World poses (batch, frames * 12), and optionally velocities and accelerations "
                "(batch, frames * 6) in `reference` (local by default), of the state uploaded via "
                "upload_cuda, entirely on the device.");
            m.def(
                "frame_kinematics_jvp_cuda",
                [](B& b, const std::vector<int>& frames, bool velocity, bool acceleration,
                    bool primals, ReferenceFrame reference, std::uintptr_t stream,
                    nb::handle out) -> nb::object {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const std::size_t count = frames.size();
                    if (!primals) {
                        const Outputs<T> outputs(
                            out, 3, b.robots(), b.model.device_id, to_stream(stream));
                        nb::object pose_out = outputs.tensor(0, count * 6);
                        nb::object velocity_out
                            = velocity ? outputs.tensor(1, count * 6) : nb::none();
                        nb::object acceleration_out
                            = acceleration ? outputs.tensor(2, count * 6) : nb::none();
                        cu::frame_kinematics_jvp(b.model.device, b.batch, frames,
                            cuda_tensor_data<T>(pose_out),
                            velocity ? cuda_tensor_data<T>(velocity_out) : nullptr,
                            acceleration ? cuda_tensor_data<T>(acceleration_out) : nullptr,
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), reference, cuda_stream);
                        return nb::make_tuple(pose_out, velocity_out, acceleration_out);
                    }
                    const Outputs<T> outputs(
                        out, 6, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object pose = outputs.tensor(0, count * 12);
                    nb::object velocity_primal
                        = velocity ? outputs.tensor(1, count * 6) : nb::none();
                    nb::object acceleration_primal
                        = acceleration ? outputs.tensor(2, count * 6) : nb::none();
                    nb::object pose_t = outputs.tensor(3, count * 6);
                    nb::object velocity_t = velocity ? outputs.tensor(4, count * 6) : nb::none();
                    nb::object acceleration_t
                        = acceleration ? outputs.tensor(5, count * 6) : nb::none();
                    cu::frame_kinematics_jvp(b.model.device, b.batch, frames,
                        cuda_tensor_data<T>(pose_t),
                        velocity ? cuda_tensor_data<T>(velocity_t) : nullptr,
                        acceleration ? cuda_tensor_data<T>(acceleration_t) : nullptr,
                        cuda_tensor_data<T>(pose),
                        velocity ? cuda_tensor_data<T>(velocity_primal) : nullptr,
                        acceleration ? cuda_tensor_data<T>(acceleration_primal) : nullptr,
                        reference, cuda_stream);
                    return nb::make_tuple(
                        nb::make_tuple(pose, velocity_primal, acceleration_primal),
                        nb::make_tuple(pose_t, velocity_t, acceleration_t));
                },
                "batch"_a, "frames"_a, nb::kw_only(), "velocity"_a = false,
                "acceleration"_a = false, "primals"_a = false,
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Analytical tangents of frame_kinematics_cuda along dq, dv and da, expressed in "
                "`reference`; with primals=True, ((pose, velocity, acceleration), tangents) in "
                "one pass.");
            m.def(
                "frame_kinematics_jvp_group_cuda",
                [=](B& b, const std::vector<int>& frames, const CudaIn2<T>& dq,
                    const std::optional<CudaIn2<T>>& dv, const std::optional<CudaIn2<T>>& da,
                    int count, bool velocity, bool acceleration, bool primals,
                    ReferenceFrame reference, std::uintptr_t stream) -> nb::object {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const std::size_t fcount = frames.size();
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    if (dv) {
                        check_group_2d(b, rows, b.nv(), *dv, "dv");
                    }
                    if (da) {
                        check_group_2d(b, rows, b.nv(), *da, "da");
                    }
                    nb::object pose_t
                        = new_cuda_tensor<T>(rows, fcount * 6, b.model.device_id, cuda_stream);
                    nb::object velocity_t = velocity
                        ? new_cuda_tensor<T>(rows, fcount * 6, b.model.device_id, cuda_stream)
                        : nb::none();
                    nb::object acceleration_t = acceleration
                        ? new_cuda_tensor<T>(rows, fcount * 6, b.model.device_id, cuda_stream)
                        : nb::none();
                    nb::object pose = primals ? new_cuda_tensor<T>(b.robots(), fcount * 12,
                                                    b.model.device_id, cuda_stream)
                                              : nb::none();
                    nb::object velocity_p = primals && velocity
                        ? new_cuda_tensor<T>(b.robots(), fcount * 6, b.model.device_id, cuda_stream)
                        : nb::none();
                    nb::object acceleration_p = primals && acceleration
                        ? new_cuda_tensor<T>(b.robots(), fcount * 6, b.model.device_id, cuda_stream)
                        : nb::none();
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    tangents.dv = dv ? dv->data() : nullptr;
                    tangents.da = da ? da->data() : nullptr;
                    cu::frame_kinematics_jvp(b.model.device, b.batch, frames, tangents,
                        cuda_tensor_data<T>(pose_t),
                        velocity ? cuda_tensor_data<T>(velocity_t) : nullptr,
                        acceleration ? cuda_tensor_data<T>(acceleration_t) : nullptr,
                        primals ? cuda_tensor_data<T>(pose) : nullptr,
                        primals && velocity ? cuda_tensor_data<T>(velocity_p) : nullptr,
                        primals && acceleration ? cuda_tensor_data<T>(acceleration_p) : nullptr,
                        reference, cuda_stream);
                    if (!primals) {
                        return nb::make_tuple(pose_t, velocity_t, acceleration_t);
                    }
                    return nb::make_tuple(nb::make_tuple(pose, velocity_p, acceleration_p),
                        nb::make_tuple(pose_t, velocity_t, acceleration_t));
                },
                "batch"_a, "frames"_a, "dq"_a, nb::arg("dv").none(), nb::arg("da").none(),
                "count"_a, nb::kw_only(), "velocity"_a = false, "acceleration"_a = false,
                "primals"_a = false, "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                "Multi-tangent JVP of frame_kinematics on CUDA.");
            m.def(
                "frame_kinematics_vjp_cuda",
                [](B& b, const std::vector<int>& frames, const std::optional<CudaIn2<T>>& pose_bar,
                    const std::optional<CudaIn2<T>>& velocity_bar,
                    const std::optional<CudaIn2<T>>& acceleration_bar, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    arrays.output(2, cu::BatchArray::rnea_vjp_a_bar);
                    cu::frame_kinematics_vjp(b.model.device, b.batch, frames,
                        pose_bar ? pose_bar->data() : nullptr,
                        velocity_bar ? velocity_bar->data() : nullptr,
                        acceleration_bar ? acceleration_bar->data() : nullptr, reference,
                        cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1), arrays.result(2));
                },
                "batch"_a, "frames"_a, "pose_bar"_a = none, "velocity_bar"_a = none,
                "acceleration_bar"_a = none, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Analytical cotangents of frame_kinematics_cuda in `reference`: (q_bar, v_bar, "
                "a_bar), each a fresh CUDA (batch, nv) tensor.");
            const auto frame_jacobian_impl = [](B& b, int frame, ReferenceFrame reference,
                                                 std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = b.nv() * 6;
                if (reference != ReferenceFrame::Local) {
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::jacobian);
                    cu::frame_jacobian(b.model.device, b.batch, frame, reference, cuda_stream);
                    return arrays.result(0);
                }
                // LOCAL: computed straight into the output (a bound `jacobian` without out=).
                const auto bound = b.bound.find(cu::BatchArray::jacobian);
                nb::object J = bound != b.bound.end() && !outputs.given(0)
                    ? bound->second
                    : outputs.tensor(0, dims);
                J.attr("zero_")();
                cu::frame_jacobian_jvp(b.model.device, b.batch, frame, cuda_tensor_data<T>(J),
                    static_cast<T*>(nullptr), cuda_stream);
                return J;
            };
            m.def("frame_jacobian_cuda", frame_jacobian_impl, "batch"_a, "frame"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "A frame's Jacobian in `reference` (LOCAL, LOCAL_WORLD_ALIGNED or WORLD), a "
                "(batch, nv * 6) tensor with columns contiguous, computed and kept on the device.");
            m.def(
                "frame_jacobian_cuda",
                [=](DM& model, nb::handle q, int frame, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::jacobian } }, out, stream);
                    return frame_jacobian_impl(b, frame, reference, stream, call.out());
                },
                "model"_a, "q"_a, "frame"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "A frame's Jacobian in `reference` (LOCAL, LOCAL_WORLD_ALIGNED or WORLD), a "
                "(batch, nv * 6) tensor with columns contiguous, computed and kept on the device. "
                "Given a DeviceModel and the tensors q (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto frame_jacobian_jvp_impl = [](B& b, int frame, ReferenceFrame reference,
                                                     std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = b.nv() * 6;
                nb::object J = outputs.tensor(0, dims);
                nb::object dJ = outputs.tensor(1, dims);
                J.attr("zero_")();
                dJ.attr("zero_")();
                cu::frame_jacobian_jvp(b.model.device, b.batch, frame, cuda_tensor_data<T>(J),
                    cuda_tensor_data<T>(dJ), reference, cuda_stream);
                return nb::make_tuple(J, dJ);
            };
            m.def("frame_jacobian_jvp_cuda", frame_jacobian_jvp_impl, "batch"_a, "frame"_a,
                nb::kw_only(), "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "A frame's Jacobian in `reference` and its tangent along the uploaded dq, each "
                "(batch, nv * 6) with columns contiguous.");
            const auto frame_vel_derivs_impl = [](B& b, const std::vector<int>& frames,
                                                   ReferenceFrame reference, std::uintptr_t stream,
                                                   nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t fcount = frames.size(), dims = fcount * b.nv() * 6;
                nb::object dv_dq = outputs.tensor(0, dims);
                nb::object dv_dv = outputs.tensor(1, dims);
                cu::frame_velocity_derivatives(b.model.device, b.batch, frames,
                    cuda_tensor_data<T>(dv_dq), cuda_tensor_data<T>(dv_dv),
                    static_cast<T*>(nullptr), reference, cuda_stream);
                return nb::make_tuple(dv_dq, dv_dv);
            };
            m.def("frame_velocity_derivatives_cuda", frame_vel_derivs_impl, "batch"_a, "frames"_a,
                nb::kw_only(), "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dV/dq, dV/dv): CUDA dense multi-frame velocity derivatives.");
            const auto frame_acc_derivs_impl = [](B& b, const std::vector<int>& frames,
                                                   ReferenceFrame reference, std::uintptr_t stream,
                                                   nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t fcount = frames.size(), dims = fcount * b.nv() * 6;
                nb::object da_dq = outputs.tensor(0, dims);
                nb::object da_dv = outputs.tensor(1, dims);
                nb::object da_da = outputs.tensor(2, dims);
                cu::frame_acceleration_derivatives(b.model.device, b.batch, frames,
                    cuda_tensor_data<T>(da_dq), cuda_tensor_data<T>(da_dv),
                    cuda_tensor_data<T>(da_da), static_cast<T*>(nullptr), reference, cuda_stream);
                return nb::make_tuple(da_dq, da_dv, da_da);
            };
            m.def("frame_acceleration_derivatives_cuda", frame_acc_derivs_impl, "batch"_a,
                "frames"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dA/dq, dA/dv, dA/da): CUDA dense frame acceleration derivatives.");
            m.def(
                "frame_acceleration_derivatives_cuda",
                [=](B& b, int frame, ReferenceFrame reference, std::uintptr_t stream,
                    nb::handle out) {
                    return frame_acc_derivs_impl(
                        b, std::vector<int> { frame }, reference, stream, out);
                },
                "batch"_a, "frame"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dA/dq, dA/dv, dA/da): CUDA dense frame acceleration derivatives for one frame.");
            m.def(
                "frame_jacobian_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle dq, int frame, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dq, dq } }, { }, out, stream);
                    return frame_jacobian_jvp_impl(b, frame, reference, stream, call.out());
                },
                "model"_a, "q"_a, "dq"_a, "frame"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "A frame's Jacobian in `reference` and its tangent along the uploaded dq, each "
                "(batch, nv * 6) with columns contiguous. "
                "Given a DeviceModel and the tensors q, dq (read in place), with no copy in or "
                "out; computed in a batch the DeviceModel keeps per batch size.");
            const auto frame_jacobian_vjp_impl = [](B& b, int frame, const CudaIn2<T>& jacobian_bar,
                                                     ReferenceFrame reference,
                                                     std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                cu::frame_jacobian_vjp(
                    b.model.device, b.batch, frame, jacobian_bar.data(), reference, cuda_stream);
                return arrays.result(0);
            };
            m.def("frame_jacobian_vjp_cuda", frame_jacobian_vjp_impl, "batch"_a, "frame"_a,
                "jacobian_bar"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The q cotangent of a frame's Jacobian in `reference`, a fresh CUDA (batch, nv) "
                "tensor.");
            m.def(
                "frame_jacobian_vjp_cuda",
                [=](DM& model, nb::handle q, int frame, const CudaIn2<T>& jacobian_bar,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::rnea_vjp_q_bar } }, out, stream);
                    return frame_jacobian_vjp_impl(
                        b, frame, jacobian_bar, reference, stream, call.out());
                },
                "model"_a, "q"_a, "frame"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The q cotangent of a frame's Jacobian in `reference`, a fresh CUDA (batch, nv) "
                "tensor. Given a DeviceModel and the tensors q (read in place), with no copy in "
                "or out; computed in a batch the DeviceModel keeps per batch size.");
            const auto frames_jacobian_impl = [](B& b, const std::vector<int>& frames,
                                                  ReferenceFrame reference, std::uintptr_t stream,
                                                  nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = frames.size() * b.nv() * 6;
                nb::object J = outputs.tensor(0, dims);
                cu::frame_jacobian_jvp(b.model.device, b.batch, frames, cuda_tensor_data<T>(J),
                    static_cast<T*>(nullptr), reference, cuda_stream);
                return J;
            };
            m.def("frame_jacobian_cuda", frames_jacobian_impl, "batch"_a, "frames"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Several frames' Jacobians in `reference` in one support pass, a "
                "(batch, frames * nv * 6) tensor with columns contiguous.");
            m.def(
                "frame_jacobian_cuda",
                [=](DM& model, nb::handle q, const std::vector<int>& frames,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } }, { }, out, stream);
                    return frames_jacobian_impl(b, frames, reference, stream, call.out());
                },
                "model"_a, "q"_a, "frames"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Several frames' Jacobians in `reference` in one support pass, a "
                "(batch, frames * nv * 6) tensor with columns contiguous.");
            const auto frames_jacobian_jvp_impl = [](B& b, const std::vector<int>& frames,
                                                      ReferenceFrame reference,
                                                      std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = frames.size() * b.nv() * 6;
                nb::object J = outputs.tensor(0, dims);
                nb::object dJ = outputs.tensor(1, dims);
                cu::frame_jacobian_jvp(b.model.device, b.batch, frames, cuda_tensor_data<T>(J),
                    cuda_tensor_data<T>(dJ), reference, cuda_stream);
                return nb::make_tuple(J, dJ);
            };
            m.def("frame_jacobian_jvp_cuda", frames_jacobian_jvp_impl, "batch"_a, "frames"_a,
                nb::kw_only(), "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Several frames' Jacobians in `reference` and tangents along dq, each "
                "(batch, frames * nv * 6) with columns contiguous.");
            m.def(
                "frame_jacobian_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle dq, const std::vector<int>& frames,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dq, dq } }, { }, out, stream);
                    return frames_jacobian_jvp_impl(b, frames, reference, stream, call.out());
                },
                "model"_a, "q"_a, "dq"_a, "frames"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Several frames' Jacobians in `reference` and tangents along dq, each "
                "(batch, frames * nv * 6) with columns contiguous.");
            const auto frames_jacobian_vjp_impl = [](B& b, const std::vector<int>& frames,
                                                      const CudaIn2<T>& jacobian_bar,
                                                      ReferenceFrame reference,
                                                      std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                cu::frame_jacobian_vjp(
                    b.model.device, b.batch, frames, jacobian_bar.data(), reference, cuda_stream);
                return arrays.result(0);
            };
            m.def("frame_jacobian_vjp_cuda", frames_jacobian_vjp_impl, "batch"_a, "frames"_a,
                "jacobian_bar"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The q cotangent of several frames' Jacobians in `reference`, a fresh CUDA "
                "(batch, nv) tensor.");
            m.def(
                "frame_jacobian_vjp_cuda",
                [=](DM& model, nb::handle q, const std::vector<int>& frames,
                    const CudaIn2<T>& jacobian_bar, ReferenceFrame reference, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::rnea_vjp_q_bar } }, out, stream);
                    return frames_jacobian_vjp_impl(
                        b, frames, jacobian_bar, reference, stream, call.out());
                },
                "model"_a, "q"_a, "frames"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The q cotangent of several frames' Jacobians in `reference`, a fresh CUDA "
                "(batch, nv) tensor.");
            const auto body_jacobian_impl = [](B& b, int body, ReferenceFrame reference,
                                                std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = b.nv() * 6;
                if (reference != ReferenceFrame::Local) {
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::jacobian);
                    cu::body_jacobian(b.model.device, b.batch, body, reference, cuda_stream);
                    return arrays.result(0);
                }
                // LOCAL: computed straight into the output (a bound `jacobian` without out=).
                const auto bound = b.bound.find(cu::BatchArray::jacobian);
                nb::object J = bound != b.bound.end() && !outputs.given(0)
                    ? bound->second
                    : outputs.tensor(0, dims);
                J.attr("zero_")();
                cu::body_jacobian_jvp(b.model.device, b.batch, body, cuda_tensor_data<T>(J),
                    static_cast<T*>(nullptr), cuda_stream);
                return J;
            };
            m.def("body_jacobian_cuda", body_jacobian_impl, "batch"_a, "body"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "A body's Jacobian in `reference` (LOCAL, LOCAL_WORLD_ALIGNED or WORLD), a "
                "(batch, nv * 6) tensor with columns contiguous, computed and kept on the device.");
            m.def(
                "body_jacobian_cuda",
                [=](DM& model, nb::handle q, int body, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::jacobian } }, out, stream);
                    return body_jacobian_impl(b, body, reference, stream, call.out());
                },
                "model"_a, "q"_a, "body"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "A body's Jacobian in `reference` (LOCAL, LOCAL_WORLD_ALIGNED or WORLD), a "
                "(batch, nv * 6) tensor with columns contiguous, computed and kept on the device. "
                "Given a DeviceModel and the tensors q (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto body_jacobian_jvp_impl = [](B& b, int body, ReferenceFrame reference,
                                                    std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = b.nv() * 6;
                nb::object J = outputs.tensor(0, dims);
                nb::object dJ = outputs.tensor(1, dims);
                J.attr("zero_")();
                dJ.attr("zero_")();
                cu::body_jacobian_jvp(b.model.device, b.batch, body, cuda_tensor_data<T>(J),
                    cuda_tensor_data<T>(dJ), reference, cuda_stream);
                return nb::make_tuple(J, dJ);
            };
            m.def("body_jacobian_jvp_cuda", body_jacobian_jvp_impl, "batch"_a, "body"_a,
                nb::kw_only(), "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "A body's Jacobian in `reference` and its tangent along the uploaded dq, each "
                "(batch, nv * 6) with columns contiguous.");
            m.def(
                "body_jacobian_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle dq, int body, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dq, dq } }, { }, out, stream);
                    return body_jacobian_jvp_impl(b, body, reference, stream, call.out());
                },
                "model"_a, "q"_a, "dq"_a, "body"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "A body's Jacobian in `reference` and its tangent along the uploaded dq, each "
                "(batch, nv * 6) with columns contiguous. Given a DeviceModel and the tensors q, "
                "dq (read in place), with no copy in or out; computed in a batch the DeviceModel "
                "keeps per batch size.");
            const auto body_jacobian_vjp_impl = [](B& b, int body, const CudaIn2<T>& jacobian_bar,
                                                    ReferenceFrame reference, std::uintptr_t stream,
                                                    nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                cu::body_jacobian_vjp(
                    b.model.device, b.batch, body, jacobian_bar.data(), reference, cuda_stream);
                return arrays.result(0);
            };
            m.def("body_jacobian_vjp_cuda", body_jacobian_vjp_impl, "batch"_a, "body"_a,
                "jacobian_bar"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The q cotangent of a body's Jacobian in `reference`, a fresh CUDA (batch, nv) "
                "tensor.");
            m.def(
                "body_jacobian_vjp_cuda",
                [=](DM& model, nb::handle q, int body, const CudaIn2<T>& jacobian_bar,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::rnea_vjp_q_bar } }, out, stream);
                    return body_jacobian_vjp_impl(
                        b, body, jacobian_bar, reference, stream, call.out());
                },
                "model"_a, "q"_a, "body"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The q cotangent of a body's Jacobian in `reference`, a fresh CUDA (batch, nv) "
                "tensor. Given a DeviceModel and the tensors q (read in place), with no copy in "
                "or out; computed in a batch the DeviceModel keeps per batch size.");
            const auto bodies_jacobian_impl = [](B& b, const std::vector<int>& bodies,
                                                  ReferenceFrame reference, std::uintptr_t stream,
                                                  nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = bodies.size() * b.nv() * 6;
                nb::object J = outputs.tensor(0, dims);
                cu::body_jacobian_jvp(b.model.device, b.batch, bodies, cuda_tensor_data<T>(J),
                    static_cast<T*>(nullptr), reference, cuda_stream);
                return J;
            };
            m.def("body_jacobian_cuda", bodies_jacobian_impl, "batch"_a, "bodies"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Several bodies' Jacobians in `reference` in one support pass, a "
                "(batch, bodies * nv * 6) tensor with columns contiguous.");
            m.def(
                "body_jacobian_cuda",
                [=](DM& model, nb::handle q, const std::vector<int>& bodies,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } }, { }, out, stream);
                    return bodies_jacobian_impl(b, bodies, reference, stream, call.out());
                },
                "model"_a, "q"_a, "bodies"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Several bodies' Jacobians in `reference` in one support pass, a "
                "(batch, bodies * nv * 6) tensor with columns contiguous.");
            const auto bodies_jacobian_jvp_impl = [](B& b, const std::vector<int>& bodies,
                                                      ReferenceFrame reference,
                                                      std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                const std::size_t dims = bodies.size() * b.nv() * 6;
                nb::object J = outputs.tensor(0, dims);
                nb::object dJ = outputs.tensor(1, dims);
                cu::body_jacobian_jvp(b.model.device, b.batch, bodies, cuda_tensor_data<T>(J),
                    cuda_tensor_data<T>(dJ), reference, cuda_stream);
                return nb::make_tuple(J, dJ);
            };
            m.def("body_jacobian_jvp_cuda", bodies_jacobian_jvp_impl, "batch"_a, "bodies"_a,
                nb::kw_only(), "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Several bodies' Jacobians in `reference` and tangents along dq, each "
                "(batch, bodies * nv * 6) with columns contiguous.");
            m.def(
                "body_jacobian_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle dq, const std::vector<int>& bodies,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dq, dq } }, { }, out, stream);
                    return bodies_jacobian_jvp_impl(b, bodies, reference, stream, call.out());
                },
                "model"_a, "q"_a, "dq"_a, "bodies"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Several bodies' Jacobians in `reference` and tangents along dq, each "
                "(batch, bodies * nv * 6) with columns contiguous.");
            const auto bodies_jacobian_vjp_impl = [](B& b, const std::vector<int>& bodies,
                                                      const CudaIn2<T>& jacobian_bar,
                                                      ReferenceFrame reference,
                                                      std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                cu::body_jacobian_vjp(
                    b.model.device, b.batch, bodies, jacobian_bar.data(), reference, cuda_stream);
                return arrays.result(0);
            };
            m.def("body_jacobian_vjp_cuda", bodies_jacobian_vjp_impl, "batch"_a, "bodies"_a,
                "jacobian_bar"_a, nb::kw_only(), "reference"_a = ReferenceFrame::Local,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The q cotangent of several bodies' Jacobians in `reference`, a fresh CUDA "
                "(batch, nv) tensor.");
            m.def(
                "body_jacobian_vjp_cuda",
                [=](DM& model, nb::handle q, const std::vector<int>& bodies,
                    const CudaIn2<T>& jacobian_bar, ReferenceFrame reference, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::rnea_vjp_q_bar } }, out, stream);
                    return bodies_jacobian_vjp_impl(
                        b, bodies, jacobian_bar, reference, stream, call.out());
                },
                "model"_a, "q"_a, "bodies"_a, "jacobian_bar"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The q cotangent of several bodies' Jacobians in `reference`, a fresh CUDA "
                "(batch, nv) tensor.");
            const auto nonlinear_effects_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                cu::nonlinear_effects(b.model.device, b.batch, cuda_stream);
                return arrays.result(0);
            };
            m.def("nonlinear_effects_cuda", nonlinear_effects_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "articulus::nonlinear_effects for every robot: RNEA at a=0.");
            m.def(
                "nonlinear_effects_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle external_forces,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::external_forces, external_forces } },
                        { { 0, cu::BatchArray::tau } }, out, stream);
                    return nonlinear_effects_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "articulus::nonlinear_effects for every robot: RNEA at a=0. "
                "Given a DeviceModel and the tensors q, v (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size. external_forces, "
                "(batch, num_bodies * 6) or (batch, num_bodies, 6) body-local wrenches, are read "
                "in place too.");
            const auto nonlinear_effects_jvp_impl = [](B& b, std::uintptr_t stream,
                                                        nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_jvp_dtau);
                cu::nonlinear_effects_jvp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1));
            };
            m.def("nonlinear_effects_jvp_cuda", nonlinear_effects_jvp_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "h and its tangent along (delta q,delta v).");
            m.def(
                "nonlinear_effects_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv, CudaOut2<T> dtau,
                    const std::optional<CudaIn2<T>>& external_force_tangents,
                    const std::optional<CudaIn2<T>>& contact_force_tangents, std::uintptr_t stream,
                    nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), dtau, "dtau");
                    if (external_force_tangents) {
                        check_group_2d(b, rows, static_cast<std::size_t>(b.model.bodies) * 6,
                            *external_force_tangents, "external_force_tangents");
                    }
                    if (contact_force_tangents) {
                        require(b.batch.has_contacts(),
                            "contact_force_tangents requires contacts attached to the batch");
                        check_group_2d(b, rows,
                            static_cast<std::size_t>(b.batch.contact_force_dimension()),
                            *contact_force_tangents, "contact_force_tangents");
                    }
                    auto group = articulus::TangentGroup<T>(count)
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_external_forces(external_force_tangents
                                             ? external_force_tangents->data()
                                             : nullptr)
                                     .with_contact_forces(contact_force_tangents
                                             ? contact_force_tangents->data()
                                             : nullptr);
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::nonlinear_effects_jvp(device, batch, group, dtau.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "dtau"_a, nb::kw_only(),
                "external_force_tangents"_a = none, "contact_force_tangents"_a = none,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Multi-tangent nonlinear_effects JVP.");
            m.def(
                "nonlinear_effects_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle dq, nb::handle dv,
                    nb::handle external_forces, nb::handle external_force_tangents,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::dq, dq }, { cu::BatchArray::dv, dv },
                            { cu::BatchArray::external_forces, external_forces },
                            { cu::BatchArray::external_force_tangents, external_force_tangents } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_jvp_dtau } }, out,
                        stream);
                    return nonlinear_effects_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(),
                nb::arg("external_force_tangents").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "h and its tangent along (delta q,delta v). "
                "Given a DeviceModel and the tensors q, v, dq, dv (read in place), with no copy in "
                "or out; computed in a batch the DeviceModel keeps per batch size. "
                "external_forces, (batch, num_bodies * 6) or (batch, num_bodies, 6) body-local "
                "wrenches, and their tangents external_force_tangents, are read in place too.");
            const auto nonlinear_effects_vjp_impl = [](B& b, std::uintptr_t stream,
                                                        nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                arrays.output(2, cu::BatchArray::rnea_vjp_v_bar);
                cu::nonlinear_effects_vjp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1), arrays.result(2));
            };
            m.def("nonlinear_effects_vjp_cuda", nonlinear_effects_vjp_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "h and the cotangents of y_bar in (q, v).");
            m.def(
                "nonlinear_effects_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle y_bar,
                    nb::handle external_forces, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::tau_bar, y_bar },
                            { cu::BatchArray::external_forces, external_forces } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_vjp_q_bar },
                            { 2, cu::BatchArray::rnea_vjp_v_bar } },
                        out, stream);
                    return nonlinear_effects_vjp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "y_bar"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "h and the cotangents of y_bar in (q, v). "
                "Given a DeviceModel and the tensors q, v, y_bar (read in place), with no copy in "
                "or out; computed in a batch the DeviceModel keeps per batch size. "
                "external_forces, (batch, num_bodies * 6) or (batch, num_bodies, 6) body-local "
                "wrenches, are read in place too.");
            const auto coriolis_matvec_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                cu::coriolis_matvec(b.model.device, b.batch, cuda_stream);
                return arrays.result(0);
            };
            m.def("coriolis_matvec_cuda", coriolis_matvec_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(), "y=C(q,v)x without forming C.");
            m.def(
                "coriolis_matvec_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle x, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, x } },
                        { { 0, cu::BatchArray::tau } }, out, stream);
                    return coriolis_matvec_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "y=C(q,v)x without forming C. "
                "Given a DeviceModel and the tensors q, v, x (read in place), with no copy in or "
                "out; computed in a batch the DeviceModel keeps per batch size.");
            const auto coriolis_transpose_matvec_impl = [](B& b, std::uintptr_t stream,
                                                            nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                cu::coriolis_transpose_matvec(b.model.device, b.batch, cuda_stream);
                return arrays.result(0);
            };
            m.def("coriolis_transpose_matvec_cuda", coriolis_transpose_matvec_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y=C(q,v)^{T}x without forming C.");
            m.def(
                "coriolis_transpose_matvec_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle x, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, x } },
                        { { 0, cu::BatchArray::tau } }, out, stream);
                    return coriolis_transpose_matvec_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "y=C(q,v)^{T}x without forming C. "
                "Given a DeviceModel and the tensors q, v, x (read in place), with no copy in or "
                "out; computed in a batch the DeviceModel keeps per batch size.");
            const auto coriolis_matvec_jvp_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_jvp_dtau);
                cu::coriolis_matvec_jvp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1));
            };
            m.def("coriolis_matvec_jvp_cuda", coriolis_matvec_jvp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y=Cx and its tangent along (delta q,delta v,delta x).");
            m.def(
                "coriolis_matvec_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle x, nb::handle dq,
                    nb::handle dv, nb::handle dx, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, x }, { cu::BatchArray::dq, dq },
                            { cu::BatchArray::dv, dv }, { cu::BatchArray::da, dx } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_jvp_dtau } }, out,
                        stream);
                    return coriolis_matvec_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y=Cx and its tangent along (delta q,delta v,delta x). "
                "Given a DeviceModel and the tensors q, v, x, dq, dv, dx (read in place), with no "
                "copy in or out; computed in a batch the DeviceModel keeps per batch size.");
            const auto coriolis_transpose_matvec_jvp_impl = [](B& b, std::uintptr_t stream,
                                                                nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_jvp_dtau);
                cu::coriolis_transpose_matvec_jvp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1));
            };
            m.def("coriolis_transpose_matvec_jvp_cuda", coriolis_transpose_matvec_jvp_impl,
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y=C^{T}x and its tangent along (delta q,delta v,delta x).");
            m.def(
                "coriolis_transpose_matvec_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle x, nb::handle dq,
                    nb::handle dv, nb::handle dx, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, x }, { cu::BatchArray::dq, dq },
                            { cu::BatchArray::dv, dv }, { cu::BatchArray::da, dx } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_jvp_dtau } }, out,
                        stream);
                    return coriolis_transpose_matvec_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y=C^{T}x and its tangent along (delta q,delta v,delta x). "
                "Given a DeviceModel and the tensors q, v, x, dq, dv, dx (read in place), with no "
                "copy in or out; computed in a batch the DeviceModel keeps per batch size.");
            m.def(
                "coriolis_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& dx, CudaOut2<T> dy, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), dx, "dx");
                    check_group_2d(b, rows, b.nv(), dy, "dy");
                    auto group = articulus::TangentGroup<T>(count)
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_dx(dx.data());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::coriolis_matvec_jvp(device, batch, group, dy.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "dx"_a, "dy"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(), "Multi-tangent coriolis_matvec JVP.");
            m.def(
                "coriolis_transpose_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& dx, CudaOut2<T> dy, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), dx, "dx");
                    check_group_2d(b, rows, b.nv(), dy, "dy");
                    auto group = articulus::TangentGroup<T>(count)
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_dx(dx.data());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::coriolis_transpose_matvec_jvp(device, batch, group, dy.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "dx"_a, "dy"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(), "Multi-tangent coriolis_transpose_matvec JVP.");
            const auto coriolis_matvec_vjp_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 4, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                arrays.output(2, cu::BatchArray::rnea_vjp_v_bar);
                arrays.output(3, cu::BatchArray::rnea_vjp_a_bar);
                cu::coriolis_matvec_vjp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(
                    arrays.result(0), arrays.result(1), arrays.result(2), arrays.result(3));
            };
            m.def("coriolis_matvec_vjp_cuda", coriolis_matvec_vjp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y = C x and the cotangents of y_bar in (q, v, x); x_bar = C^T y_bar.");
            m.def(
                "coriolis_matvec_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle x, nb::handle y_bar,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, x }, { cu::BatchArray::tau_bar, y_bar } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_vjp_q_bar },
                            { 2, cu::BatchArray::rnea_vjp_v_bar },
                            { 3, cu::BatchArray::rnea_vjp_a_bar } },
                        out, stream);
                    return coriolis_matvec_vjp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "y = C x and the cotangents of y_bar in (q, v, x); x_bar = C^T y_bar. "
                "Given a DeviceModel and the tensors q, v, x, y_bar (read in place), with no copy "
                "in or out; computed in a batch the DeviceModel keeps per batch size.");
            const auto coriolis_transpose_matvec_vjp_impl = [](B& b, std::uintptr_t stream,
                                                                nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 4, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                arrays.output(2, cu::BatchArray::rnea_vjp_v_bar);
                arrays.output(3, cu::BatchArray::rnea_vjp_a_bar);
                cu::coriolis_transpose_matvec_vjp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(
                    arrays.result(0), arrays.result(1), arrays.result(2), arrays.result(3));
            };
            m.def("coriolis_transpose_matvec_vjp_cuda", coriolis_transpose_matvec_vjp_impl,
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y = C^T x and the cotangents of y_bar: since y_bar . (C^T x) = x . (C y_bar), "
                "this is coriolis_matvec_vjp with x and y_bar swapped, and x_bar = C y_bar.");
            m.def(
                "coriolis_transpose_matvec_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle x, nb::handle y_bar,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, x }, { cu::BatchArray::tau_bar, y_bar } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_vjp_q_bar },
                            { 2, cu::BatchArray::rnea_vjp_v_bar },
                            { 3, cu::BatchArray::rnea_vjp_a_bar } },
                        out, stream);
                    return coriolis_transpose_matvec_vjp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "y = C^T x and the cotangents of y_bar: since y_bar . (C^T x) = x . (C y_bar), "
                "this is coriolis_matvec_vjp with x and y_bar swapped, and x_bar = C y_bar. "
                "Given a DeviceModel and the tensors q, v, x, y_bar (read in place), with no copy "
                "in or out; computed in a batch the DeviceModel keeps per batch size.");
            m.def(
                "centroidal_momentum_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    cu::centroidal_momentum(
                        b.model.device, b.batch, cuda_tensor_data<T>(h_out), cuda_stream);
                    return h_out;
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The centroidal momentum h=A_G(q)v, 6 values, angular first.");
            m.def(
                "centroidal_map_matvec_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    cu::centroidal_map_matvec(
                        b.model.device, b.batch, cuda_tensor_data<T>(h_out), cuda_stream);
                    return h_out;
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "h=A_G(q)x without forming A_G: the momentum of x.");
            m.def(
                "centroidal_map_transpose_matvec_cuda",
                [](B& b, const CudaIn2<T>& f, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::tau);
                    cu::centroidal_map_transpose_matvec(
                        b.model.device, b.batch, f.data(), cuda_stream);
                    return arrays.result(0);
                },
                "batch"_a, "f"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y=A_G(q)^{T}f for a 6-value f, without forming A_G.");
            m.def(
                "centroidal_momentum_jvp_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    nb::object dh_out = outputs.tensor(1, 6);
                    cu::centroidal_momentum_jvp(b.model.device, b.batch, cuda_tensor_data<T>(h_out),
                        cuda_tensor_data<T>(dh_out), cuda_stream);
                    return nb::make_tuple(h_out, dh_out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "h=A_Gv and its tangent along (delta q,delta v), closed form.");
            m.def(
                "centroidal_map_matvec_jvp_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    nb::object dh_out = outputs.tensor(1, 6);
                    cu::centroidal_map_matvec_jvp(b.model.device, b.batch,
                        cuda_tensor_data<T>(h_out), cuda_tensor_data<T>(dh_out), cuda_stream);
                    return nb::make_tuple(h_out, dh_out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "h = A_G x and its tangent along (dq, dx): dA_G(q, dq) x + A_G dx.");
            m.def(
                "centroidal_momentum_vjp_cuda",
                [](B& b, const CudaIn2<T>& h_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    nb::object h_out = outputs.tensor(2, 6);
                    cu::centroidal_momentum_vjp(b.model.device, b.batch, h_bar.data(),
                        cuda_tensor_data<T>(h_out), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1), h_out);
                },
                "batch"_a, "h_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "h = A_G v and the cotangents of h_bar (6 values): q_bar and v_bar = A_G^T h_bar.");
            // Private (articulus.torch): centroidal_momentum_cuda also writing the center of mass
            // and its velocity into a caller-owned device array (batch x 6), and
            // centroidal_momentum_vjp_cuda's q_bar and v_bar from it.
            m.def(
                "_centroidal_momentum_keep_center_cuda",
                [](B& b, std::uintptr_t center, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    require(entries == b.robots() * 6, "kept center: wrong size for this batch");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    cu::detail::centroidal_momentum_keep_center(b.model.device, b.batch,
                        cuda_tensor_data<T>(h_out), reinterpret_cast<T*>(center), cuda_stream);
                    return h_out;
                },
                "batch"_a, "center"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_centroidal_momentum_vjp_from_center_cuda",
                [](B& b, std::uintptr_t center, std::size_t entries, const CudaIn2<T>& h_bar,
                    std::uintptr_t stream, nb::handle out) {
                    require(entries == b.robots() * 6, "kept center: wrong size for this batch");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    cu::detail::centroidal_momentum_vjp_from_center(b.model.device, b.batch,
                        reinterpret_cast<const T*>(center), h_bar.data(), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1));
                },
                "batch"_a, "center"_a, "entries"_a, "h_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_centroidal_map_transpose_matvec_keep_center_cuda",
                [](B& b, const CudaIn2<T>& f, std::uintptr_t center, std::size_t entries,
                    std::uintptr_t stream, nb::handle out) {
                    require(entries == b.robots() * 6, "kept center: wrong size for this batch");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::tau);
                    cu::detail::centroidal_map_transpose_matvec_keep_center(b.model.device, b.batch,
                        f.data(), reinterpret_cast<T*>(center), cuda_stream);
                    return arrays.result(0);
                },
                "batch"_a, "f"_a, "center"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_centroidal_map_transpose_matvec_vjp_from_center_cuda",
                [](B& b, std::uintptr_t center, std::size_t entries, const CudaIn2<T>& f,
                    std::uintptr_t stream, nb::handle out) {
                    require(entries == b.robots() * 6, "kept center: wrong size for this batch");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    nb::object f_bar_out = outputs.tensor(1, 6);
                    cu::detail::centroidal_map_transpose_matvec_vjp_from_center(b.model.device,
                        b.batch, reinterpret_cast<const T*>(center), f.data(),
                        cuda_tensor_data<T>(f_bar_out), cuda_stream);
                    return nb::make_tuple(arrays.result(0), f_bar_out);
                },
                "batch"_a, "center"_a, "entries"_a, "f"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "centroidal_map_matvec_vjp_cuda",
                [](B& b, const CudaIn2<T>& h_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_a_bar);
                    nb::object h_out = outputs.tensor(2, 6);
                    cu::centroidal_map_matvec_vjp(b.model.device, b.batch, h_bar.data(),
                        cuda_tensor_data<T>(h_out), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1), h_out);
                },
                "batch"_a, "h_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "h = A_G x and the cotangents of h_bar: q_bar and x_bar = A_G^T h_bar.");
            m.def(
                "centroidal_map_transpose_matvec_jvp_cuda",
                [](B& b, const CudaIn2<T>& f, const CudaIn2<T>& df, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::tau);
                    arrays.output(1, cu::BatchArray::rnea_jvp_dtau);
                    cu::centroidal_map_transpose_matvec_jvp(
                        b.model.device, b.batch, f.data(), df.data(), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1));
                },
                "batch"_a, "f"_a, "df"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "y=A_G^{T}f and its tangent along (delta q,delta f): dot A_G(q,delta "
                "q)^{T}f+A_G^{T}delta f.");
            m.def(
                "centroidal_map_transpose_matvec_vjp_cuda",
                [](B& b, const CudaIn2<T>& f, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::tau);
                    arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                    nb::object f_bar_out = outputs.tensor(2, 6);
                    cu::centroidal_map_transpose_matvec_vjp(b.model.device, b.batch, f.data(),
                        cuda_tensor_data<T>(f_bar_out), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1), f_bar_out);
                },
                "batch"_a, "f"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y = A_G^T f and the cotangents of y_bar: q_bar and f_bar = A_G y_bar (6 values).");
            m.def(
                "centroidal_momentum_time_variation_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    nb::object dh_out = outputs.tensor(1, 6);
                    cu::centroidal_momentum_time_variation(b.model.device, b.batch,
                        cuda_tensor_data<T>(h_out), cuda_tensor_data<T>(dh_out), cuda_stream);
                    return nb::make_tuple(h_out, dh_out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The momentum h and its time variation dot h=A_Ga+dot A_Gv, 6 values "
                "each, with no gravity.");
            m.def(
                "centroidal_momentum_time_variation_jvp_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object dh_out = outputs.tensor(0, 6);
                    nb::object ddh_out = outputs.tensor(1, 6);
                    cu::centroidal_momentum_time_variation_jvp(b.model.device, b.batch,
                        cuda_tensor_data<T>(dh_out), cuda_tensor_data<T>(ddh_out), cuda_stream);
                    return nb::make_tuple(dh_out, ddh_out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "dot h and its tangent along (delta q,delta v,delta a), closed form "
                "through RNEA's tangents.");
            m.def(
                "centroidal_momentum_time_variation_vjp_cuda",
                [](B& b, const CudaIn2<T>& dh_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    arrays.output(2, cu::BatchArray::rnea_vjp_a_bar);
                    nb::object dh_out = outputs.tensor(3, 6);
                    cu::centroidal_momentum_time_variation_vjp(b.model.device, b.batch,
                        dh_bar.data(), cuda_tensor_data<T>(dh_out), cuda_stream);
                    return nb::make_tuple(
                        arrays.result(0), arrays.result(1), arrays.result(2), dh_out);
                },
                "batch"_a, "dh_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "dh and the cotangents of dh_bar (6 values) in (q, v, a).");
            m.def(
                "centroidal_map_time_variation_matvec_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    cu::centroidal_map_time_variation_matvec(
                        b.model.device, b.batch, cuda_tensor_data<T>(h_out), cuda_stream);
                    return h_out;
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "h=dot A_G(q,v)x without forming dot A_G: the tangent in q of the "
                "momentum of x along v.");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_cuda",
                [](B& b, const CudaIn2<T>& f, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::tau);
                    cu::centroidal_map_time_variation_transpose_matvec(
                        b.model.device, b.batch, f.data(), cuda_stream);
                    return arrays.result(0);
                },
                "batch"_a, "f"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y=dot A_G(q,v)^{T}f without forming dot A_G.");
            m.def(
                "centroidal_map_time_variation_matvec_jvp_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    nb::object dh_out = outputs.tensor(1, 6);
                    cu::centroidal_map_time_variation_matvec_jvp(b.model.device, b.batch,
                        cuda_tensor_data<T>(h_out), cuda_tensor_data<T>(dh_out), cuda_stream);
                    return nb::make_tuple(h_out, dh_out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "h=dot A_G(q,v)x and its tangent along (delta q,delta v,delta x), "
                "second order in q with no second-order tensor.");
            m.def(
                "centroidal_map_time_variation_matvec_vjp_cuda",
                [](B& b, const CudaIn2<T>& h_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    arrays.output(2, cu::BatchArray::rnea_vjp_a_bar);
                    nb::object h_out = outputs.tensor(3, 6);
                    cu::centroidal_map_time_variation_matvec_vjp(b.model.device, b.batch,
                        h_bar.data(), cuda_tensor_data<T>(h_out), cuda_stream);
                    return nb::make_tuple(
                        arrays.result(0), arrays.result(1), arrays.result(2), h_out);
                },
                "batch"_a, "h_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "h = dA_G(q, v) x and the cotangents of h_bar (6 values) in (q, v, x); "
                "x_bar = dA_G^T h_bar.");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_jvp_cuda",
                [](B& b, const CudaIn2<T>& f, const CudaIn2<T>& df, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::tau);
                    arrays.output(1, cu::BatchArray::rnea_jvp_dtau);
                    cu::centroidal_map_time_variation_transpose_matvec_jvp(
                        b.model.device, b.batch, f.data(), df.data(), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1));
                },
                "batch"_a, "f"_a, "df"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "y=dot A_G(q,v)^{T}f and its tangent along (delta q,delta v,delta f).");
            m.def(
                "centroidal_momentum_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv, CudaOut2<T> dh,
                    std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, 6, dh, "dh");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    auto group
                        = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dv(dv.data());
                    cu::centroidal_momentum_jvp(b.model.device, b.batch, group,
                        cuda_tensor_data<T>(h_out), dh.data(), cuda_stream);
                    return h_out;
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "dh"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(), "Multi-tangent centroidal_momentum JVP.");
            m.def(
                "centroidal_map_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dx, CudaOut2<T> dh,
                    std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dx, "dx");
                    check_group_2d(b, rows, 6, dh, "dh");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    auto group
                        = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dx(dx.data());
                    cu::centroidal_map_matvec_jvp(b.model.device, b.batch, group,
                        cuda_tensor_data<T>(h_out), dh.data(), cuda_stream);
                    return h_out;
                },
                "batch"_a, "count"_a, "dq"_a, "dx"_a, "dh"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(), "Multi-tangent centroidal_map_matvec JVP.");
            m.def(
                "centroidal_map_transpose_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& f, const CudaIn2<T>& dq,
                    const CudaIn2<T>& df, CudaOut2<T> dy, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, b.robots(), 6, f, "f");
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, 6, df, "df");
                    check_group_2d(b, rows, b.nv(), dy, "dy");
                    auto group
                        = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_df(df.data());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::centroidal_map_transpose_matvec_jvp(
                                device, batch, f.data(), group, dy.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "f"_a, "dq"_a, "df"_a, "dy"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Multi-tangent centroidal_map_transpose_matvec JVP.");
            m.def(
                "centroidal_momentum_time_variation_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& da, CudaOut2<T> ddh, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), da, "da");
                    check_group_2d(b, rows, 6, ddh, "ddh");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object dh_out = outputs.tensor(0, 6);
                    auto group = articulus::TangentGroup<T>(count)
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_da(da.data());
                    cu::centroidal_momentum_time_variation_jvp(b.model.device, b.batch, group,
                        cuda_tensor_data<T>(dh_out), ddh.data(), cuda_stream);
                    return dh_out;
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "da"_a, "ddh"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Multi-tangent centroidal_momentum_time_variation JVP.");
            m.def(
                "centroidal_map_time_variation_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dv,
                    const CudaIn2<T>& dx, CudaOut2<T> dh, std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, b.nv(), dx, "dx");
                    check_group_2d(b, rows, 6, dh, "dh");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object h_out = outputs.tensor(0, 6);
                    auto group = articulus::TangentGroup<T>(count)
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_dx(dx.data());
                    cu::centroidal_map_time_variation_matvec_jvp(b.model.device, b.batch, group,
                        cuda_tensor_data<T>(h_out), dh.data(), cuda_stream);
                    return h_out;
                },
                "batch"_a, "count"_a, "dq"_a, "dv"_a, "dx"_a, "dh"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Multi-tangent centroidal_map_time_variation_matvec JVP.");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& f, const CudaIn2<T>& dq,
                    const CudaIn2<T>& dv, const CudaIn2<T>& df, CudaOut2<T> dy,
                    std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, b.robots(), 6, f, "f");
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    check_group_2d(b, rows, 6, df, "df");
                    check_group_2d(b, rows, b.nv(), dy, "dy");
                    auto group = articulus::TangentGroup<T>(count)
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_df(df.data());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::centroidal_map_time_variation_transpose_matvec_jvp(
                                device, batch, f.data(), group, dy.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "f"_a, "dq"_a, "dv"_a, "df"_a, "dy"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Multi-tangent centroidal_map_time_variation_transpose_matvec JVP.");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_vjp_cuda",
                [](B& b, const CudaIn2<T>& f, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::tau);
                    arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(2, cu::BatchArray::rnea_vjp_v_bar);
                    nb::object f_bar_out = outputs.tensor(3, 6);
                    cu::centroidal_map_time_variation_transpose_matvec_vjp(b.model.device, b.batch,
                        f.data(), cuda_tensor_data<T>(f_bar_out), cuda_stream);
                    return nb::make_tuple(
                        arrays.result(0), arrays.result(1), arrays.result(2), f_bar_out);
                },
                "batch"_a, "f"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "y = dA_G^T f and the cotangents of y_bar: "
                "centroidal_map_time_variation_matvec_vjp with f and y_bar swapped, and "
                "f_bar = dA_G y_bar (6 values).");
            m.def(
                "coriolis_matrix_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::dtau_dq);
                    cu::coriolis_matrix(b.model.device, b.batch, cuda_stream);
                    return arrays.result(0);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The Coriolis matrices of the uploaded q and v, a fresh CUDA (batch, nv * nv) "
                "tensor.");
            // Dense matrices and Jacobian time derivatives of the state uploaded via upload_cuda,
            // as fresh CUDA tensors: computed, transposed to (batch, ...) and returned on the
            // device, never through the host.
            m.def(
                "crba_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::mass_matrix },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::crba(device, batch, s);
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The mass matrices of the uploaded q, a fresh CUDA (batch, nv * nv) tensor, "
                "row-major per robot.");
            m.def(
                "crba_cuda",
                [](DM& model, nb::handle q, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return run_given<T>(
                        b, { { cu::BatchArray::q, q } }, { cu::BatchArray::mass_matrix },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::crba(device, batch, s);
                        },
                        stream, out);
                },
                "model"_a, "q"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The mass matrices (batch, nv * nv) of the given q, read in place, written into "
                "out= or fresh tensors (no copy in or out); computed in a batch the DeviceModel "
                "keeps per batch size (shared parameters, no external forces).");
            m.def(
                "inverse_mass_matrix_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::inverse_mass_matrix },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::inverse_mass_matrix(device, batch, s);
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The inverse mass matrices of the uploaded q, a fresh CUDA (batch, nv * nv) "
                "tensor, row-major per robot.");
            m.def(
                "inverse_mass_matrix_cuda",
                [](DM& model, nb::handle q, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return run_given<T>(
                        b, { { cu::BatchArray::q, q } }, { cu::BatchArray::inverse_mass_matrix },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::inverse_mass_matrix(device, batch, s);
                        },
                        stream, out);
                },
                "model"_a, "q"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The inverse mass matrices (batch, nv * nv) of the given q, read in place, written "
                "into out= or fresh tensors (no copy in or out); computed in a batch the "
                "DeviceModel keeps per batch size (shared parameters, no external forces).");
            m.def(
                "rnea_derivatives_cuda",
                [](B& b, bool mass_matrix, std::uintptr_t stream, nb::handle out) -> nb::object {
                    if (!mass_matrix) {
                        return run_given<T>(
                            b, { }, { cu::BatchArray::dtau_dq, cu::BatchArray::dtau_dv },
                            [](auto& device, auto& batch, cudaStream_t s) {
                                cu::rnea_derivatives(device, batch, s);
                            },
                            stream, out);
                    }
                    return run_given<T>(
                        b, { },
                        { cu::BatchArray::dtau_dq, cu::BatchArray::dtau_dv,
                            cu::BatchArray::mass_matrix },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::rnea_derivatives(device, batch, true, s);
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), "mass_matrix"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(dtau/dq, dtau/dv), or (dtau/dq, dtau/dv, M) when mass_matrix=True, of the "
                "uploaded q, v and a, each a fresh CUDA (batch, nv * nv) tensor, row-major per "
                "robot.");
            m.def(
                "rnea_derivatives_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle a, nb::handle external_forces,
                    bool mass_matrix, std::uintptr_t stream, nb::handle out) -> nb::object {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    if (!mass_matrix) {
                        return run_given<T>(
                            b,
                            { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                                { cu::BatchArray::a, a },
                                { cu::BatchArray::external_forces, external_forces } },
                            { cu::BatchArray::dtau_dq, cu::BatchArray::dtau_dv },
                            [](auto& device, auto& batch, cudaStream_t s) {
                                cu::rnea_derivatives(device, batch, s);
                            },
                            stream, out);
                    }
                    return run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, a },
                            { cu::BatchArray::external_forces, external_forces } },
                        { cu::BatchArray::dtau_dq, cu::BatchArray::dtau_dv,
                            cu::BatchArray::mass_matrix },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::rnea_derivatives(device, batch, true, s);
                        },
                        stream, out);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "mass_matrix"_a = false,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dtau/dq, dtau/dv), or (dtau/dq, dtau/dv, M) when mass_matrix=True, each (batch, "
                "nv * nv) of the given q, v and a, read in place, written into out= or fresh "
                "tensors (no copy in or out); computed in a batch the DeviceModel keeps per batch "
                "size (shared parameters). external_forces, (batch, num_bodies * 6) or (batch, "
                "num_bodies, 6) body-local wrenches, are read in place too.");
            m.def(
                "aba_derivatives_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    return run_given<T>(
                        b, { },
                        { cu::BatchArray::ddq_dq, cu::BatchArray::ddq_dv,
                            cu::BatchArray::inverse_mass_matrix, cu::BatchArray::a },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::aba_derivatives(device, batch, s);
                        },
                        stream, out);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(da/dq, da/dv, da/dtau, a) of the uploaded q, v and tau: each matrix a fresh CUDA "
                "(batch, nv * nv) tensor, row-major per robot, a (batch, nv).");
            m.def(
                "aba_derivatives_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle tau,
                    nb::handle external_forces, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    return run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::tau, tau },
                            { cu::BatchArray::external_forces, external_forces } },
                        { cu::BatchArray::ddq_dq, cu::BatchArray::ddq_dv,
                            cu::BatchArray::inverse_mass_matrix, cu::BatchArray::a },
                        [](auto& device, auto& batch, cudaStream_t s) {
                            cu::aba_derivatives(device, batch, s);
                        },
                        stream, out);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(da/dq, da/dv, da/dtau, a), the matrices (batch, nv * nv) of the given q, v and "
                "tau, read in place, written into out= or fresh tensors (no copy in or out); "
                "computed in a batch the DeviceModel keeps per batch size (shared parameters). "
                "external_forces, (batch, num_bodies * 6) or (batch, num_bodies, 6) body-local "
                "wrenches, are read in place too.");
            const auto body_jacobian_time_derivative_impl = [](B& b, int body,
                                                                ReferenceFrame reference,
                                                                std::uintptr_t stream,
                                                                nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::jacobian_time_derivative);
                cu::body_jacobian_time_derivative(
                    b.model.device, b.batch, body, reference, cuda_stream);
                return arrays.result(0);
            };
            m.def("body_jacobian_time_derivative_cuda", body_jacobian_time_derivative_impl,
                "batch"_a, "body"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The time derivative of a body's Jacobian at the uploaded q and v, a fresh CUDA "
                "(batch, nv * 6) tensor with columns contiguous.");
            m.def(
                "body_jacobian_time_derivative_cuda",
                [=](DM& model, nb::handle q, nb::handle v, int body, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } },
                        { { 0, cu::BatchArray::jacobian_time_derivative } }, out, stream);
                    return body_jacobian_time_derivative_impl(
                        b, body, reference, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The time derivative of a body's Jacobian at the uploaded q and v, a fresh CUDA "
                "(batch, nv * 6) tensor with columns contiguous. "
                "Given a DeviceModel and the tensors q, v (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto frame_jacobian_time_derivative_impl = [](B& b, int frame,
                                                                 ReferenceFrame reference,
                                                                 std::uintptr_t stream,
                                                                 nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::jacobian_time_derivative);
                cu::frame_jacobian_time_derivative(
                    b.model.device, b.batch, frame, reference, cuda_stream);
                return arrays.result(0);
            };
            m.def("frame_jacobian_time_derivative_cuda", frame_jacobian_time_derivative_impl,
                "batch"_a, "frame"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The time derivative of a frame's Jacobian at the uploaded q and v, a fresh CUDA "
                "(batch, nv * 6) tensor with columns contiguous.");
            m.def(
                "frame_jacobian_time_derivative_cuda",
                [=](DM& model, nb::handle q, nb::handle v, int frame, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } },
                        { { 0, cu::BatchArray::jacobian_time_derivative } }, out, stream);
                    return frame_jacobian_time_derivative_impl(
                        b, frame, reference, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The time derivative of a frame's Jacobian at the uploaded q and v, a fresh CUDA "
                "(batch, nv * 6) tensor with columns contiguous. "
                "Given a DeviceModel and the tensors q, v (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto bodies_jacobian_time_derivative_impl
                = [](B& b, const std::vector<int>& bodies, ReferenceFrame reference,
                      std::uintptr_t stream, nb::handle out) {
                      const cudaStream_t cuda_stream = to_stream(stream);
                      const DeviceGuard device_guard(b.model.device_id);
                      const auto lock = b.lock_call();
                      const Outputs<T> outputs(
                          out, 1, b.robots(), b.model.device_id, to_stream(stream));
                      const std::size_t dims = bodies.size() * b.nv() * 6;
                      nb::object dJ = outputs.tensor(0, dims);
                      cu::body_jacobian_time_derivative(b.model.device, b.batch, bodies,
                          cuda_tensor_data<T>(dJ), reference, cuda_stream);
                      return dJ;
                  };
            m.def("body_jacobian_time_derivative_cuda", bodies_jacobian_time_derivative_impl,
                "batch"_a, "bodies"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Time derivatives of several bodies' Jacobians at the uploaded q and v, a fresh "
                "CUDA (batch, bodies * nv * 6) tensor with columns contiguous.");
            m.def(
                "body_jacobian_time_derivative_cuda",
                [=](DM& model, nb::handle q, nb::handle v, const std::vector<int>& bodies,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } }, { }, out, stream);
                    return bodies_jacobian_time_derivative_impl(
                        b, bodies, reference, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "bodies"_a, "reference"_a = local, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Time derivatives of several bodies' Jacobians for q, v, a fresh CUDA "
                "(batch, bodies * nv * 6) tensor with columns contiguous.");
            const auto frames_jacobian_time_derivative_impl
                = [](B& b, const std::vector<int>& frames, ReferenceFrame reference,
                      std::uintptr_t stream, nb::handle out) {
                      const cudaStream_t cuda_stream = to_stream(stream);
                      const DeviceGuard device_guard(b.model.device_id);
                      const auto lock = b.lock_call();
                      const Outputs<T> outputs(
                          out, 1, b.robots(), b.model.device_id, to_stream(stream));
                      const std::size_t dims = frames.size() * b.nv() * 6;
                      nb::object dJ = outputs.tensor(0, dims);
                      cu::frame_jacobian_time_derivative(b.model.device, b.batch, frames,
                          cuda_tensor_data<T>(dJ), reference, cuda_stream);
                      return dJ;
                  };
            m.def("frame_jacobian_time_derivative_cuda", frames_jacobian_time_derivative_impl,
                "batch"_a, "frames"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Time derivatives of several frames' Jacobians at the uploaded q and v, a fresh "
                "CUDA (batch, frames * nv * 6) tensor with columns contiguous.");
            m.def(
                "frame_jacobian_time_derivative_cuda",
                [=](DM& model, nb::handle q, nb::handle v, const std::vector<int>& frames,
                    ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } }, { }, out, stream);
                    return frames_jacobian_time_derivative_impl(
                        b, frames, reference, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "frames"_a, "reference"_a = local, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Time derivatives of several frames' Jacobians for q, v, a fresh CUDA "
                "(batch, frames * nv * 6) tensor with columns contiguous.");
            const auto body_velocity_derivatives_impl = [](B& b, int body, ReferenceFrame reference,
                                                            std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, cuda_stream);
                const std::size_t dims = b.nv() * 6;
                nb::object dv_dq = outputs.tensor(0, dims);
                nb::object dv_dv = outputs.tensor(1, dims);
                cu::body_velocity_derivatives(b.model.device, b.batch, body,
                    cuda_tensor_data<T>(dv_dq), cuda_tensor_data<T>(dv_dv), reference, cuda_stream);
                return nb::make_tuple(dv_dq, dv_dv);
            };
            m.def("body_velocity_derivatives_cuda", body_velocity_derivatives_impl, "batch"_a,
                "body"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Dense velocity derivatives (dV/dq, dV/dv) of a body at the uploaded q and v, each "
                "(batch, nv * 6) with columns contiguous.");
            m.def(
                "body_velocity_derivatives_cuda",
                [=](DM& model, nb::handle q, nb::handle v, int body, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } }, { }, out, stream);
                    return body_velocity_derivatives_impl(b, body, reference, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "body"_a, "reference"_a = local, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Dense velocity derivatives (dV/dq, dV/dv) of a body, each (batch, nv * 6) with "
                "columns contiguous. Given a DeviceModel and the tensors q, v (read in place), "
                "with no copy in or out; computed in a batch the DeviceModel keeps per batch "
                "size.");
            const auto frame_velocity_derivatives_impl
                = [](B& b, int frame, ReferenceFrame reference, std::uintptr_t stream,
                      nb::handle out) {
                      const cudaStream_t cuda_stream = to_stream(stream);
                      const DeviceGuard device_guard(b.model.device_id);
                      const auto lock = b.lock_call();
                      const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, cuda_stream);
                      const std::size_t dims = b.nv() * 6;
                      nb::object dv_dq = outputs.tensor(0, dims);
                      nb::object dv_dv = outputs.tensor(1, dims);
                      cu::frame_velocity_derivatives(b.model.device, b.batch, frame,
                          cuda_tensor_data<T>(dv_dq), cuda_tensor_data<T>(dv_dv), reference,
                          cuda_stream);
                      return nb::make_tuple(dv_dq, dv_dv);
                  };
            m.def("frame_velocity_derivatives_cuda", frame_velocity_derivatives_impl, "batch"_a,
                "frame"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Dense velocity derivatives (dV/dq, dV/dv) of a registered frame at the uploaded q "
                "and v, each (batch, nv * 6) with columns contiguous.");
            m.def(
                "frame_velocity_derivatives_cuda",
                [=](DM& model, nb::handle q, nb::handle v, int frame, ReferenceFrame reference,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } }, { }, out, stream);
                    return frame_velocity_derivatives_impl(b, frame, reference, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "frame"_a, "reference"_a = local, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Dense velocity derivatives (dV/dq, dV/dv) of a registered frame, each (batch, "
                "nv * 6) with columns contiguous. Given a DeviceModel and the tensors q, v (read "
                "in place), with no copy in or out; computed in a batch the DeviceModel keeps per "
                "batch size.");
            m.def(
                "center_of_mass_jacobian_time_derivative_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::center_of_mass_jacobian_time_derivative);
                    cu::center_of_mass_jacobian_time_derivative(
                        b.model.device, b.batch, cuda_stream);
                    return arrays.result(0);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The time derivative of the center-of-mass Jacobian at the uploaded q and v, a "
                "fresh CUDA (batch, nv * 3) tensor with columns contiguous.");
            // Body states as tensors: computed, then written robot-major straight into the output.
            m.def(
                "forward_kinematics_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object pose = outputs.tensor(0, b.bodies() * 12);
                    cu::forward_kinematics(b.model.device, b.batch, cuda_stream);
                    cu::body_states(b.model.device, b.batch, cuda_tensor_data<T>(pose),
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr), ReferenceFrame::Local,
                        cuda_stream);
                    return pose;
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The body poses of the uploaded q, a fresh CUDA (batch, num_bodies * 12) tensor: "
                "per body the rotation row-major, then the translation.");
            m.def(
                "forward_velocities_cuda",
                [](B& b, ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object velocity = outputs.tensor(0, b.bodies() * 6);
                    cu::forward_velocities(b.model.device, b.batch, cuda_stream);
                    cu::body_states(b.model.device, b.batch, static_cast<T*>(nullptr),
                        cuda_tensor_data<T>(velocity), static_cast<T*>(nullptr), reference,
                        cuda_stream);
                    return velocity;
                },
                "batch"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The body spatial velocities of the uploaded q and v in `reference`, a fresh CUDA "
                "(batch, num_bodies * 6) tensor, angular first.");
            m.def(
                "forward_accelerations_cuda",
                [](B& b, ReferenceFrame reference, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object acceleration = outputs.tensor(0, b.bodies() * 6);
                    cu::forward_accelerations(b.model.device, b.batch, cuda_stream);
                    cu::body_states(b.model.device, b.batch, static_cast<T*>(nullptr),
                        static_cast<T*>(nullptr), cuda_tensor_data<T>(acceleration), reference,
                        cuda_stream);
                    return acceleration;
                },
                "batch"_a, "reference"_a = local, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The body spatial accelerations of the uploaded q, v and a in `reference`, a fresh "
                "CUDA (batch, num_bodies * 6) tensor, angular first.");
            m.def(
                "centroidal_map_cuda",
                [](B& b, bool velocity, std::uintptr_t stream, nb::handle out) -> nb::object {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, velocity ? 3 : 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object map = outputs.tensor(0, b.nv() * 6);
                    if (!velocity) {
                        cu::centroidal_map_columns(b.model.device, b.batch,
                            cuda_tensor_data<T>(map), static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), cuda_stream);
                        return map;
                    }
                    nb::object inertia = outputs.tensor(1, 36);
                    nb::object momentum = outputs.tensor(2, 6);
                    cu::centroidal_map_columns(b.model.device, b.batch, cuda_tensor_data<T>(map),
                        static_cast<T*>(nullptr), cuda_tensor_data<T>(inertia), cuda_stream);
                    cu::centroidal_momentum(
                        b.model.device, b.batch, cuda_tensor_data<T>(momentum), cuda_stream);
                    return nb::make_tuple(map, inertia, momentum);
                },
                "batch"_a, nb::kw_only(), "velocity"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The centroidal map of the uploaded q, a fresh CUDA (batch, nv * 6) tensor with "
                "columns contiguous; with velocity=True (map, the (batch, 36) inertia at the "
                "center of mass, the (batch, 6) momentum at the uploaded v).");
            m.def(
                "centroidal_map_time_variation_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object rate = outputs.tensor(0, b.nv() * 6);
                    cu::centroidal_map_columns(b.model.device, b.batch, static_cast<T*>(nullptr),
                        cuda_tensor_data<T>(rate), static_cast<T*>(nullptr), cuda_stream);
                    return rate;
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The centroidal map's time variation at the uploaded q and v, a fresh CUDA "
                "(batch, nv * 6) tensor with columns contiguous.");
            m.def(
                "centroidal_map_jvp_cuda",
                [](B& b, bool velocity, std::uintptr_t stream, nb::handle out) -> nb::object {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, velocity ? 6 : 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object map = outputs.tensor(0, b.nv() * 6);
                    nb::object dmap = outputs.tensor(velocity ? 3 : 1, b.nv() * 6);
                    if (!velocity) {
                        cu::centroidal_map_jvp(b.model.device, b.batch, cuda_tensor_data<T>(map),
                            cuda_tensor_data<T>(dmap), static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), cuda_stream);
                        return nb::make_tuple(map, dmap);
                    }
                    nb::object inertia = outputs.tensor(1, 36);
                    nb::object momentum = outputs.tensor(2, 6);
                    nb::object dinertia = outputs.tensor(4, 36);
                    nb::object dmomentum = outputs.tensor(5, 6);
                    cu::centroidal_map_jvp(b.model.device, b.batch, cuda_tensor_data<T>(map),
                        cuda_tensor_data<T>(dmap), cuda_tensor_data<T>(inertia),
                        cuda_tensor_data<T>(dinertia), cuda_stream);
                    cu::centroidal_momentum_jvp(b.model.device, b.batch,
                        cuda_tensor_data<T>(momentum), cuda_tensor_data<T>(dmomentum), cuda_stream);
                    return nb::make_tuple(nb::make_tuple(map, inertia, momentum),
                        nb::make_tuple(dmap, dinertia, dmomentum));
                },
                "batch"_a, nb::kw_only(), "velocity"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(map, dmap) of the uploaded q along the uploaded dq, each (batch, nv * 6); with "
                "velocity=True ((map, inertia, momentum), their tangents) of "
                "centroidal_map_cuda(velocity=True) along the uploaded dq and dv.");
            m.def(
                "centroidal_dynamics_derivatives_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 4, b.robots(), b.model.device_id, to_stream(stream));
                    const std::size_t dims = b.nv() * 6;
                    nb::object dh_dq = outputs.tensor(0, dims);
                    nb::object dhdot_dq = outputs.tensor(1, dims);
                    nb::object dhdot_dv = outputs.tensor(2, dims);
                    nb::object dhdot_da = outputs.tensor(3, dims);
                    cu::centroidal_dynamics_derivatives(b.model.device, b.batch,
                        cuda_tensor_data<T>(dh_dq), cuda_tensor_data<T>(dhdot_dq),
                        cuda_tensor_data<T>(dhdot_dv), cuda_tensor_data<T>(dhdot_da), cuda_stream);
                    return nb::make_tuple(dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dh_dq, dhdot_dq, dhdot_dv, dhdot_da) of the uploaded q, v and a, each a fresh "
                "CUDA (batch, nv * 6) tensor.");
            const auto generalized_gravity_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                cu::generalized_gravity(b.model.device, b.batch, cuda_stream);
                return arrays.result(0);
            };
            m.def("generalized_gravity_cuda", generalized_gravity_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "g(q) of the uploaded q, a fresh CUDA (batch, nv) tensor.");
            m.def(
                "generalized_gravity_cuda",
                [=](DM& model, nb::handle q, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::tau } }, out, stream);
                    return generalized_gravity_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "g(q) of the uploaded q, a fresh CUDA (batch, nv) tensor. "
                "Given a DeviceModel and the tensors q (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto generalized_gravity_jvp_impl = [](B& b, std::uintptr_t stream,
                                                          nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_jvp_dtau);
                cu::generalized_gravity_jvp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1));
            };
            m.def("generalized_gravity_jvp_cuda", generalized_gravity_jvp_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(g, dg) along the dq uploaded via upload_tangents_cuda.");
            m.def(
                "generalized_gravity_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, CudaOut2<T> dg, std::uintptr_t stream,
                    nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dg, "dg");
                    auto group = articulus::TangentGroup<T>(count).with_dq(dq.data());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::generalized_gravity_jvp(device, batch, group, dg.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dg"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(), "Multi-tangent generalized_gravity JVP.");
            m.def(
                "generalized_gravity_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle dq, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dq, dq } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_jvp_dtau } }, out,
                        stream);
                    return generalized_gravity_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(g, dg) along the dq uploaded via upload_tangents_cuda. "
                "Given a DeviceModel and the tensors q, dq (read in place), with no copy in or "
                "out; computed in a batch the DeviceModel keeps per batch size.");
            const auto generalized_gravity_vjp_impl = [](B& b, std::uintptr_t stream,
                                                          nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::tau);
                arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                cu::generalized_gravity_vjp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1));
            };
            m.def("generalized_gravity_vjp_cuda", generalized_gravity_vjp_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(g, q_bar) for the cotangent uploaded via upload_cotangents_cuda(tau_bar=...).");
            m.def(
                "generalized_gravity_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle y_bar, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::tau_bar, y_bar } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_vjp_q_bar } }, out,
                        stream);
                    return generalized_gravity_vjp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "y_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(g, q_bar) for the cotangent uploaded via upload_cotangents_cuda(tau_bar=...). "
                "Given a DeviceModel and the tensors q, y_bar (read in place), with no copy in or "
                "out; computed in a batch the DeviceModel keeps per batch size.");
            const auto potential_energy_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                nb::object energy = outputs.tensor(0, 1);
                cu::potential_energy(
                    b.model.device, b.batch, cuda_tensor_data<T>(energy), false, cuda_stream);
                return energy;
            };
            m.def("potential_energy_cuda", potential_energy_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "V of the uploaded q, a fresh CUDA (batch, 1) tensor.");
            m.def(
                "potential_energy_cuda",
                [=](DM& model, nb::handle q, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } }, { }, out, stream);
                    return potential_energy_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "V of the uploaded q, a fresh CUDA (batch, 1) tensor. "
                "Given a DeviceModel and the tensors q (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto potential_energy_vjp_impl = [](B& b, nb::handle energy_bar,
                                                       std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                nb::object energy = outputs.tensor(0, 1);
                cu::potential_energy(
                    b.model.device, b.batch, cuda_tensor_data<T>(energy), true, cuda_stream);
                nb::object q_bar = arrays.result(1);
                if (!energy_bar.is_none()) {
                    q_bar.attr("mul_")(energy_bar);
                }
                return nb::make_tuple(energy, q_bar);
            };
            m.def("potential_energy_vjp_cuda", potential_energy_vjp_impl, "batch"_a,
                "energy_bar"_a = nb::none(), nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(V, q_bar) of the uploaded q: a fresh CUDA (batch, 1) and (batch, nv) tensor, "
                "q_bar the gradient times the (batch, 1) energy_bar (ones when None).");
            m.def(
                "potential_energy_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle energy_bar, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 1, cu::BatchArray::rnea_vjp_q_bar } }, out, stream);
                    return potential_energy_vjp_impl(b, energy_bar, stream, call.out());
                },
                "model"_a, "q"_a, "energy_bar"_a = nb::none(), nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(V, q_bar) of the uploaded q: a fresh CUDA (batch, 1) and (batch, nv) tensor, "
                "q_bar the gradient times the (batch, 1) energy_bar (ones when None). "
                "Given a DeviceModel and the tensors q (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto potential_energy_jvp_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, cuda_stream);
                nb::object energy = outputs.tensor(0, 1);
                nb::object denergy = outputs.tensor(1, 1);
                cu::potential_energy_jvp(b.model.device, b.batch, cuda_tensor_data<T>(energy),
                    cuda_tensor_data<T>(denergy), cuda_stream);
                return nb::make_tuple(energy, denergy);
            };
            m.def("potential_energy_jvp_cuda", potential_energy_jvp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(V, dV) of the uploaded q along dq, each a CUDA (batch, 1) tensor.");
            m.def(
                "potential_energy_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle dq, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dq, dq } }, { }, out, stream);
                    return potential_energy_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(V, dV) of potential energy along dq, each a CUDA (batch, 1) tensor. "
                "Given a DeviceModel and the tensors q, dq (read in place), with no copy in or "
                "out; computed in a batch the DeviceModel keeps per batch size.");
            const auto kinetic_energy_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                nb::object energy = outputs.tensor(0, 1);
                cu::kinetic_energy(
                    b.model.device, b.batch, cuda_tensor_data<T>(energy), false, cuda_stream);
                return energy;
            };
            m.def("kinetic_energy_cuda", kinetic_energy_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "T of the uploaded q and v, a fresh CUDA (batch, 1) tensor.");
            m.def(
                "kinetic_energy_cuda",
                [=](DM& model, nb::handle q, nb::handle v, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } }, { }, out, stream);
                    return kinetic_energy_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "T of the uploaded q and v, a fresh CUDA (batch, 1) tensor. "
                "Given a DeviceModel and the tensors q, v (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto kinetic_energy_vjp_impl = [](B& b, nb::handle energy_bar,
                                                     std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(1, cu::BatchArray::rnea_vjp_q_bar);
                arrays.output(2, cu::BatchArray::rnea_vjp_v_bar);
                nb::object energy = outputs.tensor(0, 1);
                cu::kinetic_energy(
                    b.model.device, b.batch, cuda_tensor_data<T>(energy), true, cuda_stream);
                nb::object q_bar = arrays.result(1);
                nb::object v_bar = arrays.result(2);
                if (!energy_bar.is_none()) {
                    q_bar.attr("mul_")(energy_bar);
                    v_bar.attr("mul_")(energy_bar);
                }
                return nb::make_tuple(energy, q_bar, v_bar);
            };
            m.def("kinetic_energy_vjp_cuda", kinetic_energy_vjp_impl, "batch"_a,
                "energy_bar"_a = nb::none(), nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(T, q_bar, v_bar) of the uploaded q and v: a fresh CUDA (batch, 1) and two "
                "(batch, nv) tensors, the gradients times the (batch, 1) energy_bar (ones when "
                "None).");
            m.def(
                "kinetic_energy_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle energy_bar,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } },
                        { { 1, cu::BatchArray::rnea_vjp_q_bar },
                            { 2, cu::BatchArray::rnea_vjp_v_bar } },
                        out, stream);
                    return kinetic_energy_vjp_impl(b, energy_bar, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "energy_bar"_a = nb::none(), nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(T, q_bar, v_bar) of the uploaded q and v: a fresh CUDA (batch, 1) and two "
                "(batch, nv) tensors, the gradients times the (batch, 1) energy_bar (ones when "
                "None). "
                "Given a DeviceModel and the tensors q, v (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto kinetic_energy_jvp_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, cuda_stream);
                nb::object energy = outputs.tensor(0, 1);
                nb::object denergy = outputs.tensor(1, 1);
                cu::kinetic_energy_jvp(b.model.device, b.batch, cuda_tensor_data<T>(energy),
                    cuda_tensor_data<T>(denergy), cuda_stream);
                return nb::make_tuple(energy, denergy);
            };
            m.def("kinetic_energy_jvp_cuda", kinetic_energy_jvp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(T, dT) of the uploaded q and v along (dq, dv), each a CUDA (batch, 1) tensor.");
            m.def(
                "kinetic_energy_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle dq, nb::handle dv,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::dq, dq }, { cu::BatchArray::dv, dv } },
                        { }, out, stream);
                    return kinetic_energy_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(T, dT) of kinetic energy along (dq, dv), each a CUDA (batch, 1) tensor. "
                "Given a DeviceModel and the tensors q, v, dq, dv (read in place), with no copy "
                "in or out; computed in a batch the DeviceModel keeps per batch size.");
            m.def(
                "coriolis_matrix_jvp_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object C = outputs.tensor(0, b.nv() * b.nv());
                    nb::object dC = outputs.tensor(1, b.nv() * b.nv());
                    cu::coriolis_matrix_jvp(b.model.device, b.batch, cuda_tensor_data<T>(C),
                        cuda_tensor_data<T>(dC), cuda_stream);
                    return nb::make_tuple(C, dC);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(C, dC): the Coriolis matrix of the uploaded q and v and its tangent along the dq "
                "and dv uploaded via upload_tangents_cuda, fresh CUDA (batch, nv * nv) tensors.");
            m.def(
                "coriolis_matrix_vjp_cuda",
                [](B& b, const CudaIn2<T>& C_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    cu::coriolis_matrix_vjp(b.model.device, b.batch, C_bar.data(), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1));
                },
                "batch"_a, "C_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar) of a (batch, nv * nv) cotangent on the Coriolis matrix, fresh CUDA "
                "(batch, nv) tensors.");
            m.def(
                "centroidal_map_vjp_cuda",
                [](B& b, const std::optional<CudaIn2<T>>& map_bar,
                    const std::optional<CudaIn2<T>>& inertia_bar,
                    const std::optional<CudaIn2<T>>& momentum_bar, std::uintptr_t stream,
                    nb::handle out) -> nb::object {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(out, momentum_bar ? 2 : 1, b.robots(),
                        b.model.device_id, to_stream(stream));
                    // Without momentum_bar, q_bar in place (bound); with it, two passes share the
                    // batch's q_bar, so the results are copied out.
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    if (!momentum_bar) {
                        arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    }
                    cu::centroidal_map_vjp(b.model.device, b.batch,
                        map_bar ? map_bar->data() : nullptr,
                        inertia_bar ? inertia_bar->data() : nullptr, cuda_stream);
                    if (!momentum_bar) {
                        return arrays.result(0);
                    }
                    nb::object q_bar
                        = outputs.to_batch(0, b.batch.rnea_vjp_q_bar_device(), b.nv(), cuda_stream);
                    nb::object momentum
                        = new_cuda_tensor<T>(b.robots(), 6, b.model.device_id, cuda_stream);
                    cu::centroidal_momentum_vjp(b.model.device, b.batch, momentum_bar->data(),
                        cuda_tensor_data<T>(momentum), cuda_stream);
                    nb::object momentum_q_bar
                        = new_cuda_tensor<T>(b.robots(), b.nv(), b.model.device_id, cuda_stream);
                    copy_rows(cuda_tensor_data<T>(momentum_q_bar), b.batch.rnea_vjp_q_bar_device(),
                        static_cast<int>(b.nv()), static_cast<int>(b.robots()), cuda_stream);
                    q_bar.attr("add_")(momentum_q_bar);
                    return nb::make_tuple(q_bar,
                        outputs.to_batch(1, b.batch.rnea_vjp_v_bar_device(), b.nv(), cuda_stream));
                },
                "batch"_a, "map_bar"_a.none(), nb::kw_only(), "inertia_bar"_a = nb::none(),
                "momentum_bar"_a = nb::none(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "q_bar, a fresh CUDA (batch, nv) tensor, for a (batch, nv * 6) cotangent on the "
                "centroidal map and a (batch, 36) one on the inertia at the center of mass; with "
                "a (batch, 6) momentum_bar, (q_bar, v_bar) of centroidal_map_cuda(velocity=True) "
                "at the uploaded q and v. Any cotangent may be None.");
            m.def(
                "centroidal_map_time_variation_vjp_cuda",
                [](B& b, const CudaIn2<T>& map_rate_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    cu::centroidal_map_time_variation_vjp(
                        b.model.device, b.batch, map_rate_bar.data(), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1));
                },
                "batch"_a, "map_rate_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar), fresh CUDA (batch, nv) tensors, for a (batch, nv * 6) cotangent "
                "on the centroidal map's time variation at the uploaded q and v.");
            m.def(
                "centroidal_map_time_variation_jvp_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object rate = outputs.tensor(0, b.nv() * 6);
                    nb::object drate = outputs.tensor(1, b.nv() * 6);
                    cu::centroidal_map_time_variation_jvp(b.model.device, b.batch,
                        cuda_tensor_data<T>(rate), cuda_tensor_data<T>(drate), cuda_stream);
                    return nb::make_tuple(rate, drate);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(dA, its tangent): the centroidal map's time variation at the uploaded q and v "
                "and its tangent along the dq and dv uploaded via upload_tangents_cuda, fresh CUDA "
                "(batch, nv * 6) tensors.");
            m.def(
                "center_of_mass_jacobian_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object J = outputs.tensor(0, b.nv() * 3);
                    J.attr("zero_")();
                    cu::center_of_mass_jacobian_jvp(b.model.device, b.batch, cuda_tensor_data<T>(J),
                        static_cast<T*>(nullptr), cuda_stream);
                    return J;
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The center-of-mass Jacobian, (batch, nv * 3) with columns contiguous.");
            m.def(
                "center_of_mass_jacobian_jvp_cuda",
                [](B& b, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object J = outputs.tensor(0, b.nv() * 3);
                    nb::object dJ = outputs.tensor(1, b.nv() * 3);
                    J.attr("zero_")();
                    dJ.attr("zero_")();
                    cu::center_of_mass_jacobian_jvp(b.model.device, b.batch, cuda_tensor_data<T>(J),
                        cuda_tensor_data<T>(dJ), cuda_stream);
                    return nb::make_tuple(J, dJ);
                },
                "batch"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "The center-of-mass Jacobian and its tangent along the uploaded dq, each (batch, "
                "nv * 3) with columns contiguous.");
            m.def(
                "frame_jacobian_jvp_group_cuda",
                [=](B& b, int frame, const CudaIn2<T>& dq, int count, ReferenceFrame reference,
                    std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    nb::object J = new_cuda_tensor<T>(
                        b.robots(), b.nv() * 6, b.model.device_id, cuda_stream);
                    nb::object dJ
                        = new_cuda_tensor<T>(rows, b.nv() * 6, b.model.device_id, cuda_stream);
                    J.attr("zero_")();
                    dJ.attr("zero_")();
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    cu::frame_jacobian_jvp(b.model.device, b.batch, frame, tangents,
                        cuda_tensor_data<T>(J), cuda_tensor_data<T>(dJ), reference, cuda_stream);
                    return nb::make_tuple(J, dJ);
                },
                "batch"_a, "frame"_a, "dq"_a, "count"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                "Multi-tangent JVP of frame_jacobian (single frame) on CUDA.");
            m.def(
                "frames_jacobian_jvp_group_cuda",
                [=](B& b, const std::vector<int>& frames, const CudaIn2<T>& dq, int count,
                    ReferenceFrame reference, std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const std::size_t fcount = frames.size();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    nb::object J = new_cuda_tensor<T>(
                        b.robots(), fcount * b.nv() * 6, b.model.device_id, cuda_stream);
                    nb::object dJ = new_cuda_tensor<T>(
                        rows, fcount * b.nv() * 6, b.model.device_id, cuda_stream);
                    J.attr("zero_")();
                    dJ.attr("zero_")();
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    cu::frame_jacobian_jvp(b.model.device, b.batch, frames, tangents,
                        cuda_tensor_data<T>(J), cuda_tensor_data<T>(dJ), reference, cuda_stream);
                    return nb::make_tuple(J, dJ);
                },
                "batch"_a, "frames"_a, "dq"_a, "count"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                "Multi-tangent JVP of frame_jacobian (multi-frame) on CUDA.");
            m.def(
                "body_jacobian_jvp_group_cuda",
                [=](B& b, int body, const CudaIn2<T>& dq, int count, ReferenceFrame reference,
                    std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    nb::object J = new_cuda_tensor<T>(
                        b.robots(), b.nv() * 6, b.model.device_id, cuda_stream);
                    nb::object dJ
                        = new_cuda_tensor<T>(rows, b.nv() * 6, b.model.device_id, cuda_stream);
                    J.attr("zero_")();
                    dJ.attr("zero_")();
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    cu::body_jacobian_jvp(b.model.device, b.batch, body, tangents,
                        cuda_tensor_data<T>(J), cuda_tensor_data<T>(dJ), reference, cuda_stream);
                    return nb::make_tuple(J, dJ);
                },
                "batch"_a, "body"_a, "dq"_a, "count"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                "Multi-tangent JVP of body_jacobian (single body) on CUDA.");
            m.def(
                "bodies_jacobian_jvp_group_cuda",
                [=](B& b, const std::vector<int>& bodies, const CudaIn2<T>& dq, int count,
                    ReferenceFrame reference, std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const std::size_t bcount = bodies.size();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    nb::object J = new_cuda_tensor<T>(
                        b.robots(), bcount * b.nv() * 6, b.model.device_id, cuda_stream);
                    nb::object dJ = new_cuda_tensor<T>(
                        rows, bcount * b.nv() * 6, b.model.device_id, cuda_stream);
                    J.attr("zero_")();
                    dJ.attr("zero_")();
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    cu::body_jacobian_jvp(b.model.device, b.batch, bodies, tangents,
                        cuda_tensor_data<T>(J), cuda_tensor_data<T>(dJ), reference, cuda_stream);
                    return nb::make_tuple(J, dJ);
                },
                "batch"_a, "bodies"_a, "dq"_a, "count"_a, nb::kw_only(),
                "reference"_a = ReferenceFrame::Local, "stream"_a = 0,
                "Multi-tangent JVP of body_jacobian (multi-body) on CUDA.");
            m.def(
                "center_of_mass_jacobian_jvp_group_cuda",
                [=](B& b, const CudaIn2<T>& dq, int count, std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    nb::object J = new_cuda_tensor<T>(
                        b.robots(), b.nv() * 3, b.model.device_id, cuda_stream);
                    nb::object dJ
                        = new_cuda_tensor<T>(rows, b.nv() * 3, b.model.device_id, cuda_stream);
                    J.attr("zero_")();
                    dJ.attr("zero_")();
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    cu::center_of_mass_jacobian_jvp(b.model.device, b.batch, tangents,
                        cuda_tensor_data<T>(J), cuda_tensor_data<T>(dJ), cuda_stream);
                    return nb::make_tuple(J, dJ);
                },
                "batch"_a, "dq"_a, "count"_a, nb::kw_only(), "stream"_a = 0,
                "Multi-tangent JVP of center_of_mass_jacobian on CUDA.");
            m.def(
                "coriolis_matrix_jvp_group_cuda",
                [=](B& b, const CudaIn2<T>& dq, const CudaIn2<T>& dv, int count,
                    std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    nb::object C = new_cuda_tensor<T>(
                        b.robots(), b.nv() * b.nv(), b.model.device_id, cuda_stream);
                    nb::object dC
                        = new_cuda_tensor<T>(rows, b.nv() * b.nv(), b.model.device_id, cuda_stream);
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    tangents.dv = dv.data();
                    cu::coriolis_matrix_jvp(b.model.device, b.batch, tangents,
                        cuda_tensor_data<T>(C), cuda_tensor_data<T>(dC), cuda_stream);
                    return nb::make_tuple(C, dC);
                },
                "batch"_a, "dq"_a, "dv"_a, "count"_a, nb::kw_only(), "stream"_a = 0,
                "Multi-tangent JVP of coriolis_matrix on CUDA.");
            m.def(
                "centroidal_map_time_variation_jvp_group_cuda",
                [=](B& b, const CudaIn2<T>& dq, const CudaIn2<T>& dv, int count,
                    std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dv, "dv");
                    nb::object rate = new_cuda_tensor<T>(
                        b.robots(), b.nv() * 6, b.model.device_id, cuda_stream);
                    nb::object drate
                        = new_cuda_tensor<T>(rows, b.nv() * 6, b.model.device_id, cuda_stream);
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    tangents.dv = dv.data();
                    cu::centroidal_map_time_variation_jvp(b.model.device, b.batch, tangents,
                        cuda_tensor_data<T>(rate), cuda_tensor_data<T>(drate), cuda_stream);
                    return nb::make_tuple(rate, drate);
                },
                "batch"_a, "dq"_a, "dv"_a, "count"_a, nb::kw_only(), "stream"_a = 0,
                "Multi-tangent JVP of centroidal_map_time_variation on CUDA.");
            m.def(
                "centroidal_map_jvp_group_cuda",
                [=](B& b, const CudaIn2<T>& dq, const std::optional<CudaIn2<T>>& dv, int count,
                    bool state, std::uintptr_t stream) -> nb::object {
                    require(count >= 1, "tangent_group must be >= 1");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    nb::object map = new_cuda_tensor<T>(
                        b.robots(), b.nv() * 6, b.model.device_id, cuda_stream);
                    nb::object dmap
                        = new_cuda_tensor<T>(rows, b.nv() * 6, b.model.device_id, cuda_stream);
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    if (!state) {
                        cu::centroidal_map_jvp(b.model.device, b.batch, tangents,
                            cuda_tensor_data<T>(map), cuda_tensor_data<T>(dmap),
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr), cuda_stream);
                        return nb::make_tuple(map, dmap);
                    }
                    if (dv) {
                        check_group_2d(b, rows, b.nv(), *dv, "dv");
                    }
                    nb::object inertia
                        = new_cuda_tensor<T>(b.robots(), 36, b.model.device_id, cuda_stream);
                    nb::object dinertia
                        = new_cuda_tensor<T>(rows, 36, b.model.device_id, cuda_stream);
                    nb::object momentum
                        = new_cuda_tensor<T>(b.robots(), 6, b.model.device_id, cuda_stream);
                    nb::object dmomentum
                        = new_cuda_tensor<T>(rows, 6, b.model.device_id, cuda_stream);
                    cu::centroidal_map_jvp(b.model.device, b.batch, tangents,
                        cuda_tensor_data<T>(map), cuda_tensor_data<T>(dmap),
                        cuda_tensor_data<T>(inertia), cuda_tensor_data<T>(dinertia), cuda_stream);
                    tangents.dv = dv ? dv->data() : nullptr;
                    cu::centroidal_momentum_jvp(b.model.device, b.batch, tangents,
                        cuda_tensor_data<T>(momentum), cuda_tensor_data<T>(dmomentum), cuda_stream);
                    return nb::make_tuple(nb::make_tuple(map, inertia, momentum),
                        nb::make_tuple(dmap, dinertia, dmomentum));
                },
                "batch"_a, "dq"_a, nb::arg("dv").none(), "count"_a, nb::kw_only(),
                "state"_a = false, "stream"_a = 0,
                "Multi-tangent JVP of centroidal_map (with optional state) on CUDA.");
            m.def(
                "center_of_mass_jacobian_vjp_cuda",
                [](B& b, const CudaIn2<T>& jacobian_bar, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    cu::center_of_mass_jacobian_vjp(
                        b.model.device, b.batch, jacobian_bar.data(), cuda_stream);
                    return arrays.result(0);
                },
                "batch"_a, "jacobian_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The q cotangent of the center-of-mass Jacobian, a fresh CUDA (batch, nv) tensor.");
            const auto center_of_mass_impl
                = [](B& b, bool velocity, bool acceleration, std::uintptr_t stream,
                      nb::handle out) -> nb::object {
                require(!acceleration || velocity, "the acceleration needs the velocity too");
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const int level = acceleration ? 2 : velocity ? 1 : 0;
                const Outputs<T> outputs(
                    out, level + 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::center_of_mass);
                arrays.output(1, cu::BatchArray::center_of_mass_velocity);
                arrays.output(2, cu::BatchArray::center_of_mass_acceleration);
                cu::center_of_mass(b.model.device, b.batch, level, cuda_stream);
                nb::object com = arrays.result(0);
                if (level == 0) {
                    return com;
                }
                nb::object com_velocity = arrays.result(1);
                if (level == 1) {
                    return nb::make_tuple(com, com_velocity);
                }
                return nb::make_tuple(com, com_velocity, arrays.result(2));
            };
            m.def("center_of_mass_cuda", center_of_mass_impl, "batch"_a, nb::kw_only(),
                "velocity"_a = false, "acceleration"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The center of mass of the state uploaded via upload_cuda, a fresh CUDA (batch, 3) "
                "tensor; with velocity=True (com, its velocity), with acceleration=True as well "
                "(com, velocity, acceleration) of the uploaded q, v and a.");
            m.def(
                "center_of_mass_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle a, std::uintptr_t stream,
                    nb::handle out) -> nb::object {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::initializer_list<std::pair<cu::BatchArray, nb::handle>> inputs {
                        { cu::BatchArray::q, q }, { cu::BatchArray::v, v }, { cu::BatchArray::a, a }
                    };
                    if (!a.is_none()) {
                        const ScratchCall<T> call(b, inputs,
                            { { 0, cu::BatchArray::center_of_mass },
                                { 1, cu::BatchArray::center_of_mass_velocity },
                                { 2, cu::BatchArray::center_of_mass_acceleration } },
                            out, stream);
                        return center_of_mass_impl(b, true, true, stream, call.out());
                    }
                    if (!v.is_none()) {
                        const ScratchCall<T> call(b, inputs,
                            { { 0, cu::BatchArray::center_of_mass },
                                { 1, cu::BatchArray::center_of_mass_velocity } },
                            out, stream);
                        return center_of_mass_impl(b, true, false, stream, call.out());
                    }
                    const ScratchCall<T> call(
                        b, inputs, { { 0, cu::BatchArray::center_of_mass } }, out, stream);
                    return center_of_mass_impl(b, false, false, stream, call.out());
                },
                "model"_a, "q"_a, nb::arg("v").none() = nb::none(),
                nb::arg("a").none() = nb::none(), nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "The center of mass of the given q, a (batch, 3) tensor; with v, (com, its "
                "velocity), with v and a as well (com, velocity, acceleration). Given a "
                "DeviceModel "
                "and the tensors (read in place), with no copy in or out; computed in a batch the "
                "DeviceModel keeps per batch size.");

            const auto center_of_mass_jvp_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 2, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::center_of_mass);
                arrays.output(1, cu::BatchArray::center_of_mass_velocity);
                cu::center_of_mass_jvp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1));
            };
            m.def("center_of_mass_jvp_cuda", center_of_mass_jvp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(com, dcom), each a fresh CUDA (batch, 3) tensor: the center of mass and its "
                "tangent J_com(q) dq along the dq uploaded via upload_tangents_cuda.");
            m.def(
                "center_of_mass_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle dq, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dq, dq } },
                        { { 0, cu::BatchArray::center_of_mass },
                            { 1, cu::BatchArray::center_of_mass_velocity } },
                        out, stream);
                    return center_of_mass_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(com, dcom), each a fresh CUDA (batch, 3) tensor: the center of mass and its "
                "tangent J_com(q) dq along the dq uploaded via upload_tangents_cuda. "
                "Given a DeviceModel and the tensors q, dq (read in place), with no copy in or "
                "out; computed in a batch the DeviceModel keeps per batch size.");
            m.def(
                "center_of_mass_jvp_group_cuda",
                [=](B& b, const CudaIn2<T>& dq, const std::optional<CudaIn2<T>>& dv,
                    const std::optional<CudaIn2<T>>& da, int count, int level,
                    std::uintptr_t stream) -> nb::object {
                    require(count >= 1, "tangent_group must be >= 1");
                    require(level >= 0 && level <= 2, "level must be 0, 1, or 2");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    if (dv) {
                        check_group_2d(b, rows, b.nv(), *dv, "dv");
                    }
                    if (da) {
                        check_group_2d(b, rows, b.nv(), *da, "da");
                    }
                    articulus::TangentGroup<T> tangents;
                    tangents.count = count;
                    tangents.dq = dq.data();
                    tangents.dv = dv ? dv->data() : nullptr;
                    tangents.da = da ? da->data() : nullptr;
                    nb::object com
                        = new_cuda_tensor<T>(b.robots(), 3, b.model.device_id, cuda_stream);
                    nb::object dcom = new_cuda_tensor<T>(rows, 3, b.model.device_id, cuda_stream);
                    if (level == 0) {
                        cu::center_of_mass_jvp(b.model.device, b.batch, tangents,
                            cuda_tensor_data<T>(com), cuda_tensor_data<T>(dcom),
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr), cuda_stream);
                        return nb::make_tuple(com, dcom);
                    }
                    nb::object vel
                        = new_cuda_tensor<T>(b.robots(), 3, b.model.device_id, cuda_stream);
                    nb::object dvel = new_cuda_tensor<T>(rows, 3, b.model.device_id, cuda_stream);
                    if (level == 1) {
                        cu::center_of_mass_jvp(b.model.device, b.batch, tangents,
                            cuda_tensor_data<T>(com), cuda_tensor_data<T>(dcom),
                            cuda_tensor_data<T>(vel), cuda_tensor_data<T>(dvel),
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr), cuda_stream);
                        return nb::make_tuple(nb::make_tuple(com, vel), nb::make_tuple(dcom, dvel));
                    }
                    nb::object acc
                        = new_cuda_tensor<T>(b.robots(), 3, b.model.device_id, cuda_stream);
                    nb::object dacc = new_cuda_tensor<T>(rows, 3, b.model.device_id, cuda_stream);
                    cu::center_of_mass_jvp(b.model.device, b.batch, tangents,
                        cuda_tensor_data<T>(com), cuda_tensor_data<T>(dcom),
                        cuda_tensor_data<T>(vel), cuda_tensor_data<T>(dvel),
                        cuda_tensor_data<T>(acc), cuda_tensor_data<T>(dacc), cuda_stream);
                    return nb::make_tuple(
                        nb::make_tuple(com, vel, acc), nb::make_tuple(dcom, dvel, dacc));
                },
                "batch"_a, "dq"_a, nb::arg("dv").none(), nb::arg("da").none(), "count"_a,
                nb::kw_only(), "level"_a = 0, "stream"_a = 0,
                "Fused multi-tangent JVP of center_of_mass(q[, v[, a]]) on CUDA.");
            const auto center_of_mass_vjp_impl = [](B& b, const CudaIn2<T>& com_bar,
                                                     std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                cu::center_of_mass_vjp(b.model.device, b.batch, com_bar.data(), cuda_stream);
                return arrays.result(0);
            };
            m.def("center_of_mass_vjp_cuda", center_of_mass_vjp_impl, "batch"_a, "com_bar"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "J_com(q)^T com_bar for a CUDA (batch, 3) cotangent, a fresh CUDA (batch, nv) "
                "tensor.");
            m.def(
                "center_of_mass_vjp_cuda",
                [=](DM& model, nb::handle q, const CudaIn2<T>& com_bar, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b, { { cu::BatchArray::q, q } },
                        { { 0, cu::BatchArray::rnea_vjp_q_bar } }, out, stream);
                    return center_of_mass_vjp_impl(b, com_bar, stream, call.out());
                },
                "model"_a, "q"_a, "com_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "J_com(q)^T com_bar for a CUDA (batch, 3) cotangent, a fresh CUDA (batch, nv) "
                "tensor. "
                "Given a DeviceModel and the tensors q (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto center_of_mass_velocity_vjp_impl =
                [](B& b, const std::optional<CudaIn2<T>>& com_bar,
                    const std::optional<CudaIn2<T>>& velocity_bar, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    if (com_bar) {
                        require(com_bar->shape(0) == b.robots() && com_bar->shape(1) == 3,
                            "com_bar must be (batch, 3)");
                    }
                    if (velocity_bar) {
                        require(velocity_bar->shape(0) == b.robots() && velocity_bar->shape(1) == 3,
                            "velocity_bar must be (batch, 3)");
                    }
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    cu::center_of_mass_velocity_vjp(b.model.device, b.batch,
                        com_bar ? com_bar->data() : nullptr,
                        velocity_bar ? velocity_bar->data() : nullptr, cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1));
                };
            m.def("center_of_mass_velocity_vjp_cuda", center_of_mass_velocity_vjp_impl, "batch"_a,
                "com_bar"_a = nb::none(), "velocity_bar"_a = nb::none(), nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar) cotangents of (com, com_velocity) on CUDA.");
            m.def(
                "center_of_mass_velocity_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, const std::optional<CudaIn2<T>>& com_bar,
                    const std::optional<CudaIn2<T>>& velocity_bar, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v } },
                        { { 0, cu::BatchArray::rnea_vjp_q_bar },
                            { 1, cu::BatchArray::rnea_vjp_v_bar } },
                        out, stream);
                    return center_of_mass_velocity_vjp_impl(
                        b, com_bar, velocity_bar, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "com_bar"_a = nb::none(), "velocity_bar"_a = nb::none(),
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar) cotangents of (com, com_velocity) on CUDA (DeviceModel overload).");
            const auto center_of_mass_acceleration_vjp_impl =
                [](B& b, const std::optional<CudaIn2<T>>& com_bar,
                    const std::optional<CudaIn2<T>>& velocity_bar,
                    const std::optional<CudaIn2<T>>& acceleration_bar, std::uintptr_t stream,
                    nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    if (com_bar) {
                        require(com_bar->shape(0) == b.robots() && com_bar->shape(1) == 3,
                            "com_bar must be (batch, 3)");
                    }
                    if (velocity_bar) {
                        require(velocity_bar->shape(0) == b.robots() && velocity_bar->shape(1) == 3,
                            "velocity_bar must be (batch, 3)");
                    }
                    if (acceleration_bar) {
                        require(acceleration_bar->shape(0) == b.robots()
                                && acceleration_bar->shape(1) == 3,
                            "acceleration_bar must be (batch, 3)");
                    }
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    arrays.output(2, cu::BatchArray::rnea_vjp_a_bar);
                    cu::center_of_mass_acceleration_vjp(b.model.device, b.batch,
                        com_bar ? com_bar->data() : nullptr,
                        velocity_bar ? velocity_bar->data() : nullptr,
                        acceleration_bar ? acceleration_bar->data() : nullptr, cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1), arrays.result(2));
                };
            m.def("center_of_mass_acceleration_vjp_cuda", center_of_mass_acceleration_vjp_impl,
                "batch"_a, "com_bar"_a = nb::none(), "velocity_bar"_a = nb::none(),
                "acceleration_bar"_a = nb::none(), nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar, a_bar) cotangents of (com, com_velocity, com_acceleration) on "
                "CUDA.");
            m.def(
                "center_of_mass_acceleration_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle a,
                    const std::optional<CudaIn2<T>>& com_bar,
                    const std::optional<CudaIn2<T>>& velocity_bar,
                    const std::optional<CudaIn2<T>>& acceleration_bar, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::a, a } },
                        { { 0, cu::BatchArray::rnea_vjp_q_bar },
                            { 1, cu::BatchArray::rnea_vjp_v_bar },
                            { 2, cu::BatchArray::rnea_vjp_a_bar } },
                        out, stream);
                    return center_of_mass_acceleration_vjp_impl(
                        b, com_bar, velocity_bar, acceleration_bar, stream, call.out());
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "com_bar"_a = nb::none(),
                "velocity_bar"_a = nb::none(), "acceleration_bar"_a = nb::none(), nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(q_bar, v_bar, a_bar) cotangents of (com, com_velocity, com_acceleration) on "
                "CUDA (DeviceModel overload).");
            m.def(
                "aba_vjp_cuda",
                [](B& b, nb::handle param_grads, std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    nb::object res = run_given<T>(
                        b, { },
                        { cu::BatchArray::a, cu::BatchArray::aba_vjp_tau_bar,
                            cu::BatchArray::aba_vjp_q_bar, cu::BatchArray::aba_vjp_v_bar },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (pgrads.active()) {
                                cu::aba_vjp(device, batch, pgrads.get(), s);
                            } else {
                                cu::aba_vjp(device, batch, s);
                            }
                        },
                        stream, out);
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, nb::kw_only(), nb::arg("param_grads").none() = nb::none(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to aba_cuda: (a, tau_bar, q_bar, v_bar[, "
                "param_grads]).");
            m.def(
                "aba_vjp_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle tau, nb::handle a_bar,
                    nb::handle external_forces, nb::handle param_grads, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    const cudaStream_t cuda_stream = to_stream(stream);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    nb::object res = run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::tau, tau }, { cu::BatchArray::a_bar, a_bar },
                            { cu::BatchArray::external_forces, external_forces } },
                        { cu::BatchArray::a, cu::BatchArray::aba_vjp_tau_bar,
                            cu::BatchArray::aba_vjp_q_bar, cu::BatchArray::aba_vjp_v_bar },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (pgrads.active()) {
                                cu::aba_vjp(device, batch, pgrads.get(), s);
                            } else {
                                cu::aba_vjp(device, batch, s);
                            }
                        },
                        stream, out);
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(),
                nb::arg("param_grads").none() = nb::none(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(a, tau_bar, q_bar, v_bar[, param_grads]) of the given q, v, tau and a_bar.");
            // Private (articulus.torch): aba also writing its factorization and a into a
            // caller-owned device array (algorithm/cuda/detail/aba_factors.hpp; its entries from
            // _aba_kept_entries_cuda), and aba_vjp from it, both on a batch's bound arrays.
            m.def(
                "_direct_kept_entries_cuda",
                [](const PyModel<T>& model, const articulus::ContactSet<T>& contacts,
                    std::size_t robots) {
                    return cu::detail::direct_factor_entries(model.model, contacts, robots);
                },
                "model"_a, "contacts"_a, "robots"_a);
            m.def(
                "_aba_kept_entries_cuda",
                [](const PyModel<T>& model, std::size_t robots) {
                    const articulus::ModelView<T> view = model.model.view();
                    int k = 0, k2 = 0;
                    if (view.nmimic > 0) {
                        k = view.alive_offset[view.njoints];
                        for (int body = 0; body < view.njoints; ++body) {
                            const int slots = view.alive_offset[body + 1] - view.alive_offset[body];
                            k2 += slots * slots;
                        }
                    }
                    return cu::detail::AbaFactorLayout<T> { static_cast<int>(robots), view.njoints,
                        k, k2, view.nv }
                        .entries();
                },
                "model"_a, "robots"_a);
            m.def(
                "_aba_keep_factors_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::a },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::aba_factor_layout(batch).entries() == entries,
                                "kept factors: wrong size for this batch");
                            cu::detail::aba_keep_factors(
                                device, batch, reinterpret_cast<T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_aba_vjp_from_factors_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { },
                        { cu::BatchArray::aba_vjp_tau_bar, cu::BatchArray::aba_vjp_q_bar,
                            cu::BatchArray::aba_vjp_v_bar },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::aba_factor_layout(batch).entries() == entries,
                                "kept factors: wrong size for this batch");
                            cu::detail::aba_vjp_from_factors(
                                device, batch, reinterpret_cast<const T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            // Private (articulus.torch): inverse_mass_matvec writing its factorization and z into a
            // caller-owned device array (as _aba_keep_factors_cuda), and inverse_mass_matvec_vjp
            // from it, both on a batch's uploaded arrays.
            m.def(
                "_inverse_mass_matvec_keep_factors_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::inverse_mass_matvec_z },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::aba_factor_layout(batch).entries() == entries,
                                "kept factors: wrong size for this batch");
                            cu::detail::inverse_mass_matvec_keep_factors(
                                device, batch, reinterpret_cast<T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_inverse_mass_matvec_vjp_from_factors_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { },
                        { cu::BatchArray::inverse_mass_matvec_vjp_q_bar,
                            cu::BatchArray::inverse_mass_matvec_vjp_x_bar },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::aba_factor_layout(batch).entries() == entries,
                                "kept factors: wrong size for this batch");
                            cu::detail::inverse_mass_matvec_vjp_from_factors(
                                device, batch, reinterpret_cast<const T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            const auto mass_matvec_jvp_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                return run_given<T>(
                    b, { }, { cu::BatchArray::tau, cu::BatchArray::rnea_jvp_dtau },
                    [](auto& device, auto& batch, cudaStream_t s) {
                        cu::detail::mass_matvec_jvp(device, batch, s);
                    },
                    stream, out);
            };
            m.def("_mass_matvec_jvp_cuda", mass_matvec_jvp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none());
            m.def("mass_matvec_jvp_cuda", mass_matvec_jvp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(y, dy) of M(q) x (x in a slot, dx in da slot) along uploaded (dq, da).");
            m.def(
                "mass_matvec_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle x, nb::handle dq, nb::handle dx,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::a, x },
                            { cu::BatchArray::dq, dq }, { cu::BatchArray::da, dx } },
                        { { 0, cu::BatchArray::tau }, { 1, cu::BatchArray::rnea_jvp_dtau } }, out,
                        stream);
                    return mass_matvec_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(y, dy) of M(q) x along (dq, dx), each a CUDA (batch, nv) tensor.");
            const auto inverse_mass_matvec_jvp_impl
                = [](B& b, std::uintptr_t stream, nb::handle out) {
                      return run_given<T>(
                          b, { }, { cu::BatchArray::a, cu::BatchArray::aba_jvp_da },
                          [](auto& device, auto& batch, cudaStream_t s) {
                              cu::detail::inverse_mass_matvec_jvp(device, batch, s);
                          },
                          stream, out);
                  };
            m.def("_inverse_mass_matvec_jvp_cuda", inverse_mass_matvec_jvp_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none());
            m.def("inverse_mass_matvec_jvp_cuda", inverse_mass_matvec_jvp_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "(z, dz) of M(q)^-1 x (x in tau slot, dx in dtau slot) along uploaded (dq, dtau).");
            m.def(
                "inverse_mass_matvec_jvp_cuda",
                [=](DM& model, nb::handle q, nb::handle x, nb::handle dq, nb::handle dx,
                    std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::tau, x },
                            { cu::BatchArray::dq, dq }, { cu::BatchArray::dtau, dx } },
                        { { 0, cu::BatchArray::a }, { 1, cu::BatchArray::aba_jvp_da } }, out,
                        stream);
                    return inverse_mass_matvec_jvp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(z, dz) of M(q)^-1 x along (dq, dx), each a CUDA (batch, nv) tensor.");
            m.def(
                "_mass_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dx, CudaOut2<T> dy,
                    std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dx, "dx");
                    check_group_2d(b, rows, b.nv(), dy, "dy");
                    auto group
                        = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dx(dx.data());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::detail::mass_matvec_jvp(device, batch, group, dy.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dx"_a, "dy"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_inverse_mass_matvec_jvp_group_cuda",
                [=](B& b, int count, const CudaIn2<T>& dq, const CudaIn2<T>& dx, CudaOut2<T> dz,
                    std::uintptr_t stream, nb::handle out) {
                    require(count >= 1, "the tangent count must be >= 1");
                    const std::size_t rows = b.robots() * static_cast<std::size_t>(count);
                    check_group_2d(b, rows, b.nv(), dq, "dq");
                    check_group_2d(b, rows, b.nv(), dx, "dx");
                    check_group_2d(b, rows, b.nv(), dz, "dz");
                    auto group
                        = articulus::TangentGroup<T>(count).with_dq(dq.data()).with_dx(dx.data());
                    return run_given<T>(
                        b, { }, { cu::BatchArray::a },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            cu::detail::inverse_mass_matvec_jvp(device, batch, group, dz.data(), s);
                        },
                        stream, out);
                },
                "batch"_a, "count"_a, "dq"_a, "dx"_a, "dz"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            // Private (articulus.torch): rnea writing its per-body state into a caller-owned
            // device array (algorithm/cuda/detail/rnea_state.hpp; its entries from
            // _rnea_kept_entries_cuda), and rnea_vjp from it, both on a batch's bound arrays.
            m.def(
                "_rnea_kept_entries_cuda",
                [](const PyModel<T>& model, std::size_t robots) {
                    return cu::detail::RneaStateLayout<T> { static_cast<int>(robots),
                        model.model.num_bodies() }
                        .entries();
                },
                "model"_a, "robots"_a);
            m.def(
                "_rnea_keep_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::rnea_state_layout(batch).entries() == entries,
                                "kept state: wrong size for this batch");
                            cu::detail::rnea_keep_state(
                                device, batch, reinterpret_cast<T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_rnea_vjp_from_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { },
                        { cu::BatchArray::rnea_vjp_q_bar, cu::BatchArray::rnea_vjp_v_bar,
                            cu::BatchArray::rnea_vjp_a_bar },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::rnea_state_layout(batch).entries() == entries,
                                "kept state: wrong size for this batch");
                            cu::detail::rnea_vjp_from_state(
                                device, batch, reinterpret_cast<const T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_nonlinear_effects_keep_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::rnea_state_layout(batch).entries() == entries,
                                "kept state: wrong size for this batch");
                            cu::detail::nonlinear_effects_keep_state(
                                device, batch, reinterpret_cast<T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_nonlinear_effects_vjp_from_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::rnea_vjp_q_bar, cu::BatchArray::rnea_vjp_v_bar },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::rnea_state_layout(batch).entries() == entries,
                                "kept state: wrong size for this batch");
                            cu::detail::nonlinear_effects_vjp_from_state(
                                device, batch, reinterpret_cast<const T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_generalized_gravity_keep_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::tau },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::rnea_state_layout(batch).entries() == entries,
                                "kept state: wrong size for this batch");
                            cu::detail::generalized_gravity_keep_state(
                                device, batch, reinterpret_cast<T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_generalized_gravity_vjp_from_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    return run_given<T>(
                        b, { }, { cu::BatchArray::rnea_vjp_q_bar },
                        [kept, entries](auto& device, auto& batch, cudaStream_t s) {
                            require(cu::detail::rnea_state_layout(batch).entries() == entries,
                                "kept state: wrong size for this batch");
                            cu::detail::generalized_gravity_vjp_from_state(
                                device, batch, reinterpret_cast<const T*>(kept), s);
                        },
                        stream, out);
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_centroidal_momentum_time_variation_keep_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, std::uintptr_t stream,
                    nb::handle out) {
                    require(cu::detail::centroidal_rate_state_entries(b.batch) == entries,
                        "kept state: wrong size for this batch");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 1, b.robots(), b.model.device_id, to_stream(stream));
                    nb::object dh_out = outputs.tensor(0, 6);
                    cu::detail::centroidal_momentum_time_variation_keep_state(b.model.device,
                        b.batch, cuda_tensor_data<T>(dh_out), reinterpret_cast<T*>(kept),
                        cuda_stream);
                    return dh_out;
                },
                "batch"_a, "kept"_a, "entries"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            m.def(
                "_centroidal_momentum_time_variation_vjp_from_state_cuda",
                [](B& b, std::uintptr_t kept, std::size_t entries, const CudaIn2<T>& dh_bar,
                    std::uintptr_t stream, nb::handle out) {
                    require(cu::detail::centroidal_rate_state_entries(b.batch) == entries,
                        "kept state: wrong size for this batch");
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 3, b.robots(), b.model.device_id, to_stream(stream));
                    CallArrays<T> arrays(b, outputs, cuda_stream);
                    arrays.output(0, cu::BatchArray::rnea_vjp_q_bar);
                    arrays.output(1, cu::BatchArray::rnea_vjp_v_bar);
                    arrays.output(2, cu::BatchArray::rnea_vjp_a_bar);
                    cu::detail::centroidal_momentum_time_variation_vjp_from_state(b.model.device,
                        b.batch, reinterpret_cast<const T*>(kept), dh_bar.data(), cuda_stream);
                    return nb::make_tuple(arrays.result(0), arrays.result(1), arrays.result(2));
                },
                "batch"_a, "kept"_a, "entries"_a, "dh_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none());
            simple(
                "crba", [](B& b) { cu::crba(b.model.device, b.batch); }, fetch_mass,
                "Mass matrices, (batch, nv, nv).");
            simple(
                "inverse_mass_matrix",
                [](B& b) { cu::inverse_mass_matrix(b.model.device, b.batch); }, fetch_minv,
                "Inverse mass matrices, (batch, nv, nv).");
            simple(
                "rnea_derivatives", [](B& b) { cu::rnea_derivatives(b.model.device, b.batch); },
                fetch_rnea_derivatives, "(dtau/dq, dtau/dv), each (batch, nv, nv).");
            m.def(
                "aba_derivatives",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::aba_derivatives(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Uninitialized<T> dq(b.nv() * b.nv() * b.robots()),
                        dv(b.nv() * b.nv() * b.robots()), dtau(b.nv() * b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download_aba_derivatives(dq.data(), dv.data(), dtau.data());
                    });
                    return nb::make_tuple(row_major_batch(dq, b.nv(), b.nv(), b.robots()),
                        row_major_batch(dv, b.nv(), b.nv(), b.robots()),
                        row_major_batch(dtau, b.nv(), b.nv(), b.robots()), fetch_acc(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "(da/dq, da/dv, da/dtau, a): each matrix (batch, nv, nv), a (batch, nv).");

            // ---- forward-mode (JVP) and reverse-mode (VJP) companions ----------------------
            m.def(
                "rnea_jvp",
                [=](B& b, bool download, nb::handle param_tangents, bool release) -> nb::object {
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    launch(b, release, [&] {
                        if (params.active()) {
                            cu::rnea_jvp(b.model.device, b.batch, params.get());
                        } else {
                            cu::rnea_jvp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return nb::make_tuple(fetch_tau(b, release), fetch_rnea_jvp_dtau(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(),
                nb::arg("param_tangents").none() = nb::none(), "release_gil"_a = true,
                "Forward-mode (JVP) companion to rnea: (tau, dtau).");
            simple(
                "mass_matvec", [](B& b) { cu::mass_matvec(b.model.device, b.batch); },
                fetch_mass_matvec_Mx,
                "M(q) @ x directly, without assembling M, (batch, nv). Needs x uploaded via "
                "upload_tangents(da=...).");
            const auto mass_matvec_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::mass_matvec_Mx);
                cu::mass_matvec(b.model.device, b.batch, cuda_stream);
                return arrays.result(0);
            };
            m.def("mass_matvec_cuda", mass_matvec_impl, "batch"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "M(q) @ x directly, entirely on the device, without assembling M: a fresh CUDA "
                "(batch, nv) tensor. Needs x uploaded via upload_tangents_cuda(da=...).");
            m.def(
                "mass_matvec_cuda",
                [=](DM& model, nb::handle q, nb::handle x, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::da, x } },
                        { { 0, cu::BatchArray::mass_matvec_Mx } }, out, stream);
                    return mass_matvec_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "M(q) @ x directly, entirely on the device, without assembling M: a fresh CUDA "
                "(batch, nv) tensor. Needs x uploaded via upload_tangents_cuda(da=...). "
                "Given a DeviceModel and the tensors q, x (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto mass_matvec_vjp_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::mass_matvec_Mx);
                arrays.output(1, cu::BatchArray::mass_matvec_vjp_q_bar);
                arrays.output(2, cu::BatchArray::mass_matvec_vjp_x_bar);
                cu::mass_matvec_vjp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1), arrays.result(2));
            };
            m.def("mass_matvec_vjp_cuda", mass_matvec_vjp_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to mass_matvec_cuda, entirely on the device: "
                "(y, q_bar, x_bar) for y = M(q) @ x, each a fresh CUDA (batch, nv) tensor. Needs "
                "x uploaded via upload_tangents_cuda(da=...) and the cotangent via "
                "upload_cotangents_cuda(y_bar=...).");
            m.def(
                "mass_matvec_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle x, nb::handle y_bar, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::da, x },
                            { cu::BatchArray::y_bar, y_bar } },
                        { { 0, cu::BatchArray::mass_matvec_Mx },
                            { 1, cu::BatchArray::mass_matvec_vjp_q_bar },
                            { 2, cu::BatchArray::mass_matvec_vjp_x_bar } },
                        out, stream);
                    return mass_matvec_vjp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, "y_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to mass_matvec_cuda, entirely on the device: "
                "(y, q_bar, x_bar) for y = M(q) @ x, each a fresh CUDA (batch, nv) tensor. Needs "
                "x uploaded via upload_tangents_cuda(da=...) and the cotangent via "
                "upload_cotangents_cuda(y_bar=...). "
                "Given a DeviceModel and the tensors q, x, y_bar (read in place), with no copy in "
                "or out; computed in a batch the DeviceModel keeps per batch size.");
            m.def(
                "aba_jvp",
                [=](B& b, bool download, nb::handle param_tangents, bool release) -> nb::object {
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    launch(b, release, [&] {
                        if (params.active()) {
                            cu::aba_jvp(b.model.device, b.batch, params.get());
                        } else {
                            cu::aba_jvp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return nb::make_tuple(fetch_acc(b, release), fetch_aba_jvp_da(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(),
                nb::arg("param_tangents").none() = nb::none(), "release_gil"_a = true,
                "Forward-mode (JVP) companion to aba: (a, da).");
            simple(
                "inverse_mass_matvec",
                [](B& b) { cu::inverse_mass_matvec(b.model.device, b.batch); },
                fetch_inverse_mass_matvec_z,
                "M(q)^-1 @ x directly, without assembling the inverse mass matrix, (batch, nv). "
                "Needs x uploaded via upload_tangents(dtau=...).");
            const auto inverse_mass_matvec_impl = [](B& b, std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::inverse_mass_matvec_z);
                cu::inverse_mass_matvec(b.model.device, b.batch, cuda_stream);
                return arrays.result(0);
            };
            m.def("inverse_mass_matvec_cuda", inverse_mass_matvec_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "M(q)^-1 @ x directly, entirely on the device, without assembling the inverse "
                "mass matrix: a fresh CUDA (batch, nv) tensor. Needs x uploaded via "
                "upload_tangents_cuda(dtau=...).");
            m.def(
                "inverse_mass_matvec_cuda",
                [=](DM& model, nb::handle q, nb::handle x, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dtau, x } },
                        { { 0, cu::BatchArray::inverse_mass_matvec_z } }, out, stream);
                    return inverse_mass_matvec_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "M(q)^-1 @ x directly, entirely on the device, without assembling the inverse "
                "mass matrix: a fresh CUDA (batch, nv) tensor. Needs x uploaded via "
                "upload_tangents_cuda(dtau=...). "
                "Given a DeviceModel and the tensors q, x (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto inverse_mass_matvec_vjp_impl = [](B& b, std::uintptr_t stream,
                                                          nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::inverse_mass_matvec_z);
                arrays.output(1, cu::BatchArray::inverse_mass_matvec_vjp_q_bar);
                arrays.output(2, cu::BatchArray::inverse_mass_matvec_vjp_x_bar);
                cu::inverse_mass_matvec_vjp(b.model.device, b.batch, cuda_stream);
                return nb::make_tuple(arrays.result(0), arrays.result(1), arrays.result(2));
            };
            m.def("inverse_mass_matvec_vjp_cuda", inverse_mass_matvec_vjp_impl, "batch"_a,
                nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to inverse_mass_matvec_cuda, entirely on the device: "
                "(z, q_bar, x_bar) for z = M(q)^-1 @ x, each a fresh CUDA (batch, nv) tensor. "
                "Needs x uploaded via upload_tangents_cuda(dtau=...) and the cotangent via "
                "upload_cotangents_cuda(y_bar=...).");
            m.def(
                "inverse_mass_matvec_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle x, nb::handle y_bar, std::uintptr_t stream,
                    nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dtau, x },
                            { cu::BatchArray::y_bar, y_bar } },
                        { { 0, cu::BatchArray::inverse_mass_matvec_z },
                            { 1, cu::BatchArray::inverse_mass_matvec_vjp_q_bar },
                            { 2, cu::BatchArray::inverse_mass_matvec_vjp_x_bar } },
                        out, stream);
                    return inverse_mass_matvec_vjp_impl(b, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, "y_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to inverse_mass_matvec_cuda, entirely on the device: "
                "(z, q_bar, x_bar) for z = M(q)^-1 @ x, each a fresh CUDA (batch, nv) tensor. "
                "Needs x uploaded via upload_tangents_cuda(dtau=...) and the cotangent via "
                "upload_cotangents_cuda(y_bar=...). "
                "Given a DeviceModel and the tensors q, x, y_bar (read in place), with no copy in "
                "or out; computed in a batch the DeviceModel keeps per batch size.");
            m.def(
                "rnea_vjp",
                [=](B& b, bool download, nb::handle param_grads, bool release) -> nb::object {
                    CudaHostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::rnea_vjp(b.model.device, b.batch, pgrads.get());
                        } else {
                            cu::rnea_vjp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Uninitialized<T> q_bar(b.nv() * b.robots()), v_bar(b.nv() * b.robots()),
                        a_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(b.batch.rnea_vjp_q_bar_device(), q_bar.data());
                        b.batch.download(b.batch.rnea_vjp_v_bar_device(), v_bar.data());
                        b.batch.download(b.batch.rnea_vjp_a_bar_device(), a_bar.data());
                    });
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(fetch_tau(b, release),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(v_bar, b.nv(), b.robots()),
                        rows_by_batch(a_bar, b.nv(), b.robots()));
                    return pgrads.active() ? append_to_tuple(res, pgrads.host.result) : res;
                },
                "batch"_a, "download"_a = true, nb::kw_only(),
                nb::arg("param_grads").none() = nb::none(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to rnea: (tau, q_bar, v_bar, a_bar[, param_grads]).");
            m.def(
                "aba_vjp",
                [=](B& b, bool download, nb::handle param_grads, bool release) -> nb::object {
                    CudaHostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::aba_vjp(b.model.device, b.batch, pgrads.get());
                        } else {
                            cu::aba_vjp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Uninitialized<T> tau_bar(b.nv() * b.robots()), q_bar(b.nv() * b.robots()),
                        v_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(b.batch.aba_vjp_tau_bar_device(), tau_bar.data());
                        b.batch.download(b.batch.aba_vjp_q_bar_device(), q_bar.data());
                        b.batch.download(b.batch.aba_vjp_v_bar_device(), v_bar.data());
                    });
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(fetch_acc(b, release),
                        rows_by_batch(tau_bar, b.nv(), b.robots()),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(v_bar, b.nv(), b.robots()));
                    return pgrads.active() ? append_to_tuple(res, pgrads.host.result) : res;
                },
                "batch"_a, "download"_a = true, nb::kw_only(),
                nb::arg("param_grads").none() = nb::none(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to aba: (a, tau_bar, q_bar, v_bar[, param_grads]).");
            m.def(
                "mass_matvec_vjp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::mass_matvec_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Uninitialized<T> q_bar(b.nv() * b.robots()), x_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(b.batch.mass_matvec_vjp_q_bar_device(), q_bar.data());
                        b.batch.download(b.batch.mass_matvec_vjp_x_bar_device(), x_bar.data());
                    });
                    return nb::make_tuple(fetch_mass_matvec_Mx(b, release),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(x_bar, b.nv(), b.robots()));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to mass_matvec: (y, q_bar, x_bar) for y = M(q) @ x. "
                "Needs x uploaded via upload_tangents(da=...) and the cotangent via "
                "upload_cotangents(y_bar=...).");
            m.def(
                "inverse_mass_matvec_vjp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(
                        b, release, [&] { cu::inverse_mass_matvec_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Owned<T> q_bar(b.nv() * b.robots()), x_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(
                            b.batch.inverse_mass_matvec_vjp_q_bar_device(), *q_bar.storage);
                        b.batch.download(
                            b.batch.inverse_mass_matvec_vjp_x_bar_device(), *x_bar.storage);
                    });
                    return nb::make_tuple(fetch_inverse_mass_matvec_z(b, release),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(x_bar, b.nv(), b.robots()));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to inverse_mass_matvec: (z, q_bar, x_bar) for "
                "z = M(q)^-1 @ x. Needs x uploaded via upload_tangents(dtau=...) and the "
                "cotangent via upload_cotangents(y_bar=...).");

            simple(
                "forward_kinematics", [](B& b) { cu::forward_kinematics(b.model.device, b.batch); },
                [](B& b, bool release) { return download_poses(b, release); },
                "Body poses, (batch, num_bodies, 4, 4).");
            m.def(
                "forward_velocities",
                [=](B& b, ReferenceFrame reference, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::forward_velocities(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return download_motions(b, false, reference, release);
                },
                "batch"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Body spatial velocities, (batch, num_bodies, 6).");
            m.def(
                "forward_accelerations",
                [=](B& b, ReferenceFrame reference, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::forward_accelerations(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return download_motions(b, true, reference, release);
                },
                "batch"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Body spatial accelerations, (batch, num_bodies, 6).");

            // Jacobians and their time derivatives. Like the C++ API, a call reuses the poses (and
            // velocities) the batch already holds and otherwise computes them from the state.
            m.def(
                "body_jacobian",
                [=](B& b, int body, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release,
                        [&] { cu::body_jacobian(b.model.device, b.batch, body, reference); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jac(b, release);
                },
                "batch"_a, "body"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Body Jacobians, (batch, 6, nv).");
            m.def(
                "frame_jacobian",
                [=](B& b, int frame, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release,
                        [&] { cu::frame_jacobian(b.model.device, b.batch, frame, reference); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jac(b, release);
                },
                "batch"_a, "frame"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Frame Jacobians, (batch, 6, nv).");
            m.def(
                "compute_jacobians",
                [=](B& b, bool release) {
                    launch(b, release, [&] { cu::compute_jacobians(b.model.device, b.batch); });
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "Cache the world-frame columns of every joint on the device (computing the poses "
                "first if "
                "needed); later body_jacobian / frame_jacobian calls only transform the support "
                "path.");
            m.def(
                "body_jacobian_time_derivative",
                [=](B& b, int body, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release, [&] {
                        cu::body_jacobian_time_derivative(b.model.device, b.batch, body, reference);
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jdot(b, release);
                },
                "batch"_a, "body"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true,
                "Time derivative of the body Jacobians, (batch, 6, nv); uses q and v of the "
                "batch.");
            m.def(
                "frame_jacobian_time_derivative",
                [=](B& b, int frame, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release, [&] {
                        cu::frame_jacobian_time_derivative(
                            b.model.device, b.batch, frame, reference);
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jdot(b, release);
                },
                "batch"_a, "frame"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Time derivative of the frame Jacobians, (batch, 6, nv).");
            m.def(
                "compute_jacobians_time_derivative",
                [=](B& b, bool release) {
                    launch(b, release,
                        [&] { cu::compute_jacobians_time_derivative(b.model.device, b.batch); });
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "Cache every joint column and its time derivative (from the batch's q and v); "
                "later "
                "Jacobian-derivative calls (any target, and the center of mass) reuse it while the "
                "state "
                "is unchanged.");
            simple(
                "center_of_mass_jacobian",
                [](B& b) { cu::center_of_mass_jacobian(b.model.device, b.batch); }, fetch_com_jac,
                "Center-of-mass Jacobians, (batch, 3, nv).");
            simple(
                "center_of_mass_jacobian_time_derivative",
                [](B& b) { cu::center_of_mass_jacobian_time_derivative(b.model.device, b.batch); },
                fetch_com_jdot, "Time derivative of the center-of-mass Jacobians, (batch, 3, nv).");
            m.def(
                "center_of_mass",
                [=](B& b, bool velocity, bool acceleration, bool download,
                    bool release) -> nb::object {
                    require(!acceleration || velocity, "the acceleration needs the velocity too");
                    launch(b, release, [&] {
                        if (acceleration) {
                            cu::center_of_mass_acceleration(b.model.device, b.batch);
                        } else if (velocity) {
                            cu::center_of_mass_velocity(b.model.device, b.batch);
                        } else {
                            cu::center_of_mass(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    if (acceleration) {
                        return nb::make_tuple(
                            fetch_com(b, release), fetch_vcom(b, release), fetch_acom(b, release));
                    }
                    if (velocity) {
                        return nb::make_tuple(fetch_com(b, release), fetch_vcom(b, release));
                    }
                    return fetch_com(b, release);
                },
                "batch"_a, nb::kw_only(), "velocity"_a = false, "acceleration"_a = false,
                "download"_a = true, "release_gil"_a = true,
                "World center of mass (batch, 3): com, (com, velocity) with velocity=True, or "
                "(com, "
                "velocity, classical acceleration) with acceleration=True.");

            // Host-NumPy VJP wrappers (mirroring every *_vjp_cuda op for NumPy callers).
            const auto transpose_jacobian_bar = [](const In3<T>& bar, std::size_t robots,
                                                    std::size_t rows, std::size_t cols,
                                                    const char* name) {
                require(
                    bar.shape(0) == robots && bar.shape(1) == rows && bar.shape(2) == cols, name);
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
            };
            const auto upload_optional_bar = [](B& b, int slot, const std::optional<In2<T>>& bar,
                                                 std::size_t cols, const char* msg) -> T* {
                if (!bar) {
                    return nullptr;
                }
                require(bar->shape(0) == b.robots() && bar->shape(1) == cols, msg);
                std::lock_guard<std::mutex> lock(b.mutex);
                T* dst = b.batch.scratch_device(slot, bar->size());
                cu::detail::copy_to_device(dst, bar->data(), bar->size());
                return dst;
            };
            const auto upload_required_bar
                = [](B& b, int slot, const In2<T>& bar, std::size_t cols, const char* msg) -> T* {
                require(bar.shape(0) == b.robots() && bar.shape(1) == cols, msg);
                std::lock_guard<std::mutex> lock(b.mutex);
                T* dst = b.batch.scratch_device(slot, bar.size());
                cu::detail::copy_to_device(dst, bar.data(), bar.size());
                return dst;
            };
            const auto maybe_upload_tau_bar = [](B& b, const std::optional<In2<T>>& y_bar) {
                if (y_bar) {
                    require(y_bar->shape(0) == b.robots() && y_bar->shape(1) == b.nv(),
                        "y_bar must be (batch, nv)");
                    b.batch.upload_tau_bar(
                        std::vector<T>(y_bar->data(), y_bar->data() + y_bar->size()));
                }
            };
            const auto download_nv = [&](B& b, const T* ptr, bool release) {
                Owned<T> host = download_device(b, ptr, b.nv() * b.robots(), release);
                return rows_by_batch(host, b.nv(), b.robots());
            };

            m.def(
                "center_of_mass_vjp",
                [=](B& b, const In2<T>& com_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* bar = upload_required_bar(b, 0, com_bar, 3, "com_bar must be (batch, 3)");
                    launch(b, release,
                        [&] { cu::center_of_mass_vjp(b.model.device, b.batch, bar, nullptr); });
                    return download_nv(b, b.batch.rnea_vjp_q_bar_device(), release);
                },
                "batch"_a, "com_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "J_com(q)^T com_bar, (batch, nv), for a (batch, 3) cotangent.");
            m.def(
                "center_of_mass_vjp",
                [=](B& b, const std::optional<In2<T>>& com_bar,
                    const std::optional<In2<T>>& velocity_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* cbar = upload_optional_bar(b, 0, com_bar, 3, "com_bar must be (batch, 3)");
                    T* vbar = upload_optional_bar(
                        b, 1, velocity_bar, 3, "velocity_bar must be (batch, 3)");
                    launch(b, release, [&] {
                        cu::center_of_mass_velocity_vjp(
                            b.model.device, b.batch, cbar, vbar, nullptr);
                    });
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release));
                },
                "batch"_a, "com_bar"_a = none, "velocity_bar"_a = none, nb::kw_only(),
                "release_gil"_a = true,
                "(q_bar, v_bar) cotangents of (com, com_velocity) of the uploaded (q, v).");
            m.def(
                "center_of_mass_vjp",
                [=](B& b, const std::optional<In2<T>>& com_bar,
                    const std::optional<In2<T>>& velocity_bar,
                    const std::optional<In2<T>>& acceleration_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* cbar = upload_optional_bar(b, 0, com_bar, 3, "com_bar must be (batch, 3)");
                    T* vbar = upload_optional_bar(
                        b, 1, velocity_bar, 3, "velocity_bar must be (batch, 3)");
                    T* abar = upload_optional_bar(
                        b, 2, acceleration_bar, 3, "acceleration_bar must be (batch, 3)");
                    launch(b, release, [&] {
                        cu::center_of_mass_acceleration_vjp(
                            b.model.device, b.batch, cbar, vbar, abar, nullptr);
                    });
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_a_bar_device(), release));
                },
                "batch"_a, "com_bar"_a = none, "velocity_bar"_a = none, "acceleration_bar"_a = none,
                nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar, a_bar) cotangents of (com, com_velocity, com_acceleration) of "
                "the uploaded (q, v, a).");
            m.def(
                "center_of_mass_jacobian_vjp",
                [=](B& b, const In3<T>& jacobian_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    auto cols = transpose_jacobian_bar(
                        jacobian_bar, b.robots(), 3, b.nv(), "jacobian_bar must be (batch, 3, nv)");
                    T* bar = b.scratch_device_locked(0, cols.size());
                    cu::detail::copy_to_device(bar, cols.data(), cols.size());
                    launch(b, release, [&] {
                        cu::center_of_mass_jacobian_vjp(b.model.device, b.batch, bar, nullptr);
                    });
                    return download_nv(b, b.batch.rnea_vjp_q_bar_device(), release);
                },
                "batch"_a, "jacobian_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "q_bar (batch, nv) of center_of_mass_jacobian for a (batch, 3, nv) cotangent.");
            m.def(
                "frame_kinematics_vjp",
                [=](B& b, const std::vector<int>& frames, const std::optional<In3<T>>& pose_bar,
                    const std::optional<In3<T>>& velocity_bar,
                    const std::optional<In3<T>>& acceleration_bar, ReferenceFrame reference,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto upload_fbar
                        = [&](int slot, const std::optional<In3<T>>& bar, const char* msg) -> T* {
                        if (!bar) {
                            return nullptr;
                        }
                        require(bar->shape(0) == b.robots() && bar->shape(1) == frames.size()
                                && bar->shape(2) == 6,
                            msg);
                        T* dst = b.scratch_device_locked(slot, bar->size());
                        cu::detail::copy_to_device(dst, bar->data(), bar->size());
                        return dst;
                    };
                    T* pbar = upload_fbar(0, pose_bar, "pose_bar must be (batch, frames, 6)");
                    T* vbar
                        = upload_fbar(1, velocity_bar, "velocity_bar must be (batch, frames, 6)");
                    T* abar = upload_fbar(
                        2, acceleration_bar, "acceleration_bar must be (batch, frames, 6)");
                    launch(b, release, [&] {
                        cu::frame_kinematics_vjp(
                            b.model.device, b.batch, frames, pbar, vbar, abar, reference, nullptr);
                    });
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_a_bar_device(), release));
                },
                "batch"_a, "frames"_a, "pose_bar"_a = none, "velocity_bar"_a = none,
                "acceleration_bar"_a = none, nb::kw_only(), "reference"_a = local,
                "release_gil"_a = true,
                "(q_bar, v_bar, a_bar) of frame_kinematics for (batch, frames, 6) cotangents.");
            m.def(
                "frame_jacobian_vjp",
                [=](B& b, int frame, const In3<T>& jacobian_bar, ReferenceFrame reference,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    auto cols = transpose_jacobian_bar(
                        jacobian_bar, b.robots(), 6, b.nv(), "jacobian_bar must be (batch, 6, nv)");
                    T* bar = b.scratch_device_locked(0, cols.size());
                    cu::detail::copy_to_device(bar, cols.data(), cols.size());
                    launch(b, release, [&] {
                        cu::frame_jacobian_vjp(
                            b.model.device, b.batch, frame, bar, reference, nullptr);
                    });
                    return download_nv(b, b.batch.rnea_vjp_q_bar_device(), release);
                },
                "batch"_a, "frame"_a, "jacobian_bar"_a, nb::kw_only(), "reference"_a = local,
                "release_gil"_a = true,
                "q_bar (batch, nv) of frame_jacobian for a (batch, 6, nv) cotangent.");
            m.def(
                "body_jacobian_vjp",
                [=](B& b, int body, const In3<T>& jacobian_bar, ReferenceFrame reference,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    auto cols = transpose_jacobian_bar(
                        jacobian_bar, b.robots(), 6, b.nv(), "jacobian_bar must be (batch, 6, nv)");
                    T* bar = b.scratch_device_locked(0, cols.size());
                    cu::detail::copy_to_device(bar, cols.data(), cols.size());
                    launch(b, release, [&] {
                        cu::body_jacobian_vjp(
                            b.model.device, b.batch, body, bar, reference, nullptr);
                    });
                    return download_nv(b, b.batch.rnea_vjp_q_bar_device(), release);
                },
                "batch"_a, "body"_a, "jacobian_bar"_a, nb::kw_only(), "reference"_a = local,
                "release_gil"_a = true,
                "q_bar (batch, nv) of body_jacobian for a (batch, 6, nv) cotangent.");
            m.def(
                "nonlinear_effects_vjp",
                [=](B& b, const std::optional<In2<T>>& y_bar, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    maybe_upload_tau_bar(b, y_bar);
                    launch(b, release,
                        [&] { cu::nonlinear_effects_vjp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release));
                },
                "batch"_a, "y_bar"_a = none, nb::kw_only(), "release_gil"_a = true,
                "(y, q_bar, v_bar) of nonlinear_effects; uses y_bar if given, else uploaded "
                "tau_bar.");
            m.def(
                "generalized_gravity_vjp",
                [=](B& b, const std::optional<In2<T>>& y_bar, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    maybe_upload_tau_bar(b, y_bar);
                    launch(b, release,
                        [&] { cu::generalized_gravity_vjp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_vjp_q_bar_device(), release));
                },
                "batch"_a, "y_bar"_a = none, nb::kw_only(), "release_gil"_a = true,
                "(g, q_bar) of generalized_gravity; uses y_bar if given, else uploaded tau_bar.");
            m.def(
                "potential_energy_vjp",
                [=](B& b, const std::optional<In2<T>>& energy_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    if (energy_bar) {
                        require(energy_bar->shape(0) == b.robots() && energy_bar->shape(1) == 1,
                            "energy_bar must be (batch, 1)");
                    }
                    T* energy = b.scratch_device_locked(0, b.robots());
                    launch(b, release, [&] {
                        cu::potential_energy(b.model.device, b.batch, energy, true, nullptr);
                    });
                    Owned<T> e_host = download_device(b, energy, b.robots(), release);
                    Owned<T> q_bar = download_device(
                        b, b.batch.rnea_vjp_q_bar_device(), b.nv() * b.robots(), release);
                    if (energy_bar) {
                        const T* scale = energy_bar->data();
                        for (std::size_t r = 0; r < b.robots(); ++r) {
                            for (std::size_t j = 0; j < b.nv(); ++j) {
                                q_bar.data()[r * b.nv() + j] *= scale[r];
                            }
                        }
                    }
                    return nb::make_tuple(rows_by_batch(e_host, 1, b.robots()),
                        rows_by_batch(q_bar, b.nv(), b.robots()));
                },
                "batch"_a, "energy_bar"_a = none, nb::kw_only(), "release_gil"_a = true,
                "(V, q_bar) of potential_energy, scaled by (batch, 1) energy_bar if given.");
            m.def(
                "kinetic_energy_vjp",
                [=](B& b, const std::optional<In2<T>>& energy_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    if (energy_bar) {
                        require(energy_bar->shape(0) == b.robots() && energy_bar->shape(1) == 1,
                            "energy_bar must be (batch, 1)");
                    }
                    T* energy = b.scratch_device_locked(0, b.robots());
                    launch(b, release, [&] {
                        cu::kinetic_energy(b.model.device, b.batch, energy, true, nullptr);
                    });
                    Owned<T> e_host = download_device(b, energy, b.robots(), release);
                    Owned<T> q_bar = download_device(
                        b, b.batch.rnea_vjp_q_bar_device(), b.nv() * b.robots(), release);
                    Owned<T> v_bar = download_device(
                        b, b.batch.rnea_vjp_v_bar_device(), b.nv() * b.robots(), release);
                    if (energy_bar) {
                        const T* scale = energy_bar->data();
                        for (std::size_t r = 0; r < b.robots(); ++r) {
                            for (std::size_t j = 0; j < b.nv(); ++j) {
                                q_bar.data()[r * b.nv() + j] *= scale[r];
                                v_bar.data()[r * b.nv() + j] *= scale[r];
                            }
                        }
                    }
                    return nb::make_tuple(rows_by_batch(e_host, 1, b.robots()),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(v_bar, b.nv(), b.robots()));
                },
                "batch"_a, "energy_bar"_a = none, nb::kw_only(), "release_gil"_a = true,
                "(T, q_bar, v_bar) of kinetic_energy, scaled by (batch, 1) energy_bar if given.");
            m.def(
                "coriolis_matrix_vjp",
                [=](B& b, const In3<T>& C_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    require(C_bar.shape(0) == b.robots() && C_bar.shape(1) == b.nv()
                            && C_bar.shape(2) == b.nv(),
                        "C_bar must be (batch, nv, nv)");
                    T* bar = b.scratch_device_locked(0, C_bar.size());
                    cu::detail::copy_to_device(bar, C_bar.data(), C_bar.size());
                    launch(b, release,
                        [&] { cu::coriolis_matrix_vjp(b.model.device, b.batch, bar, nullptr); });
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release));
                },
                "batch"_a, "C_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar) of coriolis_matrix for a (batch, nv, nv) cotangent.");
            m.def(
                "coriolis_matvec_vjp",
                [=](B& b, const std::optional<In2<T>>& y_bar, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    maybe_upload_tau_bar(b, y_bar);
                    launch(b, release,
                        [&] { cu::coriolis_matvec_vjp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_a_bar_device(), release));
                },
                "batch"_a, "y_bar"_a = none, nb::kw_only(), "release_gil"_a = true,
                "(y, q_bar, v_bar, x_bar) of C(q, v) x (x in a slot); uses y_bar if given, else "
                "uploaded tau_bar.");
            m.def(
                "coriolis_transpose_matvec_vjp",
                [=](B& b, const std::optional<In2<T>>& y_bar, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    maybe_upload_tau_bar(b, y_bar);
                    launch(b, release, [&] {
                        cu::coriolis_transpose_matvec_vjp(b.model.device, b.batch, nullptr);
                    });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_a_bar_device(), release));
                },
                "batch"_a, "y_bar"_a = none, nb::kw_only(), "release_gil"_a = true,
                "(y, q_bar, v_bar, x_bar) of C(q, v)^T x (x in a slot); uses y_bar if given, else "
                "uploaded tau_bar.");
            m.def(
                "centroidal_momentum_vjp",
                [=](B& b, const In2<T>& h_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* bar = upload_required_bar(b, 0, h_bar, 6, "h_bar must be (batch, 6)");
                    T* h_out = b.scratch_device_locked(1, b.robots() * 6);
                    launch(b, release, [&] {
                        cu::centroidal_momentum_vjp(b.model.device, b.batch, bar, h_out, nullptr);
                    });
                    Owned<T> h_host = download_device(b, h_out, b.robots() * 6, release);
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        rows_by_batch(h_host, 6, b.robots()));
                },
                "batch"_a, "h_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar, h) of centroidal_momentum for a (batch, 6) cotangent.");
            m.def(
                "centroidal_momentum_time_variation_vjp",
                [=](B& b, const In2<T>& dh_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* bar = upload_required_bar(b, 0, dh_bar, 6, "dh_bar must be (batch, 6)");
                    T* dh_out = b.scratch_device_locked(1, b.robots() * 6);
                    launch(b, release, [&] {
                        cu::centroidal_momentum_time_variation_vjp(
                            b.model.device, b.batch, bar, dh_out, nullptr);
                    });
                    Owned<T> dh_host = download_device(b, dh_out, b.robots() * 6, release);
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_a_bar_device(), release),
                        rows_by_batch(dh_host, 6, b.robots()));
                },
                "batch"_a, "dh_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar, a_bar, dh) of centroidal_momentum_time_variation.");
            m.def(
                "centroidal_map_matvec_vjp",
                [=](B& b, const In2<T>& h_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* bar = upload_required_bar(b, 0, h_bar, 6, "h_bar must be (batch, 6)");
                    T* h_out = b.scratch_device_locked(1, b.robots() * 6);
                    launch(b, release, [&] {
                        cu::centroidal_map_matvec_vjp(b.model.device, b.batch, bar, h_out, nullptr);
                    });
                    Owned<T> h_host = download_device(b, h_out, b.robots() * 6, release);
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_a_bar_device(), release),
                        rows_by_batch(h_host, 6, b.robots()));
                },
                "batch"_a, "h_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, x_bar, h) of A_G(q) x (x in a slot) for a (batch, 6) cotangent.");
            m.def(
                "centroidal_map_transpose_matvec_vjp",
                [=](B& b, const In2<T>& f, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* f_dev = upload_required_bar(b, 0, f, 6, "f must be (batch, 6)");
                    T* f_bar_out = b.scratch_device_locked(1, b.robots() * 6);
                    launch(b, release, [&] {
                        cu::centroidal_map_transpose_matvec_vjp(
                            b.model.device, b.batch, f_dev, f_bar_out, nullptr);
                    });
                    Owned<T> f_bar_host = download_device(b, f_bar_out, b.robots() * 6, release);
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        rows_by_batch(f_bar_host, 6, b.robots()));
                },
                "batch"_a, "f"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, q_bar, f_bar) of A_G(q)^T f (y_bar in tau_bar slot).");
            m.def(
                "centroidal_map_time_variation_matvec_vjp",
                [=](B& b, const In2<T>& h_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* bar = upload_required_bar(b, 0, h_bar, 6, "h_bar must be (batch, 6)");
                    T* h_out = b.scratch_device_locked(1, b.robots() * 6);
                    launch(b, release, [&] {
                        cu::centroidal_map_time_variation_matvec_vjp(
                            b.model.device, b.batch, bar, h_out, nullptr);
                    });
                    Owned<T> h_host = download_device(b, h_out, b.robots() * 6, release);
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_a_bar_device(), release),
                        rows_by_batch(h_host, 6, b.robots()));
                },
                "batch"_a, "h_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar, x_bar, h) of dA_G(q, v) x (x in a slot).");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_vjp",
                [=](B& b, const In2<T>& f, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* f_dev = upload_required_bar(b, 0, f, 6, "f must be (batch, 6)");
                    T* f_bar_out = b.scratch_device_locked(1, b.robots() * 6);
                    launch(b, release, [&] {
                        cu::centroidal_map_time_variation_transpose_matvec_vjp(
                            b.model.device, b.batch, f_dev, f_bar_out, nullptr);
                    });
                    Owned<T> f_bar_host = download_device(b, f_bar_out, b.robots() * 6, release);
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release),
                        rows_by_batch(f_bar_host, 6, b.robots()));
                },
                "batch"_a, "f"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, q_bar, v_bar, f_bar) of dA_G(q, v)^T f (y_bar in tau_bar slot).");
            m.def(
                "centroidal_map_vjp",
                [=](B& b, const std::optional<In3<T>>& map_bar,
                    const std::optional<In3<T>>& inertia_bar,
                    const std::optional<In2<T>>& momentum_bar, bool release) -> nb::object {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* mbar = nullptr;
                    if (map_bar) {
                        auto cols = transpose_jacobian_bar(
                            *map_bar, b.robots(), 6, b.nv(), "map_bar must be (batch, 6, nv)");
                        mbar = b.scratch_device_locked(0, cols.size());
                        cu::detail::copy_to_device(mbar, cols.data(), cols.size());
                    }
                    T* ibar = nullptr;
                    if (inertia_bar) {
                        require(inertia_bar->shape(0) == b.robots() && inertia_bar->shape(1) == 6
                                && inertia_bar->shape(2) == 6,
                            "inertia_bar must be (batch, 6, 6)");
                        ibar = b.scratch_device_locked(1, inertia_bar->size());
                        cu::detail::copy_to_device(ibar, inertia_bar->data(), inertia_bar->size());
                    }
                    launch(b, release, [&] {
                        cu::centroidal_map_vjp(b.model.device, b.batch, mbar, ibar, nullptr);
                    });
                    Owned<T> q_bar = download_device(
                        b, b.batch.rnea_vjp_q_bar_device(), b.nv() * b.robots(), release);
                    if (!momentum_bar) {
                        return rows_by_batch(q_bar, b.nv(), b.robots());
                    }
                    T* hbar = upload_required_bar(
                        b, 2, *momentum_bar, 6, "momentum_bar must be (batch, 6)");
                    T* h_out = b.scratch_device_locked(3, b.robots() * 6);
                    launch(b, release, [&] {
                        cu::centroidal_momentum_vjp(b.model.device, b.batch, hbar, h_out, nullptr);
                    });
                    Owned<T> mq_bar = download_device(
                        b, b.batch.rnea_vjp_q_bar_device(), b.nv() * b.robots(), release);
                    for (std::size_t i = 0; i < b.nv() * b.robots(); ++i) {
                        q_bar.data()[i] += mq_bar.data()[i];
                    }
                    return nb::make_tuple(rows_by_batch(q_bar, b.nv(), b.robots()),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release));
                },
                "batch"_a, "map_bar"_a = none, nb::kw_only(), "inertia_bar"_a = none,
                "momentum_bar"_a = none, "release_gil"_a = true,
                "q_bar (or (q_bar, v_bar) with momentum_bar) of centroidal_map.");
            m.def(
                "centroidal_map_time_variation_vjp",
                [=](B& b, const In3<T>& map_rate_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    auto cols = transpose_jacobian_bar(
                        map_rate_bar, b.robots(), 6, b.nv(), "map_rate_bar must be (batch, 6, nv)");
                    T* bar = b.scratch_device_locked(0, cols.size());
                    cu::detail::copy_to_device(bar, cols.data(), cols.size());
                    launch(b, release, [&] {
                        cu::centroidal_map_time_variation_vjp(
                            b.model.device, b.batch, bar, nullptr);
                    });
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release));
                },
                "batch"_a, "map_rate_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar) of centroidal_map_time_variation for a (batch, 6, nv) cotangent.");
            m.def(
                "constrained_aba_vjp",
                [=](B& b, const In2<T>& a_bar, const std::optional<In2<T>>& lambda_bar,
                    const PyConstraintSettings* settings, const std::optional<In2<T>>& references,
                    const std::optional<In2<T>>& lambda_guess, nb::handle param_grads,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    T* abar = upload_required_bar(b, 0, a_bar, n, "a_bar must be (batch, nv)");
                    T* lbar = upload_optional_bar(
                        b, 1, lambda_bar, rows, "lambda_bar must be (batch, force_dimension)");
                    T* refs = upload_optional_bar(b, 2, references,
                        static_cast<std::size_t>(b.batch.contact_count()) * 7,
                        "references must be (batch, 7 * contacts)");
                    auto s = constraint_settings<T>(settings);
                    T* a = b.scratch_device_locked(3, b.robots() * n);
                    T* lambda = b.scratch_device_locked(4, b.robots() * rows);
                    if (lambda_guess) {
                        require(
                            lambda_guess->shape(0) == b.robots() && lambda_guess->shape(1) == rows,
                            "lambda_guess must be (batch, force_dimension)");
                        cu::detail::copy_to_device(
                            lambda, lambda_guess->data(), lambda_guess->size());
                        s.warm_start = true;
                    }
                    T* q_bar = b.scratch_device_locked(5, b.robots() * n);
                    T* v_bar = b.scratch_device_locked(6, b.robots() * n);
                    T* tau_bar = b.scratch_device_locked(7, b.robots() * n);
                    CudaHostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), n, b.model.device_id);
                    launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::constrained_aba_vjp(b.model.device, b.batch, s, abar, lbar, a,
                                lambda, q_bar, v_bar, tau_bar, pgrads.get(), refs, nullptr);
                        } else {
                            cu::constrained_aba_vjp(b.model.device, b.batch, s, abar, lbar, a,
                                lambda, q_bar, v_bar, tau_bar, refs, nullptr);
                        }
                    });
                    Owned<T> a_h = download_device(b, a, b.robots() * n, release);
                    Owned<T> l_h = download_device(b, lambda, b.robots() * rows, release);
                    Owned<T> qb_h = download_device(b, q_bar, b.robots() * n, release);
                    Owned<T> vb_h = download_device(b, v_bar, b.robots() * n, release);
                    Owned<T> tb_h = download_device(b, tau_bar, b.robots() * n, release);
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(rows_by_batch(a_h, n, b.robots()),
                        rows_by_batch(l_h, rows, b.robots()), rows_by_batch(qb_h, n, b.robots()),
                        rows_by_batch(vb_h, n, b.robots()), rows_by_batch(tb_h, n, b.robots()));
                    return pgrads.active() ? append_to_tuple(res, pgrads.host.result) : res;
                },
                "batch"_a, "a_bar"_a, nb::kw_only(), "lambda_bar"_a = none, "settings"_a = none,
                "references"_a = none, "lambda_guess"_a = none,
                nb::arg("param_grads").none() = nb::none(), "release_gil"_a = true,
                "(a, lambda, q_bar, v_bar, tau_bar[, param_grads]) of constrained_aba.");
            m.def(
                "impulse_dynamics_vjp",
                [=](B& b, const In2<T>& v_plus_bar, const std::optional<In2<T>>& impulse_bar,
                    T restitution, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& impulse_guess, nb::handle param_grads,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    T* vbar = upload_required_bar(
                        b, 0, v_plus_bar, n, "v_plus_bar must be (batch, nv)");
                    T* ibar = upload_optional_bar(
                        b, 1, impulse_bar, rows, "impulse_bar must be (batch, force_dimension)");
                    auto s = constraint_settings<T>(settings);
                    T* v_plus = b.scratch_device_locked(2, b.robots() * n);
                    T* impulse = b.scratch_device_locked(3, b.robots() * rows);
                    if (impulse_guess) {
                        require(impulse_guess->shape(0) == b.robots()
                                && impulse_guess->shape(1) == rows,
                            "impulse_guess must be (batch, force_dimension)");
                        cu::detail::copy_to_device(
                            impulse, impulse_guess->data(), impulse_guess->size());
                        s.warm_start = true;
                    }
                    T* q_bar = b.scratch_device_locked(4, b.robots() * n);
                    T* v_bar = b.scratch_device_locked(5, b.robots() * n);
                    CudaHostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), n, b.model.device_id);
                    launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::impulse_dynamics_vjp(b.model.device, b.batch, restitution, s, vbar,
                                ibar, v_plus, impulse, q_bar, v_bar, pgrads.get(), nullptr);
                        } else {
                            cu::impulse_dynamics_vjp(b.model.device, b.batch, restitution, s, vbar,
                                ibar, v_plus, impulse, q_bar, v_bar, nullptr);
                        }
                    });
                    Owned<T> vp_h = download_device(b, v_plus, b.robots() * n, release);
                    Owned<T> im_h = download_device(b, impulse, b.robots() * rows, release);
                    Owned<T> qb_h = download_device(b, q_bar, b.robots() * n, release);
                    Owned<T> vb_h = download_device(b, v_bar, b.robots() * n, release);
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(rows_by_batch(vp_h, n, b.robots()),
                        rows_by_batch(im_h, rows, b.robots()), rows_by_batch(qb_h, n, b.robots()),
                        rows_by_batch(vb_h, n, b.robots()));
                    return pgrads.active() ? append_to_tuple(res, pgrads.host.result) : res;
                },
                "batch"_a, "v_plus_bar"_a, nb::kw_only(), "impulse_bar"_a = none,
                "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                nb::arg("param_grads").none() = nb::none(), "release_gil"_a = true,
                "(v_plus, impulse, q_bar, v_bar[, param_grads]) of impulse_dynamics.");
            m.def(
                "step_vjp",
                [=](B& b, T dt, const In2<T>& v_next, const std::optional<In2<T>>& q_next_bar,
                    const std::optional<In2<T>>& v_next_bar, nb::handle param_grads, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n = b.nv();
                    T* next = upload_required_bar(b, 0, v_next, n, "v_next must be (batch, nv)");
                    T* pq = upload_optional_bar(
                        b, 1, q_next_bar, n, "q_next_bar must be (batch, nv)");
                    T* pv = upload_optional_bar(
                        b, 2, v_next_bar, n, "v_next_bar must be (batch, nv)");
                    T* q_bar = b.scratch_device_locked(3, b.robots() * n);
                    T* v_bar = b.scratch_device_locked(4, b.robots() * n);
                    T* tau_bar = b.scratch_device_locked(5, b.robots() * n);
                    CudaHostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), n, b.model.device_id);
                    launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::step_vjp(b.model.device, b.batch, dt, next, pq, pv, q_bar, v_bar,
                                tau_bar, pgrads.get(), nullptr);
                        } else {
                            cu::step_vjp(b.model.device, b.batch, dt, next, pq, pv, q_bar, v_bar,
                                tau_bar, nullptr);
                        }
                    });
                    Owned<T> qb_h = download_device(b, q_bar, b.robots() * n, release);
                    Owned<T> vb_h = download_device(b, v_bar, b.robots() * n, release);
                    Owned<T> tb_h = download_device(b, tau_bar, b.robots() * n, release);
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(rows_by_batch(qb_h, n, b.robots()),
                        rows_by_batch(vb_h, n, b.robots()), rows_by_batch(tb_h, n, b.robots()));
                    return pgrads.active() ? append_to_tuple(res, pgrads.host.result) : res;
                },
                "batch"_a, "dt"_a, "v_next"_a, nb::kw_only(), "q_next_bar"_a = none,
                "v_next_bar"_a = none, nb::arg("param_grads").none() = nb::none(),
                "release_gil"_a = true, "(q_bar, v_bar, tau_bar[, param_grads]) of step.");
            m.def(
                "constrained_step_vjp",
                [=](B& b, T dt, const In2<T>& v_next, const std::optional<In2<T>>& q_next_bar,
                    const std::optional<In2<T>>& v_next_bar,
                    const std::optional<In2<T>>& lambda_bar, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& references,
                    const std::optional<In2<T>>& lambda_guess, nb::handle param_grads,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    T* refs = upload_optional_bar(b, 0, references,
                        static_cast<std::size_t>(b.batch.contact_count()) * 7,
                        "references must be (batch, 7 * contacts)");
                    T* next = upload_required_bar(b, 1, v_next, n, "v_next must be (batch, nv)");
                    T* pq = upload_optional_bar(
                        b, 2, q_next_bar, n, "q_next_bar must be (batch, nv)");
                    T* pv = upload_optional_bar(
                        b, 3, v_next_bar, n, "v_next_bar must be (batch, nv)");
                    T* pl = upload_optional_bar(
                        b, 4, lambda_bar, rows, "lambda_bar must be (batch, force_dimension)");
                    auto s = constraint_settings<T>(settings);
                    T* lambda = b.scratch_device_locked(5, b.robots() * rows);
                    if (lambda_guess) {
                        require(
                            lambda_guess->shape(0) == b.robots() && lambda_guess->shape(1) == rows,
                            "lambda_guess must be (batch, force_dimension)");
                        cu::detail::copy_to_device(
                            lambda, lambda_guess->data(), lambda_guess->size());
                        s.warm_start = true;
                    }
                    T* q_bar = b.scratch_device_locked(6, b.robots() * n);
                    T* v_bar = b.scratch_device_locked(7, b.robots() * n);
                    T* tau_bar = b.scratch_device_locked(8, b.robots() * n);
                    CudaHostParameterCotangents<T> pgrads(
                        param_grads, b.robots(), b.bodies(), n, b.model.device_id);
                    launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::constrained_step_vjp(b.model.device, b.batch, s, dt, next, pq, pv,
                                pl, lambda, q_bar, v_bar, tau_bar, pgrads.get(), refs, nullptr);
                        } else {
                            cu::constrained_step_vjp(b.model.device, b.batch, s, dt, next, pq, pv,
                                pl, lambda, q_bar, v_bar, tau_bar, refs, nullptr);
                        }
                    });
                    Owned<T> l_h = download_device(b, lambda, b.robots() * rows, release);
                    Owned<T> qb_h = download_device(b, q_bar, b.robots() * n, release);
                    Owned<T> vb_h = download_device(b, v_bar, b.robots() * n, release);
                    Owned<T> tb_h = download_device(b, tau_bar, b.robots() * n, release);
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(rows_by_batch(l_h, rows, b.robots()),
                        rows_by_batch(qb_h, n, b.robots()), rows_by_batch(vb_h, n, b.robots()),
                        rows_by_batch(tb_h, n, b.robots()));
                    return pgrads.active() ? append_to_tuple(res, pgrads.host.result) : res;
                },
                "batch"_a, "dt"_a, "v_next"_a, nb::kw_only(), "q_next_bar"_a = none,
                "v_next_bar"_a = none, "lambda_bar"_a = none, "settings"_a = none,
                "references"_a = none, "lambda_guess"_a = none,
                nb::arg("param_grads").none() = nb::none(), "release_gil"_a = true,
                "(lambda, q_bar, v_bar, tau_bar[, param_grads]) of constrained_step.");
            m.def(
                "integrate_vjp",
                [=](B& b, const In2<T>& q, const In2<T>& v, T dt, const In2<T>& q_next_bar,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n = b.nv();
                    T* pq = upload_required_bar(b, 0, q, b.nq(), "q must be (batch, nq)");
                    T* pv = upload_required_bar(b, 1, v, n, "v must be (batch, nv)");
                    T* bar = upload_required_bar(
                        b, 2, q_next_bar, n, "q_next_bar must be (batch, nv)");
                    T* q_bar = b.scratch_device_locked(3, b.robots() * n);
                    T* v_bar = b.scratch_device_locked(4, b.robots() * n);
                    launch(b, release, [&] {
                        cu::integrate_vjp(
                            b.model.device, b.batch, pq, pv, dt, bar, q_bar, v_bar, nullptr);
                    });
                    Owned<T> qb_h = download_device(b, q_bar, b.robots() * n, release);
                    Owned<T> vb_h = download_device(b, v_bar, b.robots() * n, release);
                    return nb::make_tuple(
                        rows_by_batch(qb_h, n, b.robots()), rows_by_batch(vb_h, n, b.robots()));
                },
                "batch"_a, "q"_a, "v"_a, "dt"_a, "q_next_bar"_a, nb::kw_only(),
                "release_gil"_a = true, "(q_bar, v_bar) of configuration integrate.");
            m.def(
                "difference_vjp",
                [=](B& b, const In2<T>& q0, const In2<T>& q1, const In2<T>& v_bar, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n = b.nv();
                    T* p0 = upload_required_bar(b, 0, q0, b.nq(), "q0 must be (batch, nq)");
                    T* p1 = upload_required_bar(b, 1, q1, b.nq(), "q1 must be (batch, nq)");
                    T* bar = upload_required_bar(b, 2, v_bar, n, "v_bar must be (batch, nv)");
                    T* q0_bar = b.scratch_device_locked(3, b.robots() * n);
                    T* q1_bar = b.scratch_device_locked(4, b.robots() * n);
                    launch(b, release, [&] {
                        cu::difference_vjp(
                            b.model.device, b.batch, p0, p1, bar, q0_bar, q1_bar, nullptr);
                    });
                    Owned<T> q0b_h = download_device(b, q0_bar, b.robots() * n, release);
                    Owned<T> q1b_h = download_device(b, q1_bar, b.robots() * n, release);
                    return nb::make_tuple(
                        rows_by_batch(q0b_h, n, b.robots()), rows_by_batch(q1b_h, n, b.robots()));
                },
                "batch"_a, "q0"_a, "q1"_a, "v_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q0_bar, q1_bar) of configuration difference.");
            m.def(
                "interpolate_vjp",
                [=](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, const In2<T>& q_bar,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n = b.nv();
                    T* p0 = upload_required_bar(b, 0, q0, b.nq(), "q0 must be (batch, nq)");
                    T* p1 = upload_required_bar(b, 1, q1, b.nq(), "q1 must be (batch, nq)");
                    T* bar = upload_required_bar(b, 2, q_bar, n, "q_bar must be (batch, nv)");
                    T* q0_bar = b.scratch_device_locked(3, b.robots() * n);
                    T* q1_bar = b.scratch_device_locked(4, b.robots() * n);
                    T* alpha_bar = b.scratch_device_locked(5, b.robots());
                    launch(b, release, [&] {
                        cu::interpolate_vjp(b.model.device, b.batch, p0, p1, alpha, bar, q0_bar,
                            q1_bar, alpha_bar, nullptr);
                    });
                    Owned<T> q0b_h = download_device(b, q0_bar, b.robots() * n, release);
                    Owned<T> q1b_h = download_device(b, q1_bar, b.robots() * n, release);
                    Owned<T> ab_h = download_device(b, alpha_bar, b.robots(), release);
                    return nb::make_tuple(rows_by_batch(q0b_h, n, b.robots()),
                        rows_by_batch(q1b_h, n, b.robots()), make_vector(ab_h, b.robots()));
                },
                "batch"_a, "q0"_a, "q1"_a, "alpha"_a, "q_bar"_a, nb::kw_only(),
                "release_gil"_a = true,
                "(q0_bar, q1_bar, alpha_bar) of configuration interpolate.");

            // Host-NumPy JVP wrappers (mirroring every *_jvp_cuda op + energy/mass JVPs for NumPy
            // callers).
            const auto as_3d = [](Owned<T>& d, std::size_t b0, std::size_t b1, std::size_t b2) {
                return nb::cast(
                    nb::ndarray<nb::numpy, T, nb::ndim<3>>(d.data(), { b0, b1, b2 }, d.owner));
            };
            const auto zero_scratch = [](B& b, int slot, std::size_t count) -> T* {
                std::lock_guard<std::mutex> lock(b.mutex);
                T* dst = b.batch.scratch_device(slot, count);
                if (count > 0) {
                    cu::detail::check(cudaMemset(dst, 0, count * sizeof(T)), "cudaMemset scratch");
                }
                return dst;
            };

            m.def(
                "center_of_mass_jvp",
                [=](B& b, bool velocity, bool acceleration, bool release) -> nb::object {
                    require(!acceleration || velocity, "the acceleration needs the velocity too");
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    if (!velocity) {
                        launch(b, release,
                            [&] { cu::center_of_mass_jvp(b.model.device, b.batch, nullptr); });
                        sync(b, release);
                        return nb::make_tuple(fetch_com(b, release), fetch_vcom(b, release));
                    }
                    articulus::TangentGroup<T> tangents;
                    tangents.count = 1;
                    tangents.dq = b.batch.dq_data();
                    tangents.dv = b.batch.dv_data();
                    tangents.da = acceleration ? b.batch.da_data() : nullptr;
                    const std::size_t n3 = b.robots() * 3;
                    T* com = b.scratch_device_locked(0, n3);
                    T* dcom = b.scratch_device_locked(1, n3);
                    T* vel = b.scratch_device_locked(2, n3);
                    T* dvel = b.scratch_device_locked(3, n3);
                    T* acc = acceleration ? b.scratch_device_locked(4, n3) : nullptr;
                    T* dacc = acceleration ? b.scratch_device_locked(5, n3) : nullptr;
                    launch(b, release, [&] {
                        cu::center_of_mass_jvp(b.model.device, b.batch, tangents, com, dcom, vel,
                            dvel, acc, dacc, nullptr);
                    });
                    Owned<T> c_h = download_device(b, com, n3, release);
                    Owned<T> dc_h = download_device(b, dcom, n3, release);
                    Owned<T> v_h = download_device(b, vel, n3, release);
                    Owned<T> dv_h = download_device(b, dvel, n3, release);
                    if (!acceleration) {
                        return nb::make_tuple(nb::make_tuple(rows_by_batch(c_h, 3, b.robots()),
                                                  rows_by_batch(v_h, 3, b.robots())),
                            nb::make_tuple(rows_by_batch(dc_h, 3, b.robots()),
                                rows_by_batch(dv_h, 3, b.robots())));
                    }
                    Owned<T> a_h = download_device(b, acc, n3, release);
                    Owned<T> da_h = download_device(b, dacc, n3, release);
                    return nb::make_tuple(
                        nb::make_tuple(rows_by_batch(c_h, 3, b.robots()),
                            rows_by_batch(v_h, 3, b.robots()), rows_by_batch(a_h, 3, b.robots())),
                        nb::make_tuple(rows_by_batch(dc_h, 3, b.robots()),
                            rows_by_batch(dv_h, 3, b.robots()),
                            rows_by_batch(da_h, 3, b.robots())));
                },
                "batch"_a, nb::kw_only(), "velocity"_a = false, "acceleration"_a = false,
                "release_gil"_a = true,
                "JVP of center_of_mass: (com, dcom), or ((com, vel), (dcom, dvel)) with "
                "velocity=True, or ((com, vel, acc), (dcom, dvel, dacc)) with acceleration=True.");
            m.def(
                "center_of_mass_jacobian_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t count = b.robots() * b.nv() * 3;
                    T* J = zero_scratch(b, 0, count);
                    T* dJ = zero_scratch(b, 1, count);
                    launch(b, release, [&] {
                        cu::center_of_mass_jacobian_jvp(b.model.device, b.batch, J, dJ, nullptr);
                    });
                    Owned<T> j_h = download_device(b, J, count, release);
                    Owned<T> dj_h = download_device(b, dJ, count, release);
                    return nb::make_tuple(column_major_batch(j_h, 3, b.nv(), b.robots()),
                        column_major_batch(dj_h, 3, b.nv(), b.robots()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(J_com, dJ_com) along the uploaded dq, each (batch, 3, nv).");
            m.def(
                "frame_kinematics_jvp",
                [=](B& b, const std::vector<int>& frames, bool velocity, bool acceleration,
                    ReferenceFrame reference, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t nf = frames.size();
                    const std::size_t count = b.robots() * nf * 6;
                    T* dp = b.scratch_device_locked(0, count);
                    T* dv = velocity ? b.scratch_device_locked(1, count) : nullptr;
                    T* da = acceleration ? b.scratch_device_locked(2, count) : nullptr;
                    launch(b, release, [&] {
                        cu::frame_kinematics_jvp(b.model.device, b.batch, frames, dp, dv, da,
                            static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), reference, nullptr);
                    });
                    Owned<T> dp_h = download_device(b, dp, count, release);
                    nb::object dv_out = nb::none();
                    nb::object da_out = nb::none();
                    if (velocity) {
                        Owned<T> dv_h = download_device(b, dv, count, release);
                        dv_out = as_3d(dv_h, b.robots(), nf, 6);
                    }
                    if (acceleration) {
                        Owned<T> da_h = download_device(b, da, count, release);
                        da_out = as_3d(da_h, b.robots(), nf, 6);
                    }
                    return nb::make_tuple(as_3d(dp_h, b.robots(), nf, 6), dv_out, da_out);
                },
                "batch"_a, "frames"_a, nb::kw_only(), "velocity"_a = false,
                "acceleration"_a = false, "reference"_a = local, "release_gil"_a = true,
                "(dpose, dvelocity, dacceleration) of frame_kinematics along uploaded tangents.");
            m.def(
                "frame_jacobian_jvp",
                [=](B& b, int frame, ReferenceFrame reference, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t count = b.robots() * b.nv() * 6;
                    T* J = zero_scratch(b, 0, count);
                    T* dJ = zero_scratch(b, 1, count);
                    launch(b, release, [&] {
                        cu::frame_jacobian_jvp(
                            b.model.device, b.batch, frame, J, dJ, reference, nullptr);
                    });
                    Owned<T> j_h = download_device(b, J, count, release);
                    Owned<T> dj_h = download_device(b, dJ, count, release);
                    return nb::make_tuple(column_major_batch(j_h, 6, b.nv(), b.robots()),
                        column_major_batch(dj_h, 6, b.nv(), b.robots()));
                },
                "batch"_a, "frame"_a, nb::kw_only(), "reference"_a = local, "release_gil"_a = true,
                "(J, dJ) of frame_jacobian along the uploaded dq, each (batch, 6, nv).");
            m.def(
                "body_jacobian_jvp",
                [=](B& b, int body, ReferenceFrame reference, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t count = b.robots() * b.nv() * 6;
                    T* J = zero_scratch(b, 0, count);
                    T* dJ = zero_scratch(b, 1, count);
                    launch(b, release, [&] {
                        cu::body_jacobian_jvp(
                            b.model.device, b.batch, body, J, dJ, reference, nullptr);
                    });
                    Owned<T> j_h = download_device(b, J, count, release);
                    Owned<T> dj_h = download_device(b, dJ, count, release);
                    return nb::make_tuple(column_major_batch(j_h, 6, b.nv(), b.robots()),
                        column_major_batch(dj_h, 6, b.nv(), b.robots()));
                },
                "batch"_a, "body"_a, nb::kw_only(), "reference"_a = local, "release_gil"_a = true,
                "(J, dJ) of body_jacobian along the uploaded dq, each (batch, 6, nv).");
            m.def(
                "nonlinear_effects_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    launch(b, release,
                        [&] { cu::nonlinear_effects_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of nonlinear_effects along the uploaded (dq, dv).");
            m.def(
                "generalized_gravity_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    launch(b, release,
                        [&] { cu::generalized_gravity_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(g, dg) of generalized_gravity along the uploaded dq.");
            m.def(
                "mass_matvec_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    launch(b, release,
                        [&] { cu::detail::mass_matvec_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of M(q) x (x in a slot, dx in da slot) along uploaded (dq, da).");
            m.def(
                "inverse_mass_matvec_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    launch(b, release, [&] {
                        cu::detail::inverse_mass_matvec_jvp(b.model.device, b.batch, nullptr);
                    });
                    return nb::make_tuple(fetch_acc(b, release),
                        download_nv(b, b.batch.aba_jvp_da_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(z, dz) of M(q)^-1 x (x in tau slot, dx in dtau slot) along uploaded (dq, dtau).");
            m.def(
                "potential_energy_jvp",
                [=](B& b, const In2<T>& dq, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* dq_dev = upload_required_bar(b, 0, dq, b.nv(), "dq must be (batch, nv)");
                    T* energy = b.scratch_device_locked(1, b.robots());
                    T* denergy = b.scratch_device_locked(2, b.robots());
                    articulus::TangentGroup<T> tangents(1);
                    tangents.dq = dq_dev;
                    launch(b, release, [&] {
                        cu::potential_energy_jvp(
                            b.model.device, b.batch, tangents, energy, denergy, nullptr);
                    });
                    Owned<T> e_host = download_device(b, energy, b.robots(), release);
                    Owned<T> de_host = download_device(b, denergy, b.robots(), release);
                    return nb::make_tuple(rows_by_batch(e_host, 1, b.robots()),
                        rows_by_batch(de_host, 1, b.robots()));
                },
                "batch"_a, "dq"_a, nb::kw_only(), "release_gil"_a = true,
                "(V, dV) of potential_energy along dq, each (batch, 1).");
            m.def(
                "kinetic_energy_jvp",
                [=](B& b, const In2<T>& dq, const In2<T>& dv, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* dq_dev = upload_required_bar(b, 0, dq, b.nv(), "dq must be (batch, nv)");
                    T* dv_dev = upload_required_bar(b, 1, dv, b.nv(), "dv must be (batch, nv)");
                    T* energy = b.scratch_device_locked(2, b.robots());
                    T* denergy = b.scratch_device_locked(3, b.robots());
                    articulus::TangentGroup<T> tangents(1);
                    tangents.dq = dq_dev;
                    tangents.dv = dv_dev;
                    launch(b, release, [&] {
                        cu::kinetic_energy_jvp(
                            b.model.device, b.batch, tangents, energy, denergy, nullptr);
                    });
                    Owned<T> e_host = download_device(b, energy, b.robots(), release);
                    Owned<T> de_host = download_device(b, denergy, b.robots(), release);
                    return nb::make_tuple(rows_by_batch(e_host, 1, b.robots()),
                        rows_by_batch(de_host, 1, b.robots()));
                },
                "batch"_a, "dq"_a, "dv"_a, nb::kw_only(), "release_gil"_a = true,
                "(T, dT) of kinetic_energy along (dq, dv), each (batch, 1).");
            m.def(
                "coriolis_matrix_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t count = b.robots() * b.nv() * b.nv();
                    T* C = b.scratch_device_locked(0, count);
                    T* dC = b.scratch_device_locked(1, count);
                    launch(b, release,
                        [&] { cu::coriolis_matrix_jvp(b.model.device, b.batch, C, dC, nullptr); });
                    Owned<T> c_h = download_device(b, C, count, release);
                    Owned<T> dc_h = download_device(b, dC, count, release);
                    return nb::make_tuple(as_3d(c_h, b.robots(), b.nv(), b.nv()),
                        as_3d(dc_h, b.robots(), b.nv(), b.nv()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(C, dC) of coriolis_matrix along uploaded (dq, dv), each (batch, nv, nv).");
            m.def(
                "coriolis_matvec_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    launch(b, release,
                        [&] { cu::coriolis_matvec_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of C(q, v) x (x in a slot) along uploaded (dq, dv, da).");
            m.def(
                "coriolis_transpose_matvec_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    launch(b, release, [&] {
                        cu::coriolis_transpose_matvec_jvp(b.model.device, b.batch, nullptr);
                    });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of C(q, v)^T x (x in a slot) along uploaded (dq, dv, da).");
            m.def(
                "centroidal_momentum_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n6 = b.robots() * 6;
                    T* h = b.scratch_device_locked(0, n6);
                    T* dh = b.scratch_device_locked(1, n6);
                    launch(b, release, [&] {
                        cu::centroidal_momentum_jvp(b.model.device, b.batch, h, dh, nullptr);
                    });
                    Owned<T> h_h = download_device(b, h, n6, release);
                    Owned<T> dh_h = download_device(b, dh, n6, release);
                    return nb::make_tuple(
                        rows_by_batch(h_h, 6, b.robots()), rows_by_batch(dh_h, 6, b.robots()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(h, dh) of centroidal_momentum along uploaded (dq, dv), each (batch, 6).");
            m.def(
                "centroidal_momentum_time_variation_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n6 = b.robots() * 6;
                    T* dh = b.scratch_device_locked(0, n6);
                    T* ddh = b.scratch_device_locked(1, n6);
                    launch(b, release, [&] {
                        cu::centroidal_momentum_time_variation_jvp(
                            b.model.device, b.batch, dh, ddh, nullptr);
                    });
                    Owned<T> dh_h = download_device(b, dh, n6, release);
                    Owned<T> ddh_h = download_device(b, ddh, n6, release);
                    return nb::make_tuple(
                        rows_by_batch(dh_h, 6, b.robots()), rows_by_batch(ddh_h, 6, b.robots()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(dh, ddh) of centroidal_momentum_time_variation along uploaded (dq, dv, da).");
            m.def(
                "centroidal_map_jvp",
                [=](B& b, bool velocity, bool release) -> nb::object {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t nm = b.robots() * b.nv() * 6;
                    T* map = b.scratch_device_locked(0, nm);
                    T* dmap = b.scratch_device_locked(1, nm);
                    if (!velocity) {
                        launch(b, release, [&] {
                            cu::centroidal_map_jvp(b.model.device, b.batch, map, dmap,
                                static_cast<T*>(nullptr), static_cast<T*>(nullptr), nullptr);
                        });
                        Owned<T> m_h = download_device(b, map, nm, release);
                        Owned<T> dm_h = download_device(b, dmap, nm, release);
                        return nb::make_tuple(column_major_batch(m_h, 6, b.nv(), b.robots()),
                            column_major_batch(dm_h, 6, b.nv(), b.robots()));
                    }
                    const std::size_t n36 = b.robots() * 36;
                    const std::size_t n6 = b.robots() * 6;
                    T* inertia = b.scratch_device_locked(2, n36);
                    T* dinertia = b.scratch_device_locked(3, n36);
                    T* momentum = b.scratch_device_locked(4, n6);
                    T* dmomentum = b.scratch_device_locked(5, n6);
                    launch(b, release, [&] {
                        cu::centroidal_map_jvp(
                            b.model.device, b.batch, map, dmap, inertia, dinertia, nullptr);
                        cu::centroidal_momentum_jvp(
                            b.model.device, b.batch, momentum, dmomentum, nullptr);
                    });
                    Owned<T> m_h = download_device(b, map, nm, release);
                    Owned<T> dm_h = download_device(b, dmap, nm, release);
                    Owned<T> i_h = download_device(b, inertia, n36, release);
                    Owned<T> di_h = download_device(b, dinertia, n36, release);
                    Owned<T> h_h = download_device(b, momentum, n6, release);
                    Owned<T> dh_h = download_device(b, dmomentum, n6, release);
                    return nb::make_tuple(
                        nb::make_tuple(column_major_batch(m_h, 6, b.nv(), b.robots()),
                            as_3d(i_h, b.robots(), 6, 6), rows_by_batch(h_h, 6, b.robots())),
                        nb::make_tuple(column_major_batch(dm_h, 6, b.nv(), b.robots()),
                            as_3d(di_h, b.robots(), 6, 6), rows_by_batch(dh_h, 6, b.robots())));
                },
                "batch"_a, nb::kw_only(), "velocity"_a = false, "release_gil"_a = true,
                "(map, dmap) of centroidal_map along uploaded dq; with velocity=True returns "
                "((map, inertia, momentum), (dmap, dinertia, dmomentum)).");
            m.def(
                "centroidal_map_time_variation_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t nm = b.robots() * b.nv() * 6;
                    T* rate = b.scratch_device_locked(0, nm);
                    T* drate = b.scratch_device_locked(1, nm);
                    launch(b, release, [&] {
                        cu::centroidal_map_time_variation_jvp(
                            b.model.device, b.batch, rate, drate, nullptr);
                    });
                    Owned<T> r_h = download_device(b, rate, nm, release);
                    Owned<T> dr_h = download_device(b, drate, nm, release);
                    return nb::make_tuple(column_major_batch(r_h, 6, b.nv(), b.robots()),
                        column_major_batch(dr_h, 6, b.nv(), b.robots()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(dA_G, d(dA_G)) of centroidal_map_time_variation along uploaded (dq, dv).");
            m.def(
                "centroidal_map_matvec_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n6 = b.robots() * 6;
                    T* h = b.scratch_device_locked(0, n6);
                    T* dh = b.scratch_device_locked(1, n6);
                    launch(b, release, [&] {
                        cu::centroidal_map_matvec_jvp(b.model.device, b.batch, h, dh, nullptr);
                    });
                    Owned<T> h_h = download_device(b, h, n6, release);
                    Owned<T> dh_h = download_device(b, dh, n6, release);
                    return nb::make_tuple(
                        rows_by_batch(h_h, 6, b.robots()), rows_by_batch(dh_h, 6, b.robots()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(h, dh) of A_G(q) x (x in a slot, dx in da slot) along uploaded (dq, da).");
            m.def(
                "centroidal_map_transpose_matvec_jvp",
                [=](B& b, const In2<T>& f, const In2<T>& df, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* pf = upload_required_bar(b, 0, f, 6, "f must be (batch, 6)");
                    T* pdf = upload_required_bar(b, 1, df, 6, "df must be (batch, 6)");
                    launch(b, release, [&] {
                        cu::centroidal_map_transpose_matvec_jvp(
                            b.model.device, b.batch, pf, pdf, nullptr);
                    });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, "f"_a, "df"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of A_G(q)^T f along uploaded dq and df.");
            m.def(
                "centroidal_map_time_variation_matvec_jvp",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t n6 = b.robots() * 6;
                    T* h = b.scratch_device_locked(0, n6);
                    T* dh = b.scratch_device_locked(1, n6);
                    launch(b, release, [&] {
                        cu::centroidal_map_time_variation_matvec_jvp(
                            b.model.device, b.batch, h, dh, nullptr);
                    });
                    Owned<T> h_h = download_device(b, h, n6, release);
                    Owned<T> dh_h = download_device(b, dh, n6, release);
                    return nb::make_tuple(
                        rows_by_batch(h_h, 6, b.robots()), rows_by_batch(dh_h, 6, b.robots()));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(h, dh) of dA_G(q, v) x (x in a slot, dx in da slot) along uploaded (dq, dv, "
                "da).");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_jvp",
                [=](B& b, const In2<T>& f, const In2<T>& df, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    T* pf = upload_required_bar(b, 0, f, 6, "f must be (batch, 6)");
                    T* pdf = upload_required_bar(b, 1, df, 6, "df must be (batch, 6)");
                    launch(b, release, [&] {
                        cu::centroidal_map_time_variation_transpose_matvec_jvp(
                            b.model.device, b.batch, pf, pdf, nullptr);
                    });
                    return nb::make_tuple(fetch_tau(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, "f"_a, "df"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of dA_G(q, v)^T f along uploaded (dq, dv) and df.");
            m.def(
                "constrained_aba_jvp",
                [=](B& b, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& references,
                    const std::optional<In2<T>>& lambda_guess, nb::handle param_tangents,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    T* refs = upload_optional_bar(b, 0, references,
                        static_cast<std::size_t>(b.batch.contact_count()) * 7,
                        "references must be (batch, 7 * contacts)");
                    auto s = constraint_settings<T>(settings);
                    T* a = b.scratch_device_locked(1, b.robots() * n);
                    T* lambda = b.scratch_device_locked(2, b.robots() * rows);
                    if (lambda_guess) {
                        require(
                            lambda_guess->shape(0) == b.robots() && lambda_guess->shape(1) == rows,
                            "lambda_guess must be (batch, force_dimension)");
                        cu::detail::copy_to_device(
                            lambda, lambda_guess->data(), lambda_guess->size());
                        s.warm_start = true;
                    }
                    T* da = b.scratch_device_locked(3, b.robots() * n);
                    T* dlambda = b.scratch_device_locked(4, b.robots() * rows);
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), n, b.model.device_id);
                    launch(b, release, [&] {
                        if (params.active()) {
                            cu::constrained_aba_jvp(b.model.device, b.batch, s, params.get(), a,
                                lambda, da, dlambda, refs, nullptr);
                        } else {
                            cu::constrained_aba_jvp(
                                b.model.device, b.batch, s, a, lambda, da, dlambda, refs, nullptr);
                        }
                    });
                    Owned<T> a_h = download_device(b, a, b.robots() * n, release);
                    Owned<T> l_h = download_device(b, lambda, b.robots() * rows, release);
                    Owned<T> da_h = download_device(b, da, b.robots() * n, release);
                    Owned<T> dl_h = download_device(b, dlambda, b.robots() * rows, release);
                    return nb::make_tuple(rows_by_batch(a_h, n, b.robots()),
                        rows_by_batch(l_h, rows, b.robots()), rows_by_batch(da_h, n, b.robots()),
                        rows_by_batch(dl_h, rows, b.robots()));
                },
                "batch"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "release_gil"_a = true, "(a, lambda, da, dlambda) of constrained_aba.");
            m.def(
                "impulse_dynamics_jvp",
                [=](B& b, T restitution, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& impulse_guess, nb::handle param_tangents,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b), n = b.nv();
                    auto s = constraint_settings<T>(settings);
                    T* v_plus = b.scratch_device_locked(0, b.robots() * n);
                    T* impulse = b.scratch_device_locked(1, b.robots() * rows);
                    if (impulse_guess) {
                        require(impulse_guess->shape(0) == b.robots()
                                && impulse_guess->shape(1) == rows,
                            "impulse_guess must be (batch, force_dimension)");
                        cu::detail::copy_to_device(
                            impulse, impulse_guess->data(), impulse_guess->size());
                        s.warm_start = true;
                    }
                    T* dv_plus = b.scratch_device_locked(2, b.robots() * n);
                    T* dimpulse = b.scratch_device_locked(3, b.robots() * rows);
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), n, b.model.device_id);
                    launch(b, release, [&] {
                        if (params.active()) {
                            cu::impulse_dynamics_jvp(b.model.device, b.batch, restitution, s,
                                params.get(), v_plus, impulse, dv_plus, dimpulse, nullptr);
                        } else {
                            cu::impulse_dynamics_jvp(b.model.device, b.batch, restitution, s,
                                v_plus, impulse, dv_plus, dimpulse, nullptr);
                        }
                    });
                    Owned<T> vp_h = download_device(b, v_plus, b.robots() * n, release);
                    Owned<T> im_h = download_device(b, impulse, b.robots() * rows, release);
                    Owned<T> dvp_h = download_device(b, dv_plus, b.robots() * n, release);
                    Owned<T> dim_h = download_device(b, dimpulse, b.robots() * rows, release);
                    return nb::make_tuple(rows_by_batch(vp_h, n, b.robots()),
                        rows_by_batch(im_h, rows, b.robots()), rows_by_batch(dvp_h, n, b.robots()),
                        rows_by_batch(dim_h, rows, b.robots()));
                },
                "batch"_a, nb::kw_only(), "restitution"_a = T(0), "settings"_a = none,
                "impulse_guess"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "release_gil"_a = true,
                "(v_plus, impulse, dv_plus, dimpulse) of impulse_dynamics.");
            m.def(
                "step_jvp",
                [=](B& b, T dt, nb::handle param_tangents, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t nq = b.nq(), nv = b.nv();
                    T* q_next = b.scratch_device_locked(0, b.robots() * nq);
                    T* v_next = b.scratch_device_locked(1, b.robots() * nv);
                    T* dq_next = b.scratch_device_locked(2, b.robots() * nv);
                    T* dv_next = b.scratch_device_locked(3, b.robots() * nv);
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), nv, b.model.device_id);
                    launch(b, release, [&] {
                        if (params.active()) {
                            cu::step_jvp(b.model.device, b.batch, dt, params.get(), q_next, v_next,
                                dq_next, dv_next, nullptr);
                        } else {
                            cu::step_jvp(b.model.device, b.batch, dt, q_next, v_next, dq_next,
                                dv_next, nullptr);
                        }
                    });
                    Owned<T> qn_h = download_device(b, q_next, b.robots() * nq, release);
                    Owned<T> vn_h = download_device(b, v_next, b.robots() * nv, release);
                    Owned<T> dqn_h = download_device(b, dq_next, b.robots() * nv, release);
                    Owned<T> dvn_h = download_device(b, dv_next, b.robots() * nv, release);
                    return nb::make_tuple(rows_by_batch(qn_h, nq, b.robots()),
                        rows_by_batch(vn_h, nv, b.robots()), rows_by_batch(dqn_h, nv, b.robots()),
                        rows_by_batch(dvn_h, nv, b.robots()));
                },
                "batch"_a, "dt"_a, nb::kw_only(), nb::arg("param_tangents").none() = nb::none(),
                "release_gil"_a = true,
                "(q_next, v_next, dq_next, dv_next) of semi-implicit Euler step.");
            m.def(
                "step_derivatives",
                [=](B& b, T dt, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t robots = b.robots(), nq = b.nq(), nv = b.nv(), nv2 = nv * nv;
                    T* dq_dq = b.scratch_device_locked(0, robots * nv2);
                    T* dq_dv = b.scratch_device_locked(1, robots * nv2);
                    T* dq_dtau = b.scratch_device_locked(2, robots * nv2);
                    T* dv_dq = b.scratch_device_locked(3, robots * nv2);
                    T* dv_dv = b.scratch_device_locked(4, robots * nv2);
                    T* dv_dtau = b.scratch_device_locked(5, robots * nv2);
                    T* q_next = b.scratch_device_locked(6, robots * nq);
                    T* v_next = b.scratch_device_locked(7, robots * nv);
                    launch(b, release, [&] {
                        cu::step_derivatives(b.model.device, b.batch, dt, q_next, v_next, dq_dq,
                            dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, nullptr);
                    });
                    Owned<T> dq_dq_h = download_device(b, dq_dq, robots * nv2, release);
                    Owned<T> dq_dv_h = download_device(b, dq_dv, robots * nv2, release);
                    Owned<T> dq_dtau_h = download_device(b, dq_dtau, robots * nv2, release);
                    Owned<T> dv_dq_h = download_device(b, dv_dq, robots * nv2, release);
                    Owned<T> dv_dv_h = download_device(b, dv_dv, robots * nv2, release);
                    Owned<T> dv_dtau_h = download_device(b, dv_dtau, robots * nv2, release);
                    Owned<T> qn_h = download_device(b, q_next, robots * nq, release);
                    Owned<T> vn_h = download_device(b, v_next, robots * nv, release);
                    return nb::make_tuple(matrices_by_batch(dq_dq_h, robots, nv, nv),
                        matrices_by_batch(dq_dv_h, robots, nv, nv),
                        matrices_by_batch(dq_dtau_h, robots, nv, nv),
                        matrices_by_batch(dv_dq_h, robots, nv, nv),
                        matrices_by_batch(dv_dv_h, robots, nv, nv),
                        matrices_by_batch(dv_dtau_h, robots, nv, nv),
                        rows_by_batch(qn_h, nq, robots), rows_by_batch(vn_h, nv, robots));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "release_gil"_a = true,
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "q_next, v_next): host NumPy dense Jacobians of step.");
            m.def(
                "constrained_step_derivatives",
                [=](B& b, T dt, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& references, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t robots = b.robots(), rows = contact_dimension(b), nq = b.nq(),
                                      nv = b.nv(), nv2 = nv * nv, rnv = rows * nv;
                    T* refs = upload_optional_bar(b, 0, references,
                        static_cast<std::size_t>(b.batch.contact_count()) * 7,
                        "references must be (batch, 7 * contacts)");
                    T* dq_dq = b.scratch_device_locked(1, robots * nv2);
                    T* dq_dv = b.scratch_device_locked(2, robots * nv2);
                    T* dq_dtau = b.scratch_device_locked(3, robots * nv2);
                    T* dv_dq = b.scratch_device_locked(4, robots * nv2);
                    T* dv_dv = b.scratch_device_locked(5, robots * nv2);
                    T* dv_dtau = b.scratch_device_locked(6, robots * nv2);
                    T* dl_dq = b.scratch_device_locked(7, robots * rnv);
                    T* dl_dv = b.scratch_device_locked(8, robots * rnv);
                    T* dl_dtau = b.scratch_device_locked(9, robots * rnv);
                    T* q_next = b.scratch_device_locked(10, robots * nq);
                    T* v_next = b.scratch_device_locked(11, robots * nv);
                    T* lambda = b.scratch_device_locked(12, robots * rows);
                    launch(b, release, [&] {
                        cu::constrained_step_derivatives(b.model.device, b.batch,
                            constraint_settings<T>(settings), dt, q_next, v_next, lambda, dq_dq,
                            dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, dl_dq, dl_dv, dl_dtau, refs,
                            nullptr);
                    });
                    Owned<T> dq_dq_h = download_device(b, dq_dq, robots * nv2, release);
                    Owned<T> dq_dv_h = download_device(b, dq_dv, robots * nv2, release);
                    Owned<T> dq_dtau_h = download_device(b, dq_dtau, robots * nv2, release);
                    Owned<T> dv_dq_h = download_device(b, dv_dq, robots * nv2, release);
                    Owned<T> dv_dv_h = download_device(b, dv_dv, robots * nv2, release);
                    Owned<T> dv_dtau_h = download_device(b, dv_dtau, robots * nv2, release);
                    Owned<T> dl_dq_h = download_device(b, dl_dq, robots * rnv, release);
                    Owned<T> dl_dv_h = download_device(b, dl_dv, robots * rnv, release);
                    Owned<T> dl_dtau_h = download_device(b, dl_dtau, robots * rnv, release);
                    Owned<T> qn_h = download_device(b, q_next, robots * nq, release);
                    Owned<T> vn_h = download_device(b, v_next, robots * nv, release);
                    Owned<T> lam_h = download_device(b, lambda, robots * rows, release);
                    return nb::make_tuple(matrices_by_batch(dq_dq_h, robots, nv, nv),
                        matrices_by_batch(dq_dv_h, robots, nv, nv),
                        matrices_by_batch(dq_dtau_h, robots, nv, nv),
                        matrices_by_batch(dv_dq_h, robots, nv, nv),
                        matrices_by_batch(dv_dv_h, robots, nv, nv),
                        matrices_by_batch(dv_dtau_h, robots, nv, nv),
                        matrices_by_batch(dl_dq_h, robots, rows, nv),
                        matrices_by_batch(dl_dv_h, robots, rows, nv),
                        matrices_by_batch(dl_dtau_h, robots, rows, nv),
                        rows_by_batch(qn_h, nq, robots), rows_by_batch(vn_h, nv, robots),
                        rows_by_batch(lam_h, rows, robots));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "release_gil"_a = true,
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "dlambda/dq, dlambda/dv, dlambda/dtau, q_next, v_next, lambda): host NumPy dense "
                "Jacobians of constrained_step.");
            const auto frame_vel_derivs_host
                = [=](B& b, const std::vector<int>& frames, ReferenceFrame reference, bool release,
                      bool single) {
                      const auto call_lock = b.lock_scratch_call();
                      const DeviceGuard device_guard(b.model.device_id);
                      const std::size_t robots = b.robots(), fcount = frames.size(), nv = b.nv(),
                                        dims = fcount * nv * 6;
                      T* dv_dq = b.scratch_device_locked(0, robots * dims);
                      T* dv_dv = b.scratch_device_locked(1, robots * dims);
                      launch(b, release, [&] {
                          cu::frame_velocity_derivatives(b.model.device, b.batch, frames, dv_dq,
                              dv_dv, static_cast<T*>(nullptr), reference, nullptr);
                      });
                      Owned<T> dq_h = download_device(b, dv_dq, robots * dims, release);
                      Owned<T> dv_h = download_device(b, dv_dv, robots * dims, release);
                      if (single) {
                          const std::int64_t rstride = static_cast<std::int64_t>(nv * 6);
                          return nb::make_tuple(make_strided3(dq_h, robots, 6, nv, rstride, 1, 6),
                              make_strided3(dv_h, robots, 6, nv, rstride, 1, 6));
                      }
                      const std::int64_t fstride = static_cast<std::int64_t>(nv * 6);
                      const std::int64_t rstride = static_cast<std::int64_t>(fcount) * fstride;
                      auto to_4d = [&](Owned<T>& buf) {
                          const std::size_t shape[4] = { robots, fcount, 6, nv };
                          const std::int64_t strides[4] = { rstride, fstride, 1, 6 };
                          return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<4>>(
                              buf.data(), 4, shape, buf.owner, strides));
                      };
                      return nb::make_tuple(to_4d(dq_h), to_4d(dv_h));
                  };
            m.def(
                "frame_velocity_derivatives",
                [=](B& b, int frame, ReferenceFrame reference, bool release) {
                    return frame_vel_derivs_host(
                        b, std::vector<int> { frame }, reference, release, true);
                },
                "batch"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "release_gil"_a = true,
                "(dV/dq, dV/dv): host NumPy dense frame velocity derivatives.");
            m.def(
                "frame_velocity_derivatives",
                [=](B& b, const std::vector<int>& frames, ReferenceFrame reference, bool release) {
                    return frame_vel_derivs_host(b, frames, reference, release, false);
                },
                "batch"_a, "frames"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "release_gil"_a = true,
                "(dV/dq, dV/dv): host NumPy dense multi-frame velocity derivatives.");
            const auto frame_acc_derivs_host
                = [=](B& b, const std::vector<int>& frames, ReferenceFrame reference, bool release,
                      bool single) {
                      const auto call_lock = b.lock_scratch_call();
                      const DeviceGuard device_guard(b.model.device_id);
                      const std::size_t robots = b.robots(), fcount = frames.size(), nv = b.nv(),
                                        dims = fcount * nv * 6;
                      T* da_dq = b.scratch_device_locked(0, robots * dims);
                      T* da_dv = b.scratch_device_locked(1, robots * dims);
                      T* da_da = b.scratch_device_locked(2, robots * dims);
                      launch(b, release, [&] {
                          cu::frame_acceleration_derivatives(b.model.device, b.batch, frames, da_dq,
                              da_dv, da_da, static_cast<T*>(nullptr), reference, nullptr);
                      });
                      Owned<T> dq_h = download_device(b, da_dq, robots * dims, release);
                      Owned<T> dv_h = download_device(b, da_dv, robots * dims, release);
                      Owned<T> da_h = download_device(b, da_da, robots * dims, release);
                      if (single) {
                          const std::int64_t rstride = static_cast<std::int64_t>(nv * 6);
                          return nb::make_tuple(make_strided3(dq_h, robots, 6, nv, rstride, 1, 6),
                              make_strided3(dv_h, robots, 6, nv, rstride, 1, 6),
                              make_strided3(da_h, robots, 6, nv, rstride, 1, 6));
                      }
                      const std::int64_t fstride = static_cast<std::int64_t>(nv * 6);
                      const std::int64_t rstride = static_cast<std::int64_t>(fcount) * fstride;
                      auto to_4d = [&](Owned<T>& buf) {
                          const std::size_t shape[4] = { robots, fcount, 6, nv };
                          const std::int64_t strides[4] = { rstride, fstride, 1, 6 };
                          return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<4>>(
                              buf.data(), 4, shape, buf.owner, strides));
                      };
                      return nb::make_tuple(to_4d(dq_h), to_4d(dv_h), to_4d(da_h));
                  };
            m.def(
                "frame_acceleration_derivatives",
                [=](B& b, int frame, ReferenceFrame reference, bool release) {
                    return frame_acc_derivs_host(
                        b, std::vector<int> { frame }, reference, release, true);
                },
                "batch"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "release_gil"_a = true,
                "(dA/dq, dA/dv, dA/da): host NumPy dense frame acceleration derivatives.");
            m.def(
                "frame_acceleration_derivatives",
                [=](B& b, const std::vector<int>& frames, ReferenceFrame reference, bool release) {
                    return frame_acc_derivs_host(b, frames, reference, release, false);
                },
                "batch"_a, "frames"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "release_gil"_a = true,
                "(dA/dq, dA/dv, dA/da): host NumPy dense multi-frame acceleration derivatives.");
            m.def(
                "constrained_step_jvp",
                [=](B& b, T dt, const PyConstraintSettings* settings,
                    const std::optional<In2<T>>& references,
                    const std::optional<In2<T>>& lambda_guess, nb::handle param_tangents,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b), nq = b.nq(), nv = b.nv();
                    T* refs = upload_optional_bar(b, 0, references,
                        static_cast<std::size_t>(b.batch.contact_count()) * 7,
                        "references must be (batch, 7 * contacts)");
                    auto s = constraint_settings<T>(settings);
                    T* q_next = b.scratch_device_locked(1, b.robots() * nq);
                    T* v_next = b.scratch_device_locked(2, b.robots() * nv);
                    T* lambda = b.scratch_device_locked(3, b.robots() * rows);
                    if (lambda_guess) {
                        require(
                            lambda_guess->shape(0) == b.robots() && lambda_guess->shape(1) == rows,
                            "lambda_guess must be (batch, force_dimension)");
                        cu::detail::copy_to_device(
                            lambda, lambda_guess->data(), lambda_guess->size());
                        s.warm_start = true;
                    }
                    T* dq_next = b.scratch_device_locked(4, b.robots() * nv);
                    T* dv_next = b.scratch_device_locked(5, b.robots() * nv);
                    T* dlambda = b.scratch_device_locked(6, b.robots() * rows);
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), nv, b.model.device_id);
                    launch(b, release, [&] {
                        if (params.active()) {
                            cu::constrained_step_jvp(b.model.device, b.batch, s, dt, params.get(),
                                q_next, v_next, lambda, dq_next, dv_next, dlambda, refs, nullptr);
                        } else {
                            cu::constrained_step_jvp(b.model.device, b.batch, s, dt, q_next, v_next,
                                lambda, dq_next, dv_next, dlambda, refs, nullptr);
                        }
                    });
                    Owned<T> qn_h = download_device(b, q_next, b.robots() * nq, release);
                    Owned<T> vn_h = download_device(b, v_next, b.robots() * nv, release);
                    Owned<T> l_h = download_device(b, lambda, b.robots() * rows, release);
                    Owned<T> dqn_h = download_device(b, dq_next, b.robots() * nv, release);
                    Owned<T> dvn_h = download_device(b, dv_next, b.robots() * nv, release);
                    Owned<T> dl_h = download_device(b, dlambda, b.robots() * rows, release);
                    return nb::make_tuple(rows_by_batch(qn_h, nq, b.robots()),
                        rows_by_batch(vn_h, nv, b.robots()), rows_by_batch(l_h, rows, b.robots()),
                        rows_by_batch(dqn_h, nv, b.robots()), rows_by_batch(dvn_h, nv, b.robots()),
                        rows_by_batch(dl_h, rows, b.robots()));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, nb::arg("param_tangents").none() = nb::none(),
                "release_gil"_a = true,
                "(q_next, v_next, lambda, dq_next, dv_next, dlambda) of constrained_step.");
            m.def(
                "integrate_jvp",
                [=](B& b, const In2<T>& q, const In2<T>& v, T dt, const In2<T>& dq,
                    const In2<T>& dv, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t nq = b.nq(), nv = b.nv();
                    T* pq = upload_required_bar(b, 0, q, nq, "q must be (batch, nq)");
                    T* pv = upload_required_bar(b, 1, v, nv, "v must be (batch, nv)");
                    T* pdq = upload_required_bar(b, 2, dq, nv, "dq must be (batch, nv)");
                    T* pdv = upload_required_bar(b, 3, dv, nv, "dv must be (batch, nv)");
                    T* next = b.scratch_device_locked(4, b.robots() * nq);
                    T* dnext = b.scratch_device_locked(5, b.robots() * nv);
                    launch(b, release, [&] {
                        cu::integrate_jvp(
                            b.model.device, b.batch, pq, pv, dt, pdq, pdv, next, dnext, nullptr);
                    });
                    Owned<T> n_h = download_device(b, next, b.robots() * nq, release);
                    Owned<T> dn_h = download_device(b, dnext, b.robots() * nv, release);
                    return nb::make_tuple(
                        rows_by_batch(n_h, nq, b.robots()), rows_by_batch(dn_h, nv, b.robots()));
                },
                "batch"_a, "q"_a, "v"_a, "dt"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "release_gil"_a = true, "(q_next, dq_next) of configuration integrate.");
            m.def(
                "difference_jvp",
                [=](B& b, const In2<T>& q0, const In2<T>& q1, const In2<T>& dq0, const In2<T>& dq1,
                    bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t nq = b.nq(), nv = b.nv();
                    T* p0 = upload_required_bar(b, 0, q0, nq, "q0 must be (batch, nq)");
                    T* p1 = upload_required_bar(b, 1, q1, nq, "q1 must be (batch, nq)");
                    T* pd0 = upload_required_bar(b, 2, dq0, nv, "dq0 must be (batch, nv)");
                    T* pd1 = upload_required_bar(b, 3, dq1, nv, "dq1 must be (batch, nv)");
                    T* v_out = b.scratch_device_locked(4, b.robots() * nv);
                    T* dv_out = b.scratch_device_locked(5, b.robots() * nv);
                    launch(b, release, [&] {
                        cu::difference_jvp(
                            b.model.device, b.batch, p0, p1, pd0, pd1, v_out, dv_out, nullptr);
                    });
                    Owned<T> v_h = download_device(b, v_out, b.robots() * nv, release);
                    Owned<T> dv_h = download_device(b, dv_out, b.robots() * nv, release);
                    return nb::make_tuple(
                        rows_by_batch(v_h, nv, b.robots()), rows_by_batch(dv_h, nv, b.robots()));
                },
                "batch"_a, "q0"_a, "q1"_a, "dq0"_a, "dq1"_a, nb::kw_only(), "release_gil"_a = true,
                "(v, dv) of configuration difference.");
            m.def(
                "interpolate_jvp",
                [=](B& b, const In2<T>& q0, const In2<T>& q1, T alpha, const In2<T>& dq0,
                    const In2<T>& dq1, T dalpha, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t nq = b.nq(), nv = b.nv();
                    T* p0 = upload_required_bar(b, 0, q0, nq, "q0 must be (batch, nq)");
                    T* p1 = upload_required_bar(b, 1, q1, nq, "q1 must be (batch, nq)");
                    T* pd0 = upload_required_bar(b, 2, dq0, nv, "dq0 must be (batch, nv)");
                    T* pd1 = upload_required_bar(b, 3, dq1, nv, "dq1 must be (batch, nv)");
                    T* q_out = b.scratch_device_locked(4, b.robots() * nq);
                    T* dq_out = b.scratch_device_locked(5, b.robots() * nv);
                    launch(b, release, [&] {
                        cu::interpolate_jvp(b.model.device, b.batch, p0, p1, alpha, pd0, pd1,
                            dalpha, q_out, dq_out, nullptr);
                    });
                    Owned<T> q_h = download_device(b, q_out, b.robots() * nq, release);
                    Owned<T> dq_h = download_device(b, dq_out, b.robots() * nv, release);
                    return nb::make_tuple(
                        rows_by_batch(q_h, nq, b.robots()), rows_by_batch(dq_h, nv, b.robots()));
                },
                "batch"_a, "q0"_a, "q1"_a, "alpha"_a, "dq0"_a, "dq1"_a, "dalpha"_a = T(0),
                nb::kw_only(), "release_gil"_a = true, "(q, dq) of configuration interpolate.");

            // ---- dense RNEA parameter regressors & Jacobians -------------------------------
            m.def(
                "joint_torque_regressor",
                [=](B& b, bool placements, bool gravity, bool armature, bool damping, bool friction,
                    bool joint_dynamics, bool release) -> nb::object {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    if (joint_dynamics) {
                        armature = true;
                        damping = true;
                        friction = true;
                    }
                    const bool multi = placements || gravity || armature || damping || friction;
                    const std::size_t robots = b.robots(), nv = b.nv(), bodies = b.bodies();
                    const std::size_t y_count = robots * nv * bodies * 10;
                    T* d_y = b.scratch_device_locked(0, y_count);
                    articulus::ParameterRegressorOutputs<T> outs { };
                    outs.inertial_params = d_y;
                    T* d_p = placements ? b.scratch_device_locked(1, robots * nv * bodies * 6)
                                        : nullptr;
                    T* d_g = gravity ? b.scratch_device_locked(2, robots * nv * 3) : nullptr;
                    T* d_a = armature ? b.scratch_device_locked(3, robots * nv) : nullptr;
                    T* d_d = damping ? b.scratch_device_locked(4, robots * nv) : nullptr;
                    T* d_f = friction ? b.scratch_device_locked(5, robots * nv) : nullptr;
                    outs.placements = d_p;
                    outs.gravity = d_g;
                    outs.armature = d_a;
                    outs.damping = d_d;
                    outs.friction = d_f;
                    launch(b, release,
                        [&] { cu::joint_torque_regressor(b.model.device, b.batch, outs); });
                    Owned<T> y_h = download_device(b, d_y, y_count, release);
                    nb::object y_arr = make_tensor(y_h, robots, nv, bodies * 10);
                    if (!multi) {
                        return y_arr;
                    }
                    nb::dict dict;
                    dict["inertial_params"] = y_arr;
                    if (placements) {
                        Owned<T> p_h = download_device(b, d_p, robots * nv * bodies * 6, release);
                        dict["placements"] = make_tensor(p_h, robots, nv, bodies * 6);
                    }
                    if (gravity) {
                        Owned<T> g_h = download_device(b, d_g, robots * nv * 3, release);
                        dict["gravity"] = make_tensor(g_h, robots, nv, 3);
                    }
                    if (armature) {
                        Owned<T> a_h = download_device(b, d_a, robots * nv, release);
                        dict["armature"] = rows_by_batch(a_h, nv, robots);
                    }
                    if (damping) {
                        Owned<T> d_h = download_device(b, d_d, robots * nv, release);
                        dict["damping"] = rows_by_batch(d_h, nv, robots);
                    }
                    if (friction) {
                        Owned<T> f_h = download_device(b, d_f, robots * nv, release);
                        dict["friction"] = rows_by_batch(f_h, nv, robots);
                    }
                    return dict;
                },
                "batch"_a, nb::kw_only(), "placements"_a = false, "gravity"_a = false,
                "armature"_a = false, "damping"_a = false, "friction"_a = false,
                "joint_dynamics"_a = false, "release_gil"_a = true,
                "Batched dense RNEA inertial regressor (batch, nv, 10 * num_bodies), or a dict "
                "when optional flags are True.");
            const auto regressor_cuda_impl =
                [](B& b, bool placements, bool gravity, bool armature, bool damping, bool friction,
                    bool joint_dynamics, std::uintptr_t stream, nb::handle out) -> nb::object {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                if (joint_dynamics) {
                    armature = true;
                    damping = true;
                    friction = true;
                }
                const bool multi = placements || gravity || armature || damping || friction;
                const std::size_t robots = b.robots(), nv = b.nv(), bodies = b.bodies();
                nb::object y_t;
                if (!multi && !out.is_none()) {
                    check_cuda_tensor<T>(out, "out", robots, nv * bodies * 10, b.model.device_id);
                    y_t = nb::borrow(out);
                } else {
                    require(!multi || out.is_none(),
                        "out= is only supported when returning the inertial regressor alone");
                    y_t = new_cuda_tensor_shape<T>(
                        { robots, nv, bodies * 10 }, b.model.device_id, cuda_stream);
                }
                articulus::ParameterRegressorOutputs<T> outs { };
                outs.inertial_params = cuda_tensor_data<T>(y_t);
                if (!multi) {
                    cu::joint_torque_regressor(b.model.device, b.batch, outs, cuda_stream);
                    return y_t;
                }
                nb::dict dict;
                dict["inertial_params"] = y_t;
                if (placements) {
                    nb::object t = new_cuda_tensor_shape<T>(
                        { robots, nv, bodies * 6 }, b.model.device_id, cuda_stream);
                    outs.placements = cuda_tensor_data<T>(t);
                    dict["placements"] = std::move(t);
                }
                if (gravity) {
                    nb::object t = new_cuda_tensor_shape<T>(
                        { robots, nv, 3 }, b.model.device_id, cuda_stream);
                    outs.gravity = cuda_tensor_data<T>(t);
                    dict["gravity"] = std::move(t);
                }
                if (armature) {
                    nb::object t = new_cuda_tensor<T>(robots, nv, b.model.device_id, cuda_stream);
                    outs.armature = cuda_tensor_data<T>(t);
                    dict["armature"] = std::move(t);
                }
                if (damping) {
                    nb::object t = new_cuda_tensor<T>(robots, nv, b.model.device_id, cuda_stream);
                    outs.damping = cuda_tensor_data<T>(t);
                    dict["damping"] = std::move(t);
                }
                if (friction) {
                    nb::object t = new_cuda_tensor<T>(robots, nv, b.model.device_id, cuda_stream);
                    outs.friction = cuda_tensor_data<T>(t);
                    dict["friction"] = std::move(t);
                }
                cu::joint_torque_regressor(b.model.device, b.batch, outs, cuda_stream);
                return dict;
            };
            m.def("joint_torque_regressor_cuda", regressor_cuda_impl, "batch"_a, nb::kw_only(),
                "placements"_a = false, "gravity"_a = false, "armature"_a = false,
                "damping"_a = false, "friction"_a = false, "joint_dynamics"_a = false,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Zero-copy CUDA dense RNEA inertial regressor (batch, nv, 10 * num_bodies), or "
                "a dict of CUDA tensors when optional flags are True.");
            m.def(
                "joint_torque_regressor_cuda",
                [=](DM& model, nb::handle q, nb::handle v, nb::handle a, nb::handle external_forces,
                    bool placements, bool gravity, bool armature, bool damping, bool friction,
                    bool joint_dynamics, std::uintptr_t stream, nb::handle out) -> nb::object {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const Outputs<T> dummy(
                        nb::none(), 0, b.robots(), b.model.device_id, cuda_stream);
                    CallArrays<T> arrays(b, dummy, cuda_stream);
                    arrays.input(cu::BatchArray::q, q, "q");
                    arrays.input(cu::BatchArray::v, v, "v");
                    arrays.input(cu::BatchArray::a, a, "a");
                    arrays.input(
                        cu::BatchArray::external_forces, external_forces, "external_forces");
                    return regressor_cuda_impl(b, placements, gravity, armature, damping, friction,
                        joint_dynamics, stream, out);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "placements"_a = false,
                "gravity"_a = false, "armature"_a = false, "damping"_a = false,
                "friction"_a = false, "joint_dynamics"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Zero-copy CUDA dense RNEA inertial regressor from a DeviceModel and tensors.");
            m.def(
                "rnea_gravity_jacobian",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t robots = b.robots(), nv = b.nv();
                    T* d_g = b.scratch_device_locked(0, robots * nv * 3);
                    launch(b, release,
                        [&] { cu::rnea_gravity_jacobian(b.model.device, b.batch, d_g); });
                    Owned<T> g_h = download_device(b, d_g, robots * nv * 3, release);
                    return make_tensor(g_h, robots, nv, 3);
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "Lightweight O(N_b) batched gravity Jacobian (batch, nv, 3).");
            const auto gravity_jac_cuda_impl
                = [](B& b, std::uintptr_t stream, nb::handle out) -> nb::object {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const std::size_t robots = b.robots(), nv = b.nv();
                nb::object g_t;
                if (!out.is_none()) {
                    check_cuda_tensor<T>(out, "out", robots, nv * 3, b.model.device_id);
                    g_t = nb::borrow(out);
                } else {
                    g_t = new_cuda_tensor_shape<T>(
                        { robots, nv, 3 }, b.model.device_id, cuda_stream);
                }
                cu::rnea_gravity_jacobian(
                    b.model.device, b.batch, cuda_tensor_data<T>(g_t), cuda_stream);
                return g_t;
            };
            m.def("rnea_gravity_jacobian_cuda", gravity_jac_cuda_impl, "batch"_a, nb::kw_only(),
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Zero-copy CUDA lightweight O(N_b) gravity Jacobian (batch, nv, 3).");
            m.def(
                "rnea_gravity_jacobian_cuda",
                [=](DM& model, nb::handle q, std::uintptr_t stream, nb::handle out) -> nb::object {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const Outputs<T> dummy(
                        nb::none(), 0, b.robots(), b.model.device_id, cuda_stream);
                    CallArrays<T> arrays(b, dummy, cuda_stream);
                    arrays.input(cu::BatchArray::q, q, "q");
                    return gravity_jac_cuda_impl(b, stream, out);
                },
                "model"_a, "q"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Zero-copy CUDA lightweight O(N_b) gravity Jacobian from a DeviceModel.");
            m.def(
                "rnea_joint_dynamics_jacobian",
                [=](B& b, bool armature, bool damping, bool friction, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t robots = b.robots(), nv = b.nv();
                    T* d_a = armature ? b.scratch_device_locked(0, robots * nv) : nullptr;
                    T* d_d = damping ? b.scratch_device_locked(1, robots * nv) : nullptr;
                    T* d_f = friction ? b.scratch_device_locked(2, robots * nv) : nullptr;
                    launch(b, release, [&] {
                        cu::rnea_joint_dynamics_jacobian(b.model.device, b.batch, d_a, d_d, d_f);
                    });
                    nb::object o_a = nb::none(), o_d = nb::none(), o_f = nb::none();
                    if (armature) {
                        Owned<T> h = download_device(b, d_a, robots * nv, release);
                        o_a = rows_by_batch(h, nv, robots);
                    }
                    if (damping) {
                        Owned<T> h = download_device(b, d_d, robots * nv, release);
                        o_d = rows_by_batch(h, nv, robots);
                    }
                    if (friction) {
                        Owned<T> h = download_device(b, d_f, robots * nv, release);
                        o_f = rows_by_batch(h, nv, robots);
                    }
                    return nb::make_tuple(o_a, o_d, o_f);
                },
                "batch"_a, nb::kw_only(), "armature"_a = true, "damping"_a = true,
                "friction"_a = true, "release_gil"_a = true,
                "Standalone O(nv) batched joint-dynamics Jacobian diagonals: (d_armature, "
                "d_damping, d_friction).");
            const auto jd_jac_cuda_impl = [](B& b, bool armature, bool damping, bool friction,
                                              std::uintptr_t stream, nb::handle out) -> nb::object {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, cuda_stream);
                nb::object o_a = armature ? outputs.tensor(0, b.nv()) : nb::none();
                nb::object o_d = damping ? outputs.tensor(1, b.nv()) : nb::none();
                nb::object o_f = friction ? outputs.tensor(2, b.nv()) : nb::none();
                cu::rnea_joint_dynamics_jacobian(b.model.device, b.batch,
                    armature ? cuda_tensor_data<T>(o_a) : nullptr,
                    damping ? cuda_tensor_data<T>(o_d) : nullptr,
                    friction ? cuda_tensor_data<T>(o_f) : nullptr, cuda_stream);
                return nb::make_tuple(o_a, o_d, o_f);
            };
            m.def("rnea_joint_dynamics_jacobian_cuda", jd_jac_cuda_impl, "batch"_a, nb::kw_only(),
                "armature"_a = true, "damping"_a = true, "friction"_a = true, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Zero-copy CUDA standalone O(nv) joint-dynamics Jacobian diagonals.");
            m.def(
                "rnea_joint_dynamics_jacobian_cuda",
                [=](DM& model, nb::handle v, nb::handle a, bool armature, bool damping,
                    bool friction, std::uintptr_t stream, nb::handle out) -> nb::object {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(v));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const Outputs<T> dummy(
                        nb::none(), 0, b.robots(), b.model.device_id, cuda_stream);
                    CallArrays<T> arrays(b, dummy, cuda_stream);
                    arrays.input(cu::BatchArray::v, v, "v");
                    arrays.input(cu::BatchArray::a, a, "a");
                    return jd_jac_cuda_impl(b, armature, damping, friction, stream, out);
                },
                "model"_a, "v"_a, "a"_a, nb::kw_only(), "armature"_a = true, "damping"_a = true,
                "friction"_a = true, "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Zero-copy CUDA standalone O(nv) joint-dynamics Jacobian diagonals from a "
                "DeviceModel.");
        }

        // ---- manifold ops (SE3/SO3/SE2 exp + Gram-Schmidt, and their JVP/VJP) ------------------
        // Unlike the dynamics ops above, there is no Batch/DeviceModel here at all -- each
        // binding reads the device straight off its own input tensor (CudaIn2<T>::device_id())
        // and selects it before launching, rather than trusting whatever device happens to be
        // "current" (the same discipline DeviceGuard gives every dynamics binding, applied
        // here per call since there is no persistent object to pin a device to). Bound with the
        // same (no-suffix, dtype-overloaded) convention as the CPU python/src/manifold.cpp
        // bindings, not the dynamics ops' "32"-suffix convention (that suffix exists only to
        // distinguish Batch/DeviceModel *class* names, which don't exist here).
        template <class T> void bind_cuda_manifold_precision(nb::module_& m)
        {
            // ---- the rest of each group's operations, from one table of dimensions -------------
            struct GroupDims
            {
                const char* name;
                cu::ManifoldGroup group;
                std::size_t value, tangent, point;
                const char* log;
            };
            for (const GroupDims dims :
                { GroupDims { "se3", cu::ManifoldGroup::se3, 7, 6, 3, "log6" },
                    GroupDims { "so3", cu::ManifoldGroup::so3, 4, 3, 3, "log3" },
                    GroupDims { "se2", cu::ManifoldGroup::se2, 3, 3, 2, "log" } }) {
                const auto def_op = [&](const std::string& op, cu::ManifoldOperation operation,
                                        std::vector<std::size_t> inputs,
                                        std::vector<std::size_t> outputs) {
                    const std::string name = std::string(dims.name) + "_" + op + "_cuda";
                    const cu::ManifoldGroup group = dims.group;
                    m.def(
                        name.c_str(),
                        [=](nb::args args, std::uintptr_t stream, nb::handle out) -> nb::object {
                            require(args.size() == inputs.size(),
                                name + " takes " + std::to_string(inputs.size()) + " tensors");
                            // Untyped arguments: nanobind cannot pick the overload, so each
                            // call checks its own. A tensor of the other precision moves on to the
                            // next overload (CudaIn2's caster never converts it) instead of being
                            // copied to this one's precision.
                            std::vector<CudaIn2<T>> arrays(inputs.size());
                            for (std::size_t k = 0; k < inputs.size(); ++k) {
                                if (!nb::try_cast(args[k], arrays[k])) {
                                    throw nb::next_overload();
                                }
                            }
                            for (std::size_t k = 0; k < inputs.size(); ++k) {
                                require(arrays[k].shape(0) == arrays[0].shape(0)
                                        && arrays[k].shape(1) == inputs[k],
                                    name + ": argument " + std::to_string(k) + " must have shape "
                                        + "(batch, " + std::to_string(inputs[k]) + ")");
                            }
                            const std::size_t n = arrays[0].shape(0);
                            const int device_id = arrays[0].device_id();
                            for (std::size_t k = 1; k < inputs.size(); ++k) {
                                require_cuda_device(arrays[k], device_id, name.c_str());
                            }
                            const DeviceGuard device_guard(device_id);
                            const Outputs<T> given(
                                out, outputs.size(), n, device_id, to_stream(stream));
                            nb::object first = given.tensor(0, outputs[0]);
                            nb::object second
                                = outputs.size() > 1 ? given.tensor(1, outputs[1]) : nb::none();
                            const auto input = [&](std::size_t k) -> const T* {
                                return k < arrays.size() ? arrays[k].data() : nullptr;
                            };
                            cu::manifold_apply<T>(group, operation, cuda_tensor_data<T>(first),
                                outputs.size() > 1 ? cuda_tensor_data<T>(second) : nullptr,
                                input(0), input(1), input(2), input(3), static_cast<int>(n),
                                to_stream(stream));
                            return outputs.size() > 1 ? nb::object(nb::make_tuple(first, second))
                                                      : first;
                        },
                        nb::arg("args"), nb::kw_only(), "stream"_a = 0,
                        nb::arg("out").none() = nb::none(),
                        "See articulus.manifold; on (batch, dims) CUDA tensors, no host round "
                        "trip.");
                };
                using Op = cu::ManifoldOperation;
                const std::size_t V = dims.value, D = dims.tangent, P = dims.point;
                def_op("compose", Op::compose, { V, V }, { V });
                def_op("compose_jvp", Op::compose_jvp, { V, D, D }, { D });
                def_op("compose_vjp", Op::compose_vjp, { V, D }, { D, D });
                def_op("inverse", Op::inverse, { V }, { V });
                def_op("inverse_jvp", Op::inverse_jvp, { V, D }, { D });
                def_op("inverse_vjp", Op::inverse_vjp, { V, D }, { D });
                def_op("act", Op::act, { V, P }, { P });
                def_op("act_jvp", Op::act_jvp, { V, P, D, P }, { P });
                def_op("act_vjp", Op::act_vjp, { V, P, P }, { D, P });
                def_op(dims.log, Op::log, { V, V }, { D });
                def_op(std::string(dims.log) + "_jvp", Op::log_jvp, { V, V, D, D }, { D });
                def_op(std::string(dims.log) + "_vjp", Op::log_vjp, { V, V, D }, { D, D });
                def_op("adjoint", Op::adjoint, { V, D }, { D });
                def_op("adjoint_transpose", Op::adjoint_transpose, { V, D }, { D });
            }

            m.def(
                "se3_exp_cuda",
                [](const CudaIn2<T>& xi, std::uintptr_t stream, nb::handle out) {
                    require(xi.shape(1) == 6, "xi must have shape (batch, 6)");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 7);
                    cu::se3_exp(cuda_tensor_data<T>(result), xi.data(), static_cast<int>(n),
                        to_stream(stream));
                    return result;
                },
                "xi"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "CUDA SE(3) exponential: (batch, 6) -> (batch, 7), on xi's own device, "
                "enqueued on `stream`, no host round trip.");
            m.def(
                "se3_exp_jvp_cuda",
                [](const CudaIn2<T>& xi, const CudaIn2<T>& dxi, std::uintptr_t stream,
                    nb::handle out) {
                    require(xi.shape(1) == 6, "xi must have shape (batch, 6)");
                    require(dxi.shape(0) == xi.shape(0) && dxi.shape(1) == 6,
                        "dxi must have shape (batch, 6), matching xi's batch");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    require_cuda_device(dxi, device_id, "dxi");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 6);
                    cu::se3_exp_jvp(cuda_tensor_data<T>(result), xi.data(), dxi.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "xi"_a, "dxi"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "JVP of se3_exp_cuda: (batch, 6), (batch, 6) -> (batch, 6), no host round trip.");
            m.def(
                "se3_exp_vjp_cuda",
                [](const CudaIn2<T>& xi, const CudaIn2<T>& tau_bar, std::uintptr_t stream,
                    nb::handle out) {
                    require(xi.shape(1) == 6, "xi must have shape (batch, 6)");
                    require(tau_bar.shape(0) == xi.shape(0) && tau_bar.shape(1) == 6,
                        "tau_bar must have shape (batch, 6), matching xi's batch");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    require_cuda_device(tau_bar, device_id, "tau_bar");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 6);
                    cu::se3_exp_vjp(cuda_tensor_data<T>(result), xi.data(), tau_bar.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "xi"_a, "tau_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "VJP of se3_exp_cuda: (batch, 6), (batch, 6) cotangent -> (batch, 6) cotangent "
                "on xi, no host round trip.");
            m.def(
                "se3_gram_schmidt_cuda",
                [](const CudaIn2<T>& z, std::uintptr_t stream, nb::handle out) {
                    require(z.shape(1) == 9, "z must have shape (batch, 9)");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 7);
                    cu::se3_gram_schmidt(cuda_tensor_data<T>(result), z.data(), static_cast<int>(n),
                        to_stream(stream));
                    return result;
                },
                "z"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "CUDA 6D-rotation-plus-translation decoder: (batch, 9) z=(a,b,t) -> (batch, 7), "
                "on z's own device, enqueued on `stream`, no host round trip.");
            m.def(
                "se3_gram_schmidt_jvp_cuda",
                [](const CudaIn2<T>& z, const CudaIn2<T>& dz, std::uintptr_t stream,
                    nb::handle out) {
                    require(z.shape(1) == 9, "z must have shape (batch, 9)");
                    require(dz.shape(0) == z.shape(0) && dz.shape(1) == 9,
                        "dz must have shape (batch, 9), matching z's batch");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    require_cuda_device(dz, device_id, "dz");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 6);
                    cu::se3_gram_schmidt_jvp(cuda_tensor_data<T>(result), z.data(), dz.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "z"_a, "dz"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "JVP of se3_gram_schmidt_cuda: (batch, 9), (batch, 9) -> (batch, 6), no host "
                "round trip.");
            m.def(
                "se3_gram_schmidt_vjp_cuda",
                [](const CudaIn2<T>& z, const CudaIn2<T>& tau_bar, std::uintptr_t stream,
                    nb::handle out) {
                    require(z.shape(1) == 9, "z must have shape (batch, 9)");
                    require(tau_bar.shape(0) == z.shape(0) && tau_bar.shape(1) == 6,
                        "tau_bar must have shape (batch, 6), matching z's batch");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    require_cuda_device(tau_bar, device_id, "tau_bar");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 9);
                    cu::se3_gram_schmidt_vjp(cuda_tensor_data<T>(result), z.data(), tau_bar.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "z"_a, "tau_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "VJP of se3_gram_schmidt_cuda: (batch, 9), (batch, 6) cotangent -> (batch, 9) "
                "cotangent on z, no host round trip.");
            m.def(
                "so3_exp_cuda",
                [](const CudaIn2<T>& xi, std::uintptr_t stream, nb::handle out) {
                    require(xi.shape(1) == 3, "xi must have shape (batch, 3)");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 4);
                    cu::so3_exp(cuda_tensor_data<T>(result), xi.data(), static_cast<int>(n),
                        to_stream(stream));
                    return result;
                },
                "xi"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "CUDA SO(3) exponential: (batch, 3) -> (batch, 4), on xi's own device, "
                "enqueued on `stream`, no host round trip.");
            m.def(
                "so3_exp_jvp_cuda",
                [](const CudaIn2<T>& xi, const CudaIn2<T>& dxi, std::uintptr_t stream,
                    nb::handle out) {
                    require(xi.shape(1) == 3, "xi must have shape (batch, 3)");
                    require(dxi.shape(0) == xi.shape(0) && dxi.shape(1) == 3,
                        "dxi must have shape (batch, 3), matching xi's batch");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    require_cuda_device(dxi, device_id, "dxi");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::so3_exp_jvp(cuda_tensor_data<T>(result), xi.data(), dxi.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "xi"_a, "dxi"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "JVP of so3_exp_cuda: (batch, 3), (batch, 3) -> (batch, 3), no host round trip.");
            m.def(
                "so3_exp_vjp_cuda",
                [](const CudaIn2<T>& xi, const CudaIn2<T>& tau_bar, std::uintptr_t stream,
                    nb::handle out) {
                    require(xi.shape(1) == 3, "xi must have shape (batch, 3)");
                    require(tau_bar.shape(0) == xi.shape(0) && tau_bar.shape(1) == 3,
                        "tau_bar must have shape (batch, 3), matching xi's batch");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    require_cuda_device(tau_bar, device_id, "tau_bar");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::so3_exp_vjp(cuda_tensor_data<T>(result), xi.data(), tau_bar.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "xi"_a, "tau_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "VJP of so3_exp_cuda: (batch, 3), (batch, 3) cotangent -> (batch, 3) cotangent "
                "on xi, no host round trip.");
            m.def(
                "so3_gram_schmidt_cuda",
                [](const CudaIn2<T>& z, std::uintptr_t stream, nb::handle out) {
                    require(z.shape(1) == 6, "z must have shape (batch, 6)");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 4);
                    cu::so3_gram_schmidt(cuda_tensor_data<T>(result), z.data(), static_cast<int>(n),
                        to_stream(stream));
                    return result;
                },
                "z"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "CUDA 6D-rotation Gram-Schmidt decoder: (batch, 6) z=(a,b) -> (batch, 4), on "
                "z's own device, enqueued on `stream`, no host round trip.");
            m.def(
                "so3_gram_schmidt_jvp_cuda",
                [](const CudaIn2<T>& z, const CudaIn2<T>& dz, std::uintptr_t stream,
                    nb::handle out) {
                    require(z.shape(1) == 6, "z must have shape (batch, 6)");
                    require(dz.shape(0) == z.shape(0) && dz.shape(1) == 6,
                        "dz must have shape (batch, 6), matching z's batch");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    require_cuda_device(dz, device_id, "dz");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::so3_gram_schmidt_jvp(cuda_tensor_data<T>(result), z.data(), dz.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "z"_a, "dz"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "JVP of so3_gram_schmidt_cuda: (batch, 6), (batch, 6) -> (batch, 3), no host "
                "round trip.");
            m.def(
                "so3_gram_schmidt_vjp_cuda",
                [](const CudaIn2<T>& z, const CudaIn2<T>& tau_bar, std::uintptr_t stream,
                    nb::handle out) {
                    require(z.shape(1) == 6, "z must have shape (batch, 6)");
                    require(tau_bar.shape(0) == z.shape(0) && tau_bar.shape(1) == 3,
                        "tau_bar must have shape (batch, 3), matching z's batch");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    require_cuda_device(tau_bar, device_id, "tau_bar");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 6);
                    cu::so3_gram_schmidt_vjp(cuda_tensor_data<T>(result), z.data(), tau_bar.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "z"_a, "tau_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "VJP of so3_gram_schmidt_cuda: (batch, 6), (batch, 3) cotangent -> (batch, 6) "
                "cotangent on z, no host round trip.");
            m.def(
                "se2_exp_cuda",
                [](const CudaIn2<T>& xi, std::uintptr_t stream, nb::handle out) {
                    require(xi.shape(1) == 3, "xi must have shape (batch, 3)");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::se2_exp(cuda_tensor_data<T>(result), xi.data(), static_cast<int>(n),
                        to_stream(stream));
                    return result;
                },
                "xi"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "CUDA SE(2) exponential: (batch, 3) angular-first tangent -> (batch, 3) "
                "(angle, translation), on xi's own device, enqueued on `stream`, no host round "
                "trip.");
            m.def(
                "se2_exp_jvp_cuda",
                [](const CudaIn2<T>& xi, const CudaIn2<T>& dxi, std::uintptr_t stream,
                    nb::handle out) {
                    require(xi.shape(1) == 3, "xi must have shape (batch, 3)");
                    require(dxi.shape(0) == xi.shape(0) && dxi.shape(1) == 3,
                        "dxi must have shape (batch, 3), matching xi's batch");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    require_cuda_device(dxi, device_id, "dxi");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::se2_exp_jvp(cuda_tensor_data<T>(result), xi.data(), dxi.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "xi"_a, "dxi"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "JVP of se2_exp_cuda: (batch, 3), (batch, 3) -> (batch, 3), no host round trip.");
            m.def(
                "se2_exp_vjp_cuda",
                [](const CudaIn2<T>& xi, const CudaIn2<T>& tau_bar, std::uintptr_t stream,
                    nb::handle out) {
                    require(xi.shape(1) == 3, "xi must have shape (batch, 3)");
                    require(tau_bar.shape(0) == xi.shape(0) && tau_bar.shape(1) == 3,
                        "tau_bar must have shape (batch, 3), matching xi's batch");
                    const std::size_t n = xi.shape(0);
                    const int device_id = xi.device_id();
                    require_cuda_device(tau_bar, device_id, "tau_bar");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::se2_exp_vjp(cuda_tensor_data<T>(result), xi.data(), tau_bar.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "xi"_a, "tau_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "VJP of se2_exp_cuda: (batch, 3), (batch, 3) cotangent -> (batch, 3) cotangent "
                "on xi, no host round trip.");
            m.def(
                "se2_gram_schmidt_cuda",
                [](const CudaIn2<T>& z, std::uintptr_t stream, nb::handle out) {
                    require(z.shape(1) == 4, "z must have shape (batch, 4)");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::se2_gram_schmidt(cuda_tensor_data<T>(result), z.data(), static_cast<int>(n),
                        to_stream(stream));
                    return result;
                },
                "z"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "CUDA planar Gram-Schmidt decoder: (batch, 4) z=(a,t) -> (batch, 3) (angle, "
                "translation), on z's own device, enqueued on `stream`, no host round trip.");
            m.def(
                "se2_gram_schmidt_jvp_cuda",
                [](const CudaIn2<T>& z, const CudaIn2<T>& dz, std::uintptr_t stream,
                    nb::handle out) {
                    require(z.shape(1) == 4, "z must have shape (batch, 4)");
                    require(dz.shape(0) == z.shape(0) && dz.shape(1) == 4,
                        "dz must have shape (batch, 4), matching z's batch");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    require_cuda_device(dz, device_id, "dz");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 3);
                    cu::se2_gram_schmidt_jvp(cuda_tensor_data<T>(result), z.data(), dz.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "z"_a, "dz"_a, nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "JVP of se2_gram_schmidt_cuda: (batch, 4), (batch, 4) -> (batch, 3), no host "
                "round trip.");
            m.def(
                "se2_gram_schmidt_vjp_cuda",
                [](const CudaIn2<T>& z, const CudaIn2<T>& tau_bar, std::uintptr_t stream,
                    nb::handle out) {
                    require(z.shape(1) == 4, "z must have shape (batch, 4)");
                    require(tau_bar.shape(0) == z.shape(0) && tau_bar.shape(1) == 3,
                        "tau_bar must have shape (batch, 3), matching z's batch");
                    const std::size_t n = z.shape(0);
                    const int device_id = z.device_id();
                    require_cuda_device(tau_bar, device_id, "tau_bar");
                    const DeviceGuard device_guard(device_id);
                    nb::object result
                        = Outputs<T>(out, 1, n, device_id, to_stream(stream)).tensor(0, 4);
                    cu::se2_gram_schmidt_vjp(cuda_tensor_data<T>(result), z.data(), tau_bar.data(),
                        static_cast<int>(n), to_stream(stream));
                    return result;
                },
                "z"_a, "tau_bar"_a, nb::kw_only(), "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "VJP of se2_gram_schmidt_cuda: (batch, 4), (batch, 3) cotangent -> (batch, 4) "
                "cotangent on z, no host round trip.");
            m.def(
                "_manifold_jvp_group_cuda",
                [](int group, int op, const CudaIn2<T>& in0, const std::optional<CudaIn2<T>>& in1,
                    const std::optional<CudaIn2<T>>& d0, const std::optional<CudaIn2<T>>& d1,
                    int count, std::uintptr_t stream) {
                    require(count >= 1, "tangent_group must be >= 1");
                    require(group >= 0 && group <= 2, "invalid manifold group");
                    require(op >= 0 && op <= 6, "invalid manifold operation");
                    constexpr std::size_t dims[3][4]
                        = { { 7, 6, 3, 9 }, { 4, 3, 3, 6 }, { 3, 3, 2, 4 } };
                    const std::size_t V = dims[group][0], D = dims[group][1], P = dims[group][2],
                                      Z = dims[group][3];
                    const std::size_t n = in0.shape(0);
                    const std::size_t rows = n * static_cast<std::size_t>(count);
                    using Op = articulus::manifold_detail::JvpGroupOp;
                    const auto jop = static_cast<Op>(op);
                    std::size_t out_p_cols = V, out_t_cols = D;
                    if (jop == Op::act) {
                        out_p_cols = P;
                        out_t_cols = P;
                    } else if (jop == Op::log) {
                        out_p_cols = D;
                        out_t_cols = D;
                    }
                    const bool binary = jop == Op::compose || jop == Op::act || jop == Op::log
                        || jop == Op::integrate;
                    const std::size_t in0_cols = jop == Op::exp ? D
                        : jop == Op::gram_schmidt               ? Z
                                                                : V;
                    const std::size_t in1_cols = jop == Op::act ? P : jop == Op::integrate ? D : V;
                    const std::size_t d0_cols = jop == Op::gram_schmidt ? Z : D;
                    const std::size_t d1_cols = jop == Op::act ? P : D;
                    const int device_id = in0.device_id();
                    require(in0.shape(1) == in0_cols, "in0 has wrong trailing dimension");
                    if (binary) {
                        require(in1.has_value(), "in1 is required for this manifold operation");
                        require_cuda_device(*in1, device_id, "in1");
                        require(in1->shape(0) == n, "in1 batch size does not match");
                        require(in1->shape(1) == in1_cols, "in1 has wrong trailing dimension");
                    } else {
                        require(d0.has_value(), "d0 is required for this manifold operation");
                    }
                    if (d0) {
                        require_cuda_device(*d0, device_id, "d0");
                        require(d0->shape(0) == rows, "d0 batch size does not match");
                        require(d0->shape(1) == d0_cols, "d0 has wrong trailing dimension");
                    }
                    if (d1) {
                        require_cuda_device(*d1, device_id, "d1");
                        require(d1->shape(0) == rows, "d1 batch size does not match");
                        require(d1->shape(1) == d1_cols, "d1 has wrong trailing dimension");
                    }
                    const DeviceGuard device_guard(device_id);
                    const cudaStream_t cuda_stream = to_stream(stream);
                    nb::object primal = new_cuda_tensor<T>(n, out_p_cols, device_id, cuda_stream);
                    nb::object tangent
                        = new_cuda_tensor<T>(rows, out_t_cols, device_id, cuda_stream);
                    cu::manifold_jvp_group<T>(static_cast<cu::ManifoldGroup>(group), jop,
                        cuda_tensor_data<T>(primal), cuda_tensor_data<T>(tangent), in0.data(),
                        in1 ? in1->data() : nullptr, d0 ? d0->data() : nullptr,
                        d1 ? d1->data() : nullptr, static_cast<int>(n), count, cuda_stream);
                    return nb::make_tuple(primal, tangent);
                },
                "group"_a, "op"_a, "in0"_a, "in1"_a = nb::none(), "d0"_a = nb::none(),
                "d1"_a = nb::none(), "count"_a = 1, nb::kw_only(), "stream"_a = 0,
                "Fused primal + multi-tangent JVP for manifold operations on CUDA.");
        }

    } // namespace

    void bind_cuda(nb::module_& m)
    {
        m.def(
            "device_count",
            [] {
                int count = 0;
                return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
            },
            "Number of CUDA devices (0 when there is no usable driver or device).");
        m.def("is_available", [] {
            int count = 0;
            return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
        });
        m.def(
            "synchronize",
            [](bool release_gil) {
                if (release_gil) {
                    nb::gil_scoped_release release;
                    synchronize();
                } else {
                    synchronize();
                }
            },
            nb::kw_only(), "release_gil"_a = true,
            "Wait for every launched kernel to finish (the GIL is released meanwhile).");
        bind_cuda_precision<double>(m, "");
        bind_cuda_precision<float>(m, "32");
        bind_cuda_manifold_precision<double>(m);
        bind_cuda_manifold_precision<float>(m);
    }

} // namespace articulus_py

NB_MODULE(_cuda, m)
{
    namespace nb = nanobind;
    nb::module_::import_("articulus._core"); // the Model and ReferenceFrame types live there
    m.doc() = "Articulus CUDA batch algorithms (GPU-resident batches; the batch is the first array "
              "axis).";
    articulus_py::bind_cuda(m);
}
