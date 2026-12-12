#include "cuda_common.hpp"

namespace articulus_py
{
    namespace
    {

        template <class T> void bind_cuda_kinematics_precision(nb::module_& m)
        {
            using DM = PyDeviceModel<T>;
            using B = PyCudaBatch<T>;
            (void)sizeof(DM);
            const auto none = nb::none();
            (void)none;
            const ReferenceFrame local = ReferenceFrame::Local;
            (void)local;
            const auto sync = [](B& b, bool release) { cuda_sync(b, release); };
            const auto launch = [](B& b, bool release, auto&& fn) {
                cuda_launch(b, release, std::forward<decltype(fn)>(fn));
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
                    return fetch_jac<T>(b, release);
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
                    return fetch_jac<T>(b, release);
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
                    return fetch_jdot<T>(b, release);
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
                    return fetch_jdot<T>(b, release);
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
                [](B& b) { cu::center_of_mass_jacobian(b.model.device, b.batch); },
                fetch_com_jac<T>, "Center-of-mass Jacobians, (batch, 3, nv).");
            simple(
                "center_of_mass_jacobian_time_derivative",
                [](B& b) { cu::center_of_mass_jacobian_time_derivative(b.model.device, b.batch); },
                fetch_com_jdot<T>,
                "Time derivative of the center-of-mass Jacobians, (batch, 3, nv).");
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
                        return nb::make_tuple(fetch_com<T>(b, release), fetch_vcom<T>(b, release),
                            fetch_acom<T>(b, release));
                    }
                    if (velocity) {
                        return nb::make_tuple(fetch_com<T>(b, release), fetch_vcom<T>(b, release));
                    }
                    return fetch_com<T>(b, release);
                },
                "batch"_a, nb::kw_only(), "velocity"_a = false, "acceleration"_a = false,
                "download"_a = true, "release_gil"_a = true,
                "World center of mass (batch, 3): com, (com, velocity) with velocity=True, or "
                "(com, "
                "velocity, classical acceleration) with acceleration=True.");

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
                        return nb::make_tuple(fetch_com<T>(b, release), fetch_vcom<T>(b, release));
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
        }

    } // namespace

    void bind_cuda_kinematics(nb::module_& m)
    {
        bind_cuda_kinematics_precision<double>(m);
        bind_cuda_kinematics_precision<float>(m);
    }

} // namespace articulus_py
