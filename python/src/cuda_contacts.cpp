#include "cuda_common.hpp"

namespace articulus_py
{
    namespace
    {

        // Opaque device-side constrained ABA factorization handle for reuse in
        // `constrained_aba_vjp_cuda(..., factors=...)` and
        // `constrained_step_vjp_cuda(..., factors=...)`.
        template <class T> struct CudaConstrainedFactorsHandle
        {
            T* device_ptr { nullptr };
            T* a_ptr { nullptr };
            T* lambda_ptr { nullptr };
            std::size_t entries { };
            std::size_t robots { };
            std::size_t nv { };
            std::size_t force_dimension { };
            bool direct { false };
            int device_id { 0 };

            CudaConstrainedFactorsHandle(std::size_t n_entries, std::size_t n_robots,
                std::size_t n_nv, std::size_t fdim, bool is_direct, bool store_a, int dev_id)
                : entries(n_entries), robots(n_robots), nv(n_nv), force_dimension(fdim),
                  direct(is_direct), device_id(dev_id)
            {
                const DeviceGuard guard(device_id);
                articulus::cuda::detail::check(cudaMalloc(&device_ptr, sizeof(T) * entries),
                    "ConstrainedAbaFactors cudaMalloc");
                articulus::cuda::detail::check(
                    cudaMalloc(&lambda_ptr, sizeof(T) * robots * force_dimension),
                    "ConstrainedAbaFactors lambda cudaMalloc");
                if (store_a) {
                    articulus::cuda::detail::check(
                        cudaMalloc(&a_ptr, sizeof(T) * robots * nv),
                        "ConstrainedAbaFactors a cudaMalloc");
                }
            }

            ~CudaConstrainedFactorsHandle()
            {
                int prev = 0;
                if (cudaGetDevice(&prev) == cudaSuccess) {
                    if (prev != device_id) {
                        cudaSetDevice(device_id);
                    }
                    if (device_ptr) {
                        cudaFree(device_ptr);
                    }
                    if (a_ptr) {
                        cudaFree(a_ptr);
                    }
                    if (lambda_ptr) {
                        cudaFree(lambda_ptr);
                    }
                    if (prev != device_id) {
                        cudaSetDevice(prev);
                    }
                }
            }

            CudaConstrainedFactorsHandle(const CudaConstrainedFactorsHandle&) = delete;
            CudaConstrainedFactorsHandle& operator=(const CudaConstrainedFactorsHandle&) = delete;
        };

        template <class T> void bind_cuda_contacts_precision(nb::module_& m)
        {
            using B = PyCudaBatch<T>;
            using ConstrainedHandle = CudaConstrainedFactorsHandle<T>;
            const auto none = nb::none();
            const char* suffix = std::is_same_v<T, float> ? "32" : "";

            nb::class_<ConstrainedHandle>(
                m, (std::string("ConstrainedAbaFactors") + suffix).c_str(),
                "Opaque CUDA constrained ABA factorization returned by "
                "`constrained_aba_cuda(..., keep_factors=True)` or "
                "`constrained_step_cuda(..., keep_factors=True)` for reuse in "
                "`constrained_aba_vjp_cuda` / `constrained_step_vjp_cuda`.")
                .def_ro("robots", &ConstrainedHandle::robots)
                .def_ro("nv", &ConstrainedHandle::nv)
                .def_ro("force_dimension", &ConstrainedHandle::force_dimension)
                .def_ro("device_id", &ConstrainedHandle::device_id);

            m.def(
                "contact_jacobian",
                [=](B& b, bool release) {
                    const auto call_lock = b.lock_scratch_call();
                    const DeviceGuard device_guard(b.model.device_id);
                    const std::size_t rows = contact_dimension(b);
                    const std::size_t count = rows * b.nv() * b.robots();
                    T* Jc = b.scratch_device_locked(0, count);
                    cuda_launch(
                        b, release, [&] { cu::contact_jacobian(b.model.device, b.batch, Jc); });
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
                    cuda_launch(b, release,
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(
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
                    cuda_launch(b, release,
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
                    cuda_launch(b, release, [&] {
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
                    const std::optional<CudaIn2<T>>& lambda_guess, bool keep_factors,
                    std::uintptr_t stream, nb::handle out) -> nb::object {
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
                    if (!keep_factors) {
                        cu::constrained_aba(
                            b.model.device, b.batch, s, a, lambda, refs, cuda_stream);
                        return nb::make_tuple(direct.result(0), direct.result(1));
                    }
                    const std::size_t entries = constrained_kept_entries(b, s);
                    const bool is_direct = s.solver == articulus::ConstraintSolver::Direct;
                    auto handle = std::make_unique<ConstrainedHandle>(
                        entries, b.robots(), n, rows, is_direct, true, b.model.device_id);
                    cu::detail::constrained_aba_keep_factors(b.model.device, b.batch, s, a, lambda,
                        refs, handle->device_ptr, cuda_stream);
                    copy_rows(handle->a_ptr, a, static_cast<int>(n),
                        static_cast<int>(b.robots()), cuda_stream);
                    copy_rows(handle->lambda_ptr, lambda, static_cast<int>(rows),
                        static_cast<int>(b.robots()), cuda_stream);
                    return nb::make_tuple(
                        direct.result(0), direct.result(1), nb::cast(std::move(handle)));
                },
                "batch"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, "keep_factors"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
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
                    const ConstrainedHandle* kept_factors, std::uintptr_t stream, nb::handle out) {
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
                    if (kept_factors && !pgrads.active()) {
                        const bool is_direct = s.solver == articulus::ConstraintSolver::Direct;
                        require(kept_factors->device_id == b.model.device_id
                                && kept_factors->robots == b.robots()
                                && kept_factors->nv == n
                                && kept_factors->force_dimension == rows
                                && kept_factors->direct == is_direct
                                && kept_factors->entries == constrained_kept_entries(b, s)
                                && kept_factors->a_ptr != nullptr,
                            "factors: does not match this batch, solver, or operation");
                        copy_rows(a, kept_factors->a_ptr, static_cast<int>(n),
                            static_cast<int>(b.robots()), cuda_stream);
                        copy_rows(lambda, kept_factors->lambda_ptr, static_cast<int>(rows),
                            static_cast<int>(b.robots()), cuda_stream);
                        cu::detail::constrained_aba_vjp_from_factors(b.model.device, b.batch, s,
                            abar, lbar, kept_factors->lambda_ptr, q_bar, v_bar, tau_bar, refs,
                            kept_factors->device_ptr, cuda_stream);
                    } else if (pgrads.active()) {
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
                nb::arg("param_grads").none() = nb::none(), "factors"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "(a, lambda, q_bar, v_bar, tau_bar[, param_grads]) for CUDA cotangents.");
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
            m.def(
                "constrained_step_cuda",
                [=](B& b, T dt, const PyConstraintSettings* settings,
                    const std::optional<CudaIn2<T>>& references,
                    const std::optional<CudaIn2<T>>& lambda_guess, bool keep_factors,
                    std::uintptr_t stream, nb::handle out) -> nb::object {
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
                    if (!keep_factors) {
                        cu::constrained_step(b.model.device, b.batch, s, dt, q_next, v_next,
                            lambda, refs, cuda_stream);
                        return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2));
                    }
                    const std::size_t entries = constrained_kept_entries(b, s);
                    const bool is_direct = s.solver == articulus::ConstraintSolver::Direct;
                    auto handle = std::make_unique<ConstrainedHandle>(
                        entries, b.robots(), b.nv(), rows, is_direct, false, b.model.device_id);
                    cu::detail::constrained_step_keep_factors(b.model.device, b.batch, s, dt,
                        q_next, v_next, lambda, refs, handle->device_ptr, cuda_stream);
                    copy_rows(handle->lambda_ptr, lambda, static_cast<int>(rows),
                        static_cast<int>(b.robots()), cuda_stream);
                    return nb::make_tuple(direct.result(0), direct.result(1), direct.result(2),
                        nb::cast(std::move(handle)));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, "keep_factors"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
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
                    const ConstrainedHandle* kept_factors, std::uintptr_t stream, nb::handle out) {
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
                    if (kept_factors && !pgrads.active()) {
                        const bool is_direct = s.solver == articulus::ConstraintSolver::Direct;
                        require(kept_factors->device_id == b.model.device_id
                                && kept_factors->robots == b.robots()
                                && kept_factors->nv == b.nv()
                                && kept_factors->force_dimension == rows
                                && kept_factors->direct == is_direct
                                && kept_factors->entries == constrained_kept_entries(b, s),
                            "factors: does not match this batch or solver");
                        copy_rows(lambda, kept_factors->lambda_ptr, static_cast<int>(rows),
                            static_cast<int>(b.robots()), cuda_stream);
                        cu::detail::constrained_step_vjp_from_factors(b.model.device, b.batch, s,
                            dt, next, pq, pv, pl, kept_factors->lambda_ptr, q_bar, v_bar, tau_bar,
                            refs, kept_factors->device_ptr, cuda_stream);
                    } else if (pgrads.active()) {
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
                nb::arg("param_grads").none() = nb::none(), "factors"_a = none, "stream"_a = 0,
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
                    const std::optional<CudaIn2<T>>& impulse_guess, bool keep_factors,
                    std::uintptr_t stream, nb::handle out) -> nb::object {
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
                    if (!keep_factors) {
                        cu::impulse_dynamics(b.model.device, b.batch, restitution, s, v_plus,
                            impulse, cuda_stream);
                        return nb::make_tuple(direct.result(0), direct.result(1));
                    }
                    const std::size_t entries = constrained_kept_entries(b, s);
                    const bool is_direct = s.solver == articulus::ConstraintSolver::Direct;
                    auto handle = std::make_unique<ConstrainedHandle>(
                        entries, b.robots(), n, rows, is_direct, true, b.model.device_id);
                    cu::detail::impulse_dynamics_keep_factors(b.model.device, b.batch, restitution,
                        s, v_plus, impulse, handle->device_ptr, cuda_stream);
                    copy_rows(handle->a_ptr, v_plus, static_cast<int>(n),
                        static_cast<int>(b.robots()), cuda_stream);
                    copy_rows(handle->lambda_ptr, impulse, static_cast<int>(rows),
                        static_cast<int>(b.robots()), cuda_stream);
                    return nb::make_tuple(
                        direct.result(0), direct.result(1), nb::cast(std::move(handle)));
                },
                "batch"_a, nb::kw_only(), "restitution"_a = T(0), "settings"_a = none,
                "impulse_guess"_a = none, "keep_factors"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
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
                    const ConstrainedHandle* kept_factors, std::uintptr_t stream, nb::handle out) {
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
                    if (kept_factors && !pgrads.active()) {
                        const bool is_direct = s.solver == articulus::ConstraintSolver::Direct;
                        require(kept_factors->device_id == b.model.device_id
                                && kept_factors->robots == b.robots()
                                && kept_factors->nv == n
                                && kept_factors->force_dimension == rows
                                && kept_factors->direct == is_direct
                                && kept_factors->entries == constrained_kept_entries(b, s)
                                && kept_factors->a_ptr != nullptr,
                            "factors: does not match this batch, solver, or operation");
                        copy_rows(v_plus, kept_factors->a_ptr, static_cast<int>(n),
                            static_cast<int>(b.robots()), cuda_stream);
                        copy_rows(impulse, kept_factors->lambda_ptr, static_cast<int>(rows),
                            static_cast<int>(b.robots()), cuda_stream);
                        cu::detail::impulse_dynamics_vjp_from_factors(b.model.device, b.batch,
                            restitution, s, vbar, ibar, kept_factors->lambda_ptr, q_bar, v_bar,
                            kept_factors->device_ptr, cuda_stream);
                    } else if (pgrads.active()) {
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
                nb::arg("param_grads").none() = nb::none(), "factors"_a = none, "stream"_a = 0,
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
        }

    } // namespace

    void bind_cuda_contacts(nb::module_& m)
    {
        bind_cuda_contacts_precision<double>(m);
        bind_cuda_contacts_precision<float>(m);
    }

} // namespace articulus_py
