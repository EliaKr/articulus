#include "cuda_common.hpp"

namespace articulus_py
{
    namespace
    {

        // Opaque device-side ABA factorization handle for reuse in `aba_vjp_cuda(..., factors=...)`
        // and `step_vjp_cuda(..., factors=...)`.
        template <class T> struct CudaAbaFactorsHandle
        {
            T* device_ptr { nullptr };
            std::size_t entries { };
            std::size_t robots { };
            std::size_t nv { };
            int device_id { 0 };

            CudaAbaFactorsHandle(
                std::size_t n_entries, std::size_t n_robots, std::size_t n_nv, int dev_id)
                : entries(n_entries), robots(n_robots), nv(n_nv), device_id(dev_id)
            {
                const DeviceGuard guard(device_id);
                articulus::cuda::detail::check(
                    cudaMalloc(&device_ptr, sizeof(T) * entries), "AbaFactors cudaMalloc");
            }

            ~CudaAbaFactorsHandle()
            {
                if (device_ptr) {
                    int prev = 0;
                    if (cudaGetDevice(&prev) == cudaSuccess) {
                        if (prev != device_id) {
                            cudaSetDevice(device_id);
                        }
                        cudaFree(device_ptr);
                        if (prev != device_id) {
                            cudaSetDevice(prev);
                        }
                    }
                }
            }

            CudaAbaFactorsHandle(const CudaAbaFactorsHandle&) = delete;
            CudaAbaFactorsHandle& operator=(const CudaAbaFactorsHandle&) = delete;
        };

        template <class T> void bind_cuda_dynamics_precision(nb::module_& m)
        {
            using DM = PyDeviceModel<T>;
            using B = PyCudaBatch<T>;
            using FactorsHandle = CudaAbaFactorsHandle<T>;
            const auto none = nb::none();
            const ReferenceFrame local = ReferenceFrame::Local;
            const char* suffix = std::is_same_v<T, float> ? "32" : "";

            nb::class_<FactorsHandle>(m, (std::string("AbaFactors") + suffix).c_str(),
                "Opaque CUDA ABA factorization returned by `aba_cuda(..., keep_factors=True)` or "
                "`step_cuda(..., keep_factors=True)` for reuse in `aba_vjp_cuda` / "
                "`step_vjp_cuda`.")
                .def_ro("robots", &FactorsHandle::robots)
                .def_ro("nv", &FactorsHandle::nv)
                .def_ro("device_id", &FactorsHandle::device_id);

            def_batch_call<T>(
                m, "rnea", [](B& b) { cu::rnea(b.model.device, b.batch); }, fetch_tau<T>,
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
            def_batch_call<T>(
                m, "aba", [](B& b) { cu::aba(b.model.device, b.batch); }, fetch_acc<T>,
                "Forward dynamics (uses q, v, tau and any external forces): accelerations (batch, "
                "nv).");
            m.def(
                "aba_cuda",
                [](B& b, bool keep_factors, std::uintptr_t stream, nb::handle out) -> nb::object {
                    if (!keep_factors) {
                        return run_given<T>(
                            b, { }, { cu::BatchArray::a },
                            [](auto& device, auto& batch, cudaStream_t s) {
                                cu::aba(device, batch, s);
                            },
                            stream, out);
                    }
                    const std::size_t entries = cu::detail::aba_factor_layout(b.batch).entries();
                    auto handle = std::make_unique<FactorsHandle>(
                        entries, b.robots(), b.nv(), b.model.device_id);
                    T* kept = handle->device_ptr;
                    nb::object a = run_given<T>(
                        b, { }, { cu::BatchArray::a },
                        [kept](auto& device, auto& batch, cudaStream_t s) {
                            cu::detail::aba_keep_factors(device, batch, kept, s);
                        },
                        stream, out);
                    return nb::make_tuple(a, nb::cast(std::move(handle)));
                },
                "batch"_a, nb::kw_only(), "keep_factors"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Forward dynamics, entirely on the device (uses q/v/tau uploaded via "
                "upload_cuda): a fresh CUDA (batch, nv) tensor, enqueued on `stream` (no "
                "backward yet).");
            m.def(
                "aba_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle tau,
                    nb::handle external_forces, bool keep_factors, std::uintptr_t stream,
                    nb::handle out) -> nb::object {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const std::lock_guard<std::mutex> guard(b.scratch_call);
                    if (!keep_factors) {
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
                    }
                    const std::size_t entries = cu::detail::aba_factor_layout(b.batch).entries();
                    auto handle = std::make_unique<FactorsHandle>(
                        entries, b.robots(), b.nv(), b.model.device_id);
                    T* kept = handle->device_ptr;
                    nb::object a = run_given<T>(
                        b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::v, v },
                            { cu::BatchArray::tau, tau },
                            { cu::BatchArray::external_forces, external_forces } },
                        { cu::BatchArray::a },
                        [kept](auto& device, auto& batch, cudaStream_t s) {
                            cu::detail::aba_keep_factors(device, batch, kept, s);
                        },
                        stream, out);
                    return nb::make_tuple(a, nb::cast(std::move(handle)));
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(),
                nb::arg("external_forces").none() = nb::none(), "keep_factors"_a = false,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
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
            // ---- semi-implicit Euler steps (cu::step, cu::constrained_step) ------------------
            m.def(
                "step_cuda",
                [=](B& b, T dt, bool keep_factors, std::uintptr_t stream,
                    nb::handle out) -> nb::object {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    const DeviceGuard device_guard(b.model.device_id);
                    const auto lock = b.lock_call();
                    const Outputs<T> outputs(
                        out, 2, b.robots(), b.model.device_id, to_stream(stream));
                    DirectArrays<T> direct(b, outputs, cuda_stream);
                    T* q_next = direct.output(0, 0, b.nq());
                    T* v_next = direct.output(1, 1, b.nv());
                    if (!keep_factors) {
                        cu::step(b.model.device, b.batch, dt, q_next, v_next, cuda_stream);
                        return nb::make_tuple(direct.result(0), direct.result(1));
                    }
                    const std::size_t entries = cu::detail::aba_factor_layout(b.batch).entries();
                    auto handle = std::make_unique<FactorsHandle>(
                        entries, b.robots(), b.nv(), b.model.device_id);
                    cu::detail::step_keep_factors(b.model.device, b.batch, dt, q_next, v_next,
                        handle->device_ptr, cuda_stream);
                    return nb::make_tuple(
                        direct.result(0), direct.result(1), nb::cast(std::move(handle)));
                },
                "batch"_a, "dt"_a, nb::kw_only(), "keep_factors"_a = false, "stream"_a = 0,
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
                    const FactorsHandle* kept_factors, std::uintptr_t stream, nb::handle out) {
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
                    if (kept_factors && !pgrads.active()) {
                        const std::size_t entries
                            = cu::detail::aba_factor_layout(b.batch).entries();
                        require(kept_factors->device_id == b.model.device_id
                                && kept_factors->robots == b.robots()
                                && kept_factors->nv == b.nv()
                                && kept_factors->entries == entries,
                            "factors: does not match this batch");
                        cu::detail::step_vjp_from_factors(b.model.device, b.batch, dt, next, pq, pv,
                            q_bar, v_bar, tau_bar, kept_factors->device_ptr, cuda_stream);
                    } else if (pgrads.active()) {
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
                "v_next_bar"_a = none, nb::arg("param_grads").none() = nb::none(),
                "factors"_a = none, "stream"_a = 0, nb::arg("out").none() = nb::none(),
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
                "aba_vjp_cuda",
                [](B& b, nb::handle param_grads, const FactorsHandle* kept_factors,
                    std::uintptr_t stream, nb::handle out) {
                    const cudaStream_t cuda_stream = to_stream(stream);
                    CudaParameterCotangents<T> pgrads(param_grads, b.robots(), b.bodies(), b.nv(),
                        b.model.device_id, cuda_stream);
                    nb::object res = run_given<T>(
                        b, { },
                        { cu::BatchArray::a, cu::BatchArray::aba_vjp_tau_bar,
                            cu::BatchArray::aba_vjp_q_bar, cu::BatchArray::aba_vjp_v_bar },
                        [&](auto& device, auto& batch, cudaStream_t s) {
                            if (kept_factors && !pgrads.active()) {
                                const auto layout = cu::detail::aba_factor_layout(batch);
                                require(kept_factors->device_id == b.model.device_id
                                        && kept_factors->robots == b.robots()
                                        && kept_factors->nv == b.nv()
                                        && kept_factors->entries == layout.entries(),
                                    "factors: does not match this batch");
                                cu::detail::aba_vjp_from_factors(
                                    device, batch, kept_factors->device_ptr, s);
                                copy_rows(batch.a_data(), layout.a(kept_factors->device_ptr),
                                    static_cast<int>(b.nv()), static_cast<int>(b.robots()), s);
                            } else if (pgrads.active()) {
                                cu::aba_vjp(device, batch, pgrads.get(), s);
                            } else {
                                cu::aba_vjp(device, batch, s);
                            }
                        },
                        stream, out);
                    return pgrads.active() ? append_to_tuple(res, pgrads.result) : res;
                },
                "batch"_a, nb::kw_only(), nb::arg("param_grads").none() = nb::none(),
                "factors"_a = none, "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to aba_cuda: (a, tau_bar, q_bar, v_bar[, "
                "param_grads]).");
            m.def(
                "aba_vjp_cuda",
                [](DM& model, nb::handle q, nb::handle v, nb::handle tau, nb::handle a_bar,
                    nb::handle external_forces, nb::handle param_grads,
                    const FactorsHandle* kept_factors, std::uintptr_t stream, nb::handle out) {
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
                            if (kept_factors && !pgrads.active()) {
                                const auto layout = cu::detail::aba_factor_layout(batch);
                                require(kept_factors->device_id == b.model.device_id
                                        && kept_factors->robots == b.robots()
                                        && kept_factors->nv == b.nv()
                                        && kept_factors->entries == layout.entries(),
                                    "factors: does not match this batch");
                                cu::detail::aba_vjp_from_factors(
                                    device, batch, kept_factors->device_ptr, s);
                                copy_rows(batch.a_data(), layout.a(kept_factors->device_ptr),
                                    static_cast<int>(b.nv()), static_cast<int>(b.robots()), s);
                            } else if (pgrads.active()) {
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
                nb::arg("param_grads").none() = nb::none(), "factors"_a = none, "stream"_a = 0,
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
            def_batch_call<T>(
                m, "crba", [](B& b) { cu::crba(b.model.device, b.batch); }, fetch_mass<T>,
                "Mass matrices, (batch, nv, nv).");
            def_batch_call<T>(
                m, "inverse_mass_matrix",
                [](B& b) { cu::inverse_mass_matrix(b.model.device, b.batch); }, fetch_minv<T>,
                "Inverse mass matrices, (batch, nv, nv).");
            def_batch_call<T>(
                m, "rnea_derivatives", [](B& b) { cu::rnea_derivatives(b.model.device, b.batch); },
                fetch_rnea_derivatives<T>, "(dtau/dq, dtau/dv), each (batch, nv, nv).");
            m.def(
                "aba_derivatives",
                [=](B& b, bool download, bool release) -> nb::object {
                    cuda_launch(b, release, [&] { cu::aba_derivatives(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    Uninitialized<T> dq(b.nv() * b.nv() * b.robots()),
                        dv(b.nv() * b.nv() * b.robots()), dtau(b.nv() * b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download_aba_derivatives(dq.data(), dv.data(), dtau.data());
                    });
                    return nb::make_tuple(row_major_batch(dq, b.nv(), b.nv(), b.robots()),
                        row_major_batch(dv, b.nv(), b.nv(), b.robots()),
                        row_major_batch(dtau, b.nv(), b.nv(), b.robots()),
                        fetch_acc<T>(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "(da/dq, da/dv, da/dtau, a): each matrix (batch, nv, nv), a (batch, nv).");

            // ---- forward-mode (JVP) and reverse-mode (VJP) companions ----------------------
            m.def(
                "rnea_jvp",
                [=](B& b, bool download, nb::handle param_tangents, bool release) -> nb::object {
                    CudaHostParameterTangents<T> params(
                        param_tangents, b.robots(), b.bodies(), b.nv(), b.model.device_id);
                    cuda_launch(b, release, [&] {
                        if (params.active()) {
                            cu::rnea_jvp(b.model.device, b.batch, params.get());
                        } else {
                            cu::rnea_jvp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    return nb::make_tuple(
                        fetch_tau<T>(b, release), fetch_rnea_jvp_dtau<T>(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(),
                nb::arg("param_tangents").none() = nb::none(), "release_gil"_a = true,
                "Forward-mode (JVP) companion to rnea: (tau, dtau).");
            def_batch_call<T>(
                m, "mass_matvec", [](B& b) { cu::mass_matvec(b.model.device, b.batch); },
                fetch_mass_matvec_Mx<T>,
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
                    cuda_launch(b, release, [&] {
                        if (params.active()) {
                            cu::aba_jvp(b.model.device, b.batch, params.get());
                        } else {
                            cu::aba_jvp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    return nb::make_tuple(
                        fetch_acc<T>(b, release), fetch_aba_jvp_da<T>(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(),
                nb::arg("param_tangents").none() = nb::none(), "release_gil"_a = true,
                "Forward-mode (JVP) companion to aba: (a, da).");
            def_batch_call<T>(
                m, "inverse_mass_matvec",
                [](B& b) { cu::inverse_mass_matvec(b.model.device, b.batch); },
                fetch_inverse_mass_matvec_z<T>,
                "M(q)^-1 @ x directly, without assembling the inverse mass matrix, (batch, nv). "
                "Needs x uploaded via upload_tangents(dtau=...).");
            const auto inverse_mass_matvec_impl
                = [](B& b, bool keep_factors, std::uintptr_t stream, nb::handle out) -> nb::object {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 1, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::inverse_mass_matvec_z);
                if (!keep_factors) {
                    cu::inverse_mass_matvec(b.model.device, b.batch, cuda_stream);
                    return arrays.result(0);
                }
                const std::size_t entries = cu::detail::aba_factor_layout(b.batch).entries();
                auto handle = std::make_unique<FactorsHandle>(
                    entries, b.robots(), b.nv(), b.model.device_id);
                cu::detail::inverse_mass_matvec_keep_factors(
                    b.model.device, b.batch, handle->device_ptr, cuda_stream);
                return nb::make_tuple(arrays.result(0), nb::cast(std::move(handle)));
            };
            m.def("inverse_mass_matvec_cuda", inverse_mass_matvec_impl, "batch"_a, nb::kw_only(),
                "keep_factors"_a = false, "stream"_a = 0, nb::arg("out").none() = nb::none(),
                "M(q)^-1 @ x directly, entirely on the device, without assembling the inverse "
                "mass matrix: a fresh CUDA (batch, nv) tensor. Needs x uploaded via "
                "upload_tangents_cuda(dtau=...).");
            m.def(
                "inverse_mass_matvec_cuda",
                [=](DM& model, nb::handle q, nb::handle x, bool keep_factors, std::uintptr_t stream,
                    nb::handle out) -> nb::object {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dtau, x } },
                        { { 0, cu::BatchArray::inverse_mass_matvec_z } }, out, stream);
                    return inverse_mass_matvec_impl(b, keep_factors, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, nb::kw_only(), "keep_factors"_a = false, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "M(q)^-1 @ x directly, entirely on the device, without assembling the inverse "
                "mass matrix: a fresh CUDA (batch, nv) tensor. Needs x uploaded via "
                "upload_tangents_cuda(dtau=...). "
                "Given a DeviceModel and the tensors q, x (read in place), with no copy in or out; "
                "computed in a batch the DeviceModel keeps per batch size.");
            const auto inverse_mass_matvec_vjp_impl = [](B& b, const FactorsHandle* kept_factors,
                                                          std::uintptr_t stream, nb::handle out) {
                const cudaStream_t cuda_stream = to_stream(stream);
                const DeviceGuard device_guard(b.model.device_id);
                const auto lock = b.lock_call();
                const Outputs<T> outputs(out, 3, b.robots(), b.model.device_id, to_stream(stream));
                CallArrays<T> arrays(b, outputs, cuda_stream);
                arrays.output(0, cu::BatchArray::inverse_mass_matvec_z);
                arrays.output(1, cu::BatchArray::inverse_mass_matvec_vjp_q_bar);
                arrays.output(2, cu::BatchArray::inverse_mass_matvec_vjp_x_bar);
                if (kept_factors) {
                    const auto layout = cu::detail::aba_factor_layout(b.batch);
                    require(kept_factors->device_id == b.model.device_id
                            && kept_factors->robots == b.robots()
                            && kept_factors->nv == b.nv()
                            && kept_factors->entries == layout.entries(),
                        "factors: does not match this batch");
                    cu::detail::inverse_mass_matvec_vjp_from_factors(
                        b.model.device, b.batch, kept_factors->device_ptr, cuda_stream);
                    copy_rows(b.batch.array_data(cu::BatchArray::inverse_mass_matvec_z),
                        layout.a(kept_factors->device_ptr), static_cast<int>(b.nv()),
                        static_cast<int>(b.robots()), cuda_stream);
                } else {
                    cu::inverse_mass_matvec_vjp(b.model.device, b.batch, cuda_stream);
                }
                return nb::make_tuple(arrays.result(0), arrays.result(1), arrays.result(2));
            };
            m.def("inverse_mass_matvec_vjp_cuda", inverse_mass_matvec_vjp_impl, "batch"_a,
                nb::kw_only(), "factors"_a = none, "stream"_a = 0,
                nb::arg("out").none() = nb::none(),
                "Reverse-mode (VJP) companion to inverse_mass_matvec_cuda, entirely on the device: "
                "(z, q_bar, x_bar) for z = M(q)^-1 @ x, each a fresh CUDA (batch, nv) tensor. "
                "Needs x uploaded via upload_tangents_cuda(dtau=...) and the cotangent via "
                "upload_cotangents_cuda(y_bar=...).");
            m.def(
                "inverse_mass_matvec_vjp_cuda",
                [=](DM& model, nb::handle q, nb::handle x, nb::handle y_bar,
                    const FactorsHandle* kept_factors, std::uintptr_t stream, nb::handle out) {
                    PyCudaBatch<T>& b = scratch_batch(model, input_rows(q));
                    const ScratchCall<T> call(b,
                        { { cu::BatchArray::q, q }, { cu::BatchArray::dtau, x },
                            { cu::BatchArray::y_bar, y_bar } },
                        { { 0, cu::BatchArray::inverse_mass_matvec_z },
                            { 1, cu::BatchArray::inverse_mass_matvec_vjp_q_bar },
                            { 2, cu::BatchArray::inverse_mass_matvec_vjp_x_bar } },
                        out, stream);
                    return inverse_mass_matvec_vjp_impl(b, kept_factors, stream, call.out());
                },
                "model"_a, "q"_a, "x"_a, "y_bar"_a, nb::kw_only(), "factors"_a = none,
                "stream"_a = 0, nb::arg("out").none() = nb::none(),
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
                    cuda_launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::rnea_vjp(b.model.device, b.batch, pgrads.get());
                        } else {
                            cu::rnea_vjp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    Uninitialized<T> q_bar(b.nv() * b.robots()), v_bar(b.nv() * b.robots()),
                        a_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(b.batch.rnea_vjp_q_bar_device(), q_bar.data());
                        b.batch.download(b.batch.rnea_vjp_v_bar_device(), v_bar.data());
                        b.batch.download(b.batch.rnea_vjp_a_bar_device(), a_bar.data());
                    });
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
                        if (pgrads.active()) {
                            cu::aba_vjp(b.model.device, b.batch, pgrads.get());
                        } else {
                            cu::aba_vjp(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    Uninitialized<T> tau_bar(b.nv() * b.robots()), q_bar(b.nv() * b.robots()),
                        v_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(b.batch.aba_vjp_tau_bar_device(), tau_bar.data());
                        b.batch.download(b.batch.aba_vjp_q_bar_device(), q_bar.data());
                        b.batch.download(b.batch.aba_vjp_v_bar_device(), v_bar.data());
                    });
                    pgrads.download(b, release);
                    nb::object res = nb::make_tuple(fetch_acc<T>(b, release),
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
                    cuda_launch(b, release, [&] { cu::mass_matvec_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    Uninitialized<T> q_bar(b.nv() * b.robots()), x_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(b.batch.mass_matvec_vjp_q_bar_device(), q_bar.data());
                        b.batch.download(b.batch.mass_matvec_vjp_x_bar_device(), x_bar.data());
                    });
                    return nb::make_tuple(fetch_mass_matvec_Mx<T>(b, release),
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
                    cuda_launch(
                        b, release, [&] { cu::inverse_mass_matvec_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    cuda_sync(b, release);
                    Owned<T> q_bar(b.nv() * b.robots()), x_bar(b.nv() * b.robots());
                    run_on_device(b, release, [&] {
                        b.batch.download(
                            b.batch.inverse_mass_matvec_vjp_q_bar_device(), *q_bar.storage);
                        b.batch.download(
                            b.batch.inverse_mass_matvec_vjp_x_bar_device(), *x_bar.storage);
                    });
                    return nb::make_tuple(fetch_inverse_mass_matvec_z<T>(b, release),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(x_bar, b.nv(), b.robots()));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to inverse_mass_matvec: (z, q_bar, x_bar) for "
                "z = M(q)^-1 @ x. Needs x uploaded via upload_tangents(dtau=...) and the "
                "cotangent via upload_cotangents(y_bar=...).");
            m.def(
                "nonlinear_effects_vjp",
                [=](B& b, const std::optional<In2<T>>& y_bar, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    maybe_upload_tau_bar(b, y_bar);
                    cuda_launch(b, release,
                        [&] { cu::nonlinear_effects_vjp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release,
                        [&] { cu::generalized_gravity_vjp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release,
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
                    cuda_launch(b, release,
                        [&] { cu::coriolis_matvec_vjp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
                        cu::coriolis_transpose_matvec_vjp(b.model.device, b.batch, nullptr);
                    });
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
                        cu::centroidal_map_transpose_matvec_vjp(
                            b.model.device, b.batch, f_dev, f_bar_out, nullptr);
                    });
                    Owned<T> f_bar_host = download_device(b, f_bar_out, b.robots() * 6, release);
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
                        cu::centroidal_map_time_variation_transpose_matvec_vjp(
                            b.model.device, b.batch, f_dev, f_bar_out, nullptr);
                    });
                    Owned<T> f_bar_host = download_device(b, f_bar_out, b.robots() * 6, release);
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
                        cu::centroidal_map_time_variation_vjp(
                            b.model.device, b.batch, bar, nullptr);
                    });
                    return nb::make_tuple(download_nv(b, b.batch.rnea_vjp_q_bar_device(), release),
                        download_nv(b, b.batch.rnea_vjp_v_bar_device(), release));
                },
                "batch"_a, "map_rate_bar"_a, nb::kw_only(), "release_gil"_a = true,
                "(q_bar, v_bar) of centroidal_map_time_variation for a (batch, 6, nv) cotangent.");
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
                    cuda_launch(b, release, [&] {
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
                "nonlinear_effects_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    cuda_launch(b, release,
                        [&] { cu::nonlinear_effects_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau<T>(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of nonlinear_effects along the uploaded (dq, dv).");
            m.def(
                "generalized_gravity_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    cuda_launch(b, release,
                        [&] { cu::generalized_gravity_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau<T>(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(g, dg) of generalized_gravity along the uploaded dq.");
            m.def(
                "mass_matvec_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    cuda_launch(b, release,
                        [&] { cu::detail::mass_matvec_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau<T>(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of M(q) x (x in a slot, dx in da slot) along uploaded (dq, da).");
            m.def(
                "inverse_mass_matvec_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    cuda_launch(b, release, [&] {
                        cu::detail::inverse_mass_matvec_jvp(b.model.device, b.batch, nullptr);
                    });
                    return nb::make_tuple(fetch_acc<T>(b, release),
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release,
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
                    cuda_launch(b, release,
                        [&] { cu::coriolis_matvec_jvp(b.model.device, b.batch, nullptr); });
                    return nb::make_tuple(fetch_tau<T>(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of C(q, v) x (x in a slot) along uploaded (dq, dv, da).");
            m.def(
                "coriolis_transpose_matvec_jvp",
                [=](B& b, bool release) {
                    const DeviceGuard device_guard(b.model.device_id);
                    cuda_launch(b, release, [&] {
                        cu::coriolis_transpose_matvec_jvp(b.model.device, b.batch, nullptr);
                    });
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                        cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
                        cu::centroidal_map_transpose_matvec_jvp(
                            b.model.device, b.batch, pf, pdf, nullptr);
                    });
                    return nb::make_tuple(fetch_tau<T>(b, release),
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
                        cu::centroidal_map_time_variation_transpose_matvec_jvp(
                            b.model.device, b.batch, pf, pdf, nullptr);
                    });
                    return nb::make_tuple(fetch_tau<T>(b, release),
                        download_nv(b, b.batch.rnea_jvp_dtau_device(), release));
                },
                "batch"_a, "f"_a, "df"_a, nb::kw_only(), "release_gil"_a = true,
                "(y, dy) of dA_G(q, v)^T f along uploaded (dq, dv) and df.");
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release, [&] {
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
                    cuda_launch(b, release,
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
                    cuda_launch(b, release,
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
                    cuda_launch(b, release, [&] {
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

    } // namespace

    void bind_cuda_dynamics(nb::module_& m)
    {
        bind_cuda_dynamics_precision<double>(m);
        bind_cuda_dynamics_precision<float>(m);
    }

} // namespace articulus_py
