#include "cuda_common.hpp"

namespace articulus_py
{
    namespace
    {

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

    void bind_cuda_manifold(nb::module_& m)
    {
        bind_cuda_manifold_precision<double>(m);
        bind_cuda_manifold_precision<float>(m);
    }

} // namespace articulus_py
