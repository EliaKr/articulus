#include "jax_ffi_cuda_common.hpp"

#include <cstdint>
#include <memory>

namespace articulus_py::jax_ffi
{
    template <class T> HandleRegistry<CudaModelEntry<T>>& cuda_model_registry()
    {
        static HandleRegistry<CudaModelEntry<T>> registry;
        return registry;
    }

    template <class T> HandleRegistry<const articulus::ContactSet<T>>& cuda_contact_registry()
    {
        static HandleRegistry<const articulus::ContactSet<T>> registry;
        return registry;
    }

    template HandleRegistry<CudaModelEntry<double>>& cuda_model_registry<double>();
    template HandleRegistry<CudaModelEntry<float>>& cuda_model_registry<float>();
    template HandleRegistry<const articulus::ContactSet<double>>& cuda_contact_registry<double>();
    template HandleRegistry<const articulus::ContactSet<float>>& cuda_contact_registry<float>();

    void bind_jax_ffi_cuda(nb::module_& m)
    {
        m.def(
            "_jax_ffi_targets",
            []() {
                nb::dict targets;
                register_jax_ffi_cuda_manifold(targets);
                register_jax_ffi_cuda_dynamics(targets);
                register_jax_ffi_cuda_kinematics(targets);
                register_jax_ffi_cuda_contacts(targets);
                register_jax_ffi_cuda_params(targets);
                return targets;
            },
            "XLA FFI CUDA handler bundles/capsules keyed by custom call target name.");

        m.def(
            "_jax_ffi_register_model",
            [](const PyModel<double>& model) {
                return cuda_model_registry<double>().insert(
                    std::make_shared<CudaModelEntry<double>>(model.model));
            },
            "model"_a);
        m.def(
            "_jax_ffi_register_model",
            [](const PyModel<float>& model) {
                return cuda_model_registry<float>().insert(
                    std::make_shared<CudaModelEntry<float>>(model.model));
            },
            "model"_a);

        m.def(
            "_jax_ffi_unregister_model",
            [](std::int64_t handle, bool is_f32) {
                if (is_f32) {
                    return cuda_model_registry<float>().erase(handle);
                }
                return cuda_model_registry<double>().erase(handle);
            },
            "handle"_a, "is_f32"_a);

        m.def(
            "_jax_ffi_register_contacts",
            [](const articulus::ContactSet<double>& contacts) {
                return cuda_contact_registry<double>().insert(
                    std::make_shared<const articulus::ContactSet<double>>(contacts));
            },
            "contacts"_a);
        m.def(
            "_jax_ffi_register_contacts",
            [](const articulus::ContactSet<float>& contacts) {
                return cuda_contact_registry<float>().insert(
                    std::make_shared<const articulus::ContactSet<float>>(contacts));
            },
            "contacts"_a);

        m.def(
            "_jax_ffi_unregister_contacts",
            [](std::int64_t handle, bool is_f32) {
                if (is_f32) {
                    return cuda_contact_registry<float>().erase(handle);
                }
                return cuda_contact_registry<double>().erase(handle);
            },
            "handle"_a, "is_f32"_a);

        m.def(
            "_jax_ffi_clear_registry",
            []() {
                cuda_model_registry<double>().clear();
                cuda_model_registry<float>().clear();
                cuda_contact_registry<double>().clear();
                cuda_contact_registry<float>().clear();
            },
            "Release all registered CUDA JAX FFI device models, contacts, and pooled batches.");
    }

} // namespace articulus_py::jax_ffi
