#include "jax_ffi_cpu_common.hpp"

#include <cstdint>
#include <memory>

namespace articulus_py::jax_ffi
{
    template <class T> HandleRegistry<CpuModelEntry<T>>& cpu_model_registry()
    {
        static HandleRegistry<CpuModelEntry<T>> registry;
        return registry;
    }

    template <class T> HandleRegistry<const articulus::ContactSet<T>>& cpu_contact_registry()
    {
        static HandleRegistry<const articulus::ContactSet<T>> registry;
        return registry;
    }

    template HandleRegistry<CpuModelEntry<double>>& cpu_model_registry<double>();
    template HandleRegistry<CpuModelEntry<float>>& cpu_model_registry<float>();
    template HandleRegistry<const articulus::ContactSet<double>>& cpu_contact_registry<double>();
    template HandleRegistry<const articulus::ContactSet<float>>& cpu_contact_registry<float>();

    void bind_jax_ffi_cpu(nb::module_& m)
    {
        m.def(
            "_jax_ffi_targets",
            []() {
                nb::dict targets;
                register_jax_ffi_cpu_manifold(targets);
                register_jax_ffi_cpu_dynamics(targets);
                register_jax_ffi_cpu_kinematics(targets);
                register_jax_ffi_cpu_contacts(targets);
                register_jax_ffi_cpu_params(targets);
                return targets;
            },
            "XLA FFI CPU handler capsules keyed by custom call target name.");

        m.def(
            "_jax_ffi_register_model",
            [](const PyModel<double>& model) {
                return cpu_model_registry<double>().insert(
                    std::make_shared<CpuModelEntry<double>>(model.model));
            },
            "model"_a);
        m.def(
            "_jax_ffi_register_model",
            [](const PyModel<float>& model) {
                return cpu_model_registry<float>().insert(
                    std::make_shared<CpuModelEntry<float>>(model.model));
            },
            "model"_a);

        m.def(
            "_jax_ffi_unregister_model",
            [](std::int64_t handle, bool is_f32) {
                if (is_f32) {
                    return cpu_model_registry<float>().erase(handle);
                }
                return cpu_model_registry<double>().erase(handle);
            },
            "handle"_a, "is_f32"_a);

        m.def(
            "_jax_ffi_register_contacts",
            [](const articulus::ContactSet<double>& contacts) {
                return cpu_contact_registry<double>().insert(
                    std::make_shared<const articulus::ContactSet<double>>(contacts));
            },
            "contacts"_a);
        m.def(
            "_jax_ffi_register_contacts",
            [](const articulus::ContactSet<float>& contacts) {
                return cpu_contact_registry<float>().insert(
                    std::make_shared<const articulus::ContactSet<float>>(contacts));
            },
            "contacts"_a);

        m.def(
            "_jax_ffi_unregister_contacts",
            [](std::int64_t handle, bool is_f32) {
                if (is_f32) {
                    return cpu_contact_registry<float>().erase(handle);
                }
                return cpu_contact_registry<double>().erase(handle);
            },
            "handle"_a, "is_f32"_a);

        m.def(
            "_jax_ffi_aba_kept_stride",
            [](const PyModel<double>& model) -> std::size_t {
                const auto view = model.model.view();
                std::size_t k = 0, k2 = 0;
                if (view.nmimic > 0) {
                    k = static_cast<std::size_t>(view.alive_offset[view.njoints]);
                    for (int body = 0; body < view.njoints; ++body) {
                        const std::size_t slots = static_cast<std::size_t>(
                            view.alive_offset[body + 1] - view.alive_offset[body]);
                        k2 += slots * slots;
                    }
                }
                return 6 * (static_cast<std::size_t>(view.nv) + 2 * k)
                    + (7 * static_cast<std::size_t>(view.nv)
                        + static_cast<std::size_t>(view.njoints) + k2);
            },
            "model"_a);
        m.def(
            "_jax_ffi_aba_kept_stride",
            [](const PyModel<float>& model) -> std::size_t {
                const auto view = model.model.view();
                std::size_t k = 0, k2 = 0;
                if (view.nmimic > 0) {
                    k = static_cast<std::size_t>(view.alive_offset[view.njoints]);
                    for (int body = 0; body < view.njoints; ++body) {
                        const std::size_t slots = static_cast<std::size_t>(
                            view.alive_offset[body + 1] - view.alive_offset[body]);
                        k2 += slots * slots;
                    }
                }
                return 6 * (static_cast<std::size_t>(view.nv) + 2 * k)
                    + (7 * static_cast<std::size_t>(view.nv)
                        + static_cast<std::size_t>(view.njoints) + k2);
            },
            "model"_a);

        m.def(
            "_jax_ffi_clear_registry",
            []() {
                cpu_model_registry<double>().clear();
                cpu_model_registry<float>().clear();
                cpu_contact_registry<double>().clear();
                cpu_contact_registry<float>().clear();
            },
            "Release all registered CPU JAX FFI models, contacts, and pooled workspaces.");
    }

} // namespace articulus_py::jax_ffi
