#pragma once

#include <articulus/algorithm/detail/core/dynamics_products.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace articulus::simd::detail
{

    using articulus::detail::algorithm_core::DynamicsProduct;
    template <class T>
    using DynamicsProductArguments = articulus::detail::algorithm_core::DynamicsProductArguments<T>;

    template <class T, int Width, class... Arrays>
    void require_coordinate_arrays(
        const Model<T>& model, const Workspace<T, Width>& workspace, const Arrays*... arrays)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        validate_workspace(model, workspace);
        const std::size_t size = static_cast<std::size_t>(model.nv()) * workspace.batch_size();
        (articulus::detail::require_buffer(arrays, size, "coordinate array"), ...);
#else
        (void)model;
        (void)workspace;
        ((void)arrays, ...);
#endif
    }

    template <DynamicsProduct Product, bool HasMimic, ArrayLayout Layout, class T, int Width>
    void dynamics_product_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const DynamicsProductArguments<T>& arguments, const T* external_forces,
        const ContactForces<T>* contacts)
    {
        const ContactSetView<T> contact_arrays = contact_view(contacts);
        typename Workspace<T, Width>::JvpStorage* jvp_storage = nullptr;
        typename Workspace<T, Width>::VjpStorage* vjp_storage = nullptr;
        if constexpr (articulus::detail::algorithm_core::dynamics_product_needs_jvp(Product)) {
            jvp_storage = &workspace.jvp_storage();
        }
        if constexpr (articulus::detail::algorithm_core::dynamics_product_needs_vjp(Product)) {
            vjp_storage = &workspace.vjp_storage();
        }
        const int nv = model.nv();
        for_each_block_pack<HasMimic, Layout>(model, workspace, q,
            [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                DynamicsProductArguments<T> pack = arguments;
                pack.v = block.input(arguments.v, nv);
                pack.x = block.input(arguments.x, nv);
                pack.a = block.input(arguments.a, nv);
                pack.dq = block.input(arguments.dq, nv);
                pack.dv = block.input(arguments.dv, nv);
                pack.dx = block.input(arguments.dx, nv);
                pack.da = block.input(arguments.da, nv);
                pack.y_bar = block.input(arguments.y_bar, nv);
                const auto output = [&](T* destination) {
                    return destination != nullptr ? block.output(nv) : nullptr;
                };
                pack.y = output(arguments.y);
                pack.dy = output(arguments.dy);
                pack.q_bar = output(arguments.q_bar);
                pack.v_bar = output(arguments.v_bar);
                pack.x_bar = output(arguments.x_bar);
                DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                    nullptr, packed_robot, external_forces, nullptr };
                context.slot = worker;
                block.attach(context);
                attach_contacts<Layout>(context, contacts, contact_arrays);
                context.frame_major_count = Layout == ArrayLayout::robot_major ? 1 : 0;
                context.jvp_storage = jvp_storage;
                context.vjp_storage = vjp_storage;
                articulus::detail::algorithm_core::run_dynamics_product<Product>(
                    context, pack, workspace.root_acceleration(packed_robot));
                const auto store = [&](const T* source, T* destination) {
                    if (destination != nullptr) {
                        block.store(source, destination, nv);
                    }
                };
                store(pack.y, arguments.y);
                store(pack.dy, arguments.dy);
                store(pack.q_bar, arguments.q_bar);
                store(pack.v_bar, arguments.v_bar);
                store(pack.x_bar, arguments.x_bar);
            });
    }

    template <DynamicsProduct Product, ArrayLayout Layout = ArrayLayout::coordinate_major, class T,
        int Width>
    void run_dynamics_product(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const DynamicsProductArguments<T>& arguments,
        const typename std::common_type<T>::type* external_forces = nullptr,
        const ContactForces<typename std::common_type<T>::type>* contacts = nullptr)
    {
        validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            dynamics_product_pass<Product, true, Layout>(
                model, workspace, q, arguments, external_forces, contacts);
        } else {
            dynamics_product_pass<Product, false, Layout>(
                model, workspace, q, arguments, external_forces, contacts);
        }
    }

} // namespace articulus::simd::detail
