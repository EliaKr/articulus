#pragma once

#include <articulus/algorithm/detail/core/dynamics_products.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/tangent_group.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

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

    template <DynamicsProduct Product, bool HasMimic, class T, int Width>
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
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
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
                attach_contacts(context, contacts, contact_arrays);
                context.frame_blocks = 1;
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

    template <DynamicsProduct Product, class T, int Width>
    void run_dynamics_product(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const DynamicsProductArguments<T>& arguments,
        const typename std::common_type<T>::type* external_forces = nullptr,
        const ContactForces<typename std::common_type<T>::type>* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        validate_workspace(model, workspace);
        articulus::detail::require_buffer(
            q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
#endif
        validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            dynamics_product_pass<Product, true>(
                model, workspace, q, arguments, external_forces, contacts);
        } else {
            dynamics_product_pass<Product, false>(
                model, workspace, q, arguments, external_forces, contacts);
        }
    }

    template <DynamicsProduct Product, bool HasMimic, class T, int Width>
    void dynamics_product_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const DynamicsProductArguments<T>& arguments, int count)
    {
        typename Workspace<T, Width>::JvpStorage* jvp_storage = &workspace.jvp_storage();
        const int nv = model.nv();
        const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
        std::vector<T> df_buf, dh_buf;
        if (arguments.df != nullptr) {
            df_buf.resize(B * 6);
        }
        if (arguments.dh != nullptr) {
            dh_buf.resize(B * 6);
        }
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                const T* pack_v = block.input(arguments.v, nv);
                const T* pack_x = block.input(arguments.x, nv);
                const T* pack_a = block.input(arguments.a, nv);
                T* pack_dq = arguments.dq != nullptr ? block.output(nv) : nullptr;
                T* pack_dv = arguments.dv != nullptr ? block.output(nv) : nullptr;
                T* pack_dx = arguments.dx != nullptr ? block.output(nv) : nullptr;
                T* pack_da = arguments.da != nullptr ? block.output(nv) : nullptr;
                T* pack_y = arguments.y != nullptr ? block.output(nv) : nullptr;
                T* pack_dy = arguments.dy != nullptr ? block.output(nv) : nullptr;
                DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                    nullptr, packed_robot, nullptr, nullptr };
                context.slot = worker;
                block.attach(context);
                context.frame_blocks = 1;
                context.jvp_storage = jvp_storage;
                const auto root = workspace.root_acceleration(packed_robot);
                const int base = packed_robot * Width;
                const int lanes = std::min(Width, static_cast<int>(B) - base);
                for (int j = 0; j < count; ++j) {
                    DynamicsProductArguments<T> pack = arguments;
                    pack.v = pack_v;
                    pack.x = pack_x;
                    pack.a = pack_a;
                    if (pack_dq != nullptr) {
                        block.gather_group(arguments.dq, nv, count, j, pack_dq);
                    }
                    if (pack_dv != nullptr) {
                        block.gather_group(arguments.dv, nv, count, j, pack_dv);
                    }
                    if (pack_dx != nullptr) {
                        block.gather_group(arguments.dx, nv, count, j, pack_dx);
                    }
                    if (pack_da != nullptr) {
                        block.gather_group(arguments.da, nv, count, j, pack_da);
                    }
                    if (arguments.df != nullptr) {
                        for (int lane = 0; lane < lanes; ++lane) {
                            const std::size_t robot = static_cast<std::size_t>(base + lane);
                            const std::size_t src
                                = (robot * static_cast<std::size_t>(count) + j) * 6;
                            for (int c = 0; c < 6; ++c) {
                                df_buf[robot * 6 + c] = arguments.df[src + c];
                            }
                        }
                        pack.df = df_buf.data();
                    }
                    if (arguments.dh != nullptr) {
                        pack.dh = dh_buf.data();
                    }
                    if (pack_y != nullptr) {
                        block.zero(pack_y, nv);
                    }
                    if (pack_dy != nullptr) {
                        block.zero(pack_dy, nv);
                    }
                    pack.dq = pack_dq;
                    pack.dv = pack_dv;
                    pack.dx = pack_dx;
                    pack.da = pack_da;
                    pack.y = pack_y;
                    pack.dy = pack_dy;
                    articulus::detail::algorithm_core::run_dynamics_product<Product>(
                        context, pack, root);
                    if (j == 0 && pack_y != nullptr) {
                        block.store(pack_y, arguments.y, nv);
                    }
                    if (pack_dy != nullptr) {
                        block.scatter_group(pack_dy, arguments.dy, nv, count, j);
                    }
                    if (arguments.dh != nullptr) {
                        for (int lane = 0; lane < lanes; ++lane) {
                            const std::size_t robot = static_cast<std::size_t>(base + lane);
                            const std::size_t dst
                                = (robot * static_cast<std::size_t>(count) + j) * 6;
                            for (int c = 0; c < 6; ++c) {
                                arguments.dh[dst + c] = dh_buf[robot * 6 + c];
                            }
                        }
                    }
                }
            });
    }

    template <DynamicsProduct Product, class T, int Width>
    void run_dynamics_product_jvp_group(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const DynamicsProductArguments<T>& arguments, int count)
    {
        articulus::detail::require_tangent_count(count, "simd::dynamics_product_jvp");
        workspace.invalidate_body_state();
        if (workspace.batch_size() == 0) {
            return;
        }
        if (model.num_mimic_joints() > 0) {
            dynamics_product_jvp_group_pass<Product, true>(model, workspace, q, arguments, count);
        } else {
            dynamics_product_jvp_group_pass<Product, false>(model, workspace, q, arguments, count);
        }
    }

} // namespace articulus::simd::detail
