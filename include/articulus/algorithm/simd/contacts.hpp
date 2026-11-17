#pragma once

// clang-format off
/**
 * @file contacts.hpp
 * @brief Packed CPU SIMD contact Jacobian, @f$J_c^{\mathsf T}\lambda@f$ and contact accelerations; their tangents
 * and cotangents are in `contacts_jvp.hpp` and `contacts_vjp.hpp`.
 *
 * The same quantities and conventions as the scalar `algorithm/contacts.hpp`, for every robot of a batch, with one
 * contact set for the whole batch. Every array is robot-major: coordinate arrays
 * `array[robot * nv + coordinate]`, contact arrays (forces, accelerations)
 * `array[robot * force_dimension + entry]` and each robot's column-major contact Jacobian
 * `Jc[(robot * nv + column) * force_dimension + row]`.
 *
 * @guide{math,Section "Contacts"}
 */
// clang-format on

#include <articulus/algorithm/detail/core/contact_kinematics.hpp>
#include <articulus/algorithm/simd/detail/contacts.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

#include <algorithm>
#include <cstddef>

namespace articulus::simd
{

    namespace detail
    {

        // `job(context, block)` for every pack, with the set attached and the transforms at q.
        template <bool HasMimic, class T, int Width, class Job>
        void contact_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const ContactForces<T>& contacts, Job&& job)
        {
            const ContactSetView<T> arrays = contact_view(&contacts);
            for_each_block_pack<HasMimic>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts(context, &contacts, arrays);
                    job(context, block);
                });
        }

        template <class T, int Width, class Job>
        void contact_run(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const ContactForces<T>& contacts, Job&& job)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                q, static_cast<std::size_t>(workspace.batch_size()) * model.nq(), "q input");
            if (contacts.set == nullptr || contacts.set->num_bodies() != model.num_bodies()) {
                throw std::invalid_argument("ContactSet was built for another model");
            }
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                contact_pass<true>(model, workspace, q, contacts, job);
            } else {
                contact_pass<false>(model, workspace, q, contacts, job);
            }
        }

        template <class T, int Width>
        void contact_jacobian(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, T* Jc)
        {
            std::fill(Jc,
                Jc
                    + static_cast<std::size_t>(set.force_dimension()) * model.nv()
                        * workspace.batch_size(),
                T(0));
            contact_run(
                model, workspace, q, ContactForces<T> { &set }, [&](auto& context, auto&) {
                    articulus::detail::algorithm_core::contact_jacobian(context, Jc);
                });
        }

        template <class T, int Width>
        void contact_jacobian_transpose_matvec(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactForces<T>& contacts, const T* q, T* y)
        {
            const int nv = model.nv();
            contact_run(model, workspace, q, contacts, [&](auto& context, auto& block) {
                T* pack_y = block.output(nv);
                articulus::detail::algorithm_core::contact_jacobian_transpose_matvec(
                    context, pack_y);
                block.store(pack_y, y, nv);
            });
        }

        template <class T, int Width>
        void contact_acceleration(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* a, T* r)
        {
            const int nv = model.nv();
            contact_run(
                model, workspace, q, ContactForces<T> { &set }, [&](auto& context, auto& block) {
                    context.v_input = block.input(v, nv);
                    context.a_input = block.input(a, nv);
                    articulus::detail::algorithm_core::contact_acceleration(context, r);
                });
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::contact_jacobian`, for every robot, in the file's layout. */
    // clang-format on
    template <class T, int Width>
    void contact_jacobian(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, T* Jc)
    {
        detail::contact_jacobian(model, workspace, set, q, Jc);
    }

    // clang-format off
    /** @brief See `articulus::contact_jacobian_transpose_matvec`: @f$y=J_c^{\mathsf T}\lambda@f$ for every robot. */
    // clang-format on
    template <class T, int Width>
    void contact_jacobian_transpose_matvec(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactForces<T>& contacts, const T* q, T* y)
    {
        detail::contact_jacobian_transpose_matvec(
            model, workspace, contacts, q, y);
    }

    // clang-format off
    /** @brief See `articulus::contact_acceleration`: the contact accelerations of every robot. */
    // clang-format on
    template <class T, int Width>
    void contact_acceleration(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* a, T* r)
    {
        detail::contact_acceleration(
            model, workspace, set, q, v, a, r);
    }


} // namespace articulus::simd
