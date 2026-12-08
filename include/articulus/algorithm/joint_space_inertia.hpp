#pragma once

// clang-format off
/**
 * @file joint_space_inertia.hpp
 * @brief A once-per-model check that the joint-space inertia is positive definite.
 *
 * @details
 * A joint whose subtree has no inertia about the joint's motion (a massless link on a moving
 * joint, say) makes the joint-space inertia singular: ABA divides by zero and returns NaN, CRBA a
 * singular matrix. The per-call checks that catch this run only with
 * `ARTICULUS_ENABLE_RUNTIME_VALIDATION`; this check is meant for load time and is always on.
 *
 * It runs ABA's articulated-inertia pass, the cheapest factorization of the joint-space inertia
 * (O(n), one pivot per joint, no dense matrix), at one fixed pseudo-random configuration, and
 * applies ABA's own pivot test. A configuration of measure zero is never sampled, so a model is
 * rejected only when its joint-space inertia is singular everywhere, and the failing pivot names
 * the joint.
 */
// clang-format on

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>

#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace articulus
{
    namespace detail
    {

        // The ABA context with the pivot tests on whatever the build, recording the first joint
        // whose D = S^T I^A S is not clearly positive instead of throwing.
        template <class T, bool HasMimic>
        struct JointInertiaCheckContext : DynamicsContext<T, HasMimic>
        {
            int failed_body { -1 };

            explicit JointInertiaCheckContext(const DynamicsContext<T, HasMimic>& base) :
                DynamicsContext<T, HasMimic>(base), failed_body(-1)
            { }

            bool valid_joint_inertia(int body, T value) const
            {
                return this->checked_joint_inertia(body, value);
            }

            bool factor_joint_matrix(int body, const T* matrix, int dimension, T* factor) const
            {
                return this->checked_factor_joint_matrix(body, matrix, dimension, factor);
            }

            bool cluster_positive(T value) const { return value > T(0); }

            void handle_aba_failure(int body) { failed_body = body; }
        };

        template <bool HasMimic, class T>
        int first_singular_joint(
            const ModelView<T>& model, Workspace<T>& workspace, const T* v, const T* tau, T* a)
        {
            JointInertiaCheckContext<T, HasMimic> context(aba_context<HasMimic>(
                model, workspace, v, tau, static_cast<const SpatialForce<T>*>(nullptr), a));
            run_aba(context, model);
            return context.failed_body;
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Throw when the model's joint-space inertia is singular (see the file comment).
     *
     * Costs one kinematics pass and one ABA. The URDF loader calls it (`UrdfOptions::check_inertia`);
     * call it after building or editing a model in code.
     *
     * @throws std::invalid_argument Naming the body whose joint moves no inertia.
     */
    // clang-format on
    template <class T> void check_joint_space_inertia(const Model<T>& model)
    {
        if (model.nv() == 0) {
            return;
        }
        const ModelView<T> view = model.view();
        Workspace<T> workspace(model);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> zero(static_cast<std::size_t>(model.nv()), T(0));
        std::vector<T> a(static_cast<std::size_t>(model.nv()));
        std::mt19937_64 generator(0);
        random_configuration(view, generator, q.data());
        detail::compute_dynamics_kinematics(view, q.data(), workspace);
        detail::compute_velocities(view, workspace, zero.data());
        const int body = view.nmimic > 0 ? detail::first_singular_joint<true>(
                                               view, workspace, zero.data(), zero.data(), a.data())
                                         : detail::first_singular_joint<false>(
                                               view, workspace, zero.data(), zero.data(), a.data());
        if (body >= 0) {
            throw std::invalid_argument("The joint-space inertia is singular: the joint of body '"
                + model.body_name(body)
                + "' moves no inertia (a massless link or subtree on a moving joint)");
        }
    }

} // namespace articulus
