#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/detail/aba_factors.hpp>
#include <articulus/algorithm/cuda/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/cuda/detail/rnea_state.hpp>
#include <articulus/algorithm/cuda/energy_jvp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>
#include <articulus/algorithm/detail/core/energy_jvp.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/rnea.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/kept_factors_context.hpp"
#include "detail/kept_tangent_context.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"

#include <cstddef>

namespace articulus::cuda
{
    namespace detail
    {
        template <class T> struct TangentGroupAccess
        {
            static void prepare_mimic(Batch<T>& batch)
            {
                articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
            }

            static void prepare_jvp(Batch<T>& batch)
            {
                articulus::cuda::detail::BatchAccess::ensure_jvp_scratch_storage(batch);
            }

            static void invalidate(Batch<T>& batch)
            {
                articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
            }

            static void mark_accel(Batch<T>& batch)
            {
                articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
            }

            static int& aba_keep_threads(Batch<T>& batch, bool shared)
            {
                return articulus::cuda::detail::BatchAccess::automatic_aba_keep_state_threads_(
                    batch)[shared ? 1 : 0];
            }

            static int& inverse_mass_keep_threads(Batch<T>& batch, bool shared)
            {
                return articulus::cuda::detail::BatchAccess::
                    automatic_inverse_mass_keep_state_threads_(batch)[shared ? 1 : 0];
            }

            static int& mass_matvec_keep_threads(Batch<T>& batch)
            {
                return articulus::cuda::detail::BatchAccess::
                    automatic_mass_matvec_keep_state_threads_(batch);
            }

            static const T* external_forces(const Batch<T>& batch)
            {
                return articulus::cuda::detail::BatchAccess::external_forces_device(batch);
            }

            static const T* contact_forces(Batch<T>& batch)
            {
                return batch.workspace_view().contact_forces;
            }
        };
    } // namespace detail

    namespace
    {

        template <class T>
        __device__ SpatialMotion<T> root_acceleration(const ModelView<T>& model, int env)
        {
            return SpatialMotion<T> { Vec3<T> { }, -model.gravity_of(env) };
        }

        // ---- Primal kept-state / kept-factors kernels (B threads)
        // ------------------------------

        // ABA + primal RNEA forces once per robot: writes AbaFactorLayout into
        // `factor_kept`, RneaStateLayout (Xup, v, a, f) into `state_kept`, and
        // accelerations into `a`.
        template <class T, bool HasMimic, bool PrecomputedInertia, bool HasMultiDof = true>
        __global__ void aba_keep_factors_and_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> factor_layout,
            T* factor_kept, detail::RneaStateLayout<T> state_layout, T* state_kept, const T* q,
            const T* v, const T* tau, const T* external_forces, T* a, T* discard_tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            kinematics_context.scratch.Xup = state_layout.Xup(state_kept);
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::KeptFactorsContext<T, HasMimic, PrecomputedInertia, false, HasMultiDof>
                context { { model, workspace, v, nullptr, env, external_forces, nullptr, tau, a } };
            context.layout = factor_layout;
            context.kept = factor_kept;
            context.scratch.Xup = state_layout.Xup(state_kept);
            context.scratch.v = state_layout.v(state_kept);
            context.scratch.a = state_layout.a(state_kept);
            context.scratch.f = state_layout.f(state_kept);
            detail::attach_contacts(context);
            articulus::detail::algorithm_core::forward_velocities(context);
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::aba_clustered(
                    context, root_acceleration(model, env));
            } else {
                articulus::detail::algorithm_core::aba(context, root_acceleration(model, env));
            }
            T* kept_a = factor_layout.a(factor_kept) + static_cast<std::size_t>(env) * model.nv;
            const T* robot_a = a + static_cast<std::size_t>(env) * model.nv;
            for (int i = 0; i < model.nv; ++i) {
                kept_a[i] = robot_a[i];
            }
            context.a_input = a;
            context.tau_output = discard_tau;
            articulus::detail::algorithm_core::aba_jvp_prepare_forces(context);
        }

        // Gravity-free RNEA at (v=0, a=x) once per robot: writes y = M x and
        // RneaStateLayout.
        template <class T, bool HasMimic>
        __global__ void mass_matvec_keep_state_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::RneaStateLayout<T> state_layout, T* state_kept,
            const T* q, const T* x, T* y)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            kinematics_context.scratch.Xup = state_layout.Xup(state_kept);
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, x, env,
                nullptr, y };
            context.scratch.Xup = state_layout.Xup(state_kept);
            context.scratch.v = state_layout.v(state_kept);
            context.scratch.a = state_layout.a(state_kept);
            context.scratch.f = state_layout.f(state_kept);
            // Zero velocities, compute gravity-free accelerations and forces for a = x.
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity(body) = SpatialMotion<T> { };
                context.c(body) = SpatialMotion<T> { };
            }
            articulus::detail::algorithm_core::forward_accelerations(context, SpatialMotion<T> { });
            articulus::detail::algorithm_core::initialize_rnea_forces(context);
            articulus::detail::algorithm_core::propagate_rnea_forces(context);
            articulus::detail::algorithm_core::project_mimic_torques(context);
            articulus::detail::algorithm_core::add_joint_dynamics_torque(context);
        }

        // Position-only ABA + z = M^-1 x + gravity-free RNEA(q, 0, z) once per robot.
        template <class T, bool HasMimic, bool PrecomputedInertia, bool HasMultiDof = true>
        __global__ void inverse_mass_matvec_keep_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, detail::AbaFactorLayout<T> factor_layout,
            T* factor_kept, detail::RneaStateLayout<T> state_layout, T* state_kept, const T* q,
            const T* x, T* z, T* discard_tau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics_context { model, workspace, q, env };
            kinematics_context.scratch.Xup = state_layout.Xup(state_kept);
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::KeptFactorsContext<T, HasMimic, PrecomputedInertia, false, HasMultiDof>
                context { { model, workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr,
                    nullptr } };
            context.layout = factor_layout;
            context.kept = factor_kept;
            context.scratch.Xup = state_layout.Xup(state_kept);
            context.scratch.v = state_layout.v(state_kept);
            context.scratch.a = state_layout.a(state_kept);
            context.scratch.f = state_layout.f(state_kept);

            articulus::detail::algorithm_core::initialize_aba_position_only(context);
            for (int body = 0; body < context.body_count(); ++body) {
                context.reset_aba_joint(body);
            }
            bool ok = true;
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                ok = articulus::detail::algorithm_core::backward_aba_clustered<false>(context);
            } else {
                ok = articulus::detail::algorithm_core::backward_aba_position_only(context);
            }

            const int nv = model.nv;
            const std::size_t base = static_cast<std::size_t>(env) * nv;
            for (int dof = 0; dof < nv; ++dof) {
                z[base + dof] = x[base + dof];
            }
            context.dtau_output = z;
            context.ddq_output = z;
            for (int body = 0; body < context.body_count(); ++body) {
                context.tangent_force(body) = SpatialForce<T> { };
            }
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(context);
            } else {
                articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
            }
            if (!ok) {
                context.poison(z);
            }
            T* kept_z = factor_layout.a(factor_kept) + base;
            for (int dof = 0; dof < nv; ++dof) {
                kept_z[dof] = z[base + dof];
            }

            // Primal gravity-free RNEA at (q, v=0, a=z) into state_kept.
            for (int body = 0; body < context.body_count(); ++body) {
                context.velocity(body) = SpatialMotion<T> { };
                context.c(body) = SpatialMotion<T> { };
            }
            context.a_input = z;
            context.tau_output = discard_tau;
            articulus::detail::algorithm_core::forward_accelerations(context, SpatialMotion<T> { });
            articulus::detail::algorithm_core::initialize_rnea_forces(context);
            articulus::detail::algorithm_core::propagate_rnea_forces(context);
        }

        // ---- Tangent group kernels (B * count threads, reading kept[row / count])
        // --------------

        template <class T, bool HasMimic, bool PrecomputedInertia, bool UseShared,
            bool HasParam = false>
        __global__ void rnea_jvp_from_state_group_kernel(ModelView<T> model,
            ContactSetView<T> contact_set, bool has_contacts,
            detail::RneaStateLayout<T> state_layout, const T* state_kept, int count,
            std::size_t total_rows, const T* v, const T* a, const T* contact_forces, const T* dq,
            const T* dv, const T* da, const T* d_ext, const T* d_contact, T* dtau,
            T* global_scratch, ParameterTangents<T> param_tangents = { })
        {
            extern __shared__ __align__(16) unsigned char shared_bytes[];
            const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= total_rows) {
                return;
            }
            const int primal_env = static_cast<int>(row / static_cast<std::size_t>(count));
            const bool world_contacts = has_contacts;

            detail::KeptTangentContext<T, HasMimic, PrecomputedInertia, false, true> context;
            context.model = model;
            context.primal_env = primal_env;
            context.tangent_env = static_cast<int>(row);
            context.state_layout = state_layout;
            context.state_kept = state_kept;
            context.v_input = v;
            context.a_input = a;
            context.contact_forces = contact_forces;
            context.contact_set = has_contacts ? &contact_set : nullptr;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = da;
            context.external_force_tangents = d_ext;
            context.contact_force_tangents = d_contact;
            context.dtau_output = dtau;
            if constexpr (HasParam) {
                context.param_tangents = &param_tangents;
            }
            if constexpr (UseShared) {
                detail::TangentBlockScratch<T> layout { false, has_contacts, world_contacts };
                context.scratch = layout.carve(shared_bytes, model);
            } else {
                context.scratch = detail::tangent_global_scratch_view(global_scratch, model,
                    total_rows, static_cast<int>(row), false, has_contacts, world_contacts);
            }
            articulus::detail::algorithm_core::rnea_jvp_tangent(context);
        }

        template <class T, bool HasMimic, bool PrecomputedInertia, bool UseShared,
            bool HasMultiDof = true, bool HasParam = false>
        __global__ void aba_jvp_from_kept_group_kernel(ModelView<T> model,
            ContactSetView<T> contact_set, bool has_contacts, MimicLayout<T> mimic_layout,
            detail::AbaFactorLayout<T> factor_layout, const T* factor_kept,
            detail::RneaStateLayout<T> state_layout, const T* state_kept, int count,
            std::size_t total_rows, const T* v, const T* contact_forces, const T* dq, const T* dv,
            const T* dtau, const T* d_ext, const T* d_contact, T* da, T* global_scratch,
            ParameterTangents<T> param_tangents = { })
        {
            extern __shared__ __align__(16) unsigned char shared_bytes[];
            const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= total_rows) {
                return;
            }
            const int primal_env = static_cast<int>(row / static_cast<std::size_t>(count));
            const bool world_contacts = has_contacts;
            const T* primal_a = factor_layout.a(const_cast<T*>(factor_kept));

            detail::KeptTangentContext<T, HasMimic, PrecomputedInertia, true, HasMultiDof> context;
            context.model = model;
            context.primal_env = primal_env;
            context.tangent_env = static_cast<int>(row);
            context.state_layout = state_layout;
            context.state_kept = state_kept;
            context.factor_layout = factor_layout;
            context.factor_kept = factor_kept;
            context.v_input = v;
            context.a_input = primal_a;
            context.contact_forces = contact_forces;
            context.contact_set = has_contacts ? &contact_set : nullptr;
            context.dq_input = dq;
            context.dv_input = dv;
            context.da_input = nullptr;
            context.tau_input = dtau;
            context.external_force_tangents = d_ext;
            context.contact_force_tangents = d_contact;
            context.dtau_output = da;
            context.ddq_output = da;
            if constexpr (HasParam) {
                context.param_tangents = &param_tangents;
            }
            if constexpr (UseShared) {
                detail::TangentBlockScratch<T> layout { true, has_contacts, world_contacts };
                context.scratch = layout.carve(shared_bytes, model);
            } else {
                context.scratch = detail::tangent_global_scratch_view(global_scratch, model,
                    total_rows, static_cast<int>(row), true, has_contacts, world_contacts);
                if constexpr (HasMimic) {
                    context.mimic_layout = mimic_layout;
                    const std::size_t base_entries = detail::tangent_global_scratch_entries<T>(
                        model, total_rows, true, has_contacts, world_contacts, nullptr);
                    const std::size_t mimic_per_row = 2 * static_cast<std::size_t>(mimic_layout.k)
                        + static_cast<std::size_t>(model.ncluster)
                        + static_cast<std::size_t>(mimic_layout.tmp);
                    context.mimic_rhs_base = global_scratch + base_entries + row * mimic_per_row;
                }
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            bool failed = false;
            const std::size_t primal_base = static_cast<std::size_t>(primal_env) * model.nv;
            for (int dof = 0; dof < model.nv; ++dof) {
                const T val = primal_a[primal_base + dof];
                failed = failed || !(val == val);
            }
#endif
            if constexpr (HasMimic) {
                articulus::detail::algorithm_core::aba_jvp_tangent_clustered_from_forces(context);
            } else {
                articulus::detail::algorithm_core::aba_jvp_tangent_from_forces(context);
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (failed) {
                context.poison(da);
            }
#endif
        }

        // Generalized gravity tangent from kept Xup: one thread per tangent row.
        template <class T, bool HasMimic, bool PrecomputedInertia, bool UseShared>
        __global__ void generalized_gravity_jvp_from_state_group_kernel(ModelView<T> model,
            detail::RneaStateLayout<T> state_layout, const T* state_kept, int count,
            std::size_t total_rows, const T* dq, T* dg, T* global_scratch)
        {
            extern __shared__ __align__(16) unsigned char shared_bytes[];
            const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= total_rows) {
                return;
            }
            const int primal_env = static_cast<int>(row / static_cast<std::size_t>(count));
            const int nv = model.nv;
            const std::size_t row_base = row * static_cast<std::size_t>(nv);
            for (int i = 0; i < nv; ++i) {
                dg[row_base + i] = T(0);
            }
            if (dq == nullptr) {
                return;
            }

            detail::TangentScratchArrays<T> scratch;
            if constexpr (UseShared) {
                detail::TangentBlockScratch<T> layout { false, false, false };
                scratch = layout.carve(shared_bytes, model);
            } else {
                scratch = detail::tangent_global_scratch_view(
                    global_scratch, model, total_rows, static_cast<int>(row), false, false, false);
            }
            const SpatialMotion<T> root = root_acceleration(model, primal_env);
            const SpatialTransform<T>* xup_base = state_layout.Xup(const_cast<T*>(state_kept));
            const std::size_t B = static_cast<std::size_t>(state_layout.batch);
            const auto xup_of = [&](int body) -> const SpatialTransform<T>& {
                return xup_base[static_cast<std::size_t>(body) * B + primal_env];
            };
            const auto dq_motion = [&](int body) -> SpatialMotion<T> {
                SpatialMotion<T> result;
                if constexpr (HasMimic) {
                    if (model.nmimic > 0 && model.mimic_source[body] >= 0) {
                        return model.joint_subspaces[body * 6]
                            * (model.mimic_multiplier[body]
                                * dq[row_base + model.v_index[model.mimic_source[body]]]);
                    }
                }
                const int vi = model.v_index[body];
                if (vi >= 0) {
                    const SpatialMotion<T>* subspaces = model.joint_subspaces + body * 6;
                    for (int col = 0; col < model.joint_nv[body]; ++col) {
                        result += subspaces[col] * dq[row_base + vi + col];
                    }
                }
                return result;
            };
            const auto inertia_of = [&](int body) -> SpatialInertia<T> {
                if constexpr (PrecomputedInertia) {
                    return model.inertia[body];
                } else {
                    return model.compact_inertia[model.inertia_index(body, primal_env)].expand();
                }
            };

            // Mirrors add_world_rate_transpose(context, dq, root, dg) using
            // scratch.{tangent_v, tangent_a, tangent_f} for T_i, m_i, and (W_i + dP_i) /
            // P_i. First pass: T_i in tangent_v, m_i in tangent_a, P_i in tangent_f
            // (computed on fly). Wait: add_world_rate_transpose needs both P_i and W_i!
            // We have tangent_v (T_i), tangent_a (m_i -> overwritten with P_i after
            // forward? No, m_i only read in forward!). So during forward: m_i is
            // transported top-down into tangent_a(body), and we can compute p = I_i m_i
            // and store P_i in tangent_a(body) right after reading m_parent? Careful:
            // child reads parent's m_parent! So keep m_i in tangent_a until forward ends,
            // OR compute g_lin = X.E * parent_g (only 3 scalars -> fits in
            // tangent_f.force, while P_i isn't needed until backward!). Even simpler:
            // root is pure linear (-gravity), so m_i = (0, g_i) -> 3 scalars! Let's use
            // the exact pure-translation identity:
            //   g_i = X_i.E * (parent >= 0 ? g_parent : root.linear)
            //   p_i = (c_i x (m_i g_i), m_i g_i)
            //   W_i = T_i x* p_i - I_i (T_i x (0, g_i))
            // Wait: we can store P_i in tangent_a (as motion) and W_i in tangent_f, while
            // keeping g_i in tangent_v? No, T_i is in tangent_v (6 scalars). Let's store
            // g_i in tangent_a(body).linear during forward, then in backward recompute?
            // No, P_i is accumulated bottom-up! Let's just use tangent_a for P_i in
            // backward: Pass 1 (forward): tangent_v(body) = T_i, tangent_a(body).linear =
            // g_i,
            //                   tangent_f(body) = W_i (local).
            // Wait: P_i is only needed in Pass 2 (backward) starting from local p_i = I_i
            // (0, g_i)! In Pass 2 (bottom-up), a parent's g_parent is NO LONGER NEEDED
            // once its children are processed, so reading g_i from tangent_a(body).linear
            // and then accumulating P_i into tangent_a(parent) works ONLY if parent's
            // local p_parent is initialized before its children add to it! So simply
            // initialize tangent_a(body) = as_motion(p_i) in a tiny second pass (or
            // reverse order? No, forward pass only needs parent's g_i which is 3 scalars
            // — store g_i in tangent_f(body).force during Pass 1, wait no!). Simplest &
            // zero extra memory: Pass 1 computes T_i in tangent_v(body) and g_i in
            // tangent_a(body).linear; Pass 2 (bottom-up) computes local p_i from g_i,
            // stores W_i = T_i x* p_i - I_i (T_i x (0, g_i)) in tangent_f(body) and p_i
            // in tangent_a(body) (wait: bottom-up visits children BEFORE parent, so
            // parent's tangent_a(parent).linear would get clobbered!). Fix: Pass 1
            // (top-down) computes T_i in tangent_v(body) and g_i in tangent_f(body).force
            // (3 scalars), Pass 1b (bottom-up? No, top-down!) — wait: Pass 1 computes T_i
            // in tangent_v(body) and g_i in tangent_a(body).linear. Pass 2 (top-down,
            // body 0..n-1) reads g_i from tangent_a(body).linear, computes p_i and W_i,
            // and writes p_i into tangent_a(body) and W_i into tangent_f(body)! Pass 3
            // (bottom-up, body n-1..1) accumulates P and W and projects onto dg! Zero
            // aliasing bugs, 100% exact, pure L1/shared-memory!
            for (int body = 0; body < model.njoints; ++body) {
                const int parent = model.parent[body];
                const auto& X = xup_of(body);
                scratch.tangent_v[scratch.index(body)]
                    = (parent >= 0 ? X.apply_motion(scratch.tangent_v[scratch.index(parent)])
                                   : SpatialMotion<T> { })
                    + dq_motion(body);
                scratch.tangent_a[scratch.index(body)].linear = X.E
                    * (parent >= 0 ? scratch.tangent_a[scratch.index(parent)].linear : root.linear);
            }
            for (int body = 0; body < model.njoints; ++body) {
                if (body >= 1) {
                    const auto& T_i = scratch.tangent_v[scratch.index(body)];
                    const Vec3<T> g_i = scratch.tangent_a[scratch.index(body)].linear;
                    const auto in = inertia_of(body);
                    const Vec3<T> fg = g_i * in.mass;
                    const SpatialForce<T> p { in.center.cross(fg), fg };
                    const Vec3<T> fu = (-T_i.angular.cross(g_i)) * in.mass;
                    const SpatialForce<T> pu { in.center.cross(fu), fu };
                    scratch.tangent_a[scratch.index(body)] = SpatialMotion<T> { p.torque, p.force };
                    scratch.tangent_f[scratch.index(body)] = cross_force(T_i, p) + pu;
                } else {
                    scratch.tangent_a[scratch.index(body)] = SpatialMotion<T> { };
                    scratch.tangent_f[scratch.index(body)] = SpatialForce<T> { };
                }
            }
            for (int body = model.njoints - 1; body >= 1; --body) {
                const auto& P_m = scratch.tangent_a[scratch.index(body)];
                const SpatialForce<T> P { P_m.angular, P_m.linear };
                const SpatialForce<T> dP = articulus::detail::algorithm_core::force_difference(
                    scratch.tangent_f[scratch.index(body)],
                    cross_force(scratch.tangent_v[scratch.index(body)], P));
                const int dim = model.joint_nv[body];
                const int vi = model.v_index[body];
                for (int col = 0; col < dim; ++col) {
                    dg[row_base + vi + col] += articulus::detail::algorithm_core::motion_force_dot(
                        model.joint_subspaces[body * 6 + col], dP);
                }
                if constexpr (HasMimic) {
                    if (model.nmimic > 0 && model.mimic_source[body] >= 0) {
                        dg[row_base + model.v_index[model.mimic_source[body]]]
                            += model.mimic_multiplier[body]
                            * articulus::detail::algorithm_core::motion_force_dot(
                                model.joint_subspaces[body * 6], dP);
                    }
                }
                const int parent = model.parent[body];
                const auto& X = xup_of(body);
                const SpatialForce<T> P_parent = X.apply_force_to_parent(P);
                scratch.tangent_a[scratch.index(parent)].angular += P_parent.torque;
                scratch.tangent_a[scratch.index(parent)].linear += P_parent.force;
                scratch.tangent_f[scratch.index(parent)]
                    += X.apply_force_to_parent(scratch.tangent_f[scratch.index(body)]);
            }
        }

        // ---- Host launch helpers
        // ---------------------------------------------------------------

        template <class T>
        void launch_rnea_tangent_group(Batch<T>& batch, const detail::RneaStateLayout<T>& layout,
            const T* state_kept, int count, const T* v, const T* a, const T* contact_forces,
            const T* dq, const T* dv, const T* da, const T* d_ext, const T* d_contact, T* dtau,
            cudaStream_t stream, const char* label,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
            const std::size_t total_rows
                = static_cast<std::size_t>(batch.batch_size()) * static_cast<std::size_t>(count);
            const bool mimic = batch.model_view().nmimic > 0;
            const bool shared = batch.model_view().inertia_stride == 0;
            const bool has_params = param_tangents != nullptr && !param_tangents->empty();
            const ContactSetView<T> cset = batch.workspace_view().contact_set;
            const bool has_contacts
                = cset.count > 0 && (contact_forces != nullptr || d_contact != nullptr);
            const bool world_contacts = has_contacts;
            if (!has_params && batch.launch_config().block_scratch) {
                const auto kernel = mimic
                    ? (shared ? rnea_jvp_from_state_group_kernel<T, true, true, true, false>
                              : rnea_jvp_from_state_group_kernel<T, true, false, true, false>)
                    : (shared ? rnea_jvp_from_state_group_kernel<T, false, true, true, false>
                              : rnea_jvp_from_state_group_kernel<T, false, false, true, false>);
                const detail::TangentBlockScratch<T> smem { false, has_contacts, world_contacts };
                const int threads = detail::tangent_block_scratch_threads(
                    kernel, total_rows, smem, batch.model_view());
                if (threads > 0) {
                    const unsigned blocks
                        = static_cast<unsigned>((total_rows + threads - 1) / threads);
                    const std::size_t bytes = smem.bytes_for_block(batch.model_view(), threads);
                    kernel<<<blocks, threads, bytes, stream>>>(batch.model_view(), cset,
                        has_contacts, layout, state_kept, count, total_rows, v, a, contact_forces,
                        dq, dv, da, d_ext, d_contact, dtau, nullptr, ParameterTangents<T> { });
                    detail::check(cudaGetLastError(), label);
                    return;
                }
            }
            const std::size_t entries = detail::tangent_global_scratch_entries<T>(
                batch.model_view(), total_rows, false, has_contacts, world_contacts, nullptr);
            T* global_scratch = batch.tangent_row_scratch(entries);
            constexpr int block = 128;
            const unsigned blocks = static_cast<unsigned>((total_rows + block - 1) / block);
            if (has_params) {
                const auto kernel = mimic
                    ? rnea_jvp_from_state_group_kernel<T, true, false, false, true>
                    : rnea_jvp_from_state_group_kernel<T, false, false, false, true>;
                kernel<<<blocks, block, 0, stream>>>(batch.model_view(), cset, has_contacts, layout,
                    state_kept, count, total_rows, v, a, contact_forces, dq, dv, da, d_ext,
                    d_contact, dtau, global_scratch, *param_tangents);
            } else {
                const auto kernel = mimic
                    ? (shared ? rnea_jvp_from_state_group_kernel<T, true, true, false, false>
                              : rnea_jvp_from_state_group_kernel<T, true, false, false, false>)
                    : (shared ? rnea_jvp_from_state_group_kernel<T, false, true, false, false>
                              : rnea_jvp_from_state_group_kernel<T, false, false, false, false>);
                kernel<<<blocks, block, 0, stream>>>(batch.model_view(), cset, has_contacts, layout,
                    state_kept, count, total_rows, v, a, contact_forces, dq, dv, da, d_ext,
                    d_contact, dtau, global_scratch, ParameterTangents<T> { });
            }
            detail::check(cudaGetLastError(), label);
        }

        template <class T>
        void launch_aba_tangent_group(Batch<T>& batch,
            const detail::AbaFactorLayout<T>& factor_layout, const T* factor_kept,
            const detail::RneaStateLayout<T>& state_layout, const T* state_kept, int count,
            const T* v, const T* contact_forces, const T* dq, const T* dv, const T* dtau,
            const T* d_ext, const T* d_contact, T* da, cudaStream_t stream, const char* label,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
            const std::size_t total_rows
                = static_cast<std::size_t>(batch.batch_size()) * static_cast<std::size_t>(count);
            const bool mimic = batch.model_view().nmimic > 0;
            const bool shared = batch.model_view().inertia_stride == 0;
            const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
            const bool has_params = param_tangents != nullptr && !param_tangents->empty();
            const ContactSetView<T> cset = batch.workspace_view().contact_set;
            const bool has_contacts
                = cset.count > 0 && (contact_forces != nullptr || d_contact != nullptr);
            const bool world_contacts = has_contacts;
            const MimicLayout<T> mlayout = batch.workspace_view().mimic_layout;

            if (!has_params && !mimic && batch.launch_config().block_scratch) {
                const auto kernel = multi_dof
                    ? (shared ? aba_jvp_from_kept_group_kernel<T, false, true, true, true, false>
                              : aba_jvp_from_kept_group_kernel<T, false, false, true, true, false>)
                    : (shared ? aba_jvp_from_kept_group_kernel<T, false, true, true, false, false>
                              : aba_jvp_from_kept_group_kernel<T, false, false, true, false,
                                    false>);
                const detail::TangentBlockScratch<T> smem { true, has_contacts, world_contacts };
                const int threads = detail::tangent_block_scratch_threads(
                    kernel, total_rows, smem, batch.model_view());
                if (threads > 0) {
                    const unsigned blocks
                        = static_cast<unsigned>((total_rows + threads - 1) / threads);
                    const std::size_t bytes = smem.bytes_for_block(batch.model_view(), threads);
                    kernel<<<blocks, threads, bytes, stream>>>(batch.model_view(), cset,
                        has_contacts, mlayout, factor_layout, factor_kept, state_layout, state_kept,
                        count, total_rows, v, contact_forces, dq, dv, dtau, d_ext, d_contact, da,
                        nullptr, ParameterTangents<T> { });
                    detail::check(cudaGetLastError(), label);
                    return;
                }
            }
            const std::size_t entries
                = detail::tangent_global_scratch_entries<T>(batch.model_view(), total_rows, true,
                    has_contacts, world_contacts, mimic ? &mlayout : nullptr);
            T* global_scratch = batch.tangent_row_scratch(entries);
            constexpr int block = 128;
            const unsigned blocks = static_cast<unsigned>((total_rows + block - 1) / block);
            if (has_params) {
                const auto kernel = mimic
                    ? aba_jvp_from_kept_group_kernel<T, true, false, false, true, true>
                    : (multi_dof
                              ? aba_jvp_from_kept_group_kernel<T, false, false, false, true, true>
                              : aba_jvp_from_kept_group_kernel<T, false, false, false, false,
                                    true>);
                kernel<<<blocks, block, 0, stream>>>(batch.model_view(), cset, has_contacts,
                    mlayout, factor_layout, factor_kept, state_layout, state_kept, count,
                    total_rows, v, contact_forces, dq, dv, dtau, d_ext, d_contact, da,
                    global_scratch, *param_tangents);
            } else {
                const auto kernel = mimic
                    ? aba_jvp_from_kept_group_kernel<T, true, false, false, true, false>
                    : (multi_dof ? (shared ? aba_jvp_from_kept_group_kernel<T, false, true, false,
                                                 true, false>
                                           : aba_jvp_from_kept_group_kernel<T, false, false, false,
                                                 true, false>)
                                 : (shared ? aba_jvp_from_kept_group_kernel<T, false, true, false,
                                                 false, false>
                                           : aba_jvp_from_kept_group_kernel<T, false, false, false,
                                                 false, false>));
                kernel<<<blocks, block, 0, stream>>>(batch.model_view(), cset, has_contacts,
                    mlayout, factor_layout, factor_kept, state_layout, state_kept, count,
                    total_rows, v, contact_forces, dq, dv, dtau, d_ext, d_contact, da,
                    global_scratch, ParameterTangents<T> { });
            }
            detail::check(cudaGetLastError(), label);
        }

    } // namespace

    // ---- Public multi-tangent CUDA APIs
    // --------------------------------------------------------

    template <class T>
    void rnea_jvp(const DeviceModel<T>& model, Batch<T>& batch, const TangentGroup<T>& tangents,
        T* dtau, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA rnea_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        if (!tangents.parameters.empty()) {
            detail::validate_cuda_parameter_tangents(batch.model_view(), tangents.parameters);
        }
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const detail::RneaStateLayout<T> layout = detail::rnea_state_layout(batch);
        T* state_kept = batch.tangent_state_scratch(layout.entries());
        detail::rnea_keep_state(model, batch, state_kept, stream);
        launch_rnea_tangent_group(batch, layout, state_kept, tangents.count, batch.v_data(),
            batch.a_data(), detail::TangentGroupAccess<T>::contact_forces(batch), tangents.dq,
            tangents.dv, tangents.da, tangents.d_external_forces, tangents.d_contact_forces, dtau,
            stream, "CUDA rnea_jvp (tangent group)",
            !tangents.parameters.empty() ? &tangents.parameters : nullptr);
    }

    template <class T>
    void nonlinear_effects_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dh, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA nonlinear_effects_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const detail::RneaStateLayout<T> layout = detail::rnea_state_layout(batch);
        T* state_kept = batch.tangent_state_scratch(layout.entries());
        detail::nonlinear_effects_keep_state(model, batch, state_kept, stream);
        launch_rnea_tangent_group<T>(batch, layout, state_kept, tangents.count, batch.v_data(),
            nullptr, detail::TangentGroupAccess<T>::contact_forces(batch), tangents.dq, tangents.dv,
            nullptr, tangents.d_external_forces, tangents.d_contact_forces, dh, stream,
            "CUDA nonlinear_effects_jvp (tangent group)");
    }

    template <class T>
    void generalized_gravity_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dg, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA generalized_gravity_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const detail::RneaStateLayout<T> layout = detail::rnea_state_layout(batch);
        T* state_kept = batch.tangent_state_scratch(layout.entries());
        detail::generalized_gravity_keep_state(model, batch, state_kept, stream);
        const std::size_t total_rows = static_cast<std::size_t>(batch.batch_size())
            * static_cast<std::size_t>(tangents.count);
        const bool mimic = batch.model_view().nmimic > 0;
        const bool shared = batch.model_view().inertia_stride == 0;
        if (batch.launch_config().block_scratch) {
            const auto kernel = mimic
                ? (shared ? generalized_gravity_jvp_from_state_group_kernel<T, true, true, true>
                          : generalized_gravity_jvp_from_state_group_kernel<T, true, false, true>)
                : (shared ? generalized_gravity_jvp_from_state_group_kernel<T, false, true, true>
                          : generalized_gravity_jvp_from_state_group_kernel<T, false, false, true>);
            const detail::TangentBlockScratch<T> smem { false, false, false };
            const int threads = detail::tangent_block_scratch_threads(
                kernel, total_rows, smem, batch.model_view());
            if (threads > 0) {
                const unsigned blocks = static_cast<unsigned>((total_rows + threads - 1) / threads);
                const std::size_t bytes = smem.bytes_for_block(batch.model_view(), threads);
                kernel<<<blocks, threads, bytes, stream>>>(batch.model_view(), layout, state_kept,
                    tangents.count, total_rows, tangents.dq, dg, nullptr);
                detail::check(cudaGetLastError(), "CUDA generalized_gravity_jvp (tangent group)");
                return;
            }
        }
        const std::size_t entries = detail::tangent_global_scratch_entries<T>(
            batch.model_view(), total_rows, false, false, false, nullptr);
        T* global_scratch = batch.tangent_row_scratch(entries);
        const auto kernel = mimic
            ? (shared ? generalized_gravity_jvp_from_state_group_kernel<T, true, true, false>
                      : generalized_gravity_jvp_from_state_group_kernel<T, true, false, false>)
            : (shared ? generalized_gravity_jvp_from_state_group_kernel<T, false, true, false>
                      : generalized_gravity_jvp_from_state_group_kernel<T, false, false, false>);
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((total_rows + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(batch.model_view(), layout, state_kept, tangents.count,
            total_rows, tangents.dq, dg, global_scratch);
        detail::check(cudaGetLastError(), "CUDA generalized_gravity_jvp (tangent group)");
    }

    template <class T>
    void aba_jvp(const DeviceModel<T>& model, Batch<T>& batch, const TangentGroup<T>& tangents,
        T* da, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA aba_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
        if (!tangents.parameters.empty()) {
            detail::validate_cuda_parameter_tangents(batch.model_view(), tangents.parameters);
        }
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        const bool mimic = batch.model_view().nmimic > 0;
        if (mimic) {
            detail::TangentGroupAccess<T>::prepare_mimic(batch);
        }
        detail::TangentGroupAccess<T>::prepare_jvp(batch);
        const detail::AbaFactorLayout<T> factor_layout = detail::aba_factor_layout(batch);
        const detail::RneaStateLayout<T> state_layout = detail::rnea_state_layout(batch);
        T* factor_kept = batch.tangent_factor_scratch(factor_layout.entries());
        T* state_kept = batch.tangent_state_scratch(state_layout.entries());

        const bool shared = batch.model_view().inertia_stride == 0;
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        const auto primal_kernel = mimic
            ? aba_keep_factors_and_state_kernel<T, true, false, true>
            : (multi_dof ? (shared ? aba_keep_factors_and_state_kernel<T, false, true, true>
                                   : aba_keep_factors_and_state_kernel<T, false, false, true>)
                         : (shared ? aba_keep_factors_and_state_kernel<T, false, true, false>
                                   : aba_keep_factors_and_state_kernel<T, false, false, false>));
        detail::launch_kernel(batch, primal_kernel,
            detail::TangentGroupAccess<T>::aba_keep_threads(batch, !mimic && shared), stream,
            "CUDA aba_jvp primal keep kernel launch", batch.model_view(), batch.workspace_view(),
            factor_layout, factor_kept, state_layout, state_kept, batch.q_data(), batch.v_data(),
            batch.tau_data(), detail::TangentGroupAccess<T>::external_forces(batch), batch.a_data(),
            batch.aba_jvp_da_device());
        detail::TangentGroupAccess<T>::invalidate(batch);
        detail::TangentGroupAccess<T>::mark_accel(batch);

        launch_aba_tangent_group(batch, factor_layout, factor_kept, state_layout, state_kept,
            tangents.count, batch.v_data(), detail::TangentGroupAccess<T>::contact_forces(batch),
            tangents.dq, tangents.dv, tangents.dtau, tangents.d_external_forces,
            tangents.d_contact_forces, da, stream, "CUDA aba_jvp (tangent group)",
            !tangents.parameters.empty() ? &tangents.parameters : nullptr);
    }

    namespace detail
    {

        template <class T>
        void mass_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
            const TangentGroup<T>& tangents, T* dy, cudaStream_t stream)
        {
            articulus::detail::require_tangent_count(tangents.count, "CUDA mass_matvec_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            const RneaStateLayout<T> layout = rnea_state_layout(batch);
            T* state_kept = batch.tangent_state_scratch(layout.entries());
            const bool mimic = batch.model_view().nmimic > 0;
            const auto primal_kernel = mimic ? mass_matvec_keep_state_kernel<T, true>
                                             : mass_matvec_keep_state_kernel<T, false>;
            launch_kernel(batch, primal_kernel,
                TangentGroupAccess<T>::mass_matvec_keep_threads(batch), stream,
                "CUDA mass_matvec_jvp primal keep launch", batch.model_view(),
                batch.workspace_view(), layout, state_kept, batch.q_data(), batch.a_data(),
                batch.tau_data());
            TangentGroupAccess<T>::invalidate(batch);

            launch_rnea_tangent_group<T>(batch, layout, state_kept, tangents.count, nullptr,
                batch.a_data(), nullptr, tangents.dq, nullptr, tangents.dx, nullptr, nullptr, dy,
                stream, "CUDA mass_matvec_jvp (tangent group)");
        }

        template <class T>
        void inverse_mass_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
            const TangentGroup<T>& tangents, T* dz, cudaStream_t stream)
        {
            articulus::detail::require_tangent_count(
                tangents.count, "CUDA inverse_mass_matvec_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            const bool mimic = batch.model_view().nmimic > 0;
            if (mimic) {
                TangentGroupAccess<T>::prepare_mimic(batch);
            }
            TangentGroupAccess<T>::prepare_jvp(batch);
            const AbaFactorLayout<T> factor_layout = aba_factor_layout(batch);
            const RneaStateLayout<T> state_layout = rnea_state_layout(batch);
            T* factor_kept = batch.tangent_factor_scratch(factor_layout.entries());
            T* state_kept = batch.tangent_state_scratch(state_layout.entries());
            const bool shared = batch.model_view().inertia_stride == 0;
            const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
            const auto primal_kernel = mimic
                ? inverse_mass_matvec_keep_kernel<T, true, false, true>
                : (multi_dof ? (shared ? inverse_mass_matvec_keep_kernel<T, false, true, true>
                                       : inverse_mass_matvec_keep_kernel<T, false, false, true>)
                             : (shared ? inverse_mass_matvec_keep_kernel<T, false, true, false>
                                       : inverse_mass_matvec_keep_kernel<T, false, false, false>));
            launch_kernel(batch, primal_kernel,
                TangentGroupAccess<T>::inverse_mass_keep_threads(batch, !mimic && shared), stream,
                "CUDA inverse_mass_matvec_jvp primal keep launch", batch.model_view(),
                batch.workspace_view(), factor_layout, factor_kept, state_layout, state_kept,
                batch.q_data(), batch.tau_data(), batch.a_data(), batch.aba_jvp_da_device());
            TangentGroupAccess<T>::invalidate(batch);

            launch_aba_tangent_group<T>(batch, factor_layout, factor_kept, state_layout, state_kept,
                tangents.count, nullptr, nullptr, tangents.dq, nullptr, tangents.dx, nullptr,
                nullptr, dz, stream, "CUDA inverse_mass_matvec_jvp (tangent group)");
        }

        template void mass_matvec_jvp<float>(const DeviceModel<float>&, Batch<float>&,
            const TangentGroup<float>&, float*, cudaStream_t);
        template void mass_matvec_jvp<double>(const DeviceModel<double>&, Batch<double>&,
            const TangentGroup<double>&, double*, cudaStream_t);
        template void inverse_mass_matvec_jvp<float>(const DeviceModel<float>&, Batch<float>&,
            const TangentGroup<float>&, float*, cudaStream_t);
        template void inverse_mass_matvec_jvp<double>(const DeviceModel<double>&, Batch<double>&,
            const TangentGroup<double>&, double*, cudaStream_t);

    } // namespace detail

    template void rnea_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    template void rnea_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);
    template void aba_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    template void aba_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);
    template void nonlinear_effects_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    template void nonlinear_effects_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);
    template void generalized_gravity_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const TangentGroup<float>&, float*, cudaStream_t);
    template void generalized_gravity_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, cudaStream_t);

} // namespace articulus::cuda
