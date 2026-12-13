#pragma once

#include <articulus/algorithm/detail/subtree_columns.hpp>
#include <articulus/model/model.hpp>
#include <articulus/spatial/matrix6.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace articulus
{

    // clang-format off
    /**
     * @brief Reusable scratch and cached results for one articulated model.
     *
     * Construct one workspace per concurrent evaluation and reuse it across
     * configurations and time steps. The workspace is paired with the model
     * passed to its constructor and is not copyable. Public algorithms update
     * validity flags as they populate poses, motions, accelerations, and
     * Jacobian caches.
     *
     * The exposed vectors are implementation storage, not a second input API;
     * use the algorithm functions and their documented cache preconditions.
     * Optional inverse-mass and derivative scratch is allocated with the
     * workspace so ordinary calls do not need per-call allocations.
     *
     * @tparam T Scalar type, normally `float` or `double`.
     */
    // clang-format on
    template <class T> struct Workspace
    {
        int njoints { };
        int nv { };
        std::vector<SpatialTransform<T>> Xup;
        // The bodies a frame kinematics call visits (algorithm_core::frame_support).
        std::vector<int> frame_support;
        // The multi-target Jacobian JVPs' and VJPs' support chains (see frame_chain_storage()).
        std::vector<int> frame_chains;
        std::vector<SpatialMotion<T>> v;
        std::vector<SpatialMotion<T>> a;
        std::vector<SpatialMotion<T>> c;
        std::vector<SpatialForce<T>> f;
        std::vector<SE3<T>> pose;
        std::vector<SE3<T>> frame_pose;
        // Body motion is always stored in body-local coordinates.  Frame
        // motion is likewise cached locally; algorithms can request a world
        // expression without changing these canonical scratch values.
        std::vector<SpatialMotion<T>> frame_v;
        std::vector<SpatialMotion<T>> frame_a;
        // One world-expressed motion-subspace block per joint. Target body
        // and frame Jacobians are assembled from this cache along their
        // support path.
        std::vector<SpatialMotion<T>> joint_jacobian;
        // The time derivative of every cached joint column (d s / dt = V_j x s), same layout;
        // see compute_jacobians_time_derivative.
        std::vector<SpatialMotion<T>> joint_jacobian_rate;

        // Center-of-mass Jacobian scratch, per body: mass of the subtree, and the mass-weighted
        // sum of its COM positions (world) and of their velocities (moment and moment rate).
        std::vector<T> com_subtree_mass;
        std::vector<Vec3<T>> com_subtree_moment;
        std::vector<Vec3<T>> com_subtree_moment_rate;

        // ABA scratch.  Articulated inertia is a general 6 x 6 operator and
        // therefore cannot be represented by SpatialInertia's physical-link
        // (mass, center, COM inertia) parameterization.
        std::vector<SpatialMatrix6<T>> articulated_inertia;
        std::vector<SpatialForce<T>> articulated_U;
        std::vector<SpatialForce<T>> articulated_bias;
        // Lower-triangular Cholesky factors for multi-DoF joint-space
        // inertias. The one-DoF path keeps its scalar inverse separately.
        std::vector<T> articulated_D_factor;
        std::vector<T> articulated_D_inverse_scalar;
        std::vector<T> articulated_u;

        // CRBA subtree-force storage.  The force for a global velocity column
        // is kept at every body while the reverse pass walks the tree, so
        // descendants are transformed into their parent once, instead of each descendant
        // walking all the way to every ancestor independently.
        std::vector<SpatialForce<T>> crba_subtree_force;
        std::vector<SpatialInertia<T>> crba_composite_inertia;
        std::vector<int> crba_subtree_column_offset;
        std::vector<int> crba_subtree_columns;
        // inverse_mass_matrix() pass 3 works in the world frame: world->body
        // transform per body (see minv_pass3).
        std::vector<SpatialTransform<T>> minv_world_transform;
        // Contacts (model/contacts.hpp), per body: the wrench of its contacts, its tangent, and a
        // motion (the body's tangent twist, or the cotangent of its wrench).
        std::vector<SpatialForce<T>> contact_wrench;
        std::vector<SpatialForce<T>> contact_tangent;
        std::vector<SpatialMotion<T>> contact_motion;
        // The constrained dynamics: per contact its frame force and offset (sized by the set on
        // first use), and the solve's step buffer and body accelerations.
        std::vector<SpatialForce<T>> constraint_force;
        std::vector<SpatialForce<T>> constraint_base_force;
        std::vector<SpatialMotion<T>> constraint_offset;
        std::vector<T> constraint_step;
        std::vector<T> constraint_base;
        // The derivatives' scratch: seven nv-length vectors, and three of the set's size.
        std::vector<T> constraint_vectors;
        std::vector<T> constraint_values;
        // Reusable scratch for scalar step / constrained_step (and their JVPs / VJPs).
        std::vector<T> step_scratch;
        // The dense derivatives and the Delassus matrix: matrices of the model's and the set's
        // sizes, sized on first use.
        std::vector<T> constraint_dense;
        std::vector<SpatialMotion<T>> constraint_acceleration;
        // Per velocity coordinate: the joint motion subspace column expressed
        // in the world frame (crba_world()).
        std::vector<SpatialMotion<T>> world_subspace;
        // Per velocity coordinate, world frame: U and U * Dinv (Minv only).
        std::vector<SpatialForce<T>> minv_world_u;
        std::vector<SpatialForce<T>> minv_world_udinv;
        // Offset of body's whole subtree block inside its PARENT's
        // crba_subtree_columns list (children are inserted as one block, so
        // this holds for any numbering); -1 for the root.
        std::vector<int> crba_subtree_child_offset;

        // inverse_mass_matrix()'s pass 3 (root -> leaf ancestor-correction)
        // scratch: rows of nv forces, unlike CRBA's subtree-restricted
        // crba_subtree_force. Minv generally has fill-in for sibling pairs
        // sharing a common actuated ancestor (M itself does not, but its
        // inverse does), so pass 3 cannot restrict itself to any one body's
        // own subtree the way pass 2 and CRBA can - it needs every column. A
        // body's row is only read by its children, so bodies share rows
        // (inverse_mass_matrix_carry_slot, see SubtreeColumns::carry_slot).
        std::vector<SpatialForce<T>> inverse_mass_matrix_fcrb;
        std::vector<int> inverse_mass_matrix_carry_slot;

        // Scratch for models with mimic joints (all empty otherwise).
        //
        // ABA state of the mimic clusters (see algorithm/detail/core/aba_mimic.hpp).
        // Per body b, slots [alive_offset[b], alive_offset[b + 1]) of the
        // `alive` lists: ub / ustar are the 6-vector force coefficients of each
        // open variable before / after the body's own joint is eliminated,
        // eacc / estar the matching right-hand sides, and dacc / dstar the
        // k x k blocks (at mimic_sq_offset[b]). `value` holds the solved open
        // variables (one per cluster), `tmp` is per-body temporary storage.
        struct MimicAbaScratch
        {
            std::vector<SpatialForce<T>> ub;
            std::vector<SpatialForce<T>> ustar;
            std::vector<T> dacc;
            std::vector<T> dstar;
            std::vector<T> eacc;
            std::vector<T> estar;
            std::vector<T> value;
            std::vector<T> tmp;
            std::vector<int> sq_offset;
        } mimic_aba;

        // Tree-layout scratch of a model with mimic joints (see Model::tree_nv()): CRBA and the
        // derivatives run the plain algorithm on the expanded state (every mimic joint a
        // coordinate, on ModelView tree_view) and project the dense result onto the independent
        // coordinates, out[map(i)][map(j)] += weight(i) weight(j) dense[i][j]
        // (algorithm/detail/mimic_tree.hpp). Sizes: nt = tree nv, n = public nv.
        struct MimicTreeScratch
        {
            std::vector<T> q; // tree nq
            std::vector<T> v; // nt
            std::vector<T> a; // nt
            std::vector<SpatialMotion<T>> world_subspace; // nt
            std::vector<int> map; // tree coordinate -> public coordinate
            std::vector<T> weight; // tree coordinate -> multiplier (1 if independent)
            std::vector<T> dense_a; // nt x nt
            std::vector<T> dense_b; // nt x nt
            std::vector<T> reduced_a; // n x n
            std::vector<T> reduced_b; // n x n
            std::vector<T> accumulator; // 2 n, product scratch
        } mimic_tree;

        // Minv state of the mimic clusters (algorithm/detail/core/inverse_mass_matrix_mimic.hpp).
        // `e` holds, per body, per open variable of the body, one value per column
        // of the body's subtree column list (e_offset); `y` is one row per cluster
        // over all nv columns (first the eliminated part of the variable, then the
        // solved acceleration); `first_coordinate` / `start` are per-body column
        // bookkeeping for the root-to-leaf pass.
        struct MimicMinvScratch
        {
            std::vector<T> e;
            std::vector<T> y;
            std::vector<int> e_offset;
            std::vector<int> first_coordinate;
            std::vector<int> start;
        } mimic_minv;

        // clang-format off
        /** @brief Allocate all reusable storage sized for `model`. */
        // clang-format on
        explicit Workspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            nv(model.nv()),
            Xup(static_cast<std::size_t>(njoints)),
            frame_support(static_cast<std::size_t>(njoints)),
            v(static_cast<std::size_t>(njoints)),
            a(static_cast<std::size_t>(njoints)),
            c(static_cast<std::size_t>(njoints)),
            f(static_cast<std::size_t>(njoints)),
            pose(static_cast<std::size_t>(njoints)),
            frame_pose(static_cast<std::size_t>(model.num_frames())),
            frame_v(static_cast<std::size_t>(model.num_frames())),
            frame_a(static_cast<std::size_t>(model.num_frames())),
            joint_jacobian(static_cast<std::size_t>(njoints) * 6),
            joint_jacobian_rate(static_cast<std::size_t>(njoints) * 6),
            articulated_inertia(static_cast<std::size_t>(njoints)),
            articulated_U(static_cast<std::size_t>(njoints) * 6),
            articulated_bias(static_cast<std::size_t>(njoints)),
            articulated_D_factor(static_cast<std::size_t>(njoints) * 36),
            articulated_D_inverse_scalar(static_cast<std::size_t>(njoints)),
            articulated_u(static_cast<std::size_t>(njoints) * 6),
            crba_composite_inertia(static_cast<std::size_t>(njoints)),
            model_(&model)
        {
            initialize_crba_subtree_storage(model);
            initialize_mimic_scratch(model);
            initialize_mimic_minv_columns(model);
            com_subtree_mass.resize(static_cast<std::size_t>(njoints));
            com_subtree_moment.resize(static_cast<std::size_t>(njoints));
            com_subtree_moment_rate.resize(static_cast<std::size_t>(njoints));
            minv_world_transform.resize(static_cast<std::size_t>(njoints));
            contact_wrench.resize(static_cast<std::size_t>(njoints));
            contact_tangent.resize(static_cast<std::size_t>(njoints));
            contact_motion.resize(static_cast<std::size_t>(njoints));
            constraint_step.resize(static_cast<std::size_t>(nv));
            constraint_base.resize(static_cast<std::size_t>(nv));
            constraint_vectors.resize(static_cast<std::size_t>(nv) * 7);
            step_scratch.resize(static_cast<std::size_t>(nv) * 8);
            constraint_acceleration.resize(static_cast<std::size_t>(njoints));
            world_subspace.resize(static_cast<std::size_t>(nv));
            minv_world_u.resize(static_cast<std::size_t>(nv));
            minv_world_udinv.resize(static_cast<std::size_t>(nv));
        }

        // clang-format off
        /** @brief Return the model this workspace was constructed for. */
        // clang-format on
        const Model<T>& model() const { return *model_; }

        SpatialForce<T>* crba_subtree_force_data() { return crba_subtree_force.data(); }

        const SpatialForce<T>* crba_subtree_force_data() const { return crba_subtree_force.data(); }

        const int* crba_subtree_column_offset_data() const
        {
            return crba_subtree_column_offset.data();
        }

        const int* crba_subtree_columns_data() const { return crba_subtree_columns.data(); }
        SpatialTransform<T>* minv_world_transform_data() { return minv_world_transform.data(); }
        SpatialMotion<T>* world_subspace_data() { return world_subspace.data(); }
        SpatialForce<T>* minv_world_u_data() { return minv_world_u.data(); }
        SpatialForce<T>* minv_world_udinv_data() { return minv_world_udinv.data(); }

        const int* crba_subtree_child_offset_data() const
        {
            return crba_subtree_child_offset.data();
        }

        SpatialInertia<T>* crba_composite_inertia_data() { return crba_composite_inertia.data(); }
        SpatialForce<T>* inverse_mass_matrix_fcrb_data() { return inverse_mass_matrix_fcrb.data(); }

        // Room for `count` targets' support chains (algorithm_core::build_frame_chains and
        // build_body_chains): `count + 1` offsets, then `count * njoints` bodies. Grown to the
        // largest count seen.
        int* frame_chain_storage(int count)
        {
            const std::size_t needed
                = static_cast<std::size_t>(count) * (static_cast<std::size_t>(njoints) + 1) + 1;
            if (frame_chains.size() < needed) {
                frame_chains.resize(needed);
            }
            return frame_chains.data();
        }

        T* step_storage(std::size_t count)
        {
            if (step_scratch.size() < count) {
                step_scratch.resize(count);
            }
            return step_scratch.data();
        }

        const int* inverse_mass_matrix_carry_slot_data() const
        {
            return inverse_mass_matrix_carry_slot.data();
        }

        // clang-format off
        /** @brief Whether the body pose cache is valid for the current state. */
        // clang-format on
        bool has_body_poses() const { return body_poses_valid_; }
        // clang-format off
        /** @brief Whether the body velocity cache is valid for the current state. */
        // clang-format on
        bool has_body_velocities() const { return body_velocities_valid_; }
        // clang-format off
        /** @brief Whether the body acceleration cache is valid for the current state. */
        // clang-format on
        bool has_body_accelerations() const { return body_accelerations_valid_; }
        // clang-format off
        /** @brief Whether the compact joint Jacobian cache is valid. */
        // clang-format on
        bool has_jacobians() const { return joint_jacobians_valid_; }
        // clang-format off
        /** @brief Whether the cache of joint-column time derivatives is valid. */
        // clang-format on
        bool has_jacobian_rates() const { return joint_jacobian_rates_valid_; }

        void mark_body_poses()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            invalidate_jacobians();
        }

        void mark_body_velocities()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = true;
            body_accelerations_valid_ = false;
            invalidate_jacobians();
        }

        void mark_body_accelerations()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = true;
            body_accelerations_valid_ = true;
            invalidate_jacobians();
        }

        // clang-format off
        /** @brief Invalidate body poses, motions, accelerations, and Jacobians. */
        // clang-format on
        void invalidate_body_state()
        {
            body_poses_valid_ = false;
            body_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            invalidate_jacobians();
        }

        void mark_jacobians() { joint_jacobians_valid_ = true; }

        void mark_jacobian_rates() { joint_jacobian_rates_valid_ = true; }

        void invalidate_jacobians()
        {
            joint_jacobians_valid_ = false;
            joint_jacobian_rates_valid_ = false;
        }

        SpatialMotion<T>* joint_columns(int body)
        {
            return joint_jacobian.data() + static_cast<std::size_t>(body) * 6;
        }

        const SpatialMotion<T>* joint_columns(int body) const
        {
            return joint_jacobian.data() + static_cast<std::size_t>(body) * 6;
        }

        SpatialForce<T>* articulated_U_columns(int body)
        {
            return articulated_U.data() + static_cast<std::size_t>(body) * 6;
        }

        const SpatialForce<T>* articulated_U_columns(int body) const
        {
            return articulated_U.data() + static_cast<std::size_t>(body) * 6;
        }

        T* articulated_D_factor_block(int body)
        {
            return articulated_D_factor.data() + static_cast<std::size_t>(body) * 36;
        }

        const T* articulated_D_factor_block(int body) const
        {
            return articulated_D_factor.data() + static_cast<std::size_t>(body) * 36;
        }

        T& articulated_D_inverse_scalar_value(int body)
        {
            return articulated_D_inverse_scalar[static_cast<std::size_t>(body)];
        }

        const T& articulated_D_inverse_scalar_value(int body) const
        {
            return articulated_D_inverse_scalar[static_cast<std::size_t>(body)];
        }

        T* articulated_u_block(int body)
        {
            return articulated_u.data() + static_cast<std::size_t>(body) * 6;
        }

        const T* articulated_u_block(int body) const
        {
            return articulated_u.data() + static_cast<std::size_t>(body) * 6;
        }

        Workspace(const Workspace&) = delete;
        Workspace& operator=(const Workspace&) = delete;
        Workspace(Workspace&&) noexcept = default;
        Workspace& operator=(Workspace&&) noexcept = default;

    private:
        void initialize_crba_subtree_storage(const Model<T>& model)
        {
            detail::SubtreeColumns lists = detail::build_subtree_columns(model);
            inverse_mass_matrix_fcrb.resize(
                static_cast<std::size_t>(lists.carry_slots) * static_cast<std::size_t>(model.nv()));
            inverse_mass_matrix_carry_slot = std::move(lists.carry_slot);
            crba_subtree_child_offset = std::move(lists.child_offset);
            crba_subtree_column_offset = std::move(lists.offset);
            crba_subtree_columns = std::move(lists.columns);
            crba_subtree_force.resize(static_cast<std::size_t>(crba_subtree_column_offset.back()));
        }

        void initialize_mimic_scratch(const Model<T>& model)
        {
            if (model.num_mimic_joints() == 0) {
                return;
            }
            const ModelView<T> view = model.view();
            initialize_mimic_tree_scratch(view);
            const std::size_t slots = static_cast<std::size_t>(view.alive_offset[view.njoints]);
            mimic_aba.sq_offset.assign(static_cast<std::size_t>(view.njoints) + 1, 0);
            for (int body = 0; body < view.njoints; ++body) {
                const int k = view.alive_offset[body + 1] - view.alive_offset[body];
                mimic_aba.sq_offset[static_cast<std::size_t>(body) + 1]
                    = mimic_aba.sq_offset[static_cast<std::size_t>(body)] + k * k;
            }
            const std::size_t squares = static_cast<std::size_t>(
                mimic_aba.sq_offset[static_cast<std::size_t>(view.njoints)]);
            mimic_aba.ub.resize(slots);
            mimic_aba.ustar.resize(slots);
            mimic_aba.dacc.resize(squares);
            mimic_aba.dstar.resize(squares);
            mimic_aba.eacc.resize(slots);
            mimic_aba.estar.resize(slots);
            mimic_aba.value.resize(static_cast<std::size_t>(view.ncluster));
            const std::size_t ma = static_cast<std::size_t>(view.max_alive);
            mimic_aba.tmp.resize(8 * ma * ma + 32 * ma + 64);

            mimic_minv.first_coordinate.assign(static_cast<std::size_t>(view.njoints) + 1, 0);
            for (int body = 0; body < view.njoints; ++body) {
                mimic_minv.first_coordinate[static_cast<std::size_t>(body) + 1]
                    = mimic_minv.first_coordinate[static_cast<std::size_t>(body)]
                    + view.joint_nv[body];
            }
            mimic_minv.start.assign(static_cast<std::size_t>(view.njoints), 0);
            for (int body = 0; body < view.njoints; ++body) {
                int start = mimic_minv.first_coordinate[static_cast<std::size_t>(body)];
                for (int t = view.alive_offset[body]; t < view.alive_offset[body + 1]; ++t) {
                    const int lca = view.cluster_lca[view.alive_vars[t]];
                    start = std::min(
                        start, mimic_minv.first_coordinate[static_cast<std::size_t>(lca)]);
                }
                mimic_minv.start[static_cast<std::size_t>(body)] = start;
            }
            mimic_minv.y.resize(
                static_cast<std::size_t>(view.ncluster) * static_cast<std::size_t>(nv));
        }

        void initialize_mimic_tree_scratch(const ModelView<T>& view)
        {
            const std::size_t nt = static_cast<std::size_t>(view.tree_nv);
            const std::size_t n = static_cast<std::size_t>(view.nv);
            mimic_tree.q.resize(static_cast<std::size_t>(view.tree_nq));
            mimic_tree.v.resize(nt);
            mimic_tree.a.resize(nt);
            mimic_tree.world_subspace.resize(nt);
            mimic_tree.map.assign(nt, 0);
            mimic_tree.weight.assign(nt, T(1));
            for (int i = 0; i < view.nv; ++i) {
                mimic_tree.map[static_cast<std::size_t>(view.public_to_tree_v[i])] = i;
            }
            for (int m = 0; m < view.nmimic; ++m) {
                const int body = view.mimic_bodies[m];
                const std::size_t tree_coordinate
                    = static_cast<std::size_t>(view.tree_v_index[body]);
                mimic_tree.map[tree_coordinate] = view.v_index[view.mimic_source[body]];
                mimic_tree.weight[tree_coordinate] = view.mimic_multiplier[body];
            }
            mimic_tree.dense_a.resize(nt * nt);
            mimic_tree.dense_b.resize(nt * nt);
            mimic_tree.reduced_a.resize(n * n);
            mimic_tree.reduced_b.resize(n * n);
            mimic_tree.accumulator.resize(2 * n);
        }

        // Called once the subtree column lists exist: sizes the per-column Minv values.
        void initialize_mimic_minv_columns(const Model<T>& model)
        {
            if (model.num_mimic_joints() == 0) {
                return;
            }
            const ModelView<T> view = model.view();
            mimic_minv.e_offset.assign(static_cast<std::size_t>(view.njoints) + 1, 0);
            for (int body = 0; body < view.njoints; ++body) {
                const int k = view.alive_offset[body + 1] - view.alive_offset[body];
                const int columns = crba_subtree_column_offset[static_cast<std::size_t>(body) + 1]
                    - crba_subtree_column_offset[static_cast<std::size_t>(body)];
                mimic_minv.e_offset[static_cast<std::size_t>(body) + 1]
                    = mimic_minv.e_offset[static_cast<std::size_t>(body)] + k * columns;
            }
            mimic_minv.e.resize(static_cast<std::size_t>(
                mimic_minv.e_offset[static_cast<std::size_t>(view.njoints)]));
        }

        const Model<T>* model_ { };
        bool body_poses_valid_ { false };
        bool body_velocities_valid_ { false };
        bool body_accelerations_valid_ { false };
        bool joint_jacobians_valid_ { false };
        bool joint_jacobian_rates_valid_ { false };
    };

    namespace detail
    {

        template <class T>
        void validate_workspace(const ModelView<T>& model, const Workspace<T>& workspace)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t bodies = static_cast<std::size_t>(model.njoints);
            const std::size_t frames = static_cast<std::size_t>(model.nframes);
            const std::size_t coordinates = static_cast<std::size_t>(model.nv);
            bool dimensions_match = workspace.njoints == model.njoints && workspace.nv == model.nv
                && workspace.pose.size() == bodies && workspace.Xup.size() == bodies
                && workspace.v.size() == bodies && workspace.a.size() == bodies
                && workspace.c.size() == bodies && workspace.f.size() == bodies
                && workspace.frame_pose.size() == frames && workspace.frame_v.size() == frames
                && workspace.frame_a.size() == frames
                && workspace.joint_jacobian.size() == bodies * 6
                && workspace.joint_jacobian_rate.size() == bodies * 6
                && workspace.articulated_inertia.size() == bodies
                && workspace.articulated_U.size() == bodies * 6
                && workspace.articulated_bias.size() == bodies
                && workspace.articulated_D_factor.size() == bodies * 36
                && workspace.articulated_D_inverse_scalar.size() == bodies
                && workspace.articulated_u.size() == bodies * 6
                && workspace.crba_composite_inertia.size() == bodies
                && workspace.com_subtree_mass.size() == bodies
                && workspace.com_subtree_moment.size() == bodies
                && workspace.com_subtree_moment_rate.size() == bodies
                && workspace.minv_world_transform.size() == bodies
                && workspace.contact_wrench.size() == bodies
                && workspace.contact_tangent.size() == bodies
                && workspace.contact_motion.size() == bodies
                && workspace.constraint_step.size() == coordinates
                && workspace.constraint_base.size() == coordinates
                && workspace.constraint_vectors.size() == coordinates * 7
                && workspace.constraint_acceleration.size() == bodies
                && workspace.world_subspace.size() == coordinates
                && workspace.minv_world_u.size() == coordinates
                && workspace.minv_world_udinv.size() == coordinates
                && workspace.crba_subtree_column_offset.size() == bodies + 1
                && workspace.crba_subtree_child_offset.size() == bodies
                && workspace.inverse_mass_matrix_carry_slot.size() == bodies;
            if (dimensions_match) {
                const std::size_t subtree_count
                    = static_cast<std::size_t>(workspace.crba_subtree_column_offset.back());
                dimensions_match = workspace.crba_subtree_columns.size() == subtree_count
                    && workspace.crba_subtree_force.size() == subtree_count;
            }
            if (dimensions_match && coordinates > 0) {
                int max_slot = -1;
                for (int slot : workspace.inverse_mass_matrix_carry_slot) {
                    if (slot > max_slot) {
                        max_slot = slot;
                    }
                }
                const std::size_t required_slots
                    = max_slot >= 0 ? static_cast<std::size_t>(max_slot + 1) : std::size_t { 0 };
                dimensions_match
                    = workspace.inverse_mass_matrix_fcrb.size() >= required_slots * coordinates;
            }
            if (dimensions_match && model.nmimic > 0) {
                const std::size_t nt = static_cast<std::size_t>(model.tree_nv);
                const std::size_t slots
                    = static_cast<std::size_t>(model.alive_offset[model.njoints]);
                const std::size_t ma = static_cast<std::size_t>(model.max_alive);
                const std::size_t clusters = static_cast<std::size_t>(model.ncluster);
                dimensions_match
                    = workspace.mimic_tree.q.size() == static_cast<std::size_t>(model.tree_nq)
                    && workspace.mimic_tree.v.size() == nt && workspace.mimic_tree.a.size() == nt
                    && workspace.mimic_tree.world_subspace.size() == nt
                    && workspace.mimic_tree.map.size() == nt
                    && workspace.mimic_tree.weight.size() == nt
                    && workspace.mimic_tree.dense_a.size() == nt * nt
                    && workspace.mimic_tree.dense_b.size() == nt * nt
                    && workspace.mimic_tree.reduced_a.size() == coordinates * coordinates
                    && workspace.mimic_tree.reduced_b.size() == coordinates * coordinates
                    && workspace.mimic_tree.accumulator.size() == 2 * coordinates
                    && workspace.mimic_aba.sq_offset.size() == bodies + 1
                    && workspace.mimic_aba.ub.size() == slots
                    && workspace.mimic_aba.ustar.size() == slots
                    && workspace.mimic_aba.eacc.size() == slots
                    && workspace.mimic_aba.estar.size() == slots
                    && workspace.mimic_aba.value.size() == clusters
                    && workspace.mimic_aba.tmp.size() == 8 * ma * ma + 32 * ma + 64
                    && workspace.mimic_minv.first_coordinate.size() == bodies + 1
                    && workspace.mimic_minv.start.size() == bodies
                    && workspace.mimic_minv.y.size() == clusters * coordinates
                    && workspace.mimic_minv.e_offset.size() == bodies + 1;
                if (dimensions_match) {
                    const std::size_t squares
                        = static_cast<std::size_t>(workspace.mimic_aba.sq_offset.back());
                    const std::size_t e_count
                        = static_cast<std::size_t>(workspace.mimic_minv.e_offset.back());
                    dimensions_match = workspace.mimic_aba.dacc.size() == squares
                        && workspace.mimic_aba.dstar.size() == squares
                        && workspace.mimic_minv.e.size() == e_count;
                }
            }
            if (!dimensions_match) {
                throw std::invalid_argument("Workspace dimensions do not match the model");
            }
#else
            (void)model;
            (void)workspace;
#endif
        }

        template <class T>
        void validate_workspace(const Model<T>& model, const Workspace<T>& workspace)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (&model != &workspace.model()) {
                throw std::invalid_argument("Workspace belongs to a different model");
            }
#else
            (void)model;
            (void)workspace;
#endif
            validate_workspace(model.view(), workspace);
        }

        template <class T> void require_positive_total_mass(const ModelView<T>& model)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            T total { };
            for (int body = 1; body < model.njoints; ++body) {
                total += model.inertia[body].mass;
            }
            if (!(total > T(0))) {
                throw std::domain_error("Articulus model total mass must be positive");
            }
#else
            (void)model;
#endif
        }

        template <class T> void require_body_poses(const Workspace<T>& workspace, int nframes)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (nframes > 0 && !workspace.has_body_poses()) {
                throw std::logic_error("Body poses must be computed before updating frames");
            }
#else
            (void)workspace;
            (void)nframes;
#endif
        }

        template <class T> void require_body_velocities(const Workspace<T>& workspace, int nframes)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (nframes > 0 && !workspace.has_body_velocities()) {
                throw std::logic_error(
                    "Body velocities must be computed before updating frame velocities");
            }
#else
            (void)workspace;
            (void)nframes;
#endif
        }

        template <class T>
        void require_body_accelerations(const Workspace<T>& workspace, int nframes)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (nframes > 0 && !workspace.has_body_accelerations()) {
                throw std::logic_error(
                    "Body accelerations must be computed before updating frame accelerations");
            }
#else
            (void)workspace;
            (void)nframes;
#endif
        }

    } // namespace detail

} // namespace articulus
