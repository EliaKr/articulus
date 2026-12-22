#pragma once

#include <articulus/detail/validation.hpp>
#include <articulus/model/frame.hpp>
#include <articulus/model/joint.hpp>
#include <articulus/spatial/inertia.hpp>
#include <articulus/spatial/matrix6.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace articulus
{

    // clang-format off
    /**
     * @brief Optional scalar position, velocity, and effort limits for a joint.
     *
     * Limits are model metadata. Core kinematics and dynamics do not clamp or
     * otherwise enforce them; configuration sampling and validity checks use
     * the position limits when present.
     */
    // clang-format on
    template <class T> struct JointLimits
    {
        bool has_position_limits { false };
        T position_lower { };
        T position_upper { };
        bool has_velocity_limit { false };
        T velocity { };
        bool has_effort_limit { false };
        T effort { };

        template <class U> JointLimits<U> cast() const
        {
            return { has_position_limits, static_cast<U>(position_lower),
                static_cast<U>(position_upper), has_velocity_limit, static_cast<U>(velocity),
                has_effort_limit, static_cast<U>(effort) };
        }
    };

    // clang-format off
    /**
     * @brief Device/host-compatible numerical subset of joint metadata.
     *
     * The owning `JointInfo` additionally stores the host-only joint name.
     */
    // clang-format on
    template <class T> struct JointInfoView
    {
        JointLimits<T> limits;
        bool has_damping { false };
        T damping { };
        bool has_friction { false };
        T friction { };
    };

    // clang-format off
    /**
     * @brief Named metadata associated with one body-aligned joint entry.
     *
     * Damping, friction, and effort values are descriptive: the algorithms use damping and
     * friction only after `Model::with_joint_info_dynamics`.
     */
    // clang-format on
    template <class T> struct JointInfo
    {
        std::string name;
        JointLimits<T> limits;
        bool has_damping { false };
        T damping { };
        bool has_friction { false };
        T friction { };

        template <class U> JointInfo<U> cast() const
        {
            return { name, limits.template cast<U>(), has_damping, static_cast<U>(damping),
                has_friction, static_cast<U>(friction) };
        }

        // Device code does not need the host-only joint name. Keep the
        // numerical metadata in a trivially copyable view that can be
        // replicated alongside the model topology.
        JointInfoView<T> view() const
        {
            return { limits, has_damping, damping, has_friction, friction };
        }
    };

    // clang-format off
    /**
     * @brief A joint whose coordinate is an affine function of another joint's coordinate.
     *
     * @math @f$q_{\mathrm{body}}=\kappa\,q_{\mathrm{source}}+\beta@f$, hence
     * @f$\dot q_{\mathrm{body}}=\kappa\,\dot q_{\mathrm{source}}@f$ and
     * @f$\ddot q_{\mathrm{body}}=\kappa\,\ddot q_{\mathrm{source}}@f$.
     * The source is always an *independent* joint: a chain of mimics is resolved when the
     * model is built, composing the multipliers and offsets.
     */
    // clang-format on
    template <class T> struct MimicJoint
    {
        int body { -1 };
        int source_body { -1 };
        T multiplier { T(1) };
        T offset { T(0) };
    };

    // clang-format off
    /**
     * @brief Non-owning, host/device-compatible view of a `Model`.
     *
     * Arrays are body-aligned unless stated otherwise. `q_index` and
     * `v_index` contain `-1` for fixed joints; `q` and `v` offsets are summed
     * in body insertion order. The view is valid only while the owning model's
     * storage remains alive and unmoved.
     */
    // clang-format on
    template <class T> struct ModelView
    {
        int njoints { };
        int nq { };
        int nv { };
        const std::int32_t* parent { };
        const JointModelView<T>* joint_models { };
        const SpatialTransform<T>* Xtree { };
        const SpatialInertia<T>* inertia { };
        const std::int32_t* q_index { };
        const std::int32_t* v_index { };
        const JointInfoView<T>* joint_info { };
        const T* lower_q_limits { };
        const T* upper_q_limits { };
        const T* velocity_limits { };
        const T* effort_limits { };
        int nframes { };
        const FrameModelView<T>* frames { };
        Vec3<T> gravity { T(0), T(0), T(-9.81) };
        // Static joint data used by dynamics backends. These arrays are
        // model metadata, not per-evaluation scratch.
        const std::int32_t* joint_nq { };
        const std::int32_t* joint_nv { };
        const SpatialMotion<T>* joint_subspaces { };
        const SpatialMatrix6<T>* inertia_matrix { };
        // Smallest joint-space inertia (per body) that ABA accepts as
        // positive. It scales with the size of the body's own subtree, not
        // with a fixed unit, so light links stay valid in float while
        // round-off-sized results of singular models are still rejected.
        const T* joint_inertia_tolerance { };
        // Per-body copy of the parent's own v_index/dimension, so CRBA's
        // ancestor walk does not have to re-derive them from the parent body
        // index (an extra, dependent indirection) at every step. -1 / 0 for
        // the root, whose parent is -1.
        const std::int32_t* parent_v_index { };
        const std::int32_t* parent_dimension { };
        // Per (body, column) classification of joint_subspaces, so CRBA can
        // skip the always-zero half of a dot product or an inertia multiply
        // instead of carrying it through the arithmetic. See SubspaceKind.
        const SubspaceKind* joint_subspace_kind { };
        // Per body, the velocity coordinates of every joint on the path from
        // the root to the body (own coordinates last), CSR-style:
        // ancestor_columns[ancestor_column_offset[body] ..
        // ancestor_column_offset[body + 1]). Used by the world-frame
        // algorithms (see algorithm/detail/core/crba.hpp).
        const std::int32_t* ancestor_column_offset { };
        const std::int32_t* ancestor_columns { };
        // Per-body subtree column lists (see algorithm/detail/subtree_columns.hpp).
        // Only device models fill these; host algorithms keep their own
        // copies in their workspaces.
        const std::int32_t* subtree_column_offset { };
        const std::int32_t* subtree_columns { };
        const std::int32_t* subtree_child_offset { };
        // Mimic joints: `mimic_source[body]` is the independent body whose
        // coordinate drives `body` (-1 for every ordinary body) and
        // q_body = mimic_multiplier * q_source + mimic_offset. Mimic bodies
        // have no coordinates of their own (q_index == v_index == -1 and
        // joint_nq == joint_nv == 0); their joint model and motion subspace
        // are still stored. `nmimic` is 0 for models without mimic joints, in
        // which case the arrays may be null.
        int nmimic { };
        const std::int32_t* mimic_source { };
        const T* mimic_multiplier { };
        const T* mimic_offset { };
        const std::int32_t* mimic_bodies { };
        // "Tree layout": the same model with every mimic joint promoted to an
        // ordinary one-coordinate joint (identical to the public layout when
        // there are no mimic joints). Algorithms that support mimic joints
        // by reduction (ABA, Minv) run the plain tree algorithm in this
        // layout and project the result onto the independent coordinates;
        // see tree_view(). public_to_tree_* map each public coordinate to its
        // tree coordinate.
        int tree_nq { };
        int tree_nv { };
        const std::int32_t* tree_q_index { };
        const std::int32_t* tree_v_index { };
        const std::int32_t* tree_joint_nq { };
        const std::int32_t* tree_joint_nv { };
        const std::int32_t* tree_parent_v_index { };
        const std::int32_t* tree_parent_dimension { };
        const std::int32_t* tree_ancestor_column_offset { };
        const std::int32_t* tree_ancestor_columns { };
        const std::int32_t* public_to_tree_q { };
        const std::int32_t* public_to_tree_v { };
        // Mimic clusters (constraint-embedding ABA). A cluster is one
        // independent leader joint together with the mimic joints that follow
        // it: its coordinate stays an *open* variable of the articulated-body
        // recursion until the lowest common ancestor `cluster_lca` of all its
        // bodies. body_cluster[b] is the cluster whose column body b's joint
        // drives (-1 otherwise) with column body_cluster_coeff[b] * s_b (1 for
        // the leader, the multiplier for a mimic body). alive_vars[
        // alive_offset[b] .. alive_offset[b + 1]) lists the clusters that are
        // open in the subtree of b: first those eliminated at b itself, then
        // the ones carried on to the parent (alive_parent_slot gives their
        // position in the parent's list).
        int ncluster { };
        int max_alive { };
        const std::int32_t* cluster_leader { };
        const std::int32_t* cluster_lca { };
        const std::int32_t* body_cluster { };
        const T* body_cluster_coeff { };
        const std::int32_t* alive_offset { };
        const std::int32_t* alive_vars { };
        const std::int32_t* alive_parent_slot { };
        // What device kernels read for inertias; set by DeviceModel (see CompactInertia).
        const CompactInertia<T>* compact_inertia { };
        // Per-robot parameters of a device batch (Batch::upload_inertias, upload_placements,
        // upload_gravity). With inertia_stride = 0, the default, all robots read the same
        // compact_inertia entries, one per body; otherwise compact_inertia holds inertia_stride
        // entries per robot, robot-major, and `inertia` and `inertia_matrix` stay the model's own.
        // With xtree_stride = 0, all robots read the same Xtree entries; otherwise Xtree holds
        // xtree_stride entries per robot, robot-major. With tolerance_stride = 0, all robots read
        // the same joint_inertia_tolerance entries; otherwise joint_inertia_tolerance holds
        // tolerance_stride entries per robot (set whenever per-robot inertias or placements are
        // uploaded). Without robot_gravity all robots use `gravity`.
        std::size_t inertia_stride { };
        std::size_t xtree_stride { };
        std::size_t tolerance_stride { };
        const Vec3<T>* robot_gravity { };
        // Armature, damping and friction per independent joint coordinate (see
        // algorithm/detail/core/joint_dynamics.hpp); null when unset, which costs only the check.
        // With a stride of 0, the default, all robots read the same nv entries; otherwise the
        // array holds `stride` entries per robot, robot-major. friction_velocity shares
        // friction_stride.
        const T* armature { };
        const T* damping { };
        const T* friction { };
        const T* friction_velocity { };
        std::size_t armature_stride { };
        std::size_t damping_stride { };
        std::size_t friction_stride { };
        // Rows per parameter robot: row r reads the per-robot parameters (inertias, gravity,
        // armature, damping, friction) of robot r / parameter_group. 1, the default, is one row
        // per robot; a tangent batch of `count` rows per robot sets it to `count`.
        int parameter_group { 1 };
        // Per velocity coordinate, the coordinate before it on its path from the root (-1 at the
        // root): the sparsity of M = L^T D L (algorithm/detail/tree_factor.hpp). With mimic
        // joints M couples branches in the public coordinates and this is i - 1 (dense).
        const std::int32_t* coordinate_parent { };
        // The row of the inverse mass matrix's root-to-leaf scratch each body uses, out of
        // minv_carry_slots (see algorithm/detail/subtree_columns.hpp). Like the subtree columns,
        // only device models fill these; host algorithms keep their own copies.
        const std::int32_t* minv_carry_slot { };
        int minv_carry_slots { };
        // Compact per-body offset into multi-DoF Cholesky factors (6 * joint_nv entries per body
        // with joint_nv > 1; -1 for 0/1-DoF bodies), and the total scalar count across all
        // multi-DoF bodies. Filled by DeviceModel for compact shared-memory scratch.
        const std::int32_t* multi_dof_d_factor_offset { };
        int multi_dof_d_factor_size { };
        // Number of topological tree levels (max root-to-leaf path length + 1),
        // filled by DeviceModel from TreeSchedule for cooperative regime selection.
        int tree_num_levels { 1 };

        ARTICULUS_HD bool has_joint_dynamics() const
        {
            return armature != nullptr || damping != nullptr || friction != nullptr;
        }

        // The robot whose per-robot parameters row `row` reads.
        ARTICULUS_HD int parameter_robot(int row) const
        {
            return parameter_group == 1 ? row : row / parameter_group;
        }

        ARTICULUS_HD T joint_armature(int coordinate, int robot) const
        {
            robot = parameter_robot(robot);
            return armature != nullptr
                ? armature[static_cast<std::size_t>(robot) * armature_stride + coordinate]
                : T(0);
        }

        // D v + F v / sqrt(v^2 + s^2).
        ARTICULUS_HD T joint_passive_torque(int coordinate, int robot, T velocity) const
        {
            robot = parameter_robot(robot);
            T result = T(0);
            if (damping != nullptr) {
                result += damping[static_cast<std::size_t>(robot) * damping_stride + coordinate]
                    * velocity;
            }
            if (friction != nullptr) {
                const std::size_t index
                    = static_cast<std::size_t>(robot) * friction_stride + coordinate;
                const T scale = friction_velocity[index];
                result += friction[index] * velocity
                    / articulus::math::sqrt(velocity * velocity + scale * scale);
            }
            return result;
        }

        // D + F s^2 / (v^2 + s^2)^(3/2), the derivative of joint_passive_torque.
        ARTICULUS_HD T joint_passive_slope(int coordinate, int robot, T velocity) const
        {
            robot = parameter_robot(robot);
            T result = T(0);
            if (damping != nullptr) {
                result += damping[static_cast<std::size_t>(robot) * damping_stride + coordinate];
            }
            if (friction != nullptr) {
                const std::size_t index
                    = static_cast<std::size_t>(robot) * friction_stride + coordinate;
                const T scale = friction_velocity[index];
                const T squared = velocity * velocity + scale * scale;
                result
                    += friction[index] * scale * scale / (squared * articulus::math::sqrt(squared));
            }
            return result;
        }

        ARTICULUS_HD std::size_t inertia_index(int body, int robot) const
        {
            return static_cast<std::size_t>(parameter_robot(robot)) * inertia_stride + body;
        }

        ARTICULUS_HD std::size_t tolerance_index(int body, int robot) const
        {
            return static_cast<std::size_t>(parameter_robot(robot)) * tolerance_stride + body;
        }

        ARTICULUS_HD const SpatialTransform<T>& xtree_of(int body, int robot) const
        {
            return Xtree[static_cast<std::size_t>(parameter_robot(robot)) * xtree_stride + body];
        }

        ARTICULUS_HD Vec3<T> gravity_of(int robot) const
        {
            return robot_gravity != nullptr ? robot_gravity[parameter_robot(robot)] : gravity;
        }
    };

    namespace detail
    {

        // The checks of Model::with_inertia and of the per-robot uploads.
        template <class T>
        void check_body_inertia(const SpatialInertia<T>& inertia, bool check_physical = true)
        {
            bool finite = std::isfinite(inertia.mass) && std::isfinite(inertia.center.x)
                && std::isfinite(inertia.center.y) && std::isfinite(inertia.center.z);
            for (int entry = 0; entry < 9; ++entry) {
                finite = finite && std::isfinite(inertia.inertia_com.v[entry]);
            }
            if (!finite) {
                throw std::invalid_argument("Articulus body inertia must be finite");
            }
            if (inertia.mass < T(0)) {
                throw std::invalid_argument("Articulus body mass must not be negative");
            }
            // The batched backends store the upper triangle only (CompactInertia).
            const Mat3<T>& I = inertia.inertia_com;
            T scale = T(0);
            for (int entry = 0; entry < 9; ++entry) {
                scale = std::max(scale, std::abs(I.v[entry]));
            }
            const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon()) * scale;
            if (std::abs(I.v[1] - I.v[3]) > tolerance || std::abs(I.v[2] - I.v[6]) > tolerance
                || std::abs(I.v[5] - I.v[7]) > tolerance) {
                throw std::invalid_argument("Articulus body inertia must be symmetric");
            }
            if (!check_physical) {
                return;
            }
            // Closed-form eigenvalues of a 3x3 symmetric matrix (Cardano/trigonometric form).
            const double a = static_cast<double>(I.v[0]);
            const double b = static_cast<double>(I.v[4]);
            const double c = static_cast<double>(I.v[8]);
            const double d = 0.5 * (static_cast<double>(I.v[1]) + static_cast<double>(I.v[3]));
            const double e = 0.5 * (static_cast<double>(I.v[2]) + static_cast<double>(I.v[6]));
            const double f = 0.5 * (static_cast<double>(I.v[5]) + static_cast<double>(I.v[7]));
            const double q = (a + b + c) / 3.0;
            const double p1 = d * d + e * e + f * f;
            double eig_min = 0.0;
            double eig_max = 0.0;
            if (p1 == 0.0) {
                eig_min = std::min({ a, b, c });
                eig_max = std::max({ a, b, c });
            } else {
                const double a_q = a - q;
                const double b_q = b - q;
                const double c_q = c - q;
                const double p2 = a_q * a_q + b_q * b_q + c_q * c_q + 2.0 * p1;
                const double p = std::sqrt(p2 / 6.0);
                const double b00 = a_q / p;
                const double b11 = b_q / p;
                const double b22 = c_q / p;
                const double b01 = d / p;
                const double b02 = e / p;
                const double b12 = f / p;
                const double detB = b00 * (b11 * b22 - b12 * b12)
                    - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
                const double r = std::clamp(0.5 * detB, -1.0, 1.0);
                const double phi = std::acos(r) / 3.0;
                constexpr double two_pi_over_3 = 2.0943951023931954923;
                eig_max = q + 2.0 * p * std::cos(phi);
                eig_min = q + 2.0 * p * std::cos(phi + two_pi_over_3);
            }
            const double phys_scale
                = std::max({ 1.0, std::abs(a + b + c), static_cast<double>(scale) });
            const double phys_tol = std::max(
                1e-6, std::sqrt(static_cast<double>(std::numeric_limits<T>::epsilon())))
                * phys_scale;
            if (eig_min < -phys_tol) {
                throw std::invalid_argument(
                    "Articulus body inertia must be positive semi-definite");
            }
            if (2.0 * eig_max > (a + b + c) + phys_tol) {
                throw std::invalid_argument(
                    "Articulus body inertia violates the triangle inequality");
            }
        }

        // A fixed placement (a joint's child-to-parent transform at zero, a frame's): finite,
        // with a proper rotation (orthonormal to a loose tolerance, determinant +1).
        template <class T> void check_placement(const SpatialTransform<T>& X, const char* what)
        {
            bool finite = std::isfinite(X.r.x) && std::isfinite(X.r.y) && std::isfinite(X.r.z);
            for (int entry = 0; entry < 9; ++entry) {
                finite = finite && std::isfinite(X.E.v[entry]);
            }
            if (!finite) {
                throw std::invalid_argument(std::string(what) + " must be finite");
            }
            const Mat3<T> gram = X.E.transpose() * X.E;
            const T tolerance = T(64) * math::constants<T>::sqrt_epsilon;
            bool orthonormal = X.E.determinant() > T(0);
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    const T expected = row == col ? T(1) : T(0);
                    orthonormal = orthonormal && std::abs(gram(row, col) - expected) <= tolerance;
                }
            }
            if (!orthonormal) {
                throw std::invalid_argument(std::string(what) + " must have a proper rotation");
            }
        }

        // Every column of a joint's motion subspace is nonzero: a zero axis normalizes to zero
        // (Vec3::normalized) and would leave the joint without motion.
        template <class T> void check_joint_axes(const JointModelView<T>& joint)
        {
            for (int column = 0; column < joint.nv(); ++column) {
                const SpatialMotion<T> subspace = joint.motion_subspace(column);
                if (subspace.angular.squared_norm() == T(0)
                    && subspace.linear.squared_norm() == T(0)) {
                    throw std::invalid_argument("Articulus joint axis must not be zero");
                }
            }
        }

        // The tree-layout view of `model` (mimic joints as ordinary joints,
        // nmimic == 0). Returns `model` itself when it has no mimic joints.
        template <class T> ModelView<T> tree_view(ModelView<T> model)
        {
            if (model.nmimic > 0) {
                model.nq = model.tree_nq;
                model.nv = model.tree_nv;
                // These are per public coordinate: the mimic paths add them to the public result.
                model.armature = nullptr;
                model.damping = nullptr;
                model.friction = nullptr;
                model.friction_velocity = nullptr;
                model.q_index = model.tree_q_index;
                model.v_index = model.tree_v_index;
                model.joint_nq = model.tree_joint_nq;
                model.joint_nv = model.tree_joint_nv;
                model.parent_v_index = model.tree_parent_v_index;
                model.parent_dimension = model.tree_parent_dimension;
                model.ancestor_column_offset = model.tree_ancestor_column_offset;
                model.ancestor_columns = model.tree_ancestor_columns;
                model.coordinate_parent = nullptr;
                model.nmimic = 0;
            }
            return model;
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Static articulated-body model and its precomputed metadata.
     *
     * A model owns the body tree, fixed transforms, joints, inertias, frames,
     * coordinate layouts, limits, and gravity. Add the root first and then
     * append children in topological order. After a `Workspace<T>` or device
     * model has been created, do not mutate the model's topology.
     *
     * @tparam T Scalar type, normally `float` or `double`.
     *
     * @details
     * The model is *immutable algorithm metadata*: everything independent of
     * @f$q,v,a,\tau@f$. Values that change during a call live in the `Workspace`.
     *
     * @par Structure and invariants
     * - Body @f$0@f$ is the fixed universe and has no parent; every other parent index is
     *   smaller than its child's, so a forward recursion is an increasing loop and a
     *   backward recursion a decreasing loop.
     * - Body @f$i@f$ owns a joint (possibly fixed), a fixed placement
     *   @f${}^{p(i)}T_i^{\mathrm{tree}}@f$ of its frame at zero configuration, and a link
     *   inertia given by mass @f$m@f$, center of mass @f$c@f$ and rotational inertia
     *   @f$I_C@f$ about the center (all in the body frame).
     * - The body frame **is the joint frame**: the joint axis/pivot, the placement and
     *   the inertia are all expressed in it.
     * - `q_index(i)` / `v_index(i)` give the joint's offsets into the flat configuration
     *   (@f$n_q@f$) and tangent (@f$n_v@f$) arrays, `-1` for fixed joints; offsets are
     *   contiguous in insertion order.
     * - Registered *frames* are extra fixed coordinate systems on a body; they add no
     *   degrees of freedom.
     *
     * @math
     * Fixed placement and joint compose as
     * @f${}^{p(i)}T_i(q_i)={}^{p(i)}T_i^{\mathrm{tree}}\,g_i(q_i)@f$; the corresponding
     * motion transform used by the dynamics is
     * @f${}^{i}X_{p(i)}={}^{i}X^{J}_{i'}(q_i)\,{}^{i'}X^{\mathrm{tree}}_{p(i)}@f$.
     *
     * @impl
     * Adding a body precomputes what the hot loops need so they never recompute it: coordinate
     * offsets, the parent's offset/dimension, the joint's motion-subspace columns and their
     * sparsity kind (angular-only / linear-only / general, used to halve dot products), the
     * @f$6\times6@f$ inertia matrix, per-body ancestor coordinate lists (root path, own
     * columns last), and a per-body floor on the joint-space inertia
     * @f$128\,\epsilon\,(\text{bound on the unreduced subtree inertia})@f$ used by ABA's
     * positivity check.
     *
     * @failure Structural errors always throw (`std::logic_error` for a second root,
     * `std::out_of_range` for an invalid parent, `std::invalid_argument` for duplicate/empty
     * names, non-finite gravity, or invalid limits); a rejected call leaves the model unchanged.
     *
     * @hint Build large models once and share them; `Model::cast<U>()` produces a model in another
     * scalar type (e.g. `float` for CUDA batches) with identical topology.
     */
    // clang-format on
    template <class T> class Model
    {
    public:
        // clang-format off
        /** @brief Construct an empty model; call `add_root()` before adding bodies. */
        // clang-format on
        Model() = default;

        // clang-format off
        /**
         * @brief Add the fixed universe at body index zero.
         * @param name Unique body name for the universe.
         * @param root_inertia Optional inertia associated with the universe.
         * @return The new body index, always zero for the first root.
         * @throws std::logic_error If a root already exists.
         */
        // clang-format on
        int add_root(std::string name = "universe",
            const SpatialInertia<T>& root_inertia = SpatialInertia<T> { })
        {
            if (!parent_.empty()) {
                throw std::logic_error("Articulus models may only have one root");
            }
            return add_body_internal(std::move(name), -1, JointModel<T>::fixed().view(),
                SpatialTransform<T>::identity(), root_inertia, JointInfo<T> { });
        }

        // clang-format off
        /**
         * @brief Add the fixed universe and a physical free-floating SE(3) base.
         *
         * The universe remains body zero and the returned index is the physical
         * base. The base contributes seven configuration and six tangent
         * coordinates.
         */
        // clang-format on
        int add_free_floating_base(std::string name = "base",
            const SpatialInertia<T>& base_inertia = SpatialInertia<T> { },
            JointInfo<T> joint_info = JointInfo<T> { }, bool validate_physical = true)
        {
            if (!parent_.empty()) {
                throw std::logic_error("Articulus models may only have one root");
            }
            // Everything add_body checks, before the universe goes in: a rejected call leaves the
            // model unchanged.
            if (name.empty() || name == "universe") {
                throw std::invalid_argument(name.empty() ? "Articulus body name must not be empty"
                                                         : "Duplicate Articulus body: " + name);
            }
            detail::check_body_inertia(base_inertia, validate_physical);
            validate_joint_info(JointModel<T>::se3().view(), joint_info);
            const int universe = add_root();
            return add_body(std::move(name), universe, JointModel<T>::se3(), SE3<T>::identity(),
                base_inertia, std::move(joint_info), validate_physical);
        }

        // clang-format off
        /**
         * @brief Append a body with an owning joint model.
         *
         * @param name Unique, non-empty body name.
         * @param parent Index of an already-added parent body.
         * @param joint Joint that connects the new body to its parent.
         * @param child_to_parent_at_zero Pose @f${}^{p}T_i^{\mathrm{tree}}@f$ of the new body's
         *        frame relative to the parent frame when the joint coordinates are zero.
         * @param inertia Link inertia (mass, COM in the body frame, rotational inertia about the COM).
         * @param joint_info Optional name, limits, damping, friction, and effort metadata.
         * @return The new body's index.
         * @throws std::out_of_range If `parent` is not an existing body.
         * @throws std::invalid_argument For a duplicate/empty name or invalid joint metadata.
         *
         * `child_to_parent_at_zero` is the body's pose relative to its parent
         * before the joint coordinates are applied. The parent must already be
         * present, so body indices are topologically ordered.
         *
         * @math The joint acts *after* the placement: @f${}^{p}T_i(q)={}^{p}T_i^{\mathrm{tree}}\,g_i(q)@f$,
         * with e.g. @f$g_{\mathrm{rev}}(q)=(\mathrm{Exp}(q\hat a),0)@f$ for a revolute joint about the
         * unit axis @f$\hat a@f$ *in the body frame*. For a URDF-style joint the body frame is
         * the child-link frame at the joint origin.
         * @hint Inertias must satisfy the physical triangle inequalities and the joint-space inertia
         * of every actuated joint must be positive; a massless body on an actuated joint makes
         * ABA/`inverse_mass_matrix` ill-posed (detected when validation is enabled).
         */
        // clang-format on
        int add_body(std::string name, int parent, const JointModel<T>& joint,
            const SE3<T>& child_to_parent_at_zero,
            const SpatialInertia<T>& inertia = SpatialInertia<T> { },
            JointInfo<T> joint_info = JointInfo<T> { }, bool validate_physical = true)
        {
            if (parent < 0 || parent >= num_bodies()) {
                throw std::out_of_range("Articulus joint parent is not a valid body");
            }
            return add_body_internal(std::move(name), parent, joint.view(),
                SpatialTransform<T>::from_pose(child_to_parent_at_zero), inertia,
                std::move(joint_info), -1, T(1), T(0), validate_physical);
        }

        // clang-format off
        /** @copydoc Model::add_body(std::string, int, const JointModel<T>&, const SE3<T>&, const SpatialInertia<T>&, JointInfo<T>) */
        // clang-format on
        int add_body(std::string name, int parent, const JointModelView<T>& joint,
            const SE3<T>& child_to_parent_at_zero,
            const SpatialInertia<T>& inertia = SpatialInertia<T> { },
            JointInfo<T> joint_info = JointInfo<T> { }, bool validate_physical = true)
        {
            if (parent < 0 || parent >= num_bodies()) {
                throw std::out_of_range("Articulus joint parent is not a valid body");
            }
            return add_body_internal(std::move(name), parent, joint,
                SpatialTransform<T>::from_pose(child_to_parent_at_zero), inertia,
                std::move(joint_info), -1, T(1), T(0), validate_physical);
        }

        // clang-format off
        /** @brief Append a body from a concrete built-in joint value. */
        // clang-format on
        template <class Joint>
        int add_body(std::string name, int parent, const Joint& joint,
            const SE3<T>& child_to_parent_at_zero,
            const SpatialInertia<T>& inertia = SpatialInertia<T> { },
            JointInfo<T> joint_info = JointInfo<T> { }, bool validate_physical = true)
        {
            return add_body(std::move(name), parent, JointModel<T> { joint },
                child_to_parent_at_zero, inertia, std::move(joint_info), validate_physical);
        }

        // clang-format off
        /**
         * @brief Append a *mimic* body whose joint coordinate is slaved to another joint.
         *
         * The body is connected to `parent` by the scalar joint `joint` (revolute, continuous,
         * or prismatic), but that joint has **no coordinates of its own**: its position is
         * @f$q=\kappa\,q_s+\beta@f$ with @f$q_s@f$ the coordinate of `source_body`. The public
         * dimensions `nq()`, `nv()` and the layout of `q`, `v`, `a`, `tau` therefore exclude it.
         * Algorithms that support mimic joints evaluate the body at the implied position and
         * fold its motion and force into the source's coordinate. Use
         * `mimic_positions`, `mimic_velocities`, and `mimic_accelerations` to read the implied
         * values.
         *
         * @param name Unique, non-empty body name.
         * @param parent Index of an already-added parent body.
         * @param joint Scalar joint that connects the new body to its parent.
         * @param child_to_parent_at_zero Pose of the new body's frame relative to the parent frame
         *        when the joint coordinate is zero.
         * @param source_body Existing body whose scalar joint drives this one. It may itself be a
         *        mimic body; the chain is resolved to the underlying independent joint.
         * @param multiplier @f$\kappa@f$ (any finite value, including zero or negative).
         * @param offset @f$\beta@f$, in joint units.
         * @param inertia Link inertia (mass, COM in the body frame, rotational inertia about the COM).
         * @param joint_info Optional name, limits, damping, friction, and effort metadata.
         * @throws std::invalid_argument If `joint` or the resolved source is not a scalar
         *         (one-coordinate) joint, or `multiplier`/`offset` is not finite.
         * @throws std::out_of_range If `source_body` is not an existing body.
         * @return The new body's index. The source always has a smaller index.
         *
         * @hint Supported by every algorithm (kinematics, Jacobians, RNEA, CRBA, ABA,
         * `inverse_mass_matrix`, and the derivatives) on the scalar CPU, SIMD, and CUDA backends.
         */
        // clang-format on
        int add_mimic_body(std::string name, int parent, const JointModel<T>& joint,
            const SE3<T>& child_to_parent_at_zero, int source_body, T multiplier, T offset,
            const SpatialInertia<T>& inertia = SpatialInertia<T> { },
            JointInfo<T> joint_info = JointInfo<T> { }, bool validate_physical = true)
        {
            return add_mimic_body(std::move(name), parent, joint.view(), child_to_parent_at_zero,
                source_body, multiplier, offset, inertia, std::move(joint_info), validate_physical);
        }

        // clang-format off
        /** @copydoc Model::add_mimic_body(std::string, int, const JointModel<T>&, const SE3<T>&, int, T, T, const SpatialInertia<T>&, JointInfo<T>) */
        // clang-format on
        int add_mimic_body(std::string name, int parent, const JointModelView<T>& joint,
            const SE3<T>& child_to_parent_at_zero, int source_body, T multiplier, T offset,
            const SpatialInertia<T>& inertia = SpatialInertia<T> { },
            JointInfo<T> joint_info = JointInfo<T> { }, bool validate_physical = true)
        {
            if (parent < 0 || parent >= num_bodies()) {
                throw std::out_of_range("Articulus joint parent is not a valid body");
            }
            if (source_body < 0 || source_body >= num_bodies()) {
                throw std::out_of_range("Articulus mimic source is not a valid body");
            }
            if (!std::isfinite(multiplier) || !std::isfinite(offset)) {
                throw std::invalid_argument("Articulus mimic multiplier and offset must be finite");
            }
            if (joint.nq() != 1 || joint.nv() != 1) {
                throw std::invalid_argument("Articulus mimic joints must be scalar joints");
            }
            const std::size_t source = static_cast<std::size_t>(source_body);
            T resolved_multiplier = multiplier;
            T resolved_offset = offset;
            int resolved_source = source_body;
            if (mimic_source_[source] >= 0) {
                // q_m = k1 q_s + b1 and q_s = k2 q_r + b2 give q_m = k1 k2 q_r + k1 b2 + b1.
                resolved_source = mimic_source_[source];
                resolved_offset = multiplier * mimic_offset_[source] + offset;
                resolved_multiplier = multiplier * mimic_multiplier_[source];
            } else if (joint_nq_[source] != 1 || joint_nv_[source] != 1) {
                throw std::invalid_argument("Articulus mimic source must be a scalar joint");
            }
            const int index = add_body_internal(std::move(name), parent, joint,
                SpatialTransform<T>::from_pose(child_to_parent_at_zero), inertia,
                std::move(joint_info), resolved_source, resolved_multiplier, resolved_offset,
                validate_physical);
            register_mimic_cluster(index, resolved_source, resolved_multiplier);
            return index;
        }

        // clang-format off
        /**
         * @brief A copy of this model with another world gravity vector.
         *
         * A `Model` does not change once it is in use, so a different gravity, for every robot, is
         * a new model. Different values per robot of a batch are `upload_gravity` on the batch.
         *
         * @throws std::invalid_argument When `gravity` is not finite.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_gravity(const Vec3<T>& gravity) const
        {
            detail::check_finite_vector(gravity, "gravity");
            Model<T> result(*this);
            result.gravity_ = gravity;
            return result;
        }

        // clang-format off
        /**
         * @brief A copy of this model with the inertia of one body replaced.
         *
         * Everything derived from the inertias is recomputed. Build a new `Workspace` or
         * `DeviceModel` for the copy. Different values per robot of a batch are `upload_inertias`
         * on the batch.
         *
         * @throws std::out_of_range When `body` is not a body of the model.
         * @throws std::invalid_argument When the inertia is not finite or its mass is negative.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_inertia(
            int body, const SpatialInertia<T>& inertia, bool validate_physical = true) const
        {
            if (body < 0 || body >= num_bodies()) {
                throw std::out_of_range("Articulus body index is out of range");
            }
            detail::check_body_inertia(inertia, validate_physical);
            T old_mass { };
            for (int index = 1; index < num_bodies(); ++index) {
                old_mass += inertia_[static_cast<std::size_t>(index)].mass;
            }
            if (old_mass > T(0) && body >= 1) {
                const T new_mass
                    = old_mass - inertia_[static_cast<std::size_t>(body)].mass + inertia.mass;
                if (!(new_mass > T(0))) {
                    throw std::invalid_argument("Articulus model total mass must be positive");
                }
            }
            Model<T> result(*this);
            result.inertia_[static_cast<std::size_t>(body)] = inertia;
            result.rebuild_inertia_data();
            return result;
        }

        // clang-format off
        /**
         * @brief A copy of this model with every body's inertia replaced (`num_bodies()` entries).
         * @see with_inertia
         * @throws std::invalid_argument When the size is wrong, an inertia is not finite, or a
         * mass is negative.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_inertias(
            const std::vector<SpatialInertia<T>>& inertias, bool validate_physical = true) const
        {
            if (inertias.size() != inertia_.size()) {
                throw std::invalid_argument("Articulus inertias need one entry per body");
            }
            for (const SpatialInertia<T>& inertia : inertias) {
                detail::check_body_inertia(inertia, validate_physical);
            }
            T old_mass { };
            T new_mass { };
            for (int index = 1; index < num_bodies(); ++index) {
                old_mass += inertia_[static_cast<std::size_t>(index)].mass;
                new_mass += inertias[static_cast<std::size_t>(index)].mass;
            }
            if (old_mass > T(0) && !(new_mass > T(0))) {
                throw std::invalid_argument("Articulus model total mass must be positive");
            }
            Model<T> result(*this);
            result.inertia_ = inertias;
            result.rebuild_inertia_data();
            return result;
        }

        // clang-format off
        /**
         * @brief A copy of this model with one body's fixed joint placement replaced.
         *
         * @param body Body index.
         * @param child_to_parent_at_zero Child-to-parent pose @f${}^{P}T_C^0@f$ at zero joint
         * position.
         * @throws std::out_of_range When `body` is not a body of the model.
         * @throws std::invalid_argument When the placement is not finite or its rotation is not
         * proper.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_placement(int body, const SE3<T>& child_to_parent_at_zero) const
        {
            if (body < 0 || body >= num_bodies()) {
                throw std::out_of_range("Articulus body index is out of range");
            }
            const SpatialTransform<T> xtree
                = SpatialTransform<T>::from_pose(child_to_parent_at_zero);
            detail::check_placement(xtree, "Articulus joint placement");
            Model<T> result(*this);
            result.Xtree_[static_cast<std::size_t>(body)] = xtree;
            result.rebuild_inertia_data();
            return result;
        }

        // clang-format off
        /**
         * @brief A copy of this model with every body's fixed joint placement replaced
         * (`num_bodies()` entries).
         * @see with_placement
         * @throws std::invalid_argument When the size is wrong, a placement is not finite, or a
         * rotation is not proper.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_placements(const std::vector<SE3<T>>& placements) const
        {
            if (placements.size() != Xtree_.size()) {
                throw std::invalid_argument("Articulus placements need one entry per body");
            }
            std::vector<SpatialTransform<T>> xtrees;
            xtrees.reserve(placements.size());
            for (const SE3<T>& pose : placements) {
                const SpatialTransform<T> xtree = SpatialTransform<T>::from_pose(pose);
                detail::check_placement(xtree, "Articulus joint placement");
                xtrees.push_back(xtree);
            }
            Model<T> result(*this);
            result.Xtree_ = std::move(xtrees);
            result.rebuild_inertia_data();
            return result;
        }

        /** @brief Fixed child-to-parent placement @f${}^{P}T_C^0@f$ of one body at zero joint
         * position. */
        SE3<T> placement(int body) const
        {
            if (body < 0 || body >= num_bodies()) {
                throw std::out_of_range("Articulus body index is out of range");
            }
            return Xtree_[static_cast<std::size_t>(body)].to_pose();
        }

        /** @brief Fixed child-to-parent placements @f${}^{P}T_C^0@f$ of every body at zero joint
         * position. */
        std::vector<SE3<T>> placements() const
        {
            std::vector<SE3<T>> result;
            result.reserve(Xtree_.size());
            for (const SpatialTransform<T>& xtree : Xtree_) {
                result.push_back(xtree.to_pose());
            }
            return result;
        }

        // clang-format off
        /**
         * @brief A copy of this model with rotor inertia on its joints: `armature[i]` is added to
         * entry `(i, i)` of the mass matrix.
         *
         * All robots of a batch share these values at no per-robot cost. Different values per robot
         * are `upload_armature` on the batch.
         *
         * @param armature `nv()` values.
         * @throws std::invalid_argument When the size is wrong or a value is negative or not finite.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_armature(std::vector<T> armature) const
        {
            check_joint_dynamics(armature, "armature");
            Model<T> result(*this);
            result.armature_ = std::move(armature);
            return result;
        }

        // clang-format off
        /**
         * @brief A copy of this model with viscous joint friction: the torque needed for a motion
         * grows by `damping[i] * v[i]`, and ABA subtracts the same from its input.
         *
         * @param damping `nv()` values.
         * @throws std::invalid_argument When the size is wrong or a value is negative or not finite.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_damping(std::vector<T> damping) const
        {
            check_joint_dynamics(damping, "damping");
            Model<T> result(*this);
            result.damping_ = std::move(damping);
            return result;
        }

        // clang-format off
        /**
         * @brief A copy of this model with smooth Coulomb joint friction: the torque needed for a
         * motion grows by `friction[i] * v / sqrt(v * v + velocity_scale[i] * velocity_scale[i])`.
         *
         * A true sign function has no useful gradient, and it would stop forward dynamics from being
         * a function of the state. A smaller scale is closer to Coulomb friction but stiffer: the
         * largest slope is `friction / velocity_scale`.
         *
         * @param friction `nv()` values.
         * @param velocity_scale `nv()` positive values, in the units of the velocity.
         * @throws std::invalid_argument When a size is wrong, a friction is negative or not finite,
         * or a scale is not positive and finite.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_friction(
            std::vector<T> friction, std::vector<T> velocity_scale) const
        {
            check_joint_dynamics(friction, "friction");
            check_joint_dynamics(velocity_scale, "friction velocity scale", true);
            Model<T> result(*this);
            result.friction_ = std::move(friction);
            result.friction_velocity_ = std::move(velocity_scale);
            return result;
        }

        /** @brief `with_friction` with one velocity scale for every coordinate. */
        [[nodiscard]] Model<T> with_friction(std::vector<T> friction, T velocity_scale) const
        {
            return with_friction(
                std::move(friction), std::vector<T>(static_cast<std::size_t>(nv_), velocity_scale));
        }

        // clang-format off
        /**
         * @brief A copy of this model that applies the damping and friction of its joint metadata
         * (`joint_info()`, for example from a URDF `<dynamics>` tag), which are otherwise only
         * descriptive. Joints without a value get zero.
         *
         * @param friction_velocity_scale See `with_friction`; used only if a joint has friction.
         */
        // clang-format on
        [[nodiscard]] Model<T> with_joint_info_dynamics(T friction_velocity_scale) const
        {
            const std::size_t count = static_cast<std::size_t>(nv_);
            std::vector<T> damping(count, T(0));
            std::vector<T> friction(count, T(0));
            bool any_damping = false;
            bool any_friction = false;
            for (int body = 0; body < num_bodies(); ++body) {
                const JointInfo<T>& info = joint_info_[static_cast<std::size_t>(body)];
                const int first = v_index_[static_cast<std::size_t>(body)];
                for (int column = 0;
                    first >= 0 && column < joint_nv_[static_cast<std::size_t>(body)]; ++column) {
                    if (info.has_damping) {
                        damping[static_cast<std::size_t>(first + column)] = info.damping;
                        any_damping = true;
                    }
                    if (info.has_friction) {
                        friction[static_cast<std::size_t>(first + column)] = info.friction;
                        any_friction = true;
                    }
                }
            }
            Model<T> result(*this);
            if (any_damping) {
                result = result.with_damping(std::move(damping));
            }
            if (any_friction) {
                result = result.with_friction(std::move(friction), friction_velocity_scale);
            }
            return result;
        }

        /** @brief The model's armature, `nv()` values, or empty when unset. */
        const std::vector<T>& armature() const { return armature_; }
        /** @brief The model's damping, `nv()` values, or empty when unset. */
        const std::vector<T>& damping() const { return damping_; }
        /** @brief The model's friction, `nv()` values, or empty when unset. */
        const std::vector<T>& friction() const { return friction_; }
        /** @brief The model's friction velocity scales, `nv()` values, or empty when unset. */
        const std::vector<T>& friction_velocity() const { return friction_velocity_; }

        // clang-format off
        /**
         * @brief The ABA positivity floor per body for another set of inertias (see `ModelView`).
         *
         * Reads `inertia[body * inertia_stride]` and writes `tolerance[body * tolerance_stride]`,
         * so one robot of a body-major batch array can be used in place.
         */
        // clang-format on
        void joint_inertia_tolerances(const SpatialInertia<T>* inertia, std::size_t inertia_stride,
            T* tolerance, std::size_t tolerance_stride) const
        {
            joint_inertia_tolerances(
                inertia, inertia_stride, nullptr, 0, tolerance, tolerance_stride);
        }

        // clang-format off
        /**
         * @brief The ABA positivity floor per body for another set of inertias and/or placements.
         *
         * When `xtree` is null, the model's own `Xtree()` link offsets are used.
         */
        // clang-format on
        void joint_inertia_tolerances(const SpatialInertia<T>* inertia, std::size_t inertia_stride,
            const SpatialTransform<T>* xtree, std::size_t xtree_stride, T* tolerance,
            std::size_t tolerance_stride) const
        {
            const std::size_t count = parent_.size();
            std::vector<T> scales(3 * count, T(0));
            T* angular = scales.data();
            T* cross = angular + count;
            T* linear = cross + count;
            for (int index = 0; index < num_bodies(); ++index) {
                accumulate_joint_inertia_scale(index, inertia[index * inertia_stride], angular,
                    cross, linear, tolerance, tolerance_stride, xtree, xtree_stride);
            }
        }

        /** @brief Values per body of `joint_inertia_tolerance_geometry`. */
        static constexpr int joint_inertia_tolerance_geometry_words = 15;

        // clang-format off
        /**
         * @brief The tree data `joint_inertia_tolerances` reads, for computing the floors elsewhere
         * (the CUDA batch's device-side inertia uploads).
         *
         * Per body, `joint_inertia_tolerance_geometry_words` values: the parent (-1 for the root),
         * the joint's column count, the norm of the body's offset from its parent, then each
         * column's angular and linear subspace norms (zero past the count). A floor is
         * `joint_inertia_tolerance_scale()` times the largest column scale.
         */
        // clang-format on
        std::vector<T> joint_inertia_tolerance_geometry() const
        {
            const std::size_t words = joint_inertia_tolerance_geometry_words;
            std::vector<T> geometry(parent_.size() * words, T(0));
            for (std::size_t body = 0; body < parent_.size(); ++body) {
                T* entry = geometry.data() + body * words;
                entry[0] = static_cast<T>(parent_[body]);
                entry[1] = static_cast<T>(tree_joint_nv_[body]);
                entry[2] = Xtree_[body].r.norm();
                for (int column = 0; column < tree_joint_nv_[body]; ++column) {
                    const SpatialMotion<T>& subspace
                        = joint_subspaces_[body * 6 + static_cast<std::size_t>(column)];
                    entry[3 + 2 * column] = subspace.angular.norm();
                    entry[4 + 2 * column] = subspace.linear.norm();
                }
            }
            return geometry;
        }

        /** @brief The factor of a floor's column scale (see `joint_inertia_tolerance_geometry`). */
        static constexpr T joint_inertia_tolerance_scale()
        {
            return joint_inertia_tolerance_factor * math::constants<T>::epsilon;
        }

        // clang-format off
        /** @brief Number of body entries, including the fixed universe. */
        // clang-format on
        int num_bodies() const { return static_cast<int>(parent_.size()); }
        // clang-format off
        /** @brief Number of registered fixed frames. */
        // clang-format on
        int num_frames() const { return static_cast<int>(frames_.size()); }
        // clang-format off
        /** @brief Total flat configuration dimension. */
        // clang-format on
        int nq() const { return nq_; }
        // clang-format off
        /** @brief Total flat tangent/velocity/acceleration dimension. */
        // clang-format on
        int nv() const { return nv_; }
        // clang-format off
        /** @brief Configuration dimension with mimic joints counted as ordinary coordinates (equals `nq()` without mimic joints). */
        // clang-format on
        int tree_nq() const { return tree_nq_; }
        // clang-format off
        /** @brief Tangent dimension with mimic joints counted as ordinary coordinates (equals `nv()` without mimic joints). */
        // clang-format on
        int tree_nv() const { return tree_nv_; }
        // clang-format off
        /** @brief Number of mimic bodies (joints without coordinates of their own). */
        // clang-format on
        int num_mimic_joints() const { return static_cast<int>(mimic_joints_.size()); }
        // clang-format off
        /** @brief Per body: the independent source body of a mimic joint, `-1` for every other body. */
        // clang-format on
        const std::vector<std::int32_t>& mimic_source() const { return mimic_source_; }
        // clang-format off
        /** @brief Per body: the mimic multiplier @f$\kappa@f$ (1 for bodies that are not mimic joints). */
        // clang-format on
        const std::vector<T>& mimic_multiplier() const { return mimic_multiplier_; }
        // clang-format off
        /** @brief Per body: the mimic offset @f$\beta@f$ (0 for bodies that are not mimic joints). */
        // clang-format on
        const std::vector<T>& mimic_offset() const { return mimic_offset_; }

        // clang-format off
        /** @brief Tree layout: per tree coordinate, the public coordinate it maps to and its multiplier (1 unless it is a mimic joint). */
        // clang-format on
        void tree_coordinate_map(std::vector<std::int32_t>& map, std::vector<T>& weight) const
        {
            map.assign(static_cast<std::size_t>(tree_nv_), 0);
            weight.assign(static_cast<std::size_t>(tree_nv_), T(1));
            for (int i = 0; i < nv_; ++i) {
                map[static_cast<std::size_t>(public_to_tree_v_[static_cast<std::size_t>(i)])] = i;
            }
            for (const MimicJoint<T>& mimic : mimic_joints_) {
                const std::size_t tree_coordinate
                    = static_cast<std::size_t>(tree_v_index_[static_cast<std::size_t>(mimic.body)]);
                map[tree_coordinate] = v_index_[static_cast<std::size_t>(mimic.source_body)];
                weight[tree_coordinate] = mimic.multiplier;
            }
        }

        // clang-format off
        /**
         * @brief The same model with every mimic joint replaced by an ordinary joint (its tree layout); a copy when there are none.
         *
         * With mimic joints, the copy has no armature, damping or friction: those are per public
         * coordinate, and the tree layout has more coordinates (the mimic backends add them to the
         * public result instead).
         */
        // clang-format on
        Model<T> independent_copy() const
        {
            if (mimic_joints_.empty()) {
                return *this;
            }
            Model<T> result;
            result.gravity_ = gravity_;
            for (int i = 0; i < num_bodies(); ++i) {
                if (i == 0) {
                    result.add_root(names_[static_cast<std::size_t>(i)], inertia_[0]);
                } else {
                    result.add_body(names_[static_cast<std::size_t>(i)],
                        parent_[static_cast<std::size_t>(i)],
                        joint_models_[static_cast<std::size_t>(i)],
                        Xtree_[static_cast<std::size_t>(i)].to_pose(),
                        inertia_[static_cast<std::size_t>(i)],
                        joint_info_[static_cast<std::size_t>(i)]);
                }
            }
            for (int i = 0; i < num_frames(); ++i) {
                result.add_frame(frame_names_[static_cast<std::size_t>(i)],
                    frames_[static_cast<std::size_t>(i)].parent_body,
                    frames_[static_cast<std::size_t>(i)].Xframe.to_pose());
            }
            return result;
        }

        // clang-format off
        /** @brief Mimic joints in body order: body, resolved independent source body, multiplier, offset. */
        // clang-format on
        const std::vector<MimicJoint<T>>& mimic_joints() const { return mimic_joints_; }

        // clang-format off
        /** @brief Name of a body. @throws std::out_of_range For an invalid index. */
        // clang-format on
        const std::string& body_name(int body) const
        {
            if (body < 0 || body >= num_bodies()) {
                throw std::out_of_range("Articulus body index is not valid");
            }
            return names_[static_cast<std::size_t>(body)];
        }

        // clang-format off
        /** @brief Find a body index by unique name. */
        // clang-format on
        int body_index(const std::string& name) const
        {
            const auto it = name_to_index_.find(name);
            if (it == name_to_index_.end()) {
                throw std::out_of_range("Unknown Articulus body: " + name);
            }
            return it->second;
        }

        // clang-format off
        /**
         * @brief Register a fixed frame attached to an existing body.
         *
         * The frame adds no coordinates or articulated body. The transform is
         * the frame pose relative to the parent body at every configuration.
         *
         * @math @f${}^{W}T_F={}^{W}T_B\,{}^{B}T_F@f$; velocities and accelerations of the frame follow from
         * the fixed motion transform, @f${}^{F}V_F={}^{F}X_B\,{}^{B}V_B@f$.
         * @hint Use frames for end effectors, sensors, and contact points; they are cheaper than bodies
         * and are queried individually (`frame_velocity`, `frame_jacobian`) in @f$O(1)@f$/@f$O(L)@f$.
         */
        // clang-format on
        int add_frame(
            std::string name, int parent_body, const SE3<T>& frame_to_body = SE3<T>::identity())
        {
            if (name.empty()) {
                throw std::invalid_argument("Articulus frame name must not be empty");
            }
            if (parent_body < 0 || parent_body >= num_bodies()) {
                throw std::out_of_range("Articulus frame parent is not a valid body");
            }
            if (name_to_index_.find(name) != name_to_index_.end()
                || frame_name_to_index_.find(name) != frame_name_to_index_.end()) {
                throw std::invalid_argument("Duplicate Articulus frame: " + name);
            }
            const SpatialTransform<T> placement = SpatialTransform<T>::from_pose(frame_to_body);
            detail::check_placement(placement, "Articulus frame placement");
            const int index = num_frames();
            frames_.push_back({ parent_body, placement });
            frame_names_.push_back(std::move(name));
            frame_name_to_index_[frame_names_.back()] = index;
            return index;
        }

        // clang-format off
        /** @brief Name of a registered frame. @throws std::out_of_range For an invalid index. */
        // clang-format on
        const std::string& frame_name(int frame) const
        {
            if (frame < 0 || frame >= num_frames()) {
                throw std::out_of_range("Articulus frame index is not valid");
            }
            return frame_names_[static_cast<std::size_t>(frame)];
        }

        // clang-format off
        /** @brief Find a registered frame index by unique name. */
        // clang-format on
        int frame_index(const std::string& name) const
        {
            const auto it = frame_name_to_index_.find(name);
            if (it == frame_name_to_index_.end()) {
                throw std::out_of_range("Unknown Articulus frame: " + name);
            }
            return it->second;
        }

        // clang-format off
        /** @brief Parent body index of every body (`-1` for the universe). */
        // clang-format on
        const std::vector<std::int32_t>& parent() const { return parent_; }
        // clang-format off
        /** @brief Non-owning joint description of every body (variant of the concrete joint types). */
        // clang-format on
        const std::vector<JointModelView<T>>& joint_models() const { return joint_models_; }
        // clang-format off
        /** @brief Name, limits, damping, friction, and effort metadata of every body's joint. */
        // clang-format on
        const std::vector<JointInfo<T>>& joint_info() const { return joint_info_; }

        const JointInfo<T>& joint_info(int body) const
        {
            if (body < 0 || body >= num_bodies()) {
                throw std::out_of_range("Articulus joint body index is not valid");
            }
            return joint_info_[body];
        }

        // clang-format off
        /** @brief Fixed motion transform @f${}^{i'}X^{\mathrm{tree}}_{p(i)}@f$ of every body at zero configuration. */
        // clang-format on
        const std::vector<SpatialTransform<T>>& Xtree() const { return Xtree_; }
        // clang-format off
        /** @brief Link inertia of every body: mass, COM, and rotational inertia about the COM, in the body frame. */
        // clang-format on
        const std::vector<SpatialInertia<T>>& inertia() const { return inertia_; }
        // clang-format off
        /** @brief Offset of each joint in the flat configuration `q` (`-1` for fixed joints). */
        // clang-format on
        const std::vector<std::int32_t>& q_index() const { return q_index_; }
        // clang-format off
        /** @brief Offset of each joint in the flat tangent arrays `v`, `a`, `tau` (`-1` for fixed joints). */
        // clang-format on
        const std::vector<std::int32_t>& v_index() const { return v_index_; }
        // clang-format off
        /** @brief Each body's parent's `v` offset (precomputed to avoid a dependent load in hot loops). */
        // clang-format on
        const std::vector<std::int32_t>& parent_v_index() const { return parent_v_index_; }
        // clang-format off
        /** @brief Each body's parent's tangent dimension (0 for the root). */
        // clang-format on
        const std::vector<std::int32_t>& parent_dimension() const { return parent_dimension_; }

        /** @brief Each velocity coordinate's parent coordinate (see ModelView::coordinate_parent).
         */
        const std::vector<std::int32_t>& coordinate_parent() const
        {
            return mimic_joints_.empty() ? coordinate_parent_ : coordinate_chain_;
        }

        // clang-format off
        /** @brief CSR offsets into `ancestor_columns()`: body `i` owns `[offset[i], offset[i+1])`. */
        // clang-format on
        const std::vector<std::int32_t>& ancestor_column_offset() const
        {
            return ancestor_column_offset_;
        }

        // clang-format off
        /** @brief Tangent coordinates on every body's root path (own columns last); the structural sparsity of CRBA and the derivatives. */
        // clang-format on
        const std::vector<std::int32_t>& ancestor_columns() const { return ancestor_columns_; }

        // clang-format off
        /** @brief Per (body, column) classification of the motion subspace (angular-only, linear-only, general), used to shorten dot products. */
        // clang-format on
        const std::vector<SubspaceKind>& joint_subspace_kind() const
        {
            return joint_subspace_kind_;
        }

        // clang-format off
        /** @brief Lower position limit per configuration coordinate (`-max` when unbounded). */
        // clang-format on
        const std::vector<T>& lower_q_limits() const { return lower_q_limits_; }
        // clang-format off
        /** @brief Upper position limit per configuration coordinate (`+max` when unbounded). */
        // clang-format on
        const std::vector<T>& upper_q_limits() const { return upper_q_limits_; }
        // clang-format off
        /** @brief Velocity limit per tangent coordinate (`+max` when unbounded). */
        // clang-format on
        const std::vector<T>& velocity_limits() const { return velocity_limits_; }
        // clang-format off
        /** @brief Effort limit per tangent coordinate (`+max` when unbounded). */
        // clang-format on
        const std::vector<T>& effort_limits() const { return effort_limits_; }
        // clang-format off
        /** @brief Registered frames: parent body and fixed transform. */
        // clang-format on
        const std::vector<FrameModelView<T>>& frames() const { return frames_; }
        // clang-format off
        /** @brief World gravity vector (default @f$(0,0,-9.81)@f$). */
        // clang-format on
        const Vec3<T>& gravity() const { return gravity_; }

        // clang-format off
        /**
         * @brief Non-owning view for algorithms, SIMD/CUDA uploads, and device code.
         *
         * The view is valid only while this model's storage is alive and unmoved.
         */
        // clang-format on
        ModelView<T> view() const
        {
            ModelView<T> result { };
            result.njoints = num_bodies();
            result.nq = nq_;
            result.nv = nv_;
            result.parent = parent_.data();
            result.joint_models = joint_models_.data();
            result.Xtree = Xtree_.data();
            result.inertia = inertia_.data();
            result.q_index = q_index_.data();
            result.v_index = v_index_.data();
            result.joint_info = joint_info_views_.data();
            result.lower_q_limits = lower_q_limits_.data();
            result.upper_q_limits = upper_q_limits_.data();
            result.velocity_limits = velocity_limits_.data();
            result.effort_limits = effort_limits_.data();
            result.nframes = num_frames();
            result.frames = frames_.data();
            result.gravity = gravity_;
            result.joint_nq = joint_nq_.data();
            result.joint_nv = joint_nv_.data();
            result.joint_subspaces = joint_subspaces_.data();
            result.inertia_matrix = inertia_matrix_.data();
            result.joint_inertia_tolerance = joint_inertia_tolerance_.data();
            result.parent_v_index = parent_v_index_.data();
            result.parent_dimension = parent_dimension_.data();
            result.joint_subspace_kind = joint_subspace_kind_.data();
            result.ancestor_column_offset = ancestor_column_offset_.data();
            result.ancestor_columns = ancestor_columns_.data();
            result.nmimic = static_cast<int>(mimic_joints_.size());
            result.mimic_source = mimic_source_.data();
            result.mimic_multiplier = mimic_multiplier_.data();
            result.mimic_offset = mimic_offset_.data();
            result.mimic_bodies = mimic_bodies_.data();
            result.tree_nq = tree_nq_;
            result.tree_nv = tree_nv_;
            result.tree_q_index = tree_q_index_.data();
            result.tree_v_index = tree_v_index_.data();
            result.tree_joint_nq = tree_joint_nq_.data();
            result.tree_joint_nv = tree_joint_nv_.data();
            result.tree_parent_v_index = tree_parent_v_index_.data();
            result.tree_parent_dimension = tree_parent_dimension_.data();
            result.tree_ancestor_column_offset = tree_ancestor_column_offset_.data();
            result.tree_ancestor_columns = tree_ancestor_columns_.data();
            result.public_to_tree_q = public_to_tree_q_.data();
            result.public_to_tree_v = public_to_tree_v_.data();
            result.ncluster = static_cast<int>(cluster_leader_.size());
            result.max_alive = max_alive_;
            result.cluster_leader = cluster_leader_.data();
            result.cluster_lca = cluster_lca_.data();
            result.body_cluster = body_cluster_.data();
            result.body_cluster_coeff = body_cluster_coeff_.data();
            result.alive_offset = alive_offset_.data();
            result.alive_vars = alive_vars_.data();
            result.alive_parent_slot = alive_parent_slot_.data();
            result.coordinate_parent
                = mimic_joints_.empty() ? coordinate_parent_.data() : coordinate_chain_.data();
            result.armature = armature_.empty() ? nullptr : armature_.data();
            result.damping = damping_.empty() ? nullptr : damping_.data();
            result.friction = friction_.empty() ? nullptr : friction_.data();
            result.friction_velocity = friction_.empty() ? nullptr : friction_velocity_.data();
            return result;
        }

        // clang-format off
        /**
         * @brief Per-body numerical lower bound used to reject singular ABA blocks.
         *
         * @math For a joint with subspace columns @f$(w_c,v_c)@f$ the floor is
         * @f$128\,\epsilon\max_c\bigl(\|w_c\|^2A+2\|w_c\|\|v_c\|G+\|v_c\|^2L\bigr)@f$ with
         * @f$A=\sum_j\mathrm{tr}(I_j)+m_j(d_{ij}+\|c_j\|)^2@f$, @f$G=\sum_jm_j(d_{ij}+\|c_j\|)@f$,
         * @f$L=\sum_jm_j@f$ over the body's subtree (@f$d_{ij}@f$ the sum of fixed link offsets on the
         * path). It scales with the subtree, so a light finger link is valid in float while a
         * singular model is rejected at any magnitude.
         */
        // clang-format on
        const std::vector<T>& joint_inertia_tolerance() const { return joint_inertia_tolerance_; }

        // clang-format off
        /**
         * @brief Write each joint's identity/zero configuration.
         *
         * Group-valued joints use a valid identity representation, such as a
         * unit quaternion, rather than an all-zero quaternion. Position limits are ignored.
         */
        // clang-format on
        void zero_configuration(T* q) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::require_buffer(q, static_cast<std::size_t>(nq_), "q output");
#endif
            for (int i = 0; i < num_bodies(); ++i) {
                const int qi = q_index_[i];
                if (qi >= 0) {
                    joint_models_[i].neutral_configuration(q + qi);
                }
            }
        }

        // clang-format off
        /**
         * @brief Write an admissible neutral configuration.
         *
         * Finite scalar position limits use their midpoint when both bounds
         * exist. Unbounded joints use their zero or group identity element.
         */
        // clang-format on
        void neutral_configuration(T* q) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            detail::require_buffer(q, static_cast<std::size_t>(nq_), "q output");
#endif
            for (int i = 0; i < num_bodies(); ++i) {
                const int qi = q_index_[i];
                if (qi >= 0) {
                    joint_models_[i].neutral_configuration(q + qi);
                    if (joint_models_[i].nq() == 1) {
                        const T unbounded = std::numeric_limits<T>::max();
                        const T lower = lower_q_limits_[qi];
                        const T upper = upper_q_limits_[qi];
                        const bool has_lower = lower != -unbounded;
                        const bool has_upper = upper != unbounded;
                        if (has_lower && has_upper) {
                            q[qi] = lower * T(0.5) + upper * T(0.5);
                        } else if ((!has_lower || lower <= T(0)) && (!has_upper || T(0) <= upper)) {
                            q[qi] = T(0);
                        } else {
                            q[qi] = has_lower ? lower : upper;
                        }
                    }
                }
            }
        }

        template <class U> Model<U> cast() const
        {
            Model<U> result;
            for (int i = 0; i < num_bodies(); ++i) {
                const SpatialTransform<U> x
                    = { cast_mat<U>(Xtree_[i].E), cast_vec<U>(Xtree_[i].r) };
                const SpatialInertia<U> I = {
                    static_cast<U>(inertia_[i].mass),
                    cast_vec<U>(inertia_[i].center),
                    cast_mat<U>(inertia_[i].inertia_com),
                };
                if (i == 0) {
                    result.add_root(names_[i], I);
                } else if (mimic_source_[i] >= 0) {
                    result.add_mimic_body(names_[i], parent_[i],
                        joint_models_[i].template cast<U>(), x.to_pose(), mimic_source_[i],
                        static_cast<U>(mimic_multiplier_[i]), static_cast<U>(mimic_offset_[i]), I,
                        joint_info_[i].template cast<U>());
                } else {
                    result.add_body(names_[i], parent_[i], joint_models_[i].template cast<U>(),
                        x.to_pose(), I, joint_info_[i].template cast<U>());
                }
            }
            for (int i = 0; i < num_frames(); ++i) {
                const FrameModelView<T>& frame = frames_[i];
                const SpatialTransform<U> xframe
                    = { cast_mat<U>(frame.Xframe.E), cast_vec<U>(frame.Xframe.r) };
                result.add_frame(frame_names_[i], frame.parent_body, xframe.to_pose());
            }
            const auto cast_values = [](const std::vector<T>& values) {
                return std::vector<U>(values.begin(), values.end());
            };
            Model<U> copy = result.with_gravity(cast_vec<U>(gravity_));
            if (!armature_.empty()) {
                copy = copy.with_armature(cast_values(armature_));
            }
            if (!damping_.empty()) {
                copy = copy.with_damping(cast_values(damping_));
            }
            if (!friction_.empty()) {
                copy = copy.with_friction(cast_values(friction_), cast_values(friction_velocity_));
            }
            return copy;
        }

    private:
        void check_joint_dynamics(
            const std::vector<T>& values, const char* name, bool positive = false) const
        {
            if (values.size() != static_cast<std::size_t>(nv_)) {
                throw std::invalid_argument(std::string("Articulus joint ") + name
                    + " needs one entry per velocity coordinate");
            }
            for (const T value : values) {
                if (!std::isfinite(value) || value < T(0) || (positive && value == T(0))) {
                    throw std::invalid_argument(
                        std::string("Articulus joint ") + name + " has an invalid value");
                }
            }
        }

        // A body added after with_armature() and friends has no values yet: zero, scale one.
        void resize_joint_dynamics()
        {
            const std::size_t count = static_cast<std::size_t>(nv_);
            if (!armature_.empty()) {
                armature_.resize(count, T(0));
            }
            if (!damping_.empty()) {
                damping_.resize(count, T(0));
            }
            if (!friction_.empty()) {
                friction_.resize(count, T(0));
                friction_velocity_.resize(count, T(1));
            }
        }

        template <class U> static Vec3<U> cast_vec(const Vec3<T>& value)
        {
            return { static_cast<U>(value.x), static_cast<U>(value.y), static_cast<U>(value.z) };
        }

        template <class U> static Mat3<U> cast_mat(const Mat3<T>& value)
        {
            return {
                static_cast<U>(value.v[0]),
                static_cast<U>(value.v[1]),
                static_cast<U>(value.v[2]),
                static_cast<U>(value.v[3]),
                static_cast<U>(value.v[4]),
                static_cast<U>(value.v[5]),
                static_cast<U>(value.v[6]),
                static_cast<U>(value.v[7]),
                static_cast<U>(value.v[8]),
            };
        }

        // Adds `mimic_body` to the cluster of its independent source (creating
        // the cluster on the source's first follower) and rebuilds the
        // per-body open-variable lists.
        void register_mimic_cluster(int mimic_body, int source_body, T multiplier)
        {
            const std::size_t source = static_cast<std::size_t>(source_body);
            int cluster = body_cluster_[source];
            if (cluster < 0) {
                cluster = static_cast<int>(cluster_leader_.size());
                cluster_leader_.push_back(source_body);
                cluster_lca_.push_back(source_body);
                body_cluster_[source] = cluster;
                body_cluster_coeff_[source] = T(1);
            }
            body_cluster_[static_cast<std::size_t>(mimic_body)] = cluster;
            body_cluster_coeff_[static_cast<std::size_t>(mimic_body)] = multiplier;
            int a = cluster_lca_[static_cast<std::size_t>(cluster)];
            int b = mimic_body;
            while (a != b) {
                if (a > b) {
                    a = parent_[static_cast<std::size_t>(a)];
                } else {
                    b = parent_[static_cast<std::size_t>(b)];
                }
            }
            cluster_lca_[static_cast<std::size_t>(cluster)] = a;
            rebuild_alive_lists();
        }

        // alive(b) = clusters with a column body in subtree(b) and b at or
        // below the cluster's lca; the ones eliminated at b (lca == b) come
        // first.
        void rebuild_alive_lists()
        {
            const std::size_t bodies = parent_.size();
            std::vector<std::vector<std::int32_t>> alive(bodies);
            for (std::size_t body = 0; body < bodies; ++body) {
                const int cluster = body_cluster_[body];
                if (cluster < 0) {
                    continue;
                }
                const int lca = cluster_lca_[static_cast<std::size_t>(cluster)];
                for (int current = static_cast<int>(body);;
                    current = parent_[static_cast<std::size_t>(current)]) {
                    auto& list = alive[static_cast<std::size_t>(current)];
                    if (std::find(list.begin(), list.end(), cluster) == list.end()) {
                        list.push_back(cluster);
                    }
                    if (current == lca) {
                        break;
                    }
                }
            }
            alive_offset_.assign(bodies + 1, 0);
            alive_vars_.clear();
            alive_parent_slot_.clear();
            max_alive_ = 0;
            for (std::size_t body = 0; body < bodies; ++body) {
                auto& list = alive[body];
                std::sort(list.begin(), list.end(), [&](std::int32_t x, std::int32_t y) {
                    const bool ex
                        = cluster_lca_[static_cast<std::size_t>(x)] == static_cast<int>(body);
                    const bool ey
                        = cluster_lca_[static_cast<std::size_t>(y)] == static_cast<int>(body);
                    return ex != ey ? ex : x < y;
                });
                max_alive_ = std::max(max_alive_, static_cast<int>(list.size()));
                alive_offset_[body + 1]
                    = alive_offset_[body] + static_cast<std::int32_t>(list.size());
                alive_vars_.insert(alive_vars_.end(), list.begin(), list.end());
            }
            for (std::size_t body = 0; body < bodies; ++body) {
                const int parent = parent_[body];
                for (std::int32_t t = alive_offset_[body]; t < alive_offset_[body + 1]; ++t) {
                    const std::int32_t cluster = alive_vars_[static_cast<std::size_t>(t)];
                    std::int32_t slot = -1;
                    if (cluster_lca_[static_cast<std::size_t>(cluster)] != static_cast<int>(body)
                        && parent >= 0) {
                        for (std::int32_t u = alive_offset_[static_cast<std::size_t>(parent)];
                            u < alive_offset_[static_cast<std::size_t>(parent) + 1]; ++u) {
                            if (alive_vars_[static_cast<std::size_t>(u)] == cluster) {
                                slot = u - alive_offset_[static_cast<std::size_t>(parent)];
                                break;
                            }
                        }
                    }
                    alive_parent_slot_.push_back(slot);
                }
            }
        }

        int add_body_internal(std::string name, int parent, const JointModelView<T>& joint,
            const SpatialTransform<T>& xtree, const SpatialInertia<T>& inertia,
            JointInfo<T> joint_info, int mimic_source = -1, T mimic_multiplier = T(1),
            T mimic_offset = T(0), bool validate_physical = true)
        {
            if (name.empty()) {
                throw std::invalid_argument("Articulus body name must not be empty");
            }
            if (name_to_index_.find(name) != name_to_index_.end()
                || frame_name_to_index_.find(name) != frame_name_to_index_.end()) {
                throw std::invalid_argument("Duplicate Articulus body: " + name);
            }
            validate_joint_info(joint, joint_info);
            detail::check_joint_axes(joint);
            detail::check_placement(xtree, "Articulus joint placement");
            detail::check_body_inertia(inertia, validate_physical);
            const int index = num_bodies();
            const bool is_mimic = mimic_source >= 0;
            const int tree_nq = joint.nq();
            const int tree_nv = joint.nv();
            // A mimic joint keeps its joint model and motion subspace but owns no coordinates.
            const int nq = is_mimic ? 0 : joint.nq();
            const int nv = is_mimic ? 0 : joint.nv();
            const JointLimits<T> limits = joint_info.limits;
            parent_.push_back(parent);
            joint_models_.push_back(joint);
            joint_info_.push_back(std::move(joint_info));
            joint_info_views_.push_back(joint_info_[static_cast<std::size_t>(index)].view());
            Xtree_.push_back(xtree);
            inertia_.push_back(inertia);
            joint_nq_.push_back(nq);
            joint_nv_.push_back(nv);
            tree_joint_nq_.push_back(tree_nq);
            tree_joint_nv_.push_back(tree_nv);
            tree_q_index_.push_back(tree_nq == 0 ? -1 : tree_nq_);
            tree_v_index_.push_back(tree_nv == 0 ? -1 : tree_nv_);
            tree_parent_v_index_.push_back(
                parent >= 0 ? tree_v_index_[static_cast<std::size_t>(parent)] : -1);
            tree_parent_dimension_.push_back(
                parent >= 0 ? tree_joint_nv_[static_cast<std::size_t>(parent)] : 0);
            if (tree_ancestor_column_offset_.empty()) {
                tree_ancestor_column_offset_.push_back(0);
            }
            if (parent >= 0) {
                const std::size_t parent_index = static_cast<std::size_t>(parent);
                const std::vector<std::int32_t> path(
                    tree_ancestor_columns_.begin() + tree_ancestor_column_offset_[parent_index],
                    tree_ancestor_columns_.begin()
                        + tree_ancestor_column_offset_[parent_index + 1]);
                tree_ancestor_columns_.insert(
                    tree_ancestor_columns_.end(), path.begin(), path.end());
            }
            for (int column = 0; column < tree_nv; ++column) {
                tree_ancestor_columns_.push_back(tree_nv_ + column);
            }
            tree_ancestor_column_offset_.push_back(
                static_cast<std::int32_t>(tree_ancestor_columns_.size()));
            for (int column = 0; column < nq; ++column) {
                public_to_tree_q_.push_back(tree_nq_ + column);
            }
            for (int column = 0; column < nv; ++column) {
                public_to_tree_v_.push_back(tree_nv_ + column);
            }
            tree_nq_ += tree_nq;
            tree_nv_ += tree_nv;
            body_cluster_.push_back(-1);
            body_cluster_coeff_.push_back(T(1));
            if (alive_offset_.empty()) {
                alive_offset_.push_back(0);
            }
            alive_offset_.push_back(alive_offset_.back());
            mimic_source_.push_back(mimic_source);
            mimic_multiplier_.push_back(mimic_multiplier);
            mimic_offset_.push_back(mimic_offset);
            if (is_mimic) {
                mimic_joints_.push_back({ index, mimic_source, mimic_multiplier, mimic_offset });
                mimic_bodies_.push_back(index);
            }
            for (int column = 0; column < 6; ++column) {
                const SpatialMotion<T> subspace = joint.motion_subspace(column);
                joint_subspaces_.push_back(subspace);
                joint_subspace_kind_.push_back(classify_subspace(subspace));
            }
            inertia_matrix_.push_back(SpatialMatrix6<T>::from_inertia(inertia));
            q_index_.push_back(nq == 0 ? -1 : nq_);
            v_index_.push_back(nv == 0 ? -1 : nv_);
            // parent is always already added (bodies are appended in
            // topological order), so its own v_index/dimension are valid here.
            parent_v_index_.push_back(
                parent >= 0 ? v_index_[static_cast<std::size_t>(parent)] : -1);
            parent_dimension_.push_back(
                parent >= 0 ? joint_nv_[static_cast<std::size_t>(parent)] : 0);
            if (ancestor_column_offset_.empty()) {
                ancestor_column_offset_.push_back(0);
            }
            if (parent >= 0) {
                const std::size_t parent_index = static_cast<std::size_t>(parent);
                const std::vector<std::int32_t> path(
                    ancestor_columns_.begin() + ancestor_column_offset_[parent_index],
                    ancestor_columns_.begin() + ancestor_column_offset_[parent_index + 1]);
                ancestor_columns_.insert(ancestor_columns_.end(), path.begin(), path.end());
            }
            for (int column = 0; column < nv; ++column) {
                // The parent's path ends with the last coordinate above this body.
                std::int32_t before = column > 0 ? nv_ + column - 1 : -1;
                if (column == 0 && parent >= 0) {
                    const std::size_t parent_index = static_cast<std::size_t>(parent);
                    if (ancestor_column_offset_[parent_index + 1]
                        > ancestor_column_offset_[parent_index]) {
                        before = ancestor_columns_[static_cast<std::size_t>(
                            ancestor_column_offset_[parent_index + 1] - 1)];
                    }
                }
                coordinate_parent_.push_back(before);
                coordinate_chain_.push_back(nv_ + column - 1);
            }
            for (int column = 0; column < nv; ++column) {
                ancestor_columns_.push_back(nv_ + column);
            }
            ancestor_column_offset_.push_back(static_cast<std::int32_t>(ancestor_columns_.size()));
            const T unbounded = std::numeric_limits<T>::max();
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                lower_q_limits_.push_back(-unbounded);
                upper_q_limits_.push_back(unbounded);
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                velocity_limits_.push_back(unbounded);
                effort_limits_.push_back(unbounded);
            }
            if (nq == 1 && limits.has_position_limits) {
                lower_q_limits_.back() = limits.position_lower;
                upper_q_limits_.back() = limits.position_upper;
            }
            if (nv == 1) {
                if (limits.has_velocity_limit) {
                    velocity_limits_.back() = limits.velocity;
                }
                if (limits.has_effort_limit) {
                    effort_limits_.back() = limits.effort;
                }
            }
            subtree_angular_scale_.push_back(T(0));
            subtree_cross_scale_.push_back(T(0));
            subtree_linear_scale_.push_back(T(0));
            joint_inertia_tolerance_.push_back(T(0));
            accumulate_joint_inertia_scale(index, inertia, subtree_angular_scale_.data(),
                subtree_cross_scale_.data(), subtree_linear_scale_.data(),
                joint_inertia_tolerance_.data(), 1);
            names_.push_back(std::move(name));
            name_to_index_[names_.back()] = index;
            nq_ += nq;
            nv_ += nv;
            resize_joint_dynamics();
            return index;
        }

        // ABA rejects a joint-space inertia D = S^T I^A S that is not clearly
        // positive. Judging "clearly" needs the scale of the terms that were
        // summed into D: subtracting the children's rank-one eliminations can
        // leave round-off of about eps times the *unreduced* subtree inertia
        // even when D is exactly zero (for example a massless body followed by
        // a collinear joint). A fixed absolute floor cannot serve both a light
        // finger link and a heavy trunk, so each body gets its own floor from
        // a bound on the unreduced inertia of everything below it:
        //
        //   angular  A = sum  tr(I_com) + m (d + |c|)^2
        //   cross    G = sum  m (d + |c|)
        //   linear   L = sum  m
        //
        // where d is the sum of the fixed link offsets |Xtree.r| along the path
        // from the body to that descendant and c is the descendant's center of
        // mass. Rotational joints cannot exceed this reach, so the bound holds
        // for every configuration. Translation added by prismatic, screw,
        // cylindrical, planar and free joints is not included; that can only
        // underestimate the scale, which makes the check more permissive and
        // never rejects a valid model. The floor for a joint with subspace
        // columns (w, v) is 128 eps max_col (|w|^2 A + 2 |w||v| G + |v|^2 L).
        // The bound is built incrementally because descendants are added after
        // their ancestors.
        void accumulate_joint_inertia_scale(int index, const SpatialInertia<T>& own,
            T* angular_scale, T* cross_scale, T* linear_scale, T* tolerance,
            std::size_t tolerance_stride, const SpatialTransform<T>* xtree = nullptr,
            std::size_t xtree_stride = 0) const
        {
            const T mass = std::abs(own.mass);
            const T center = own.center.norm();
            const T rotational = std::abs(own.inertia_com.trace());
            T distance = T(0);
            for (int body = index; body >= 0; body = parent_[static_cast<std::size_t>(body)]) {
                const std::size_t slot = static_cast<std::size_t>(body);
                const T reach = distance + center;
                angular_scale[slot] += rotational + mass * reach * reach;
                cross_scale[slot] += mass * reach;
                linear_scale[slot] += mass;

                T scale = T(0);
                for (int column = 0; column < tree_joint_nv_[slot]; ++column) {
                    const SpatialMotion<T>& subspace
                        = joint_subspaces_[slot * 6 + static_cast<std::size_t>(column)];
                    const T angular = subspace.angular.norm();
                    const T linear = subspace.linear.norm();
                    const T column_scale = angular * angular * angular_scale[slot]
                        + T(2) * angular * linear * cross_scale[slot]
                        + linear * linear * linear_scale[slot];
                    scale = std::max(scale, column_scale);
                }
                tolerance[slot * tolerance_stride]
                    = joint_inertia_tolerance_factor * math::constants<T>::epsilon * scale;
                distance += xtree != nullptr ? xtree[slot * xtree_stride].r.norm()
                                             : Xtree_[slot].r.norm();
            }
        }

        // The cached 6x6 matrices and the ABA floors, after inertia_ was replaced by with_*.
        void rebuild_inertia_data()
        {
            std::fill(subtree_angular_scale_.begin(), subtree_angular_scale_.end(), T(0));
            std::fill(subtree_cross_scale_.begin(), subtree_cross_scale_.end(), T(0));
            std::fill(subtree_linear_scale_.begin(), subtree_linear_scale_.end(), T(0));
            for (int index = 0; index < num_bodies(); ++index) {
                const SpatialInertia<T>& inertia = inertia_[static_cast<std::size_t>(index)];
                inertia_matrix_[static_cast<std::size_t>(index)]
                    = SpatialMatrix6<T>::from_inertia(inertia);
                accumulate_joint_inertia_scale(index, inertia, subtree_angular_scale_.data(),
                    subtree_cross_scale_.data(), subtree_linear_scale_.data(),
                    joint_inertia_tolerance_.data(), 1);
            }
        }

        static void validate_joint_info(const JointModelView<T>& joint, const JointInfo<T>& info)
        {
            if (info.limits.has_position_limits) {
                if (joint.nq() != 1) {
                    throw std::invalid_argument(
                        "Position limits are only supported for scalar joints");
                }
                if (!std::isfinite(info.limits.position_lower)
                    || !std::isfinite(info.limits.position_upper)
                    || info.limits.position_lower > info.limits.position_upper) {
                    throw std::invalid_argument("Joint position limits are invalid");
                }
            }
            if (info.limits.has_velocity_limit) {
                if (!std::isfinite(info.limits.velocity) || info.limits.velocity < T(0)) {
                    throw std::invalid_argument("Joint velocity limit is invalid");
                }
            }
            if (info.limits.has_effort_limit) {
                if (!std::isfinite(info.limits.effort) || info.limits.effort < T(0)) {
                    throw std::invalid_argument("Joint effort limit is invalid");
                }
            }
            if (info.has_damping && (!std::isfinite(info.damping) || info.damping < T(0))) {
                throw std::invalid_argument("Joint damping is invalid");
            }
            if (info.has_friction && (!std::isfinite(info.friction) || info.friction < T(0))) {
                throw std::invalid_argument("Joint friction is invalid");
            }
        }

        std::vector<std::int32_t> parent_;
        std::vector<JointModelView<T>> joint_models_;
        std::vector<JointInfo<T>> joint_info_;
        std::vector<JointInfoView<T>> joint_info_views_;
        std::vector<SpatialTransform<T>> Xtree_;
        std::vector<SpatialInertia<T>> inertia_;
        std::vector<std::int32_t> joint_nq_;
        std::vector<std::int32_t> joint_nv_;
        std::vector<std::int32_t> tree_joint_nq_;
        std::vector<std::int32_t> tree_joint_nv_;
        std::vector<std::int32_t> tree_q_index_;
        std::vector<std::int32_t> tree_v_index_;
        std::vector<std::int32_t> tree_parent_v_index_;
        std::vector<std::int32_t> tree_parent_dimension_;
        std::vector<std::int32_t> tree_ancestor_column_offset_;
        std::vector<std::int32_t> tree_ancestor_columns_;
        std::vector<std::int32_t> public_to_tree_q_;
        std::vector<std::int32_t> public_to_tree_v_;
        int tree_nq_ { };
        int tree_nv_ { };
        std::vector<std::int32_t> mimic_source_;
        std::vector<T> mimic_multiplier_;
        std::vector<T> mimic_offset_;
        std::vector<std::int32_t> mimic_bodies_;
        std::vector<std::int32_t> cluster_leader_;
        std::vector<std::int32_t> cluster_lca_;
        std::vector<std::int32_t> body_cluster_;
        std::vector<T> body_cluster_coeff_;
        std::vector<std::int32_t> alive_offset_;
        std::vector<std::int32_t> alive_vars_;
        std::vector<std::int32_t> alive_parent_slot_;
        int max_alive_ { };
        std::vector<MimicJoint<T>> mimic_joints_;
        std::vector<SpatialMotion<T>> joint_subspaces_;
        std::vector<SpatialMatrix6<T>> inertia_matrix_;
        std::vector<T> subtree_angular_scale_;
        std::vector<T> subtree_cross_scale_;
        std::vector<T> subtree_linear_scale_;
        std::vector<T> joint_inertia_tolerance_;
        std::vector<std::int32_t> q_index_;
        std::vector<std::int32_t> v_index_;
        std::vector<std::int32_t> parent_v_index_;
        std::vector<std::int32_t> parent_dimension_;
        // Each coordinate's parent coordinate (ModelView::coordinate_parent), and the dense
        // chain i - 1 that replaces it for models with mimic joints.
        std::vector<std::int32_t> coordinate_parent_;
        std::vector<std::int32_t> coordinate_chain_;
        std::vector<std::int32_t> ancestor_column_offset_;
        std::vector<std::int32_t> ancestor_columns_;
        std::vector<SubspaceKind> joint_subspace_kind_;
        std::vector<T> lower_q_limits_;
        std::vector<T> upper_q_limits_;
        std::vector<T> velocity_limits_;
        std::vector<T> effort_limits_;
        std::vector<T> armature_;
        std::vector<T> damping_;
        std::vector<T> friction_;
        std::vector<T> friction_velocity_;
        std::vector<FrameModelView<T>> frames_;
        std::vector<std::string> names_;
        std::unordered_map<std::string, int> name_to_index_;
        std::vector<std::string> frame_names_;
        std::unordered_map<std::string, int> frame_name_to_index_;
        static constexpr T joint_inertia_tolerance_factor = T(128);
        Vec3<T> gravity_ { T(0), T(0), T(-9.81) };
        int nq_ { };
        int nv_ { };
    };

} // namespace articulus
