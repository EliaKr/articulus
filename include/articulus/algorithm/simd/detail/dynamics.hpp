#pragma once

#include <articulus/algorithm/simd/detail/kinematics.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace articulus::simd::detail
{

    template <class T, int Width, class Joint>
    SpatialMotion<Pack<T, Width>> packed_joint_motion(
        const Joint& joint, const Pack<T, Width>* velocity)
    {
        using P = Pack<T, Width>;
        using V = Vec3<P>;
        if constexpr (std::is_same_v<Joint, FixedJoint<T>>) {
            (void)joint;
            (void)velocity;
            return { };
        } else if constexpr (std::is_same_v<Joint, RevoluteJoint<T>>
            || std::is_same_v<Joint, ContinuousRotationJoint<T>>) {
            return { { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                         P(joint.axis.z) * velocity[0] },
                V { } };
        } else if constexpr (std::is_same_v<Joint, PrismaticJoint<T>>) {
            return { V { },
                { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                    P(joint.axis.z) * velocity[0] } };
        } else if constexpr (std::is_same_v<Joint, Translation3Joint<T>>) {
            return { V { }, { velocity[0], velocity[1], velocity[2] } };
        } else if constexpr (std::is_same_v<Joint, ScrewJoint<T>>) {
            return { { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                         P(joint.axis.z) * velocity[0] },
                { P(joint.axis.x) * (P(joint.pitch) * velocity[0]),
                    P(joint.axis.y) * (P(joint.pitch) * velocity[0]),
                    P(joint.axis.z) * (P(joint.pitch) * velocity[0]) } };
        } else if constexpr (std::is_same_v<Joint, CylindricalJoint<T>>) {
            return { { P(joint.axis.x) * velocity[0], P(joint.axis.y) * velocity[0],
                         P(joint.axis.z) * velocity[0] },
                { P(joint.axis.x) * velocity[1], P(joint.axis.y) * velocity[1],
                    P(joint.axis.z) * velocity[1] } };
        } else if constexpr (std::is_same_v<Joint, SO2Joint<T>>) {
            return { { P(T(0)), P(T(0)), velocity[0] }, V { } };
        } else if constexpr (std::is_same_v<Joint, SO3Joint<T>>) {
            return { { velocity[0], velocity[1], velocity[2] }, V { } };
        } else if constexpr (std::is_same_v<Joint, SE2Joint<T>>) {
            const Mat3<P> basis = pack_matrix<T, Width>(joint.basis);
            return { basis * V { P(T(0)), P(T(0)), velocity[0] },
                basis * V { velocity[1], velocity[2], P(T(0)) } };
        } else if constexpr (std::is_same_v<Joint, SE3Joint<T>>) {
            return { { velocity[0], velocity[1], velocity[2] },
                { velocity[3], velocity[4], velocity[5] } };
        } else {
            static_assert(std::is_same_v<Joint, FixedJoint<T>>, "Unhandled SIMD joint motion");
        }
    }

    template <class T, int Width>
    SpatialMotion<Pack<T, Width>> packed_joint_motion(
        const JointModelView<T>& joint, const Pack<T, Width>* velocity)
    {
        return std::visit(
            [&](const auto& value) { return packed_joint_motion<T, Width>(value, velocity); },
            joint.model);
    }

    template <class T, int Width>
    SpatialMotion<Pack<T, Width>> packed_joint_subspace(const JointModelView<T>& joint, int column)
    {
        Pack<T, Width> velocity[6] { };
        if (column >= 0 && column < 6) {
            velocity[column] = Pack<T, Width>(T(1));
        }
        return packed_joint_motion<T, Width>(joint, velocity);
    }

    template <class T, int Width>
    SpatialMotion<Pack<T, Width>> packed_joint_motion(
        const SpatialMotion<Pack<T, Width>>* subspaces, const Pack<T, Width>* velocity,
        int dimension)
    {
        SpatialMotion<Pack<T, Width>> result;
        for (int column = 0; column < dimension; ++column) {
            result += subspaces[column] * velocity[column];
        }
        return result;
    }

    template <class T, int Width>
    SpatialForce<Pack<T, Width>> load_external_force(
        const SpatialForce<T>* source, int body, int batch_size, int base)
    {
        using P = Pack<T, Width>;
        std::array<T, Width> torque_x { };
        std::array<T, Width> torque_y { };
        std::array<T, Width> torque_z { };
        std::array<T, Width> force_x { };
        std::array<T, Width> force_y { };
        std::array<T, Width> force_z { };
        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
            const SpatialForce<T>& value
                = source[static_cast<std::size_t>(body) * batch_size + base + lane];
            torque_x[static_cast<std::size_t>(lane)] = value.torque.x;
            torque_y[static_cast<std::size_t>(lane)] = value.torque.y;
            torque_z[static_cast<std::size_t>(lane)] = value.torque.z;
            force_x[static_cast<std::size_t>(lane)] = value.force.x;
            force_y[static_cast<std::size_t>(lane)] = value.force.y;
            force_z[static_cast<std::size_t>(lane)] = value.force.z;
        }
        return { { P::load(torque_x.data()), P::load(torque_y.data()), P::load(torque_z.data()) },
            { P::load(force_x.data()), P::load(force_y.data()), P::load(force_z.data()) } };
    }

    template <class T, int Width>
    void store_coordinate(
        Pack<T, Width> value, T* destination, int coordinate, int batch_size, int base)
    {
        if (base + Width <= batch_size) {
            value.store(destination + static_cast<std::size_t>(coordinate) * batch_size + base);
            return;
        }
        std::array<T, Width> values { };
        value.store(values.data());
        for (int lane = 0; lane < Width && base + lane < batch_size; ++lane) {
            destination[static_cast<std::size_t>(coordinate) * batch_size + base + lane]
                = values[static_cast<std::size_t>(lane)];
        }
    }

    template <class T, int Width>
    Pack<T, Width> motion_force_dot(
        const SpatialMotion<Pack<T, Width>>& motion, const SpatialForce<Pack<T, Width>>& force)
    {
        return motion.angular.dot(force.torque) + motion.linear.dot(force.force);
    }

    template <class T, int Width>
    Pack<T, Width> force_component(const SpatialForce<Pack<T, Width>>& force, int row)
    {
        return row < 3 ? force.torque[row] : force.force[row - 3];
    }

    template <class T, int Width>
    void add_scaled_force(SpatialForce<Pack<T, Width>>& target,
        const SpatialForce<Pack<T, Width>>& value, Pack<T, Width> scale)
    {
        target.torque += value.torque * scale;
        target.force += value.force * scale;
    }

    template <class T, int Width>
    void subtract_rank_one(SpatialMatrix6<Pack<T, Width>>& matrix,
        const SpatialForce<Pack<T, Width>>& column, Pack<T, Width> scale)
    {
        const Pack<T, Width> values[6] = { column.torque.x, column.torque.y, column.torque.z,
            column.force.x, column.force.y, column.force.z };
        for (int row = 0; row < 6; ++row) {
            for (int column_index = 0; column_index < 6; ++column_index) {
                matrix.v[row * 6 + column_index] -= values[row] * scale * values[column_index];
            }
        }
    }

    template <class T, int Width> Pack<T, Width> packed_abs(Pack<T, Width> value)
    {
        return select(value < Pack<T, Width>(T(0)), -value, value);
    }

    template <class T, int Width> bool any_mask(const Mask<T, Width>& mask)
    {
        for (int lane = 0; lane < Width; ++lane) {
            if (mask[lane]) {
                return true;
            }
        }
        return false;
    }

    // Invert a small joint-space matrix with lane-wise scaled partial
    // pivoting. Pivot rows can differ between SIMD lanes, so row exchanges are
    // selected independently without breaking the packed representation.
    template <class T, int Width>
    void invert_joint_matrix(const Pack<T, Width>* matrix, int dimension, Pack<T, Width>* inverse)
    {
        using P = Pack<T, Width>;
        if (dimension == 1) {
            const P magnitude = packed_abs(matrix[0]);
            const P tolerance = P(math::constants<T>::epsilon * T(128))
                * select(magnitude > P(T(1)), magnitude, P(T(1)));
            if (any_mask(!(magnitude > tolerance))) {
                throw std::runtime_error("SIMD ABA joint-space inertia is singular");
            }
            inverse[0] = P(T(1)) / matrix[0];
            return;
        }
        P augmented[6][12] { };
        P scale(T(0));
        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column < dimension; ++column) {
                augmented[row][column] = matrix[row * 6 + column];
                scale = select(packed_abs(augmented[row][column]) > scale,
                    packed_abs(augmented[row][column]), scale);
            }
            augmented[row][dimension + row] = P(T(1));
        }

        const P tolerance
            = P(math::constants<T>::epsilon * T(128)) * select(scale > P(T(1)), scale, P(T(1)));
        for (int column = 0; column < dimension; ++column) {
            P pivot_absolute = packed_abs(augmented[column][column]);
            for (int row = column + 1; row < dimension; ++row) {
                const P candidate_absolute = packed_abs(augmented[row][column]);
                const Mask<T, Width> choose = candidate_absolute > pivot_absolute;
                for (int entry = 0; entry < 2 * dimension; ++entry) {
                    const P current = augmented[column][entry];
                    augmented[column][entry] = select(choose, augmented[row][entry], current);
                    augmented[row][entry] = select(choose, current, augmented[row][entry]);
                }
                pivot_absolute = select(choose, candidate_absolute, pivot_absolute);
            }

            if (any_mask(!(pivot_absolute > tolerance))) {
                throw std::runtime_error("SIMD ABA joint-space inertia is singular");
            }
            const P pivot = augmented[column][column];
            for (int entry = 0; entry < 2 * dimension; ++entry) {
                augmented[column][entry] /= pivot;
            }
            for (int row = 0; row < dimension; ++row) {
                if (row == column) {
                    continue;
                }
                const P factor = augmented[row][column];
                for (int entry = 0; entry < 2 * dimension; ++entry) {
                    augmented[row][entry] -= factor * augmented[column][entry];
                }
            }
        }

        for (int row = 0; row < dimension; ++row) {
            for (int column = 0; column < dimension; ++column) {
                inverse[row * 6 + column] = augmented[row][dimension + column];
            }
        }
    }

    template <class T, int Width>
    void validate_dynamics_workspace(const Model<T>& model, const Workspace<T, Width>& workspace)
    {
        if (&model != &workspace.model()) {
            throw std::invalid_argument("SIMD workspace belongs to a different model");
        }
    }

    template <class T, int Width>
    void validate_rnea_buffers(const Model<T>& model, const Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* a, T* tau)
    {
        validate_dynamics_workspace(model, workspace);
        if (workspace.batch_size() > 0 && model.nq() > 0 && q == nullptr) {
            throw std::invalid_argument("SIMD RNEA q buffer is null");
        }
        if (workspace.batch_size() > 0 && model.nv() > 0
            && (v == nullptr || a == nullptr || tau == nullptr)) {
            throw std::invalid_argument("SIMD RNEA tangent buffer is null");
        }
    }

    template <class T, int Width>
    void validate_aba_buffers(const Model<T>& model, const Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* tau, T* a)
    {
        validate_dynamics_workspace(model, workspace);
        if (workspace.batch_size() > 0 && model.nq() > 0 && q == nullptr) {
            throw std::invalid_argument("SIMD ABA q buffer is null");
        }
        if (workspace.batch_size() > 0 && model.nv() > 0
            && (v == nullptr || tau == nullptr || a == nullptr)) {
            throw std::invalid_argument("SIMD ABA tangent buffer is null");
        }
    }

} // namespace articulus::simd::detail
