#pragma once

#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/simd/detail/jacobian_time_derivative_context.hpp>

namespace articulus::simd::detail
{

    // Packed context of the center-of-mass algorithms: the Jacobian-derivative context plus the
    // cached accelerations, the link masses and the subtree scratch.
    template <class T, int Width, bool HasMimic = false>
    struct CenterOfMassContext : JacobianDerivativeContext<T, Width, HasMimic>
    {
        using base = JacobianDerivativeContext<T, Width, HasMimic>;
        using value_type = Pack<T, Width>;
        using motion_type = SpatialMotion<value_type>;

        CenterOfMassContext(
            const Model<T>& model, Workspace<T, Width>& workspace, int packed_robot) :
            base { model, workspace, packed_robot }
        { }

        value_type mass(int body) const
        {
            return this->workspace.compact_inertia(body, this->packed_robot).mass;
        }

        Vec3<value_type> center(int body) const
        {
            return this->workspace.compact_inertia(body, this->packed_robot).center;
        }

        motion_type acceleration(int body) const
        {
            return this->workspace.a_data()[this->workspace.body_index(body, this->packed_robot)];
        }

        value_type& subtree_mass(int body)
        {
            return this->workspace
                .com_subtree_mass_data()[this->workspace.body_index(body, this->packed_robot)];
        }

        Vec3<value_type>& subtree_moment(int body)
        {
            return this->workspace
                .com_subtree_moment_data()[this->workspace.body_index(body, this->packed_robot)];
        }

        Vec3<value_type>& subtree_moment_rate(int body)
        {
            return this->workspace.com_subtree_moment_rate_data()[this->workspace.body_index(
                body, this->packed_robot)];
        }

        void clear_com_jacobian(T* output) const
        {
            const int batch_size = this->out_batch_size;
            const int base = this->out_base;
            const int lanes = this->output_lanes();
            for (int i = 0; i < 3 * this->model.nv(); ++i) {
                store_lanes<T, Width>(
                    value_type { }, output, static_cast<std::size_t>(i) * batch_size + base, lanes);
            }
        }

        // Column-major 3 x nv, environment-fastest: output[(3 * column + row) * batch + robot].
        void add_com_column(T* output, int column, const Vec3<value_type>& value) const
        {
            const int batch_size = this->out_batch_size;
            const int base = this->out_base;
            const int lanes = this->output_lanes();
            const std::size_t index = static_cast<std::size_t>(3 * column) * batch_size + base;
            const value_type rows[3] { value.x, value.y, value.z };
            for (int row = 0; row < 3; ++row) {
                const std::size_t entry = index + static_cast<std::size_t>(row) * batch_size;
                store_lanes<T, Width>(
                    load_lanes<T, Width>(output, entry, lanes) + rows[row], output, entry, lanes);
            }
        }
    };

} // namespace articulus::simd::detail
