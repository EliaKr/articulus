#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <cstddef>
#include <random>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/principal_axis_model.hpp"

namespace articulus_test::simd_axis_specialization
{

    // A chain with exactly axis-aligned joints (specialised SIMD path, packed
    // AxisKind dispatch in packed_joint_xup) and the same chain with every axis
    // tilted by a tiny amount (general path) must give the same batched FK,
    // RNEA, ABA, and Jacobians up to the size of the tilt. All lanes share one
    // model, so the dispatch is uniform across the batch; this only checks the
    // numerical result, not that divergence is absent.
    template <class T, int Width> void check_batch_matches_tilted(double tolerance)
    {
        const T tilt = std::is_same_v<T, float> ? T(1e-6) : T(1e-9);
        const articulus::Model<T> aligned = articulus_test::make_principal_axis_model<T>();
        const articulus::Model<T> general = articulus_test::make_principal_axis_model<T>(tilt);
        const int batch_size = 3 * Width + 1;
        const int nq = aligned.nq();
        const int nv = aligned.nv();
        const int bodies = aligned.num_bodies();

        articulus::simd::Batch<T, Width> aligned_batch(aligned, batch_size, 1);
        articulus::simd::Batch<T, Width> general_batch(general, batch_size, 1);

        std::mt19937_64 generator(1234);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        for (int robot = 0; robot < batch_size; ++robot) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                const T value = static_cast<T>(2.5 * unit(generator));
                aligned_batch.q_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = value;
                general_batch.q_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = value;
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                const T v = static_cast<T>(1.5 * unit(generator));
                const T a = static_cast<T>(1.5 * unit(generator));
                const T tau = static_cast<T>(1.5 * unit(generator));
                aligned_batch.v_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = v;
                general_batch.v_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = v;
                aligned_batch.a_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = a;
                general_batch.a_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = a;
                aligned_batch.tau_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = tau;
                general_batch.tau_data()[static_cast<std::size_t>(coordinate) * batch_size + robot]
                    = tau;
            }
        }

        std::vector<articulus::SE3<T>> poses_a(static_cast<std::size_t>(bodies) * batch_size);
        std::vector<articulus::SE3<T>> poses_g(static_cast<std::size_t>(bodies) * batch_size);
        articulus::simd::forward_kinematics(aligned, aligned_batch, poses_a.data());
        articulus::simd::forward_kinematics(general, general_batch, poses_g.data());
        for (std::size_t index = 0; index < poses_a.size(); ++index) {
            expect_pose_near(poses_a[index], poses_g[index], static_cast<T>(tolerance),
                "SIMD axis-aligned FK matches the general path");
        }

        articulus::simd::rnea(aligned, aligned_batch);
        articulus::simd::rnea(general, general_batch);
        articulus::simd::aba(aligned, aligned_batch);
        articulus::simd::aba(general, general_batch);
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::size_t index = static_cast<std::size_t>(coordinate) * batch_size + robot;
                const double tau_scale
                    = 1.0 + std::abs(static_cast<double>(general_batch.tau_data()[index]));
                const double acc_scale
                    = 1.0 + std::abs(static_cast<double>(general_batch.a_data()[index]));
                expect_near(aligned_batch.tau_data()[index], general_batch.tau_data()[index],
                    tolerance * tau_scale, "SIMD axis-aligned RNEA matches the general path");
                expect_near(aligned_batch.a_data()[index], general_batch.a_data()[index],
                    tolerance * acc_scale, "SIMD axis-aligned ABA matches the general path");
            }
        }

        std::vector<T> jacobian_a(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> jacobian_g(static_cast<std::size_t>(6) * nv * batch_size);
        articulus::simd::body_jacobian(aligned, aligned_batch, bodies - 1, jacobian_a.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        articulus::simd::body_jacobian(general, general_batch, bodies - 1, jacobian_g.data(),
            articulus::ReferenceFrame::LocalWorldAligned);
        for (std::size_t index = 0; index < jacobian_a.size(); ++index) {
            expect_near(jacobian_a[index], jacobian_g[index], tolerance,
                "SIMD axis-aligned Jacobian matches the general path");
        }
    }

    void run()
    {
        check_batch_matches_tilted<float, articulus::simd::native_width_v<float>>(2e-3);
        check_batch_matches_tilted<float, 1>(2e-3);
        check_batch_matches_tilted<double, articulus::simd::native_width_v<double>>(1e-6);
        check_batch_matches_tilted<double, 1>(1e-6);
    }

} // namespace articulus_test::simd_axis_specialization
