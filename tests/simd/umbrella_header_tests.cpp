#include <articulus/simd.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "../support/test_runner.hpp"

namespace articulus_test::simd_umbrella_header
{

    namespace
    {

        void check(bool condition, const char* message)
        {
            if (!condition) {
                throw std::runtime_error(message);
            }
        }

        articulus::Model<double> make_pendulum()
        {
            articulus::Model<double> model;
            model.add_root();
            const auto inertia = articulus::SpatialInertia<double>::from_com(
                1.0, { 0.5, 0.0, 0.0 }, articulus::Mat3<double>::identity());
            model.add_body("link", 0, articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }),
                articulus::SE3<double>::identity(), inertia);
            return model;
        }

        void test_exposes_full_algorithm_surface()
        {
            const articulus::Model<double> model = make_pendulum();
            constexpr std::size_t batch_size = 4;
            articulus::simd::Workspace<double> workspace(model, batch_size);

            const std::vector<double> q(batch_size, 0.3);
            const std::vector<double> v(batch_size, 0.2);
            const std::vector<double> a(batch_size, 1.5);
            const std::vector<double> tau(batch_size, 0.4);
            const std::vector<double> dq(batch_size, 0.1);
            const std::vector<double> dv(batch_size, -0.2);
            const std::vector<double> da(batch_size, 0.3);
            const std::vector<double> tau_bar(batch_size, 1.0);

            // Mass matrix & matvec family
            std::vector<double> m_inv(batch_size, 0.0);
            std::vector<double> mv(batch_size, 0.0);
            std::vector<double> minv_v(batch_size, 0.0);
            articulus::simd::inverse_mass_matrix(model, workspace, q.data(), m_inv.data());
            articulus::simd::mass_matvec(model, workspace, q.data(), v.data(), mv.data());
            articulus::simd::inverse_mass_matvec(
                model, workspace, q.data(), tau.data(), minv_v.data());
            check(m_inv[0] > 0.0, "inverse_mass_matrix positive");
            check(std::isfinite(mv[0]), "mass_matvec finite");
            check(std::isfinite(minv_v[0]), "inverse_mass_matvec finite");

            // Dense derivatives
            std::vector<double> dtau_dq(batch_size, 0.0);
            std::vector<double> dtau_dv(batch_size, 0.0);
            std::vector<double> dtau_da(batch_size, 0.0);
            articulus::simd::rnea_derivatives(model, workspace, q.data(), v.data(), a.data(),
                static_cast<const double*>(nullptr), dtau_dq.data(), dtau_dv.data(),
                dtau_da.data());
            check(dtau_da[0] > 0.0, "rnea_derivatives dtau_da positive");

            // JVP
            std::vector<double> tau_out(batch_size, 0.0);
            std::vector<double> dtau(batch_size, 0.0);
            articulus::simd::rnea_jvp(model, workspace, q.data(), v.data(), a.data(), dq.data(),
                dv.data(), da.data(), tau_out.data(), dtau.data());
            check(std::isfinite(dtau[0]), "rnea_jvp finite");

            // VJP
            std::vector<double> q_bar(batch_size, 0.0);
            std::vector<double> v_bar(batch_size, 0.0);
            std::vector<double> a_bar(batch_size, 0.0);
            articulus::simd::rnea_vjp(model, workspace, q.data(), v.data(), a.data(),
                tau_bar.data(), tau_out.data(), q_bar.data(), v_bar.data(), a_bar.data());
            check(std::isfinite(q_bar[0]), "rnea_vjp finite");

            // Simulation step & step derivatives
            std::vector<double> q_next(batch_size, 0.0);
            std::vector<double> v_next(batch_size, 0.0);
            articulus::simd::step(model, workspace, q.data(), v.data(), tau.data(), 0.01,
                q_next.data(), v_next.data());
            check(std::isfinite(q_next[0]), "step finite");

            std::vector<double> dq_next_dq(batch_size, 0.0);
            std::vector<double> dq_next_dv(batch_size, 0.0);
            std::vector<double> dq_next_dtau(batch_size, 0.0);
            std::vector<double> dv_next_dq(batch_size, 0.0);
            std::vector<double> dv_next_dv(batch_size, 0.0);
            std::vector<double> dv_next_dtau(batch_size, 0.0);
            articulus::simd::step_derivatives(model, workspace, q.data(), v.data(), tau.data(),
                0.01, q_next.data(), v_next.data(), dq_next_dq.data(), dq_next_dv.data(),
                dq_next_dtau.data(), dv_next_dq.data(), dv_next_dv.data(), dv_next_dtau.data());
            check(std::isfinite(dq_next_dq[0]), "step_derivatives finite");
        }

    } // namespace

    TestCases cases()
    {
        return {
            { "exposes_full_algorithm_surface", &test_exposes_full_algorithm_surface },
        };
    }

} // namespace articulus_test::simd_umbrella_header
