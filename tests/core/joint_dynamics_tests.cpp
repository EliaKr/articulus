#include <cmath>
#include <stdexcept>
#include <vector>

#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::joint_dynamics
{
    using namespace articulus_test::per_robot;

    constexpr double tolerance = 1e-9;
    constexpr double fd_tolerance = 2e-5;

    struct Values
    {
        std::vector<double> armature, damping, friction, scale;
    };

    Values make_values(int nv)
    {
        Values values;
        for (int i = 0; i < nv; ++i) {
            values.armature.push_back(0.05 + 0.03 * (i % 5));
            values.damping.push_back(0.2 + 0.1 * (i % 3));
            values.friction.push_back(0.1 + 0.05 * (i % 4));
            values.scale.push_back(0.2 + 0.1 * (i % 2));
        }
        return values;
    }

    articulus::Model<double> with_values(const articulus::Model<double>& model, const Values& v)
    {
        return model.with_armature(v.armature)
            .with_damping(v.damping)
            .with_friction(v.friction, v.scale);
    }

    double passive(const Values& values, int i, double v)
    {
        const double s = values.scale[static_cast<std::size_t>(i)];
        return values.damping[static_cast<std::size_t>(i)] * v
            + values.friction[static_cast<std::size_t>(i)] * v / std::sqrt(v * v + s * s);
    }

    double slope(const Values& values, int i, double v)
    {
        const double s = values.scale[static_cast<std::size_t>(i)];
        return values.damping[static_cast<std::size_t>(i)]
            + values.friction[static_cast<std::size_t>(i)] * s * s / std::pow(v * v + s * s, 1.5);
    }

    // A dense n x n row-major matrix times a vector.
    std::vector<double> multiply(const std::vector<double>& m, const std::vector<double>& x)
    {
        const std::size_t n = x.size();
        std::vector<double> y(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                y[r] += m[r * n + c] * x[c];
            }
        }
        return y;
    }

    std::vector<double> multiply_transposed(
        const std::vector<double>& m, const std::vector<double>& x)
    {
        const std::size_t n = x.size();
        std::vector<double> y(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                y[c] += m[r * n + c] * x[r];
            }
        }
        return y;
    }

    std::vector<double> add(const std::vector<double>& a, const std::vector<double>& b)
    {
        std::vector<double> y(a);
        for (std::size_t i = 0; i < a.size(); ++i) {
            y[i] += b[i];
        }
        return y;
    }

    void near(const std::vector<double>& actual, const std::vector<double>& expected, double limit,
        const char* message)
    {
        expect(actual.size() == expected.size(), message);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(actual[i], expected[i], limit, message);
        }
    }

    void test_every_algorithm(const articulus::Model<double>& plain)
    {
        const int nv = plain.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const Values values = make_values(nv);
        const articulus::Model<double> model = with_values(plain, values);
        const Inputs<double> in(plain, 1);
        const Results<double> base = scalar_results({ plain }, in);
        const Results<double> out = scalar_results({ model }, in);
        const std::vector<double>& q = in.state.q;
        const std::vector<double>& v = in.state.v;
        const std::vector<double>& a = in.state.a;
        const std::vector<double>& tau = in.state.tau;

        // The definition: everything else must follow from these two.
        std::vector<double> expected_tau = base.tau;
        std::vector<double> expected_M = base.M;
        std::vector<double> expected_dv = base.dtau_dv;
        for (int i = 0; i < nv; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            expected_tau[k] += values.armature[k] * a[k] + passive(values, i, v[k]);
            expected_M[k * n + k] += values.armature[k];
            expected_dv[k * n + k] += slope(values, i, v[k]);
        }
        near(out.tau, expected_tau, tolerance, "RNEA adds the joint terms");
        near(out.M, expected_M, tolerance, "CRBA adds the armature");
        near(out.dtau_dq, base.dtau_dq, tolerance, "the joint terms do not depend on q");
        near(out.dtau_dv, expected_dv, tolerance, "dtau_dv adds the slope");

        // Forward dynamics inverts inverse dynamics.
        articulus::Workspace<double> workspace(model);
        std::vector<double> roundtrip(n);
        articulus::rnea(model, workspace, q.data(), v.data(), out.a.data(), roundtrip.data());
        near(roundtrip, tau, tolerance, "RNEA(ABA(tau)) = tau");

        // Minv is the inverse of M.
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                double value = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    value += out.M[r * n + k] * out.Minv[k * n + c];
                }
                expect_near(value, r == c ? 1.0 : 0.0, tolerance, "M Minv = I");
            }
        }
        near(out.ddq_dtau, out.Minv, tolerance, "da/dtau = Minv");
        near(out.Mx, multiply(out.M, in.da), tolerance, "mass_matvec");
        near(out.z, multiply(out.Minv, in.dtau), tolerance, "inverse_mass_matvec");

        // Derivatives of ABA by central differences of ABA.
        const double step = 1e-6;
        std::vector<double> plus(n), minus(n), q_plus(q.size()), q_minus(q.size()), shifted(n);
        for (std::size_t c = 0; c < n; ++c) {
            std::vector<double> direction(n, 0.0);
            direction[c] = step;
            articulus::integrate(model, q.data(), direction.data(), 1.0, q_plus.data());
            direction[c] = -step;
            articulus::integrate(model, q.data(), direction.data(), 1.0, q_minus.data());
            articulus::aba(model, workspace, q_plus.data(), v.data(), tau.data(), plus.data());
            articulus::aba(model, workspace, q_minus.data(), v.data(), tau.data(), minus.data());
            for (std::size_t r = 0; r < n; ++r) {
                expect_near(out.ddq_dq[r * n + c], (plus[r] - minus[r]) / (2 * step), fd_tolerance,
                    "da/dq against differences");
            }
            shifted = v;
            shifted[c] = v[c] + step;
            articulus::aba(model, workspace, q.data(), shifted.data(), tau.data(), plus.data());
            shifted[c] = v[c] - step;
            articulus::aba(model, workspace, q.data(), shifted.data(), tau.data(), minus.data());
            for (std::size_t r = 0; r < n; ++r) {
                expect_near(out.ddq_dv[r * n + c], (plus[r] - minus[r]) / (2 * step), fd_tolerance,
                    "da/dv against differences");
            }
        }

        // JVPs and VJPs against the dense Jacobians.
        near(out.jvp_dtau,
            add(add(multiply(out.dtau_dq, in.dq), multiply(out.dtau_dv, in.dv)),
                multiply(out.M, in.da)),
            tolerance, "RNEA JVP");
        near(out.jvp_da,
            add(add(multiply(out.ddq_dq, in.dq), multiply(out.ddq_dv, in.dv)),
                multiply(out.Minv, in.dtau)),
            tolerance, "ABA JVP");
        near(out.rnea_q_bar, multiply_transposed(out.dtau_dq, in.tau_bar), tolerance, "RNEA VJP q");
        near(out.rnea_v_bar, multiply_transposed(out.dtau_dv, in.tau_bar), tolerance, "RNEA VJP v");
        near(out.rnea_a_bar, multiply_transposed(out.M, in.tau_bar), tolerance, "RNEA VJP a");
        near(out.aba_q_bar, multiply_transposed(out.ddq_dq, in.a_bar), tolerance, "ABA VJP q");
        near(out.aba_v_bar, multiply_transposed(out.ddq_dv, in.a_bar), tolerance, "ABA VJP v");
        near(out.aba_tau_bar, multiply_transposed(out.Minv, in.a_bar), tolerance, "ABA VJP tau");
        near(out.mass_x_bar, multiply(out.M, in.a_bar), tolerance, "mass_matvec VJP x");
        near(out.inverse_x_bar, multiply(out.Minv, in.a_bar), tolerance, "inverse VJP x");
        near(out.mass_q_bar, base.mass_q_bar, tolerance, "the armature does not depend on q");

        // The inverse product's q cotangent against differences of the product.
        articulus::JvpWorkspace<double> jvp(model);
        std::vector<double> direction(n);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = step * in.dq[i];
        }
        articulus::integrate(model, q.data(), direction.data(), 1.0, q_plus.data());
        articulus::inverse_mass_matvec(
            model, workspace, jvp, q_plus.data(), in.dtau.data(), plus.data());
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = -step * in.dq[i];
        }
        articulus::integrate(model, q.data(), direction.data(), 1.0, q_minus.data());
        articulus::inverse_mass_matvec(
            model, workspace, jvp, q_minus.data(), in.dtau.data(), minus.data());
        double directional = 0.0;
        double cotangent = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            directional += in.a_bar[i] * (plus[i] - minus[i]) / (2 * step);
            cotangent += out.inverse_q_bar[i] * in.dq[i];
        }
        expect_near(cotangent, directional, fd_tolerance, "inverse VJP q against differences");
    }

    // Armature lets a joint that would be singular on its own carry a massless link.
    void test_armature_alone_regularizes()
    {
        articulus::Model<double> model;
        model.add_root();
        model.add_body("massless", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
            articulus::SE3<double>::identity(), articulus::SpatialInertia<double> { });
        const articulus::Model<double> geared = model.with_armature({ 2.0 });
        articulus::Workspace<double> workspace(geared);
        const double q = 0.0, v = 0.0, tau = 3.0;
        double a = 0.0;
        articulus::aba(geared, workspace, &q, &v, &tau, &a);
        expect_near(a, 1.5, tolerance, "tau / armature");
    }

    void test_off_by_default()
    {
        const articulus::Model<double> model = models::branching_tree<double>();
        const articulus::ModelView<double> view = model.view();
        expect(view.armature == nullptr && view.damping == nullptr && view.friction == nullptr,
            "nothing is set by default");
        expect(!view.has_joint_dynamics(), "no joint dynamics by default");
        const articulus::Model<double> gravity_only
            = with_values(model, make_values(model.nv())).with_gravity({ 0.0, 0.0, -1.0 });
        expect(gravity_only.armature().size() == static_cast<std::size_t>(model.nv()),
            "a later copy keeps the values");
    }

    void test_cast_keeps_values()
    {
        const articulus::Model<double> model = models::branching_tree<double>();
        const Values values = make_values(model.nv());
        const articulus::Model<float> cast = with_values(model, values).template cast<float>();
        for (int i = 0; i < model.nv(); ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            expect(cast.armature()[k] == static_cast<float>(values.armature[k]), "armature");
            expect(cast.damping()[k] == static_cast<float>(values.damping[k]), "damping");
            expect(cast.friction()[k] == static_cast<float>(values.friction[k]), "friction");
            expect(cast.friction_velocity()[k] == static_cast<float>(values.scale[k]), "scale");
        }
    }

    void test_joint_info()
    {
        articulus::Model<double> model;
        model.add_root();
        articulus::JointInfo<double> info;
        info.has_damping = true;
        info.damping = 0.4;
        info.has_friction = true;
        info.friction = 0.7;
        const articulus::SpatialInertia<double> inertia
            = articulus::SpatialInertia<double>::from_com(
                1.0, { 0.1, 0.0, 0.0 }, articulus::Mat3<double>::identity());
        model.add_body("described", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
            articulus::SE3<double>::identity(), inertia, info);
        model.add_body("bare", 1, articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<double>::identity(), inertia);
        expect(model.view().damping == nullptr, "metadata alone applies nothing");
        const articulus::Model<double> applied = model.with_joint_info_dynamics(0.1);
        expect_near(applied.damping()[0], 0.4, tolerance, "damping from the metadata");
        expect_near(applied.damping()[1], 0.0, tolerance, "no damping without metadata");
        expect_near(applied.friction()[0], 0.7, tolerance, "friction from the metadata");
        expect_near(applied.friction_velocity()[0], 0.1, tolerance, "the scale");
    }

    void test_invalid_values()
    {
        const articulus::Model<double> model = models::branching_tree<double>();
        const std::vector<double> good(static_cast<std::size_t>(model.nv()), 0.1);
        std::vector<double> negative = good;
        negative[0] = -1.0;
        std::vector<double> infinite = good;
        infinite[0] = std::numeric_limits<double>::infinity();
        std::vector<double> zero = good;
        zero[0] = 0.0;
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_armature({ 1.0 }); }, "wrong size");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_armature(negative); }, "negative armature");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_damping(infinite); }, "infinite damping");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(negative, good); }, "negative friction");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(good, zero); }, "zero velocity scale");
        (void)model.with_friction(zero, good);
    }

    TestCases cases()
    {
        return {
            { "every_algorithm", [] { test_every_algorithm(models::branching_tree<double>()); } },
            { "every_algorithm_mimic",
                [] { test_every_algorithm(simd_mimic::make_model<double>()); } },
            { "every_algorithm_mimic_floating",
                [] { test_every_algorithm(simd_mimic::make_model<double>(true)); } },
            { "armature_alone_regularizes", test_armature_alone_regularizes },
            { "off_by_default", test_off_by_default },
            { "cast_keeps_values", test_cast_keeps_values },
            { "joint_info", test_joint_info },
            { "invalid_values", test_invalid_values },
        };
    }

} // namespace articulus_test::joint_dynamics
