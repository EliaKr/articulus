#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::joint_dynamics
{
    using namespace articulus_test::per_robot;

    template <class T> constexpr T tight_tolerance()
    {
        return std::is_same_v<T, float> ? T(5e-4) : T(1e-9);
    }

    template <class T> constexpr T fd_tolerance()
    {
        return std::is_same_v<T, float> ? T(5e-2) : T(2e-5);
    }

    template <class T> struct Values
    {
        std::vector<T> armature, damping, friction, scale;
    };

    template <class T> Values<T> make_values(int nv, T fixed_scale = T(0))
    {
        Values<T> values;
        for (int i = 0; i < nv; ++i) {
            values.armature.push_back(T(0.05) + T(0.03) * T(i % 5));
            values.damping.push_back(T(0.2) + T(0.1) * T(i % 3));
            values.friction.push_back(T(0.1) + T(0.05) * T(i % 4));
            values.scale.push_back(fixed_scale > T(0) ? fixed_scale : (T(0.2) + T(0.1) * T(i % 2)));
        }
        return values;
    }

    template <class T>
    articulus::Model<T> with_values(const articulus::Model<T>& model, const Values<T>& v)
    {
        return model.with_armature(v.armature)
            .with_damping(v.damping)
            .with_friction(v.friction, v.scale);
    }

    template <class T> T passive(const Values<T>& values, int i, T v)
    {
        const T s = values.scale[static_cast<std::size_t>(i)];
        return values.damping[static_cast<std::size_t>(i)] * v
            + values.friction[static_cast<std::size_t>(i)] * v / std::sqrt(v * v + s * s);
    }

    template <class T> T slope(const Values<T>& values, int i, T v)
    {
        const T s = values.scale[static_cast<std::size_t>(i)];
        const T squared = v * v + s * s;
        return values.damping[static_cast<std::size_t>(i)]
            + values.friction[static_cast<std::size_t>(i)] * s * s / (squared * std::sqrt(squared));
    }

    // A dense n x n row-major matrix times a vector.
    template <class T> std::vector<T> multiply(const std::vector<T>& m, const std::vector<T>& x)
    {
        const std::size_t n = x.size();
        std::vector<T> y(n, T(0));
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                y[r] += m[r * n + c] * x[c];
            }
        }
        return y;
    }

    template <class T>
    std::vector<T> multiply_transposed(const std::vector<T>& m, const std::vector<T>& x)
    {
        const std::size_t n = x.size();
        std::vector<T> y(n, T(0));
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                y[c] += m[r * n + c] * x[r];
            }
        }
        return y;
    }

    template <class T> std::vector<T> add(const std::vector<T>& a, const std::vector<T>& b)
    {
        std::vector<T> y(a);
        for (std::size_t i = 0; i < a.size(); ++i) {
            y[i] += b[i];
        }
        return y;
    }

    template <class T>
    void near(
        const std::vector<T>& actual, const std::vector<T>& expected, T limit, const char* message)
    {
        expect(actual.size() == expected.size(), message);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const T tol
                = std::is_same_v<T, float> ? limit * std::max(T(1), std::abs(expected[i])) : limit;
            expect_near(actual[i], expected[i], tol, message);
        }
    }

    template <class T> void test_every_algorithm(const articulus::Model<T>& plain)
    {
        const int nv = plain.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const T tol = tight_tolerance<T>();
        const T fd_tol = fd_tolerance<T>();
        const Values<T> values = make_values<T>(nv);
        const articulus::Model<T> model = with_values(plain, values);
        const Inputs<T> in(plain, 1);
        const Results<T> base = scalar_results({ plain }, in);
        const Results<T> out = scalar_results({ model }, in);
        const std::vector<T>& q = in.state.q;
        const std::vector<T>& v = in.state.v;
        const std::vector<T>& a = in.state.a;
        const std::vector<T>& tau = in.state.tau;

        // The definition: everything else must follow from these two.
        std::vector<T> expected_tau = base.tau;
        std::vector<T> expected_M = base.M;
        std::vector<T> expected_dv = base.dtau_dv;
        for (int i = 0; i < nv; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            expected_tau[k] += values.armature[k] * a[k] + passive(values, i, v[k]);
            expected_M[k * n + k] += values.armature[k];
            expected_dv[k * n + k] += slope(values, i, v[k]);
        }
        near(out.tau, expected_tau, tol, "RNEA adds the joint terms");
        near(out.M, expected_M, tol, "CRBA adds the armature");
        near(out.dtau_dq, base.dtau_dq, tol, "the joint terms do not depend on q");
        near(out.dtau_dv, expected_dv, tol, "dtau_dv adds the slope");

        // Forward dynamics inverts inverse dynamics.
        articulus::Workspace<T> workspace(model);
        std::vector<T> roundtrip(n);
        articulus::rnea(model, workspace, q.data(), v.data(), out.a.data(), roundtrip.data());
        near(roundtrip, tau, tol, "RNEA(ABA(tau)) = tau");

        // Minv is the inverse of M.
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                T value = T(0);
                for (std::size_t k = 0; k < n; ++k) {
                    value += out.M[r * n + k] * out.Minv[k * n + c];
                }
                expect_near(value, r == c ? T(1) : T(0), tol, "M Minv = I");
            }
        }
        near(out.ddq_dtau, out.Minv, tol, "da/dtau = Minv");
        near(out.Mx, multiply(out.M, in.da), tol, "mass_matvec");
        near(out.z, multiply(out.Minv, in.dtau), tol, "inverse_mass_matvec");

        // Derivatives of ABA by central differences of ABA.
        const T step = std::is_same_v<T, float> ? T(2e-3) : T(1e-6);
        std::vector<T> plus(n), minus(n), q_plus(q.size()), q_minus(q.size()), shifted(n);
        for (std::size_t c = 0; c < n; ++c) {
            std::vector<T> direction(n, T(0));
            direction[c] = step;
            articulus::integrate(model, q.data(), direction.data(), T(1), q_plus.data());
            direction[c] = -step;
            articulus::integrate(model, q.data(), direction.data(), T(1), q_minus.data());
            articulus::aba(model, workspace, q_plus.data(), v.data(), tau.data(), plus.data());
            articulus::aba(model, workspace, q_minus.data(), v.data(), tau.data(), minus.data());
            for (std::size_t r = 0; r < n; ++r) {
                const T fd = (plus[r] - minus[r]) / (T(2) * step);
                const T limit
                    = std::is_same_v<T, float> ? fd_tol * std::max(T(1), std::abs(fd)) : fd_tol;
                expect_near(out.ddq_dq[r * n + c], fd, limit, "da/dq against differences");
            }
            shifted = v;
            shifted[c] = v[c] + step;
            articulus::aba(model, workspace, q.data(), shifted.data(), tau.data(), plus.data());
            shifted[c] = v[c] - step;
            articulus::aba(model, workspace, q.data(), shifted.data(), tau.data(), minus.data());
            for (std::size_t r = 0; r < n; ++r) {
                const T fd = (plus[r] - minus[r]) / (T(2) * step);
                const T limit
                    = std::is_same_v<T, float> ? fd_tol * std::max(T(1), std::abs(fd)) : fd_tol;
                expect_near(out.ddq_dv[r * n + c], fd, limit, "da/dv against differences");
            }
        }

        // JVPs and VJPs against the dense Jacobians.
        near(out.jvp_dtau,
            add(add(multiply(out.dtau_dq, in.dq), multiply(out.dtau_dv, in.dv)),
                multiply(out.M, in.da)),
            tol, "RNEA JVP");
        near(out.jvp_da,
            add(add(multiply(out.ddq_dq, in.dq), multiply(out.ddq_dv, in.dv)),
                multiply(out.Minv, in.dtau)),
            tol, "ABA JVP");
        near(out.rnea_q_bar, multiply_transposed(out.dtau_dq, in.tau_bar), tol, "RNEA VJP q");
        near(out.rnea_v_bar, multiply_transposed(out.dtau_dv, in.tau_bar), tol, "RNEA VJP v");
        near(out.rnea_a_bar, multiply_transposed(out.M, in.tau_bar), tol, "RNEA VJP a");
        near(out.aba_q_bar, multiply_transposed(out.ddq_dq, in.a_bar), tol, "ABA VJP q");
        near(out.aba_v_bar, multiply_transposed(out.ddq_dv, in.a_bar), tol, "ABA VJP v");
        near(out.aba_tau_bar, multiply_transposed(out.Minv, in.a_bar), tol, "ABA VJP tau");
        near(out.mass_x_bar, multiply(out.M, in.a_bar), tol, "mass_matvec VJP x");
        near(out.inverse_x_bar, multiply(out.Minv, in.a_bar), tol, "inverse VJP x");
        near(out.mass_q_bar, base.mass_q_bar, tol, "the armature does not depend on q");

        // The inverse product's q cotangent against differences of the product.
        articulus::JvpWorkspace<T> jvp(model);
        std::vector<T> direction(n);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = step * in.dq[i];
        }
        articulus::integrate(model, q.data(), direction.data(), T(1), q_plus.data());
        articulus::inverse_mass_matvec(
            model, workspace, jvp, q_plus.data(), in.dtau.data(), plus.data());
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = -step * in.dq[i];
        }
        articulus::integrate(model, q.data(), direction.data(), T(1), q_minus.data());
        articulus::inverse_mass_matvec(
            model, workspace, jvp, q_minus.data(), in.dtau.data(), minus.data());
        T directional = T(0);
        T cotangent = T(0);
        for (std::size_t i = 0; i < n; ++i) {
            directional += in.a_bar[i] * (plus[i] - minus[i]) / (T(2) * step);
            cotangent += out.inverse_q_bar[i] * in.dq[i];
        }
        const T limit
            = std::is_same_v<T, float> ? fd_tol * std::max(T(1), std::abs(directional)) : fd_tol;
        expect_near(cotangent, directional, limit, "inverse VJP q against differences");
    }

    // Exact v == 0 passive torque (0) and slope (damping + friction / scale), plus a sharp
    // velocity transition scale (1e-3) at v == 0, in the knee (|v| ~ 1e-3), and in saturation.
    template <class T> void test_zero_velocity_and_small_scale()
    {
        const articulus::Model<T> plain = models::branching_tree<T>();
        const int nv = plain.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-9);
        const Values<T> values = make_values<T>(nv, T(1e-3));
        const articulus::Model<T> model = with_values(plain, values);
        const articulus::ModelView<T> view = model.view();

        // Direct ModelView check at exact v == 0 and small scale 1e-3.
        for (int i = 0; i < nv; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            const T expected_slope = values.damping[k] + values.friction[k] / values.scale[k];
            expect_near(view.joint_passive_torque(i, 0, T(0)), T(0), T(0),
                "passive torque at exact v == 0 must be 0");
            expect_near(view.joint_passive_slope(i, 0, T(0)), expected_slope,
                tol * std::max(T(1), std::abs(expected_slope)),
                "passive slope at exact v == 0 must be damping + friction / scale");
        }

        // Full dynamics + derivatives at exact v == 0, knee |v| ~ 1e-3, and saturated |v| ~ 0.5.
        for (const T velocity_scale : { T(0), T(1e-3), T(0.5) }) {
            Inputs<T> in(plain, 1);
            for (std::size_t i = 0; i < n; ++i) {
                const T sign = (i % 2 == 0) ? T(1) : T(-1);
                in.state.v[i] = velocity_scale == T(0)
                    ? T(0)
                    : sign * velocity_scale * (T(1) + T(0.25) * T(i % 3));
            }
            const Results<T> base = scalar_results({ plain }, in);
            const Results<T> out = scalar_results({ model }, in);

            std::vector<T> expected_tau = base.tau;
            std::vector<T> expected_dv = base.dtau_dv;
            for (int i = 0; i < nv; ++i) {
                const std::size_t k = static_cast<std::size_t>(i);
                const T vk = in.state.v[k];
                const T passive_k = vk == T(0) ? T(0) : passive(values, i, vk);
                const T slope_k = vk == T(0)
                    ? (values.damping[k] + values.friction[k] / values.scale[k])
                    : slope(values, i, vk);
                expected_tau[k] += values.armature[k] * in.state.a[k] + passive_k;
                expected_dv[k * n + k] += slope_k;
            }
            near(out.tau, expected_tau, tol, "small-scale RNEA");
            near(out.dtau_dv, expected_dv, tol, "small-scale dtau_dv");

            // ABA roundtrip and JVP/VJP consistency under the sharp friction scale.
            articulus::Workspace<T> workspace(model);
            std::vector<T> roundtrip(n);
            articulus::rnea(model, workspace, in.state.q.data(), in.state.v.data(), out.a.data(),
                roundtrip.data());
            near(roundtrip, in.state.tau, tol, "small-scale RNEA(ABA(tau)) = tau");
            near(out.jvp_dtau,
                add(add(multiply(out.dtau_dq, in.dq), multiply(out.dtau_dv, in.dv)),
                    multiply(out.M, in.da)),
                tol, "small-scale RNEA JVP");
            near(out.jvp_da,
                add(add(multiply(out.ddq_dq, in.dq), multiply(out.ddq_dv, in.dv)),
                    multiply(out.Minv, in.dtau)),
                tol, "small-scale ABA JVP");
            near(out.rnea_v_bar, multiply_transposed(out.dtau_dv, in.tau_bar), tol,
                "small-scale RNEA VJP v");
            near(out.aba_v_bar, multiply_transposed(out.ddq_dv, in.a_bar), tol,
                "small-scale ABA VJP v");

            // In double, verify dtau_dv and ddq_dv directly against fine central FD resolving
            // the s = 1e-3 transition knee (h = 1e-7 << 1e-3).
            if constexpr (std::is_same_v<T, double>) {
                const double h = 1e-7;
                std::vector<double> plus(n), minus(n), shifted(n);
                for (std::size_t c = 0; c < n; ++c) {
                    shifted = in.state.v;
                    shifted[c] = in.state.v[c] + h;
                    articulus::rnea(model, workspace, in.state.q.data(), shifted.data(),
                        in.state.a.data(), plus.data());
                    shifted[c] = in.state.v[c] - h;
                    articulus::rnea(model, workspace, in.state.q.data(), shifted.data(),
                        in.state.a.data(), minus.data());
                    for (std::size_t r = 0; r < n; ++r) {
                        const double fd = (plus[r] - minus[r]) / (2.0 * h);
                        expect_near(out.dtau_dv[r * n + c], fd, 1e-4 * std::max(1.0, std::abs(fd)),
                            "small-scale dtau_dv vs FD");
                    }
                    shifted = in.state.v;
                    shifted[c] = in.state.v[c] + h;
                    articulus::aba(model, workspace, in.state.q.data(), shifted.data(),
                        in.state.tau.data(), plus.data());
                    shifted[c] = in.state.v[c] - h;
                    articulus::aba(model, workspace, in.state.q.data(), shifted.data(),
                        in.state.tau.data(), minus.data());
                    for (std::size_t r = 0; r < n; ++r) {
                        const double fd = (plus[r] - minus[r]) / (2.0 * h);
                        expect_near(out.ddq_dv[r * n + c], fd, 1e-4 * std::max(1.0, std::abs(fd)),
                            "small-scale ddq_dv vs FD");
                    }
                }
            }
        }
    }

    // Armature lets a joint that would be singular on its own carry a massless link.
    template <class T> void test_armature_alone_regularizes()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("massless", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
        const articulus::Model<T> geared = model.with_armature({ T(2) });
        articulus::Workspace<T> workspace(geared);
        const T q = T(0), v = T(0), tau = T(3);
        T a = T(0);
        articulus::aba(geared, workspace, &q, &v, &tau, &a);
        expect_near(a, T(1.5), tight_tolerance<T>(), "tau / armature");
    }

    void test_off_by_default()
    {
        const articulus::Model<double> model = models::branching_tree<double>();
        const articulus::ModelView<double> view = model.view();
        expect(view.armature == nullptr && view.damping == nullptr && view.friction == nullptr,
            "nothing is set by default");
        expect(!view.has_joint_dynamics(), "no joint dynamics by default");
        const articulus::Model<double> gravity_only
            = with_values(model, make_values<double>(model.nv())).with_gravity({ 0.0, 0.0, -1.0 });
        expect(gravity_only.armature().size() == static_cast<std::size_t>(model.nv()),
            "a later copy keeps the values");
    }

    void test_cast_keeps_values()
    {
        const articulus::Model<double> model = models::branching_tree<double>();
        const Values<double> values = make_values<double>(model.nv());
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
        expect_near(applied.damping()[0], 0.4, tight_tolerance<double>(), "damping from metadata");
        expect_near(applied.damping()[1], 0.0, tight_tolerance<double>(), "no damping");
        expect_near(
            applied.friction()[0], 0.7, tight_tolerance<double>(), "friction from metadata");
        expect_near(applied.friction_velocity()[0], 0.1, tight_tolerance<double>(), "the scale");
    }

    template <class T> void test_invalid_values()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        const std::vector<T> good(static_cast<std::size_t>(model.nv()), T(0.1));
        std::vector<T> negative = good;
        negative[0] = T(-1);
        std::vector<T> infinite = good;
        infinite[0] = std::numeric_limits<T>::infinity();
        std::vector<T> nan = good;
        nan[0] = std::numeric_limits<T>::quiet_NaN();
        std::vector<T> zero = good;
        zero[0] = T(0);
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_armature({ T(1) }); }, "wrong size");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_armature(negative); }, "negative armature");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_armature(nan); }, "NaN armature");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_armature(infinite); }, "infinite armature");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_damping(negative); }, "negative damping");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_damping(nan); }, "NaN damping");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_damping(infinite); }, "infinite damping");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(negative, good); }, "negative friction");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(nan, good); }, "NaN friction");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(infinite, good); }, "infinite friction");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(good, zero); }, "zero velocity scale");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(good, negative); }, "negative velocity scale");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(good, nan); }, "NaN velocity scale");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(good, infinite); }, "infinite velocity scale");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(good, T(-0.1)); }, "scalar negative velocity scale");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_friction(good, std::numeric_limits<T>::quiet_NaN()); },
            "scalar NaN velocity scale");
        (void)model.with_friction(zero, good);
    }

    TestCases cases()
    {
        return {
            { "every_algorithm<double>",
                [] { test_every_algorithm(models::branching_tree<double>()); } },
            { "every_algorithm<float>",
                [] { test_every_algorithm(models::branching_tree<float>()); } },
            { "every_algorithm_mimic<double>",
                [] { test_every_algorithm(simd_mimic::make_model<double>()); } },
            { "every_algorithm_mimic<float>",
                [] { test_every_algorithm(simd_mimic::make_model<float>()); } },
            { "every_algorithm_mimic_floating<double>",
                [] { test_every_algorithm(simd_mimic::make_model<double>(true)); } },
            { "every_algorithm_mimic_floating<float>",
                [] { test_every_algorithm(simd_mimic::make_model<float>(true)); } },
            { "zero_velocity_and_small_scale<double>",
                [] { test_zero_velocity_and_small_scale<double>(); } },
            { "zero_velocity_and_small_scale<float>",
                [] { test_zero_velocity_and_small_scale<float>(); } },
            { "armature_alone_regularizes<double>",
                [] { test_armature_alone_regularizes<double>(); } },
            { "armature_alone_regularizes<float>",
                [] { test_armature_alone_regularizes<float>(); } },
            { "off_by_default", test_off_by_default },
            { "cast_keeps_values", test_cast_keeps_values },
            { "joint_info", test_joint_info },
            { "invalid_values<double>", [] { test_invalid_values<double>(); } },
            { "invalid_values<float>", [] { test_invalid_values<float>(); } },
        };
    }

} // namespace articulus_test::joint_dynamics
