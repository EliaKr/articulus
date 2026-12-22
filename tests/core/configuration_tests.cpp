#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/configuration_derivative_cases.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_configuration
{

    // neutral() and zero() (free functions and Model members), including the neutral value of
    // one-sided position limits.
    void test_neutral_and_zero()
    {
        using T = double;
        // One body per joint family: revolute (bounded to [-0.5, 0.75]), prismatic, continuous,
        // SO(2), SO(3), SE(2), SE(3).
        const articulus::Model<T> model = models::joint_family_chain<T>();
        const int revolute = 1;
        const int so3 = 5;
        std::vector<T> q(model.nq());

        articulus::neutral(model, q.data());
        expect(
            articulus::is_configuration_valid(model, q.data()), "neutral configuration is invalid");
        expect_near(q[model.q_index()[revolute]], 0.125, 1e-14, "neutral revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "neutral SO(3) configuration");

        articulus::zero(model, q.data());
        expect_near(q[model.q_index()[revolute]], 0.0, 1e-14, "zero revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "zero SO(3) configuration");
        expect(articulus::is_configuration_valid(model, q.data()),
            "zero configuration is invalid as a manifold value");

        model.zero_configuration(q.data());
        expect_near(q[model.q_index()[revolute]], 0.0, 1e-14, "Model zero revolute configuration");
        expect_near(q[model.q_index()[so3]], 1.0, 1e-14, "Model zero SO(3) configuration");

        model.neutral_configuration(q.data());
        expect(articulus::is_configuration_valid(model, q.data()),
            "Model neutral configuration is invalid");
        expect_near(
            q[model.q_index()[revolute]], 0.125, 1e-14, "Model neutral revolute configuration");

        const auto check_one_sided_neutral
            = [](T bound, bool lower_bound, T expected, const char* message) {
                  articulus::Model<T> one_sided_model;
                  one_sided_model.add_root();
                  articulus::JointInfo<T> limit;
                  limit.limits.has_position_limits = true;
                  const T unbounded = std::numeric_limits<T>::max();
                  if (lower_bound) {
                      limit.limits.position_lower = bound;
                      limit.limits.position_upper = unbounded;
                  } else {
                      limit.limits.position_lower = -unbounded;
                      limit.limits.position_upper = bound;
                  }
                  one_sided_model.add_body("one_sided", 0,
                      articulus::JointModel<T>::prismatic({ 1.0, 0.0, 0.0 }),
                      articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { }, limit);
                  T one_sided_q[1] { };
                  articulus::neutral(one_sided_model, one_sided_q);
                  expect_near(one_sided_q[0], expected, 1e-14, message);
              };
        check_one_sided_neutral(0.4, true, 0.4, "one-sided lower neutral endpoint");
        check_one_sided_neutral(-0.4, false, -0.4, "one-sided upper neutral endpoint");
        check_one_sided_neutral(-0.4, true, 0.0, "one-sided lower neutral zero");
        check_one_sided_neutral(0.4, false, 0.0, "one-sided upper neutral zero");
    }

    // Random configurations are valid, respect scalar limits and principal angles, and
    // integrate/difference/distance/interpolate round-trip on them.
    void test_random_round_trips()
    {
        using T = double;
        // One body per joint family: revolute (bounded to [-0.5, 0.75]), prismatic, continuous,
        // SO(2), SO(3), SE(2), SE(3).
        const articulus::Model<T> model = models::joint_family_chain<T>();
        const int revolute = 1;
        const int continuous = 3;
        const int so2 = 4;
        std::mt19937_64 generator(0x5a17c9e3ULL);
        std::vector<T> q(model.nq());
        std::vector<T> next(model.nq());
        std::vector<T> midpoint(model.nq());
        std::vector<T> delta(model.nv());
        std::vector<T> half_delta(model.nv());
        std::vector<T> v(model.nv());
        for (int iteration = 0; iteration < 128; ++iteration) {
            articulus::random_configuration(model, generator, q.data(), 2.0);
            expect(articulus::is_configuration_valid(model, q.data()),
                "random configuration is invalid");
            expect(q[model.q_index()[revolute]] >= -0.5 && q[model.q_index()[revolute]] <= 0.75,
                "random configuration violates scalar position limits");
            expect(std::abs(q[model.q_index()[continuous]]) <= articulus::math::constants<T>::pi,
                "random continuous configuration is not principal");
            expect(std::abs(q[model.q_index()[so2]]) <= articulus::math::constants<T>::pi,
                "random SO(2) configuration is not principal");

            // Integration is geometric and does not clamp informational joint
            // limits. Start the bounded joint in its interior for this round-trip.
            q[model.q_index()[revolute]] = 0.0;
            for (T& value : v) {
                value = std::uniform_real_distribution<T>(-0.2, 0.2)(generator);
            }
            const T dt = 0.03;
            articulus::integrate(model, q.data(), v.data(), dt, next.data());
            expect(articulus::is_configuration_valid(model, next.data()),
                "integrated configuration is invalid");
            articulus::difference(model, q.data(), next.data(), delta.data());
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(delta[coordinate], dt * v[coordinate], 3e-10,
                    "configuration integrate/difference mismatch");
            }
            expect_near(articulus::distance(model, q.data(), next.data()),
                std::sqrt(std::inner_product(delta.begin(), delta.end(), delta.begin(), T(0))),
                3e-12, "configuration distance mismatch");

            articulus::interpolate(model, q.data(), next.data(), T(0.5), midpoint.data());
            articulus::difference(model, q.data(), midpoint.data(), half_delta.data());
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                expect_near(half_delta[coordinate], T(0.5) * delta[coordinate], 3e-10,
                    "configuration interpolate mismatch");
            }
            expect_near(articulus::distance(model, q.data(), q.data()), 0.0, 1e-14,
                "configuration self-distance");
        }
    }

    // A zero quaternion is not a valid configuration, a non-positive unbounded sampling range is
    // rejected, and an empty model accepts null buffers.
    void test_invalid_and_empty()
    {
        using T = double;
        const articulus::Model<T> model = models::joint_family_chain<T>();
        const int so3 = 5;
        std::mt19937_64 generator(0x5a17c9e3ULL);
        std::vector<T> q(model.nq());
        articulus::neutral(model, q.data());
        const int so3_q = model.q_index()[so3];
        q[so3_q] = 0.0;
        q[so3_q + 1] = 0.0;
        q[so3_q + 2] = 0.0;
        q[so3_q + 3] = 0.0;
        expect(!articulus::is_configuration_valid(model, q.data()),
            "zero quaternion accepted as a configuration");

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::random_configuration(model, generator, q.data(), T(0)); },
            "non-positive unbounded random range accepted");

        articulus::Model<T> empty;
        std::mt19937_64 empty_generator(7);
        articulus::random_configuration(empty, empty_generator, static_cast<T*>(nullptr));
        articulus::neutral(empty, static_cast<T*>(nullptr));
        expect(articulus::is_configuration_valid(empty, static_cast<const T*>(nullptr)),
            "empty configuration is invalid");
        expect_near(articulus::distance(
                        empty, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr)),
            0.0, 0.0, "empty configuration distance");
    }

    namespace cd = articulus_test::configuration_derivatives;

    // The JVPs of integrate, difference and interpolate against central finite differences on the
    // manifold (every configuration moved by integrate along its tangent, outputs compared with
    // difference), for every joint type, a fixed and a mimic joint.
    void test_derivative_jvps_match_finite_differences()
    {
        using T = double;
        const articulus::Model<T> model = cd::make_model<T>();
        const auto states = cd::make_states<T>(4, 0x1c0ffeeU);
        const int nq = model.nq();
        const int nv = model.nv();
        const T h = 1e-6;
        const auto moved = [&](const T* q, const T* direction, T scale) {
            std::vector<T> step(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                step[i] = direction[i] * scale;
            }
            std::vector<T> result(static_cast<std::size_t>(nq));
            articulus::integrate(model, q, step.data(), T(1), result.data());
            return result;
        };
        const auto central = [&](const std::vector<T>& minus, const std::vector<T>& plus) {
            std::vector<T> result(static_cast<std::size_t>(nv));
            articulus::difference(model, minus.data(), plus.data(), result.data());
            for (T& value : result) {
                value /= 2 * h;
            }
            return result;
        };
        for (int k = 0; k < states.robots; ++k) {
            const T* q_from = states.q_from.data() + k * nq;
            const T* q_to = states.q_to.data() + k * nq;
            const T* v = states.v.data() + k * nv;
            const T* dq_from = states.dq_from.data() + k * nv;
            const T* dq_to = states.dq_to.data() + k * nv;
            const T* dv = states.dv.data() + k * nv;
            std::vector<T> value(static_cast<std::size_t>(nq));
            std::vector<T> tangent(static_cast<std::size_t>(nv));

            articulus::integrate_jvp(
                model, q_from, v, T(cd::dt), dq_from, dv, value.data(), tangent.data());
            std::vector<T> v_plus(v, v + nv);
            std::vector<T> v_minus(v, v + nv);
            for (int i = 0; i < nv; ++i) {
                v_plus[i] += h * dv[i];
                v_minus[i] -= h * dv[i];
            }
            std::vector<T> plus(static_cast<std::size_t>(nq));
            std::vector<T> minus(static_cast<std::size_t>(nq));
            articulus::integrate(
                model, moved(q_from, dq_from, h).data(), v_plus.data(), T(cd::dt), plus.data());
            articulus::integrate(
                model, moved(q_from, dq_from, -h).data(), v_minus.data(), T(cd::dt), minus.data());
            auto expected = central(minus, plus);
            for (int i = 0; i < nv; ++i) {
                expect_near(tangent[i], expected[i], 1e-7, "integrate_jvp finite difference");
            }

            std::vector<T> difference_value(static_cast<std::size_t>(nv));
            articulus::difference_jvp(
                model, q_from, q_to, dq_from, dq_to, difference_value.data(), tangent.data());
            std::vector<T> difference_plus(static_cast<std::size_t>(nv));
            std::vector<T> difference_minus(static_cast<std::size_t>(nv));
            articulus::difference(model, moved(q_from, dq_from, h).data(),
                moved(q_to, dq_to, h).data(), difference_plus.data());
            articulus::difference(model, moved(q_from, dq_from, -h).data(),
                moved(q_to, dq_to, -h).data(), difference_minus.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(tangent[i], (difference_plus[i] - difference_minus[i]) / (2 * h), 1e-7,
                    "difference_jvp finite difference");
            }

            articulus::interpolate_jvp(model, q_from, q_to, T(cd::alpha), dq_from, dq_to,
                T(cd::dalpha), value.data(), tangent.data());
            articulus::interpolate(model, moved(q_from, dq_from, h).data(),
                moved(q_to, dq_to, h).data(), T(cd::alpha + h * cd::dalpha), plus.data());
            articulus::interpolate(model, moved(q_from, dq_from, -h).data(),
                moved(q_to, dq_to, -h).data(), T(cd::alpha - h * cd::dalpha), minus.data());
            expected = central(minus, plus);
            for (int i = 0; i < nv; ++i) {
                expect_near(tangent[i], expected[i], 1e-7, "interpolate_jvp finite difference");
            }
        }
    }

    // <bar, JVP(u)> = <VJP(bar), u> for the three maps, and the dense Jacobians applied to the
    // tangents reproduce the JVPs; the JVPs' values are the plain functions'.
    template <class T> void test_derivative_adjoints_and_dense()
    {
        const articulus::Model<T> model = cd::make_model<T>();
        const auto states = cd::make_states<T>(5, 0x5eed5U);
        const auto r = cd::scalar_results(model, states);
        const int nq = model.nq();
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
        const auto dot = [nv](const T* a, const T* b) {
            T sum { };
            for (int i = 0; i < nv; ++i) {
                sum += a[i] * b[i];
            }
            return sum;
        };
        const auto apply = [nv](const T* matrix, const T* x, int row) {
            T sum { };
            for (int c = 0; c < nv; ++c) {
                sum += matrix[row * nv + c] * x[c];
            }
            return sum;
        };
        for (int k = 0; k < states.robots; ++k) {
            const std::size_t q_offset = static_cast<std::size_t>(k) * nq;
            const std::size_t v_offset = static_cast<std::size_t>(k) * nv;
            const std::size_t m_offset = static_cast<std::size_t>(k) * nv * nv;
            const T* bar = states.bar.data() + v_offset;
            const T* dq_from = states.dq_from.data() + v_offset;
            const T* dq_to = states.dq_to.data() + v_offset;
            const T* dv = states.dv.data() + v_offset;

            expect_near(dot(bar, r.dq_next.data() + v_offset),
                dot(r.integrate_q_bar.data() + v_offset, dq_from)
                    + dot(r.integrate_v_bar.data() + v_offset, dv),
                tolerance, "integrate VJP is the JVP's adjoint");
            expect_near(dot(bar, r.ddifference.data() + v_offset),
                dot(r.difference_from_bar.data() + v_offset, dq_from)
                    + dot(r.difference_to_bar.data() + v_offset, dq_to),
                tolerance, "difference VJP is the JVP's adjoint");
            expect_near(dot(bar, r.dinterpolated.data() + v_offset),
                dot(r.interpolate_from_bar.data() + v_offset, dq_from)
                    + dot(r.interpolate_to_bar.data() + v_offset, dq_to)
                    + r.alpha_bar[k] * T(cd::dalpha),
                tolerance, "interpolate VJP is the JVP's adjoint");

            for (int row = 0; row < nv; ++row) {
                expect_near(apply(r.dq_next_dq.data() + m_offset, dq_from, row)
                        + apply(r.dq_next_dv.data() + m_offset, dv, row),
                    r.dq_next[v_offset + row], tolerance, "integrate_derivatives match the JVP");
                expect_near(apply(r.dv_dq_from.data() + m_offset, dq_from, row)
                        + apply(r.dv_dq_to.data() + m_offset, dq_to, row),
                    r.ddifference[v_offset + row], tolerance,
                    "difference_derivatives match the JVP");
                expect_near(apply(r.dq_dq_from.data() + m_offset, dq_from, row)
                        + apply(r.dq_dq_to.data() + m_offset, dq_to, row)
                        + r.dq_dalpha[v_offset + row] * T(cd::dalpha),
                    r.dinterpolated[v_offset + row], tolerance,
                    "interpolate_derivatives match the JVP");
                expect_near(r.dq_dalpha[v_offset + row], r.difference[v_offset + row], T(0),
                    "d interpolate / d alpha is the difference");
            }

            std::vector<T> value(static_cast<std::size_t>(nq));
            articulus::integrate(model, states.q_from.data() + q_offset, states.v.data() + v_offset,
                T(cd::dt), value.data());
            for (int i = 0; i < nq; ++i) {
                expect_near(r.q_next[q_offset + i], value[i], T(0), "integrate_jvp value");
            }
            articulus::interpolate(model, states.q_from.data() + q_offset,
                states.q_to.data() + q_offset, T(cd::alpha), value.data());
            for (int i = 0; i < nq; ++i) {
                expect_near(r.interpolated[q_offset + i], value[i], T(0), "interpolate_jvp value");
            }
            std::vector<T> difference_value(static_cast<std::size_t>(nv));
            articulus::difference(model, states.q_from.data() + q_offset,
                states.q_to.data() + q_offset, difference_value.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(
                    r.difference[v_offset + i], difference_value[i], T(0), "difference_jvp value");
            }
        }
    }

    // Float results agree with double ones within float rounding.
    void test_derivative_float_matches_double()
    {
        const auto single
            = cd::scalar_results(cd::make_model<float>(), cd::make_states<float>(4, 0xf10a7U));
        const auto reference
            = cd::scalar_results(cd::make_model<double>(), cd::make_states<double>(4, 0xf10a7U));
        const auto compare = [](const std::vector<float>& actual,
                                 const std::vector<double>& expected, const char* message) {
            for (std::size_t i = 0; i < actual.size(); ++i) {
                expect_near(static_cast<double>(actual[i]), expected[i],
                    2e-4 * (1.0 + std::abs(expected[i])), message);
            }
        };
        compare(single.dq_next, reference.dq_next, "float integrate_jvp");
        compare(single.integrate_q_bar, reference.integrate_q_bar, "float integrate_vjp q_bar");
        compare(single.integrate_v_bar, reference.integrate_v_bar, "float integrate_vjp v_bar");
        compare(single.ddifference, reference.ddifference, "float difference_jvp");
        compare(single.difference_from_bar, reference.difference_from_bar,
            "float difference_vjp q_from_bar");
        compare(
            single.difference_to_bar, reference.difference_to_bar, "float difference_vjp q_to_bar");
        compare(single.dinterpolated, reference.dinterpolated, "float interpolate_jvp");
        compare(single.interpolate_from_bar, reference.interpolate_from_bar,
            "float interpolate_vjp q_from_bar");
        compare(single.alpha_bar, reference.alpha_bar, "float interpolate_vjp alpha_bar");
        compare(single.dq_dq_from, reference.dq_dq_from, "float interpolate_derivatives");
    }

    // Closed forms: Euclidean blocks are identities (scaled by dt, alpha, 1 - alpha), and at a
    // zero step every block is the identity (integrate) or plus/minus the identity (difference).
    void test_derivative_closed_forms()
    {
        using T = double;
        const articulus::Model<T> model = cd::make_model<T>();
        const auto states = cd::make_states<T>(1, 0xc105edU);
        const auto r = cd::scalar_results(model, states);
        const int nv = model.nv();
        const int revolute = model.v_index()[model.body_index("revolute")];
        const int at = revolute * nv + revolute;
        expect_near(r.dq_next_dq[at], 1.0, 0.0, "revolute integrate d/dq");
        expect_near(r.dq_next_dv[at], cd::dt, 1e-15, "revolute integrate d/dv");
        expect_near(r.dv_dq_from[at], -1.0, 0.0, "revolute difference d/dq_from");
        expect_near(r.dv_dq_to[at], 1.0, 0.0, "revolute difference d/dq_to");
        expect_near(r.dq_dq_from[at], 1.0 - cd::alpha, 1e-15, "revolute interpolate d/dq_from");
        expect_near(r.dq_dq_to[at], cd::alpha, 1e-15, "revolute interpolate d/dq_to");

        std::vector<T> zero(static_cast<std::size_t>(nv));
        std::vector<T> dq(static_cast<std::size_t>(nv) * nv);
        std::vector<T> dv(static_cast<std::size_t>(nv) * nv);
        articulus::integrate_derivatives(
            model, states.q_from.data(), zero.data(), T(cd::dt), dq.data(), dv.data());
        for (int row = 0; row < nv; ++row) {
            for (int c = 0; c < nv; ++c) {
                const T identity = row == c ? T(1) : T(0);
                expect_near(dq[row * nv + c], identity, 1e-15, "integrate d/dq at v = 0");
                expect_near(dv[row * nv + c], cd::dt * identity, 1e-15, "integrate d/dv at v = 0");
            }
        }
        articulus::difference_derivatives(
            model, states.q_from.data(), states.q_from.data(), dq.data(), dv.data());
        for (int row = 0; row < nv; ++row) {
            for (int c = 0; c < nv; ++c) {
                const T identity = row == c ? T(1) : T(0);
                expect_near(dq[row * nv + c], -identity, 1e-12, "difference d/dq_from at q_to = q");
                expect_near(dv[row * nv + c], identity, 1e-12, "difference d/dq_to at q_to = q");
            }
        }
    }

    // Outputs may alias the matching inputs, and the JVPs' value outputs may be null.
    void test_derivative_aliasing()
    {
        using T = double;
        const articulus::Model<T> model = cd::make_model<T>();
        const auto states = cd::make_states<T>(1, 0xa11a5U);
        const auto r = cd::scalar_results(model, states);
        auto q = states.q_from;
        auto dq = states.dq_from;
        articulus::integrate_jvp(model, q.data(), states.v.data(), T(cd::dt), dq.data(),
            states.dv.data(), q.data(), dq.data());
        for (std::size_t i = 0; i < q.size(); ++i) {
            expect_near(q[i], r.q_next[i], 0.0, "aliased integrate_jvp value");
        }
        for (std::size_t i = 0; i < dq.size(); ++i) {
            expect_near(dq[i], r.dq_next[i], 0.0, "aliased integrate_jvp tangent");
        }
        auto bar = states.bar;
        std::vector<T> v_bar(bar.size());
        articulus::integrate_vjp(model, states.q_from.data(), states.v.data(), T(cd::dt),
            bar.data(), bar.data(), v_bar.data());
        for (std::size_t i = 0; i < bar.size(); ++i) {
            expect_near(bar[i], r.integrate_q_bar[i], 0.0, "aliased integrate_vjp");
            expect_near(v_bar[i], r.integrate_v_bar[i], 0.0, "aliased integrate_vjp v_bar");
        }
        std::vector<T> tangent(states.dq_from.size());
        articulus::difference_jvp(model, states.q_from.data(), states.q_to.data(),
            states.dq_from.data(), states.dq_to.data(), static_cast<T*>(nullptr), tangent.data());
        for (std::size_t i = 0; i < tangent.size(); ++i) {
            expect_near(tangent[i], r.ddifference[i], 0.0, "difference_jvp without its value");
        }
    }

    void test_derivative_tangent_group()
    {
        using T = double;
        const auto model = cd::make_model<T>();
        const int nq = model.nq(), nv = model.nv();
        const int k = 4;
        const auto states = cd::make_states<T>(k, 0x900dU);
        const T* q_from = states.q_from.data();
        const T* q_to = states.q_to.data();
        const T* v = states.v.data();

        std::vector<T> q_next(nq), dq_next(static_cast<std::size_t>(k) * nv);
        articulus::integrate_jvp(model, q_from, v, T(cd::dt),
            articulus::TangentGroup<T>(k).with_dq(states.dq_from.data()).with_dv(states.dv.data()),
            q_next.data(), dq_next.data());

        std::vector<T> diff(nv), ddiff(static_cast<std::size_t>(k) * nv);
        articulus::difference_jvp(model, q_from, q_to,
            articulus::TangentGroup<T>(k)
                .with_dq_from(states.dq_from.data())
                .with_dq_to(states.dq_to.data()),
            diff.data(), ddiff.data());

        std::vector<T> interp(nq), dinterp(static_cast<std::size_t>(k) * nv);
        articulus::interpolate_jvp(model, q_from, q_to, T(cd::alpha),
            articulus::TangentGroup<T>(k)
                .with_dq_from(states.dq_from.data())
                .with_dq_to(states.dq_to.data())
                .with_dalpha(T(cd::dalpha)),
            interp.data(), dinterp.data());

        for (int j = 0; j < k; ++j) {
            const std::size_t off = static_cast<std::size_t>(j) * nv;
            std::vector<T> q_ref(nq), dq_ref(nv), d_ref(nv), dd_ref(nv), i_ref(nq), di_ref(nv);
            articulus::integrate_jvp(model, q_from, v, T(cd::dt), states.dq_from.data() + off,
                states.dv.data() + off, q_ref.data(), dq_ref.data());
            articulus::difference_jvp(model, q_from, q_to, states.dq_from.data() + off,
                states.dq_to.data() + off, d_ref.data(), dd_ref.data());
            articulus::interpolate_jvp(model, q_from, q_to, T(cd::alpha),
                states.dq_from.data() + off, states.dq_to.data() + off, T(cd::dalpha), i_ref.data(),
                di_ref.data());
            for (int c = 0; c < nq; ++c) {
                expect_near(q_next[c], q_ref[c], 0.0, "integrate_jvp group primal");
                expect_near(interp[c], i_ref[c], 0.0, "interpolate_jvp group primal");
            }
            for (int c = 0; c < nv; ++c) {
                expect_near(dq_next[off + c], dq_ref[c], 1e-12, "integrate_jvp group tangent");
                expect_near(diff[c], d_ref[c], 0.0, "difference_jvp group primal");
                expect_near(ddiff[off + c], dd_ref[c], 1e-12, "difference_jvp group tangent");
                expect_near(dinterp[off + c], di_ref[c], 1e-12, "interpolate_jvp group tangent");
            }
        }
    }

    // Antipodal unit quaternions (q and -q) represent the same SO(3)/SE(3) rotation.
    // difference(q, -q) == 0, distance(q, -q) == 0, interpolate(q, -q, alpha) stays on the same
    // rotation for every alpha, and kinematics, RNEA, ABA, CRBA, Minv, and their derivatives
    // (dense, JVP, VJP, and configuration derivatives) are invariant under q_quat -> -q_quat.
    template <class T> void test_antipodal_quaternions()
    {
        const articulus::Model<T> model = models::hinge_ball_free_chain<T>();
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t Q = static_cast<std::size_t>(nq);
        const std::size_t N = static_cast<std::size_t>(nv);
        const int ball_q = model.q_index()[model.body_index("ball")];
        const int free_q = model.q_index()[model.body_index("free")];
        const T tol = std::is_same_v<T, float> ? T(2e-4) : T(1e-11);

        const auto negate_quat = [](std::vector<T>& q, int offset) {
            for (int i = 0; i < 4; ++i) {
                q[static_cast<std::size_t>(offset + i)] = -q[static_cast<std::size_t>(offset + i)];
            }
        };

        std::mt19937_64 rng(0x4a7190d4ULL);
        std::uniform_real_distribution<double> u(-0.9, 0.9);
        const auto rand_vec = [&](std::size_t size) {
            std::vector<T> vec(size);
            for (T& x : vec) {
                x = static_cast<T>(u(rng));
            }
            return vec;
        };

        articulus::Workspace<T> ws(model);
        articulus::DerivativeWorkspace<T> dws(model);
        articulus::JvpWorkspace<T> jws(model);
        articulus::VjpWorkspace<T> vws(model);

        for (int trial = 0; trial < 6; ++trial) {
            std::vector<T> q(Q), q_other(Q);
            articulus::random_configuration(model, rng, q.data());
            articulus::random_configuration(model, rng, q_other.data());
            const std::vector<T> v = rand_vec(N), a = rand_vec(N), tau = rand_vec(N);
            const std::vector<T> dq = rand_vec(N), dv = rand_vec(N), da = rand_vec(N),
                                 dtau = rand_vec(N), bar = rand_vec(N);

            // Reference outputs at q.
            std::vector<articulus::SE3<T>> poses_ref(static_cast<std::size_t>(model.num_bodies()));
            articulus::forward_kinematics(model, ws, q.data(), poses_ref.data());
            std::vector<T> tau_ref(N), a_ref(N), M_ref(N * N), Minv_ref(N * N);
            std::vector<T> dtau_dq_ref(N * N), dtau_dv_ref(N * N);
            std::vector<T> ddq_dq_ref(N * N), ddq_dv_ref(N * N), ddq_dtau_ref(N * N);
            std::vector<T> rjvp_p_ref(N), rjvp_t_ref(N), ajvp_p_ref(N), ajvp_t_ref(N);
            std::vector<T> rvjp_p_ref(N), rvjp_qb_ref(N), rvjp_vb_ref(N), rvjp_ab_ref(N);
            std::vector<T> avjp_p_ref(N), avjp_tb_ref(N), avjp_qb_ref(N), avjp_vb_ref(N);
            std::vector<T> int_dq_ref(N * N), int_dv_ref(N * N);
            std::vector<T> diff_from_ref(N * N), diff_to_ref(N * N);
            std::vector<T> interp_from_ref(N * N), interp_to_ref(N * N), interp_alpha_ref(N);

            articulus::rnea(model, ws, q.data(), v.data(), a.data(), tau_ref.data());
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a_ref.data());
            articulus::crba(model, ws, q.data(), M_ref.data());
            articulus::inverse_mass_matrix(model, ws, q.data(), Minv_ref.data());
            articulus::rnea_derivatives(model, ws, dws, q.data(), v.data(), a.data(),
                dtau_dq_ref.data(), dtau_dv_ref.data());
            articulus::aba_derivatives(model, ws, dws, q.data(), v.data(), tau.data(),
                ddq_dq_ref.data(), ddq_dv_ref.data(), ddq_dtau_ref.data());
            articulus::rnea_jvp(model, ws, jws, q.data(), v.data(), a.data(), dq.data(), dv.data(),
                da.data(), rjvp_p_ref.data(), rjvp_t_ref.data());
            articulus::aba_jvp(model, ws, jws, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                dtau.data(), ajvp_p_ref.data(), ajvp_t_ref.data());
            articulus::rnea_vjp(model, ws, vws, q.data(), v.data(), a.data(), bar.data(),
                rvjp_p_ref.data(), rvjp_qb_ref.data(), rvjp_vb_ref.data(), rvjp_ab_ref.data());
            articulus::aba_vjp(model, ws, vws, q.data(), v.data(), tau.data(), bar.data(),
                avjp_p_ref.data(), avjp_tb_ref.data(), avjp_qb_ref.data(), avjp_vb_ref.data());
            articulus::integrate_derivatives(
                model, q.data(), v.data(), T(0.15), int_dq_ref.data(), int_dv_ref.data());
            articulus::difference_derivatives(
                model, q.data(), q_other.data(), diff_from_ref.data(), diff_to_ref.data());
            articulus::interpolate_derivatives(model, q.data(), q_other.data(), T(0.35),
                interp_from_ref.data(), interp_to_ref.data(), interp_alpha_ref.data());

            // Flip SO(3) alone (mask=1), SE(3) alone (mask=2), and both together (mask=3).
            for (const int mask : { 1, 2, 3 }) {
                std::vector<T> q_neg = q;
                if ((mask & 1) != 0) {
                    negate_quat(q_neg, ball_q);
                }
                if ((mask & 2) != 0) {
                    negate_quat(q_neg, free_q);
                }
                expect(articulus::is_configuration_valid(model, q_neg.data()),
                    "antipodal quaternion configuration must be valid");

                // 1. difference(q, -q) == 0 and distance(q, -q) == 0 (both directions).
                std::vector<T> diff_fwd(N), diff_rev(N);
                articulus::difference(model, q.data(), q_neg.data(), diff_fwd.data());
                articulus::difference(model, q_neg.data(), q.data(), diff_rev.data());
                for (std::size_t i = 0; i < N; ++i) {
                    expect_near(diff_fwd[i], T(0), tol, "antipodal difference(q, -q) == 0");
                    expect_near(diff_rev[i], T(0), tol, "antipodal difference(-q, q) == 0");
                }
                expect_near(articulus::distance(model, q.data(), q_neg.data()), T(0), tol,
                    "antipodal distance(q, -q) == 0");
                expect_near(articulus::distance(model, q_neg.data(), q.data()), T(0), tol,
                    "antipodal distance(-q, q) == 0");

                // 2. interpolate(q, -q, alpha) stays at the same rotation without flipping/NaN.
                std::vector<T> interp(Q);
                for (const T alpha : { T(0), T(0.25), T(0.5), T(0.75), T(1) }) {
                    articulus::interpolate(model, q.data(), q_neg.data(), alpha, interp.data());
                    expect(articulus::is_configuration_valid(model, interp.data()),
                        "antipodal interpolate result must be valid");
                    expect_near(articulus::distance(model, q.data(), interp.data()), T(0), tol,
                        "antipodal interpolate distance to q");
                    expect_near(articulus::distance(model, q_neg.data(), interp.data()), T(0), tol,
                        "antipodal interpolate distance to -q");
                }

                // 3. Kinematics, dynamics, and derivatives are invariant under q_quat -> -q_quat.
                std::vector<articulus::SE3<T>> poses_neg(
                    static_cast<std::size_t>(model.num_bodies()));
                articulus::forward_kinematics(model, ws, q_neg.data(), poses_neg.data());
                for (std::size_t b = 0; b < poses_ref.size(); ++b) {
                    expect_pose_near(poses_neg[b], poses_ref[b], tol, "antipodal FK invariance");
                }

                std::vector<T> tau_neg(N), a_neg(N), M_neg(N * N), Minv_neg(N * N);
                std::vector<T> dtau_dq_neg(N * N), dtau_dv_neg(N * N);
                std::vector<T> ddq_dq_neg(N * N), ddq_dv_neg(N * N), ddq_dtau_neg(N * N);
                std::vector<T> rjvp_p_neg(N), rjvp_t_neg(N), ajvp_p_neg(N), ajvp_t_neg(N);
                std::vector<T> rvjp_p_neg(N), rvjp_qb_neg(N), rvjp_vb_neg(N), rvjp_ab_neg(N);
                std::vector<T> avjp_p_neg(N), avjp_tb_neg(N), avjp_qb_neg(N), avjp_vb_neg(N);
                std::vector<T> int_dq_neg(N * N), int_dv_neg(N * N);
                std::vector<T> diff_from_neg(N * N), diff_to_neg(N * N);
                std::vector<T> interp_from_neg(N * N), interp_to_neg(N * N), interp_alpha_neg(N);

                articulus::rnea(model, ws, q_neg.data(), v.data(), a.data(), tau_neg.data());
                articulus::aba(model, ws, q_neg.data(), v.data(), tau.data(), a_neg.data());
                articulus::crba(model, ws, q_neg.data(), M_neg.data());
                articulus::inverse_mass_matrix(model, ws, q_neg.data(), Minv_neg.data());
                articulus::rnea_derivatives(model, ws, dws, q_neg.data(), v.data(), a.data(),
                    dtau_dq_neg.data(), dtau_dv_neg.data());
                articulus::aba_derivatives(model, ws, dws, q_neg.data(), v.data(), tau.data(),
                    ddq_dq_neg.data(), ddq_dv_neg.data(), ddq_dtau_neg.data());
                articulus::rnea_jvp(model, ws, jws, q_neg.data(), v.data(), a.data(), dq.data(),
                    dv.data(), da.data(), rjvp_p_neg.data(), rjvp_t_neg.data());
                articulus::aba_jvp(model, ws, jws, q_neg.data(), v.data(), tau.data(), dq.data(),
                    dv.data(), dtau.data(), ajvp_p_neg.data(), ajvp_t_neg.data());
                articulus::rnea_vjp(model, ws, vws, q_neg.data(), v.data(), a.data(), bar.data(),
                    rvjp_p_neg.data(), rvjp_qb_neg.data(), rvjp_vb_neg.data(), rvjp_ab_neg.data());
                articulus::aba_vjp(model, ws, vws, q_neg.data(), v.data(), tau.data(), bar.data(),
                    avjp_p_neg.data(), avjp_tb_neg.data(), avjp_qb_neg.data(), avjp_vb_neg.data());
                articulus::integrate_derivatives(
                    model, q_neg.data(), v.data(), T(0.15), int_dq_neg.data(), int_dv_neg.data());
                articulus::difference_derivatives(
                    model, q_neg.data(), q_other.data(), diff_from_neg.data(), diff_to_neg.data());
                articulus::interpolate_derivatives(model, q_neg.data(), q_other.data(), T(0.35),
                    interp_from_neg.data(), interp_to_neg.data(), interp_alpha_neg.data());

                const double rel_tol = static_cast<double>(tol);
                expect_all_near_relative(tau_neg, tau_ref, rel_tol, "antipodal RNEA invariance");
                expect_all_near_relative(a_neg, a_ref, rel_tol, "antipodal ABA invariance");
                expect_all_near_relative(M_neg, M_ref, rel_tol, "antipodal CRBA invariance");
                expect_all_near_relative(Minv_neg, Minv_ref, rel_tol, "antipodal Minv invariance");
                expect_all_near_relative(
                    dtau_dq_neg, dtau_dq_ref, rel_tol, "antipodal dtau_dq invariance");
                expect_all_near_relative(
                    dtau_dv_neg, dtau_dv_ref, rel_tol, "antipodal dtau_dv invariance");
                expect_all_near_relative(
                    ddq_dq_neg, ddq_dq_ref, rel_tol, "antipodal ddq_dq invariance");
                expect_all_near_relative(
                    ddq_dv_neg, ddq_dv_ref, rel_tol, "antipodal ddq_dv invariance");
                expect_all_near_relative(
                    ddq_dtau_neg, ddq_dtau_ref, rel_tol, "antipodal ddq_dtau invariance");
                expect_all_near_relative(
                    rjvp_p_neg, rjvp_p_ref, rel_tol, "antipodal rnea_jvp primal invariance");
                expect_all_near_relative(
                    rjvp_t_neg, rjvp_t_ref, rel_tol, "antipodal rnea_jvp tangent invariance");
                expect_all_near_relative(
                    ajvp_p_neg, ajvp_p_ref, rel_tol, "antipodal aba_jvp primal invariance");
                expect_all_near_relative(
                    ajvp_t_neg, ajvp_t_ref, rel_tol, "antipodal aba_jvp tangent invariance");
                expect_all_near_relative(
                    rvjp_p_neg, rvjp_p_ref, rel_tol, "antipodal rnea_vjp primal invariance");
                expect_all_near_relative(
                    rvjp_qb_neg, rvjp_qb_ref, rel_tol, "antipodal rnea_vjp q_bar invariance");
                expect_all_near_relative(
                    rvjp_vb_neg, rvjp_vb_ref, rel_tol, "antipodal rnea_vjp v_bar invariance");
                expect_all_near_relative(
                    rvjp_ab_neg, rvjp_ab_ref, rel_tol, "antipodal rnea_vjp a_bar invariance");
                expect_all_near_relative(
                    avjp_p_neg, avjp_p_ref, rel_tol, "antipodal aba_vjp primal invariance");
                expect_all_near_relative(
                    avjp_tb_neg, avjp_tb_ref, rel_tol, "antipodal aba_vjp tau_bar invariance");
                expect_all_near_relative(
                    avjp_qb_neg, avjp_qb_ref, rel_tol, "antipodal aba_vjp q_bar invariance");
                expect_all_near_relative(
                    avjp_vb_neg, avjp_vb_ref, rel_tol, "antipodal aba_vjp v_bar invariance");
                expect_all_near_relative(
                    int_dq_neg, int_dq_ref, rel_tol, "antipodal integrate d/dq invariance");
                expect_all_near_relative(
                    int_dv_neg, int_dv_ref, rel_tol, "antipodal integrate d/dv invariance");
                expect_all_near_relative(diff_from_neg, diff_from_ref, rel_tol,
                    "antipodal difference d/dq_from invariance");
                expect_all_near_relative(
                    diff_to_neg, diff_to_ref, rel_tol, "antipodal difference d/dq_to invariance");
                expect_all_near_relative(interp_from_neg, interp_from_ref, rel_tol,
                    "antipodal interpolate d/dq_from invariance");
                expect_all_near_relative(interp_to_neg, interp_to_ref, rel_tol,
                    "antipodal interpolate d/dq_to invariance");
                expect_all_near_relative(interp_alpha_neg, interp_alpha_ref, rel_tol,
                    "antipodal interpolate d/dalpha invariance");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "neutral_and_zero", [] { test_neutral_and_zero(); } },
            { "random_round_trips", [] { test_random_round_trips(); } },
            { "invalid_and_empty", [] { test_invalid_and_empty(); } },
            { "antipodal_quaternions<float>", [] { test_antipodal_quaternions<float>(); } },
            { "antipodal_quaternions<double>", [] { test_antipodal_quaternions<double>(); } },
            { "derivative_jvps_match_finite_differences",
                [] { test_derivative_jvps_match_finite_differences(); } },
            { "derivative_adjoints_and_dense<float>",
                [] { test_derivative_adjoints_and_dense<float>(); } },
            { "derivative_adjoints_and_dense<double>",
                [] { test_derivative_adjoints_and_dense<double>(); } },
            { "derivative_float_matches_double", [] { test_derivative_float_matches_double(); } },
            { "derivative_closed_forms", [] { test_derivative_closed_forms(); } },
            { "derivative_aliasing", [] { test_derivative_aliasing(); } },
            { "derivative_tangent_group", [] { test_derivative_tangent_group(); } },
        };
    }

} // namespace articulus_test::scalar_configuration
