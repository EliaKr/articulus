#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/detail/aba_factors.hpp>
#include <articulus/algorithm/detail/rnea_state.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/dynamics_product_checks.hpp"
#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_contacts
{

    using articulus::ContactForces;
    using articulus::ContactKind;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus::ReferenceFrame;
    using articulus::Workspace;
    using namespace dynamics_products;

    namespace
    {

        template <class T> constexpr T tight_tol()
        {
            return std::is_same_v<T, float> ? T(8e-4) : T(1e-10);
        }

        template <class T> T scaled_tol(T expected, T base = tight_tol<T>())
        {
            return std::is_same_v<T, float> ? base * std::max(T(1), std::abs(expected)) : base;
        }

        template <class T> struct Fixture
        {
            const Model<T>& model;
            const ContactSet<T>& set;
            std::size_t n;
            std::size_t m;
            VectorT<T> q, v, a, tau, lambda, dq, dv, da, dtau, dlambda, bar, rbar;

            Fixture(const Model<T>& model_, const ContactSet<T>& set_) :
                model(model_),
                set(set_),
                n(static_cast<std::size_t>(model_.nv())),
                m(static_cast<std::size_t>(set_.force_dimension())),
                q(random_configuration(model_, 21)),
                v(random_vector<T>(n, 22)),
                a(random_vector<T>(n, 23)),
                tau(random_vector<T>(n, 24)),
                lambda(random_vector<T>(m, 25)),
                dq(random_vector<T>(n, 26)),
                dv(random_vector<T>(n, 27)),
                da(random_vector<T>(n, 28)),
                dtau(random_vector<T>(n, 29)),
                dlambda(random_vector<T>(m, 30)),
                bar(random_vector<T>(n, 31)),
                rbar(random_vector<T>(m, 32))
            { }

            ContactForces<T> forces(const VectorT<T>& values) const
            {
                return { &set, values.data() };
            }
        };

        template <class T>
        VectorT<T> rnea_with(const Fixture<T>& f, Workspace<T>& ws, const VectorT<T>& q,
            const VectorT<T>& v, const VectorT<T>& a, const VectorT<T>& lambda)
        {
            const articulus::SpatialForce<T>* const none = nullptr;
            VectorT<T> tau(f.n);
            articulus::rnea(
                f.model, ws, q.data(), v.data(), a.data(), none, f.forces(lambda), tau.data());
            return tau;
        }

        template <class T>
        VectorT<T> aba_with(const Fixture<T>& f, Workspace<T>& ws, const VectorT<T>& q,
            const VectorT<T>& v, const VectorT<T>& tau, const VectorT<T>& lambda)
        {
            const articulus::SpatialForce<T>* const none = nullptr;
            VectorT<T> a(f.n);
            articulus::aba(
                f.model, ws, q.data(), v.data(), tau.data(), none, f.forces(lambda), a.data());
            return a;
        }

        template <class T>
        VectorT<T> times(const VectorT<T>& matrix, const VectorT<T>& x, std::size_t rows)
        {
            const std::size_t columns = x.size();
            VectorT<T> y(rows, T(0));
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t column = 0; column < columns; ++column) {
                    y[row] += matrix[row * columns + column] * x[column];
                }
            }
            return y;
        }

        // y = Jc^T lambda from the column-major Jc.
        template <class T>
        VectorT<T> transpose_times(const VectorT<T>& Jc, const VectorT<T>& lambda, std::size_t n)
        {
            const std::size_t m = lambda.size();
            VectorT<T> y(n, T(0));
            for (std::size_t column = 0; column < n; ++column) {
                for (std::size_t row = 0; row < m; ++row) {
                    y[column] += Jc[column * m + row] * lambda[row];
                }
            }
            return y;
        }

    } // namespace

    // The contacts against the paths that already exist: Jc from the frame Jacobians, the body
    // wrenches, rnea minus Jc^T lambda, and ABA as its inverse.
    template <class T> void test_primal(const Fixture<T>& f)
    {
        const T tight = tight_tol<T>();
        const articulus::SpatialForce<T>* const none = nullptr;
        Workspace<T> ws(f.model);
        VectorT<T> Jc(f.m * f.n);
        articulus::contact_jacobian(f.model, ws, f.set, f.q.data(), Jc.data());
        const VectorT<T> Jt = transpose_times(Jc, f.lambda, f.n);
        VectorT<T> plain(f.n);
        articulus::rnea(f.model, ws, f.q.data(), f.v.data(), f.a.data(), plain.data());
        const VectorT<T> tau = rnea_with(f, ws, f.q, f.v, f.a, f.lambda);
        for (std::size_t k = 0; k < f.n; ++k) {
            const T expected = plain[k] - Jt[k];
            expect_near(tau[k], expected, scaled_tol(expected), "rnea = rnea - Jc^T lambda");
        }
        VectorT<T> y(f.n);
        articulus::contact_jacobian_transpose_matvec(
            f.model, ws, f.forces(f.lambda), f.q.data(), y.data());
        expect_vectors_near(y, Jt, tight, "the Jc^T lambda product");

        VectorT<T> h(f.n), zero(f.n, T(0));
        articulus::nonlinear_effects(
            f.model, ws, f.q.data(), f.v.data(), none, f.forces(f.lambda), h.data());
        expect_vectors_near(h, rnea_with(f, ws, f.q, f.v, zero, f.lambda), tight,
            "nonlinear effects are rnea at a = 0");
        const VectorT<T> a = aba_with(f, ws, f.q, f.v, f.tau, f.lambda);
        expect_vectors_near(
            rnea_with(f, ws, f.q, f.v, a, f.lambda), f.tau, tight, "rnea inverts aba");

        // Jc v is each contact's velocity, and the residual its time derivative along the motion
        // for wrenches and world-axes points.
        VectorT<T> r(f.m);
        articulus::contact_acceleration(
            f.model, ws, f.set, f.q.data(), f.v.data(), f.a.data(), r.data());
        const auto velocity = [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
            VectorT<T> J(f.m * f.n), out(f.m, T(0));
            articulus::contact_jacobian(f.model, ws, f.set, at.data(), J.data());
            for (std::size_t column = 0; column < f.n; ++column) {
                for (std::size_t row = 0; row < f.m; ++row) {
                    out[row] += J[column * f.m + row] * in[0][column];
                }
            }
            return out;
        };
        VectorT<T> expected(f.m);
        {
            const T step = std::is_same_v<T, float> ? T(2e-3) : T(1e-6);
            VectorT<T> plus_q(f.q.size()), minus_q(f.q.size()), move(f.n), plus_v(f.n),
                minus_v(f.n);
            for (std::size_t k = 0; k < f.n; ++k) {
                move[k] = step * f.v[k];
                plus_v[k] = f.v[k] + step * f.a[k];
                minus_v[k] = f.v[k] - step * f.a[k];
            }
            articulus::integrate(f.model, f.q.data(), move.data(), T(1), plus_q.data());
            for (auto& value : move) {
                value = -value;
            }
            articulus::integrate(f.model, f.q.data(), move.data(), T(1), minus_q.data());
            const VectorT<T> plus = velocity(plus_q, { plus_v });
            const VectorT<T> minus = velocity(minus_q, { minus_v });
            for (std::size_t k = 0; k < f.m; ++k) {
                expected[k] = (plus[k] - minus[k]) / (T(2) * step);
            }
        }
        const T fd_tol = std::is_same_v<T, float> ? T(5e-2) : T(2e-6);
        const auto view = f.set.view();
        for (int contact = 0; contact < view.count; ++contact) {
            if (view.is_point(contact) && view.coordinates(contact) == ReferenceFrame::Local) {
                continue;
            }
            for (int entry = 0; entry < view.dimension(contact); ++entry) {
                const std::size_t index = static_cast<std::size_t>(view.offset[contact] + entry);
                expect_near(r[index], expected[index], scaled_tol(expected[index], fd_tol),
                    "the residual is d/dt (Jc v)");
            }
        }
    }

    // Every tangent against central differences on the manifold, every cotangent as the
    // adjoint of its tangent, and the dense derivatives against the tangents.
    template <class T> void test_derivatives(const Fixture<T>& f)
    {
        const T tight = tight_tol<T>();
        const T dense_tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        const articulus::SpatialForce<T>* const none = nullptr;
        Workspace<T> ws(f.model);
        articulus::JvpWorkspace<T> jvp(f.model);
        articulus::VjpWorkspace<T> vjp(f.model);
        articulus::DerivativeWorkspace<T> derivatives(f.model);
        const ContactForces<T> with_tangents { &f.set, f.lambda.data(), f.dlambda.data() };
        VectorT<T> y(f.n), dy(f.n), q_bar(f.n), v_bar(f.n), a_bar(f.n), lambda_bar(f.m);
        const ContactForces<T> with_cotangents { &f.set, f.lambda.data(), nullptr,
            lambda_bar.data() };

        articulus::rnea_jvp(f.model, ws, jvp, f.q.data(), f.v.data(), f.a.data(), f.dq.data(),
            f.dv.data(), f.da.data(), none, none, with_tangents, y.data(), dy.data());
        expect_tangent_matches_differences(
            f.model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return rnea_with(f, ws, at, in[0], in[1], in[2]);
            },
            f.q, f.dq, { f.v, f.a, f.lambda }, { f.dv, f.da, f.dlambda }, dy, "rnea JVP");
        articulus::rnea_vjp(f.model, ws, vjp, f.q.data(), f.v.data(), f.a.data(), f.bar.data(),
            none, with_cotangents, y.data(), q_bar.data(), v_bar.data(), a_bar.data());
        {
            const T adj = dot(f.bar, dy);
            expect_near(
                dot(q_bar, f.dq) + dot(v_bar, f.dv) + dot(a_bar, f.da) + dot(lambda_bar, f.dlambda),
                adj, scaled_tol(adj), "rnea VJP is the adjoint");
        }
        {
            // The kept-state pair (detail/rnea_state.hpp) gives the same cotangents.
            articulus::detail::RneaState<T> state(ws);
            VectorT<T> kept_tau(f.n), kept_q_bar(f.n), kept_v_bar(f.n), kept_a_bar(f.n),
                kept_lambda_bar(f.m);
            const ContactForces<T> kept_cotangents { &f.set, f.lambda.data(), nullptr,
                kept_lambda_bar.data() };
            articulus::detail::rnea_keep_state_unchecked(f.model.view(), ws, state, f.q.data(),
                f.v.data(), f.a.data(), none, kept_tau.data(), &kept_cotangents);
            articulus::detail::rnea_vjp_from_state_unchecked(f.model.view(), ws, vjp, state,
                f.v.data(), f.a.data(), f.bar.data(), none, kept_q_bar.data(), kept_v_bar.data(),
                kept_a_bar.data(), &kept_cotangents);
            expect_vectors_near(kept_tau, y, tight, "kept-state rnea tau");
            expect_vectors_near(kept_q_bar, q_bar, tight, "kept-state q_bar");
            expect_vectors_near(kept_v_bar, v_bar, tight, "kept-state v_bar");
            expect_vectors_near(kept_a_bar, a_bar, tight, "kept-state a_bar");
            expect_vectors_near(kept_lambda_bar, lambda_bar, tight, "kept-state lambda_bar");
        }

        // The dense derivatives, with the lambda part from a tangent along dlambda alone.
        VectorT<T> Dq(f.n * f.n), Dv(f.n * f.n), M(f.n * f.n), zero(f.n, T(0)), dy_lambda(f.n);
        articulus::rnea_derivatives(f.model, ws, derivatives, f.q.data(), f.v.data(), f.a.data(),
            none, f.forces(f.lambda), Dq.data(), Dv.data());
        articulus::crba(f.model, ws, f.q.data(), M.data());
        articulus::rnea_jvp(f.model, ws, jvp, f.q.data(), f.v.data(), f.a.data(), zero.data(),
            zero.data(), zero.data(), none, none, with_tangents, y.data(), dy_lambda.data());
        {
            const VectorT<T> parts_q = times(Dq, f.dq, f.n), parts_v = times(Dv, f.dv, f.n),
                             parts_a = times(M, f.da, f.n);
            for (std::size_t k = 0; k < f.n; ++k) {
                expect_near(parts_q[k] + parts_v[k] + parts_a[k] + dy_lambda[k], dy[k],
                    scaled_tol(dy[k], dense_tol), "rnea_derivatives against the JVP");
            }
        }

        // At rest without gravity (the impulses' residual): dtau/dq alone, as the full
        // derivatives at v = 0 on the model without gravity.
        {
            articulus::ModelView<T> still = f.model.view();
            still.gravity = articulus::Vec3<T> { };
            VectorT<T> rest(f.n * f.n, T(1));
            const ContactForces<T> forces = f.forces(f.lambda);
            articulus::rnea_derivatives(still, ws, derivatives, f.q.data(), zero.data(), f.a.data(),
                none, forces, Dq.data(), Dv.data());
            articulus::detail::rnea_derivatives_at_rest(f.model.view(), ws, derivatives, f.q.data(),
                zero.data(), f.a.data(), &forces, rest.data());
            for (std::size_t i = 0; i < f.n * f.n; ++i) {
                expect_near(rest[i], Dq[i], scaled_tol(Dq[i]), "rnea_derivatives at rest");
            }
        }

        VectorT<T> a(f.n), da(f.n), tau_bar(f.n);
        articulus::aba_jvp(f.model, ws, jvp, f.q.data(), f.v.data(), f.tau.data(), f.dq.data(),
            f.dv.data(), f.dtau.data(), none, none, with_tangents, a.data(), da.data());
        expect_tangent_matches_differences(
            f.model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return aba_with(f, ws, at, in[0], in[1], in[2]);
            },
            f.q, f.dq, { f.v, f.tau, f.lambda }, { f.dv, f.dtau, f.dlambda }, da, "aba JVP");
        articulus::aba_vjp(f.model, ws, vjp, f.q.data(), f.v.data(), f.tau.data(), f.bar.data(),
            none, with_cotangents, a.data(), tau_bar.data(), q_bar.data(), v_bar.data());
        {
            const T adj = dot(f.bar, da);
            expect_near(dot(q_bar, f.dq) + dot(v_bar, f.dv) + dot(tau_bar, f.dtau)
                    + dot(lambda_bar, f.dlambda),
                adj, scaled_tol(adj), "aba VJP is the adjoint");
        }
        {
            // The kept-factorization pair (detail/aba_factors.hpp) gives the same cotangents.
            articulus::detail::AbaFactors<T> factors(ws);
            VectorT<T> kept_a(f.n), kept_tau_bar(f.n), kept_q_bar(f.n), kept_v_bar(f.n),
                kept_lambda_bar(f.m);
            const ContactForces<T> kept_cotangents { &f.set, f.lambda.data(), nullptr,
                kept_lambda_bar.data() };
            articulus::detail::aba_keep_factors_unchecked(f.model.view(), ws, factors, f.q.data(),
                f.v.data(), f.tau.data(), none, kept_a.data(), &kept_cotangents);
            articulus::detail::aba_vjp_from_factors_unchecked(f.model.view(), ws, vjp, factors,
                f.q.data(), f.v.data(), f.tau.data(), kept_a.data(), f.bar.data(), none,
                kept_tau_bar.data(), kept_q_bar.data(), kept_v_bar.data(), &kept_cotangents);
            expect_vectors_near(kept_a, a, tight, "kept-factor aba a");
            expect_vectors_near(kept_tau_bar, tau_bar, tight, "kept-factor tau_bar");
            expect_vectors_near(kept_q_bar, q_bar, tight, "kept-factor q_bar");
            expect_vectors_near(kept_v_bar, v_bar, tight, "kept-factor v_bar");
            expect_vectors_near(kept_lambda_bar, lambda_bar, tight, "kept-factor lambda_bar");
        }
        VectorT<T> Aq(f.n * f.n), Av(f.n * f.n), Atau(f.n * f.n), da_lambda(f.n);
        articulus::aba_derivatives(f.model, ws, derivatives, f.q.data(), f.v.data(), f.tau.data(),
            none, f.forces(f.lambda), Aq.data(), Av.data(), Atau.data());
        articulus::aba_jvp(f.model, ws, jvp, f.q.data(), f.v.data(), f.tau.data(), zero.data(),
            zero.data(), zero.data(), none, none, with_tangents, a.data(), da_lambda.data());
        {
            const VectorT<T> parts_q = times(Aq, f.dq, f.n), parts_v = times(Av, f.dv, f.n),
                             parts_t = times(Atau, f.dtau, f.n);
            for (std::size_t k = 0; k < f.n; ++k) {
                expect_near(parts_q[k] + parts_v[k] + parts_t[k] + da_lambda[k], da[k],
                    scaled_tol(da[k], dense_tol), "aba_derivatives against the JVP");
            }
        }

        VectorT<T> h(f.n), dh(f.n), dtau_h(f.n);
        articulus::nonlinear_effects_jvp(f.model, ws, jvp, f.q.data(), f.v.data(), f.dq.data(),
            f.dv.data(), none, with_tangents, h.data(), dh.data());
        articulus::rnea_jvp(f.model, ws, jvp, f.q.data(), f.v.data(), zero.data(), f.dq.data(),
            f.dv.data(), zero.data(), none, none, with_tangents, y.data(), dtau_h.data());
        expect_vectors_near(dh, dtau_h, tight, "nonlinear effects JVP");

        // J^T lambda.
        VectorT<T> jt(f.n), djt(f.n);
        articulus::contact_jacobian_transpose_matvec_jvp(
            f.model, ws, with_tangents, f.q.data(), f.dq.data(), jt.data(), djt.data());
        expect_tangent_matches_differences(
            f.model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                VectorT<T> out(f.n);
                articulus::contact_jacobian_transpose_matvec(
                    f.model, ws, f.forces(in[0]), at.data(), out.data());
                return out;
            },
            f.q, f.dq, { f.lambda }, { f.dlambda }, djt, "Jc^T lambda JVP");
        articulus::contact_jacobian_transpose_matvec_vjp(
            f.model, ws, with_cotangents, f.q.data(), f.bar.data(), jt.data(), q_bar.data());
        {
            const T adj = dot(f.bar, djt);
            expect_near(dot(q_bar, f.dq) + dot(lambda_bar, f.dlambda), adj, scaled_tol(adj),
                "Jc^T lambda VJP is the adjoint");
        }

        // The residual.
        VectorT<T> r(f.m), dr(f.m);
        articulus::contact_acceleration_jvp(f.model, ws, jvp, f.set, f.q.data(), f.v.data(),
            f.a.data(), f.dq.data(), f.dv.data(), f.da.data(), r.data(), dr.data());
        expect_tangent_matches_differences(
            f.model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                VectorT<T> out(f.m);
                articulus::contact_acceleration(
                    f.model, ws, f.set, at.data(), in[0].data(), in[1].data(), out.data());
                return out;
            },
            f.q, f.dq, { f.v, f.a }, { f.dv, f.da }, dr, "residual JVP");
        articulus::contact_acceleration_vjp(f.model, ws, vjp, f.set, f.q.data(), f.v.data(),
            f.a.data(), f.rbar.data(), r.data(), q_bar.data(), v_bar.data(), a_bar.data());
        {
            const T adj = dot(f.rbar, dr);
            expect_near(dot(q_bar, f.dq) + dot(v_bar, f.dv) + dot(a_bar, f.da), adj,
                scaled_tol(adj), "residual VJP is the adjoint");
        }
    }

    template <class T>
    void test_all(const Model<T>& model, const std::vector<articulus::Contact>& contacts)
    {
        const ContactSet<T> set(model, contacts);
        const Fixture<T> fixture(model, set);
        test_primal(fixture);
        test_derivatives(fixture);
    }

    template <class T> Model<T> chain()
    {
        Model<T> model = models::hinge_ball_free_chain_with_frames<T>();
        model.add_frame("hinge_tip", 1,
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.3), T(0), T(0.2) }), { T(0.1), T(0.2), T(0) } });
        return model;
    }

    template <class T> Model<T> mimic(bool floating)
    {
        Model<T> model = simd_mimic::make_model<T>(floating);
        model.add_frame("mimic_tip", model.num_bodies() - 2,
            articulus::SE3<T> { articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.3) }),
                { T(0.05), T(0.1), T(-0.1) } });
        model.add_frame("last_tip", model.num_bodies() - 1,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0.2), T(0.1) } });
        return model;
    }

    template <class T> void test_chain(ReferenceFrame reference)
    {
        const Model<T> model = chain<T>();
        const int tool = model.frame_index("tool"), tip = model.frame_index("hinge_tip");
        test_all(model,
            { { tool, ContactKind::Wrench, reference }, { tip, ContactKind::Point, reference },
                { tool, ContactKind::Point, reference } });
    }

    template <class T> void test_mimic(bool floating)
    {
        const Model<T> model = mimic<T>(floating);
        const int mt = model.frame_index("mimic_tip"), lt = model.frame_index("last_tip");
        test_all(model,
            { { mt, ContactKind::Wrench, ReferenceFrame::World },
                { lt, ContactKind::Point, ReferenceFrame::Local },
                { mt, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
    }

    // Armature, damping and friction do not interact with the contacts; a contact on the welded
    // root has a zero Jacobian.
    template <class T> void test_joint_dynamics_and_root()
    {
        Model<T> plain = chain<T>();
        const std::size_t n = static_cast<std::size_t>(plain.nv());
        const VectorT<T> armature(n, T(0.3)), damping(n, T(0.7)), friction(n, T(0.2)),
            scale(n, T(0.1));
        const Model<T> model
            = plain.with_armature(armature).with_damping(damping).with_friction(friction, scale);
        const int tool = model.frame_index("tool"), base = model.frame_index("base_sensor");
        test_all(model,
            { { tool, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                { base, ContactKind::Wrench, ReferenceFrame::World } });
    }

    void test_validation()
    {
        const articulus::SpatialForce<double>* const none = nullptr;
        const Model<double> model = chain<double>();
        const Model<double> other = models::branching_tree<double>();
        bool threw = false;
        try {
            const ContactSet<double> set(
                model, { { model.num_frames(), ContactKind::Point, ReferenceFrame::Local } });
        } catch (const std::out_of_range&) {
            threw = true;
        }
        expect(threw, "a frame the model does not have is rejected");
        expect_throws_as<std::invalid_argument>(
            [&] {
                const ContactSet<double> bad(
                    model, { { 0, static_cast<ContactKind>(99), ReferenceFrame::Local } });
                (void)bad;
            },
            "invalid ContactKind is rejected");
        expect_throws_as<std::invalid_argument>(
            [&] {
                const ContactSet<double> bad(
                    model, { { 0, ContactKind::Point, static_cast<ReferenceFrame>(99) } });
                (void)bad;
            },
            "invalid ReferenceFrame is rejected");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const ContactSet<double> set(model, { { 0, ContactKind::Point, ReferenceFrame::Local } });
        Workspace<double> ws(other);
        const Vector q = random_configuration(other, 1), v(static_cast<std::size_t>(other.nv())),
                     lambda(3, 0.0);
        Vector tau(static_cast<std::size_t>(other.nv()));
        threw = false;
        try {
            articulus::rnea(other, ws, q.data(), v.data(), v.data(), none,
                ContactForces<double> { &set, lambda.data() }, tau.data());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, "a set of another model is rejected");

        // A ContactForces without a set is rejected, not dereferenced.
        Workspace<double> own(model);
        const std::size_t n = static_cast<std::size_t>(model.nv());
        const Vector mq = random_configuration(model, 2), mv(n, 0.1), mtau(n, 0.2);
        Vector out(n), forces(3, 0.0), G(9), r(3), Jc(3 * n);
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::rnea(model, own, mq.data(), mv.data(), mv.data(), none,
                    ContactForces<double> { nullptr, lambda.data() }, out.data());
            },
            "rnea accepted contacts without a set");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::contact_jacobian_transpose_matvec(model, own,
                    ContactForces<double> { nullptr, lambda.data() }, mq.data(), out.data());
            },
            "contact_jacobian_transpose_matvec accepted contacts without a set");

        // The contact aba checks v like the plain one.
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::aba(model, own, mq.data(), static_cast<const double*>(nullptr),
                    mtau.data(), none, ContactForces<double> { &set, lambda.data() }, out.data());
            },
            "contact aba accepted a null v");

        // The Model overloads with contacts check that the workspace belongs to that model, as
        // the overloads without do; a copy has the same dimensions, so only the identity differs.
        const Model<double> copy = model;
        Workspace<double> foreign(copy);
        const auto foreign_rejected = [](auto&& call, const char* what) {
            expect_throws_as<std::invalid_argument>(
                call, std::string(what) + " accepted the workspace of another model");
        };
        foreign_rejected(
            [&] {
                articulus::aba(model, foreign, mq.data(), mv.data(), mtau.data(), none,
                    ContactForces<double> { &set, lambda.data() }, out.data());
            },
            "contact aba");
        foreign_rejected(
            [&] {
                articulus::rnea(model, foreign, mq.data(), mv.data(), mv.data(), none,
                    ContactForces<double> { &set, lambda.data() }, out.data());
            },
            "contact rnea");
        foreign_rejected(
            [&] {
                articulus::constrained_aba(model, foreign, set, mq.data(), mv.data(), mtau.data(),
                    articulus::ConstraintSettings<double> { }, out.data(), forces.data());
            },
            "constrained_aba");
        foreign_rejected(
            [&] {
                articulus::impulse_dynamics(model, foreign, set, mq.data(), mv.data(), 0.0,
                    articulus::ConstraintSettings<double> { }, out.data(), forces.data());
            },
            "impulse_dynamics");
        foreign_rejected(
            [&] { articulus::delassus(model, foreign, set, mq.data(), G.data()); }, "delassus");
        foreign_rejected(
            [&] { articulus::contact_jacobian(model, foreign, set, mq.data(), Jc.data()); },
            "contact_jacobian");
        foreign_rejected(
            [&] {
                articulus::contact_acceleration(
                    model, foreign, set, mq.data(), mv.data(), mv.data(), r.data());
            },
            "contact_acceleration");

        // delassus rejects a null output and negative or non-finite damping.
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::delassus(model, own, set, mq.data(), static_cast<double*>(nullptr)); },
            "delassus accepted a null G");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::delassus(model, own, set, mq.data(), G.data(), -1.0); },
            "delassus accepted negative damping");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::delassus(model, own, set, mq.data(), G.data(), inf); },
            "delassus accepted non-finite damping");

        // Non-finite settings scalars and restitution are rejected.
        const auto bad_settings
            = [&](articulus::ConstraintSettings<double> settings, const char* label) {
                  expect_throws_as<std::invalid_argument>(
                      [&] {
                          articulus::constrained_aba(model, own, set, mq.data(), mv.data(),
                              mtau.data(), settings, out.data(), forces.data());
                      },
                      label);
              };
        {
            articulus::ConstraintSettings<double> s;
            s.mu = inf;
            bad_settings(s, "non-finite mu accepted");
        }
        {
            articulus::ConstraintSettings<double> s;
            s.tolerance = nan;
            bad_settings(s, "NaN tolerance accepted");
        }
        {
            articulus::ConstraintSettings<double> s;
            s.mu_stall = inf;
            bad_settings(s, "non-finite mu_stall accepted");
        }
        {
            articulus::ConstraintSettings<double> s;
            s.Kp = nan;
            bad_settings(s, "NaN Kp accepted");
        }
        {
            articulus::ConstraintSettings<double> s;
            s.Kd = inf;
            bad_settings(s, "non-finite Kd accepted");
        }
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::impulse_dynamics(model, own, set, mq.data(), mv.data(), nan,
                    articulus::ConstraintSettings<double> { }, out.data(), forces.data());
            },
            "impulse_dynamics accepted NaN restitution");
#endif
    }

    // T02: Displaced World point contact on a revolute link. A world-aligned point force (0,1,0)
    // applied at tip f=(1,0,0) on a link rotating about z must produce generalized torque tau=1
    // (not 0), point Jacobian linear y=1, and agree identically with LocalWorldAligned.
    template <class T> void test_displaced_world_point_contact()
    {
        const T tight = tight_tol<T>();
        const articulus::SpatialForce<T>* const none = nullptr;
        Model<T> model;
        model.add_root();
        const int link = model.add_body("link", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                T(1), { T(0.5), T(0), T(0) }, articulus::Mat3<T>::identity() * T(0.1)));
        const int tip = model.add_frame(
            "tip", link, articulus::SE3<T> { articulus::SO3<T>::identity(), { T(1), T(0), T(0) } });
        model = model.with_gravity({ T(0), T(0), T(0) });

        const ContactSet<T> world_set(
            model, { { tip, ContactKind::Point, ReferenceFrame::World } });
        const ContactSet<T> lwa_set(
            model, { { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        Workspace<T> ws(model);
        const T q[1] = { T(0) }, v[1] = { T(0) }, a[1] = { T(0) };
        const T lambda[3] = { T(0), T(1), T(0) };

        T J_w[3] = { }, J_lwa[3] = { };
        articulus::contact_jacobian(model, ws, world_set, q, J_w);
        articulus::contact_jacobian(model, ws, lwa_set, q, J_lwa);
        expect_near(J_w[0], T(0), tight, "T02 World point Jx=0");
        expect_near(J_w[1], T(1), tight, "T02 World point Jy=1");
        expect_near(J_w[2], T(0), tight, "T02 World point Jz=0");
        for (int i = 0; i < 3; ++i) {
            expect_near(J_w[i], J_lwa[i], tight, "T02 World point J matches LWA");
        }

        T jt_w[1] = { }, tau_w[1] = { };
        const ContactForces<T> cf_w { &world_set, lambda };
        articulus::contact_jacobian_transpose_matvec(model, ws, cf_w, q, jt_w);
        articulus::rnea(model, ws, q, v, a, none, cf_w, tau_w);
        expect_near(jt_w[0], T(1), tight, "T02 Jc^T lambda = 1");
        expect_near(tau_w[0], T(-1), tight, "T02 RNEA torque = -Jc^T lambda = -1");
    }

    // T03: Moving Local point classical acceleration. Free body with omega=(0,0,1), nu=(1,0,0),
    // spatial acceleration a=0: the physical classical acceleration of the body-fixed origin is
    // omega x nu = (0,1,0), not zero.
    template <class T> void test_moving_local_point_classical_accel()
    {
        const T tight = tight_tol<T>();
        Model<T> model;
        model.add_root();
        const int body = model.add_body("free", 0, articulus::JointModel<T>::se3(),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                T(1), { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
        const int origin = model.add_frame("origin", body, articulus::SE3<T>::identity());
        model = model.with_gravity({ T(0), T(0), T(0) });

        const ContactSet<T> local_pt(
            model, { { origin, ContactKind::Point, ReferenceFrame::Local } });
        Workspace<T> ws(model);
        const T q[7] = { T(1), T(0), T(0), T(0), T(0), T(0), T(0) }; // w,x,y,z, px,py,pz
        const T v[6] = { T(0), T(0), T(1), T(1), T(0), T(0) }; // omega_z=1, nu_x=1
        const T a[6] = { T(0), T(0), T(0), T(0), T(0), T(0) };
        T r[3] = { };
        articulus::contact_acceleration(model, ws, local_pt, q, v, a, r);
        expect_near(r[0], T(0), tight, "T03 Local point classical ax=0");
        expect_near(r[1], T(1), tight, "T03 Local point classical ay=1 (omega x nu)");
        expect_near(r[2], T(0), tight, "T03 Local point classical az=0");
    }

    template <class T> void append_cases(TestCases& result, const std::string& suffix)
    {
        result.push_back({ "chain_local" + suffix, [] { test_chain<T>(ReferenceFrame::Local); } });
        result.push_back({ "chain_local_world_aligned" + suffix,
            [] { test_chain<T>(ReferenceFrame::LocalWorldAligned); } });
        result.push_back({ "chain_world" + suffix, [] { test_chain<T>(ReferenceFrame::World); } });
        result.push_back({ "mimic" + suffix, [] { test_mimic<T>(false); } });
        result.push_back({ "mimic_floating" + suffix, [] { test_mimic<T>(true); } });
        result.push_back(
            { "joint_dynamics_and_root" + suffix, [] { test_joint_dynamics_and_root<T>(); } });
        result.push_back({ "displaced_world_point_contact" + suffix,
            [] { test_displaced_world_point_contact<T>(); } });
        result.push_back({ "moving_local_point_classical_accel" + suffix,
            [] { test_moving_local_point_classical_accel<T>(); } });
    }

    TestCases cases()
    {
        TestCases result;
        append_cases<double>(result, "");
        append_cases<float>(result, "<float>");
        result.push_back({ "validation", [] { test_validation(); } });
        return result;
    }

} // namespace articulus_test::scalar_contacts
