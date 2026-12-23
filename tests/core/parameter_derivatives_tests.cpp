#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::parameter_derivatives
{

    namespace
    {

        using namespace articulus;

        template <class T> Mat3<T> diag3(T xx, T yy, T zz)
        {
            return Mat3<T> { xx, T(0), T(0), T(0), yy, T(0), T(0), T(0), zz };
        }

        template <class T> Model<T> make_mimic_floating_model(bool floating)
        {
            Model<T> model;
            int base = 0;
            if (floating) {
                base = model.add_free_floating_base("base",
                    SpatialInertia<T>::from_com(
                        T(3.5), { T(0.02), T(-0.01), T(0.03) }, diag3(T(0.18), T(0.22), T(0.15))));
            } else {
                base = model.add_root("world");
            }
            const int j1 = model.add_body("link1", base,
                JointModel<T>::revolute({ T(0), T(0), T(1) }),
                SE3<T> { SO3<T>::exp({ T(0.1), T(-0.2), T(0.15) }), { T(0.25), T(-0.1), T(0.2) } },
                SpatialInertia<T>::from_com(T(1.8), { T(0.05), T(0.02), T(-0.03) },
                    Mat3<T> { T(0.05), T(0.004), T(-0.003), T(0.004), T(0.06), T(0.002), T(-0.003),
                        T(0.002), T(0.04) }));
            const int j2
                = model.add_body("link2", j1, JointModel<T>::revolute({ T(0), T(1), T(0) }),
                    SE3<T> { SO3<T>::exp({ T(-0.12), T(0.08), T(0.05) }),
                        { T(0.3), T(0.05), T(-0.04) } },
                    SpatialInertia<T>::from_com(T(1.2), { T(0.03), T(-0.04), T(0.02) },
                        Mat3<T> { T(0.03), T(-0.002), T(0.001), T(-0.002), T(0.035), T(-0.0015),
                            T(0.001), T(-0.0015), T(0.028) }));
            const int m1
                = model.add_mimic_body("mimic1", j2, JointModel<T>::revolute({ T(1), T(0), T(0) }),
                    SE3<T> {
                        SO3<T>::exp({ T(0.05), T(0.1), T(-0.07) }), { T(0.2), T(-0.05), T(0.08) } },
                    j1, T(-0.65), T(0.12),
                    SpatialInertia<T>::from_com(
                        T(0.9), { T(0.02), T(0.01), T(0.03) }, diag3(T(0.02), T(0.025), T(0.018))));
            const int j3
                = model.add_body("link3", base, JointModel<T>::prismatic({ T(0), T(0), T(1) }),
                    SE3<T> { SO3<T>::exp({ T(0.03), T(-0.04), T(0.09) }),
                        { T(-0.15), T(0.22), T(0.1) } },
                    SpatialInertia<T>::from_com(
                        T(1.4), { T(-0.02), T(0.04), T(0.01) }, diag3(T(0.04), T(0.03), T(0.045))));
            model.add_mimic_body("mimic2", j3, JointModel<T>::revolute({ T(0), T(1), T(0) }),
                SE3<T> { SO3<T>::identity(), { T(0.18), T(0.02), T(-0.06) } }, j2, T(1.3), T(-0.05),
                SpatialInertia<T>::from_com(
                    T(0.7), { T(0.01), T(-0.02), T(0.02) }, diag3(T(0.015), T(0.02), T(0.012))));
            model.add_frame("tip1", m1,
                SE3<T> {
                    SO3<T>::exp({ T(0.2), T(-0.1), T(0.05) }), { T(0.1), T(0.02), T(-0.03) } });
            model.add_frame(
                "tip2", j3, SE3<T> { SO3<T>::identity(), { T(-0.05), T(0.08), T(0.04) } });
            return model;
        }

        Model<double> with_joint_dyn(const Model<double>& base)
        {
            const int nv = base.nv();
            std::vector<double> arm(static_cast<std::size_t>(nv));
            std::vector<double> damp(static_cast<std::size_t>(nv));
            std::vector<double> fric(static_cast<std::size_t>(nv));
            std::vector<double> scale(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                arm[static_cast<std::size_t>(i)] = 0.05 + 0.02 * (i % 5);
                damp[static_cast<std::size_t>(i)] = 0.08 + 0.03 * (i % 4);
                fric[static_cast<std::size_t>(i)] = 0.06 + 0.02 * (i % 3);
                scale[static_cast<std::size_t>(i)] = 0.15 + 0.04 * (i % 3);
            }
            return base.with_armature(arm).with_damping(damp).with_friction(fric, scale);
        }

        double dot_vec(const std::vector<double>& a, const std::vector<double>& b)
        {
            double s = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                s += a[i] * b[i];
            }
            return s;
        }

        Model<double> perturb_model(
            const Model<double>& base, const ParameterTangents<double>& pt, double eps)
        {
            const int nb = base.num_bodies();
            const int nv = base.nv();
            Model<double> m = base;
            if (pt.has_inertia()) {
                std::vector<SpatialInertia<double>> inertias = base.inertia();
                for (int b = 0; b < nb; ++b) {
                    if (pt.inertial_params != nullptr) {
                        double pi[10];
                        inertial_parameters_from_spatial(inertias[static_cast<std::size_t>(b)], pi);
                        for (int k = 0; k < 10; ++k) {
                            pi[k] += eps * pt.inertial_params[static_cast<std::size_t>(b) * 10 + k];
                        }
                        inertias[static_cast<std::size_t>(b)]
                            = spatial_from_inertial_parameters(pi);
                    } else {
                        auto& I = inertias[static_cast<std::size_t>(b)];
                        if (pt.mass != nullptr) {
                            I.mass += eps * pt.mass[b];
                        }
                        if (pt.com != nullptr) {
                            I.center.x += eps * pt.com[b * 3 + 0];
                            I.center.y += eps * pt.com[b * 3 + 1];
                            I.center.z += eps * pt.com[b * 3 + 2];
                        }
                        if (pt.inertia_com != nullptr) {
                            const double* d = pt.inertia_com + b * 6;
                            I.inertia_com.v[0] += eps * d[0];
                            I.inertia_com.v[1] += eps * d[1];
                            I.inertia_com.v[3] += eps * d[1];
                            I.inertia_com.v[2] += eps * d[2];
                            I.inertia_com.v[6] += eps * d[2];
                            I.inertia_com.v[4] += eps * d[3];
                            I.inertia_com.v[5] += eps * d[4];
                            I.inertia_com.v[7] += eps * d[4];
                            I.inertia_com.v[8] += eps * d[5];
                        }
                    }
                }
                m = m.with_inertias(inertias);
            }
            if (pt.has_placement()) {
                std::vector<SE3<double>> poses = base.placements();
                for (int b = 0; b < nb; ++b) {
                    SE3<double> p = poses[static_cast<std::size_t>(b)];
                    if (pt.placements != nullptr) {
                        const double* e = pt.placements + b * 6;
                        const Twist6<double> xi { { eps * e[0], eps * e[1], eps * e[2] },
                            { eps * e[3], eps * e[4], eps * e[5] } };
                        p = p * SE3<double>::exp(xi);
                    }
                    if (pt.translations != nullptr) {
                        const double* t = pt.translations + b * 3;
                        p.translation.x += eps * t[0];
                        p.translation.y += eps * t[1];
                        p.translation.z += eps * t[2];
                    }
                    poses[static_cast<std::size_t>(b)] = p;
                }
                m = m.with_placements(poses);
            }
            if (pt.gravity != nullptr) {
                Vec3<double> g = base.gravity();
                g.x += eps * pt.gravity[0];
                g.y += eps * pt.gravity[1];
                g.z += eps * pt.gravity[2];
                m = m.with_gravity(g);
            }
            if (pt.armature != nullptr) {
                std::vector<double> a = base.armature().empty()
                    ? std::vector<double>(static_cast<std::size_t>(nv), 0.0)
                    : base.armature();
                for (int k = 0; k < nv; ++k) {
                    a[static_cast<std::size_t>(k)] += eps * pt.armature[k];
                }
                m = m.with_armature(a);
            }
            if (pt.damping != nullptr) {
                std::vector<double> d = base.damping().empty()
                    ? std::vector<double>(static_cast<std::size_t>(nv), 0.0)
                    : base.damping();
                for (int k = 0; k < nv; ++k) {
                    d[static_cast<std::size_t>(k)] += eps * pt.damping[k];
                }
                m = m.with_damping(d);
            }
            if (pt.friction != nullptr) {
                std::vector<double> f = base.friction();
                for (int k = 0; k < nv; ++k) {
                    f[static_cast<std::size_t>(k)] += eps * pt.friction[k];
                }
                m = m.with_friction(f, base.friction_velocity());
            }
            return m;
        }

        void test_local_helpers()
        {
            std::mt19937 rng(42);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            const SpatialInertia<double> I
                = SpatialInertia<double>::from_com(2.3, { 0.12, -0.07, 0.09 },
                    Mat3<double> { 0.15, 0.02, -0.015, 0.02, 0.18, 0.01, -0.015, 0.01, 0.12 });
            double pi[10];
            inertial_parameters_from_spatial(I, pi);
            const SpatialInertia<double> I2 = spatial_from_inertial_parameters(pi);
            expect_near(I2.mass, I.mass, 1e-14, "pi roundtrip mass");
            expect_vec_near(I2.center, I.center, 1e-14, "pi roundtrip com");
            for (int k = 0; k < 9; ++k) {
                expect_near(I2.inertia_com.v[k], I.inertia_com.v[k], 1e-14, "pi roundtrip I_C");
            }

            // Regressor mul matches I*a + v x* (I*v) and matches dense 6x10 Y matrix.
            const SpatialMotion<double> v { { u(rng), u(rng), u(rng) },
                { u(rng), u(rng), u(rng) } };
            const SpatialMotion<double> a { { u(rng), u(rng), u(rng) },
                { u(rng), u(rng), u(rng) } };
            const SpatialForce<double> f_ref = I.mul(a) + cross_force(v, I.momentum(v));
            const SpatialForce<double> f_reg = body_regressor_mul(v, a, pi);
            expect_vec_near(f_reg.torque, f_ref.torque, 1e-14, "body_regressor_mul torque");
            expect_vec_near(f_reg.force, f_ref.force, 1e-14, "body_regressor_mul force");

            double Y[60];
            body_regressor_matrix(v, a, Y);
            double f_mat[6] { };
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 10; ++c) {
                    f_mat[r] += Y[r * 10 + c] * pi[c];
                }
            }
            for (int k = 0; k < 3; ++k) {
                expect_near(f_mat[k], f_ref.torque[k], 1e-14, "Y matrix torque");
                expect_near(f_mat[3 + k], f_ref.force[k], 1e-14, "Y matrix force");
            }

            // Adjoint check: <f_bar, Y*d_pi> == <Y^T f_bar, d_pi>
            const SpatialMotion<double> f_bar { { u(rng), u(rng), u(rng) },
                { u(rng), u(rng), u(rng) } };
            double d_pi[10], pi_bar[10];
            for (int k = 0; k < 10; ++k) {
                d_pi[k] = u(rng);
            }
            const SpatialForce<double> df = body_regressor_mul(v, a, d_pi);
            body_regressor_transpose_mul(v, a, f_bar, pi_bar);
            const double lhs = f_bar.angular.dot(df.torque) + f_bar.linear.dot(df.force);
            double rhs = 0.0;
            for (int k = 0; k < 10; ++k) {
                rhs += pi_bar[k] * d_pi[k];
            }
            expect_near(lhs, rhs, 1e-14, "body_regressor adjoint");

            // Physical <-> standard tangent/cotangent exact adjoint check.
            const double dm = u(rng);
            const Vec3<double> dc { u(rng), u(rng), u(rng) };
            double dIc[6] { u(rng), u(rng), u(rng), u(rng), u(rng), u(rng) };
            physical_to_standard_tangent(I.mass, I.center, dm, dc, dIc, d_pi);
            double m_bar = 0.0;
            Vec3<double> c_bar { };
            double Ic_bar[6] { };
            standard_to_physical_cotangent(I.mass, I.center, pi_bar, m_bar, c_bar, Ic_bar);
            double lhs_p = 0.0;
            for (int k = 0; k < 10; ++k) {
                lhs_p += pi_bar[k] * d_pi[k];
            }
            double rhs_p = m_bar * dm + c_bar.dot(dc);
            for (int k = 0; k < 6; ++k) {
                rhs_p += Ic_bar[k] * dIc[k];
            }
            expect_near(lhs_p, rhs_p, 1e-14, "physical<->standard adjoint");
        }

        // Tests RNEA and ABA JVP & VJP w.r.t. every parameter group against central FD and
        // machine-precision adjoint pairing, plus multi-tangent TangentGroup parity.
        void test_rnea_and_aba_parameters(const Model<double>& base, bool with_contacts = false)
        {
            const Model<double> model = with_joint_dyn(base);
            const int nb = model.num_bodies();
            const int nq = model.nq();
            const int nv = model.nv();
            std::mt19937 rng(1234 + nb * 7);
            std::uniform_real_distribution<double> u(-0.6, 0.6);

            std::vector<double> q(static_cast<std::size_t>(nq));
            random_configuration(model, rng, q.data());
            std::vector<double> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv)),
                tau_in(static_cast<std::size_t>(nv));
            std::vector<double> dq(static_cast<std::size_t>(nv)), dv(static_cast<std::size_t>(nv)),
                da(static_cast<std::size_t>(nv)), dtau_in(static_cast<std::size_t>(nv));
            std::vector<double> tau_bar(static_cast<std::size_t>(nv)),
                a_bar(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(i)] = u(rng);
                a[static_cast<std::size_t>(i)] = u(rng);
                tau_in[static_cast<std::size_t>(i)] = u(rng);
                dq[static_cast<std::size_t>(i)] = u(rng);
                dv[static_cast<std::size_t>(i)] = u(rng);
                da[static_cast<std::size_t>(i)] = u(rng);
                dtau_in[static_cast<std::size_t>(i)] = u(rng);
                tau_bar[static_cast<std::size_t>(i)] = u(rng);
                a_bar[static_cast<std::size_t>(i)] = u(rng);
            }

            std::vector<double> d_mass(static_cast<std::size_t>(nb)),
                d_com(static_cast<std::size_t>(nb) * 3), d_ic(static_cast<std::size_t>(nb) * 6),
                d_pi(static_cast<std::size_t>(nb) * 10), d_pl(static_cast<std::size_t>(nb) * 6),
                d_tr(static_cast<std::size_t>(nb) * 3), d_grav(3),
                d_arm(static_cast<std::size_t>(nv)), d_damp(static_cast<std::size_t>(nv)),
                d_fric(static_cast<std::size_t>(nv));
            for (int b = 0; b < nb; ++b) {
                // Keep body 0 mass tangent 0 if body 0 is massless universe (mass >= 0 check).
                const bool has_mass = model.inertia()[static_cast<std::size_t>(b)].mass > 0.0;
                d_mass[static_cast<std::size_t>(b)] = has_mass ? 0.2 * u(rng) : 0.0;
                for (int k = 0; k < 3; ++k) {
                    d_com[static_cast<std::size_t>(b) * 3 + k] = has_mass ? 0.1 * u(rng) : 0.0;
                    d_tr[static_cast<std::size_t>(b) * 3 + k] = 0.2 * u(rng);
                }
                for (int k = 0; k < 6; ++k) {
                    d_ic[static_cast<std::size_t>(b) * 6 + k] = has_mass ? 0.05 * u(rng) : 0.0;
                    d_pl[static_cast<std::size_t>(b) * 6 + k] = 0.2 * u(rng);
                }
                for (int k = 0; k < 10; ++k) {
                    d_pi[static_cast<std::size_t>(b) * 10 + k] = has_mass ? 0.05 * u(rng) : 0.0;
                }
            }
            for (int k = 0; k < 3; ++k) {
                d_grav[static_cast<std::size_t>(k)] = u(rng);
            }
            for (int k = 0; k < nv; ++k) {
                d_arm[static_cast<std::size_t>(k)] = 0.02 * u(rng);
                d_damp[static_cast<std::size_t>(k)] = 0.05 * u(rng);
                d_fric[static_cast<std::size_t>(k)] = 0.03 * u(rng);
            }

            // Optional world-frame contact forces to test turning under placement perturbations.
            std::unique_ptr<ContactSet<double>> contact_set;
            std::vector<double> c_forces, c_force_tangents, c_force_bar;
            ContactForces<double> cf;
            const ContactForces<double>* cf_ptr = nullptr;
            if (with_contacts && model.num_frames() > 0) {
                std::vector<Contact> specs;
                for (int f = 0; f < model.num_frames(); ++f) {
                    specs.push_back({ f, f % 2 == 0 ? ContactKind::Point : ContactKind::Wrench,
                        f % 2 == 0 ? ReferenceFrame::LocalWorldAligned : ReferenceFrame::World });
                }
                contact_set = std::make_unique<ContactSet<double>>(model, specs);
                const int m = contact_set->force_dimension();
                c_forces.resize(static_cast<std::size_t>(m));
                c_force_tangents.resize(static_cast<std::size_t>(m));
                c_force_bar.resize(static_cast<std::size_t>(m));
                for (int k = 0; k < m; ++k) {
                    c_forces[static_cast<std::size_t>(k)] = u(rng);
                    c_force_tangents[static_cast<std::size_t>(k)] = u(rng);
                }
                cf.set = contact_set.get();
                cf.forces = c_forces.data();
                cf.tangents = c_force_tangents.data();
                cf.cotangents = c_force_bar.data();
                cf_ptr = &cf;
            }

            // Test both physical inertia bundle and standard barycentric bundle.
            for (int mode = 0; mode < 2; ++mode) {
                ParameterTangents<double> pt;
                if (mode == 0) {
                    pt.mass = d_mass.data();
                    pt.com = d_com.data();
                    pt.inertia_com = d_ic.data();
                    pt.placements = d_pl.data();
                } else {
                    pt.inertial_params = d_pi.data();
                    pt.translations = d_tr.data();
                }
                pt.gravity = d_grav.data();
                pt.armature = d_arm.data();
                pt.damping = d_damp.data();
                pt.friction = d_fric.data();

                Workspace<double> ws(model);
                JvpWorkspace<double> jvp_ws(model);
                VjpWorkspace<double> vjp_ws(model);

                // --- RNEA JVP vs Central FD ---
                const SpatialForce<double>* no_ext = nullptr;
                std::vector<double> tau_out(static_cast<std::size_t>(nv)),
                    dtau(static_cast<std::size_t>(nv));
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), dq.data(), dv.data(),
                    da.data(), pt, tau_out.data(), dtau.data(), no_ext, no_ext, cf_ptr);

                const double eps = 1e-6;
                const Model<double> m_plus = perturb_model(model, pt, eps);
                const Model<double> m_minus = perturb_model(model, pt, -eps);
                std::vector<double> qp(static_cast<std::size_t>(nq)),
                    qm(static_cast<std::size_t>(nq));
                integrate(model, q.data(), dq.data(), eps, qp.data());
                integrate(model, q.data(), dq.data(), -eps, qm.data());
                std::vector<double> vp(nv), vm(nv), ap(nv), am(nv), taup(nv), taum(nv);
                for (int k = 0; k < nv; ++k) {
                    vp[k] = v[k] + eps * dv[k];
                    vm[k] = v[k] - eps * dv[k];
                    ap[k] = a[k] + eps * da[k];
                    am[k] = a[k] - eps * da[k];
                }
                Workspace<double> wsp(m_plus), wsm(m_minus);
                if (cf_ptr != nullptr) {
                    std::vector<Contact> specs;
                    for (int f = 0; f < model.num_frames(); ++f) {
                        specs.push_back({ f, f % 2 == 0 ? ContactKind::Point : ContactKind::Wrench,
                            f % 2 == 0 ? ReferenceFrame::LocalWorldAligned
                                       : ReferenceFrame::World });
                    }
                    ContactSet<double> csp(m_plus, specs), csm(m_minus, specs);
                    std::vector<double> fp(c_forces.size()), fm(c_forces.size());
                    for (std::size_t k = 0; k < c_forces.size(); ++k) {
                        fp[k] = c_forces[k] + eps * c_force_tangents[k];
                        fm[k] = c_forces[k] - eps * c_force_tangents[k];
                    }
                    ContactForces<double> cfp { &csp, fp.data() };
                    ContactForces<double> cfm { &csm, fm.data() };
                    rnea(m_plus, wsp, qp.data(), vp.data(), ap.data(), no_ext, cfp, taup.data());
                    rnea(m_minus, wsm, qm.data(), vm.data(), am.data(), no_ext, cfm, taum.data());
                } else {
                    rnea(m_plus, wsp, qp.data(), vp.data(), ap.data(), taup.data());
                    rnea(m_minus, wsm, qm.data(), vm.data(), am.data(), taum.data());
                }
                for (int k = 0; k < nv; ++k) {
                    const double fd = (taup[k] - taum[k]) / (2.0 * eps);
                    expect_near(dtau[k], fd, 1e-6, "rnea_jvp param FD");
                }

                // --- RNEA VJP adjoint pairing (~1e-14) ---
                std::vector<double> tau_vjp(nv), q_bar(nv), v_bar(nv), a_bar_out(nv);
                std::vector<double> m_bar(nb), c_bar(nb * 3), ic_bar(nb * 6), pi_bar(nb * 10),
                    pl_bar(nb * 6), tr_bar(nb * 3), g_bar(3), arm_bar(nv), damp_bar(nv),
                    fric_bar(nv);
                ParameterCotangents<double> pc;
                pc.mass = m_bar.data();
                pc.com = c_bar.data();
                pc.inertia_com = ic_bar.data();
                pc.inertial_params = pi_bar.data();
                pc.placements = pl_bar.data();
                pc.translations = tr_bar.data();
                pc.gravity = g_bar.data();
                pc.armature = arm_bar.data();
                pc.damping = damp_bar.data();
                pc.friction = fric_bar.data();
                rnea_vjp(model, ws, vjp_ws, q.data(), v.data(), a.data(), tau_bar.data(),
                    tau_vjp.data(), q_bar.data(), v_bar.data(), a_bar_out.data(), pc, no_ext,
                    cf_ptr);
                const double lhs_rnea = dot_vec(tau_bar, dtau);
                double rhs_rnea = dot_vec(q_bar, dq) + dot_vec(v_bar, dv) + dot_vec(a_bar_out, da)
                    + dot_vec(g_bar, d_grav) + dot_vec(arm_bar, d_arm) + dot_vec(damp_bar, d_damp)
                    + dot_vec(fric_bar, d_fric);
                if (mode == 0) {
                    rhs_rnea += dot_vec(m_bar, d_mass) + dot_vec(c_bar, d_com)
                        + dot_vec(ic_bar, d_ic) + dot_vec(pl_bar, d_pl);
                } else {
                    rhs_rnea += dot_vec(pi_bar, d_pi) + dot_vec(tr_bar, d_tr);
                }
                if (cf_ptr != nullptr) {
                    rhs_rnea += dot_vec(c_force_bar, c_force_tangents);
                }
                expect_near(lhs_rnea, rhs_rnea, 1e-12, "rnea JVP/VJP param adjoint");

                // --- ABA JVP vs Central FD ---
                std::vector<double> a_out(nv), da_out(nv);
                aba_jvp(model, ws, jvp_ws, q.data(), v.data(), tau_in.data(), dq.data(), dv.data(),
                    dtau_in.data(), pt, a_out.data(), da_out.data(), no_ext, no_ext, cf_ptr);

                std::vector<double> tau_p(nv), tau_m(nv), a_p(nv), a_m(nv);
                for (int k = 0; k < nv; ++k) {
                    tau_p[k] = tau_in[k] + eps * dtau_in[k];
                    tau_m[k] = tau_in[k] - eps * dtau_in[k];
                }
                if (cf_ptr != nullptr) {
                    std::vector<Contact> specs;
                    for (int f = 0; f < model.num_frames(); ++f) {
                        specs.push_back({ f, f % 2 == 0 ? ContactKind::Point : ContactKind::Wrench,
                            f % 2 == 0 ? ReferenceFrame::LocalWorldAligned
                                       : ReferenceFrame::World });
                    }
                    ContactSet<double> csp(m_plus, specs), csm(m_minus, specs);
                    std::vector<double> fp(c_forces.size()), fm(c_forces.size());
                    for (std::size_t k = 0; k < c_forces.size(); ++k) {
                        fp[k] = c_forces[k] + eps * c_force_tangents[k];
                        fm[k] = c_forces[k] - eps * c_force_tangents[k];
                    }
                    ContactForces<double> cfp { &csp, fp.data() };
                    ContactForces<double> cfm { &csm, fm.data() };
                    aba(m_plus, wsp, qp.data(), vp.data(), tau_p.data(), no_ext, cfp, a_p.data());
                    aba(m_minus, wsm, qm.data(), vm.data(), tau_m.data(), no_ext, cfm, a_m.data());
                } else {
                    aba(m_plus, wsp, qp.data(), vp.data(), tau_p.data(), a_p.data());
                    aba(m_minus, wsm, qm.data(), vm.data(), tau_m.data(), a_m.data());
                }
                for (int k = 0; k < nv; ++k) {
                    const double fd = (a_p[k] - a_m[k]) / (2.0 * eps);
                    expect_near(da_out[k], fd, 2e-5, "aba_jvp param FD");
                }

                // --- ABA VJP adjoint pairing (~1e-13) ---
                std::vector<double> a_vjp(nv), tau_bar_out(nv);
                aba_vjp(model, ws, vjp_ws, q.data(), v.data(), tau_in.data(), a_bar.data(),
                    a_vjp.data(), tau_bar_out.data(), q_bar.data(), v_bar.data(), pc, no_ext,
                    cf_ptr);
                const double lhs_aba = dot_vec(a_bar, da_out);
                double rhs_aba = dot_vec(tau_bar_out, dtau_in) + dot_vec(q_bar, dq)
                    + dot_vec(v_bar, dv) + dot_vec(g_bar, d_grav) + dot_vec(arm_bar, d_arm)
                    + dot_vec(damp_bar, d_damp) + dot_vec(fric_bar, d_fric);
                if (mode == 0) {
                    rhs_aba += dot_vec(m_bar, d_mass) + dot_vec(c_bar, d_com)
                        + dot_vec(ic_bar, d_ic) + dot_vec(pl_bar, d_pl);
                } else {
                    rhs_aba += dot_vec(pi_bar, d_pi) + dot_vec(tr_bar, d_tr);
                }
                if (cf_ptr != nullptr) {
                    rhs_aba += dot_vec(c_force_bar, c_force_tangents);
                }
                expect_near(lhs_aba, rhs_aba, 1e-11, "aba JVP/VJP param adjoint");

                // Nullable state cotangents (parameter-only VJP) matches full VJP identically.
                std::vector<double> m_bar2(nb), pl_bar2(nb * 6), g_bar2(3);
                ParameterCotangents<double> pc_only;
                pc_only.mass = m_bar2.data();
                pc_only.placements = pl_bar2.data();
                pc_only.gravity = g_bar2.data();
                double* no_out = nullptr;
                aba_vjp(model, ws, vjp_ws, q.data(), v.data(), tau_in.data(), a_bar.data(),
                    a_vjp.data(), tau_bar_out.data(), no_out, no_out, pc_only, no_ext, cf_ptr);
                for (int b = 0; b < nb; ++b) {
                    expect_near(m_bar2[b], m_bar[b], 1e-14, "nullable q_bar/v_bar mass");
                    for (int k = 0; k < 6; ++k) {
                        expect_near(pl_bar2[b * 6 + k], pl_bar[b * 6 + k], 1e-14,
                            "nullable q_bar/v_bar pl");
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    expect_near(g_bar2[k], g_bar[k], 1e-14, "nullable q_bar/v_bar gravity");
                }
            }

            // --- Multi-tangent TangentGroup parity ---
            constexpr int K = 3;
            std::vector<double> dq_g(K * nv), dv_g(K * nv), da_g(K * nv), dtau_g(K * nv);
            std::vector<double> dm_g(K * nb), dc_g(K * nb * 3), dic_g(K * nb * 6),
                dpl_g(K * nb * 6), dg_g(K * 3), darm_g(K * nv), ddamp_g(K * nv), dfric_g(K * nv);
            for (int j = 0; j < K; ++j) {
                for (int k = 0; k < nv; ++k) {
                    dq_g[j * nv + k] = u(rng);
                    dv_g[j * nv + k] = u(rng);
                    da_g[j * nv + k] = u(rng);
                    dtau_g[j * nv + k] = u(rng);
                    darm_g[j * nv + k] = 0.02 * u(rng);
                    ddamp_g[j * nv + k] = 0.04 * u(rng);
                    dfric_g[j * nv + k] = 0.03 * u(rng);
                }
                for (int b = 0; b < nb; ++b) {
                    dm_g[j * nb + b] = 0.1 * u(rng);
                    for (int k = 0; k < 3; ++k)
                        dc_g[(j * nb + b) * 3 + k] = 0.05 * u(rng);
                    for (int k = 0; k < 6; ++k) {
                        dic_g[(j * nb + b) * 6 + k] = 0.02 * u(rng);
                        dpl_g[(j * nb + b) * 6 + k] = 0.1 * u(rng);
                    }
                }
                for (int k = 0; k < 3; ++k)
                    dg_g[j * 3 + k] = u(rng);
            }
            ParameterTangents<double> pt_g;
            pt_g.mass = dm_g.data();
            pt_g.com = dc_g.data();
            pt_g.inertia_com = dic_g.data();
            pt_g.placements = dpl_g.data();
            pt_g.gravity = dg_g.data();
            pt_g.armature = darm_g.data();
            pt_g.damping = ddamp_g.data();
            pt_g.friction = dfric_g.data();

            Workspace<double> ws(model);
            JvpWorkspace<double> jvp_ws(model);
            std::vector<double> tau_g(nv), dtau_out_g(K * nv), a_g(nv), da_out_g(K * nv);
            TangentGroup<double> rnea_tg(K);
            rnea_tg.with_dq(dq_g.data())
                .with_dv(dv_g.data())
                .with_da(da_g.data())
                .with_parameters(pt_g);
            rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), rnea_tg, tau_g.data(),
                dtau_out_g.data());

            TangentGroup<double> aba_tg(K);
            aba_tg.with_dq(dq_g.data())
                .with_dv(dv_g.data())
                .with_dtau(dtau_g.data())
                .with_parameters(pt_g);
            aba_jvp(model, ws, jvp_ws, q.data(), v.data(), tau_in.data(), aba_tg, a_g.data(),
                da_out_g.data());

            for (int j = 0; j < K; ++j) {
                std::vector<double> tau_s(nv), dtau_s(nv), a_s(nv), da_s(nv);
                const ParameterTangents<double> slice = pt_g.at(j, nb, nv);
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), dq_g.data() + j * nv,
                    dv_g.data() + j * nv, da_g.data() + j * nv, slice, tau_s.data(), dtau_s.data());
                aba_jvp(model, ws, jvp_ws, q.data(), v.data(), tau_in.data(), dq_g.data() + j * nv,
                    dv_g.data() + j * nv, dtau_g.data() + j * nv, slice, a_s.data(), da_s.data());
                for (int k = 0; k < nv; ++k) {
                    expect_near(
                        dtau_out_g[j * nv + k], dtau_s[k], 1e-13, "rnea TangentGroup param parity");
                    expect_near(
                        da_out_g[j * nv + k], da_s[k], 1e-13, "aba TangentGroup param parity");
                }
            }
        }

        void test_nominal_zero_armature_damping_and_validation()
        {
            const Model<double> model = models::branching_tree<double>();
            const int nv = model.nv();
            const int nb = model.num_bodies();
            std::mt19937 rng(99);
            std::vector<double> q(model.nq()), v(nv, 0.3), a(nv, -0.5), tau(nv), dtau(nv);
            random_configuration(model, rng, q.data());
            std::vector<double> d_arm(nv, 0.2), d_damp(nv, 0.4), d_fric(nv, 0.1), d_mass(nb, 0.1),
                d_pi(nb * 10, 0.1);
            Workspace<double> ws(model);
            JvpWorkspace<double> jvp_ws(model);
            VjpWorkspace<double> vjp_ws(model);

            // Armature and damping derivatives work even when nominal model has no joint dynamics.
            const double* no_in = nullptr;
            double* no_out = nullptr;
            ParameterTangents<double> pt;
            pt.armature = d_arm.data();
            pt.damping = d_damp.data();
            rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in, pt,
                tau.data(), dtau.data());
            for (int k = 0; k < nv; ++k) {
                expect_near(
                    dtau[k], d_arm[k] * a[k] + d_damp[k] * v[k], 1e-14, "nominal-zero arm/damp");
            }

            // Validation errors: mutually exclusive inertial_params + mass; friction without scale.
            ParameterTangents<double> bad_inertia;
            bad_inertia.mass = d_mass.data();
            bad_inertia.inertial_params = d_pi.data();
            expect_throws_as<std::invalid_argument>(
                [&] {
                    rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in,
                        bad_inertia, tau.data(), dtau.data());
                },
                "mutually exclusive inertia tangents");

            ParameterTangents<double> bad_fric;
            bad_fric.friction = d_fric.data();
            expect_throws_as<std::invalid_argument>(
                [&] {
                    rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in,
                        bad_fric, tau.data(), dtau.data());
                },
                "friction tangent without friction_velocity");

            std::vector<double> fric_bar(nv);
            ParameterCotangents<double> bad_fric_bar;
            bad_fric_bar.friction = fric_bar.data();
            expect_throws_as<std::invalid_argument>(
                [&] {
                    rnea_vjp(model, ws, vjp_ws, q.data(), v.data(), a.data(), a.data(), tau.data(),
                        no_out, no_out, no_out, bad_fric_bar);
                },
                "friction cotangent without friction_velocity");
        }

        void test_log_cholesky_parameterization()
        {
            const double theta[10]
                = { -1.2, -0.8, -0.5, 0.7, 0.15, -0.09, 0.11, 0.23, -0.17, 0.08 };
            double pi[10] { };
            log_cholesky_to_inertial_params(theta, pi);

            // Round-trip via inertial_params_to_log_cholesky.
            double theta_rt[10] { };
            expect(inertial_params_to_log_cholesky(pi, theta_rt), "SPD pi should invert");
            for (int i = 0; i < 10; ++i) {
                expect_near(theta_rt[i], theta[i], 1e-13, "log_cholesky round-trip");
            }

            // Round-trip via SpatialInertia.
            const SpatialInertia<double> inertia = log_cholesky_to_spatial(theta);
            double theta_sp[10] { };
            expect(spatial_to_log_cholesky(inertia, theta_sp), "SPD SpatialInertia should invert");
            for (int i = 0; i < 10; ++i) {
                expect_near(theta_sp[i], theta[i], 1e-13, "spatial_to_log_cholesky round-trip");
            }

            // Non-SPD rejection (negative mass and non-SPD inertia).
            double bad_pi[10] = { -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0 };
            expect(!inertial_params_to_log_cholesky(bad_pi, theta_rt),
                "negative mass must fail SPD Cholesky");
            double bad_triangle[10] = { 1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.1, 0.0, 0.0, 0.5 };
            expect(!inertial_params_to_log_cholesky(bad_triangle, theta_rt),
                "triangle-inequality violation must fail SPD Cholesky");

            // JVP vs central finite differences.
            const double d_theta[10]
                = { 0.3, -0.2, 0.15, -0.4, 0.25, -0.1, 0.35, -0.05, 0.2, -0.3 };
            double pi_jvp[10] { };
            double d_pi[10] { };
            log_cholesky_to_inertial_params_jvp(theta, d_theta, pi_jvp, d_pi);
            const double eps = 1e-7;
            double theta_p[10] { }, theta_m[10] { }, pi_p[10] { }, pi_m[10] { };
            for (int i = 0; i < 10; ++i) {
                expect_near(pi_jvp[i], pi[i], 1e-15, "jvp primal parity");
                theta_p[i] = theta[i] + eps * d_theta[i];
                theta_m[i] = theta[i] - eps * d_theta[i];
            }
            log_cholesky_to_inertial_params(theta_p, pi_p);
            log_cholesky_to_inertial_params(theta_m, pi_m);
            for (int i = 0; i < 10; ++i) {
                const double fd = (pi_p[i] - pi_m[i]) / (2.0 * eps);
                expect_near(d_pi[i], fd, 1e-8, "log_cholesky jvp vs fd");
            }

            // VJP adjoint identity: <pi_bar, d_pi> == <theta_bar, d_theta>.
            const double pi_bar[10] = { 0.7, -0.3, 0.5, -0.2, 0.4, -0.6, 0.8, -0.1, 0.9, -0.5 };
            double theta_bar[10] { };
            log_cholesky_to_inertial_params_vjp(theta, pi_bar, theta_bar);
            double lhs = 0.0;
            double rhs = 0.0;
            for (int i = 0; i < 10; ++i) {
                lhs += pi_bar[i] * d_pi[i];
                rhs += theta_bar[i] * d_theta[i];
            }
            expect_near(lhs, rhs, 1e-13, "log_cholesky vjp adjoint identity");
        }

        std::vector<double> make_contact_references(
            const Model<double>& model, const ContactSet<double>& set, const double* q)
        {
            Workspace<double> ws(model);
            std::vector<SE3<double>> frames(static_cast<std::size_t>(model.num_frames()));
            forward_frame_kinematics(
                model, ws, q, static_cast<SE3<double>*>(nullptr), frames.data());
            const auto contacts = set.contacts();
            std::vector<double> refs(contacts.size() * 7, 0.0);
            for (std::size_t c = 0; c < contacts.size(); ++c) {
                const int f = contacts[c].frame;
                const SE3<double>& W = frames[static_cast<std::size_t>(f)];
                const double s = 0.01 * static_cast<double>(f + 1);
                const SE3<double> target { W.rotation * SO3<double>::exp({ 0.05 + s, -0.04, 0.03 }),
                    W.translation + Vec3<double> { 0.03 + s, -0.02, 0.04 } };
                const auto quat = target.rotation.quaternion();
                refs[c * 7 + 0] = quat.w;
                refs[c * 7 + 1] = quat.x;
                refs[c * 7 + 2] = quat.y;
                refs[c * 7 + 3] = quat.z;
                refs[c * 7 + 4] = target.translation.x;
                refs[c * 7 + 5] = target.translation.y;
                refs[c * 7 + 6] = target.translation.z;
            }
            return refs;
        }

        void test_constrained_and_impulse_parameters(
            const Model<double>& base_model, const std::vector<Contact>& specs, bool redundant)
        {
            const Model<double> model = with_joint_dyn(base_model);
            const int nq = model.nq();
            const int nv = model.nv();
            const int nb = model.num_bodies();
            ContactSet<double> set(model, specs);
            const int m = set.force_dimension();

            std::mt19937 rng(redundant ? 4321 : 1234);
            std::uniform_real_distribution<double> u(-0.6, 0.6);

            std::vector<double> q(nq), v(nv), tau(nv), dq(nv), dv(nv), dtau(nv);
            std::vector<double> a_bar(nv), lam_bar(m);
            random_configuration(model, rng, q.data());
            for (int k = 0; k < nv; ++k) {
                v[k] = u(rng);
                tau[k] = u(rng);
                dq[k] = u(rng);
                dv[k] = u(rng);
                dtau[k] = u(rng);
                a_bar[k] = u(rng);
            }
            for (int c = 0; c < m; ++c) {
                lam_bar[c] = u(rng);
            }
            std::vector<double> refs = make_contact_references(model, set, q.data());

            std::vector<double> d_mass(nb), d_com(nb * 3), d_ic(nb * 6), d_pi(nb * 10),
                d_pl(nb * 6), d_tr(nb * 3), d_grav(3), d_arm(nv), d_damp(nv), d_fric(nv);
            for (int b = 0; b < nb; ++b) {
                const bool has_mass = model.inertia()[b].mass > 0.0;
                d_mass[b] = has_mass ? 0.12 * u(rng) : 0.0;
                for (int k = 0; k < 3; ++k) {
                    d_com[b * 3 + k] = has_mass ? 0.04 * u(rng) : 0.0;
                    d_tr[b * 3 + k] = 0.06 * u(rng);
                }
                for (int k = 0; k < 6; ++k) {
                    d_ic[b * 6 + k] = has_mass ? 0.015 * u(rng) : 0.0;
                    d_pl[b * 6 + k] = 0.08 * u(rng);
                }
                for (int k = 0; k < 10; ++k) {
                    d_pi[b * 10 + k] = has_mass ? 0.04 * u(rng) : 0.0;
                }
            }
            for (int k = 0; k < 3; ++k) {
                d_grav[k] = u(rng);
            }
            for (int k = 0; k < nv; ++k) {
                d_arm[k] = 0.02 * u(rng);
                d_damp[k] = 0.04 * u(rng);
                d_fric[k] = 0.03 * u(rng);
            }

            const double eps = 1e-6;
            const double restitution = 0.35;

            for (ConstraintSolver solver :
                { ConstraintSolver::Direct, ConstraintSolver::Recursive }) {
                ConstraintSettings<double> settings;
                settings.solver = solver;
                settings.Kp = 4.0;
                settings.Kd = 2.0;
                settings.tolerance = 1e-11;
                settings.max_iterations = 80;

                for (int mode = 0; mode < 2; ++mode) {
                    ParameterTangents<double> pt;
                    if (mode == 0) {
                        pt.mass = d_mass.data();
                        pt.com = d_com.data();
                        pt.inertia_com = d_ic.data();
                        pt.placements = d_pl.data();
                    } else {
                        pt.inertial_params = d_pi.data();
                        pt.translations = d_tr.data();
                    }
                    pt.gravity = d_grav.data();
                    pt.armature = d_arm.data();
                    pt.damping = d_damp.data();
                    pt.friction = d_fric.data();

                    Workspace<double> ws(model);
                    JvpWorkspace<double> jvp_ws(model);
                    VjpWorkspace<double> vjp_ws(model);

                    // --- constrained_aba_jvp vs FD ---
                    std::vector<double> a(nv), lam(m), da(nv), dlam(m);
                    const auto res_jvp = constrained_aba_jvp(model, ws, jvp_ws, set, q.data(),
                        v.data(), tau.data(), dq.data(), dv.data(), dtau.data(), pt, settings,
                        a.data(), lam.data(), da.data(), dlam.data(), refs.data());
                    expect(res_jvp.converged, "constrained_aba_jvp converged");

                    const Model<double> mp = perturb_model(model, pt, eps);
                    const Model<double> mm = perturb_model(model, pt, -eps);
                    std::vector<double> qp(nq), qm(nq), vp(nv), vm(nv), taup(nv), taum(nv);
                    integrate(model, q.data(), dq.data(), eps, qp.data());
                    integrate(model, q.data(), dq.data(), -eps, qm.data());
                    for (int k = 0; k < nv; ++k) {
                        vp[k] = v[k] + eps * dv[k];
                        vm[k] = v[k] - eps * dv[k];
                        taup[k] = tau[k] + eps * dtau[k];
                        taum[k] = tau[k] - eps * dtau[k];
                    }
                    ContactSet<double> set_p(mp, specs), set_m(mm, specs);
                    Workspace<double> wsp(mp), wsm(mm);
                    std::vector<double> ap(nv), am(nv), lamp(m), lamm(m);
                    constrained_aba(mp, wsp, set_p, qp.data(), vp.data(), taup.data(), settings,
                        ap.data(), lamp.data(), refs.data());
                    constrained_aba(mm, wsm, set_m, qm.data(), vm.data(), taum.data(), settings,
                        am.data(), lamm.data(), refs.data());
                    const double fd_tol = redundant ? 2e-4 : 1e-4;
                    for (int k = 0; k < nv; ++k) {
                        expect_near(
                            da[k], (ap[k] - am[k]) / (2.0 * eps), fd_tol, "constrained_aba da FD");
                    }
                    for (int c = 0; c < m; ++c) {
                        expect_near(dlam[c], (lamp[c] - lamm[c]) / (2.0 * eps), fd_tol,
                            "constrained_aba dlambda FD");
                    }

                    // --- constrained_aba_vjp adjoint pairing ---
                    std::vector<double> a_v(nv), lam_v(m), q_bar(nv), v_bar(nv), tau_bar(nv);
                    std::vector<double> m_bar(nb), c_bar(nb * 3), ic_bar(nb * 6), pi_bar(nb * 10),
                        pl_bar(nb * 6), tr_bar(nb * 3), g_bar(3), arm_bar(nv), damp_bar(nv),
                        fric_bar(nv);
                    ParameterCotangents<double> pc;
                    pc.mass = m_bar.data();
                    pc.com = c_bar.data();
                    pc.inertia_com = ic_bar.data();
                    pc.inertial_params = pi_bar.data();
                    pc.placements = pl_bar.data();
                    pc.translations = tr_bar.data();
                    pc.gravity = g_bar.data();
                    pc.armature = arm_bar.data();
                    pc.damping = damp_bar.data();
                    pc.friction = fric_bar.data();
                    constrained_aba_vjp(model, ws, vjp_ws, set, q.data(), v.data(), tau.data(),
                        a_bar.data(), lam_bar.data(), settings, a_v.data(), lam_v.data(),
                        q_bar.data(), v_bar.data(), tau_bar.data(), pc, refs.data());
                    const double lhs = dot_vec(a_bar, da) + dot_vec(lam_bar, dlam);
                    double rhs = dot_vec(q_bar, dq) + dot_vec(v_bar, dv) + dot_vec(tau_bar, dtau)
                        + dot_vec(g_bar, d_grav) + dot_vec(arm_bar, d_arm)
                        + dot_vec(damp_bar, d_damp) + dot_vec(fric_bar, d_fric);
                    if (mode == 0) {
                        rhs += dot_vec(m_bar, d_mass) + dot_vec(c_bar, d_com)
                            + dot_vec(ic_bar, d_ic) + dot_vec(pl_bar, d_pl);
                    } else {
                        rhs += dot_vec(pi_bar, d_pi) + dot_vec(tr_bar, d_tr);
                    }
                    expect_near(lhs, rhs, redundant ? 1e-8 : 1e-10, "constrained_aba adjoint");

                    // --- impulse_dynamics_jvp vs FD ---
                    std::vector<double> v_plus(nv), imp(m), dv_plus(nv), dimp(m);
                    const auto res_imp = impulse_dynamics_jvp(model, ws, jvp_ws, set, q.data(),
                        v.data(), restitution, dq.data(), dv.data(), pt, settings, v_plus.data(),
                        imp.data(), dv_plus.data(), dimp.data());
                    expect(res_imp.converged, "impulse_dynamics_jvp converged");

                    std::vector<double> vpp(nv), vpm(nv), impp(m), impm(m);
                    impulse_dynamics(mp, wsp, set_p, qp.data(), vp.data(), restitution, settings,
                        vpp.data(), impp.data());
                    impulse_dynamics(mm, wsm, set_m, qm.data(), vm.data(), restitution, settings,
                        vpm.data(), impm.data());
                    for (int k = 0; k < nv; ++k) {
                        expect_near(dv_plus[k], (vpp[k] - vpm[k]) / (2.0 * eps), fd_tol,
                            "impulse_dynamics dv_plus FD");
                    }
                    for (int c = 0; c < m; ++c) {
                        expect_near(dimp[c], (impp[c] - impm[c]) / (2.0 * eps), fd_tol,
                            "impulse_dynamics dimpulse FD");
                    }

                    // --- impulse_dynamics_vjp adjoint pairing ---
                    // Fill gravity/damping/friction cotangents with garbage to verify they are
                    // zeroed and stay zero (impulses don't depend on gravity/damping/friction).
                    std::fill(g_bar.begin(), g_bar.end(), 123.0);
                    std::fill(damp_bar.begin(), damp_bar.end(), 123.0);
                    std::fill(fric_bar.begin(), fric_bar.end(), 123.0);
                    impulse_dynamics_vjp(model, ws, vjp_ws, set, q.data(), v.data(), restitution,
                        a_bar.data(), lam_bar.data(), settings, v_plus.data(), imp.data(),
                        q_bar.data(), v_bar.data(), pc);
                    for (double x : g_bar) {
                        expect_near(x, 0.0, 1e-15, "impulse gravity_bar == 0");
                    }
                    for (double x : damp_bar) {
                        expect_near(x, 0.0, 1e-15, "impulse damping_bar == 0");
                    }
                    for (double x : fric_bar) {
                        expect_near(x, 0.0, 1e-15, "impulse friction_bar == 0");
                    }
                    const double lhs_imp = dot_vec(a_bar, dv_plus) + dot_vec(lam_bar, dimp);
                    double rhs_imp
                        = dot_vec(q_bar, dq) + dot_vec(v_bar, dv) + dot_vec(arm_bar, d_arm);
                    if (mode == 0) {
                        rhs_imp += dot_vec(m_bar, d_mass) + dot_vec(c_bar, d_com)
                            + dot_vec(ic_bar, d_ic) + dot_vec(pl_bar, d_pl);
                    } else {
                        rhs_imp += dot_vec(pi_bar, d_pi) + dot_vec(tr_bar, d_tr);
                    }
                    expect_near(
                        lhs_imp, rhs_imp, redundant ? 1e-8 : 1e-10, "impulse_dynamics adjoint");
                }

                // --- Multi-tangent TangentGroup parity for constrained_aba & impulse_dynamics ---
                constexpr int K = 2;
                std::vector<double> dq_g(K * nv), dv_g(K * nv), dtau_g(K * nv), dm_g(K * nb),
                    dpl_g(K * nb * 6), dg_g(K * 3), darm_g(K * nv), ddamp_g(K * nv),
                    dfric_g(K * nv);
                for (double& x : dq_g)
                    x = u(rng);
                for (double& x : dv_g)
                    x = u(rng);
                for (double& x : dtau_g)
                    x = u(rng);
                for (double& x : dm_g)
                    x = 0.08 * u(rng);
                for (double& x : dpl_g)
                    x = 0.08 * u(rng);
                for (double& x : dg_g)
                    x = u(rng);
                for (double& x : darm_g)
                    x = 0.02 * u(rng);
                for (double& x : ddamp_g)
                    x = 0.04 * u(rng);
                for (double& x : dfric_g)
                    x = 0.03 * u(rng);

                ParameterTangents<double> pt_g;
                pt_g.mass = dm_g.data();
                pt_g.placements = dpl_g.data();
                pt_g.gravity = dg_g.data();
                pt_g.armature = darm_g.data();
                pt_g.damping = ddamp_g.data();
                pt_g.friction = dfric_g.data();

                Workspace<double> ws(model);
                JvpWorkspace<double> jvp_ws(model);
                TangentGroup<double> tg(K);
                tg.with_dq(dq_g.data())
                    .with_dv(dv_g.data())
                    .with_dtau(dtau_g.data())
                    .with_parameters(pt_g);
                std::vector<double> a_g(nv), lam_g(m), da_g(K * nv), dlam_g(K * m);
                constrained_aba_jvp(model, ws, jvp_ws, set, q.data(), v.data(), tau.data(), tg,
                    settings, a_g.data(), lam_g.data(), da_g.data(), dlam_g.data(), refs.data());
                std::vector<double> vp_g(nv), imp_g(m), dvp_g(K * nv), dimp_g(K * m);
                impulse_dynamics_jvp(model, ws, jvp_ws, set, q.data(), v.data(), restitution, tg,
                    settings, vp_g.data(), imp_g.data(), dvp_g.data(), dimp_g.data());

                for (int j = 0; j < K; ++j) {
                    const ParameterTangents<double> slice = pt_g.at(j, nb, nv);
                    std::vector<double> a_s(nv), lam_s(m), da_s(nv), dlam_s(m);
                    constrained_aba_jvp(model, ws, jvp_ws, set, q.data(), v.data(), tau.data(),
                        dq_g.data() + j * nv, dv_g.data() + j * nv, dtau_g.data() + j * nv, slice,
                        settings, a_s.data(), lam_s.data(), da_s.data(), dlam_s.data(),
                        refs.data());
                    std::vector<double> vp_s(nv), imp_s(m), dvp_s(nv), dimp_s(m);
                    impulse_dynamics_jvp(model, ws, jvp_ws, set, q.data(), v.data(), restitution,
                        dq_g.data() + j * nv, dv_g.data() + j * nv, slice, settings, vp_s.data(),
                        imp_s.data(), dvp_s.data(), dimp_s.data());
                    for (int k = 0; k < nv; ++k) {
                        expect_near(da_g[j * nv + k], da_s[k], 1e-10,
                            "constrained_aba TangentGroup da parity");
                        expect_near(dvp_g[j * nv + k], dvp_s[k], 1e-10,
                            "impulse_dynamics TangentGroup dv_plus parity");
                    }
                    for (int c = 0; c < m; ++c) {
                        expect_near(dlam_g[j * m + c], dlam_s[c], 1e-10,
                            "constrained_aba TangentGroup dlam parity");
                        expect_near(dimp_g[j * m + c], dimp_s[c], 1e-10,
                            "impulse_dynamics TangentGroup dimp parity");
                    }
                }
            }
        }

        void test_step_and_constrained_step_parameters(const Model<double>& base_model)
        {
            const Model<double> model = with_joint_dyn(base_model);
            const int nq = model.nq();
            const int nv = model.nv();
            const int nb = model.num_bodies();
            std::vector<Contact> c_specs
                = { { 0, ContactKind::Point, ReferenceFrame::LocalWorldAligned } };
            ContactSet<double> c_set(model, c_specs);
            const int mc = c_set.force_dimension();

            std::vector<Contact> app_specs
                = { { model.num_frames() - 1, ContactKind::Wrench, ReferenceFrame::World } };
            ContactSet<double> app_set(model, app_specs);
            const int ma = app_set.force_dimension();

            std::mt19937 rng(7777);
            std::uniform_real_distribution<double> u(-0.5, 0.5);
            std::vector<double> q(nq), v(nv), tau(nv), dq(nv), dv(nv), dtau(nv);
            std::vector<double> qn_bar(nv), vn_bar(nv), lam_bar(mc);
            std::vector<double> app_f(ma), app_df(ma), app_fbar(ma);
            random_configuration(model, rng, q.data());
            for (int k = 0; k < nv; ++k) {
                v[k] = u(rng);
                tau[k] = u(rng);
                dq[k] = u(rng);
                dv[k] = u(rng);
                dtau[k] = u(rng);
                qn_bar[k] = u(rng);
                vn_bar[k] = u(rng);
            }
            for (int c = 0; c < mc; ++c) {
                lam_bar[c] = u(rng);
            }
            for (int c = 0; c < ma; ++c) {
                app_f[c] = u(rng);
                app_df[c] = u(rng);
            }
            std::vector<double> refs = make_contact_references(model, c_set, q.data());

            std::vector<double> d_mass(nb), d_com(nb * 3), d_ic(nb * 6), d_pl(nb * 6), d_grav(3),
                d_arm(nv), d_damp(nv), d_fric(nv);
            for (int b = 0; b < nb; ++b) {
                const bool has_mass = model.inertia()[b].mass > 0.0;
                d_mass[b] = has_mass ? 0.1 * u(rng) : 0.0;
                for (int k = 0; k < 3; ++k) {
                    d_com[b * 3 + k] = has_mass ? 0.04 * u(rng) : 0.0;
                }
                for (int k = 0; k < 6; ++k) {
                    d_ic[b * 6 + k] = has_mass ? 0.015 * u(rng) : 0.0;
                    d_pl[b * 6 + k] = 0.08 * u(rng);
                }
            }
            for (int k = 0; k < 3; ++k) {
                d_grav[k] = u(rng);
            }
            for (int k = 0; k < nv; ++k) {
                d_arm[k] = 0.02 * u(rng);
                d_damp[k] = 0.04 * u(rng);
                d_fric[k] = 0.03 * u(rng);
            }

            ParameterTangents<double> pt;
            pt.mass = d_mass.data();
            pt.com = d_com.data();
            pt.inertia_com = d_ic.data();
            pt.placements = d_pl.data();
            pt.gravity = d_grav.data();
            pt.armature = d_arm.data();
            pt.damping = d_damp.data();
            pt.friction = d_fric.data();

            const double dt = 0.025;
            const double eps = 1e-6;
            const Model<double> mp = perturb_model(model, pt, eps);
            const Model<double> mm = perturb_model(model, pt, -eps);
            std::vector<double> qp(nq), qm(nq), vp(nv), vm(nv), taup(nv), taum(nv);
            integrate(model, q.data(), dq.data(), eps, qp.data());
            integrate(model, q.data(), dq.data(), -eps, qm.data());
            for (int k = 0; k < nv; ++k) {
                vp[k] = v[k] + eps * dv[k];
                vm[k] = v[k] - eps * dv[k];
                taup[k] = tau[k] + eps * dtau[k];
                taum[k] = tau[k] - eps * dtau[k];
            }
            Workspace<double> ws(model), wsp(mp), wsm(mm);
            JvpWorkspace<double> jvp_ws(model);
            VjpWorkspace<double> vjp_ws(model);

            // --- step_jvp / step_vjp ---
            std::vector<double> qn(nq), vn(nv), dqn(nv), dvn(nv);
            step_jvp(model, ws, jvp_ws, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                dtau.data(), pt, dt, qn.data(), vn.data(), dqn.data(), dvn.data());
            std::vector<double> qnp(nq), vnp(nv), qnm(nq), vnm(nv), dq_fd(nv);
            step(mp, wsp, qp.data(), vp.data(), taup.data(), dt, qnp.data(), vnp.data());
            step(mm, wsm, qm.data(), vm.data(), taum.data(), dt, qnm.data(), vnm.data());
            difference(model, qnm.data(), qnp.data(), dq_fd.data());
            for (int k = 0; k < nv; ++k) {
                expect_near(dqn[k], dq_fd[k] / (2.0 * eps), 2e-5, "step_jvp dq_next FD");
                expect_near(dvn[k], (vnp[k] - vnm[k]) / (2.0 * eps), 2e-5, "step_jvp dv_next FD");
            }

            std::vector<double> q_bar(nv), v_bar(nv), tau_bar(nv);
            std::vector<double> m_bar(nb), c_bar(nb * 3), ic_bar(nb * 6), pl_bar(nb * 6), g_bar(3),
                arm_bar(nv), damp_bar(nv), fric_bar(nv);
            ParameterCotangents<double> pc;
            pc.mass = m_bar.data();
            pc.com = c_bar.data();
            pc.inertia_com = ic_bar.data();
            pc.placements = pl_bar.data();
            pc.gravity = g_bar.data();
            pc.armature = arm_bar.data();
            pc.damping = damp_bar.data();
            pc.friction = fric_bar.data();
            step_vjp(model, ws, vjp_ws, q.data(), v.data(), tau.data(), dt, vn.data(),
                qn_bar.data(), vn_bar.data(), q_bar.data(), v_bar.data(), tau_bar.data(), pc);
            const double lhs_step = dot_vec(qn_bar, dqn) + dot_vec(vn_bar, dvn);
            const double rhs_step = dot_vec(q_bar, dq) + dot_vec(v_bar, dv) + dot_vec(tau_bar, dtau)
                + dot_vec(m_bar, d_mass) + dot_vec(c_bar, d_com) + dot_vec(ic_bar, d_ic)
                + dot_vec(pl_bar, d_pl) + dot_vec(g_bar, d_grav) + dot_vec(arm_bar, d_arm)
                + dot_vec(damp_bar, d_damp) + dot_vec(fric_bar, d_fric);
            expect_near(lhs_step, rhs_step, 1e-11, "step JVP/VJP param adjoint");

            // --- constrained_step_jvp / constrained_step_vjp (with applied contacts!) ---
            ContactForces<double> applied { &app_set, app_f.data(), app_df.data(),
                app_fbar.data() };
            ContactSet<double> c_set_p(mp, c_specs), c_set_m(mm, c_specs);
            ContactSet<double> app_set_p(mp, app_specs), app_set_m(mm, app_specs);
            std::vector<double> app_fp(ma), app_fm(ma);
            for (int c = 0; c < ma; ++c) {
                app_fp[c] = app_f[c] + eps * app_df[c];
                app_fm[c] = app_f[c] - eps * app_df[c];
            }
            ContactForces<double> applied_p { &app_set_p, app_fp.data() };
            ContactForces<double> applied_m { &app_set_m, app_fm.data() };

            for (ConstraintSolver solver :
                { ConstraintSolver::Direct, ConstraintSolver::Recursive }) {
                ConstraintSettings<double> settings;
                settings.solver = solver;
                settings.Kp = 3.0;
                settings.Kd = 1.5;
                settings.tolerance = 1e-13;

                std::vector<double> lam(mc), dlam(mc);
                constrained_step_jvp(model, ws, jvp_ws, c_set, q.data(), v.data(), tau.data(),
                    dq.data(), dv.data(), dtau.data(), pt, dt, settings, qn.data(), vn.data(),
                    lam.data(), dqn.data(), dvn.data(), dlam.data(), refs.data(), &applied);

                std::vector<double> lamp(mc), lamm(mc);
                constrained_step(mp, wsp, c_set_p, qp.data(), vp.data(), taup.data(), dt, settings,
                    qnp.data(), vnp.data(), lamp.data(), refs.data(), &applied_p);
                constrained_step(mm, wsm, c_set_m, qm.data(), vm.data(), taum.data(), dt, settings,
                    qnm.data(), vnm.data(), lamm.data(), refs.data(), &applied_m);
                difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int k = 0; k < nv; ++k) {
                    const double dq_fd_k = dq_fd[k] / (2.0 * eps);
                    expect_near(dqn[k], dq_fd_k, 2e-5 * std::max(1.0, std::abs(dq_fd_k)),
                        "constrained_step_jvp dq_next FD");
                    const double dv_fd_k = (vnp[k] - vnm[k]) / (2.0 * eps);
                    expect_near(dvn[k], dv_fd_k, 2e-5 * std::max(1.0, std::abs(dv_fd_k)),
                        "constrained_step_jvp dv_next FD");
                }
                for (int c = 0; c < mc; ++c) {
                    const double dlam_fd_c = (lamp[c] - lamm[c]) / (2.0 * eps);
                    expect_near(dlam[c], dlam_fd_c, 5e-5 * std::max(1.0, std::abs(dlam_fd_c)),
                        "constrained_step_jvp dlambda FD");
                }

                std::vector<double> lam_v(mc);
                constrained_step_vjp(model, ws, vjp_ws, c_set, q.data(), v.data(), tau.data(), dt,
                    vn.data(), qn_bar.data(), vn_bar.data(), lam_bar.data(), settings, lam_v.data(),
                    q_bar.data(), v_bar.data(), tau_bar.data(), pc, refs.data(), &applied);
                const double lhs_cs
                    = dot_vec(qn_bar, dqn) + dot_vec(vn_bar, dvn) + dot_vec(lam_bar, dlam);
                const double rhs_cs = dot_vec(q_bar, dq) + dot_vec(v_bar, dv)
                    + dot_vec(tau_bar, dtau) + dot_vec(m_bar, d_mass) + dot_vec(c_bar, d_com)
                    + dot_vec(ic_bar, d_ic) + dot_vec(pl_bar, d_pl) + dot_vec(g_bar, d_grav)
                    + dot_vec(arm_bar, d_arm) + dot_vec(damp_bar, d_damp)
                    + dot_vec(fric_bar, d_fric) + dot_vec(app_fbar, app_df);
                expect_near(lhs_cs, rhs_cs, 1e-10, "constrained_step JVP/VJP param adjoint");

                // TangentGroup parity for step & constrained_step (K=1 matching single-tangent).
                TangentGroup<double> tg(1);
                tg.with_dq(dq.data()).with_dv(dv.data()).with_dtau(dtau.data()).with_parameters(pt);
                std::vector<double> qn_g(nq), vn_g(nv), lam_g(mc), dqn_g(nv), dvn_g(nv), dlam_g(mc);
                constrained_step_jvp(model, ws, jvp_ws, c_set, q.data(), v.data(), tau.data(), tg,
                    dt, settings, qn_g.data(), vn_g.data(), lam_g.data(), dqn_g.data(),
                    dvn_g.data(), dlam_g.data(), refs.data(), &applied);
                for (int k = 0; k < nv; ++k) {
                    expect_near(dqn_g[k], dqn[k], 1e-11, "constrained_step TangentGroup dq_next");
                    expect_near(dvn_g[k], dvn[k], 1e-11, "constrained_step TangentGroup dv_next");
                }
                for (int c = 0; c < mc; ++c) {
                    expect_near(dlam_g[c], dlam[c], 1e-11, "constrained_step TangentGroup dlam");
                }
            }
        }

        void test_dense_regressors(const Model<double>& base_model, bool with_ext)
        {
            // Also perturb root placement Xtree[0] to stress root-body placement Jacobian columns.
            std::vector<SE3<double>> pls = base_model.placements();
            if (!pls.empty()) {
                pls[0] = SE3<double> { SO3<double>::exp({ 0.07, -0.05, 0.09 }),
                    { 0.12, -0.08, 0.04 } };
            }
            const Model<double> model_no_jd = base_model.with_placements(pls);
            const Model<double> model = with_joint_dyn(model_no_jd);
            const int nq = model.nq();
            const int nv = model.nv();
            const int nb = model.num_bodies();

            std::mt19937 rng(2026);
            std::uniform_real_distribution<double> u(-0.7, 0.7);
            std::vector<double> q(nq), v(nv), a(nv);
            random_configuration(model, rng, q.data());
            for (int k = 0; k < nv; ++k) {
                v[k] = u(rng);
                a[k] = u(rng);
            }
            std::vector<SpatialForce<double>> ext(nb);
            if (with_ext) {
                for (int b = 0; b < nb; ++b) {
                    ext[b] = { { u(rng), u(rng), u(rng) }, { u(rng), u(rng), u(rng) } };
                }
            }
            const SpatialForce<double>* ext_ptr = with_ext ? ext.data() : nullptr;

            Workspace<double> ws(model);
            DerivativeWorkspace<double> dws(model);
            JvpWorkspace<double> jvp_ws(model);

            // Dirty initial buffers to verify full overwrite / zeroing.
            std::vector<double> Y(static_cast<std::size_t>(nv) * nb * 10, 777.0);
            std::vector<double> d_pl(static_cast<std::size_t>(nv) * nb * 6, -555.0);
            std::vector<double> d_grav(static_cast<std::size_t>(nv) * 3, 333.0);
            std::vector<double> d_arm(nv, 111.0), d_damp(nv, 222.0), d_fric(nv, 444.0);

            ParameterRegressorOutputs<double> outs;
            outs.inertial_params = Y.data();
            outs.placements = d_pl.data();
            outs.gravity = d_grav.data();
            outs.armature = d_arm.data();
            outs.damping = d_damp.data();
            outs.friction = d_fric.data();
            joint_torque_regressor(model, ws, dws, q.data(), v.data(), a.data(), outs, ext_ptr);

            // Simple 6-arg overload matches multi-output Y identically (also dirty buffer).
            std::vector<double> Y_simple(static_cast<std::size_t>(nv) * nb * 10, -999.0);
            joint_torque_regressor(model, ws, q.data(), v.data(), a.data(), Y_simple.data());
            for (std::size_t idx = 0; idx < Y.size(); ++idx) {
                expect_near(Y_simple[idx], Y[idx], 1e-14, "simple vs multi-output Y");
            }

            // Fundamental identity: Y * pi == rnea(model_no_jd, no external forces).
            std::vector<double> pi(static_cast<std::size_t>(nb) * 10, 0.0);
            for (int b = 0; b < nb; ++b) {
                inertial_parameters_from_spatial(model.inertia()[b], pi.data() + b * 10);
            }
            Workspace<double> ws_no_jd(model_no_jd);
            std::vector<double> tau_no_jd(nv);
            rnea(model_no_jd, ws_no_jd, q.data(), v.data(), a.data(), tau_no_jd.data());
            for (int r = 0; r < nv; ++r) {
                double sum = 0.0;
                for (int c = 0; c < nb * 10; ++c) {
                    sum += Y[static_cast<std::size_t>(r) * nb * 10 + c] * pi[c];
                }
                expect_near(sum, tau_no_jd[r], 1e-11, "Y * pi == tau");
            }

            // Column-by-column parity against rnea_jvp for Y, placements, gravity, joint dynamics.
            std::vector<double> tau_tmp(nv), dtau_tmp(nv);
            const double* no_in = nullptr;
            const SpatialForce<double>* no_dext = nullptr;

            // 1. Inertial columns (10 * nb)
            std::vector<double> e_pi(static_cast<std::size_t>(nb) * 10, 0.0);
            for (int c = 0; c < nb * 10; ++c) {
                e_pi[c] = 1.0;
                ParameterTangents<double> pt;
                pt.inertial_params = e_pi.data();
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in, pt,
                    tau_tmp.data(), dtau_tmp.data(), ext_ptr, no_dext);
                for (int r = 0; r < nv; ++r) {
                    expect_near(Y[static_cast<std::size_t>(r) * nb * 10 + c], dtau_tmp[r], 1e-11,
                        "Y col vs rnea_jvp");
                }
                e_pi[c] = 0.0;
            }

            // 2. Placement columns (6 * nb)
            std::vector<double> e_pl(static_cast<std::size_t>(nb) * 6, 0.0);
            for (int c = 0; c < nb * 6; ++c) {
                e_pl[c] = 1.0;
                ParameterTangents<double> pt;
                pt.placements = e_pl.data();
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in, pt,
                    tau_tmp.data(), dtau_tmp.data(), ext_ptr, no_dext);
                for (int r = 0; r < nv; ++r) {
                    expect_near(d_pl[static_cast<std::size_t>(r) * nb * 6 + c], dtau_tmp[r], 1e-11,
                        "d_tau_d_placement col vs rnea_jvp");
                }
                e_pl[c] = 0.0;
            }

            // 3. Gravity columns (3) + standalone rnea_gravity_jacobian
            std::vector<double> d_grav_standalone(static_cast<std::size_t>(nv) * 3, -888.0);
            rnea_gravity_jacobian(model, ws, q.data(), d_grav_standalone.data());
            for (int c = 0; c < 3; ++c) {
                double e_g[3] { 0.0, 0.0, 0.0 };
                e_g[c] = 1.0;
                ParameterTangents<double> pt;
                pt.gravity = e_g;
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in, pt,
                    tau_tmp.data(), dtau_tmp.data(), ext_ptr, no_dext);
                for (int r = 0; r < nv; ++r) {
                    expect_near(d_grav[static_cast<std::size_t>(r) * 3 + c], dtau_tmp[r], 1e-11,
                        "d_tau_d_gravity col vs rnea_jvp");
                    expect_near(d_grav_standalone[static_cast<std::size_t>(r) * 3 + c],
                        d_grav[static_cast<std::size_t>(r) * 3 + c], 1e-14,
                        "standalone rnea_gravity_jacobian");
                }
            }

            // 4. Joint dynamics diagonals + standalone rnea_joint_dynamics_jacobian
            std::vector<double> d_arm2(nv, -1.0), d_damp2(nv, -1.0), d_fric2(nv, -1.0);
            rnea_joint_dynamics_jacobian(
                model, v.data(), a.data(), d_arm2.data(), d_damp2.data(), d_fric2.data());
            std::vector<double> ones(nv, 1.0);
            {
                ParameterTangents<double> pt;
                pt.armature = ones.data();
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in, pt,
                    tau_tmp.data(), dtau_tmp.data());
                for (int r = 0; r < nv; ++r) {
                    expect_near(d_arm[r], dtau_tmp[r], 1e-14, "d_tau_d_armature");
                    expect_near(d_arm2[r], d_arm[r], 1e-15, "standalone armature");
                }
            }
            {
                ParameterTangents<double> pt;
                pt.damping = ones.data();
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in, pt,
                    tau_tmp.data(), dtau_tmp.data());
                for (int r = 0; r < nv; ++r) {
                    expect_near(d_damp[r], dtau_tmp[r], 1e-14, "d_tau_d_damping");
                    expect_near(d_damp2[r], d_damp[r], 1e-15, "standalone damping");
                }
            }
            {
                ParameterTangents<double> pt;
                pt.friction = ones.data();
                rnea_jvp(model, ws, jvp_ws, q.data(), v.data(), a.data(), no_in, no_in, no_in, pt,
                    tau_tmp.data(), dtau_tmp.data());
                for (int r = 0; r < nv; ++r) {
                    expect_near(d_fric[r], dtau_tmp[r], 1e-14, "d_tau_d_friction");
                    expect_near(d_fric2[r], d_fric[r], 1e-15, "standalone friction");
                }
            }

            // Validation: requesting placements without DerivativeWorkspace throws.
            expect_throws_as<std::invalid_argument>(
                [&] {
                    joint_torque_regressor(model, ws, q.data(), v.data(), a.data(), outs, ext_ptr);
                },
                "placements without DerivativeWorkspace");
        }

    } // namespace

    TestCases cases()
    {
        return {
            { "local_helpers", [] { test_local_helpers(); } },
            { "rnea_aba_branching_tree",
                [] { test_rnea_and_aba_parameters(models::branching_tree<double>(), false); } },
            { "rnea_aba_floating_chain_contacts",
                [] {
                    test_rnea_and_aba_parameters(
                        models::hinge_ball_free_chain_with_frames<double>(), true);
                } },
            { "rnea_aba_mimic_fixed",
                [] {
                    test_rnea_and_aba_parameters(make_mimic_floating_model<double>(false), true);
                } },
            { "rnea_aba_mimic_floating",
                [] {
                    test_rnea_and_aba_parameters(make_mimic_floating_model<double>(true), true);
                } },
            { "constrained_impulse_floating_chain",
                [] {
                    const auto m = models::hinge_ball_free_chain_with_frames<double>();
                    // Frame 0 ("tool") is on body 3 after revolute + spherical + free joints.
                    test_constrained_and_impulse_parameters(
                        m, { { 0, ContactKind::Wrench, ReferenceFrame::World } }, false);
                } },
            { "constrained_impulse_mimic_floating",
                [] {
                    const auto m = make_mimic_floating_model<double>(true);
                    test_constrained_and_impulse_parameters(m,
                        { { 0, ContactKind::Point, ReferenceFrame::World },
                            { 1, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
                        false);
                } },
            { "constrained_impulse_redundant_contacts",
                [] {
                    const auto m = make_mimic_floating_model<double>(true);
                    // Two co-located point contacts on tip1 (World + LocalWorldAligned) plus tip2:
                    // compatible and rank-deficient (rank 6 < m = 9) with turning frames.
                    test_constrained_and_impulse_parameters(m,
                        { { 0, ContactKind::Point, ReferenceFrame::World },
                            { 0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                            { 1, ContactKind::Point, ReferenceFrame::Local } },
                        true);
                } },
            { "step_and_constrained_step_floating_mimic",
                [] {
                    test_step_and_constrained_step_parameters(
                        make_mimic_floating_model<double>(true));
                } },
            { "dense_regressors_branching_tree",
                [] { test_dense_regressors(models::branching_tree<double>(), false); } },
            { "dense_regressors_floating_chain_ext",
                [] {
                    test_dense_regressors(
                        models::hinge_ball_free_chain_with_frames<double>(), true);
                } },
            { "dense_regressors_mimic_fixed",
                [] { test_dense_regressors(make_mimic_floating_model<double>(false), true); } },
            { "dense_regressors_mimic_floating",
                [] { test_dense_regressors(make_mimic_floating_model<double>(true), true); } },
            { "nominal_zero_and_validation",
                [] { test_nominal_zero_armature_damping_and_validation(); } },
            { "log_cholesky_parameterization", [] { test_log_cholesky_parameterization(); } },
        };
    }

} // namespace articulus_test::parameter_derivatives
