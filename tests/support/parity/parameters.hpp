#pragma once

// Shared per-robot parameter setups, invalid-upload verifiers, and scalar oracles for batched
// parameter, placement, parameter-derivative, and regressor parity tests (SIMD and CUDA).

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/parameter_regressor.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../assertions.hpp"
#include "../per_robot_parameters.hpp"

namespace articulus_test::parity
{

    template <class T> struct PartialInertiasCase
    {
        per_robot::Parameters<T> parameters;
        per_robot::Inputs<T> in;
        std::vector<int> robots;
        std::vector<articulus::SpatialInertia<T>> some_inertias;
        std::vector<articulus::Vec3<T>> some_gravity;
        std::vector<articulus::Model<T>> expected_models;
        std::vector<articulus::Model<T>> nominal_models;

        PartialInertiasCase(
            const articulus::Model<T>& model, int batch_size, std::vector<int> subset) :
            parameters(per_robot::make_parameters(model, batch_size)),
            in(model, batch_size),
            robots(std::move(subset)),
            expected_models(static_cast<std::size_t>(batch_size), model),
            nominal_models(static_cast<std::size_t>(batch_size), model)
        {
            const int bodies = model.num_bodies();
            some_inertias.resize(static_cast<std::size_t>(bodies) * robots.size());
            some_gravity.reserve(robots.size());
            for (std::size_t i = 0; i < robots.size(); ++i) {
                const std::size_t r = static_cast<std::size_t>(robots[i]);
                for (int body = 0; body < bodies; ++body) {
                    some_inertias[i * bodies + body] = parameters.inertias[r * bodies + body];
                }
                some_gravity.push_back(parameters.gravity[r]);
                expected_models[r] = parameters.models[r];
            }
        }
    };

    template <class T> struct PartialJointDynamicsCase
    {
        articulus::Model<T> shared;
        per_robot::Inputs<T> in;
        std::vector<int> robots;
        std::vector<T> armature, damping, friction, velocity;
        std::vector<articulus::Model<T>> expected_models;
        std::vector<articulus::Model<T>> nominal_models;
        std::vector<articulus::Model<T>> only_damping_models;

        PartialJointDynamicsCase(
            const articulus::Model<T>& model, int batch_size, std::vector<int> subset) :
            shared(per_robot::with_robot_joint_dynamics(model, 1)),
            in(model, batch_size),
            robots(std::move(subset)),
            expected_models(static_cast<std::size_t>(batch_size), shared),
            nominal_models(static_cast<std::size_t>(batch_size), shared),
            only_damping_models(static_cast<std::size_t>(batch_size), shared)
        {
            const int nv = model.nv();
            for (std::size_t idx = 0; idx < robots.size(); ++idx) {
                const int robot = robots[idx];
                std::vector<T> own_damping(static_cast<std::size_t>(nv));
                for (int i = 0; i < nv; ++i) {
                    armature.push_back(per_robot::varied_armature<T>(i, robot + 10));
                    const T d = per_robot::varied_damping<T>(i, robot + 10);
                    damping.push_back(d);
                    own_damping[static_cast<std::size_t>(i)] = d;
                    friction.push_back(per_robot::varied_friction<T>(i, robot + 10));
                    velocity.push_back(per_robot::varied_friction_velocity<T>(i, robot + 10));
                }
                expected_models[static_cast<std::size_t>(robot)]
                    = per_robot::with_robot_joint_dynamics(model, robot + 10);
                only_damping_models[static_cast<std::size_t>(robot)]
                    = shared.with_damping(own_damping);
            }
        }
    };

    template <class T> struct PartialPlacementsCase
    {
        per_robot::PlacementParameters<T> parameters;
        per_robot::Inputs<T> in;
        std::vector<int> robots;
        int target_robot { 0 };
        std::vector<articulus::SE3<T>> some_placements;
        std::vector<articulus::Model<T>> expected_models;
        std::vector<articulus::Vec3<T>> shifted_translations;
        std::vector<articulus::Model<T>> after_translations_models;
        std::vector<articulus::Model<T>> nominal_models;

        PartialPlacementsCase(const articulus::Model<T>& model, int batch_size,
            std::vector<int> subset, int translation_robot) :
            parameters(per_robot::make_placement_parameters(model, batch_size, true)),
            in(model, batch_size),
            robots(std::move(subset)),
            target_robot(translation_robot),
            expected_models(static_cast<std::size_t>(batch_size), model),
            nominal_models(static_cast<std::size_t>(batch_size), model)
        {
            const int bodies = model.num_bodies();
            for (const int robot : robots) {
                std::vector<articulus::SE3<T>> own(static_cast<std::size_t>(bodies));
                for (int body = 0; body < bodies; ++body) {
                    const articulus::SE3<T>& p
                        = parameters.placements[static_cast<std::size_t>(robot) * bodies + body];
                    own[static_cast<std::size_t>(body)] = p;
                    some_placements.push_back(p);
                }
                expected_models[static_cast<std::size_t>(robot)] = model.with_placements(own);
            }
            after_translations_models = expected_models;
            shifted_translations.resize(static_cast<std::size_t>(bodies));
            std::vector<articulus::SE3<T>> updated_pose
                = expected_models[static_cast<std::size_t>(target_robot)].placements();
            for (int body = 0; body < bodies; ++body) {
                const auto b = static_cast<std::size_t>(body);
                shifted_translations[b] = updated_pose[b].translation
                    + articulus::Vec3<T> { T(0.05) * T(body), T(-0.02), T(0.03) };
                updated_pose[b].translation = shifted_translations[b];
            }
            after_translations_models[static_cast<std::size_t>(target_robot)]
                = model.with_placements(updated_pose);
        }
    };

    template <class T, class Target>
    void verify_invalid_joint_dynamics(Target& target, const articulus::Model<T>& model, int batch)
    {
        const std::size_t count = static_cast<std::size_t>(model.nv()) * batch;
        std::vector<T> good(count, T(0.1));
        std::vector<T> negative = good;
        negative[1] = T(-1);
        std::vector<T> zero = good;
        zero[1] = T(0);
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_armature(std::vector<T>(1)); }, "wrong count");
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_damping(negative); }, "negative damping");
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_friction(good, zero); }, "zero scale");
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_armature({ 0, 0 }, std::vector<T>(count * 2 / batch)); },
            "repeated robot");
        expect(target.parameter_override_bytes() == 0, "a rejected upload holds no memory");
    }

    template <class T, class Target>
    void verify_invalid_uploads(Target& target, const articulus::Model<T>& model, int batch)
    {
        std::vector<articulus::SpatialInertia<T>> inertias(
            static_cast<std::size_t>(model.num_bodies()) * batch, model.inertia()[1]);
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_inertias(std::vector<articulus::SpatialInertia<T>>(1)); },
            "wrong inertia count");
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_gravity(std::vector<articulus::Vec3<T>>(1)); },
            "wrong gravity count");
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_gravity({ batch }, { articulus::Vec3<T> { } }); },
            "robot out of range");
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_gravity({ 1, 1 }, std::vector<articulus::Vec3<T>>(2)); },
            "repeated robot");
        expect_throws_as<std::invalid_argument>(
            [&] {
                target.upload_gravity(
                    std::vector<articulus::Vec3<T>>(static_cast<std::size_t>(batch),
                        articulus::Vec3<T> { T(0), std::numeric_limits<T>::quiet_NaN(), T(0) }));
            },
            "non-finite gravity");
        inertias[2].mass = T(-1);
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_inertias(inertias); }, "negative mass");
        inertias[2].mass = std::numeric_limits<T>::infinity();
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_inertias(inertias); }, "non-finite mass");
        expect(target.parameter_override_bytes() == 0, "a rejected upload holds no memory");
    }

    template <class T, class Target>
    void verify_invalid_placements(Target& target, const articulus::Model<T>& model, int batch)
    {
        const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_placements(std::vector<articulus::SE3<T>>(1)); },
            "wrong placement count");
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_translations(std::vector<articulus::Vec3<T>>(1)); },
            "wrong translation count");
        std::vector<articulus::SE3<T>> placements(bodies * batch);
        for (int r = 0; r < batch; ++r) {
            for (std::size_t b = 0; b < bodies; ++b) {
                placements[static_cast<std::size_t>(r) * bodies + b]
                    = model.placement(static_cast<int>(b));
            }
        }
        placements[1].rotation = articulus::SO3<T>(articulus::Mat3<T>::identity() * T(2));
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_placements(placements); }, "non-orthonormal placement");
        placements[1] = model.placement(1);
        placements[1].translation.x = std::numeric_limits<T>::quiet_NaN();
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_placements(placements); }, "non-finite placement");
        std::vector<articulus::Vec3<T>> translations(bodies * batch);
        translations[1].z = std::numeric_limits<T>::infinity();
        expect_throws_as<std::invalid_argument>(
            [&] { target.upload_translations(translations); }, "non-finite translation");
        expect(target.parameter_override_bytes() == 0, "a rejected upload holds no memory");
    }

    template <class T, class GetPose>
    void verify_placement_fk_and_body_jacobian(const std::vector<articulus::Model<T>>& models,
        const std::vector<T>& q_batch, int target_body, GetPose&& get_pose,
        const std::vector<T>& J_batch, T tol, const std::string& prefix)
    {
        const int batch = static_cast<int>(models.size());
        const int nq = models[0].nq();
        const int nv = models[0].nv();
        const int bodies = models[0].num_bodies();
        for (int robot = 0; robot < batch; ++robot) {
            const articulus::Model<T>& rm = models[static_cast<std::size_t>(robot)];
            articulus::Workspace<T> sw(rm);
            const T* q_r = q_batch.data() + static_cast<std::size_t>(robot) * nq;
            articulus::forward_kinematics(rm, sw, q_r);
            for (int body = 0; body < bodies; ++body) {
                const articulus::SE3<T> got = get_pose(body, robot);
                const articulus::SE3<T>& ref = sw.pose[static_cast<std::size_t>(body)];
                expect_vec_near(
                    got.translation, ref.translation, tol, prefix + " placement fk trans");
                for (int entry = 0; entry < 9; ++entry) {
                    expect_near(got.rotation.matrix().v[entry], ref.rotation.matrix().v[entry], tol,
                        prefix + " placement fk rot");
                }
            }
            std::vector<T> J_ref(static_cast<std::size_t>(6) * nv);
            articulus::body_jacobian(rm, sw, q_r, target_body, J_ref.data());
            for (int entry = 0; entry < 6 * nv; ++entry) {
                const T got = J_batch[static_cast<std::size_t>(robot) * 6 * nv + entry];
                expect_near(got, J_ref[static_cast<std::size_t>(entry)], tol,
                    prefix + " placement body jacobian");
            }
        }
    }

    template <class T>
    void verify_placement_constrained_aba(const std::vector<articulus::Model<T>>& models,
        const std::vector<articulus::Contact>& contact_specs, const articulus::BatchState<T>& state,
        const articulus::ConstraintSettings<T>& settings, const std::vector<T>& a_batch,
        const std::vector<T>& lam_batch, T tol, const std::string& prefix)
    {
        const int batch = static_cast<int>(models.size());
        const int nq = models[0].nq();
        const int nv = models[0].nv();
        for (int robot = 0; robot < batch; ++robot) {
            const articulus::Model<T>& rm = models[static_cast<std::size_t>(robot)];
            articulus::Workspace<T> sw(rm);
            const articulus::ContactSet<T> rc(rm, contact_specs);
            const int nc = rc.force_dimension();
            std::vector<T> a_ref(static_cast<std::size_t>(nv));
            std::vector<T> lam_ref(static_cast<std::size_t>(nc));
            const T* q_r = state.q.data() + static_cast<std::size_t>(robot) * nq;
            const T* v_r = state.v.data() + static_cast<std::size_t>(robot) * nv;
            const T* tau_r = state.tau.data() + static_cast<std::size_t>(robot) * nv;
            articulus::constrained_aba(
                rm, sw, rc, q_r, v_r, tau_r, settings, a_ref.data(), lam_ref.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(a_batch[static_cast<std::size_t>(robot) * nv + i],
                    a_ref[static_cast<std::size_t>(i)], tol,
                    prefix + " placement constrained_aba a");
            }
            for (int i = 0; i < nc; ++i) {
                expect_near(lam_batch[static_cast<std::size_t>(robot) * nc + i],
                    lam_ref[static_cast<std::size_t>(i)], tol,
                    prefix + " placement constrained_aba lam");
            }
        }
    }

    // Full per-robot overrides (inertias, placements, gravity, armature, damping, friction)
    // shared between SIMD and CUDA parameter-derivative and regressor parity tests.
    template <class T> struct FullPerRobotOverrides
    {
        std::vector<articulus::Model<T>> models;
        std::vector<articulus::SpatialInertia<T>> inertias;
        std::vector<articulus::SE3<T>> placements;
        std::vector<articulus::Vec3<T>> gravity;
        std::vector<T> armature, damping, friction, friction_velocity;

        FullPerRobotOverrides(
            const articulus::Model<T>& base_model, int batch, unsigned seed, double u_bound = 0.4)
        {
            const int nb = base_model.num_bodies();
            const int nv = base_model.nv();
            std::mt19937 rng(seed);
            std::uniform_real_distribution<double> u(-u_bound, u_bound);

            models.reserve(static_cast<std::size_t>(batch));
            inertias.resize(static_cast<std::size_t>(batch) * nb);
            placements.resize(static_cast<std::size_t>(batch) * nb);
            gravity.resize(static_cast<std::size_t>(batch));
            armature.resize(static_cast<std::size_t>(batch) * nv);
            damping.resize(static_cast<std::size_t>(batch) * nv);
            friction.resize(static_cast<std::size_t>(batch) * nv);
            friction_velocity.resize(static_cast<std::size_t>(batch) * nv);

            for (int r = 0; r < batch; ++r) {
                std::vector<articulus::SpatialInertia<T>> in_r = base_model.inertia();
                std::vector<articulus::SE3<T>> pl_r = base_model.placements();
                for (int b = 0; b < nb; ++b) {
                    if (in_r[b].mass > T(0)) {
                        const T m = in_r[b].mass * T(1.0 + 0.15 * u(rng));
                        const articulus::Vec3<T> c = in_r[b].center
                            + articulus::Vec3<T> { T(0.02 * u(rng)), T(0.02 * u(rng)),
                                  T(0.02 * u(rng)) };
                        articulus::Mat3<T> Ic = in_r[b].inertia_com;
                        const T s = T(1.0 + 0.1 * u(rng));
                        for (int k = 0; k < 9; ++k) {
                            Ic.v[k] *= s;
                        }
                        in_r[b] = articulus::SpatialInertia<T>::from_com(m, c, Ic);
                    }
                    if (b > 0) {
                        pl_r[b] = articulus::SE3<T> { pl_r[b].rotation
                                * articulus::SO3<T>::exp(
                                    { T(0.06 * u(rng)), T(0.06 * u(rng)), T(0.06 * u(rng)) }),
                            pl_r[b].translation
                                + articulus::Vec3<T> {
                                    T(0.03 * u(rng)), T(0.03 * u(rng)), T(0.03 * u(rng)) } };
                    }
                    inertias[static_cast<std::size_t>(r) * nb + b] = in_r[b];
                    placements[static_cast<std::size_t>(r) * nb + b] = pl_r[b];
                }
                gravity[static_cast<std::size_t>(r)]
                    = { T(0.3 * u(rng)), T(-0.2 * u(rng)), T(-9.81 + 0.4 * u(rng)) };
                std::vector<T> arm_r(static_cast<std::size_t>(nv)),
                    damp_r(static_cast<std::size_t>(nv)), fric_r(static_cast<std::size_t>(nv)),
                    fvel_r(static_cast<std::size_t>(nv));
                for (int k = 0; k < nv; ++k) {
                    arm_r[k] = T(0.04 + 0.02 * (r % 3) + 0.01 * k);
                    damp_r[k] = T(0.12 + 0.03 * (r % 4) + 0.01 * k);
                    fric_r[k] = T(0.08 + 0.02 * (r % 3));
                    fvel_r[k] = T(0.15 + 0.04 * (r % 2));
                    armature[static_cast<std::size_t>(r) * nv + k] = arm_r[k];
                    damping[static_cast<std::size_t>(r) * nv + k] = damp_r[k];
                    friction[static_cast<std::size_t>(r) * nv + k] = fric_r[k];
                    friction_velocity[static_cast<std::size_t>(r) * nv + k] = fvel_r[k];
                }
                models.push_back(base_model.with_inertias(in_r)
                        .with_placements(pl_r)
                        .with_gravity(gravity[static_cast<std::size_t>(r)])
                        .with_armature(arm_r)
                        .with_damping(damp_r)
                        .with_friction(fric_r, fvel_r));
            }
        }

        template <class Target> void upload_to(Target& target) const
        {
            target.upload_inertias(inertias);
            target.upload_placements(placements);
            target.upload_gravity(gravity);
            target.upload_armature(armature);
            target.upload_damping(damping);
            target.upload_friction(friction, friction_velocity);
        }
    };

    // Random state, single-tangent, cotangent, and TangentGroup(K) inputs for parameter-derivative
    // and regressor parity tests.
    template <class T> struct ParamDerivInputs
    {
        int batch { 0 };
        int K { 0 };
        int nb { 0 };
        int nq { 0 };
        int nv { 0 };
        articulus::BatchState<T> state;
        std::vector<T> dq, dv, da, dtau, tau_bar, a_bar, qn_bar, vn_bar;
        std::vector<T> dm, dc, dic, dpi, dpl, dtr, dg, darm, ddamp, dfric;
        std::vector<T> g_dq, g_dv, g_da, g_dtau;
        std::vector<T> g_dm, g_dc, g_dic, g_dpl, g_dtr, g_dg, g_darm, g_ddamp, g_dfric;

        ParamDerivInputs(
            const articulus::Model<T>& base_model, int batch_in, int K_in, unsigned seed) :
            batch(batch_in),
            K(K_in),
            nb(base_model.num_bodies()),
            nq(base_model.nq()),
            nv(base_model.nv()),
            state(base_model, batch_in)
        {
            std::mt19937 rng(seed);
            std::uniform_real_distribution<double> u(-0.5, 0.5);
            const auto fill = [&](std::vector<T>& buf, std::size_t n, double scale = 0.7) {
                buf.resize(n);
                for (T& x : buf) {
                    x = static_cast<T>(scale * u(rng));
                }
            };
            for (int r = 0; r < batch; ++r) {
                articulus::random_configuration(base_model, rng, state.q_of(r));
            }
            const std::size_t B = static_cast<std::size_t>(batch);
            const std::size_t BK = B * static_cast<std::size_t>(K);
            fill(state.v, B * nv);
            fill(state.a, B * nv);
            fill(state.tau, B * nv);
            fill(dq, B * nv);
            fill(dv, B * nv);
            fill(da, B * nv);
            fill(dtau, B * nv);
            fill(tau_bar, B * nv);
            fill(a_bar, B * nv);
            fill(qn_bar, B * nv);
            fill(vn_bar, B * nv);

            fill(dm, B * nb, 0.1);
            fill(dc, B * nb * 3, 0.05);
            fill(dic, B * nb * 6, 0.02);
            fill(dpi, B * nb * 10, 0.05);
            fill(dpl, B * nb * 6, 0.08);
            fill(dtr, B * nb * 3, 0.06);
            fill(dg, B * 3, 0.5);
            fill(darm, B * nv, 0.02);
            fill(ddamp, B * nv, 0.04);
            fill(dfric, B * nv, 0.03);

            fill(g_dq, BK * nv);
            fill(g_dv, BK * nv);
            fill(g_da, BK * nv);
            fill(g_dtau, BK * nv);
            fill(g_dm, BK * nb, 0.1);
            fill(g_dc, BK * nb * 3, 0.05);
            fill(g_dic, BK * nb * 6, 0.02);
            fill(g_dpl, BK * nb * 6, 0.08);
            fill(g_dtr, BK * nb * 3, 0.06);
            fill(g_dg, BK * 3, 0.5);
            fill(g_darm, BK * nv, 0.02);
            fill(g_ddamp, BK * nv, 0.04);
            fill(g_dfric, BK * nv, 0.03);
        }

        const T* q_of(int r) const { return state.q.data() + static_cast<std::size_t>(r) * nq; }
        const T* v_of(int r) const { return state.v.data() + static_cast<std::size_t>(r) * nv; }
        const T* a_of(int r) const { return state.a.data() + static_cast<std::size_t>(r) * nv; }
        const T* tau_of(int r) const { return state.tau.data() + static_cast<std::size_t>(r) * nv; }

        articulus::ParameterTangents<T> pt_physical(bool include_translations = false) const
        {
            articulus::ParameterTangents<T> p { };
            p.mass = dm.data();
            p.com = dc.data();
            p.inertia_com = dic.data();
            p.placements = dpl.data();
            if (include_translations) {
                p.translations = dtr.data();
            }
            p.gravity = dg.data();
            p.armature = darm.data();
            p.damping = ddamp.data();
            p.friction = dfric.data();
            return p;
        }

        articulus::ParameterTangents<T> pt_standard(
            bool include_placements = false, bool include_translations = true) const
        {
            articulus::ParameterTangents<T> p { };
            p.inertial_params = dpi.data();
            if (include_placements) {
                p.placements = dpl.data();
            }
            if (include_translations) {
                p.translations = dtr.data();
            }
            p.gravity = dg.data();
            p.armature = darm.data();
            p.damping = ddamp.data();
            p.friction = dfric.data();
            return p;
        }

        articulus::ParameterTangents<T> pt_constrained() const
        {
            articulus::ParameterTangents<T> p { };
            p.mass = dm.data();
            p.placements = dpl.data();
            p.gravity = dg.data();
            p.armature = darm.data();
            p.damping = ddamp.data();
            p.friction = dfric.data();
            return p;
        }

        articulus::TangentGroup<T> group_at(
            int r, bool use_da, bool use_dtau, bool full_physical = true) const
        {
            const std::size_t off = static_cast<std::size_t>(r) * K;
            articulus::TangentGroup<T> tg(K);
            tg.dq = g_dq.data() + off * nv;
            tg.dv = g_dv.data() + off * nv;
            if (use_da) {
                tg.da = g_da.data() + off * nv;
            }
            if (use_dtau) {
                tg.dtau = g_dtau.data() + off * nv;
            }
            tg.parameters.mass = g_dm.data() + off * nb;
            tg.parameters.placements = g_dpl.data() + off * nb * 6;
            tg.parameters.gravity = g_dg.data() + off * 3;
            tg.parameters.armature = g_darm.data() + off * nv;
            if (full_physical) {
                tg.parameters.com = g_dc.data() + off * nb * 3;
                tg.parameters.inertia_com = g_dic.data() + off * nb * 6;
                tg.parameters.translations = g_dtr.data() + off * nb * 3;
                tg.parameters.damping = g_ddamp.data() + off * nv;
                tg.parameters.friction = g_dfric.data() + off * nv;
            }
            return tg;
        }
    };

    template <class T> struct HostCotangents
    {
        std::vector<T> mass, com, ic, pi, pl, tr, grav, arm, damp, fric;

        HostCotangents() = default;

        HostCotangents(int batch, int nb, int nv, T init = T(0)) :
            mass(static_cast<std::size_t>(batch) * nb, init),
            com(static_cast<std::size_t>(batch) * nb * 3, init),
            ic(static_cast<std::size_t>(batch) * nb * 6, init),
            pi(static_cast<std::size_t>(batch) * nb * 10, init),
            pl(static_cast<std::size_t>(batch) * nb * 6, init),
            tr(static_cast<std::size_t>(batch) * nb * 3, init),
            grav(static_cast<std::size_t>(batch) * 3, init),
            arm(static_cast<std::size_t>(batch) * nv, init),
            damp(static_cast<std::size_t>(batch) * nv, init),
            fric(static_cast<std::size_t>(batch) * nv, init)
        { }

        void fill(T value)
        {
            for (auto* v : { &mass, &com, &ic, &pi, &pl, &tr, &grav, &arm, &damp, &fric }) {
                std::fill(v->begin(), v->end(), value);
            }
        }

        articulus::ParameterCotangents<T> view()
        {
            articulus::ParameterCotangents<T> c { };
            c.mass = mass.empty() ? nullptr : mass.data();
            c.com = com.empty() ? nullptr : com.data();
            c.inertia_com = ic.empty() ? nullptr : ic.data();
            c.inertial_params = pi.empty() ? nullptr : pi.data();
            c.placements = pl.empty() ? nullptr : pl.data();
            c.translations = tr.empty() ? nullptr : tr.data();
            c.gravity = grav.empty() ? nullptr : grav.data();
            c.armature = arm.empty() ? nullptr : arm.data();
            c.damping = damp.empty() ? nullptr : damp.data();
            c.friction = fric.empty() ? nullptr : fric.data();
            return c;
        }
    };

    template <class T>
    inline void verify_slice_near(const std::vector<T>& got, const std::vector<T>& ref,
        std::size_t offset, std::size_t count, T tol, const std::string& label,
        bool relative = false)
    {
        for (std::size_t i = 0; i < count; ++i) {
            const T bound = relative ? tol * (T(1) + std::abs(ref[i])) : tol;
            expect_near(got[offset + i], ref[i], bound, label);
        }
    }

    template <class T>
    inline void verify_cotangents_robot(const HostCotangents<T>& got, const HostCotangents<T>& ref,
        int robot, int nb, int nv, T tol, const std::string& label, bool relative = false)
    {
        const std::size_t r = static_cast<std::size_t>(robot);
        const auto check = [&](const std::vector<T>& g, const std::vector<T>& e, std::size_t dim,
                               const char* field) {
            if (!g.empty()) {
                verify_slice_near(g, e, r * dim, dim, tol, label + " " + field, relative);
            }
        };
        check(got.mass, ref.mass, static_cast<std::size_t>(nb), "mass");
        check(got.com, ref.com, static_cast<std::size_t>(nb) * 3, "com");
        check(got.ic, ref.ic, static_cast<std::size_t>(nb) * 6, "inertia_com");
        check(got.pi, ref.pi, static_cast<std::size_t>(nb) * 10, "inertial_params");
        check(got.pl, ref.pl, static_cast<std::size_t>(nb) * 6, "placements");
        check(got.tr, ref.tr, static_cast<std::size_t>(nb) * 3, "translations");
        check(got.grav, ref.grav, 3, "gravity");
        check(got.arm, ref.arm, static_cast<std::size_t>(nv), "armature");
        check(got.damp, ref.damp, static_cast<std::size_t>(nv), "damping");
        check(got.fric, ref.fric, static_cast<std::size_t>(nv), "friction");
    }

    template <class T>
    void verify_rnea_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const articulus::ParameterTangents<T>& pt_batch,
        const std::vector<T>& got_dtau, T tol, const std::string& label, bool relative = false)
    {
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            std::vector<T> stau(static_cast<std::size_t>(in.nv)),
                sdtau(static_cast<std::size_t>(in.nv));
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::rnea_jvp(models[r], ws, jvp, in.q_of(r), in.v_of(r), in.a_of(r),
                in.dq.data() + off, in.dv.data() + off, in.da.data() + off,
                pt_batch.at(r, in.nb, in.nv), stau.data(), sdtau.data());
            verify_slice_near(
                got_dtau, sdtau, off, static_cast<std::size_t>(in.nv), tol, label, relative);
        }
    }

    template <class T>
    void verify_aba_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const articulus::ParameterTangents<T>& pt_batch,
        const std::vector<T>& got_da, T tol, const std::string& label, bool relative = false)
    {
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            std::vector<T> sa(static_cast<std::size_t>(in.nv)),
                sda(static_cast<std::size_t>(in.nv));
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::aba_jvp(models[r], ws, jvp, in.q_of(r), in.v_of(r), in.tau_of(r),
                in.dq.data() + off, in.dv.data() + off, in.dtau.data() + off,
                pt_batch.at(r, in.nb, in.nv), sa.data(), sda.data());
            verify_slice_near(
                got_da, sda, off, static_cast<std::size_t>(in.nv), tol, label, relative);
        }
    }

    template <class T>
    void verify_rnea_tg_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, bool full_physical, const std::vector<T>& got_gdtau, T tol,
        const std::string& label, bool relative = false)
    {
        const std::size_t knv = static_cast<std::size_t>(in.K) * in.nv;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            std::vector<T> stau(static_cast<std::size_t>(in.nv)), sdtau(knv);
            articulus::rnea_jvp(models[r], ws, jvp, in.q_of(r), in.v_of(r), in.a_of(r),
                in.group_at(r, true, false, full_physical), stau.data(), sdtau.data());
            verify_slice_near(
                got_gdtau, sdtau, static_cast<std::size_t>(r) * knv, knv, tol, label, relative);
        }
    }

    template <class T>
    void verify_aba_tg_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, bool full_physical, const std::vector<T>& got_gda, T tol,
        const std::string& label, bool relative = false)
    {
        const std::size_t knv = static_cast<std::size_t>(in.K) * in.nv;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            std::vector<T> sa(static_cast<std::size_t>(in.nv)), sda(knv);
            articulus::aba_jvp(models[r], ws, jvp, in.q_of(r), in.v_of(r), in.tau_of(r),
                in.group_at(r, false, true, full_physical), sa.data(), sda.data());
            verify_slice_near(
                got_gda, sda, static_cast<std::size_t>(r) * knv, knv, tol, label, relative);
        }
    }

    template <class T>
    void verify_rnea_vjp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const HostCotangents<T>& got_cot, T tol,
        const std::string& label, bool relative = false)
    {
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::VjpWorkspace<T> vjp(models[r]);
            HostCotangents<T> ref(1, in.nb, in.nv);
            std::vector<T> stau(static_cast<std::size_t>(in.nv)),
                sqb(static_cast<std::size_t>(in.nv)), svb(static_cast<std::size_t>(in.nv)),
                sab(static_cast<std::size_t>(in.nv));
            auto pc = ref.view();
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::rnea_vjp(models[r], ws, vjp, in.q_of(r), in.v_of(r), in.a_of(r),
                in.tau_bar.data() + off, stau.data(), sqb.data(), svb.data(), sab.data(), pc);
            verify_cotangents_robot(got_cot, ref, r, in.nb, in.nv, tol, label, relative);
        }
    }

    template <class T>
    void verify_aba_vjp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const HostCotangents<T>& got_cot, T tol,
        const std::string& label, bool relative = false)
    {
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::VjpWorkspace<T> vjp(models[r]);
            HostCotangents<T> ref(1, in.nb, in.nv);
            std::vector<T> sa(static_cast<std::size_t>(in.nv)),
                stb(static_cast<std::size_t>(in.nv)), sqb(static_cast<std::size_t>(in.nv)),
                svb(static_cast<std::size_t>(in.nv));
            auto pc = ref.view();
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::aba_vjp(models[r], ws, vjp, in.q_of(r), in.v_of(r), in.tau_of(r),
                in.a_bar.data() + off, sa.data(), stb.data(), sqb.data(), svb.data(), pc);
            verify_cotangents_robot(got_cot, ref, r, in.nb, in.nv, tol, label, relative);
        }
    }

    template <class T>
    void verify_step_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const articulus::ParameterTangents<T>& pt_batch, T dt,
        const std::vector<T>& got_dqn, const std::vector<T>& got_dvn, T tol,
        const std::string& label, bool relative = false)
    {
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            std::vector<T> sqn(static_cast<std::size_t>(in.nq)),
                svn(static_cast<std::size_t>(in.nv)), sdqn(static_cast<std::size_t>(in.nv)),
                sdvn(static_cast<std::size_t>(in.nv));
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::step_jvp(models[r], ws, jvp, in.q_of(r), in.v_of(r), in.tau_of(r),
                in.dq.data() + off, in.dv.data() + off, in.dtau.data() + off,
                pt_batch.at(r, in.nb, in.nv), dt, sqn.data(), svn.data(), sdqn.data(), sdvn.data());
            verify_slice_near(
                got_dqn, sdqn, off, static_cast<std::size_t>(in.nv), tol, label + " dq", relative);
            verify_slice_near(
                got_dvn, sdvn, off, static_cast<std::size_t>(in.nv), tol, label + " dv", relative);
        }
    }

    template <class T>
    void verify_step_tg_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, bool full_physical, T dt, const std::vector<T>& got_gdqn,
        const std::vector<T>& got_gdvn, T tol, const std::string& label, bool relative = false)
    {
        const std::size_t knv = static_cast<std::size_t>(in.K) * in.nv;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            std::vector<T> sqn(static_cast<std::size_t>(in.nq)),
                svn(static_cast<std::size_t>(in.nv)), sdqn(knv), sdvn(knv);
            articulus::step_jvp(models[r], ws, jvp, in.q_of(r), in.v_of(r), in.tau_of(r),
                in.group_at(r, false, true, full_physical), dt, sqn.data(), svn.data(), sdqn.data(),
                sdvn.data());
            verify_slice_near(got_gdqn, sdqn, static_cast<std::size_t>(r) * knv, knv, tol,
                label + " dq", relative);
            verify_slice_near(got_gdvn, sdvn, static_cast<std::size_t>(r) * knv, knv, tol,
                label + " dv", relative);
        }
    }

    template <class T>
    void verify_step_vjp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, T dt, const std::vector<T>& vn,
        const HostCotangents<T>& got_cot, T tol, const std::string& label, bool relative = false)
    {
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::VjpWorkspace<T> vjp(models[r]);
            HostCotangents<T> ref(1, in.nb, in.nv);
            std::vector<T> sqb(static_cast<std::size_t>(in.nv)),
                svb(static_cast<std::size_t>(in.nv)), stb(static_cast<std::size_t>(in.nv));
            auto pc = ref.view();
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::step_vjp(models[r], ws, vjp, in.q_of(r), in.v_of(r), in.tau_of(r), dt,
                vn.data() + off, in.qn_bar.data() + off, in.vn_bar.data() + off, sqb.data(),
                svb.data(), stb.data(), pc);
            verify_cotangents_robot(got_cot, ref, r, in.nb, in.nv, tol, label, relative);
        }
    }

    template <class T>
    void verify_contact_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        const std::vector<T>& lam, const std::vector<T>& dlam,
        const articulus::ParameterTangents<T>& pt_batch, const std::vector<T>& got_dy, T tol,
        const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::ContactForces<T> cf { &sset, lam.data() + static_cast<std::size_t>(r) * m,
                dlam.data() + static_cast<std::size_t>(r) * m };
            articulus::TangentGroup<T> tg1(1);
            tg1.dq = in.dq.data() + off;
            tg1.parameters = pt_batch.at(r, in.nb, in.nv);
            std::vector<T> sy(static_cast<std::size_t>(in.nv)),
                sdy(static_cast<std::size_t>(in.nv));
            articulus::contact_jacobian_transpose_matvec_jvp(
                models[r], ws, cf, in.q_of(r), tg1, sy.data(), sdy.data());
            verify_slice_near(
                got_dy, sdy, off, static_cast<std::size_t>(in.nv), tol, label, relative);
        }
    }

    template <class T>
    void verify_contact_tg_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        const std::vector<T>& lam, const std::vector<T>& gdlam, bool full_physical,
        const std::vector<T>& got_gdy, T tol, const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        const std::size_t knv = static_cast<std::size_t>(in.K) * in.nv;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            articulus::ContactForces<T> cf { &sset, lam.data() + static_cast<std::size_t>(r) * m,
                gdlam.data() + static_cast<std::size_t>(r) * in.K * m };
            std::vector<T> sy(static_cast<std::size_t>(in.nv)), sdy(knv);
            articulus::contact_jacobian_transpose_matvec_jvp(models[r], ws, cf, in.q_of(r),
                in.group_at(r, false, false, full_physical), sy.data(), sdy.data());
            verify_slice_near(
                got_gdy, sdy, static_cast<std::size_t>(r) * knv, knv, tol, label, relative);
        }
    }

    template <class T>
    void verify_contact_vjp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        const std::vector<T>& lam, const HostCotangents<T>& got_cot, T tol,
        const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            HostCotangents<T> ref(1, in.nb, in.nv);
            std::vector<T> sy(static_cast<std::size_t>(in.nv)),
                sqb(static_cast<std::size_t>(in.nv)), slb(m);
            articulus::ContactForces<T> cf { &sset, lam.data() + static_cast<std::size_t>(r) * m,
                nullptr, slb.data() };
            auto pc = ref.view();
            articulus::contact_jacobian_transpose_matvec_vjp(models[r], ws, cf, in.q_of(r),
                in.tau_bar.data() + static_cast<std::size_t>(r) * in.nv, sy.data(), sqb.data(), pc);
            verify_cotangents_robot(got_cot, ref, r, in.nb, in.nv, tol, label, relative);
        }
    }

    template <class T>
    void verify_constrained_aba_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        const articulus::ParameterTangents<T>& pt_batch,
        const articulus::ConstraintSettings<T>& settings, const std::vector<T>& got_da,
        const std::vector<T>& got_dlam, T tol, const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            std::vector<T> sa(static_cast<std::size_t>(in.nv)), slam(m),
                sda(static_cast<std::size_t>(in.nv)), sdlam(m);
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::constrained_aba_jvp(models[r], ws, jvp, sset, in.q_of(r), in.v_of(r),
                in.tau_of(r), in.dq.data() + off, in.dv.data() + off, in.dtau.data() + off,
                pt_batch.at(r, in.nb, in.nv), settings, sa.data(), slam.data(), sda.data(),
                sdlam.data());
            verify_slice_near(
                got_da, sda, off, static_cast<std::size_t>(in.nv), tol, label + " da", relative);
            verify_slice_near(got_dlam, sdlam, static_cast<std::size_t>(r) * m, m, tol,
                label + " dlam", relative);
        }
    }

    template <class T>
    void verify_constrained_aba_tg_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        bool full_physical, const articulus::ConstraintSettings<T>& settings,
        const std::vector<T>& got_gda, const std::vector<T>& got_gdlam, T tol,
        const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        const std::size_t knv = static_cast<std::size_t>(in.K) * in.nv;
        const std::size_t km = static_cast<std::size_t>(in.K) * m;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            std::vector<T> sa(static_cast<std::size_t>(in.nv)), slam(m), sda(knv), sdlam(km);
            articulus::constrained_aba_jvp(models[r], ws, jvp, sset, in.q_of(r), in.v_of(r),
                in.tau_of(r), in.group_at(r, false, true, full_physical), settings, sa.data(),
                slam.data(), sda.data(), sdlam.data());
            verify_slice_near(
                got_gda, sda, static_cast<std::size_t>(r) * knv, knv, tol, label + " da", relative);
            verify_slice_near(got_gdlam, sdlam, static_cast<std::size_t>(r) * km, km, tol,
                label + " dlam", relative);
        }
    }

    template <class T>
    void verify_constrained_aba_vjp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        const std::vector<T>& lam_bar, const articulus::ConstraintSettings<T>& settings,
        const HostCotangents<T>& got_cot, T tol, const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::VjpWorkspace<T> vjp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            HostCotangents<T> ref(1, in.nb, in.nv);
            std::vector<T> sa(static_cast<std::size_t>(in.nv)), slam(m),
                sqb(static_cast<std::size_t>(in.nv)), svb(static_cast<std::size_t>(in.nv)),
                stb(static_cast<std::size_t>(in.nv));
            auto pc = ref.view();
            articulus::constrained_aba_vjp(models[r], ws, vjp, sset, in.q_of(r), in.v_of(r),
                in.tau_of(r), in.a_bar.data() + static_cast<std::size_t>(r) * in.nv,
                lam_bar.data() + static_cast<std::size_t>(r) * m, settings, sa.data(), slam.data(),
                sqb.data(), svb.data(), stb.data(), pc);
            verify_cotangents_robot(got_cot, ref, r, in.nb, in.nv, tol, label, relative);
        }
    }

    template <class T>
    void verify_impulse_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        T restitution, const articulus::ParameterTangents<T>& pt_batch,
        const articulus::ConstraintSettings<T>& settings, const std::vector<T>& got_dvp,
        const std::vector<T>& got_dimp, T tol, const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            std::vector<T> svp(static_cast<std::size_t>(in.nv)), simp(m),
                sdvp(static_cast<std::size_t>(in.nv)), sdimp(m);
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            articulus::impulse_dynamics_jvp(models[r], ws, jvp, sset, in.q_of(r), in.v_of(r),
                restitution, in.dq.data() + off, in.dv.data() + off, pt_batch.at(r, in.nb, in.nv),
                settings, svp.data(), simp.data(), sdvp.data(), sdimp.data());
            verify_slice_near(
                got_dvp, sdvp, off, static_cast<std::size_t>(in.nv), tol, label + " dv+", relative);
            verify_slice_near(got_dimp, sdimp, static_cast<std::size_t>(r) * m, m, tol,
                label + " dimp", relative);
        }
    }

    template <class T>
    void verify_impulse_tg_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        T restitution, bool full_physical, const articulus::ConstraintSettings<T>& settings,
        const std::vector<T>& got_gdvp, const std::vector<T>& got_gdimp, T tol,
        const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        const std::size_t knv = static_cast<std::size_t>(in.K) * in.nv;
        const std::size_t km = static_cast<std::size_t>(in.K) * m;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            std::vector<T> svp(static_cast<std::size_t>(in.nv)), simp(m), sdvp(knv), sdimp(km);
            articulus::impulse_dynamics_jvp(models[r], ws, jvp, sset, in.q_of(r), in.v_of(r),
                restitution, in.group_at(r, false, false, full_physical), settings, svp.data(),
                simp.data(), sdvp.data(), sdimp.data());
            verify_slice_near(got_gdvp, sdvp, static_cast<std::size_t>(r) * knv, knv, tol,
                label + " dv+", relative);
            verify_slice_near(got_gdimp, sdimp, static_cast<std::size_t>(r) * km, km, tol,
                label + " dimp", relative);
        }
    }

    template <class T>
    void verify_impulse_vjp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        T restitution, const std::vector<T>& lam_bar,
        const articulus::ConstraintSettings<T>& settings, const HostCotangents<T>& got_cot, T tol,
        const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::VjpWorkspace<T> vjp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            HostCotangents<T> ref(1, in.nb, in.nv);
            std::vector<T> svp(static_cast<std::size_t>(in.nv)), simp(m),
                sqb(static_cast<std::size_t>(in.nv)), svb(static_cast<std::size_t>(in.nv));
            auto pc = ref.view();
            articulus::impulse_dynamics_vjp(models[r], ws, vjp, sset, in.q_of(r), in.v_of(r),
                restitution, in.a_bar.data() + static_cast<std::size_t>(r) * in.nv,
                lam_bar.data() + static_cast<std::size_t>(r) * m, settings, svp.data(), simp.data(),
                sqb.data(), svb.data(), pc);
            verify_cotangents_robot(got_cot, ref, r, in.nb, in.nv, tol, label, relative);
        }
    }

    template <class T>
    void verify_constrained_step_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        const articulus::ParameterTangents<T>& pt_batch, T dt,
        const articulus::ConstraintSettings<T>& settings,
        const std::vector<articulus::Contact>& app_specs, const std::vector<T>& app_f,
        const std::vector<T>& app_df, const std::vector<T>& got_dqn, const std::vector<T>& got_dvn,
        T tol, const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        const bool has_app = !app_specs.empty();
        const std::size_t ma = has_app
            ? static_cast<std::size_t>(
                  articulus::ContactSet<T>(models[0], app_specs).force_dimension())
            : 0;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            std::vector<T> sqn(static_cast<std::size_t>(in.nq)),
                svn(static_cast<std::size_t>(in.nv)), slam(m),
                sdqn(static_cast<std::size_t>(in.nv)), sdvn(static_cast<std::size_t>(in.nv)),
                sdlam(m);
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            if (has_app) {
                articulus::ContactSet<T> sapp_set(models[r], app_specs);
                std::vector<T> sfbar(ma);
                articulus::ContactForces<T> s_app { &sapp_set,
                    app_f.data() + static_cast<std::size_t>(r) * ma,
                    app_df.data() + static_cast<std::size_t>(r) * ma, sfbar.data() };
                articulus::constrained_step_jvp(models[r], ws, jvp, sset, in.q_of(r), in.v_of(r),
                    in.tau_of(r), in.dq.data() + off, in.dv.data() + off, in.dtau.data() + off,
                    pt_batch.at(r, in.nb, in.nv), dt, settings, sqn.data(), svn.data(), slam.data(),
                    sdqn.data(), sdvn.data(), sdlam.data(), static_cast<const T*>(nullptr), &s_app);
            } else {
                articulus::constrained_step_jvp(models[r], ws, jvp, sset, in.q_of(r), in.v_of(r),
                    in.tau_of(r), in.dq.data() + off, in.dv.data() + off, in.dtau.data() + off,
                    pt_batch.at(r, in.nb, in.nv), dt, settings, sqn.data(), svn.data(), slam.data(),
                    sdqn.data(), sdvn.data(), sdlam.data());
            }
            verify_slice_near(
                got_dqn, sdqn, off, static_cast<std::size_t>(in.nv), tol, label + " dq", relative);
            verify_slice_near(
                got_dvn, sdvn, off, static_cast<std::size_t>(in.nv), tol, label + " dv", relative);
        }
    }

    template <class T>
    void verify_constrained_step_tg_jvp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts,
        bool full_physical, T dt, const articulus::ConstraintSettings<T>& settings,
        const std::vector<T>& got_gdqn, const std::vector<T>& got_gdvn, T tol,
        const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        const std::size_t knv = static_cast<std::size_t>(in.K) * in.nv;
        const std::size_t km = static_cast<std::size_t>(in.K) * m;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::JvpWorkspace<T> jvp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            std::vector<T> sqn(static_cast<std::size_t>(in.nq)),
                svn(static_cast<std::size_t>(in.nv)), slam(m), sdqn(knv), sdvn(knv), sdlam(km);
            articulus::constrained_step_jvp(models[r], ws, jvp, sset, in.q_of(r), in.v_of(r),
                in.tau_of(r), in.group_at(r, false, true, full_physical), dt, settings, sqn.data(),
                svn.data(), slam.data(), sdqn.data(), sdvn.data(), sdlam.data());
            verify_slice_near(got_gdqn, sdqn, static_cast<std::size_t>(r) * knv, knv, tol,
                label + " dq", relative);
            verify_slice_near(got_gdvn, sdvn, static_cast<std::size_t>(r) * knv, knv, tol,
                label + " dv", relative);
        }
    }

    template <class T>
    void verify_constrained_step_vjp_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<articulus::Contact>& contacts, T dt,
        const std::vector<T>& vn, const std::vector<T>& lam_bar,
        const articulus::ConstraintSettings<T>& settings,
        const std::vector<articulus::Contact>& app_specs, const std::vector<T>& app_f,
        const HostCotangents<T>& got_cot, T tol, const std::string& label, bool relative = false)
    {
        const articulus::ContactSet<T> set0(models[0], contacts);
        const std::size_t m = static_cast<std::size_t>(set0.force_dimension());
        const bool has_app = !app_specs.empty();
        const std::size_t ma = has_app
            ? static_cast<std::size_t>(
                  articulus::ContactSet<T>(models[0], app_specs).force_dimension())
            : 0;
        for (int r = 0; r < in.batch; ++r) {
            articulus::Workspace<T> ws(models[r]);
            articulus::VjpWorkspace<T> vjp(models[r]);
            articulus::ContactSet<T> sset(models[r], contacts);
            HostCotangents<T> ref(1, in.nb, in.nv);
            std::vector<T> slam(m), sqb(static_cast<std::size_t>(in.nv)),
                svb(static_cast<std::size_t>(in.nv)), stb(static_cast<std::size_t>(in.nv));
            auto pc = ref.view();
            const std::size_t off = static_cast<std::size_t>(r) * in.nv;
            if (has_app) {
                articulus::ContactSet<T> sapp_set(models[r], app_specs);
                std::vector<T> sfbar(ma);
                articulus::ContactForces<T> s_app { &sapp_set,
                    app_f.data() + static_cast<std::size_t>(r) * ma, nullptr, sfbar.data() };
                articulus::constrained_step_vjp(models[r], ws, vjp, sset, in.q_of(r), in.v_of(r),
                    in.tau_of(r), dt, vn.data() + off, in.qn_bar.data() + off,
                    in.vn_bar.data() + off, lam_bar.data() + static_cast<std::size_t>(r) * m,
                    settings, slam.data(), sqb.data(), svb.data(), stb.data(), pc,
                    static_cast<const T*>(nullptr), &s_app);
            } else {
                articulus::constrained_step_vjp(models[r], ws, vjp, sset, in.q_of(r), in.v_of(r),
                    in.tau_of(r), dt, vn.data() + off, in.qn_bar.data() + off,
                    in.vn_bar.data() + off, lam_bar.data() + static_cast<std::size_t>(r) * m,
                    settings, slam.data(), sqb.data(), svb.data(), stb.data(), pc);
            }
            verify_cotangents_robot(got_cot, ref, r, in.nb, in.nv, tol, label, relative);
        }
    }

    template <class T>
    void verify_regressors_parity(const std::vector<articulus::Model<T>>& models,
        const ParamDerivInputs<T>& in, const std::vector<T>& got_Y, const std::vector<T>& got_P,
        const std::vector<T>& got_G, const std::vector<T>& got_arm, const std::vector<T>& got_damp,
        const std::vector<T>& got_fric, T tol, const std::string& label, bool relative = false,
        const std::vector<T>* got_Y_simple = nullptr, const std::vector<T>* got_G_only = nullptr,
        const std::vector<T>* got_arm_only = nullptr, const std::vector<T>* got_damp_only = nullptr,
        const std::vector<T>* got_fric_only = nullptr)
    {
        const std::size_t nv = static_cast<std::size_t>(in.nv);
        const std::size_t Y_sz = nv * 10 * static_cast<std::size_t>(in.nb);
        const std::size_t P_sz = nv * 6 * static_cast<std::size_t>(in.nb);
        const std::size_t G_sz = nv * 3;
        for (int r = 0; r < in.batch; ++r) {
            const std::size_t idx = static_cast<std::size_t>(r);
            articulus::Workspace<T> ws(models[r]);
            articulus::DerivativeWorkspace<T> dws(models[r]);
            std::vector<T> sY(Y_sz), sP(P_sz), sG(G_sz), sarm(nv), sdamp(nv), sfric(nv);
            articulus::ParameterRegressorOutputs<T> souts { sY.data(), sP.data(), sG.data(),
                sarm.data(), sdamp.data(), sfric.data() };
            articulus::joint_torque_regressor(
                models[r], ws, dws, in.q_of(r), in.v_of(r), in.a_of(r), souts);
            verify_slice_near(got_Y, sY, idx * Y_sz, Y_sz, tol, label + " Y", relative);
            if (got_Y_simple != nullptr) {
                verify_slice_near(
                    *got_Y_simple, sY, idx * Y_sz, Y_sz, tol, label + " simple Y", relative);
            }
            verify_slice_near(got_P, sP, idx * P_sz, P_sz, tol, label + " P", relative);
            verify_slice_near(got_G, sG, idx * G_sz, G_sz, tol, label + " G", relative);
            if (got_G_only != nullptr) {
                verify_slice_near(
                    *got_G_only, sG, idx * G_sz, G_sz, tol, label + " standalone G", relative);
            }
            verify_slice_near(got_arm, sarm, idx * nv, nv, tol, label + " arm", relative);
            verify_slice_near(got_damp, sdamp, idx * nv, nv, tol, label + " damp", relative);
            verify_slice_near(got_fric, sfric, idx * nv, nv, tol, label + " fric", relative);
            if (got_arm_only != nullptr) {
                verify_slice_near(
                    *got_arm_only, sarm, idx * nv, nv, tol, label + " standalone arm", relative);
            }
            if (got_damp_only != nullptr) {
                verify_slice_near(
                    *got_damp_only, sdamp, idx * nv, nv, tol, label + " standalone damp", relative);
            }
            if (got_fric_only != nullptr) {
                verify_slice_near(
                    *got_fric_only, sfric, idx * nv, nv, tol, label + " standalone fric", relative);
            }
        }
    }

} // namespace articulus_test::parity
