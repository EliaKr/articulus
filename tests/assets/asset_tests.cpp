#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/go2_fixture.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_asset
{
    struct UrdfAsset
    {
        const char* name;
        const char* relative_path;
        bool has_mimic_joints;
    };

    constexpr std::array<UrdfAsset, 5> assets = {
        UrdfAsset { "a1", "a1/a1.urdf", false },
        UrdfAsset { "g1", "g1/g1_23dof.urdf", false },
        UrdfAsset { "go2", "go2/go2.urdf", false },
        UrdfAsset { "panda", "panda/panda.urdf", true },
        UrdfAsset { "talos", "talos/talos.urdf", true },
    };

    std::string asset_path(const UrdfAsset& asset)
    {
        return std::string(ARTICULUS_ASSET_URDF_DIR) + "/" + asset.relative_path;
    }

    // Cast a model to float, run ABA on the same configuration and tau, and
    // compare with the double result. Both must succeed.
    void expect_float_aba_matches_double(const articulus::Model<double>& model,
        const std::vector<double>& q, const std::string& name)
    {
        const articulus::Model<float> float_model = model.cast<float>();
        articulus::Workspace<double> workspace(model);
        articulus::Workspace<float> float_workspace(float_model);
        std::vector<double> v(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> tau(static_cast<std::size_t>(model.nv()));
        for (std::size_t i = 0; i < tau.size(); ++i) {
            tau[i] = 0.1 * std::sin(static_cast<double>(i) + 1.0);
        }
        std::vector<double> reference(static_cast<std::size_t>(model.nv()));
        articulus::aba(model, workspace, q.data(), v.data(), tau.data(), reference.data());

        const std::vector<float> q_float(q.begin(), q.end());
        const std::vector<float> v_float(v.begin(), v.end());
        const std::vector<float> tau_float(tau.begin(), tau.end());
        std::vector<float> result(static_cast<std::size_t>(model.nv()));
        try {
            articulus::aba(float_model, float_workspace, q_float.data(), v_float.data(),
                tau_float.data(), result.data());
        } catch (const std::exception& error) {
            throw std::runtime_error(name + " float ABA rejected a valid model: " + error.what());
        }

        double largest = 0.0;
        for (const double value : reference) {
            largest = std::max(largest, std::abs(value));
        }
        for (std::size_t i = 0; i < result.size(); ++i) {
            expect_near(static_cast<double>(result[i]), reference[i], 1e-3 * (1.0 + largest),
                name + " float ABA disagrees with double");
        }
    }

    // Merging fixed joints only folds massless-frame links into their parent
    // body; it must not change the dynamics. Compare the merged and unmerged
    // models' mass matrix and RNEA torques at random states (DoFs matched by
    // joint name, since the two models order their bodies differently). This
    // catches a merged body whose frame or inertia is wrong - e.g. a
    // fixed-connected group anchored at the wrong link.
    void expect_merged_matches_unmerged(const articulus::Model<double>& merged,
        const articulus::Model<double>& unmerged, const std::string& name)
    {
        std::map<std::string, int> unmerged_dof;
        for (int body = 1; body < unmerged.num_bodies(); ++body) {
            if (unmerged.v_index()[body] >= 0) {
                unmerged_dof[unmerged.joint_info()[body].name] = unmerged.v_index()[body];
            }
        }
        const int nv = merged.nv();
        std::vector<int> mapped(static_cast<std::size_t>(nv), -1);
        for (int body = 1; body < merged.num_bodies(); ++body) {
            if (merged.v_index()[body] < 0) {
                continue;
            }
            const auto found = unmerged_dof.find(merged.joint_info()[body].name);
            expect(found != unmerged_dof.end(), name + " merged joint missing from unmerged model");
            mapped[static_cast<std::size_t>(merged.v_index()[body])] = found->second;
        }

        articulus::Workspace<double> merged_workspace(merged);
        articulus::Workspace<double> unmerged_workspace(unmerged);
        std::mt19937_64 generator(0x51ed270bULL);
        std::uniform_real_distribution<double> value_distribution(-2.0, 2.0);
        std::vector<double> q(static_cast<std::size_t>(merged.nq()));
        std::vector<double> unmerged_q(static_cast<std::size_t>(unmerged.nq()));
        std::vector<double> v(static_cast<std::size_t>(nv)), unmerged_v(v.size());
        std::vector<double> a(static_cast<std::size_t>(nv)), unmerged_a(v.size());
        std::vector<double> tau(v.size()), unmerged_tau(v.size());
        std::vector<double> M(static_cast<std::size_t>(nv) * nv), unmerged_M(M.size());
        for (int iteration = 0; iteration < 4; ++iteration) {
            articulus::random_configuration(merged, generator, q.data(), 0.75);
            for (int dof = 0; dof < nv; ++dof) {
                v[static_cast<std::size_t>(dof)] = value_distribution(generator);
                a[static_cast<std::size_t>(dof)] = value_distribution(generator);
            }
            // Scalar joints only (asserted by the caller): q and v share an index.
            for (int dof = 0; dof < nv; ++dof) {
                const auto target = static_cast<std::size_t>(mapped[static_cast<std::size_t>(dof)]);
                unmerged_q[target] = q[static_cast<std::size_t>(dof)];
                unmerged_v[target] = v[static_cast<std::size_t>(dof)];
                unmerged_a[target] = a[static_cast<std::size_t>(dof)];
            }
            articulus::rnea(merged, merged_workspace, q.data(), v.data(), a.data(), tau.data());
            articulus::rnea(unmerged, unmerged_workspace, unmerged_q.data(), unmerged_v.data(),
                unmerged_a.data(), unmerged_tau.data());
            articulus::crba(merged, merged_workspace, q.data(), M.data());
            articulus::crba(unmerged, unmerged_workspace, unmerged_q.data(), unmerged_M.data());
            for (int row = 0; row < nv; ++row) {
                const int mapped_row = mapped[static_cast<std::size_t>(row)];
                expect_near(tau[static_cast<std::size_t>(row)],
                    unmerged_tau[static_cast<std::size_t>(mapped_row)], 1e-8,
                    name + " merged RNEA differs from unmerged");
                for (int column = 0; column < nv; ++column) {
                    expect_near(M[static_cast<std::size_t>(row) * nv + column],
                        unmerged_M[static_cast<std::size_t>(mapped_row) * nv
                            + mapped[static_cast<std::size_t>(column)]],
                        1e-9, name + " merged mass matrix differs from unmerged");
                }
            }
        }
    }

    void test_asset(const UrdfAsset& asset)
    {
        articulus::urdf::UrdfOptions options;
        options.allow_mimic_joints = true;
        const articulus::Model<double> model
            = articulus::urdf::load_file(asset_path(asset), options);

        expect(model.num_bodies() > 1, std::string(asset.name) + " has no dynamic bodies");
        expect(model.nq() == model.nv(), std::string(asset.name) + " has unexpected dimensions");

        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> a(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> tau(static_cast<std::size_t>(model.nv()));
        std::vector<double> recovered_a(static_cast<std::size_t>(model.nv()));
        std::vector<articulus::SE3<double>> body_poses(
            static_cast<std::size_t>(model.num_bodies()));
        std::vector<articulus::SE3<double>> frame_poses(
            static_cast<std::size_t>(model.num_frames()));
        articulus::Workspace<double> workspace(model);

        articulus::neutral(model, q.data());
        expect(articulus::is_configuration_valid(model, q.data()),
            std::string(asset.name) + " neutral configuration is invalid");
        articulus::forward_frame_kinematics(
            model, workspace, q.data(), body_poses.data(), frame_poses.data());
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
        articulus::aba(model, workspace, q.data(), v.data(), tau.data(), recovered_a.data());

        expect_finite(tau, std::string(asset.name) + " RNEA returned a non-finite value");
        expect_finite(recovered_a, std::string(asset.name) + " ABA returned a non-finite value");
        for (const auto& pose : body_poses) {
            expect(std::isfinite(pose.translation.x) && std::isfinite(pose.translation.y)
                    && std::isfinite(pose.translation.z),
                std::string(asset.name) + " FK returned a non-finite position");
        }

        // Every bundled robot must also be usable in float. Small link
        // inertias sit well below the absolute floor that ABA once used, so a
        // float ABA that rejects them (or disagrees with double) is a bug.
        expect_float_aba_matches_double(model, q, std::string(asset.name));

        articulus::urdf::UrdfOptions unmerged_options;
        unmerged_options.merge_fixed_joints = false;
        unmerged_options.add_visual_frames = false;
        unmerged_options.add_collision_frames = false;
        unmerged_options.allow_mimic_joints = true;
        const articulus::Model<double> unmerged_model
            = articulus::urdf::load_file(asset_path(asset), unmerged_options);
        expect(unmerged_model.nq() == model.nq() && unmerged_model.nv() == model.nv(),
            std::string(asset.name) + " fixed-joint merge changed DoF dimensions");
        expect(unmerged_model.num_bodies() >= model.num_bodies(),
            std::string(asset.name) + " fixed-joint merge increased body count");
        expect_merged_matches_unmerged(model, unmerged_model, std::string(asset.name));

        articulus::urdf::UrdfOptions floating_options;
        floating_options.allow_mimic_joints = true;
        floating_options.free_floating_base = true;
        const articulus::Model<double> floating_model
            = articulus::urdf::load_file(asset_path(asset), floating_options);
        expect(floating_model.nq() == model.nq() + 7 && floating_model.nv() == model.nv() + 6,
            std::string(asset.name) + " free-floating dimensions");
        expect(floating_model.num_bodies() == model.num_bodies() + 1,
            std::string(asset.name) + " free-floating universe body count");

        std::vector<double> floating_q(static_cast<std::size_t>(floating_model.nq()));
        std::vector<double> floating_v(static_cast<std::size_t>(floating_model.nv()), 0.0);
        std::vector<double> floating_a(static_cast<std::size_t>(floating_model.nv()), 0.0);
        std::vector<double> floating_tau(static_cast<std::size_t>(floating_model.nv()));
        std::vector<double> floating_recovered_a(static_cast<std::size_t>(floating_model.nv()));
        std::vector<articulus::SE3<double>> floating_poses(
            static_cast<std::size_t>(floating_model.num_bodies()));
        articulus::Workspace<double> floating_workspace(floating_model);
        articulus::neutral(floating_model, floating_q.data());
        expect(articulus::is_configuration_valid(floating_model, floating_q.data()),
            std::string(asset.name) + " free-floating neutral configuration is invalid");
        articulus::forward_kinematics(
            floating_model, floating_workspace, floating_q.data(), floating_poses.data());
        articulus::rnea(floating_model, floating_workspace, floating_q.data(), floating_v.data(),
            floating_a.data(), floating_tau.data());
        articulus::aba(floating_model, floating_workspace, floating_q.data(), floating_v.data(),
            floating_tau.data(), floating_recovered_a.data());
        expect_finite(floating_tau, std::string(asset.name) + " free-floating RNEA failed");
        expect_finite(floating_recovered_a, std::string(asset.name) + " free-floating ABA failed");
    }

    // The constrained model must equal the unconstrained (independent-joint)
    // model restricted to q = G y + b: RNEA is G^T RNEA_full, ABA inverts it,
    // and Minv inverts G^T M_full G.
    void test_mimic_asset(const UrdfAsset& asset)
    {
        articulus::urdf::UrdfOptions constrained_options;
        constrained_options.constrain_mimic_joints = true;
        constrained_options.add_visual_frames = false;
        constrained_options.add_collision_frames = false;
        const articulus::Model<double> model
            = articulus::urdf::load_file(asset_path(asset), constrained_options);
        expect(model.num_mimic_joints() > 0,
            std::string(asset.name) + " is listed with mimic joints but loads none");
        const std::string name = std::string(asset.name) + " mimic";
        articulus::urdf::UrdfOptions full_options = constrained_options;
        full_options.constrain_mimic_joints = false;
        full_options.allow_mimic_joints = true;
        const articulus::Model<double> full
            = articulus::urdf::load_file(asset_path(asset), full_options);
        const int n = model.nv();
        const int nf = full.nv();
        expect(nf == n + model.num_mimic_joints(), name + " dimensions");

        // G (nf x n), q_full = G y + offset, per full tangent coordinate.
        std::vector<double> G(static_cast<std::size_t>(nf) * n, 0.0);
        std::vector<double> full_q_offset(static_cast<std::size_t>(full.nq()), 0.0);
        std::vector<int> full_q_of_public(static_cast<std::size_t>(model.nq()), -1);
        std::vector<std::string> names;
        for (int body = 0; body < model.num_bodies(); ++body) {
            const int fb = full.body_index(model.body_name(body));
            if (model.v_index()[body] >= 0) {
                for (int c = 0; c < model.joint_models()[body].nv(); ++c) {
                    G[static_cast<std::size_t>(full.v_index()[fb] + c) * n + model.v_index()[body]
                        + c] = 1.0;
                }
                for (int c = 0; c < model.joint_models()[body].nq(); ++c) {
                    full_q_of_public[static_cast<std::size_t>(model.q_index()[body] + c)]
                        = full.q_index()[fb] + c;
                }
            }
        }
        for (const auto& mimic : model.mimic_joints()) {
            const int fm = full.body_index(model.body_name(mimic.body));
            G[static_cast<std::size_t>(full.v_index()[fm]) * n + model.v_index()[mimic.source_body]]
                = mimic.multiplier;
            full_q_offset[static_cast<std::size_t>(full.q_index()[fm])] = mimic.offset;
        }

        std::mt19937 rng(11);
        std::uniform_real_distribution<double> uniform(-0.4, 0.4);
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(n)), a(static_cast<std::size_t>(n));
        model.neutral_configuration(q.data());
        for (auto& x : q) {
            x += 0.2 * uniform(rng);
        }
        for (auto& x : v) {
            x = uniform(rng);
        }
        for (auto& x : a) {
            x = uniform(rng);
        }
        const auto times_G = [&](const std::vector<double>& y) {
            std::vector<double> out(static_cast<std::size_t>(nf), 0.0);
            for (int i = 0; i < nf; ++i) {
                for (int j = 0; j < n; ++j) {
                    out[static_cast<std::size_t>(i)]
                        += G[static_cast<std::size_t>(i) * n + j] * y[static_cast<std::size_t>(j)];
                }
            }
            return out;
        };
        const auto G_transpose_times = [&](const std::vector<double>& f) {
            std::vector<double> out(static_cast<std::size_t>(n), 0.0);
            for (int i = 0; i < nf; ++i) {
                for (int j = 0; j < n; ++j) {
                    out[static_cast<std::size_t>(j)]
                        += G[static_cast<std::size_t>(i) * n + j] * f[static_cast<std::size_t>(i)];
                }
            }
            return out;
        };

        // q_full: independent coordinates copied, mimic ones from the relation.
        std::vector<double> qf(static_cast<std::size_t>(full.nq()), 0.0);
        for (int i = 0; i < model.nq(); ++i) {
            qf[static_cast<std::size_t>(full_q_of_public[static_cast<std::size_t>(i)])]
                = q[static_cast<std::size_t>(i)];
        }
        for (const auto& mimic : model.mimic_joints()) {
            const int fm = full.body_index(model.body_name(mimic.body));
            qf[static_cast<std::size_t>(full.q_index()[fm])]
                = mimic.multiplier * q[static_cast<std::size_t>(model.q_index()[mimic.source_body])]
                + mimic.offset;
        }
        const auto vf = times_G(v);
        const auto af = times_G(a);

        articulus::Workspace<double> wm(model), wf(full);
        std::vector<double> tau(static_cast<std::size_t>(n)),
            tau_full(static_cast<std::size_t>(nf));
        articulus::rnea(model, wm, q.data(), v.data(), a.data(), tau.data());
        articulus::rnea(full, wf, qf.data(), vf.data(), af.data(), tau_full.data());
        const auto projected = G_transpose_times(tau_full);
        for (int i = 0; i < n; ++i) {
            expect_near(tau[static_cast<std::size_t>(i)], projected[static_cast<std::size_t>(i)],
                1e-8, name + " RNEA");
        }

        std::vector<double> recovered(static_cast<std::size_t>(n));
        articulus::aba(model, wm, q.data(), v.data(), tau.data(), recovered.data());
        for (int i = 0; i < n; ++i) {
            expect_near(recovered[static_cast<std::size_t>(i)], a[static_cast<std::size_t>(i)],
                1e-7, name + " ABA inverts RNEA");
        }

        std::vector<double> Mf(static_cast<std::size_t>(nf) * nf),
            Minv(static_cast<std::size_t>(n) * n);
        articulus::crba(full, wf, qf.data(), Mf.data());
        articulus::inverse_mass_matrix(model, wm, q.data(), Minv.data());
        std::vector<double> Mr(static_cast<std::size_t>(n) * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double value = 0.0;
                for (int k = 0; k < nf; ++k) {
                    if (G[static_cast<std::size_t>(k) * n + i] == 0.0) {
                        continue;
                    }
                    for (int l = 0; l < nf; ++l) {
                        value += G[static_cast<std::size_t>(k) * n + i]
                            * Mf[static_cast<std::size_t>(k) * nf + l]
                            * G[static_cast<std::size_t>(l) * n + j];
                    }
                }
                Mr[static_cast<std::size_t>(i) * n + j] = value;
            }
        }
        std::vector<double> M(static_cast<std::size_t>(n) * n);
        articulus::crba(model, wm, q.data(), M.data());
        for (std::size_t i = 0; i < M.size(); ++i) {
            expect_near(M[i], Mr[i], 1e-8, name + " CRBA equals G^T M G");
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double product = 0.0;
                for (int k = 0; k < n; ++k) {
                    product += Mr[static_cast<std::size_t>(i) * n + k]
                        * Minv[static_cast<std::size_t>(k) * n + j];
                }
                expect_near(product, i == j ? 1.0 : 0.0, 1e-7, name + " Minv inverts G^T M G");
            }
        }
    }

    void test_go2_fk_and_rnea()
    {
        using T = double;
        const auto merged_model = articulus::urdf::load_file(articulus_test::go2_urdf_path());
        articulus::urdf::UrdfOptions unmerged_options;
        unmerged_options.merge_fixed_joints = false;
        unmerged_options.add_visual_frames = false;
        unmerged_options.add_collision_frames = false;
        const auto unmerged_model
            = articulus::urdf::load_file(articulus_test::go2_urdf_path(), unmerged_options);

        expect(
            merged_model.num_bodies() == 13 && merged_model.nq() == 12 && merged_model.nv() == 12,
            "Go2 merged model dimensions");
        expect(unmerged_model.num_bodies() == 29 && unmerged_model.nq() == 12
                && unmerged_model.nv() == 12 && unmerged_model.num_frames() == 0,
            "Go2 unmerged model dimensions");

        for (const char* link : articulus_test::go2_actuated_links) {
            const int body = merged_model.body_index(link);
            const auto& info = merged_model.joint_info()[body];
            expect(info.name == std::string(link) + "_joint" && info.limits.has_position_limits
                    && info.limits.has_velocity_limit && info.limits.has_effort_limit,
                "Go2 joint metadata");
        }
        expect(merged_model.frame_index("Head_upper") >= 0
                && merged_model.frame_index("FL_foot") >= 0 && merged_model.frame_index("imu") >= 0,
            "Go2 fixed-link frames");

        articulus::Workspace<T> merged_workspace(merged_model);
        articulus::Workspace<T> unmerged_workspace(unmerged_model);
        std::vector<articulus::SE3<T>> merged_bodies(merged_model.num_bodies());
        std::vector<articulus::SE3<T>> merged_frames(merged_model.num_frames());
        std::vector<articulus::SE3<T>> unmerged_bodies(unmerged_model.num_bodies());
        std::vector<T> merged_q(merged_model.nq());
        std::vector<T> unmerged_q(unmerged_model.nq());
        std::vector<T> merged_v(merged_model.nv());
        std::vector<T> unmerged_v(unmerged_model.nv());
        std::vector<T> merged_a(merged_model.nv());
        std::vector<T> unmerged_a(unmerged_model.nv());
        std::vector<T> merged_tau(merged_model.nv());
        std::vector<T> unmerged_tau(unmerged_model.nv());
        std::vector<articulus::SpatialForce<T>> merged_external(merged_model.num_bodies());
        std::vector<articulus::SpatialForce<T>> unmerged_external(unmerged_model.num_bodies());

        auto merged_link_pose = [&](const char* link) {
            try {
                return merged_bodies[merged_model.body_index(link)];
            } catch (const std::out_of_range&) {
                return merged_frames[merged_model.frame_index(link)];
            }
        };

        auto set_state = [&](const std::array<T, 12>& q_values, std::mt19937_64& generator) {
            std::uniform_real_distribution<T> velocity_distribution(-2.0, 2.0);
            std::uniform_real_distribution<T> acceleration_distribution(-3.0, 3.0);
            std::fill(merged_q.begin(), merged_q.end(), T { });
            std::fill(unmerged_q.begin(), unmerged_q.end(), T { });
            std::fill(merged_v.begin(), merged_v.end(), T { });
            std::fill(unmerged_v.begin(), unmerged_v.end(), T { });
            std::fill(merged_a.begin(), merged_a.end(), T { });
            std::fill(unmerged_a.begin(), unmerged_a.end(), T { });
            std::fill(
                merged_external.begin(), merged_external.end(), articulus::SpatialForce<T> { });
            std::fill(
                unmerged_external.begin(), unmerged_external.end(), articulus::SpatialForce<T> { });

            for (std::size_t i = 0; i < articulus_test::go2_actuated_links.size(); ++i) {
                const char* link = articulus_test::go2_actuated_links[i];
                const int merged_body = merged_model.body_index(link);
                const int unmerged_body = unmerged_model.body_index(link);
                const T q_value = q_values[i];
                const T v_value = velocity_distribution(generator);
                const T a_value = acceleration_distribution(generator);
                merged_q[merged_model.q_index()[merged_body]] = q_value;
                unmerged_q[unmerged_model.q_index()[unmerged_body]] = q_value;
                merged_v[merged_model.v_index()[merged_body]] = v_value;
                unmerged_v[unmerged_model.v_index()[unmerged_body]] = v_value;
                merged_a[merged_model.v_index()[merged_body]] = a_value;
                unmerged_a[unmerged_model.v_index()[unmerged_body]] = a_value;

                const articulus::SpatialForce<T> force {
                    { 0.01 * static_cast<T>(i + 1), -0.02 * q_value, 0.03 * v_value },
                    { -0.04 * a_value, 0.05 * static_cast<T>(i), 0.06 * q_value },
                };
                merged_external[merged_body] = force;
                unmerged_external[unmerged_body] = force;
            }
        };

        std::mt19937_64 generator(0x8f4a2d19ULL);
        for (int iteration = 0; iteration < 32; ++iteration) {
            std::array<T, 12> q_values
                = { 0.0, -0.4, -1.2, 0.15, -0.5, -1.3, 0.2, -0.35, -1.1, -0.25, -0.45, -1.0 };
            if (iteration > 0) {
                std::uniform_real_distribution<T> q_distribution(-0.8, 0.8);
                for (T& value : q_values) {
                    value = q_distribution(generator);
                }
            }
            set_state(q_values, generator);

            articulus::forward_frame_kinematics(merged_model, merged_workspace, merged_q.data(),
                merged_bodies.data(), merged_frames.data());
            articulus::forward_kinematics(
                unmerged_model, unmerged_workspace, unmerged_q.data(), unmerged_bodies.data());
            for (const char* link : articulus_test::go2_links) {
                const articulus::SE3<T> actual = merged_link_pose(link);
                const articulus::SE3<T>& expected
                    = unmerged_bodies[unmerged_model.body_index(link)];
                for (int row = 0; row < 3; ++row) {
                    for (int column = 0; column < 3; ++column) {
                        expect_near(actual.rotation.matrix()(row, column),
                            expected.rotation.matrix()(row, column), 2e-12,
                            "Go2 merged/unmerged FK rotation mismatch");
                    }
                    expect_near(actual.translation[row], expected.translation[row], 2e-12,
                        "Go2 merged/unmerged FK translation mismatch");
                }
            }

            articulus::rnea(merged_model, merged_workspace, merged_q.data(), merged_v.data(),
                merged_a.data(), merged_external.data(), merged_tau.data());
            articulus::rnea(unmerged_model, unmerged_workspace, unmerged_q.data(),
                unmerged_v.data(), unmerged_a.data(), unmerged_external.data(),
                unmerged_tau.data());
            for (const char* link : articulus_test::go2_actuated_links) {
                const int merged_body = merged_model.body_index(link);
                const int unmerged_body = unmerged_model.body_index(link);
                expect_near(merged_tau[merged_model.v_index()[merged_body]],
                    unmerged_tau[unmerged_model.v_index()[unmerged_body]], 3e-10,
                    "Go2 merged/unmerged RNEA mismatch");
            }
        }
    }

    TestCases cases()
    {
        TestCases result;
        for (const UrdfAsset& asset : assets) {
            result.push_back(
                { std::string("asset[") + asset.name + "]", [asset] { test_asset(asset); } });
        }
        for (const UrdfAsset& asset : assets) {
            if (asset.has_mimic_joints) {
                result.push_back({ std::string("mimic_asset[") + asset.name + "]",
                    [asset] { test_mimic_asset(asset); } });
            }
        }
        result.push_back({ "go2_fk_and_rnea", [] { test_go2_fk_and_rnea(); } });
        return result;
    }

} // namespace articulus_test::scalar_asset
