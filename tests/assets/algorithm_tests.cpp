#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::assets_algorithm
{
    struct UrdfAsset
    {
        const char* name;
        const char* relative_path;
    };

    constexpr std::array<UrdfAsset, 5> assets = {
        UrdfAsset { "a1", "a1/a1.urdf" },
        UrdfAsset { "g1", "g1/g1_23dof.urdf" },
        UrdfAsset { "go2", "go2/go2.urdf" },
        UrdfAsset { "panda", "panda/panda.urdf" },
        UrdfAsset { "talos", "talos/talos.urdf" },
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

    void run()
    {
        for (const auto& asset : assets) {
            test_asset(asset);
        }
    }

} // namespace articulus_test::assets_algorithm
