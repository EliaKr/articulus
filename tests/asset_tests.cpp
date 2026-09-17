#include <articulus/articulus.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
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

    void expect(bool condition, const std::string& message)
    {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    template <class T> void expect_finite(const std::vector<T>& values, const std::string& message)
    {
        for (const T value : values) {
            expect(std::isfinite(value), message);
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

} // namespace

int main()
{
    try {
        for (const auto& asset : assets) {
            test_asset(asset);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus robot asset tests passed\n";
    return EXIT_SUCCESS;
}
