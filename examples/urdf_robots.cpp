#include "urdf_assets.hpp"

#include <articulus/articulus.hpp>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{

    struct Options
    {
        std::string_view robot { "all" };
        bool merge_fixed_joints { true };
        bool free_floating_base { false };
    };

    bool parse_bool(std::string_view value, std::string_view option)
    {
        if (value == "on" || value == "true" || value == "1") {
            return true;
        }
        if (value == "off" || value == "false" || value == "0") {
            return false;
        }
        throw std::invalid_argument(std::string(option) + " must be on or off");
    }

    Options parse_options(int argc, char** argv)
    {
        Options options;
        for (int index = 1; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument == "--robot" && index + 1 < argc) {
                options.robot = argv[++index];
            } else if (argument == "--merge-fixed" && index + 1 < argc) {
                options.merge_fixed_joints = parse_bool(argv[++index], "--merge-fixed");
            } else if (argument == "--free-floating-base" && index + 1 < argc) {
                options.free_floating_base = parse_bool(argv[++index], "--free-floating-base");
            } else if (argument == "--help") {
                std::cout << "Usage: articulus_urdf_example [--robot NAME|all] "
                             "[--merge-fixed on|off] [--free-floating-base on|off]\n"
                             "NAME is one of: a1, g1, go2, panda, talos.\n";
                std::exit(EXIT_SUCCESS);
            } else {
                throw std::invalid_argument("unknown or incomplete example option");
            }
        }
        return options;
    }

    void run_robot(const articulus::examples::UrdfAsset& asset, const Options& options)
    {
        articulus::urdf::UrdfOptions urdf_options;
        urdf_options.merge_fixed_joints = options.merge_fixed_joints;
        urdf_options.allow_mimic_joints = true;
        urdf_options.free_floating_base = options.free_floating_base;
        const std::string path = articulus::examples::urdf_asset_path(asset);
        const articulus::Model<double> model = articulus::urdf::load_file(path, urdf_options);

        articulus::Workspace<double> workspace(model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(model.nv()));
        std::vector<double> a(static_cast<std::size_t>(model.nv()));
        std::vector<double> tau(static_cast<std::size_t>(model.nv()));
        std::vector<double> recovered_a(static_cast<std::size_t>(model.nv()));
        std::vector<articulus::SE3<double>> poses(static_cast<std::size_t>(model.num_bodies()));

        // neutral() is valid with respect to scalar URDF limits. For joints
        // without finite limits it uses the joint identity/zero element.
        articulus::neutral(model, q.data());
        if (!articulus::is_configuration_valid(model, q.data())) {
            throw std::runtime_error(
                "URDF asset neutral configuration is invalid: " + std::string(asset.name));
        }
        articulus::forward_kinematics(model, workspace, q.data(), poses.data());
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
        articulus::aba(model, workspace, q.data(), v.data(), tau.data(), recovered_a.data());

        const articulus::SE3<double>& tip = poses.back();
        std::cout << std::left << std::setw(7) << asset.name << " " << std::right << std::setw(4)
                  << model.nv() << " DoF, " << std::setw(4) << model.num_bodies() << " bodies, "
                  << std::setw(4) << model.num_frames() << " frames; tip position ["
                  << std::setprecision(6) << tip.translation.x << ", " << tip.translation.y << ", "
                  << tip.translation.z << "]; tau[0]=" << (tau.empty() ? 0.0 : tau.front())
                  << ", ABA a[0]=" << (recovered_a.empty() ? 0.0 : recovered_a.front()) << '\n';
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse_options(argc, argv);
        if (options.robot == "all") {
            for (const auto& asset : articulus::examples::urdf_assets) {
                run_robot(asset, options);
            }
        } else {
            run_robot(articulus::examples::find_urdf_asset(options.robot), options);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
