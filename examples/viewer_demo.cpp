#include "urdf_assets.hpp"

#include <articulus/articulus.hpp>
#include <articulus/viz/geometry.hpp>
#include <articulus/viz/viewer.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace
{

    struct Options
    {
        std::string_view robot { "go2" };
        // Every bundled fixture references mesh files (see assets/README.md:
        // none are checked in); until those are supplied separately, bodies
        // render as axis-triad placeholders instead of real geometry. FK/
        // frame correctness is still fully visible either way.
        double seconds { 0.0 }; // 0 means run until interrupted
        int port { 8765 };
        bool collision { false }; // load_urdf_collision_geometry instead of ..._visual_geometry
    };

    Options parse_options(int argc, char** argv)
    {
        Options options;
        for (int index = 1; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument == "--robot" && index + 1 < argc) {
                options.robot = argv[++index];
            } else if (argument == "--seconds" && index + 1 < argc) {
                options.seconds = std::stod(argv[++index]);
            } else if (argument == "--port" && index + 1 < argc) {
                options.port = std::stoi(argv[++index]);
            } else if (argument == "--collision") {
                options.collision = true;
            } else if (argument == "--help") {
                std::cout << "Usage: articulus_viewer_example [--robot NAME] [--seconds N] "
                             "[--port N] [--collision]\n"
                             "NAME is one of: a1, g1, go2, panda, talos. Open the printed URL in "
                             "a browser to watch the animation. --collision shows the (usually\n"
                             "much simpler) collision geometry instead of the visual meshes.\n";
                std::exit(EXIT_SUCCESS);
            } else {
                throw std::invalid_argument("unknown or incomplete example option");
            }
        }
        return options;
    }

    struct PositionLimit
    {
        int q_index;
        double lower;
        double upper;
    };

    // JointLimits only ever bounds a single scalar coordinate (URDF only
    // attaches <limit> to single-axis joints: revolute/prismatic), so
    // collecting one q_index per limited joint is enough regardless of what
    // other, unlimited joints (SO3, SE2, SE3, continuous, ...) are present.
    std::vector<PositionLimit> collect_position_limits(const articulus::Model<double>& model)
    {
        std::vector<PositionLimit> limits;
        for (int body = 0; body < model.num_bodies(); ++body) {
            const articulus::JointLimits<double>& joint_limits = model.joint_info()[body].limits;
            const int q_index = model.q_index()[body];
            if (joint_limits.has_position_limits && q_index >= 0) {
                limits.push_back(
                    { q_index, joint_limits.position_lower, joint_limits.position_upper });
            }
        }
        return limits;
    }

    // Pins every limited coordinate back inside its URDF <limit>, so the
    // demo's animation never draws a body past a range it could not
    // physically reach - integrate() itself does not clamp.
    void clamp_to_limits(std::vector<double>& q, const std::vector<PositionLimit>& limits)
    {
        for (const PositionLimit& limit : limits) {
            q[static_cast<std::size_t>(limit.q_index)]
                = std::clamp(q[static_cast<std::size_t>(limit.q_index)], limit.lower, limit.upper);
        }
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse_options(argc, argv);
        const auto& asset = articulus::examples::find_urdf_asset(options.robot);
        const std::string path = articulus::examples::urdf_asset_path(asset);

        articulus::urdf::UrdfOptions urdf_options;
        urdf_options.merge_fixed_joints = true;
        urdf_options.allow_mimic_joints = true;
        const articulus::Model<double> model = articulus::urdf::load_file(path, urdf_options);
        const std::vector<articulus::viz::BodyVisuals> visuals = options.collision
            ? articulus::viz::load_urdf_collision_geometry(path, model)
            : articulus::viz::load_urdf_visual_geometry(path, model);

        articulus::viz::ViewerOptions viewer_options;
        viewer_options.port = options.port;
        articulus::viz::Viewer viewer(model, visuals, viewer_options);
        std::cout << "Articulus viewer: " << asset.name << " (" << model.num_bodies() << " bodies, "
                  << model.nq() << " q)\n"
                  << "Open " << viewer.url() << " in a browser.\n";

        // Animate with a smooth per-coordinate velocity profile integrated
        // through Model::integrate, rather than writing sine values into q
        // directly: several joint types (SO3, SE2, SE3, ...) store q in a
        // form that is not a plain per-coordinate angle (e.g. a unit
        // quaternion), and integrate() is what keeps such a configuration
        // valid on its manifold.
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(model.nv()));
        articulus::neutral(model, q.data());
        const std::vector<PositionLimit> position_limits = collect_position_limits(model);

        const auto start = std::chrono::steady_clock::now();
        auto previous = start;
        while (true) {
            const auto now = std::chrono::steady_clock::now();
            const double t = std::chrono::duration<double>(now - start).count();
            const double dt = std::chrono::duration<double>(now - previous).count();
            previous = now;
            if (options.seconds > 0.0 && t > options.seconds) {
                break;
            }
            for (int i = 0; i < model.nv(); ++i) {
                v[i] = 0.5 * std::cos(t * 0.6 + 0.7 * static_cast<double>(i));
            }
            articulus::integrate(model, q.data(), v.data(), dt, q.data());
            clamp_to_limits(q, position_limits);
            viewer.update(q.data());
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
