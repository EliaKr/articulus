// A small scene with two different robots and two independent primitives. Run with --viewer to
// inspect the copied model instances, whole-model placements, body motion, and mesh caching in one
// tab. Without --viewer it still runs the same manifold animation headlessly and checks both
// states.
#include "common.hpp"

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 09_multi_robot_viewer [--robot go2|a1] [--seconds 10] [--viewer]\n"
            "       [--collision] [--port 8765] [--wait 20]");
        const std::string moving_name = args.robot({ "go2", "a1" });
        const double seconds = args.number("seconds", 10.0);
        const bool viewer_enabled = args.flag("viewer");
        [[maybe_unused]] const bool collision = args.flag("collision");
        [[maybe_unused]] const int port = args.integer("port", 8765);
        [[maybe_unused]] const double wait = args.number("wait", 20.0);

        Robot moving = load_robot(moving_name, true);
        Robot arm = load_robot("panda", false);

#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
        std::unique_ptr<viz::Viewer> viewer;
        std::chrono::steady_clock::time_point viewer_start;
        if (viewer_enabled) {
            auto moving_pose = SE3<double>::identity();
            moving_pose.translation.x = -1.0;
            moving_pose.translation.z = 0.85;
            auto arm_pose = SE3<double>::identity();
            arm_pose.translation.x = 1.0;

            // --8<-- [start:scene]
            viz::ViewerScene scene;
            scene.models.push_back({ moving.name, moving.model,
                collision ? viz::load_urdf_collision_geometry(moving.urdf_path, moving.model)
                          : viz::load_urdf_visual_geometry(moving.urdf_path, moving.model),
                moving_pose });
            scene.models.push_back({ "panda", arm.model,
                collision ? viz::load_urdf_collision_geometry(arm.urdf_path, arm.model)
                          : viz::load_urdf_visual_geometry(arm.urdf_path, arm.model),
                arm_pose });

            viz::VisualShape box;
            box.kind = viz::ShapeKind::Box;
            box.box_size = { 0.5, 0.5, 0.3 };
            box.has_color = true;
            box.color = { 0.9, 0.2, 0.05, 1.0 };
            auto box_pose = SE3<double>::identity();
            box_pose.translation.y = -0.45;
            box_pose.translation.z = 0.15;
            scene.objects.push_back({ "box", box_pose, { box } });

            viz::VisualShape cylinder;
            cylinder.kind = viz::ShapeKind::Cylinder;
            cylinder.radius = 0.16;
            cylinder.length = 0.6;
            cylinder.has_color = true;
            cylinder.color = { 0.1, 0.45, 0.95, 1.0 };
            auto cylinder_pose = SE3<double>::identity();
            cylinder_pose.translation.y = 0.45;
            cylinder_pose.translation.z = 0.3;
            scene.objects.push_back({ "cylinder", cylinder_pose, { cylinder } });

            viz::ViewerOptions options;
            options.port = port;
            viewer = std::make_unique<viz::Viewer>(std::move(scene), options);
            // --8<-- [end:scene]
            std::cout << "Viewer: open " << viewer->url() << " in a browser (waiting up to " << wait
                      << " s for a tab to connect)\n";
            const auto deadline = std::chrono::steady_clock::now()
                + std::chrono::milliseconds(static_cast<long>(wait * 1000));
            while (
                viewer->connected_clients() == 0 && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (viewer->connected_clients() > 0) {
                std::cout << "Viewer: tab connected, waiting for its meshes to load...\n";
                if (!viewer->wait_until_loaded(60.0)) {
                    std::cout << "Viewer: the page did not finish loading; continuing\n";
                }
            }
            viewer_start = std::chrono::steady_clock::now();
        }
#else
        if (viewer_enabled) {
            throw std::runtime_error(
                "this build has no viewer (configure with -DARTICULUS_BUILD_VIEWER=ON)");
        }
#endif
        args.finish();

        Vec moving_q(static_cast<std::size_t>(moving.model.nq()));
        Vec arm_q(static_cast<std::size_t>(arm.model.nq()));
        neutral(moving.model, moving_q.data());
        neutral(arm.model, arm_q.data());
        const double dt = 1.0 / 60.0;
        double worst_moving_violation = 0.0;
        double worst_arm_violation = 0.0;
        [[maybe_unused]] double last_viewer_time = -1.0;
        const int steps = static_cast<int>(seconds / dt);
        for (int step = 0; step <= steps; ++step) {
            const double t = step * dt;
            Vec moving_v(static_cast<std::size_t>(moving.model.nv()));
            Vec arm_v(static_cast<std::size_t>(arm.model.nv()));
            for (int i = 0; i < moving.model.nv(); ++i) {
                const double amp = (i < 6) ? (i == 5 ? 0.12 : 0.20) : 0.35;
                moving_v[static_cast<std::size_t>(i)]
                    = amp * std::sin(1.5707963267948966 * t + (i < 6 ? 0.0 : 0.31 * i));
            }
            for (int i = 0; i < arm.model.nv(); ++i) {
                arm_v[static_cast<std::size_t>(i)] = 0.30 * std::cos(0.8 * t + 0.23 * i + 0.5);
            }
            integrate(moving.model, moving_q.data(), moving_v.data(), dt, moving_q.data());
            integrate(arm.model, arm_q.data(), arm_v.data(), dt, arm_q.data());
            for (int i = 0; i < moving.model.nq(); ++i) {
                const std::size_t index = static_cast<std::size_t>(i);
                const double clamped = std::clamp(moving_q[index], moving.model.lower_q_limits()[i],
                    moving.model.upper_q_limits()[i]);
                worst_moving_violation
                    = std::max(worst_moving_violation, std::abs(moving_q[index] - clamped));
                moving_q[index] = clamped;
            }
            for (int i = 0; i < arm.model.nq(); ++i) {
                const std::size_t index = static_cast<std::size_t>(i);
                const double clamped = std::clamp(
                    arm_q[index], arm.model.lower_q_limits()[i], arm.model.upper_q_limits()[i]);
                worst_arm_violation
                    = std::max(worst_arm_violation, std::abs(arm_q[index] - clamped));
                arm_q[index] = clamped;
            }

#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
            if (viewer && t - last_viewer_time >= 1.0 / 60.0) {
                last_viewer_time = t;
                auto arm_pose = SE3<double>::identity();
                arm_pose.translation.x = 1.0;
                arm_pose.translation.y = 0.12 * std::sin(0.6 * t);
                auto box_pose = SE3<double>::identity();
                box_pose.translation.y = -0.45 + 0.1 * std::sin(0.9 * t);
                box_pose.translation.z = 0.15;
                // --8<-- [start:update]
                viz::Viewer::Update update;
                update.model_pose(1, arm_pose)
                    .model(0, moving_q)
                    .model(1, arm_q)
                    .object_pose(0, box_pose);
                viewer->apply(update);
                // --8<-- [end:update]
                std::this_thread::sleep_until(viewer_start
                    + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(t)));
            }
#endif
        }

        Report report;
        report.check(is_configuration_valid(moving.model, moving_q.data(), 1e-9),
            moving_name + " configuration is valid");
        report.check(
            is_configuration_valid(arm.model, arm_q.data(), 1e-9), "panda configuration is valid");
        report.check(
            std::all_of(moving_q.begin(), moving_q.end(), [](double x) { return std::isfinite(x); })
                && std::all_of(
                    arm_q.begin(), arm_q.end(), [](double x) { return std::isfinite(x); }),
            "both states stayed finite");
        std::printf("largest limit corrections: %s %.3g, panda %.3g\n", moving_name.c_str(),
            worst_moving_violation, worst_arm_violation);
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
