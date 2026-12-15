// Tutorial 10: looking at a robot in the browser viewer. Run from the repository root.
// --8<-- [start:open]
#include <articulus/articulus.hpp>
#include <articulus/viz/viewer.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char** argv)
{
    const double seconds = argc > 1 ? std::atof(argv[1]) : 30.0;
    const char* path = "assets/urdf/go2/go2.urdf";
    articulus::urdf::UrdfOptions urdf_options;
    urdf_options.free_floating_base = true;
    const auto model = articulus::urdf::load_file(path, urdf_options);

    articulus::viz::ViewerOptions options;
    options.port = 0; // any free port
    articulus::viz::Viewer viewer(
        model, articulus::viz::load_urdf_visual_geometry(path, model), options);
    std::printf("open %s\n", viewer.url().c_str());
    // --8<-- [end:open]

    // --8<-- [start:animate]
    std::vector<double> q(model.nq());
    articulus::neutral(model, q.data());
    q[6] = 0.35; // lift the base 35 cm (q[4..6] is its position)
    const auto start = std::chrono::steady_clock::now();
    for (double t = 0.0; t < seconds;) {
        t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        for (int leg = 0; leg < 4; ++leg) { // every leg's thigh and calf joints
            q[7 + 3 * leg + 1] = 0.9 + 0.3 * std::sin(2.0 * t + leg);
            q[7 + 3 * leg + 2] = -1.8 + 0.3 * std::sin(2.0 * t + leg);
        }
        viewer.update(q.data()); // cheap: call it every simulation step
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    // --8<-- [end:animate]

    // --8<-- [start:scene]
    const char* panda_path = "assets/urdf/panda/panda.urdf";
    articulus::urdf::UrdfOptions panda_options;
    panda_options.constrain_mimic_joints = true;
    const auto panda = articulus::urdf::load_file(panda_path, panda_options);
    const auto placed = [](double x, double y = 0.0, double z = 0.0) { // a pose in the world
        auto pose = articulus::SE3<double>::identity();
        pose.translation = { x, y, z };
        return pose;
    };

    articulus::viz::ViewerScene scene;
    scene.models.push_back({ "go2", model, articulus::viz::load_urdf_visual_geometry(path, model),
        placed(-1.0) }); // model 0
    scene.models.push_back({ "panda", panda,
        articulus::viz::load_urdf_visual_geometry(panda_path, panda), placed(1.0) }); // model 1
    articulus::viz::VisualShape box;
    box.kind = articulus::viz::ShapeKind::Box;
    box.box_size = { 0.5, 0.5, 0.3 };
    box.has_color = true;
    box.color = { 0.9, 0.2, 0.05, 1.0 };
    scene.objects.push_back({ "box", placed(0.0, -0.45, 0.15), { box } }); // object 0
    articulus::viz::Viewer scene_viewer(std::move(scene), options);
    std::printf("open %s\n", scene_viewer.url().c_str());

    std::vector<double> q_arm(panda.nq());
    articulus::neutral(panda, q_arm.data());
    const auto scene_start = std::chrono::steady_clock::now();
    for (double t = 0.0; t < seconds;) {
        t = std::chrono::duration<double>(std::chrono::steady_clock::now() - scene_start).count();
        q_arm[0] = std::sin(t); // swing the arm's first joint
        articulus::viz::Viewer::Update update; // one message for the whole scene
        update.model(0, q).model(1, q_arm); // each model's configuration, by index
        update.object_pose(0, placed(0.0, -0.45 + 0.1 * std::sin(t), 0.15)); // move the box
        scene_viewer.apply(update);
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    // --8<-- [end:scene]
}
