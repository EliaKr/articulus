// Tutorial 1: models, URDF, and MJCF loading. Run from the repository root.
// --8<-- [start:load]
#include <articulus/articulus.hpp>

#include <cstdio>
#include <string>

int main()
{
    // 1. Load a quadruped from URDF: Go2's URDF has no floating joint, so ask for an SE(3) base.
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const articulus::Model<double> model
        = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    // --8<-- [end:load]

    // --8<-- [start:load_mjcf]
    // 2. Load a 6-DoF arm from MuJoCo XML (MJCF): UR5e is fixed-base and defines <site> frames
    //    and <actuator> effort limits directly in the XML.
    const articulus::Model<double> arm = articulus::mjcf::load_file("assets/mjcf/ur5e/ur5e.xml");
    std::printf("UR5e: bodies = %d, nq = %d, nv = %d, mass = %.3f kg\n", arm.num_bodies(), arm.nq(),
        arm.nv(), articulus::total_mass(arm));
    std::printf("UR5e effort limits:");
    for (double eff : arm.effort_limits()) {
        std::printf(" %.1f", eff);
    }
    std::printf("\n");
    // --8<-- [end:load_mjcf]

    // --8<-- [start:inspect]
    std::printf("configuration size nq = %d\n", model.nq()); // 7 (base) + 12 joints
    std::printf("velocity size nv = %d\n", model.nv()); // 6 (base twist) + 12 joints
    std::printf("mass: %.3f kg\n", articulus::total_mass(model));
    const articulus::Vec3<double>& g = model.gravity();
    std::printf("gravity: (%.2f, %.2f, %.2f)\n", g.x, g.y, g.z);

    for (int body = 0; body < model.num_bodies(); ++body) {
        std::printf("body %2d %-10s q[%d] v[%d]\n", body, model.body_name(body).c_str(),
            model.q_index()[body], model.v_index()[body]);
    }
    // --8<-- [end:inspect]

    // --8<-- [start:frames]
    // Fixed links are merged into their parents and kept as frames, together with one frame per
    // visual and collision geometry ("FL_calf::collision[0]").
    std::printf("frames:");
    for (int frame = 0; frame < model.num_frames(); ++frame) {
        const std::string& name = model.frame_name(frame);
        if (name.find("::") == std::string::npos) {
            std::printf(" %s", name.c_str());
        }
    }
    std::printf("\n");
    const int foot = model.frame_index("FL_foot");
    const int ee = arm.frame_index("attachment_site");
    std::printf("FL_foot is frame %d; UR5e attachment_site is frame %d\n", foot, ee);
    // --8<-- [end:frames]

    // --8<-- [start:build]
    articulus::Model<double> pendulum;
    pendulum.add_root(); // body 0, the fixed world
    const auto link = articulus::SpatialInertia<double>::from_com(
        1.0, { 0.0, 0.0, -0.5 }, articulus::Mat3<double>::identity() * 0.01);
    const int upper
        = pendulum.add_body("upper", 0, articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<double>::identity(), link);
    auto below = articulus::SE3<double>::identity();
    below.translation.z = -1.0; // the second joint hangs 1 m lower
    const int lower = pendulum.add_body(
        "lower", upper, articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }), below, link);
    pendulum.add_frame("tip", lower, below);
    std::printf("pendulum: nq = %d, nv = %d\n", pendulum.nq(), pendulum.nv());
    // --8<-- [end:build]
}
