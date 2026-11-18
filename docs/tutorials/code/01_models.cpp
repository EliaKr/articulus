// Tutorial 1: models and URDF loading. Run from the repository root.
// --8<-- [start:load]
#include <articulus/articulus.hpp>

#include <cstdio>

int main()
{
    // Go2's URDF has no floating joint (the simulator adds one): ask for an SE(3) base.
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const articulus::Model<double> model
        = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    // --8<-- [end:load]

    // --8<-- [start:inspect]
    std::printf("nq = %d, nv = %d, %d bodies, %d frames, %.3f kg\n", model.nq(), model.nv(),
        model.num_bodies(), model.num_frames(), articulus::total_mass(model));
    for (int body = 0; body < model.num_bodies(); ++body) {
        std::printf("body %2d %-10s q[%d] v[%d]\n", body, model.body_name(body).c_str(),
            model.q_index()[body], model.v_index()[body]);
    }
    const int foot = model.frame_index("FL_foot");
    // --8<-- [end:inspect]
    (void)foot;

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
