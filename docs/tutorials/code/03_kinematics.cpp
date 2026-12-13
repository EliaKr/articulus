// Tutorial 3: kinematics, frames and Jacobians. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

#include <articulus/articulus.hpp>

#include <cstdio>
#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nq = model.nq(), nv = model.nv();
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal;
    std::vector<double> q(nq), v(nv), a(nv);
    articulus::random_configuration(model, rng, q.data());
    for (double& x : v) {
        x = normal(rng);
    }
    for (double& x : a) {
        x = normal(rng);
    }
    // --8<-- [end:setup]

    // --8<-- [start:poses]
    articulus::Workspace<double> workspace(model); // scratch and cached results, reused
    std::vector<articulus::SE3<double>> bodies(model.num_bodies()), frames(model.num_frames());
    articulus::forward_frame_kinematics(model, workspace, q.data(), bodies.data(), frames.data());
    const int foot = model.frame_index("FL_foot");
    const articulus::SE3<double>& pose = frames[foot]; // the frame's pose in the world
    tutorial::print("FL_foot is at", pose.translation); // world position of the frame
    const articulus::Mat3<double>& R = pose.rotation.rotation; // its axes, as columns
    std::printf("its z axis points along (%.3f, %.3f, %.3f)\n", R(0, 2), R(1, 2), R(2, 2));
    // --8<-- [end:poses]

    // --8<-- [start:velocity]
    articulus::forward_velocities(model, workspace, q.data(), v.data());
    const articulus::SpatialMotion<double> velocity = articulus::frame_velocity(
        model, workspace, foot, articulus::ReferenceFrame::LocalWorldAligned);
    tutorial::print("FL_foot angular velocity", velocity.angular); // rad/s, world axes
    tutorial::print("FL_foot linear velocity", velocity.linear); // m/s of the foot's origin
    // --8<-- [end:velocity]

    // --8<-- [start:accelerations]
    std::vector<articulus::SpatialMotion<double>> body_acc(model.num_bodies());
    articulus::forward_accelerations(model, workspace, q.data(), v.data(), a.data(),
        body_acc.data(), articulus::ReferenceFrame::LocalWorldAligned);
    const articulus::SpatialMotion<double> acceleration = articulus::frame_acceleration(
        model, workspace, foot, articulus::ReferenceFrame::LocalWorldAligned);
    tutorial::print("FL_foot angular acceleration", acceleration.angular); // rad/s^2, world axes
    tutorial::print(
        "FL_foot linear acceleration", acceleration.linear); // spatial linear acceleration
    // --8<-- [end:accelerations]

    // --8<-- [start:jacobian]
    std::vector<double> J(6 * nv); // column-major: J[6 * column + row], rows (angular, linear)
    articulus::frame_jacobian(
        model, workspace, q.data(), foot, J.data(), articulus::ReferenceFrame::LocalWorldAligned);
    // J v is the frame's velocity: (angular, linear), the rows of J
    tutorial::check(
        "J v", tutorial::allclose(tutorial::times_columns(J, v), tutorial::to_vector(velocity)));
    // --8<-- [end:jacobian]

    // --8<-- [start:com]
    articulus::Vec3<double> com, vcom; // world frame
    articulus::center_of_mass(model, workspace, q.data(), v.data(), &com, &vcom);
    std::vector<double> Jcom(3 * nv); // column-major too: Jcom[3 * column + row]
    articulus::center_of_mass_jacobian(model, workspace, q.data(), Jcom.data());
    tutorial::check(
        "Jcom v", tutorial::allclose(tutorial::times_columns(Jcom, v), { vcom.x, vcom.y, vcom.z }));
    // --8<-- [end:com]

    // --8<-- [start:workspace]
    articulus::forward_kinematics(model, workspace, q.data()); // poses, kept in the workspace
    articulus::compute_jacobians(model, workspace); // every joint's column, kept too
    std::vector<std::vector<double>> J_feet;
    for (const char* name : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
        J_feet.emplace_back(6 * nv);
        articulus::frame_jacobian(model, workspace, model.frame_index(name), J_feet.back().data(),
            articulus::ReferenceFrame::LocalWorldAligned); // only this foot's support path
    }
    tutorial::check("same Jacobian", tutorial::allclose(J_feet[0], J)); // at a fraction of the cost
    // --8<-- [end:workspace]
    return tutorial::exit_code();
}
