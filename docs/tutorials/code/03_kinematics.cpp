// Tutorial 3: kinematics, frames and Jacobians. Run from the repository root.
#include <articulus/articulus.hpp>

#include <cmath>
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
    std::vector<double> q(nq), v(nv);
    articulus::random_configuration(model, rng, q.data());
    for (double& x : v) {
        x = normal(rng);
    }

    // --8<-- [start:poses]
    articulus::Workspace<double> workspace(model); // scratch and cached results, reused
    std::vector<articulus::SE3<double>> bodies(model.num_bodies()), frames(model.num_frames());
    articulus::forward_frame_kinematics(model, workspace, q.data(), bodies.data(), frames.data());
    const int foot = model.frame_index("FL_foot");
    const articulus::Vec3<double> p = frames[foot].translation; // world position of the frame
    // --8<-- [end:poses]
    std::printf("FL_foot at (%.3f, %.3f, %.3f)\n", p.x, p.y, p.z);

    // --8<-- [start:velocity]
    articulus::forward_velocities(model, workspace, q.data(), v.data());
    const articulus::SpatialMotion<double> foot_velocity = articulus::frame_velocity(
        model, workspace, foot, articulus::ReferenceFrame::LocalWorldAligned);
    // --8<-- [end:velocity]

    // --8<-- [start:jacobian]
    std::vector<double> J(6 * nv); // column-major: J[6 * column + row], rows (angular, linear)
    articulus::frame_jacobian(model, workspace, q.data(), foot, J.data(),
        articulus::ReferenceFrame::LocalWorldAligned);
    // --8<-- [end:jacobian]

    double error = 0.0;
    const double expected[6] = { foot_velocity.angular.x, foot_velocity.angular.y,
        foot_velocity.angular.z, foot_velocity.linear.x, foot_velocity.linear.y,
        foot_velocity.linear.z };
    for (int row = 0; row < 6; ++row) {
        double Jv = 0.0;
        for (int column = 0; column < nv; ++column) {
            Jv += J[6 * column + row] * v[column];
        }
        error = std::fmax(error, std::fabs(Jv - expected[row]));
    }
    std::printf("J v equals the frame velocity: %d\n", error < 1e-10);

    // --8<-- [start:com]
    articulus::Vec3<double> com, vcom;
    articulus::center_of_mass(model, workspace, q.data(), v.data(), &com, &vcom);
    std::vector<double> Jcom(3 * nv);
    articulus::center_of_mass_jacobian(model, workspace, q.data(), Jcom.data());
    // --8<-- [end:com]

    // --8<-- [start:workspace]
    articulus::forward_kinematics(model, workspace, q.data()); // poses, kept in the workspace
    articulus::compute_jacobians(model, workspace);             // every joint's column, kept too
    for (const char* name : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
        articulus::frame_jacobian(model, workspace, model.frame_index(name), J.data(),
            articulus::ReferenceFrame::LocalWorldAligned); // only this foot's support path
    }
    // --8<-- [end:workspace]
    return error < 1e-10 ? 0 : 1;
}
