// Tutorial 2: configurations and velocities. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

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
    // --8<-- [end:setup]

    // --8<-- [start:neutral]
    std::vector<double> q(nq); // nq = 19
    articulus::neutral(model, q.data());
    tutorial::print(
        "base:", std::vector<double>(q.begin(), q.begin() + 7)); // (1, 0, 0, 0, 0, 0, 0)
    tutorial::print("joints:", std::vector<double>(q.begin() + 7, q.end())); // mid-range
    // --8<-- [end:neutral]

    // --8<-- [start:random]
    std::mt19937_64 rng(0);
    articulus::random_configuration(model, rng, q.data()); // within limits, unit quaternion
    tutorial::check("valid", articulus::is_configuration_valid(model, q.data()));
    std::printf("%.6f\n", std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])); // 1
    // --8<-- [end:random]

    // --8<-- [start:integrate]
    std::vector<double> v(nv, 0.0); // nv = 18
    v[2] = 1.0; // base angular velocity, in the base frame: 1 rad/s about z
    v[3] = 0.5; // base linear velocity, in the base frame: 0.5 m/s forward
    v[6] = 2.0; // FL hip joint, 2 rad/s

    const double dt = 0.01;
    std::vector<double> q_next(nq);
    articulus::integrate(model, q.data(), v.data(), dt, q_next.data()); // on each joint's manifold
    tutorial::check("still valid", articulus::is_configuration_valid(model, q_next.data()));
    // --8<-- [end:integrate]

    // --8<-- [start:difference]
    std::vector<double> v_back(nv), q_half(nq);
    articulus::difference(model, q.data(), q_next.data(), v_back.data()); // = v * dt
    for (double& x : v_back) {
        x /= dt; // the velocity that takes q to q_next in dt
    }
    tutorial::check("difference recovers v", tutorial::allclose(v_back, v));
    std::printf("distance %.6f\n", articulus::distance(model, q.data(), q_next.data()));
    articulus::interpolate(model, q.data(), q_next.data(), 0.5, q_half.data()); // halfway
    tutorial::check("halfway is valid", articulus::is_configuration_valid(model, q_half.data()));
    // --8<-- [end:difference]
    return tutorial::exit_code();
}
