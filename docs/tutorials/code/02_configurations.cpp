// Tutorial 2: configurations and velocities. Run from the repository root.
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

    // --8<-- [start:neutral]
    std::vector<double> q(nq);
    articulus::neutral(model, q.data()); // base (1, 0, 0, 0, 0, 0, 0), joints mid-range
    // --8<-- [end:neutral]

    // --8<-- [start:random]
    std::mt19937_64 rng(0);
    articulus::random_configuration(model, rng, q.data()); // within limits, unit quaternion
    std::printf("valid: %d\n", articulus::is_configuration_valid(model, q.data()));
    // --8<-- [end:random]

    // --8<-- [start:integrate]
    std::vector<double> v(nv, 0.0);
    v[2] = 1.0; // base angular velocity about z, in the base frame
    v[3] = 0.5; // base linear velocity along x, in the base frame
    v[6] = 2.0; // FL hip joint
    const double dt = 0.01;
    std::vector<double> q_next(nq);
    articulus::integrate(model, q.data(), v.data(), dt, q_next.data());
    // --8<-- [end:integrate]

    // --8<-- [start:difference]
    std::vector<double> v_back(nv), q_half(nq);
    articulus::difference(model, q.data(), q_next.data(), v_back.data()); // = v * dt
    articulus::interpolate(model, q.data(), q_next.data(), 0.5, q_half.data());
    const double d = articulus::distance(model, q.data(), q_next.data());
    // --8<-- [end:difference]

    double error = 0.0;
    for (int i = 0; i < nv; ++i) {
        error = std::fmax(error, std::fabs(v_back[i] / dt - v[i]));
    }
    std::printf("difference recovers v: %d, distance %.6f\n", error < 1e-10, d);
    return error < 1e-10 ? 0 : 1;
}
