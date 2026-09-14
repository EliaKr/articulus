#include <articulus/articulus.hpp>

#include <chrono>
#include <cmath>
#include <iostream>

int main()
{
    using T = double;
    articulus::Model<T> model;
    model.add_root();
    for (int i = 0; i < 7; ++i) {
        const articulus::Vec3<T> axis = (i % 2 == 0)
            ? articulus::Vec3<T>{0.0, 0.0, 1.0}
            : articulus::Vec3<T>{0.0, 1.0, 0.0};
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            1.0, {0.15, 0.0, 0.0}, articulus::Mat3<T>::identity() * 0.01);
        model.add_body(
            "link" + std::to_string(i), i, articulus::JointType::Revolute,
            articulus::SE3<T>{articulus::SO3<T>::identity(), {0.3, 0.0, 0.0}},
            axis, inertia);
    }

    articulus::SingleWorkspace<T> workspace(model);
    T q[7] = {0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7};
    T qd[7] = {0.2, 0.1, -0.3, 0.4, -0.1, 0.2, -0.2};
    T qdd[7] = {-0.2, 0.3, 0.1, -0.4, 0.2, 0.1, 0.3};
    T tau[7]{};

    constexpr int warmup = 1000;
    constexpr int iterations = 100000;
    for (int i = 0; i < warmup; ++i) {
        articulus::rnea(model, q, qd, qdd, tau, workspace);
    }

    const auto start = std::chrono::steady_clock::now();
    double checksum = 0.0;
    for (int i = 0; i < iterations; ++i) {
        articulus::rnea(model, q, qd, qdd, tau, workspace);
        checksum += tau[0];
    }
    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start)
                             .count();
    std::cout << "7-DOF scalar RNEA: " << (elapsed * 1e9 / iterations)
              << " ns/call, checksum=" << checksum << '\n';
}
