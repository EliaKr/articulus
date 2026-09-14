#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

void expect(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class T>
void expect_near(T actual, T expected, T tolerance, const char* message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
}

void test_spatial_math() {
    using T = double;
    const articulus::Vec3<T> a{1.0, 2.0, 3.0};
    const articulus::Vec3<T> b{-2.0, 1.0, 4.0};
    const auto c = a.cross(b);
    expect_near(c.x, 5.0, 1e-12, "Vec3 cross x");
    expect_near(c.y, -10.0, 1e-12, "Vec3 cross y");
    expect_near(c.z, 5.0, 1e-12, "Vec3 cross z");

    const auto R = articulus::SO3<T>::exp({0.2, -0.1, 0.3});
    const auto recovered = R.log();
    expect_near(recovered.x, 0.2, 1e-10, "SO3 log x");
    expect_near(recovered.y, -0.1, 1e-10, "SO3 log y");
    expect_near(recovered.z, 0.3, 1e-10, "SO3 log z");

    const articulus::SE3<T> pose{R, {1.0, 2.0, -0.5}};
    const auto pose_recovered = articulus::SE3<T>::exp(pose.log());
    const auto error = pose_recovered.inverse() * pose;
    expect_near(error.translation.norm(), 0.0, 1e-10, "SE3 exp/log translation");
    expect_near(error.rotation.log().norm(), 0.0, 1e-10, "SE3 exp/log rotation");

    const auto point = pose.act({0.5, -1.0, 2.0});
    const auto point_recovered = pose.inverse().act(point);
    expect_near((point_recovered - articulus::Vec3<T>{0.5, -1.0, 2.0}).norm(), 0.0, 1e-10,
                "SE3 inverse");

    const articulus::SpatialTransform<T> transform =
        articulus::SpatialTransform<T>::from_pose(pose);
    const articulus::SpatialForce<T> child_force{{0.7, -0.4, 0.2}, {-1.0, 0.5, 0.3}};
    const auto parent_force = transform.apply_force_to_parent(child_force);
    const auto expected_force = pose.rotation.matrix() * child_force.force;
    const auto expected_torque = pose.rotation.matrix() * child_force.torque
                               + pose.translation.cross(expected_force);
    expect_near((parent_force.force - expected_force).norm(), 0.0, 1e-12,
                "Spatial force transform force");
    expect_near((parent_force.torque - expected_torque).norm(), 0.0, 1e-12,
                "Spatial force transform torque");
}

void test_one_link_rnea() {
    using T = double;
    articulus::Model<T> model;
    model.add_root();
    const auto inertia = articulus::SpatialInertia<T>::from_com(
        2.0, {1.0, 0.0, 0.0}, articulus::Mat3<T>::identity());
    model.add_body(
        "link", 0, articulus::JointType::Revolute,
        articulus::SE3<T>{articulus::SO3<T>::identity(), {0.3, 0.0, 0.0}},
        {0.0, 1.0, 0.0}, inertia);
    articulus::SingleWorkspace<T> workspace(model);

    const T q[] = {0.0};
    const T qd[] = {0.0};
    const T qdd[] = {0.0};
    T tau[] = {0.0};
    articulus::rnea(model, q, qd, qdd, tau, workspace);

    // The joint origin and COM together place the COM one metre along +X, so
    // gravity produces a +Y torque and the required actuator torque is -Y.
    expect_near(tau[0], -19.62, 1e-10, "one-link gravity torque");
}

void test_float_and_batch_types() {
    articulus::Model<double> double_model;
    double_model.add_root();
    double_model.add_body(
        "link", 0, articulus::JointType::Revolute,
        articulus::SE3<double>::identity(), {0.0, 0.0, 1.0});
    const articulus::Model<float> model = double_model.cast<float>();
    model.view();

    articulus::Model<float> direct_model;
    direct_model.add_root();
    direct_model.add_body(
        "link", 0, articulus::JointType::Revolute,
        articulus::SE3<float>::identity(), {0.0F, 0.0F, 1.0F});
    articulus::BatchState<float> state(direct_model, 4);
    state.q_at(0)[2] = 0.25F;
    articulus::SingleWorkspace<float> workspace(direct_model);
    const float q[] = {0.25F};
    const float qd[] = {0.0F};
    const float qdd[] = {0.0F};
    float tau[] = {0.0F};
    articulus::rnea(model, q, qd, qdd, tau, workspace);
    expect(std::isfinite(tau[0]), "float RNEA");
}

} // namespace

int main() {
    try {
        test_spatial_math();
        test_one_link_rnea();
        test_float_and_batch_types();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "articulus core tests passed\n";
    return EXIT_SUCCESS;
}
