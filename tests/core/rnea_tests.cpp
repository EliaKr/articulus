#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_rnea
{

    void test_one_link_rnea()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            2.0, { 1.0, 0.0, 0.0 }, articulus::Mat3<T>::identity());
        model.add_body("link", 0, articulus::JointModel<T>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.0 } }, inertia);
        articulus::Workspace<T> workspace(model);

        const T q[] = { 0.0 };
        const T v[] = { 0.0 };
        const T a[] = { 0.0 };
        T tau[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a, tau);

        // The joint origin and COM together place the COM one metre along +X,
        // so gravity produces a +Y torque and the required actuator torque is
        // -Y.
        expect_near(tau[0], -19.62, 1e-10, "one-link gravity torque");

        const articulus::SpatialForce<T> external_forces[] = {
            { { 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 } },
            { { 0.0, 3.0, 0.0 }, { 0.0, 0.0, 0.0 } },
        };
        T tau_with_external_force[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a, external_forces, tau_with_external_force);
        expect_near(
            tau_with_external_force[0], -22.62, 1e-10, "one-link external torque contribution");

        T tau_with_null_external_forces[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a,
            static_cast<const articulus::SpatialForce<T>*>(nullptr), tau_with_null_external_forces);
        expect_near(
            tau_with_null_external_forces[0], tau[0], 1e-10, "null external forces change RNEA");
    }

    TestCases cases()
    {
        return {
            { "one_link_rnea", [] { test_one_link_rnea(); } },
        };
    }

} // namespace articulus_test::scalar_rnea
