#include "../support/test_runner.hpp"

namespace articulus_test::joint_dynamics
{
    TestCases cases();
}
namespace articulus_test::frame_kinematics
{
    TestCases cases();
}
namespace articulus_test::scalar_math
{
    TestCases cases();
}
namespace articulus_test::scalar_lie
{
    TestCases cases();
}
namespace articulus_test::scalar_model
{
    TestCases cases();
}
namespace articulus_test::scalar_configuration
{
    TestCases cases();
}
namespace articulus_test::scalar_kinematics
{
    TestCases cases();
}
namespace articulus_test::scalar_jacobian
{
    TestCases cases();
}
namespace articulus_test::scalar_coriolis
{
    TestCases cases();
}
namespace articulus_test::scalar_energy
{
    TestCases cases();
}
namespace articulus_test::scalar_contacts
{
    TestCases cases();
}
namespace articulus_test::scalar_constrained
{
    TestCases cases();
}
namespace articulus_test::scalar_centroidal
{
    TestCases cases();
}
namespace articulus_test::scalar_center_of_mass
{
    TestCases cases();
}
namespace articulus_test::scalar_rnea
{
    TestCases cases();
}
namespace articulus_test::scalar_aba
{
    TestCases cases();
}
namespace articulus_test::scalar_crba
{
    TestCases cases();
}
namespace articulus_test::scalar_derivatives
{
    TestCases cases();
}
namespace articulus_test::scalar_jvp
{
    TestCases cases();
}
namespace articulus_test::scalar_vjp
{
    TestCases cases();
}
namespace articulus_test::scalar_mimic
{
    TestCases cases();
}
namespace articulus_test::scalar_allocations
{
    TestCases cases();
}
namespace articulus_test::scalar_errors
{
    TestCases cases();
}
namespace articulus_test::parameter_derivatives
{
    TestCases cases();
}
namespace articulus_test::scalar_all_joints
{
    TestCases cases();
}
namespace articulus_test::scalar_physics
{
    TestCases cases();
}
namespace articulus_test::scalar_degenerate_models
{
    TestCases cases();
}

// Family names match the `<family>_tests.cpp` sources: CMake registers one CTest test per family.
int main(int argc, char** argv)
{
    return articulus_test::run_tests("articulus core tests",
        {
            { "joint_dynamics", &articulus_test::joint_dynamics::cases },
            { "frame_kinematics", &articulus_test::frame_kinematics::cases },
            { "math", &articulus_test::scalar_math::cases },
            { "lie", &articulus_test::scalar_lie::cases },
            { "model", &articulus_test::scalar_model::cases },
            { "configuration", &articulus_test::scalar_configuration::cases },
            { "kinematics", &articulus_test::scalar_kinematics::cases },
            { "jacobian", &articulus_test::scalar_jacobian::cases },
            { "center_of_mass", &articulus_test::scalar_center_of_mass::cases },
            { "coriolis", &articulus_test::scalar_coriolis::cases },
            { "energy", &articulus_test::scalar_energy::cases },
            { "contacts", &articulus_test::scalar_contacts::cases },
            { "constrained_dynamics", &articulus_test::scalar_constrained::cases },
            { "centroidal", &articulus_test::scalar_centroidal::cases },
            { "rnea", &articulus_test::scalar_rnea::cases },
            { "aba", &articulus_test::scalar_aba::cases },
            { "crba", &articulus_test::scalar_crba::cases },
            { "derivatives", &articulus_test::scalar_derivatives::cases },
            { "jvp", &articulus_test::scalar_jvp::cases },
            { "vjp", &articulus_test::scalar_vjp::cases },
            { "mimic", &articulus_test::scalar_mimic::cases },
            { "allocation", &articulus_test::scalar_allocations::cases },
            { "error", &articulus_test::scalar_errors::cases },
            { "parameter_derivatives", &articulus_test::parameter_derivatives::cases },
            { "all_joints", &articulus_test::scalar_all_joints::cases },
            { "physics", &articulus_test::scalar_physics::cases },
            { "degenerate_models", &articulus_test::scalar_degenerate_models::cases },
        },
        argc, argv);
}
