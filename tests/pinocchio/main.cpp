#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_lie
{
    TestCases cases();
}
namespace articulus_test::pinocchio_configuration
{
    TestCases cases();
}
namespace articulus_test::pinocchio_kinematics
{
    TestCases cases();
}
namespace articulus_test::pinocchio_coriolis_centroidal
{
    TestCases cases();
}
namespace articulus_test::pinocchio_center_of_mass
{
    TestCases cases();
}
namespace articulus_test::pinocchio_dynamics
{
    TestCases cases();
}
namespace articulus_test::pinocchio_constrained
{
    TestCases cases();
}
namespace articulus_test::pinocchio_contacts
{
    TestCases cases();
}
#if defined(ARTICULUS_PINOCCHIO_HAS_URDF_ASSETS)
namespace articulus_test::pinocchio_asset
{
    TestCases cases();
}
#endif

// Family names match the `<family>_tests.cpp` sources: CMake registers one CTest test per family.
int main(int argc, char** argv)
{
    return articulus_test::run_tests("articulus Pinocchio comparison tests",
        {
            { "lie", &articulus_test::pinocchio_lie::cases },
            { "configuration", &articulus_test::pinocchio_configuration::cases },
            { "kinematics", &articulus_test::pinocchio_kinematics::cases },
            { "center_of_mass", &articulus_test::pinocchio_center_of_mass::cases },
            { "coriolis_centroidal", &articulus_test::pinocchio_coriolis_centroidal::cases },
            { "dynamics", &articulus_test::pinocchio_dynamics::cases },
            { "contacts", &articulus_test::pinocchio_contacts::cases },
            { "constrained_dynamics", &articulus_test::pinocchio_constrained::cases },
#if defined(ARTICULUS_PINOCCHIO_HAS_URDF_ASSETS)
            { "asset", &articulus_test::pinocchio_asset::cases },
#endif
        },
        argc, argv);
}
