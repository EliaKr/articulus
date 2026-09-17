#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_dynamics
{
    void run();
}
namespace articulus_test::pinocchio_kinematics
{
    void run();
}
namespace articulus_test::pinocchio_manifold
{
    void run();
}

int main()
{
    return articulus_test::run_tests("articulus Pinocchio comparison tests",
        {
            { "random scalar-chain dynamics", &articulus_test::pinocchio_dynamics::run },
            { "Go2 kinematics and dynamics", &articulus_test::pinocchio_kinematics::run },
            { "manifold and SE(3) logarithms", &articulus_test::pinocchio_manifold::run },
        });
}
