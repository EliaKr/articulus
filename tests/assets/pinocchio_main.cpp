#include "../support/test_runner.hpp"

namespace articulus_test::assets_pinocchio
{
    void run();
}

int main()
{
    return articulus_test::run_tests("articulus asset Pinocchio comparison tests",
        {
            { "URDF asset comparisons", &articulus_test::assets_pinocchio::run },
        });
}
