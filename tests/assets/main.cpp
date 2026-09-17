#include "../support/test_runner.hpp"

namespace articulus_test::assets_algorithm
{
    void run();
}

int main()
{
    return articulus_test::run_tests("articulus asset tests",
        {
            { "URDF asset algorithms", &articulus_test::assets_algorithm::run },
        });
}
