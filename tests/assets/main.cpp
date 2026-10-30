#include "../support/test_runner.hpp"

namespace articulus_test::scalar_asset
{
    TestCases cases();
}

// Family names match the `<family>_tests.cpp` sources: CMake registers one CTest test per family.
int main(int argc, char** argv)
{
    return articulus_test::run_tests("articulus asset tests",
        {
            { "asset", &articulus_test::scalar_asset::cases },
        },
        argc, argv);
}
