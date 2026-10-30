#include "../support/test_runner.hpp"

namespace articulus_test::urdf_parser
{
    TestCases cases();
}
namespace articulus_test::urdf_model
{
    TestCases cases();
}

// Family names match the `<family>_tests.cpp` sources: CMake registers one CTest test per family.
int main(int argc, char** argv)
{
    return articulus_test::run_tests("articulus URDF tests",
        {
            { "parser", &articulus_test::urdf_parser::cases },
            { "model", &articulus_test::urdf_model::cases },
        },
        argc, argv);
}
