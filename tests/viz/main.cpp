#include "../support/test_runner.hpp"

namespace articulus_test::viz_viewer
{
    TestCases cases();
}

int main(int argc, char** argv)
{
    return articulus_test::run_tests("articulus viewer tests",
        {
            { "viewer", &articulus_test::viz_viewer::cases },
        },
        argc, argv);
}
