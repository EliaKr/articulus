#include "../support/test_runner.hpp"

namespace articulus_test::urdf_parser
{
    void run();
}
namespace articulus_test::urdf_model
{
    void run();
}
namespace articulus_test::urdf_kinematics
{
    void run();
}

int main()
{
    return articulus_test::run_tests("articulus URDF tests",
        {
            { "parser validation", &articulus_test::urdf_parser::run },
            { "model, limits, frames, and fixed-joint merge", &articulus_test::urdf_model::run },
            { "Go2 kinematics and RNEA", &articulus_test::urdf_kinematics::run },
        });
}
