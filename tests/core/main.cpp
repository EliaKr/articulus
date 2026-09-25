#include "../support/test_runner.hpp"

namespace articulus_test::scalar_spatial
{
    void run();
}
namespace articulus_test::scalar_model
{
    void run();
}
namespace articulus_test::scalar_rnea
{
    void run();
}
namespace articulus_test::scalar_kinematics
{
    void run();
}
namespace articulus_test::scalar_jacobian
{
    void run();
}
namespace articulus_test::scalar_center_of_mass
{
    void run();
}
namespace articulus_test::scalar_mimic
{
    void run();
}
namespace articulus_test::scalar_aba
{
    void run();
}
namespace articulus_test::scalar_crba
{
    void run();
}
namespace articulus_test::scalar_configuration
{
    void run();
}
namespace articulus_test::scalar_errors
{
    void run();
}
namespace articulus_test::scalar_allocations
{
    void run();
}

int main()
{
    return articulus_test::run_tests("articulus core tests",
        {
            { "spatial", &articulus_test::scalar_spatial::run },
            { "model", &articulus_test::scalar_model::run },
            { "RNEA", &articulus_test::scalar_rnea::run },
            { "kinematics", &articulus_test::scalar_kinematics::run },
            { "Jacobians", &articulus_test::scalar_jacobian::run },
            { "center of mass", &articulus_test::scalar_center_of_mass::run },
            { "mimic joints", &articulus_test::scalar_mimic::run },
            { "ABA", &articulus_test::scalar_aba::run },
            { "CRBA", &articulus_test::scalar_crba::run },
            { "configuration", &articulus_test::scalar_configuration::run },
            { "error and input validation", &articulus_test::scalar_errors::run },
            { "algorithm calls do not allocate", &articulus_test::scalar_allocations::run },
        });
}
