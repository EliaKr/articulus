#include "../../support/test_runner.hpp"

namespace articulus_test::property_manifold
{
    void run();
}
namespace articulus_test::property_algorithm
{
    void run();
}

int main()
{
    return articulus_test::run_tests("articulus core property tests",
        {
            { "manifolds and spatial identities", &articulus_test::property_manifold::run },
            { "model algorithms and edge cases", &articulus_test::property_algorithm::run },
        });
}
