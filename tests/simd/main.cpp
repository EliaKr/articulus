#include "../support/test_runner.hpp"

namespace articulus_test::simd_pack
{
    void run();
}
namespace articulus_test::simd_configuration
{
    void run();
}
namespace articulus_test::simd_kinematics
{
    void run();
}
namespace articulus_test::simd_rnea
{
    void run();
}
namespace articulus_test::simd_aba
{
    void run();
}
namespace articulus_test::simd_batch
{
    void run();
}
namespace articulus_test::simd_batch_sizes
{
    void run();
}

int main()
{
    return articulus_test::run_tests("articulus SIMD tests",
        {
            { "pack arithmetic and transcendental math", &articulus_test::simd_pack::run },
            { "configuration algorithms", &articulus_test::simd_configuration::run },
            { "kinematics", &articulus_test::simd_kinematics::run },
            { "RNEA", &articulus_test::simd_rnea::run },
            { "ABA", &articulus_test::simd_aba::run },
            { "batch facade and views", &articulus_test::simd_batch::run },
            { "batch-size boundaries", &articulus_test::simd_batch_sizes::run },
        });
}
