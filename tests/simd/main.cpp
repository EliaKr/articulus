#include "../support/test_runner.hpp"

namespace articulus_test::simd_center_of_mass
{
    void run();
}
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
namespace articulus_test::simd_axis_specialization
{
    void run();
}
namespace articulus_test::simd_jacobian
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
namespace articulus_test::simd_crba
{
    void run();
}
namespace articulus_test::simd_derivatives
{
    void run();
}
namespace articulus_test::simd_jvp
{
    void run();
}
namespace articulus_test::simd_vjp
{
    void run();
}
namespace articulus_test::simd_mimic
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
namespace articulus_test::simd_errors
{
    void run();
}
namespace articulus_test::simd_allocations
{
    void run();
}
#if defined(ARTICULUS_SIMD_HAS_URDF_ASSETS)
namespace articulus_test::simd_assets
{
    void run();
}
#endif

int main()
{
    return articulus_test::run_tests("articulus SIMD tests",
        {
            { "pack arithmetic and transcendental math", &articulus_test::simd_pack::run },
            { "configuration algorithms", &articulus_test::simd_configuration::run },
            { "kinematics", &articulus_test::simd_kinematics::run },
            { "axis specialization", &articulus_test::simd_axis_specialization::run },
            { "center of mass", &articulus_test::simd_center_of_mass::run },
            { "Jacobians", &articulus_test::simd_jacobian::run },
            { "RNEA", &articulus_test::simd_rnea::run },
            { "ABA", &articulus_test::simd_aba::run },
            { "CRBA", &articulus_test::simd_crba::run },
            { "derivatives", &articulus_test::simd_derivatives::run },
            { "JVP", &articulus_test::simd_jvp::run },
            { "VJP", &articulus_test::simd_vjp::run },
            { "mimic joints", &articulus_test::simd_mimic::run },
            { "batch facade and views", &articulus_test::simd_batch::run },
            { "batch-size boundaries", &articulus_test::simd_batch_sizes::run },
            { "error and input validation", &articulus_test::simd_errors::run },
            { "algorithm calls do not allocate", &articulus_test::simd_allocations::run },
#if defined(ARTICULUS_SIMD_HAS_URDF_ASSETS)
            { "representative URDF assets", &articulus_test::simd_assets::run },
#endif
        });
}
