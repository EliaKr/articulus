#include "../support/test_runner.hpp"

namespace articulus_test::simd_pack
{
    TestCases cases();
}
namespace articulus_test::simd_configuration
{
    TestCases cases();
}
namespace articulus_test::simd_kinematics
{
    TestCases cases();
}
namespace articulus_test::simd_jacobian
{
    TestCases cases();
}
namespace articulus_test::simd_coriolis_centroidal
{
    TestCases cases();
}
namespace articulus_test::simd_contacts
{
    TestCases cases();
}
namespace articulus_test::simd_constrained
{
    TestCases cases();
}
namespace articulus_test::simd_center_of_mass
{
    TestCases cases();
}
namespace articulus_test::simd_rnea
{
    TestCases cases();
}
namespace articulus_test::simd_aba
{
    TestCases cases();
}
namespace articulus_test::simd_crba
{
    TestCases cases();
}
namespace articulus_test::simd_derivatives
{
    TestCases cases();
}
namespace articulus_test::simd_jvp
{
    TestCases cases();
}
namespace articulus_test::simd_vjp
{
    TestCases cases();
}
namespace articulus_test::simd_parameters
{
    TestCases cases();
}
namespace articulus_test::simd_step
{
    TestCases cases();
}
namespace articulus_test::simd_thread_team
{
    TestCases cases();
}
namespace articulus_test::simd_frame_kinematics
{
    TestCases cases();
}
namespace articulus_test::simd_batch
{
    TestCases cases();
}
namespace articulus_test::simd_allocations
{
    TestCases cases();
}
namespace articulus_test::simd_errors
{
    TestCases cases();
}
namespace articulus_test::simd_umbrella_header
{
    TestCases cases();
}
namespace articulus_test::simd_all_joints
{
    TestCases cases();
}
namespace articulus_test::simd_physics
{
    TestCases cases();
}
namespace articulus_test::simd_degenerate_models
{
    TestCases cases();
}
#if defined(ARTICULUS_SIMD_HAS_URDF_ASSETS)
namespace articulus_test::simd_assets
{
    TestCases cases();
}
#endif

// Family names match the `<family>_tests.cpp` sources: CMake registers one CTest test per family.
int main(int argc, char** argv)
{
    return articulus_test::run_tests("articulus SIMD tests",
        {
            { "pack", &articulus_test::simd_pack::cases },
            { "configuration", &articulus_test::simd_configuration::cases },
            { "kinematics", &articulus_test::simd_kinematics::cases },
            { "jacobian", &articulus_test::simd_jacobian::cases },
            { "center_of_mass", &articulus_test::simd_center_of_mass::cases },
            { "coriolis_centroidal", &articulus_test::simd_coriolis_centroidal::cases },
            { "contacts", &articulus_test::simd_contacts::cases },
            { "constrained_dynamics", &articulus_test::simd_constrained::cases },
            { "rnea", &articulus_test::simd_rnea::cases },
            { "aba", &articulus_test::simd_aba::cases },
            { "crba", &articulus_test::simd_crba::cases },
            { "derivatives", &articulus_test::simd_derivatives::cases },
            { "jvp", &articulus_test::simd_jvp::cases },
            { "vjp", &articulus_test::simd_vjp::cases },
            { "parameters", &articulus_test::simd_parameters::cases },
            { "step", &articulus_test::simd_step::cases },
            { "thread_team", &articulus_test::simd_thread_team::cases },
            { "frame_kinematics", &articulus_test::simd_frame_kinematics::cases },
            { "batch", &articulus_test::simd_batch::cases },
            { "allocation", &articulus_test::simd_allocations::cases },
            { "error", &articulus_test::simd_errors::cases },
            { "umbrella_header", &articulus_test::simd_umbrella_header::cases },
            { "all_joints", &articulus_test::simd_all_joints::cases },
            { "physics", &articulus_test::simd_physics::cases },
            { "degenerate_models", &articulus_test::simd_degenerate_models::cases },
#if defined(ARTICULUS_SIMD_HAS_URDF_ASSETS)
            { "asset", &articulus_test::simd_assets::cases },
#endif
        },
        argc, argv);
}
