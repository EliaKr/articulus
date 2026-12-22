#include "../support/test_runner.hpp"

#include <cuda_runtime_api.h>

#include <cstring>
#include <iostream>

articulus_test::TestCases cuda_lie_cases();
articulus_test::TestCases cuda_model_cases();
articulus_test::TestCases cuda_configuration_cases();
articulus_test::TestCases cuda_kinematics_cases();
articulus_test::TestCases cuda_jacobian_cases();
articulus_test::TestCases cuda_center_of_mass_cases();
articulus_test::TestCases cuda_coriolis_centroidal_cases();
articulus_test::TestCases cuda_contacts_cases();
articulus_test::TestCases cuda_constrained_cases();
articulus_test::TestCases cuda_rnea_cases();
articulus_test::TestCases cuda_aba_cases();
articulus_test::TestCases cuda_crba_cases();
articulus_test::TestCases cuda_derivatives_cases();
articulus_test::TestCases cuda_jvp_cases();
articulus_test::TestCases cuda_vjp_cases();
articulus_test::TestCases cuda_parameters_cases();
articulus_test::TestCases cuda_frame_kinematics_cases();
articulus_test::TestCases cuda_batch_cases();
articulus_test::TestCases cuda_error_cases();
articulus_test::TestCases cuda_regime_cases();
articulus_test::TestCases cuda_physics_cases();
articulus_test::TestCases cuda_degenerate_models_cases();
articulus_test::TestCases cuda_all_joints_cases();
#if defined(ARTICULUS_CUDA_HAS_URDF_ASSETS)
articulus_test::TestCases cuda_asset_cases();
#endif

// Family names match the `<family>_tests.cu` sources: CMake registers one CTest test per family.
int main(int argc, char** argv)
{
    const bool list_only = argc > 1 && std::strcmp(argv[1], "--list") == 0;
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (!list_only && (device_status != cudaSuccess || device_count == 0)) {
        std::cerr << "CUDA device unavailable; skipping\n";
        return 77;
    }

    return articulus_test::run_tests("articulus CUDA tests",
        {
            { "lie", &cuda_lie_cases },
            { "model", &cuda_model_cases },
            { "configuration", &cuda_configuration_cases },
            { "kinematics", &cuda_kinematics_cases },
            { "jacobian", &cuda_jacobian_cases },
            { "center_of_mass", &cuda_center_of_mass_cases },
            { "coriolis_centroidal", &cuda_coriolis_centroidal_cases },
            { "contacts", &cuda_contacts_cases },
            { "constrained_dynamics", &cuda_constrained_cases },
            { "rnea", &cuda_rnea_cases },
            { "aba", &cuda_aba_cases },
            { "crba", &cuda_crba_cases },
            { "derivatives", &cuda_derivatives_cases },
            { "jvp", &cuda_jvp_cases },
            { "vjp", &cuda_vjp_cases },
            { "parameters", &cuda_parameters_cases },
            { "frame_kinematics", &cuda_frame_kinematics_cases },
            { "batch", &cuda_batch_cases },
            { "error", &cuda_error_cases },
            { "regime", &cuda_regime_cases },
            { "physics", &cuda_physics_cases },
            { "degenerate_models", &cuda_degenerate_models_cases },
            { "all_joints", &cuda_all_joints_cases },
#if defined(ARTICULUS_CUDA_HAS_URDF_ASSETS)
            { "asset", &cuda_asset_cases },
#endif
        },
        argc, argv);
}
