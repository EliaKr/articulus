#include "../support/test_runner.hpp"

#include <cuda_runtime_api.h>

#include <iostream>

void run_cuda_manifold_tests();
void run_cuda_center_of_mass_tests();
void run_cuda_jacobian_tests();
void run_cuda_configuration_tests();
void run_cuda_aba_tests();
void run_cuda_crba_tests();
void run_cuda_derivatives_tests();
void run_cuda_jvp_tests();
void run_cuda_vjp_tests();
void run_cuda_mimic_tests();
void run_cuda_model_tests();
void run_cuda_kinematics_tests();
void run_cuda_axis_specialization_tests();
void run_cuda_rnea_tests();
void run_cuda_batch_size_tests();
void run_cuda_error_tests();
#if defined(ARTICULUS_CUDA_HAS_URDF_ASSETS)
void run_cuda_asset_tests();
#endif

int main()
{
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        std::cerr << "CUDA device unavailable; skipping\n";
        return 77;
    }

    return articulus_test::run_tests("articulus CUDA tests",
        {
            { "manifold", &run_cuda_manifold_tests },
            { "center of mass", &run_cuda_center_of_mass_tests },
            { "Jacobian time derivatives", &run_cuda_jacobian_tests },
            { "configuration algorithms", &run_cuda_configuration_tests },
            { "ABA", &run_cuda_aba_tests },
            { "CRBA", &run_cuda_crba_tests },
            { "derivatives", &run_cuda_derivatives_tests },
            { "JVP", &run_cuda_jvp_tests },
            { "VJP", &run_cuda_vjp_tests },
            { "mimic joints", &run_cuda_mimic_tests },
            { "model metadata replication", &run_cuda_model_tests },
            { "kinematics", &run_cuda_kinematics_tests },
            { "axis specialization", &run_cuda_axis_specialization_tests },
            { "RNEA", &run_cuda_rnea_tests },
            { "batch-size boundaries", &run_cuda_batch_size_tests },
            { "error and input validation", &run_cuda_error_tests },
#if defined(ARTICULUS_CUDA_HAS_URDF_ASSETS)
            { "representative URDF assets", &run_cuda_asset_tests },
#endif
        });
}
