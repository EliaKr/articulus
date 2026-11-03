#pragma once

// The CUDA benchmark families (one source file each), run by main.cu.

#include "../support/options.hpp"

namespace articulus::benchmarks
{

    void run_cuda_dynamics(const Options& options);
    void run_cuda_derivatives(const Options& options);
    void run_cuda_jvp(const Options& options);
    void run_cuda_vjp(const Options& options);
    void run_cuda_kinematics(const Options& options);
    void run_cuda_jacobian(const Options& options);
    void run_cuda_center_of_mass(const Options& options);
    void run_cuda_centroidal(const Options& options);
    void run_cuda_contacts(const Options& options);
    void run_cuda_simulation(const Options& options);

} // namespace articulus::benchmarks
