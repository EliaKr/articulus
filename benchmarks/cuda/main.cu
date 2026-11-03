// articulus_cuda_benchmarks: the CUDA benchmarks, with the same families and options as the
// host articulus_benchmarks. Exits with 77 (skipped) when there is no CUDA device.

#include "families.cuh"

#include "../support/runner.hpp"

#include <cuda_runtime_api.h>

#include <iostream>

int main(int argc, char** argv)
{
    using namespace articulus::benchmarks;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cerr << "no CUDA device available\n";
        return 77;
    }
    const std::vector<Family> families = {
        { "dynamics", "RNEA, ABA, CRBA", run_cuda_dynamics },
        { "derivatives", "RNEA/ABA derivatives and the mass-matrix inverse", run_cuda_derivatives },
        { "jvp", "RNEA/ABA Jacobian-vector products and M/Minv matvecs", run_cuda_jvp },
        { "vjp", "RNEA/ABA vector-Jacobian products and M/Minv matvec VJPs", run_cuda_vjp },
        { "kinematics", "poses, velocities and accelerations of bodies and frames",
            run_cuda_kinematics },
        { "jacobian", "body/frame Jacobians and their time derivatives", run_cuda_jacobian },
        { "center_of_mass", "center of mass, its Jacobian and the Jacobian's derivative",
            run_cuda_center_of_mass },
        { "centroidal", "nonlinear effects, Coriolis, centroidal dynamics and their products",
            run_cuda_centroidal },
        { "contacts", "the dynamics with contact forces, the contact Jacobian and residual",
            run_cuda_contacts },
        { "simulation", "multi-step semi-implicit Euler rollouts", run_cuda_simulation },
    };
    Options defaults;
    defaults.robots = 4096;
    defaults.iterations = 1000;
    return run_families(families, Executable::Cuda, defaults, argc, argv);
}
