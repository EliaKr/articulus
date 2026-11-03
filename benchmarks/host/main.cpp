// articulus_benchmarks: the host (scalar CPU, CPU-loop, CPU-parallel, SIMD) benchmarks,
// with Pinocchio comparison rows when built with ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS.
// `--list` prints the families; `--help` the options.

#include "families.hpp"

#include "../support/runner.hpp"

int main(int argc, char** argv)
{
    using namespace articulus::benchmarks;
    const std::vector<Family> families = {
        { "dynamics", "RNEA, ABA, CRBA", run_dynamics },
        { "derivatives", "RNEA/ABA derivatives and the mass-matrix inverse", run_derivatives },
        { "jvp", "RNEA/ABA Jacobian-vector products and M/Minv matvecs vs dense Jacobians",
            run_jvp },
        { "vjp", "RNEA/ABA vector-Jacobian products and M/Minv matvec VJPs vs dense Jacobians",
            run_vjp },
        { "kinematics", "poses, velocities and accelerations of bodies and frames",
            run_kinematics },
        { "jacobian", "body/frame Jacobians and their time derivatives", run_jacobian },
        { "center_of_mass", "center of mass, its Jacobian and the Jacobian's derivative",
            run_center_of_mass },
        { "centroidal", "nonlinear effects, Coriolis, centroidal dynamics and their products",
            run_centroidal },
        { "contacts", "the dynamics with contact forces, the contact Jacobian and residual",
            run_contacts },
        { "simulation", "multi-step semi-implicit Euler rollouts", run_simulation },
    };
    return run_families(families, Executable::Host, Options { }, argc, argv);
}
