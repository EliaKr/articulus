#pragma once

// The host benchmark families (one source file each), run by main.cpp.

#include "../support/options.hpp"

namespace articulus::benchmarks
{

    void run_dynamics(const Options& options);
    void run_derivatives(const Options& options);
    void run_jvp(const Options& options);
    void run_vjp(const Options& options);
    void run_kinematics(const Options& options);
    void run_jacobian(const Options& options);
    void run_center_of_mass(const Options& options);
    void run_centroidal(const Options& options);
    void run_contacts(const Options& options);
    void run_simulation(const Options& options);

} // namespace articulus::benchmarks
