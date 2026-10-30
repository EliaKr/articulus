#pragma once

// Scenario definitions, physical constants, and small helpers shared by every
// backend's multi-step simulation rollout benchmark (scalar/CPU-loop/SIMD in
// host/simulation.cpp, CUDA in cuda/simulation.cu). Keeping these in one
// place means every backend times the exact same control law and physical
// constants instead of risking silently drifted copies.

#include "report.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{

    inline constexpr double simulation_timestep = 1e-3;
    inline constexpr double simulation_pi = 3.14159265358979323846;

    // The sinusoidal joint-space reference is deliberately small-amplitude
    // (~0.57 degrees). This keeps the trajectory inside a regime where
    // Articulus and Pinocchio (and, now, Articulus's own SIMD/CUDA backends)
    // stay numerically close over the whole rollout without drifting apart
    // or hitting a joint limit; it is a cross-backend-comparability choice,
    // not a claim that this is a dynamically demanding trajectory. Because
    // the resulting velocities stay tiny, this scenario mostly exercises the
    // same gravity term as fixed-gravity-comp and does not stress
    // velocity-dependent (Coriolis/centrifugal) terms much harder.
    inline constexpr double pid_amplitude = 0.01;
    inline constexpr double pid_frequency = 0.5;
    inline constexpr double pid_kp = 5.0;
    inline constexpr double pid_kd = 1.0;
    inline constexpr double pid_correction_limit = 2.0;

    enum class SimulationControl
    {
        GravityCompensation,
        FixedPidSine,
        FloatingBalance,
    };

    struct SimulationScenario
    {
        std::string_view name;
        std::string_view description;
        bool free_floating_base;
        SimulationControl control;
    };

    inline constexpr std::array<SimulationScenario, 3> simulation_scenarios = {
        SimulationScenario { "fixed-gravity-comp", "fixed base, zero-velocity gravity compensation",
            false, SimulationControl::GravityCompensation },
        SimulationScenario { "fixed-pid-sine", "fixed base, sinusoidal joint-space PID tracking",
            false, SimulationControl::FixedPidSine },
        // The PID-sine control law reuses one nv-sized loop for both q and v
        // errors (see advance_*_pid_sine below), which is only dimensionally
        // correct when nq == nv for every joint. That holds for every joint
        // type used by this scenario's models (revolute/prismatic only,
        // never SE(3)/quaternion), which is why this scenario is fixed-base
        // only; it is not a general-purpose assumption of the library.
        SimulationScenario { "floating-gravity-comp",
            "floating base, static contact-force balance and gravity compensation", true,
            SimulationControl::FloatingBalance },
    };

    inline bool uses_floating_balance(const SimulationScenario& scenario)
    {
        return scenario.control == SimulationControl::FloatingBalance;
    }

    inline std::vector<SimulationScenario> selected_scenarios(std::string_view requested)
    {
        if (requested == "all") {
            return { simulation_scenarios.begin(), simulation_scenarios.end() };
        }
        for (const auto& scenario : simulation_scenarios) {
            if (scenario.name == requested) {
                return { scenario };
            }
        }
        throw std::invalid_argument("Unknown simulation scenario: " + std::string(requested));
    }

    // The floating-balance scenario solves one static contact wrench at the
    // rollout's initial configuration and holds it fixed in the contact
    // frame for every step of the rollout (open-loop, not a closed-loop
    // contact/ground-reaction simulator). This is a deliberate modeling
    // simplification: it keeps the benchmark to RNEA+ABA+integrate per step,
    // the same algorithmic shape as the other two scenarios, instead of an
    // iterative contact solve. It has been verified to stay numerically
    // stable (no measurable drift in the base acceleration) for at least
    // 5000 steps (5 simulated seconds) on the Go2 and A1 standing/neutral
    // poses; it is not a claim that it would remain valid for an arbitrary
    // motion far from the solved pose.
    inline std::vector<std::string_view> external_force_frames(std::string_view asset_name)
    {
        if (asset_name == "a1" || asset_name == "go2") {
            return { "FL_foot", "FR_foot", "RL_foot", "RR_foot" };
        }
        if (asset_name == "g1") {
            return { "left_ankle_roll_link", "right_ankle_roll_link" };
        }
        if (asset_name == "panda") {
            return { "panda_link7" };
        }
        if (asset_name == "talos") {
            return { "left_sole_link", "right_sole_link" };
        }
        throw std::invalid_argument(
            "No external-force target for asset: " + std::string(asset_name));
    }

    // A single checksum shared by every backend: the sum, over every degree
    // of freedom of one representative environment, of acceleration + the
    // post-step velocity + tau. Earlier versions of this benchmark used only
    // DOF 0, which is numerically degenerate for the floating-balance
    // scenario (DOF 0 is the free-flyer's base angular-x term, which is
    // *designed* to stay near zero by the static balance solve -- it prints
    // as "0.00" even after 5000 steps and is within the noise floor of the
    // contact solve's own 1e-8 tolerance). Summing every DOF instead gives a
    // checksum that actually reacts to a wrong body/joint anywhere in the
    // model. `batch_size` is the row stride of the flat, DOF-major,
    // environment-fastest arrays (1 for the scalar backend).
    template <class T>
    double checksum_all_dof(const std::vector<T>& acceleration, const std::vector<T>& velocity,
        const std::vector<T>& tau, int batch_size, int environment = 0)
    {
        const std::size_t stride = static_cast<std::size_t>(std::max(batch_size, 1));
        const std::size_t count = acceleration.size() / stride;
        double sum = 0.0;
        for (std::size_t coordinate = 0; coordinate < count; ++coordinate) {
            const std::size_t index = coordinate * stride + static_cast<std::size_t>(environment);
            sum += static_cast<double>(acceleration[index]) + static_cast<double>(velocity[index])
                + static_cast<double>(tau[index]);
        }
        return sum;
    }

    // Prints an explicit match/mismatch verdict for two checksums that are
    // expected to (numerically) agree, instead of leaving the reader to
    // compare two printed numbers by eye. `reference` and `candidate` are
    // typically the same scenario measured by two different backends/binaries
    // (e.g. Articulus scalar CPU vs. Pinocchio, or Articulus SIMD vs.
    // Articulus scalar CPU) run back to back in the same process.
    //
    // The default tolerance is deliberately looser than a single RNEA/ABA
    // call would need. Investigated empirically: fixed-gravity-comp (whose
    // q/v barely move step to step) is bit-identical between Articulus and
    // Pinocchio for every model tested, including the largest (Talos, 44
    // DoF). fixed-pid-sine, a genuinely dynamic closed-loop trajectory, is
    // also bit-identical for every other model, but not for G1: there, an
    // ordinary ULP-level rounding difference between the two independent
    // implementations (present already after a handful of steps) gets
    // amplified by the closed-loop feedback into a checksum delta that
    // *grows and shrinks non-monotonically* with the step count (tens of
    // steps: ~1e-4 relative; a few hundred: briefly over 1e-3, then back
    // down) while the checksum's own magnitude stays bounded -- sensitive
    // dependence on initial conditions from a marginally-damped feedback
    // loop (kp=5, kd=1 applied uniformly across every model, not tuned per
    // robot), not unbounded divergence and not a correctness bug: G1's own
    // fixed-gravity-comp rollout, using the same RNEA/ABA/integrate calls
    // without the feedback term, is bit-identical. No fixed tolerance makes
    // a byte-level comparison of two independent implementations of a
    // marginally-stable nonlinear feedback loop reliably tight at every
    // step count; 1e-4 matches ordinary short rollouts and still catches
    // real bugs (the one found while building this diagnostic was 50-100%
    // relative, not fractions of a percent) without flagging G1's benign
    // case at the default step count. A longer G1 fixed-pid-sine rollout may
    // still occasionally print a MISMATCH; that is expected, see above, and
    // is reported in docs/benchmarks.md rather than hidden.
    inline bool report_checksum_match(
        const char* label, double reference, double candidate, double tolerance = 1e-4)
    {
        const double scale = std::max({ 1.0, std::abs(reference), std::abs(candidate) });
        const double delta = std::abs(reference - candidate);
        const bool matches = delta <= tolerance * scale;
        std::ostringstream text;
        text << "checksum " << (matches ? "match   " : "MISMATCH") << " (" << label
             << "): " << std::setprecision(12) << reference << " vs " << candidate
             << " (delta=" << delta << ")";
        report().note(text.str());
        return matches;
    }

} // namespace articulus::benchmarks
