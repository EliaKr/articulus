---
hide:
  - toc
---

# Whole problems

Seven problems, each solved by every library that can on its own fastest path, from Python (`scripts/benchmarks/problem_benchmark.py`; every constant is in `scripts/benchmarks/problems/spec.py`), on Panda, Go2, G1 and Talos:

| Problem | What is timed |
|---|---|
| `sim` | 200 steps of 1 ms, semi-implicit Euler under a PD controller, fixed base |
| `sim_contacts` | the same on a floating base standing on its feet: constrained dynamics with a Baumgarte velocity term (Go2, G1, Talos) |
| `sim_dr` | the fixed-base simulation with per-robot inertias (domain randomization) |
| `trajopt_fd` | one iteration of trajectory optimization on forward dynamics: a, da/dq, da/dv, da/dtau at every knot (batch = knots) |
| `trajopt_id` | the same on inverse dynamics: tau, dtau/dq, dtau/dv and M |
| `bptt` | backpropagation through time on a fixed base: 10 gradient steps on an open-loop control sequence over a 50-step rollout |
| `ik` | 20 unrolled damped least-squares iterations to the robot's end-effector targets, then the gradient of a loss on the result with respect to the targets |

Times are milliseconds per whole batch. CPU cells are double precision; GPU cells are compute (inputs and results on the device), with end-to-end (host inputs to host outputs) in the collapsibles, in single and double precision. Every library's outputs are checked against Articulus's in double precision. `OOM`: the device ran out of memory; an empty cell is a problem the library cannot run (see [Methodology](methodology.md)) or a batch past the run's time budget.

## Fixed-base simulation (`sim`)

<!-- bench:begin problem-sim -->
<!-- bench:end problem-sim -->

## Floating-base simulation with contacts (`sim_contacts`)

<!-- bench:begin problem-sim_contacts -->
<!-- bench:end problem-sim_contacts -->

## Domain-randomized simulation (`sim_dr`)

<!-- bench:begin problem-sim_dr -->
<!-- bench:end problem-sim_dr -->

## Trajectory optimization on forward dynamics (`trajopt_fd`)

<!-- bench:begin problem-trajopt_fd -->
<!-- bench:end problem-trajopt_fd -->

## Trajectory optimization on inverse dynamics (`trajopt_id`)

<!-- bench:begin problem-trajopt_id -->
<!-- bench:end problem-trajopt_id -->

## Backpropagation through time (`bptt`)

<!-- bench:begin problem-bptt -->
<!-- bench:end problem-bptt -->

## Differentiable IK (`ik`)

<!-- bench:begin problem-ik -->
<!-- bench:end problem-ik -->
