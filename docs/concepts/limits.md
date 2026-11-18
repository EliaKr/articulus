# Current limits

Contacts and constrained dynamics take a given contact set: there is no collision
detection or contact search. Joint limits are stored and used by
`is_configuration_valid` and `random_configuration` only; no algorithm enforces
position, velocity, or effort limits. There are no user-defined joint types, no
static/AOT model specialization, and no closed kinematic loops. Per-robot
parameters cover inertias, gravity, armature, damping, and friction, not link
placements, joint axes, or topology. The CPU `simd::Batch`/`simd::Workspace` and
CUDA `Batch` APIs are the production batched paths. They share the robot-major
`BatchState` layout and the state-transfer names while keeping their execution
storage private to each backend.
