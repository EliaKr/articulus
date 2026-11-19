# Results by family

Every family has the same layout: one table per robot (click a robot to open it), rows =
the family's algorithms, columns = the backends, compute-only nanoseconds per robot, the
batched backends at 4096 robots, the fastest cell in bold and `-` where a backend has no
such row. Below each, the end-to-end table gives CUDA's end-to-end time over its compute
time (median over the robots, with the range); the host backends are timed compute only.

**Large batches.** The batch arrays are robot-major, and the algorithms with large outputs
write each robot's outputs as one contiguous run (see "Allocation, memory, and batch size" in
the [SIMD guide](../../guides/simd.md)), so their time per robot grows little with the batch:
Talos CRBA on one SIMD thread takes 1.9 µs per robot at 256 robots, 2.0 µs at 1024 and 2.3 µs
at 4096, and the G1 Delassus matrix and constrained direct solves are at most 1.2 times slower per
robot at 4096 robots than at 1024. The light kinematics queries grow more at 4096 robots, most
likely because the batch no longer fits in the caches: G1 frame poses on one SIMD thread take
262 ns per robot at 1024 robots and 537 ns at 4096, Talos forward kinematics on eight threads
74 and 380 ns. On CUDA the time per robot falls from 1024 to 4096 robots in all but a
few cells (single-precision ABA on Arm and Panda, up to 1.7 times slower).
