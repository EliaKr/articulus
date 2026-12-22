"""04. Batched rollouts in JAX: `jax.jit` + `jax.lax.scan` with `aj.aba` vs fused `aj.step`.

Compares an unfused `jax.lax.scan` rollout (`aj.aba` + Euler update) against a fused `aj.step`
rollout on both CPU SIMD and CUDA (when available), verifying exact numerical agreement across
modes, precisions, and devices.
"""
from __future__ import annotations

import sys
import time

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args

try:
    import jax
    import jax.numpy as jnp
    import articulus.jax as aj
except ImportError:
    print("JAX is not installed: skipping")
    sys.exit(0)


def main():
    jax.config.update("jax_enable_x64", True)

    args = parse_args(
        "Batched rollouts in JAX (CPU SIMD and CUDA).",
        robots=("panda",),
        options=[
            ("robots", int, 4096, "number of robots in the batch"),
            ("steps", int, 50, "steps per run"),
            ("repetitions", int, 5, "timing repetitions"),
        ],
    )
    # Fixed-base panda: Euclidean q + dt * v matches aj.step (manifold integration is covered in example 11).
    model = load_robot(args.robot, False).model
    N, nv = args.robots, model.nv
    dt, kd = 1e-3, 2.0

    q_start = np.stack([arti.random_configuration(model, seed=i) for i in range(N)])
    rng = np.random.default_rng(7)
    v_start = rng.uniform(-0.5, 0.5, size=(N, nv))
    report = Report()

    # --8<-- [start:zero_copy]
    @jax.jit
    def rollout_scan_aba(q0, v0):
        def body(carry, _):
            q, v = carry
            a = aj.aba(model, q, v, -kd * v)
            v = v + dt * a
            q = q + dt * v
            return (q, v), None

        (qf, vf), _ = jax.lax.scan(body, (q0, v0), None, length=args.steps)
        return jnp.concatenate([qf, vf], axis=1)

    @jax.jit
    def rollout_scan_step(q0, v0):
        def body(carry, _):
            q, v = carry
            return aj.step(model, q, v, -kd * v, dt), None

        (qf, vf), _ = jax.lax.scan(body, (q0, v0), None, length=args.steps)
        return jnp.concatenate([qf, vf], axis=1)
    # --8<-- [end:zero_copy]

    def seconds(work):
        out = work()
        jax.block_until_ready(out)
        start = time.perf_counter()
        for _ in range(args.repetitions):
            out = work()
        jax.block_until_ready(out)
        return (time.perf_counter() - start) / (args.repetitions * args.steps)

    cpu = jax.devices("cpu")[0]
    q_cpu = jax.device_put(jnp.asarray(q_start), cpu)
    v_cpu = jax.device_put(jnp.asarray(v_start), cpu)

    print(f"{args.robot}: {N} robots, {args.steps} steps per run (JAX)")
    ref_aba = rollout_scan_aba(q_cpu, v_cpu)
    ref_step = rollout_scan_step(q_cpu, v_cpu)
    report.small(float(jnp.max(jnp.abs(ref_aba - ref_step))), 1e-12, "CPU: lax.scan(aba) and lax.scan(step) agree")

    # Float32 auto-dispatch check
    ref_f32 = rollout_scan_step(q_cpu.astype(jnp.float32), v_cpu.astype(jnp.float32))
    report.small(
        float(jnp.max(jnp.abs(ref_f32.astype(jnp.float64) - ref_step))),
        1e-4,
        "CPU: float32 auto-dispatch matches float64",
    )

    cpu_times = [
        ("lax.scan(aba)", seconds(lambda: rollout_scan_aba(q_cpu, v_cpu))),
        ("lax.scan(step)", seconds(lambda: rollout_scan_step(q_cpu, v_cpu))),
    ]

    cuda_times = []
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if gpus:
        gpu = gpus[0]
        q_gpu = jax.device_put(jnp.asarray(q_start), gpu)
        v_gpu = jax.device_put(jnp.asarray(v_start), gpu)
        gpu_step = rollout_scan_step(q_gpu, v_gpu)
        report.small(
            float(jnp.max(jnp.abs(np.asarray(gpu_step) - np.asarray(ref_step)))),
            1e-10,
            "CUDA and CPU agree",
        )
        cuda_times = [
            ("lax.scan(aba)", seconds(lambda: rollout_scan_aba(q_gpu, v_gpu))),
            ("lax.scan(step)", seconds(lambda: rollout_scan_step(q_gpu, v_gpu))),
        ]
    else:
        print("no JAX GPU device available: the CUDA part is skipped")

    for label, times in (("CPU", cpu_times), ("CUDA", cuda_times)):
        if times:
            print(f"{label}, per step, {N} robots:")
            for name, step_s in times:
                print(f"  {name:18s} {1e6 * step_s:9.1f} us")

    sys.exit(report.finish())


if __name__ == "__main__":
    main()
