# Autodiff memory & JVP vs VJP

Reverse-mode autodiff through multi-step rollouts (BPTT) is often **memory-bound** on the GPU rather than
compute-bound. This page records reproducible GPU VRAM and wall-clock measurements for:

1. **Articulus PyTorch VJP vs Articulus JAX VJP vs dense Jacobians vs frax (JAX auto-diff)** over a $T = 50$ rollout, and
2. **Forward-mode JVP vs reverse-mode VJP** across rollout horizons $T \in \{20, 50, 100, 200\}$, for both `articulus.torch` (`tangent_group(k)`) and `articulus.jax` (`jax.jvp` / `jax.vmap(jax.jvp)`).

## Snapshot

- Date: 2026-12-15
- Articulus revision: `491d465`
- GPU: NVIDIA GeForce RTX 5070 (12 GB VRAM)
- Precision: `float32` (`JAX_DEFAULT_MATMUL_PRECISION=float32`)
- Comparison library: `frax` 0.2.0 (`jax` 0.12.1), run in an isolated subprocess per `(robot, batch)` with `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`
- Reproducible scripts:
  - [`scripts/benchmarks/ad_memory_benchmark.py`](https://github.com/upatras-lar/articulus/blob/master/scripts/benchmarks/ad_memory_benchmark.py)
  - [`scripts/benchmarks/jvp_vs_vjp_benchmark.py`](https://github.com/upatras-lar/articulus/blob/master/scripts/benchmarks/jvp_vs_vjp_benchmark.py)

## VJP vs dense Jacobians vs frax (JAX AD) {#vjp-vs-dense-vs-frax}

$T = 50$ semi-implicit Euler steps of forward dynamics (`dt = 0.005`, `float32`), backpropagating a terminal state
loss into the full torque sequence `(T, B, nv)`.

- **Articulus Torch VJP** (`at.step`): analytic matrix-free backward saving $O(n_v)$ per robot per step.
- **Articulus JAX VJP** (`aj.step`): `jax.jit(jax.grad(...))` over `jax.lax.scan` of Articulus's XLA FFI `step` primitive, using the same $O(n_v)$ analytic matrix-free backward (measured in an isolated subprocess per cell so XLA's `peak_bytes_in_use` is uncontaminated).
- **Articulus Dense** (`step_derivatives_cuda`): stores per-step dense `(B, nv, nv)` Jacobians and pulls cotangents back via `torch.bmm`, scaling as $O(n_v^2)$ per robot per step.
- **frax (JAX AD)**: `jax.jit(jax.grad(...))` over `jax.lax.scan` of `jax.vmap(robot.forward_dynamics)`, which traces through CRBA and Cholesky factorization.

<!-- bench:begin ad_memory -->
| Robot ($n_v$) | Batch | Torch VJP (ms) | Torch VJP VRAM (MB) | JAX VJP (ms) | JAX VJP VRAM (MB) | Dense (ms) | Dense VRAM (MB) | Dense / VJP VRAM | frax JAX (ms) | frax VRAM (MB) | frax / VJP VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| panda (9) | 128 | **6.76** | **3.6** | 4.20 | 4.7 | 7.03 | 12.1 | 3.33× | 9.50 | 225.6 | 62.03× |
| panda (9) | 1024 | **7.03** | **29.1** | 5.00 | 38.0 | 11.51 | 97.0 | 3.33× | 15.53 | 361.6 | 12.43× |
| panda (9) | 4096 | **11.10** | **117.0** | 11.64 | 144.3 | 31.01 | 388.2 | 3.32× | 37.37 | 1,446.4 | 12.37× |
| go2 (12) | 128 | **6.66** | **4.8** | 3.16 | 8.9 | 8.28 | 21.4 | 4.43× | 10.22 | 240.6 | 49.71× |
| go2 (12) | 1024 | **6.98** | **38.7** | 6.24 | 72.8 | 12.26 | 171.5 | 4.43× | 17.37 | 520.8 | 13.45× |
| go2 (12) | 4096 | **15.47** | **154.9** | 15.99 | 288.4 | 30.01 | 685.9 | 4.43× | 47.98 | 1,923.6 | 12.42× |
| g1 (23) | 128 | **6.74** | **9.3** | 5.01 | 18.0 | 24.01 | 78.1 | 8.44× | 16.53 | 258.0 | 27.87× |
| g1 (23) | 1024 | **13.74** | **74.4** | 14.53 | 144.2 | 38.42 | 625.1 | 8.40× | 33.90 | 1,050.3 | 14.12× |
| g1 (23) | 4096 | **31.28** | **296.2** | 29.05 | 390.4 | 96.78 | 2,500.5 | 8.44× | 106.21 | 4,215.2 | 14.23× |
| talos (44) | 128 | **7.19** | **17.7** | 7.75 | 36.1 | 81.90 | 284.8 | 16.11× | 31.03 | 298.7 | 16.89× |
| talos (44) | 1024 | **22.55** | **145.1** | 23.03 | 288.3 | 134.39 | 2,278.7 | 15.71× | 76.98 | 2,389.0 | 16.47× |
| talos (44) | 4096 | **82.55** | **583.1** | 75.32 | 752.3 | 329.12 | 9,114.9 | 15.63× | 259.83 | 9,585.9 | 16.44× |
<!-- bench:end ad_memory -->

Key takeaways:

- **12.4×–62.0× less VRAM than `frax` (JAX AD)** for `articulus.torch` VJP across every cell, while also running
  **2.2×–3.3× faster** at $B \ge 1024$. In JAX itself, `articulus.jax` VJP uses **6.7×–48.0× less VRAM** than
  `frax` (up to **12.7×** less on Talos at $B = 4096$: **752 MB** vs **9,586 MB**) and runs **2.2×–3.6× faster**
  at $B \ge 1024$ — even outpacing `articulus.torch` VJP at $B = 4096$ on both G1 (**29.33 ms** vs **31.78 ms**)
  and Talos (**76.28 ms** vs **83.31 ms**).
- **3.3×–16.1× less VRAM than dense Jacobians** — scaling linearly with $n_v$ as expected from $O(n_v)$ vs
  $O(n_v^2)$ storage. On Talos at $B = 4096$, dense Jacobians require **9,115 MB** and `frax` requires **9,586 MB**
  (both exceeding 10 GB GPUs), whereas Articulus VJP stays at **583 MB** (PyTorch) and **752 MB** (JAX).

Reproduce and update this table in place (including `articulus.jax` via `--jax-python`):

```sh
python scripts/benchmarks/ad_memory_benchmark.py \
  --jax-python /path/to/venv/bin/python \
  --frax-python /path/to/frax-venv/bin/python \
  --robots panda,go2,g1,talos --batches 128,1024,4096 \
  --horizon 50 --dtype float32 --reps 5 --doc docs/benchmarks/ad_memory.md
```

## Forward-mode JVP vs reverse-mode VJP {#jvp-vs-vjp}

G1 ($n_v = 23$), $B = 1024$ robots, `float32`, comparing forward-mode JVP (zero autograd tape) against
reverse-mode BPTT for a single scalar loss in both `articulus.torch` (`at.step` with
`torch.autograd.forward_ad` + `at.tangent_group(k)` under `torch.no_grad()`) and `articulus.jax`
(`aj.step` under `jax.jit` + `jax.lax.scan` with `jax.jvp` / `jax.vmap(jax.jvp)` vs `jax.grad`).

<!-- bench:begin jvp_vs_vjp -->
| Horizon $T$ | Tangents $k$ | Torch JVP (ms) | Torch JVP VRAM (MB) | Torch VJP (ms) | Torch VJP VRAM (MB) | Torch VJP/JVP | JAX JVP (ms) | JAX JVP VRAM (MB) | JAX VJP (ms) | JAX VJP VRAM (MB) | JAX VJP/JVP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 2.55 | **1.3** | 5.31 | 29.6 | **23.6×** | 3.01 | **1.3** | 5.90 | 32.4 | **24.1×** |
| 20 | 3 | 7.16 | **4.1** | 5.31 | 29.6 | **7.2×** | 9.06 | **161.3** | 5.90 | 32.4 | **0.2×** |
| 20 | 8 | 12.52 | **10.4** | 5.31 | 29.6 | **2.8×** | 14.48 | **163.4** | 5.90 | 32.4 | **0.2×** |
| 50 | 1 | 6.29 | **1.3** | 13.27 | 72.9 | **57.9×** | 6.95 | **1.3** | 14.56 | 128.4 | **95.3×** |
| 50 | 3 | 17.74 | **4.1** | 13.27 | 72.9 | **17.6×** | 21.78 | **161.3** | 14.56 | 128.4 | **0.8×** |
| 50 | 8 | 31.22 | **10.4** | 13.27 | 72.9 | **7.0×** | 35.31 | **163.4** | 14.56 | 128.4 | **0.8×** |
| 100 | 1 | 12.49 | **1.3** | 26.82 | 145.0 | **115.2×** | 13.10 | **1.3** | 28.99 | 256.4 | **190.2×** |
| 100 | 3 | 35.21 | **4.1** | 26.82 | 145.0 | **35.1×** | 42.70 | **161.3** | 28.99 | 256.4 | **1.6×** |
| 100 | 8 | 62.39 | **10.4** | 26.82 | 145.0 | **13.9×** | 69.76 | **163.4** | 28.99 | 256.4 | **1.6×** |
| 200 | 1 | 24.96 | **1.3** | 53.42 | 289.1 | **229.8×** | 25.58 | **1.3** | 57.73 | 307.2 | **227.8×** |
| 200 | 3 | 71.26 | **4.1** | 53.42 | 289.1 | **70.0×** | 84.99 | **161.3** | 57.73 | 307.2 | **1.9×** |
| 200 | 8 | 124.50 | **10.4** | 53.42 | 289.1 | **27.7×** | 138.59 | **163.4** | 57.73 | 307.2 | **1.9×** |
<!-- bench:end jvp_vs_vjp -->

Key takeaways:

- **Constant VRAM across horizon length:** `articulus.torch` JVP peak memory stays flat at **1.3 MB** ($k=1$),
  **4.1 MB** ($k=3$), and **10.4 MB** ($k=8$) from $T=20$ to $T=200$, while `Torch VJP` grows linearly from
  **29.6 MB** to **289.1 MB** (**229.8×** larger than $k=1$ JVP at $T=200$). `articulus.jax` JVP likewise stays
  constant across $T=20\dots 200$: **1.3 MB** at $k=1$ (**227.8×** smaller than `JAX VJP`'s **307.2 MB** at
  $T=200$, matching `Torch JVP` in both memory and speed: **50.89 ms** vs **50.33 ms**), and **161.3 / 163.4 MB**
  at $k=3, 8$ (XLA's fixed `vmap(jvp)` scratch allocation, still **1.9×** smaller than `JAX VJP` at $T=200$).
- **Sublinear multi-tangent scaling:** `at.tangent_group(k)` shares one primal factorization across all $k$
  tangents per robot, so propagating 8× more tangents ($k = 1 \to 8$) takes only **2.53×** more time
  (`50.33 -> 127.38 ms` at $T = 200$); `jax.vmap(jax.jvp)` shows similar sublinear scaling at **2.83×**
  (`50.89 -> 144.14 ms` at $T = 200$).

Reproduce and update this table in place (including `articulus.jax` via `--jax-python`):

```sh
python scripts/benchmarks/jvp_vs_vjp_benchmark.py \
  --jax-python /path/to/venv/bin/python \
  --robot g1 --batch 1024 --horizons 20,50,100,200 \
  --tangents 1,3,8 --dtype float32 --reps 5 --doc docs/benchmarks/ad_memory.md
```
