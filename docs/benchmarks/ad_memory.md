# Autodiff memory & JVP vs VJP

Reverse-mode autodiff through multi-step rollouts (BPTT) is often **memory-bound** on the GPU rather than
compute-bound. This page records reproducible GPU VRAM and wall-clock measurements for:

1. **Articulus PyTorch VJP vs Articulus JAX VJP vs dense Jacobians vs frax (JAX auto-diff)** over a $T = 50$ rollout, and
2. **Forward-mode JVP vs reverse-mode VJP** across rollout horizons $T \in \{20, 50, 100, 200\}$, for both `articulus.torch` (`tangent_group(k)`) and `articulus.jax` (`jax.jvp` / `jax.vmap(jax.jvp)`).

## Snapshot

- Date: 2026-12-08
- GPU: NVIDIA GeForce RTX 3080 (10 GB VRAM)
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
| Robot ($n_v$) | Batch | VJP (ms) | VJP VRAM (MB) | Dense (ms) | Dense VRAM (MB) | Dense / VJP VRAM | frax JAX (ms) | frax VRAM (MB) | frax / VJP VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| panda (9) | 128 | **14.98** | **3.6** | 21.85 | 12.1 | 3.33× | 15.69 | 161.6 | 44.43× |
| panda (9) | 1024 | **13.79** | **29.1** | 23.83 | 97.0 | 3.33× | 23.37 | 361.6 | 12.43× |
| panda (9) | 4096 | **14.48** | **117.8** | 62.54 | 387.8 | 3.29× | 52.34 | 1,446.4 | 12.27× |
| go2 (12) | 128 | **13.76** | **4.8** | 22.99 | 21.4 | 4.43× | 17.14 | 192.3 | 39.73× |
| go2 (12) | 1024 | **13.58** | **38.7** | 27.61 | 171.5 | 4.43× | 26.83 | 520.8 | 13.45× |
| go2 (12) | 4096 | **19.74** | **154.9** | 68.72 | 686.1 | 4.43× | 74.03 | 1,923.6 | 12.42× |
| g1 (23) | 128 | **13.69** | **9.3** | 63.54 | 78.1 | 8.44× | 27.29 | 258.0 | 27.87× |
| g1 (23) | 1024 | **21.33** | **74.0** | 87.43 | 625.1 | 8.44× | 50.20 | 1,050.3 | 14.19× |
| g1 (23) | 4096 | **37.99** | **296.2** | 225.39 | 2,500.5 | 8.44× | OOM | OOM | — |
| talos (44) | 128 | **21.19** | **17.7** | 218.08 | 284.8 | 16.11× | 50.27 | 298.7 | 16.89× |
| talos (44) | 1024 | **43.68** | **145.9** | 285.66 | 2,278.7 | 15.61× | 104.98 | 2,389.0 | 16.37× |
| talos (44) | 4096 | **88.03** | **582.4** | OOM | OOM | — | OOM | OOM | — |
<!-- bench:end ad_memory -->

Key takeaways:

- **12.3×–44.4× less VRAM than frax (JAX AD)** across every cell that fits on the 10 GB card, while also running
  **1.7×–3.8× faster** at $B \ge 1024$. At $B = 4096$, `frax` runs out of memory on both G1 and Talos whereas
  Articulus VJP uses **296 MB** (G1) and **582 MB** (Talos).
- **3.3×–16.1× less VRAM than dense Jacobians** — scaling linearly with $n_v$ as expected from $O(n_v)$ vs
  $O(n_v^2)$ storage. On Talos at $B = 4096$, dense Jacobians OOM while VJP stays under 600 MB.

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
| Horizon $T$ | Tangents $k$ | JVP time (ms) | JVP VRAM (MB) | VJP time (ms) | VJP VRAM (MB) | VJP / JVP VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 4.21 | **1.3** | 8.61 | 29.6 | **23.6×** |
| 20 | 3 | 11.47 | **4.1** | 8.61 | 29.6 | **7.2×** |
| 20 | 8 | 15.89 | **10.4** | 8.61 | 29.6 | **2.8×** |
| 50 | 1 | 9.10 | **1.3** | 27.08 | 72.9 | **57.9×** |
| 50 | 3 | 25.59 | **4.1** | 27.08 | 72.9 | **17.6×** |
| 50 | 8 | 35.10 | **10.4** | 27.08 | 72.9 | **7.0×** |
| 100 | 1 | 18.81 | **1.3** | 39.30 | 145.0 | **115.2×** |
| 100 | 3 | 50.79 | **4.1** | 39.30 | 145.0 | **35.1×** |
| 100 | 8 | 70.07 | **10.4** | 39.30 | 145.0 | **13.9×** |
| 200 | 1 | 35.64 | **1.3** | 86.19 | 289.1 | **229.8×** |
| 200 | 3 | 100.80 | **4.1** | 86.19 | 289.1 | **70.0×** |
| 200 | 8 | 138.68 | **10.4** | 86.19 | 289.1 | **27.7×** |
<!-- bench:end jvp_vs_vjp -->

Key takeaways:

- **Constant VRAM across horizon length:** JVP peak memory stays flat at **1.3 MB** ($k=1$), **4.1 MB** ($k=3$),
  and **10.4 MB** ($k=8$) from $T=20$ to $T=200$, while VJP grows linearly from **29.6 MB** to **289.1 MB**
  (**229.8×** larger than $k=1$ JVP at $T=200$).
- **Sublinear multi-tangent scaling:** `at.tangent_group(k)` shares one primal factorization across all $k$
  tangents per robot, so propagating 8× more tangents ($k = 1 \to 8$) takes only **3.8×** more time
  (`35.64 -> 138.68 ms` at $T = 200$).

Reproduce and update this table in place (including `articulus.jax` via `--jax-python`):

```sh
python scripts/benchmarks/jvp_vs_vjp_benchmark.py \
  --jax-python /path/to/venv/bin/python \
  --robot g1 --batch 1024 --horizons 20,50,100,200 \
  --tangents 1,3,8 --dtype float32 --reps 5 --doc docs/benchmarks/ad_memory.md
```
