# 09 — cuda_batch

The SIMD example's GPU counterpart: the same workload, the same correctness checks, but the batch
state and scratch now live on the device, uploaded once and downloaded only when a result is needed.

## What it demonstrates

The CUDA `DeviceModel`/`Batch` split, asynchronous kernel launches (nothing waits for the GPU until a
download or an explicit `cudaDeviceSynchronize`), and that transfer cost is not negligible next to
kernel cost on this workload.

## Walkthrough

1. **No device, no failure.** `cudaGetDeviceCount` is checked first; with none available the example
   prints a message and exits *successfully* — it's a skip, not a failure, so it's safe in CI without
   a GPU.
2. **Model and batch.** `DeviceModel` copies the model to the GPU once; `Batch` is sized for `--robots`
   robots with an automatic launch configuration. `upload_state` is the only host→device state copy.
3. **Chained, unsynchronized launches.** `cuda::rnea`, `cuda::crba`, `cuda::frame_jacobian` are issued
   back to back with no synchronization between them — only one `wait()` (a thin wrapper over
   `cudaDeviceSynchronize`) before the first download. This is the intended usage: launch everything
   that depends only on device-resident state, synchronize once, download what's needed.
4. **Correctness and the round trip** are identical in structure to example 08: three sampled robots
   against the scalar algorithms, then `cuda::aba` consuming the `tau` `cuda::rnea` left on the device
   and reproducing the original `a`.
5. **Timing includes transfers on purpose.** `upload_us` and `download_us` are measured alongside
   `rnea_us`/`aba_us` specifically to make the point in the final printed line: the transfer cost is
   comparable to the kernel cost here, so a real application should upload once and chain as many
   algorithms as possible before downloading.

## Output

Robot/count header; the same correctness line as 08; then per-robot RNEA/ABA kernel times and
upload/download times, with an explicit reminder about chaining launches.

## Checks

Same as 08: the three sampled robots match the scalar algorithms (`1e-9`), and the ABA/RNEA round
trip matches for every robot (`1e-7`).

## Options

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--frame NAME`, `--repetitions N`.

## Try it

```sh
./articulus_example_09_cuda_batch --robots 65536
```

Larger batches amortize the fixed per-launch overhead further; compare the printed per-robot numbers
against example 08's SIMD ones on the same model to see where the crossover to "prefer CUDA" is on
your hardware (`docs/usage.md`'s "SIMD batch-size scaling" has the full curve).
