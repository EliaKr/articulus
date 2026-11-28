# Single and double precision

Every algorithm, derivative and backend exists in `float` and in `double`. The **model** decides which
one runs.

## Choosing the precision

=== "Python"

    ```python
    model = arti.load_urdf("go2.urdf", free_floating_base=True)   # Model: float64
    model32 = model.to_float32()                                   # Model32: float32

    a = arti.aba(model32, q, v, tau)        # computed in float32, returns float32
    ws = arti.batch.BatchWorkspace32(model32, batch_size=1024)
    device = arti.cuda.DeviceModel32(model32)
    ```

=== "C++"

    ```cpp
    const articulus::Model<double> model = articulus::urdf::load_file("go2.urdf", options);
    const articulus::Model<float> model32 = model.cast<float>();

    articulus::Workspace<float> workspace(model32);       // every type follows the model's scalar
    articulus::simd::Batch<float> batch(model32, 1024, 0);
    articulus::cuda::DeviceModel<float> device(model32);
    ```

- **Python:**
    - `Model` is double precision and `Model32` is single precision. The workspaces, batches and device
      models have a `32` twin: `BatchWorkspace32`, `Batch32`, `DeviceModel32`.
    - Arrays of the other dtype are converted, which costs a copy. Pass `float32` arrays to a `Model32`.
- **C++:** `Model<T>`, `Workspace<T>`, `simd::Batch<T>` and `cuda::Batch<T>` are templates over the scalar,
  and `Model::cast<U>()` converts a model.
- **PyTorch:** `articulus.torch` computes in the model's precision. On the CPU, tensors of the other dtype
  (such as `float32` tensors with a double-precision `Model`) are converted, computed in the model's
  precision, and cast back; on CUDA, tensors must match the model's dtype (`float64` for `Model`,
  `float32` for `Model32`). For single-precision arithmetic, pass a `Model32`.

## What single precision buys

| Backend | Effect of `float` |
|---|---|
| Scalar CPU | little: the same instructions, half the memory traffic |
| SIMD | twice as many robots per register (8 instead of 4 with AVX2) |
| CUDA | much faster on consumer GPUs, whose double-precision throughput is a small fraction of single; less so on data-center GPUs (A100, H100) |

## When double is the safer choice

- **Optimization and control:** Newton steps, line searches and finite-difference checks need the
  extra digits.
- **Badly conditioned problems:** constrained dynamics with nearly redundant contacts, very light bodies
  at the end of long chains, and large mass ratios.
- **Long rollouts:** rounding errors accumulate step after step.
- **Checks against finite differences:** in `float`, the best step gives only 3–4 correct digits.

Single precision is usually enough for learning (policy training, domain randomization), where the
gradient noise is much larger than the rounding.

## Related

- [Backends](backends.md): what each backend is.
- [Benchmarks](../benchmarks/index.md): measured times in both precisions.
