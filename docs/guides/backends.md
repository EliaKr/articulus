# Backends and precision

The scalar, SIMD and CUDA backends are not three implementations: the equations and recursions live once, in templates that each backend instantiates with its own storage and scheduling.

## Design boundary

The `articulus` target is an interface/header-only target. It contains the
fixed-size math, Lie-group, spatial, model, workspace, and CPU algorithm code.
The default scalar path does not include Eigen, TinyXML2, Pinocchio, Boost, or
any other third-party header or library. When enabled, CPU SIMD builds add a
private static SLEEF wrapper and link SLEEF through the build graph. SLEEF
headers and types are not exposed by the Articulus API; disable this optional
backend with `ARTICULUS_ENABLE_SLEEF=OFF` for a completely header-only target.

The optional `articulus_io` (`articulus::io`) target contains the URDF and MJCF loaders. TinyXML2
is used only in `src/urdf.cpp` and `src/mjcf.cpp`; when its source tree is available, TinyXML2 is
compiled into the static parser archive. Pinocchio is used only by the optional
comparison tests. The dependency-cache CMake project builds those private test
and parser dependencies as static local artifacts.

## One algorithmic core, multiple execution contexts

The scalar, SIMD, and CUDA implementations are not three independent copies
of the kinematics and dynamics algorithms. The equations and topological
recursions live once in the internal `articulus::detail::algorithm_core`
headers, including `core/kinematics.hpp`, `core/motion.hpp`,
`core/jacobian.hpp`, `core/rnea.hpp`, `core/aba.hpp`, `core/crba.hpp`, and
`core/configuration.hpp`.

Those core functions are templates over a small context interface. A context
supplies model data, indexed workspace access, joint operations, and the
scalar type used for arithmetic:

| Context | Supplies | Used by |
| --- | --- | --- |
| `KinematicsContext` | joint transforms, body poses, and frame poses | scalar, SIMD, CUDA |
| `DynamicsContext` | body spatial velocities, accelerations, forces, and articulated-body scratch | scalar, SIMD, CUDA |
| `JacobianContext` | motion-subspace columns and Jacobian storage | scalar, SIMD, CUDA |
| `ConfigurationContext` | manifold joint operations and `q`/`v` indexing | scalar, SIMD, CUDA |

The scalar context stores ordinary values, the SIMD context stores packed
values for several independent robots, and the CUDA context addresses one
robot environment in device-resident arrays (either coalesced global scratch or
per-robot shared memory). Orthogonal to storage, a compile-time `Exec` policy
controls loop and tree-sweep scheduling: scalar CPU, SIMD, and large-batch CUDA
(`ThreadPerItem`) run `SerialExec`, while small-to-medium CUDA batches
instantiate the exact same core templates with cooperative `WarpExec` or
`BlockExec` policies (see [CUDA — Launch configuration](cuda.md#launch-configuration)).
Backend entry points remain responsible for validation, input/output movement,
and kernel or worker launch. This keeps the mathematical implementation in one
place while allowing each backend to specialize storage and parallelism. The
context and policy types are internal implementation contracts; users program
against `Model`, `Workspace`, `Batch`, and the algorithm functions.

## Single and double precision {#precision}

Every algorithm, derivative and backend exists in `float` and in `double`. The **model** decides which
one runs.

### Choosing the precision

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

### What single precision buys

| Backend | Effect of `float` |
|---|---|
| Scalar CPU | little: the same instructions, half the memory traffic |
| SIMD | twice as many robots per register (8 instead of 4 with AVX2) |
| CUDA | much faster on consumer GPUs, whose double-precision throughput is a small fraction of single; less so on data-center GPUs (A100, H100) |

### When double is the safer choice

- **Optimization and control:** Newton steps, line searches and finite-difference checks need the
  extra digits.
- **Badly conditioned problems:** constrained dynamics with nearly redundant contacts, very light bodies
  at the end of long chains, and large mass ratios.
- **Long rollouts:** rounding errors accumulate step after step.
- **Checks against finite differences:** in `float`, the best step gives only 3–4 correct digits.

Single precision is usually enough for learning (policy training, domain randomization), where the
gradient noise is much larger than the rounding.

### Related

- [SIMD batches](simd.md) and [CUDA batches](cuda.md): batching, multi-regime CUDA scheduling, and zero-copy workflows.
- [Benchmarks](../benchmarks/index.md): measured times in both precisions.
