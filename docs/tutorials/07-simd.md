# 7. Scale Up on CPU (SIMD)

Evaluating many robots (a population of policies, a batch of trajectories, randomized parameters) is
where Articulus is fastest. On the CPU, a **batch** packs several robots into each SIMD register (4
doubles or 8 floats with AVX2) and spreads the packs over threads.

Full runnable programs (run from the repository root):
[`07_simd.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/07_simd.py) ·
[`07_simd.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/07_simd.cpp).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/07_simd.cpp:setup"
    ```

## The batch layout

Every batch array has the robot as its first axis: robot `i`'s row is exactly what the single-robot
function would read or write. In Python that is a `(robots, nq)` or `(robots, nv)` array; in C++ a
`BatchState` holds the four state arrays that way.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:state"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/07_simd.cpp:state"
    ```

## Running the algorithms

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:algorithms"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/07_simd.cpp:batch"
    ```

The batch workspace is created once, for a given number of robots and threads, and reused: after its
construction no algorithm call allocates memory.

## Copies, and how to avoid them

A copy of a batch's state costs about as much as a cheap algorithm, so it is worth knowing when one
happens.

| | Copies | Copy-free |
|---|---|---|
| **Python** | an input of another dtype, or not C-contiguous, is converted first | C-contiguous inputs of the model's dtype (`float64` for `Model`, `float32` for `Model32`) are read in place |
| **C++ `simd::Batch`** | `upload_state`, `upload_*` and `download_*` copy into and out of the batch | write the batch's own arrays (`q_data()`, `tau_data()`, ...) in place |
| **C++ `simd::BatchView`** | none | borrows your `BatchState` or your robot-major arrays |
| **C++ `simd::Workspace`** | none | the algorithm overloads take robot-major pointers |

- The `Batch` interface has the same names as the CUDA batch (`upload_state`, `download_accelerations`), so
  the same code can drive either backend. On the CPU, the transfers are plain memory copies.
- In Python, every call returns a new output array.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:copies"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/07_simd.cpp:resident"

    --8<-- "docs/tutorials/code/07_simd.cpp:view"

    --8<-- "docs/tutorials/code/07_simd.cpp:workspace"
    ```

## Derivatives in batches

The derivatives, JVPs and VJPs have the same batch versions, with one direction or cotangent per robot:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:derivatives"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/07_simd.cpp:derivatives"
    ```

## How much faster

![Go2 floating-base ABA per-robot latency across scalar CPU, SIMD 1T/8T/16T, and CUDA](../assets/tutorials/07_simd_cuda_crossover-light.svg#only-light)
![Go2 floating-base ABA per-robot latency across scalar CPU, SIMD 1T/8T/16T, and CUDA](../assets/tutorials/07_simd_cuda_crossover-dark.svg#only-dark)

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:timing"
    ```

    ```text
    aba: 0.185 us per robot batched, 3.868 us in a Python loop
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/07_simd.cpp:timing"
    ```

    ```text
    aba: 0.162 us per robot batched, 2.577 us in a C++ loop
    ```

- Measured on an 8-core desktop CPU, with one thread per physical core.
- Against the Python loop, most of the gap is Python's overhead per call.
- Against the C++ loop, the gap comes from the SIMD lanes and the threads. See
  [Benchmarks](../benchmarks/index.md) for one thread and other batch sizes.

## Next

- [Example 04](../examples/04_zero_copy_batched_rollouts.md): a control loop with and without copies, timed.
- [Tutorial 8](08-cuda.md): the same on a GPU.
- [SIMD batches](../guides/simd.md): threads, memory, frames, and every batched algorithm.
