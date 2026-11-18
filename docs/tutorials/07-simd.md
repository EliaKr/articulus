# 7. Many robots: SIMD

Evaluating many robots (a population of policies, a batch of trajectories, randomized parameters) is
where Articulus is fastest. On the CPU, a **batch** packs several robots into each SIMD register (4
doubles or 8 floats with AVX2) and spreads the packs over threads.

## The batch layout

Every batch array has the robot as its first axis: robot `i`'s row is exactly what the single-robot
function would read or write. In Python that is a `(robots, nq)` or `(robots, nv)` array; in C++ a
`BatchState` holds the four state arrays that way.

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:workspace"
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

## Derivatives in batches

The derivatives, JVPs and VJPs have the same batch versions, with one direction or cotangent per robot:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:derivatives"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/07_simd.cpp:view"
    ```

In C++, the `Workspace` overloads work directly on arrays you own, with no copy.

## How much faster

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/07_simd.py:timing"
    ```

```text
aba: 0.197 us per robot batched, 3.806 us in a Python loop
```

That is on an 8-core desktop CPU. Most of the loop's time is Python's own overhead per call; against a
C++ loop, the batch is still several times faster on one thread, and scales with the threads (see
[Benchmarks](../benchmarks/index.md)).

## Next

- [Lesson 8](08-cuda.md): the same on a GPU.
- [SIMD batches](../guides/simd.md): threads, memory, frames, and every batched algorithm.
