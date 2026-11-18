# 8. Many robots: CUDA

For thousands of robots, the GPU is faster still. The CUDA backend runs one GPU thread per robot, with
the same algorithms and the same batch layout as the CPU.

## A model and a batch on the device

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/08_cuda.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/08_cuda.cu:setup"
    ```

The `DeviceModel` is a copy of the model in GPU memory; the `Batch` holds the robots' state, scratch and
results there. Create both once, outside your loop.

## Upload, run, download

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/08_cuda.py:run"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/08_cuda.cu:run"
    ```

In C++, launches are asynchronous: they return immediately, and you synchronize before reading results.
Python downloads the result of each call unless you ask it not to.

## Keep the data on the GPU

Copying between host and device usually costs more than the algorithms themselves. Chain calls on the
device and download only what you need:

```python
--8<-- "docs/tutorials/code/08_cuda.py:resident"
```

From PyTorch, every function also has a `*_cuda` form that takes and returns CUDA tensors and never
touches the host ([CUDA batches](../guides/cuda.md)); [lesson 9](09-pytorch.md) hides all of this.

## Derivatives on the GPU

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/08_cuda.py:vjp"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/08_cuda.cu:vjp"
    ```

## Next

- [Lesson 9](09-pytorch.md): PyTorch.
- [CUDA batches](../guides/cuda.md): streams, CUDA graphs, launch configuration, and every function.
- [FAQ: CPU, SIMD or CUDA?](../faq.md#which-backend-should-i-use)
