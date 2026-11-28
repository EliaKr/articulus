# 21. Zero-copy CUDA batches

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/21_zero_copy_cuda.cu){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/21_zero_copy_cuda.py){ .md-button }

## The big picture

The control loop of [example 20](20_zero_copy_simd.md), on the GPU: every step, a damping controller
computes the torques, and `cuda::step` computes ABA and one semi-implicit Euler step. The example runs it
with the state on the host (copied over the bus at every step), copied between device buffers, and
never copied, checks that every way gives the same trajectory, and times them.

| Way | C++ | Python (PyTorch tensors) | Copies per step |
|---|---|---|---|
| 1 | the state on the host: `upload_*`, `download_*` | NumPy state: `upload`, then `.cpu()` | `q`, `v`, `tau` over the bus, and a synchronization |
| 2 | the batch's own device arrays, written by your kernel | `upload_cuda`, and new tensors out | `q`, `v`, `tau` device to device |
| 3 | your device arrays, bound with `bind` | bound tensors, `out=(q, v)` | one device copy of `q` and `v` (the outputs overlap the bound inputs) |
| 4 | | two pairs of bound tensors, swapped every step | none |

## Walkthrough

**C++, way 2:** the batch's arrays are the state. The controller is a kernel of yours that reads
`v_data()` and writes `tau_data()`, and the step writes `q` and `v` back into the batch:

```cpp
launch_controller(resident.v_data(), resident.tau_data(), nv_all, kd);
cuda::step(device_model, resident, dt, resident.q_data(), resident.v_data());
```

**C++, way 3:** the state is in device arrays of the application (a simulator's), bound to the batch. After
your own kernel writes into a bound array, tell the batch:

```cpp
bound.bind(cuda::BatchArray::q, q_device);
bound.bind(cuda::BatchArray::v, v_device);
bound.bind(cuda::BatchArray::tau, tau_device);
launch_controller(v_device, tau_device, nv_all, kd);
bound.invalidate_body_state(); // the batch cannot see writes made by your kernels
cuda::step(device_model, bound, dt, q_device, v_device);
```

**Python, way 3:** bind the tensors, and give `q` and `v` as `out=`. The step reads and writes the same
memory, so it computes into its scratch and copies the result back:

```python
cuda_batch.bind(q=q, v=v, tau=tau)
torch.mul(v, -kd, out=tau)                   # the controller writes the bound tau
cu.step_cuda(cuda_batch, dt, out=(q, v))
```

**Python, way 4:** read one pair of tensors and write the other, then swap. Rebinding only changes pointers
on the host, so nothing is copied or allocated:

```python
cuda_batch.bind(q=q[now], v=v[now])
torch.mul(v[now], -kd, out=tau)
cu.step_cuda(cuda_batch, dt, out=(q[after], v[after]))
```

## What to keep in mind

- **The bus is what costs:** host round trips make the step about 2.5 to 3.5 times slower at 4,096 Go2
  robots. Device-to-device copies are cheap next to the step itself; they matter most at small batches,
  where each is one more kernel launch.
- **C++ in place is free:** `cuda::step` may write into the arrays it reads. Python's binding detects the
  overlap and copies, which is why way 4 exists.
- **Bound arrays are yours:** keep them alive while bound, and call `invalidate_body_state()` (C++) after
  writing into them with your own kernels. Python's calls do it for you.

See [CUDA batches: copies](../guides/cuda.md#copies-and-how-to-avoid-them).

## Options

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--steps N`, `--repetitions N`. The Python program needs
PyTorch with CUDA; both report and exit successfully without a device.

## Try it

```sh
./articulus_example_21_zero_copy_cuda --robots 256
python 21_zero_copy_cuda.py --robots 65536
```
