# 09 — cuda_batch

The SIMD example's GPU counterpart: the same workload and checks, with the batch's state and
scratch living on the device, uploaded once and downloaded only when a result is needed. Snippets
below are C++; the Python port is a line-for-line translation.

## Walkthrough

No device, no failure — this is a skip, not an error, so it's safe to run in CI without a GPU:

```cpp
int devices = 0;
if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("no CUDA device available: skipping\n");
    return EXIT_SUCCESS;
}
```

`DeviceModel` copies the model to the GPU once; `upload_state` is the only host-to-device state
copy:

```cpp
cuda::DeviceModel<double> device_model(model);
cuda::Batch<double> batch(device_model, robots, cuda::LaunchConfig::automatic_config());
batch.upload_state(state);
```

Kernel launches are issued back to back with *no* synchronization between them — only one wait
before the first download. This is the intended usage pattern: launch everything that depends only
on device-resident state, synchronize once, download what's needed:

```cpp
cuda::rnea(device_model, batch);    // asynchronous launches: nothing waits until a download
cuda::crba(device_model, batch);
cuda::frame_jacobian(device_model, batch, frame);
wait();                             // cudaDeviceSynchronize, wrapped to throw on failure
batch.download_tau(result);
batch.download_mass_matrix(M);
batch.download_jacobian(J);
```

The same `ABA(RNEA(a)) = a` round trip as examples 01/08, now reading the `tau` that `cuda::rnea`
left resident on the device:

```cpp
cuda::aba(device_model, batch);     // reads the device's q, v and the tau RNEA just left there
wait();
batch.download_accelerations(result);
```

Timing deliberately includes the transfers, not just the kernels:

```cpp
const double download_us = microseconds(repetitions, [&] { batch.download_tau(result); }) / robots;
const double upload_us = microseconds(repetitions, [&] {
    batch.upload_state(state);
    wait();
}) / robots;
```

The printed summary line makes the point explicit: transfer cost is comparable to kernel cost on
this workload, so a real application should upload once and chain as many algorithms as possible
before downloading anything.

## Options

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--frame NAME`, `--repetitions N`.

## Try it

```sh
./articulus_example_09_cuda_batch --robots 65536
```

Larger batches amortize the fixed per-launch overhead further; compare the per-robot numbers against
example 08's SIMD ones on the same model to see where "prefer CUDA" starts to win on your hardware.
