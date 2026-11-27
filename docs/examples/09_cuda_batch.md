# 9. CUDA batch

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/09_cuda_batch.cu){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/09_cuda_batch.py){ .md-button }

## The big picture

Same workload and same correctness proof as example 08, now on the GPU, with one extra lesson the
example is specifically built to teach: data transfer between host and device is not free, and on
this workload it's comparable in cost to the kernels themselves — so the right usage pattern is
"upload once, launch everything that depends only on device-resident state, synchronize once,
download only what's needed," not "upload/launch/download" per algorithm.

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
copy in the whole file:

```cpp
cuda::DeviceModel<double> device_model(model);
cuda::Batch<double> batch(device_model, robots, cuda::LaunchConfig::automatic_config());
batch.upload_state(state);
```

> **`cuda::DeviceModel<T>(model)`** — a device-resident copy of the model's static structure
> (topology, inertias, limits); constructed once, reused by every batch. **`cuda::Batch<T>(device_model,
> robots, launch_config)`** — device-resident state and scratch for `robots` robots;
> `LaunchConfig::automatic_config()` picks kernel launch parameters automatically (an explicit
> block size can be set instead).

Kernel launches are issued back to back with *no* synchronization between them — only one wait
before the first download. This is the intended usage pattern described above, made concrete:

```cpp
cuda::rnea(device_model, batch);    // asynchronous launches: nothing waits until a download
cuda::crba(device_model, batch);
cuda::frame_jacobian(device_model, batch, frame);
wait();                             // cudaDeviceSynchronize, wrapped to throw on failure
batch.download_tau(result);
batch.download_mass_matrix(M);
batch.download_jacobian(J);
```

> **`cuda::rnea`/`cuda::crba`/`cuda::frame_jacobian(device_model, batch)`** — launch the
> corresponding kernel asynchronously; the host call returns immediately, before the GPU has
> necessarily finished (or even started). **`Batch::download_tau`/`download_mass_matrix`/
> `download_jacobian`** copy results device-to-host — but only correctly if a synchronization
> happened first, which `wait()` (a thin wrapper over `cudaDeviceSynchronize`) provides here.

The same $\mathrm{ABA}(\boldsymbol{q},\boldsymbol{v},\mathrm{RNEA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a})) = \boldsymbol{a}$ identity as examples 01/08 — again, nothing
about the identity itself depends on where the arithmetic runs, only on $\boldsymbol{M}(\boldsymbol{q})^{-1}$ and $\boldsymbol{M}(\boldsymbol{q})$ truly
being inverse operations — now reading the `tau` that `cuda::rnea` left resident on the device
without any host involvement in between:

```cpp
cuda::aba(device_model, batch);     // reads the device's q, v and the tau RNEA just left there
wait();
batch.download_accelerations(result);
```

Timing deliberately includes the transfers, not just the kernels, because that's the comparison that
matters for the example's actual lesson:

```cpp
const double download_us = microseconds(repetitions, [&] { batch.download_tau(result); }) / robots;
const double upload_us = microseconds(repetitions, [&] {
    batch.upload_state(state);
    wait();
}) / robots;
```

The printed summary line makes the point explicit: transfer cost is comparable to kernel cost here,
so a real application should upload once and chain as many algorithms as possible before
downloading anything.

## Options

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--frame NAME`, `--repetitions N`.

## Try it

```sh
./articulus_example_09_cuda_batch --robots 65536
```

Larger batches amortize the fixed per-launch overhead further; compare the per-robot numbers against
example 08's SIMD ones on the same model to see where "prefer CUDA" starts to win on your hardware.
