# Installation

Articulus is a C++17 library with Python bindings. Pick the route that matches how you will use it.

| You want | Install |
|---|---|
| Python, CPU (scalar, SIMD batches, PyTorch) | `pip install articulus` |
| Python, CPU + JAX (XLA FFI) | `pip install "articulus[jax]"` |
| Python with a CUDA GPU (NumPy, PyTorch) | `pip install "articulus[cuda13]"` or `"articulus[cuda12]"` |
| Python with a CUDA GPU + JAX (XLA FFI) | `pip install "articulus[cuda13]" "jax[cuda13]"` (or `cuda12`) |
| C++ (Ubuntu / Linux x86-64, CPU) | `libarticulus-dev` `.deb` or `.tar.gz` archive from GitHub Releases |
| C++ (Ubuntu / Linux x86-64, with CUDA) | `libarticulus-dev` + `libarticulus-cuda13-dev` / `libarticulus-cuda12-dev` `.deb`, or `articulus-cuda13` / `articulus-cuda12` `.tar.gz` |
| C++ (any platform, or older GPUs) | header-only core, `FetchContent`, or `cmake --install` |

## Python

Wheels on PyPI (Linux x86-64 with AVX2, CPython 3.10-3.14):

```sh
pip install articulus                        # CPU: scalar and packed-SIMD batch algorithms, viewer
pip install "articulus[jax]"                 # + JAX XLA FFI support (CPU SIMD)
pip install "articulus[cuda13]"              # + articulus.cuda, CUDA 13 (NVIDIA driver 580 or newer)
pip install "articulus[cuda12]"              # + articulus.cuda, CUDA 12 (NVIDIA driver 525 or newer)
pip install "articulus[cuda13]" "jax[cuda13]" # + CUDA 13 + JAX GPU (or cuda12; use jax[cuda13-local] with a system CUDA toolkit)
```

The CUDA plugins carry native code for Ampere, Ada, Hopper and Blackwell GPUs (compute capability 8.0 and
newer), include the CUDA XLA FFI handlers for `articulus.jax`, and need no CUDA toolkit; older GPUs need a
source build with `ARTICULUS_BUILD_CUDA=ON`. `articulus.torch` needs PyTorch (`pip install torch`), and
`articulus.jax` needs JAX (`jax >= 0.4.35`, installed via `articulus[jax]` for CPU or alongside
`jax[cuda13]` / `jax[cuda12]` for GPU); neither is imported by `import articulus`, and neither is required
at build time.

Check the installation:

```python
import numpy as np
import articulus as arti

model = arti.Model()
model.add_free_floating_base(inertia=arti.Inertia(1.0, np.zeros(3), np.eye(3)))   # a 1 kg body
print(arti.aba(model, arti.neutral(model), np.zeros(6), np.zeros(6)))   # free fall: [0 0 0 0 0 -9.81]
print("CUDA:", arti.cuda is not None and arti.cuda.is_available())
```

### Runtime validation

Like the C++ library, the Python bindings split checks into two tiers so the hot path stays fast:

- **Always checked (every build, including PyPI wheels):** argument types and ranks (Python lists are
  rejected with `TypeError`; other dtypes and non-contiguous NumPy arrays are converted with a copy),
  `out=` output buffers (exact shape, dtype, writability, and layout), model/URDF/MJCF/workspace/batch setup,
  stale Python `Workspace` / `BatchWorkspace` objects after a model changes structure (`add_body`,
  `add_frame`, ...), host per-robot parameter uploads, CUDA tensor calls (`*_cuda` and `bind`),
  `articulus.torch` device/rank/last-dimension/`Configuration` checks, and the viewer (`articulus.viz`).
- **Checked only with `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` (off by default):** NumPy input array
  sizes/shapes on `articulus` and `articulus.batch` calls, cross-input batch-size and dtype agreement in
  `articulus.torch`, body and frame indices, workspace/model pairing, cached-state preconditions
  (`RuntimeError`), finite scalar parameters, and ABA positive-definiteness pivots. In the default build,
  passing an undersized NumPy array or an out-of-range index to a scalar or SIMD call is undefined behavior
  (reads out of bounds), just as in C++.

Check `arti.has_runtime_validation` to see which build you have, or build from source with
`-Ccmake.define.ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` (pip) / `-DARTICULUS_ENABLE_RUNTIME_VALIDATION=ON`
(CMake) while debugging. See [Errors and invalid input](../guides/errors.md) for the full contract.

### Building from source


```sh
pip install .                       # scikit-build-core; fetches TinyXML2 and SLEEF when they are missing
pip install . -Ccmake.define.ARTICULUS_DEPENDENCY_MODE=PREBUILT \
              -Ccmake.define.ARTICULUS_PREBUILT_PREFIX=/path/to/prefix     # offline, prebuilt static libraries
```

For development, configure the repository with `-DARTICULUS_BUILD_PYTHON=ON` (it forces position-independent
code), build the `_core` target (and `_core_stub` for the type stubs), and run the tests against the build tree:

```sh
cmake -S . -B build-python -DCMAKE_BUILD_TYPE=Release -DARTICULUS_BUILD_PYTHON=ON -DARTICULUS_BUILD_TESTS=OFF
cmake --build build-python --target _core -j
PYTHONPATH=build-python/python python -m pytest python/tests
```

With CUDA available, add `-DARTICULUS_BUILD_CUDA=ON` (and build `--target _core _cuda`, or omit `--target`) — or pass `-Ccmake.define.ARTICULUS_BUILD_CUDA=ON` for pip — to also build
the `articulus._cuda` extension; without it, `articulus.cuda` comes from the plugin package `articulus_cuda13`
or `articulus_cuda12` (the newer one when both are installed), and is `None` when neither is.

The package files are copied next to the extension at configure time, so re-run CMake after editing
`python/articulus/*.py`.

## C++

The core (models, every algorithm, the SIMD backend) is header-only, with no dependency: add
`include/` to your include path and compile with C++17 or newer. The URDF/MJCF loaders, the viewer and the CUDA backend
are compiled libraries; install a prebuilt Linux package or build and install them with CMake.

### Prebuilt Linux packages

Each [GitHub Release](https://github.com/upatras-lar/articulus/releases) attaches prebuilt C++ packages
for Linux x86-64 (`-march=x86-64-v3`, requiring AVX2 and FMA):

- **CPU `.deb` (`libarticulus-dev`):** Ubuntu 22.04 and 24.04 (`amd64`). Ships the core headers, CMake
  package config, AVX2 SIMD math (with private SLEEF), `articulus::io` (URDF and MJCF parsers, TinyXML2
  embedded), and `articulus::viewer` (Three.js and TinyXML2 embedded) with no external dependencies beyond
  standard C/C++ development headers.
- **CUDA add-on `.deb` (`libarticulus-cuda13-dev` / `libarticulus-cuda12-dev`):** Ubuntu 22.04 and
  24.04 (`amd64`). Installs alongside `libarticulus-dev` and adds the CUDA headers, `libarticulus_cuda.a`,
  and the `articulus::cuda` CMake component (native SASS for Ampere and Blackwell plus `compute_80` PTX
  for A100, Ada, Hopper and newer GPUs). Requires **CUDA Toolkit 13.4+** (NVIDIA driver 580+) for
  `cuda13`, or **CUDA Toolkit 12.9+** (NVIDIA driver 525+) for `cuda12`.
- **Relocatable `.tar.gz` archives:** built on `manylinux_2_28` for other Linux distributions, in both
  CPU-only (`articulus-v*-linux-x86_64.tar.gz`) and self-contained CUDA
  (`articulus-cuda13-v*-linux-x86_64.tar.gz` for CUDA 13.4+, `articulus-cuda12-v*-linux-x86_64.tar.gz`
  for CUDA 12.9+) variants.

On Ubuntu 22.04 or 24.04:

```sh
# CPU only (scalar, AVX2 SIMD, URDF/MJCF, viewer):
sudo apt install ./libarticulus-dev_*-ubuntu24.04_amd64.deb

# With CUDA 13 (or substitute cuda12):
sudo apt install ./libarticulus-dev_*-ubuntu24.04_amd64.deb \
                 ./libarticulus-cuda13-dev_*-ubuntu24.04_amd64.deb
```

On another Linux distribution (or without `sudo`), extract the archive anywhere and point CMake at it:

```sh
tar xzf articulus-v*-linux-x86_64.tar.gz               # or articulus-cuda13-v*-linux-x86_64.tar.gz
cmake -S your_project -B build -DCMAKE_PREFIX_PATH=/path/to/articulus-v0.1.0-linux-x86_64
```

Then find and link Articulus in your `CMakeLists.txt`:

```cmake
find_package(articulus 0.1 REQUIRED COMPONENTS io viewer)
target_link_libraries(my_app PRIVATE articulus::articulus articulus::io articulus::viewer)
```

With the CUDA add-on package (or CUDA archive) installed, add `cuda` to `COMPONENTS`, enable CUDA, and
link `articulus::cuda`:

```cmake
enable_language(CUDA)
find_package(articulus 0.1 REQUIRED COMPONENTS io cuda)
target_link_libraries(my_gpu_app PRIVATE articulus::io articulus::cuda)
```

For non-x86-64 / pre-AVX2 CPUs or pre-Ampere GPUs (compute capability < 8.0), build from source below.

### Installing with CMake


`cmake --install` writes the headers, the static helper libraries of the backends that were built,
and a relocatable CMake package. Fetch the dependencies so the SIMD math and the URDF/MJCF loaders are
included:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARTICULUS_DEPENDENCY_MODE=FETCH
cmake --build build
cmake --install build --prefix /opt/articulus
```

Then, in another project (with `CMAKE_PREFIX_PATH` containing the prefix):

```cmake
find_package(articulus 0.1 REQUIRED COMPONENTS io)
target_link_libraries(my_app PRIVATE articulus::articulus articulus::io)
```

| Target | Component | Installed when | Contents |
| --- | --- | --- | --- |
| `articulus::articulus` | always | always | the headers; links the SIMD math helper when SLEEF was found |
| `articulus::io` | `io` | `ARTICULUS_BUILD_IO=ON` | the URDF and MuJoCo XML (MJCF) parsers |
| `articulus::viewer` | `viewer` | `ARTICULUS_BUILD_VIEWER=ON` | the browser viewer, with its page and Three.js 0.160.0 (MIT) embedded in the library |
| `articulus::cuda` | `cuda` | `ARTICULUS_BUILD_CUDA=ON` | the CUDA backend; the consumer also needs `enable_language(CUDA)` |

SLEEF and TinyXML2 stay private: consumers never look for them. TinyXML2 is compiled into the
libraries when its sources are available, and otherwise its archive is installed under a private name
next to them, as the SLEEF archive always is (`libarticulus_private_sleef.a`).

A package minor version is only compatible with itself until 1.0. A prebuilt shared SLEEF or
TinyXML2 (`ARTICULUS_REQUIRE_STATIC_DEPENDENCIES=OFF`) cannot be packaged, so it turns the install
rules off with a warning. Use `ARTICULUS_INSTALL=OFF` to omit them yourself; it defaults to `ON` in a
top-level project and `OFF` with the Python bindings or under `add_subdirectory`.

Set `ARTICULUS_NATIVE_ARCHITECTURE` to a baseline such as `x86-64-v3` for a package that will be
used on other machines. The architecture is part of the package: consumers compile with the same
`-march` as the libraries in every configuration, which is what gives them the AVX2 SIMD path. With
`ARTICULUS_ENABLE_NATIVE_ARCHITECTURE=OFF` no flag is added, and consumers choose for themselves.

`ctest` covers this with `articulus_install`, which installs the build tree to a temporary prefix
and builds and runs the project in `tests/install` against it.

### Building inside your project

Without installing, add the repository to your build with `add_subdirectory(articulus)` (or
`FetchContent`) and link the same `articulus::` targets. [Building from source](../developers/building.md)
lists every option, the dependency modes and the CUDA settings.

## Next

[Quickstart](quickstart.md): from a URDF or MJCF to dynamics and gradients in five minutes.
