# Installation

Articulus is a C++17 library with Python bindings. Pick the route that matches how you will use it.

| You want | Install |
|---|---|
| Python, CPU (scalar, SIMD batches, PyTorch) | `pip install articulus` |
| Python with a CUDA GPU | `pip install articulus[cuda13]` or `articulus[cuda12]` |
| C++ | the header-only core, or `cmake --install` for the URDF loader, viewer and CUDA backend |

## Python

Wheels on PyPI (Linux x86-64 with AVX2, CPython 3.10-3.14):

```sh
pip install articulus             # CPU: scalar and packed-SIMD batch algorithms, viewer
pip install articulus[cuda13]     # + articulus.cuda, CUDA 13 (NVIDIA driver 580 or newer)
pip install articulus[cuda12]     # + articulus.cuda, CUDA 12 (NVIDIA driver 525 or newer)
```

The CUDA plugins carry native code for Ampere, Ada, Hopper and Blackwell GPUs (compute capability 8.0 and
newer) and need no CUDA toolkit; older GPUs need a source build with `ARTICULUS_BUILD_CUDA=ON`.
`articulus.torch` needs PyTorch, which is not a dependency: `pip install torch`.

Check the installation:

```python
import numpy as np
import articulus as arti

model = arti.Model()
model.add_free_floating_base(inertia=arti.Inertia(1.0, np.zeros(3), np.eye(3)))   # a 1 kg body
print(arti.aba(model, arti.neutral(model), np.zeros(6), np.zeros(6)))   # free fall: [0 0 0 0 0 -9.81]
print("CUDA:", arti.cuda is not None and arti.cuda.is_available())
```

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

Core numerical bindings generally follow the C++ API: array sizes, shapes, body and frame indices and workspace/model
pairing are the caller's responsibility, and a wrong one is undefined behaviour, as it is in C++ (an array too short
for the model is read out of bounds). The optional viewer binding is different where browser protocol safety requires
it: it validates its own pose and geometry inputs and raises `ValueError` for malformed shapes, non-finite values and
invalid dimensions. For all bindings, numpy arrays of the model's dtype are accepted (other dtypes are converted,
lists are rejected with `TypeError`), and C++ library errors are mapped to exceptions. The library's optional runtime
validation follows the project option
`ARTICULUS_ENABLE_RUNTIME_VALIDATION`, off by default as in C++ builds; turn it on for debugging with
`-Ccmake.define.ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON` (pip) or `-DARTICULUS_ENABLE_RUNTIME_VALIDATION=ON`
(CMake). It then catches, among others, a workspace of another model, non-finite parameters, an uncomputed cached
state (`RuntimeError`) and a non-positive ABA inertia; `arti.has_runtime_validation` tells which build you have (the
tests that need it are skipped without it). It does not make undersized arrays safe: the library only receives
pointers.

## C++

The core (models, every algorithm, the SIMD backend) is header-only, with no dependency: add
`include/` to your include path and compile with C++17 or newer. The URDF loader, the viewer and the CUDA backend
are compiled libraries; build and install them with CMake.

### Installing with CMake


`cmake --install` writes the headers, the static helper libraries of the backends that were built,
and a relocatable CMake package. Fetch the dependencies so the SIMD math and the URDF loader are
included:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARTICULUS_DEPENDENCY_MODE=FETCH
cmake --build build
cmake --install build --prefix /opt/articulus
```

Then, in another project (with `CMAKE_PREFIX_PATH` containing the prefix):

```cmake
find_package(articulus 0.1 REQUIRED COMPONENTS urdf)
target_link_libraries(my_app PRIVATE articulus::articulus articulus::urdf)
```

| Target | Component | Installed when | Contents |
| --- | --- | --- | --- |
| `articulus::articulus` | always | always | the headers; links the SIMD math helper when SLEEF was found |
| `articulus::urdf` | `urdf` | the URDF loader is built | the URDF parser |
| `articulus::viewer` | `viewer` | `ARTICULUS_BUILD_VIEWER=ON` | the browser viewer, with its page embedded in the library |
| `articulus::cuda` | `cuda` | `ARTICULUS_BUILD_CUDA=ON` | the CUDA backend; the consumer also needs `enable_language(CUDA)` |

SLEEF and TinyXML2 stay private: consumers never look for them. TinyXML2 is compiled into the
libraries when its sources are available, and otherwise its archive is installed under a private name
next to them, as the SLEEF archive always is (`libarticulus_private_sleef.a`).

A package minor version is only compatible with itself until 1.0. A prebuilt shared SLEEF or
TinyXML2 (`ARTICULUS_REQUIRE_STATIC_DEPENDENCIES=OFF`) cannot be packaged, so it turns the install
rules off with a warning. Use `ARTICULUS_INSTALL=OFF` to omit them yourself; it defaults to `ON` in a
top-level project and `OFF` with the Python bindings or under `add_subdirectory`.

Set `ARTICULUS_NATIVE_ARCHITECTURE` to a baseline such as `x86-64-v3` for a package that will be
used on other machines. The architecture is part of the package: Release consumers compile with the
same `-march` as the libraries, which is what gives them the AVX2 SIMD path. With
`ARTICULUS_ENABLE_NATIVE_ARCHITECTURE=OFF` no flag is added, and consumers choose for themselves.

`ctest` covers this with `articulus_install`, which installs the build tree to a temporary prefix
and builds and runs the project in `tests/install` against it.

### Building inside your project

Without installing, add the repository to your build with `add_subdirectory(articulus)` (or
`FetchContent`) and link the same `articulus::` targets. [Building from source](../developers/building.md)
lists every option, the dependency modes and the CUDA settings.

## Next

[Quickstart](quickstart.md): from a URDF to dynamics and gradients in five minutes.
