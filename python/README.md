# Articulus for Python

Python bindings (nanobind) of the Articulus rigid-body dynamics library: forward kinematics,
geometric Jacobians and their time derivatives, center of mass, RNEA, ABA, CRBA, the inverse mass
matrix and analytical derivatives, mimic joints, URDF and MJCF loaders, and packed-SIMD batch evaluation of
many robots. Models exist in `float64` (`Model`) and `float32` (`Model32`); every function works in
the precision of its model.

```python
import numpy as np
import articulus as arti

model = arti.load_urdf("go2.urdf", free_floating_base=True)      # float64 Model
q = arti.random_configuration(model, seed=0)
v = np.zeros(model.nv); a = np.zeros(model.nv)

tau = arti.rnea(model, q, v, a)                  # inverse dynamics
a2  = arti.aba(model, q, v, tau)                 # forward dynamics
M   = arti.crba(model, q)                        # (nv, nv) mass matrix
J   = arti.frame_jacobian(model, q, model.frame_index("FL_foot"))   # (6, nv), angular rows first
com, vcom, acom = arti.center_of_mass(model, q, v, a)

# reuse output buffers (no allocation): pass out=
out = np.empty(model.nv)
arti.rnea(model, q, v, a, out=out)

# several targets for one state: cache the joint columns (and their time derivatives) once
arti.forward_velocities(model, q, v)
arti.compute_jacobians_time_derivative(model)
dJ = arti.frame_jacobian_time_derivative(model, model.frame_index("FL_foot"))

# many robots at once (packed SIMD): robot-major layout, (batch, dim)
import articulus.batch as batch
ws = batch.BatchWorkspace(model, 256, threads=4)
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(256)], axis=0)   # (256, nq)
tau_batch = batch.rnea(ws, Q, np.zeros((256, model.nv)), np.zeros((256, model.nv)))    # (256, nv)
```

Conventions: spatial vectors and Jacobian rows are `[angular; linear]`; poses are `4x4` homogeneous
matrices; a Jacobian is returned as a Fortran-ordered `(6, nv)` array; `ReferenceFrame.LOCAL`,
`LOCAL_WORLD_ALIGNED` and `WORLD` select the axes and origin of returned motions and Jacobians.
Inputs must be numpy arrays (other dtypes are converted). Core numerical bindings follow the C++ size/index rules;
the optional viewer binding additionally validates pose shapes, finite values and primitive dimensions before serving
JSON (see [the Python guide](https://lar.upatras.gr/articulus/guides/python/)). C++ `std::invalid_argument` maps to `ValueError`, `std::out_of_range` to `IndexError`
and `std::logic_error` to `RuntimeError`.

## Installing

Wheels on PyPI (Linux x86-64 with AVX2, CPython 3.10-3.14):

```sh
pip install articulus                        # CPU: scalar and packed-SIMD batch algorithms
pip install "articulus[jax]"                 # + JAX XLA FFI support (CPU SIMD)
pip install "articulus[cuda13]"              # + articulus.cuda, CUDA 13 (NVIDIA driver 580 or newer)
pip install "articulus[cuda12]"              # + articulus.cuda, CUDA 12 (NVIDIA driver 525 or newer)
pip install "articulus[cuda13]" "jax[cuda13]" # + CUDA 13 + JAX GPU (or cuda12)
```

The CUDA plugins carry native code for Ampere, Ada, Hopper and Blackwell GPUs (compute capability 8.0 and
newer) and need no CUDA toolkit; older GPUs need a source build with `ARTICULUS_BUILD_CUDA=ON`.
`articulus.torch` and `articulus.jax` are optional integrations (see the
[PyTorch](https://lar.upatras.gr/articulus/guides/pytorch/) and
[JAX](https://lar.upatras.gr/articulus/guides/jax/) guides).

## Building

```sh
pip install .                     # scikit-build-core; fetches TinyXML2/SLEEF if they are missing
pip install . -Ccmake.define.ARTICULUS_DEPENDENCY_MODE=PREBUILT \
              -Ccmake.define.ARTICULUS_PREBUILT_PREFIX=/path/to/prefix   # offline
```

Add `-Ccmake.define.ARTICULUS_BUILD_CUDA=ON` to also build the CUDA batch backend into the package
(`articulus.cuda`; see [the CUDA guide](https://lar.upatras.gr/articulus/guides/cuda/)).

For development, configure the repository with `-DARTICULUS_BUILD_PYTHON=ON`, build the `_core`
target and run `PYTHONPATH=<build>/python python -m pytest python/tests`.
