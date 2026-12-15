# C++ API Reference

Articulus is a header-only C++17 library (`articulus::articulus`) with optional targets for the URDF/MJCF loader (`articulus::io`),
CUDA backend, and embedded browser viewer. The headers live under
[`include/articulus/`](https://github.com/upatras-lar/articulus/tree/master/include/articulus).

This reference is generated directly from the public headers' comments at doc build time via Doxygen XML, so
it stays in sync with the source and integrates with the site's search and navigation. Algorithm entries
document their mathematical definition, frames and conventions, memory layout, complexity, and links to the
[mathematics guide](../articulus_math.pdf) (with SIMD and CUDA overloads cross-referencing the scalar
routines).

## Main types and algorithms

| Area | Key symbols | Header(s) | Guides |
| --- | --- | --- | --- |
| Core math | [`Vec2`](cpp/articulus/math.md#articulus.Vec2), [`Vec3`](cpp/articulus/math.md#articulus.Vec3), [`Mat3`](cpp/articulus/math.md#articulus.Mat3) | `articulus/math/*.hpp` | |
| Spatial algebra | [`SpatialMotion`](cpp/articulus/spatial.md#articulus.SpatialMotion), [`SpatialForce`](cpp/articulus/spatial.md#articulus.SpatialForce), [`SpatialInertia`](cpp/articulus/spatial.md#articulus.SpatialInertia), [`SpatialTransform`](cpp/articulus/spatial.md#articulus.SpatialTransform), [`ReferenceFrame`](cpp/articulus/spatial.md#articulus.ReferenceFrame) | `articulus/spatial/*.hpp` | [Frames](../concepts/frames.md) |
| Manifolds & Lie groups | [`Quaternion`](cpp/articulus/manifold.md#articulus.Quaternion), [`SO2`](cpp/articulus/manifold.md#articulus.SO2), [`SO3`](cpp/articulus/manifold.md#articulus.SO3), [`SE2`](cpp/articulus/manifold.md#articulus.SE2), [`SE3`](cpp/articulus/manifold.md#articulus.SE3) | `articulus/manifold/*.hpp` | [Configurations](../concepts/configurations.md) |
| Model & contacts | [`Model`](cpp/articulus/model.md#articulus.Model), [`ModelView`](cpp/articulus/model.md#articulus.ModelView), [`JointModel`](cpp/articulus/model.md#articulus.JointModel), [`ContactSet`](cpp/articulus/model.md#articulus.ContactSet), [`BatchState`](cpp/articulus/model.md#articulus.BatchState) | `articulus/model/*.hpp`, `articulus/batch/batch.hpp` | [Models](../guides/models.md), [Contacts](../guides/contacts.md) |
| Workspaces | [`Workspace`](cpp/articulus/workspaces.md#articulus.Workspace), [`DerivativeWorkspace`](cpp/articulus/workspaces.md#articulus.DerivativeWorkspace), [`JvpWorkspace`](cpp/articulus/workspaces.md#articulus.JvpWorkspace), [`VjpWorkspace`](cpp/articulus/workspaces.md#articulus.VjpWorkspace) | `articulus/algorithm/*workspace.hpp` | [Workspaces](../concepts/workspaces.md) |
| Scalar kinematics | [`forward_kinematics`](cpp/articulus/kinematics.md#articulus.forward_kinematics), [`frame_jacobian`](cpp/articulus/kinematics.md#articulus.frame_jacobian), [`center_of_mass`](cpp/articulus/kinematics.md#articulus.center_of_mass) | `articulus/articulus.hpp` | [One robot on the CPU](../guides/cpu.md) |
| Scalar dynamics | [`rnea`](cpp/articulus/dynamics.md#articulus.rnea), [`aba`](cpp/articulus/dynamics.md#articulus.aba), [`crba`](cpp/articulus/dynamics.md#articulus.crba), [`inverse_mass_matrix`](cpp/articulus/dynamics.md#articulus.inverse_mass_matrix), [`centroidal_momentum`](cpp/articulus/dynamics.md#articulus.centroidal_momentum) | `articulus/articulus.hpp` | [One robot on the CPU](../guides/cpu.md), [Centroidal](../guides/centroidal.md) |
| Scalar derivatives | [`rnea_derivatives`](cpp/articulus/dynamics-derivatives.md#articulus.rnea_derivatives), [`aba_derivatives`](cpp/articulus/dynamics-derivatives.md#articulus.aba_derivatives), [`rnea_jvp`](cpp/articulus/dynamics-derivatives.md#articulus.rnea_jvp), [`aba_vjp`](cpp/articulus/dynamics-derivatives.md#articulus.aba_vjp) | `articulus/algorithm/*_{derivatives,jvp,vjp}.hpp` | [Differentiation](../differentiation/index.md) |
| Constrained dynamics | [`constrained_aba`](cpp/articulus/contacts.md#articulus.constrained_aba), [`impulse_dynamics`](cpp/articulus/contacts.md#articulus.impulse_dynamics), [`contact_jacobian`](cpp/articulus/contacts.md#articulus.contact_jacobian) | `articulus/algorithm/contacts*.hpp`, `constrained_dynamics*.hpp` | [Constrained dynamics](../guides/contacts.md#constrained-dynamics) |
| Configuration operations | [`integrate`](cpp/articulus/configuration.md#articulus.integrate), [`difference`](cpp/articulus/configuration.md#articulus.difference), [`interpolate`](cpp/articulus/configuration.md#articulus.interpolate), [`neutral`](cpp/articulus/configuration.md#articulus.neutral) | `articulus/algorithm/configuration*.hpp` | [Configuration derivatives](../differentiation/kinematics.md#configuration) |
| SIMD batches | [`articulus::simd::Workspace`](cpp/simd/index.md#articulus.simd.Workspace), [`articulus::simd::Batch`](cpp/simd/index.md#articulus.simd.Batch), batched algorithms & `step` | `articulus/simd.hpp` | [SIMD batches](../guides/simd.md) |
| CUDA batches | [`articulus::cuda::DeviceModel`](cpp/cuda/index.md#articulus.cuda.DeviceModel), [`articulus::cuda::Batch`](cpp/cuda/index.md#articulus.cuda.Batch), batched CUDA algorithms & `step` | `articulus/cuda.hpp` | [CUDA batches](../guides/cuda.md) |
| URDF loader | [`articulus::urdf::load_file`](cpp/urdf.md#articulus.urdf.load_file), [`UrdfOptions`](cpp/urdf.md#articulus.urdf.UrdfOptions) | `articulus/io/urdf.hpp` | [Models, URDF, and MJCF](../guides/models.md) |
| MJCF loader | [`articulus::mjcf::load_file`](cpp/mjcf.md#articulus.mjcf.load_file), [`MjcfOptions`](cpp/mjcf.md#articulus.mjcf.MjcfOptions) | `articulus/io/mjcf.hpp` | [Models, URDF, and MJCF](../guides/models.md) |
| Browser viewer | [`articulus::viz::Viewer`](cpp/viz.md#articulus.viz.Viewer), [`ViewerScene`](cpp/viz.md#articulus.viz.ViewerScene) | `articulus/viz/viewer.hpp` | [Viewer](../guides/viewer.md) |

## Namespaces

All public code lives under `articulus::`:

* [`articulus`](cpp/articulus/index.md): scalar core types, math, spatial algebra, Lie groups, models,
  workspaces, kinematics, dynamics, contacts, configuration operations, and analytical derivatives
* [`articulus::simd`](cpp/simd/index.md): packed-SIMD batched algorithms, thread pools, workspaces, and
  semi-implicit Euler simulation steps
* [`articulus::cuda`](cpp/cuda/index.md): GPU device models, batched CUDA buffers, zero-copy device bindings,
  and batched CUDA algorithms
* [`articulus::urdf`](cpp/urdf.md): URDF file and string loading (`UrdfOptions`, `load_file`, `parse`)
* [`articulus::mjcf`](cpp/mjcf.md): MuJoCo XML (MJCF) file and string loading (`MjcfOptions`, `load_file`, `parse`)
* [`articulus::viz`](cpp/viz.md): embedded browser viewer for single robots and multi-robot scenes

## Building against the C++ library

The core algorithms are header-only: include `<articulus/articulus.hpp>` (plus `<articulus/simd.hpp>`,
`<articulus/cuda.hpp>`, `<articulus/io/urdf.hpp>`, or `<articulus/viz/viewer.hpp>` as needed) and link
against the CMake targets `articulus::articulus`, `articulus::io`, `articulus::cuda`, or `articulus::viewer`
(see [Installation](../getting-started/installation.md#c)).

For the Python bindings, see the [Python API Reference](python/index.md) and the
[Python guide](../guides/python.md).
