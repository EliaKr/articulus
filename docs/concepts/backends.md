# One core, three backends

The scalar, SIMD and CUDA backends are not three implementations: the equations and recursions live once, in templates that each backend instantiates with its own storage and scheduling.

## Design boundary

The `articulus` target is an interface/header-only target. It contains the
fixed-size math, Lie-group, spatial, model, workspace, and CPU algorithm code.
The default scalar path does not include Eigen, TinyXML2, Pinocchio, Boost, or
any other third-party header or library. When enabled, CPU SIMD builds add a
private static SLEEF wrapper and link SLEEF through the build graph. SLEEF
headers and types are not exposed by the Articulus API; disable this optional
backend with `ARTICULUS_ENABLE_SLEEF=OFF` for a completely header-only target.

The optional `articulus_io` (`articulus::io`) target contains the URDF and MJCF loaders. TinyXML2
is used only in `src/urdf.cpp` and `src/mjcf.cpp`; when its source tree is available, TinyXML2 is
compiled into the static parser archive. Pinocchio is used only by the optional
comparison tests. The dependency-cache CMake project builds those private test
and parser dependencies as static local artifacts.

## One algorithmic core, multiple execution contexts

The scalar, SIMD, and CUDA implementations are not three independent copies
of the kinematics and dynamics algorithms. The equations and topological
recursions live once in the internal `articulus::detail::algorithm_core`
headers, including `core/kinematics.hpp`, `core/motion.hpp`,
`core/jacobian.hpp`, `core/rnea.hpp`, `core/aba.hpp`, `core/crba.hpp`, and
`core/configuration.hpp`.

Those core functions are templates over a small context interface. A context
supplies model data, indexed workspace access, joint operations, and the
scalar type used for arithmetic:

| Context | Supplies | Used by |
| --- | --- | --- |
| `KinematicsContext` | joint transforms, body poses, and frame poses | scalar, SIMD, CUDA |
| `DynamicsContext` | body spatial velocities, accelerations, forces, and articulated-body scratch | scalar, SIMD, CUDA |
| `JacobianContext` | motion-subspace columns and Jacobian storage | scalar, SIMD, CUDA |
| `ConfigurationContext` | manifold joint operations and `q`/`v` indexing | scalar, SIMD, CUDA |

The scalar context stores ordinary values, the SIMD context stores packed
values for several independent robots, and the CUDA context addresses one
robot environment in device-resident arrays. Backend entry points are then
responsible for validation, input/output movement, traversal scheduling, and
kernel or worker launch. This keeps the mathematical implementation in one
place while allowing each backend to specialize storage and parallelism. The
context types are internal implementation contracts; users program against
`Model`, `Workspace`, `Batch`, and the algorithm functions.
