# Robot assets

This directory contains the URDF-only robot fixtures used by the examples,
tests, and benchmarks.

Only URDF files are kept here intentionally. Visual and collision mesh files
are not required by Articulus' kinematics and dynamics parser and are not
bundled at this stage. The mesh filenames remain in the URDF as source
metadata for applications that resolve them separately.

The currently supported fixtures are:

- `urdf/a1/a1.urdf`
- `urdf/g1/g1_23dof.urdf`
- `urdf/go2/go2.urdf`
- `urdf/panda/panda.urdf`
- `urdf/talos/talos.urdf`
