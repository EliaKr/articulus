# Robot assets

This directory contains the URDF-only robot fixtures used by the examples,
tests, and benchmarks.

Only URDF and MJCF XML files are kept here intentionally. Visual and collision mesh files
are not required by Articulus' kinematics and dynamics parser and are not
bundled at this stage. The mesh filenames remain in the URDF as source
metadata for applications that resolve them separately.

The currently supported fixtures are:

URDF (`urdf/`):
- `urdf/a1/a1.urdf`
- `urdf/g1/g1_23dof.urdf`
- `urdf/go2/go2.urdf`
- `urdf/panda/panda.urdf`
- `urdf/talos/talos.urdf`

MuJoCo XML / MJCF (`mjcf/`, XML-only fixtures from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and [MuJoCo](https://github.com/google-deepmind/mujoco)):
- `mjcf/go2/go2.xml` (Unitree Go2 quadruped)
- `mjcf/panda/panda.xml` (Franka Emika Panda arm + mimic gripper)
- `mjcf/ur5e/ur5e.xml` (Universal Robots UR5e arm)
- `mjcf/humanoid/humanoid.xml` (MuJoCo 27-DoF humanoid, `inertiafromgeom`)
