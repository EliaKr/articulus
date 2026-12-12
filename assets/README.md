# Robot assets

This directory contains the URDF and MJCF robot fixtures used by the examples,
tests, and benchmarks.

The URDF directories under `urdf/` include visual and collision mesh assets
used by the browser viewer (`articulus::viz` / `articulus.viz`) and guided
examples (they are not required by Articulus' kinematics and dynamics parser,
and are excluded from the Python source distribution to keep it small). The
MJCF fixtures under `mjcf/` are XML-only.

The currently supported fixtures are:

URDF (`urdf/`):
- `urdf/a1/a1.urdf`
- `urdf/g1/g1_23dof.urdf`
- `urdf/go2/go2.urdf`
- `urdf/panda/panda.urdf`
- `urdf/panda/panda_no_mimic.urdf`
- `urdf/talos/talos.urdf`
- `urdf/talos/talos_no_mimic.urdf`
- `urdf/talos/talos_reduced.urdf`

MuJoCo XML / MJCF (`mjcf/`, XML-only fixtures from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and [MuJoCo](https://github.com/google-deepmind/mujoco)):
- `mjcf/go2/go2.xml` (Unitree Go2 quadruped)
- `mjcf/panda/panda.xml` (Franka Emika Panda arm + mimic gripper)
- `mjcf/ur5e/ur5e.xml` (Universal Robots UR5e arm)
- `mjcf/humanoid/humanoid.xml` (MuJoCo 27-DoF humanoid, `inertiafromgeom`)
