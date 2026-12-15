# Models, URDF, and MJCF

A `Model` is a robot's kinematic tree: bodies, joints, inertias, frames and gravity. It is read-only once
in use. [Tutorial 1](../tutorials/01-models.md) is a gentler start.

## Loading a URDF

=== "Python"

    ```python
    import articulus as arti

    model = arti.load_urdf("robot.urdf")                            # a fixed base (an arm)
    model = arti.load_urdf("go2.urdf", free_floating_base=True)     # a mobile robot: add an SE(3) base
    model32 = model.to_float32()                                    # single precision
    ```

=== "C++"

    ```cpp
    #include <articulus/io/urdf.hpp>   // links articulus::io

    const articulus::Model<double> arm = articulus::urdf::load_file("robot.urdf");

    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;     // a mobile robot: add an SE(3) base
    const articulus::Model<double> go2 = articulus::urdf::load_file("go2.urdf", options);
    ```

- The URDF loader is optional: it is a separate library (`articulus::io`), not part of the header-only
  core. `ARTICULUS_BUILD_IO=OFF` leaves it out.
- **Floating base.** URDF files of mobile robots usually leave out the base's six degrees of freedom.
  `free_floating_base` adds them as one SE(3) joint: 7 configuration coordinates (a unit quaternion
  `(w, x, y, z)`, then a position) and 6 velocity coordinates (angular, then linear, in the base frame).
- **Meshes** next to the URDF are used by the viewer only. The kinematics and dynamics ignore them.

### Loader options

The same names in Python (keyword arguments) and C++ (`UrdfOptions` fields):

| Option | Default | Effect |
|---|---|---|
| `free_floating_base` | off | add an SE(3) joint between the world and the root link |
| `merge_fixed_joints` | on | merge links joined by fixed joints into one body; keep each merged link as a frame |
| `add_visual_frames` | on | add a frame per visual geometry (`link::visual::mesh`) |
| `add_collision_frames` | on | add a frame per collision geometry (`link::collision[0]`) |
| `add_inertial_frames` | off | add a frame at each link's inertial origin |
| `allow_mimic_joints` | off | load mimic joints as independent joints; the relation is ignored |
| `constrain_mimic_joints` | off | enforce mimic joints in every algorithm ([Mimic joints](../concepts/mimic.md)) |
| `check_inertia` | on | reject a model in which a joint moves no inertia (see below) |

- **Mimic joints** are rejected unless one of the two mimic options is set, so that nothing is silently
  wrong.
- **Merged links** keep their poses and Jacobians, as frames. With `merge_fixed_joints` off, every URDF
  link stays a body.

## Loading an MJCF (MuJoCo XML)

Articulus also loads MuJoCo XML (`.xml` / `<mujoco>`) models using the same optional TinyXML2 target
(`articulus::io`):

=== "Python"

    ```python
    import articulus as arti

    model = arti.load_mjcf("scene.xml")                                   # resolves <include file="..."/>
    model = arti.parse_mjcf(xml_text, apply_joint_dynamics=True)          # activate damping & frictionloss
    ```

=== "C++"

    ```cpp
    #include <articulus/io/mjcf.hpp>   // links articulus::io

    articulus::mjcf::MjcfOptions options;
    options.apply_joint_dynamics = true;
    const articulus::Model<double> model = articulus::mjcf::load_file("scene.xml", options);
    ```

Supported MJCF features include `<include file="..."/>`, `<compiler>` (`angle`, `eulerseq`, `autolimits`,
`inertiafromgeom`), `<option gravity="..."/>`, nested `<default class="..."/>` and `childclass`
inheritance, all orientation attributes (`quat`, `euler`, `axisangle`, `xyaxes`, `zaxis`), multi-joint
bodies (`hinge`, `slide`, `ball`, `free` / `<freejoint/>`) with non-zero joint `pos` and `ref`, analytic
`inertiafromgeom` (`sphere`, `box`, `cylinder`, `capsule`, `ellipsoid`, `fromto`), `<site>` / `<geom>`
frames, `<actuator>` effort limits (`ctrlrange * gear`, `forcerange`), and linear `<equality><joint>`
mimic constraints.

## Building a model in code

=== "Python"

    ```python
    import numpy as np

    model = arti.Model()
    base = model.add_free_floating_base("base", arti.Inertia(5.0, np.zeros(3), np.eye(3)))
    placement = np.eye(4)                                   # child to parent, at zero joint position
    placement[2, 3] = 0.2
    link = model.add_body("link", base, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), placement,
                          arti.Inertia(1.0, np.array([0.0, 0.0, 0.1]), 0.01 * np.eye(3)),
                          position_limits=(-1.5, 1.5))
    model.add_frame("tool", link, placement)
    arti.check_joint_space_inertia(model)                  # raises if a joint moves no inertia
    ```

=== "C++"

    ```cpp
    articulus::Model<double> model;
    const auto base_inertia = articulus::SpatialInertia<double>::from_com(
        5.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>::identity());
    const int base = model.add_free_floating_base("base", base_inertia);
    auto placement = articulus::SE3<double>::identity(); // child to parent, at zero joint position
    placement.translation.z = 0.2;
    const int link = model.add_body("link", base,
        articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }), placement,
        articulus::SpatialInertia<double>::from_com(
            1.0, { 0.0, 0.0, 0.1 }, articulus::Mat3<double>::identity() * 0.01));
    model.add_frame("tool", link, placement);
    articulus::check_joint_space_inertia(model); // throws if a joint moves no inertia
    ```

- **Bodies** are added parent first. Body 0 is the fixed world: `add_root()` creates it, and
  `add_free_floating_base` creates it together with an SE(3) base.
- **Inertias** are given at the body's center of mass, in the body frame.
- **Joints:** `revolute`, `continuous` (`continuous_rotation` in C++), `prismatic`, `fixed`, `cylindrical`, `screw`, `translation3`,
  and the manifold joints `so2`, `so3`, `se2`, `se3`.
- **Mimic joints** are `add_mimic_body`, with a multiplier and an offset on their source joint.

## Checking a model

- **`check_joint_space_inertia(model)`** runs one ABA pass and rejects a joint whose subtree has no inertia
  about its motion: a massless link at the end of a chain, for example. On such a model ABA returns NaN and
  CRBA a singular matrix. The URDF loader runs it unless `check_inertia` is off. Call it yourself on a model
  built in code.
- **Print the model** (Python: `print(model)`, `model.body_names`, `model.joint_kinds`, `model.frame_names`)
  and **look at it** in the [viewer](viewer.md).

## The URDF support

| URDF joint | Articulus joint | Notes |
|---|---|---|
| `revolute` | `RevoluteJoint` | an angle; it accumulates turns |
| `continuous` | `ContinuousRotationJoint` | an angle kept in $[-\pi, \pi]$ by `integrate` and `difference` |
| `prismatic` | `PrismaticJoint` | |
| `planar` | `SE2Joint` | the URDF axis is the plane's normal |
| `floating` | `SE3Joint` | |
| `spherical` (extension) | `SO3Joint` | a unit quaternion |
| `fixed` | merged into its parent | kept as a frame |

- **Origins** compose as `Rz(rpy.z) * Ry(rpy.y) * Rx(rpy.x)`.
- **Inertias** are stored as mass, center of mass and rotational inertia about the center of mass, in the
  link frame.
- **Validation.** The loader checks the XML structure, link and joint names, the tree, the joint types,
  every number (finite, read in the C locale, so `"1,5"` and `"2kg"` are rejected), inertias, limits,
  `<dynamics>` values, and nonzero axes. Errors throw `std::invalid_argument` (C++) or `ValueError`
  (Python), naming what is wrong.
- **`<dynamics>` tags** (damping, friction) are read but not applied. `with_joint_info_dynamics` applies
  them ([Armature, damping and friction](parameters.md#armature-damping-and-friction)).
- **`<limit>` tags** are stored. Only `is_configuration_valid` and `random_configuration` use them.

## The bundled robots

`assets/urdf/` holds A1, G1 (23 DoF), Go2, Panda and Talos. The [guided examples](../examples/index.md)
load them through the same loader — for example, `01_inverse_kinematics` runs on Panda, `03_contact_simulation`
on Go2, and `09_multi_robot_viewer` displays multiple robots side by side in the viewer.

**C++ API reference:** [`Model`, joints & contacts](../reference/cpp/articulus/model.md), [`articulus::urdf`](../reference/cpp/urdf.md), [`articulus::mjcf`](../reference/cpp/mjcf.md).
