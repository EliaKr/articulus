# Models and URDF

Real robots are normally created by the URDF target:

```cpp
const articulus::Model<double> model = articulus::urdf::load_file("robot.urdf");
```

URDF loading is optional and is not part of the dependency-free core.

For a robot whose URDF omits its simulator-provided floating base, request an
SE(3) base while loading:

```cpp
articulus::urdf::UrdfOptions options;
options.free_floating_base = true;
const articulus::Model<double> model
    = articulus::urdf::load_file("robot.urdf", options);
```

For programmatically constructed models, use the corresponding convenience
function. It creates the fixed universe at body zero and returns the physical
base body at body one:

```cpp
articulus::Model<double> model;
const auto base_inertia = articulus::SpatialInertia<double>::from_com(
    5.0, {0.0, 0.0, 0.0}, articulus::Mat3<double>::identity());
const int base = model.add_free_floating_base("base", base_inertia);
model.add_body("link", base, articulus::JointModel<double>::revolute({0.0, 0.0, 1.0}),
    articulus::SE3<double>::identity());
```

The base contributes seven configuration coordinates and six tangent,
velocity, and acceleration coordinates. Its Articulus configuration layout is
`(quaternion[w,x,y,z], translation[3])`, and its tangent layout is
`(angular[3], linear[3])`.

## Repository robot assets

The repository includes URDF fixtures for A1, G1 (23 DoF), Go2, Panda, and Talos in `assets/urdf`; the guided
examples load them through the same public parser API used by an application (`01_basics --robot NAME` runs the
kinematics and dynamics on any of them, `10_visualize_robot` shows them, and `11_multi_robot_viewer` places two of
them in one scene). Fixed-connected links are merged by
default and remain available as frames. Mesh files, when present next to the URDFs, are used by the viewer only;
the kinematics and dynamics ignore them.

## URDF boundary

The private parser supports fixed, revolute, continuous, prismatic, planar,
spherical, and floating URDF joints. `continuous` maps to
`ContinuousRotationJoint`, while `revolute` maps to the unwrapped
`RevoluteJoint`. Planar joints map to `SE2Joint` and use the URDF axis as the
plane normal. Spherical is retained as a supported extension and maps to
`SO3Joint`. URDF origins use the standard
`Rz(rpy.z) * Ry(rpy.y) * Rx(rpy.x)` composition. Link inertias are stored as
mass, center of mass, and rotational inertia about the COM expressed in the
link frame.

The parser validates XML structure, link names, root topology, joint references,
supported joint types, numeric attributes (finite, the whole text a number, read
in the C locale whatever the process locale, so `"1,5"` and `"2kg"` are
rejected), inertial structure, joint limits, dynamics values, duplicate
parent/joint relationships, and non-zero axes for scalar-axis and planar joints.
After parsing, `UrdfOptions::check_inertia` (on by default) runs
`check_joint_space_inertia(model)`: one ABA articulated-inertia pass at a fixed
random configuration that throws `std::invalid_argument`, naming the body, when
a joint moves no inertia (a massless link or subtree on a moving joint), since
such a model makes ABA return NaN and CRBA a singular matrix. Call
`check_joint_space_inertia` yourself after building or editing a model in code.
Mimic joints are rejected by default. Set
`UrdfOptions::allow_mimic_joints` to load them as ordinary independent
coordinates (the relation is informational), or
`UrdfOptions::constrain_mimic_joints` to enforce it (see "Mimic joints" below).
URDF parsing is not part of the dependency-free core and can be disabled with
`ARTICULUS_BUILD_URDF=OFF`.

`UrdfOptions::merge_fixed_joints` defaults to `true`. Each connected component
of fixed joints is represented by one body, with all component inertias shifted
and rotated into the retained anchor-link frame. Removed link names are added
as frames, so their poses and Jacobians remain available. The retained anchor
body itself is already the corresponding link frame. Visual and collision
origins are added as frames by default using names such as
`link::visual::mesh` and `link::collision[0]`; inertial origins can be enabled
with `UrdfOptions::add_inertial_frames`. Set `merge_fixed_joints` to `false`
to preserve one model body per URDF link.
