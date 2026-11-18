# Viewer

Articulus's viewer is a small web server inside your program: open the address it prints in any browser, on the same machine or over the network, and every `update` shows the robot's new configuration. It shows one robot or a scene of several robots and simple shapes, and it never simulates anything itself.

![The viewer showing the Go2 quadruped](../assets/viewer/go2.webp)

The viewer is part of the Python wheels (`articulus.viz`); C++ builds need `-DARTICULUS_BUILD_VIEWER=ON`. [Tutorial 10](../tutorials/10-viewer.md) is a gentler start.

![The G1 humanoid](../assets/viewer/g1.webp){ width="360" }
![Go2, the Panda arm, a box and a cylinder in one scene](../assets/viewer/multi-robot.webp){ width="560" }

## C++

The optional viewer is enabled with `-DARTICULUS_BUILD_VIEWER=ON` and serves a live WebSocket view of the model.
The original one-model constructor remains the shortest path:

```cpp
#include <articulus/viz/viewer.hpp>
#include <utility>

const auto visuals = articulus::viz::load_urdf_visual_geometry("robot.urdf", model);
articulus::viz::ViewerOptions options;
options.port = 0; // choose a free port
articulus::viz::Viewer viewer(model, visuals, options);
viewer.update(q);
```

For several robots and independent primitives, construct a `ViewerScene`. A model's `pose` places its whole
kinematic tree in the scene; each `ViewerObject` contains shapes in its own local frame. Use
`update_model(index, q)`, `update_model_pose(index, pose)`, and `update_object_pose(index, pose)` as the scene changes:

```cpp
auto left_pose = articulus::SE3<double>::identity();
left_pose.translation.x = -1.0;
auto right_pose = articulus::SE3<double>::identity();
right_pose.translation.x = 1.0;

articulus::viz::ViewerScene scene;
scene.models.push_back({"left", left_model,
    articulus::viz::load_urdf_visual_geometry("left.urdf", left_model), left_pose});
scene.models.push_back({"right", right_model,
    articulus::viz::load_urdf_visual_geometry("right.urdf", right_model), right_pose});

articulus::viz::VisualShape box;
box.kind = articulus::viz::ShapeKind::Box;
box.box_size = {0.5, 0.5, 0.3};
scene.objects.push_back({"obstacle", articulus::SE3<double>::identity(), {box}});

articulus::viz::Viewer viewer(std::move(scene), options);
viewer.update_model(0, left_q);
viewer.update_model(1, right_q);
viewer.update_object_pose(0, obstacle_pose);
```

`update_poses` and `update_model_poses` require one finite world-frame `SE3` pose per model body;
wrong counts or non-finite poses throw `std::invalid_argument`. Updates retain the latest state even before a tab
connects, so a later tab starts at the current model and object poses.

Primary mesh files are served with a size/modified-time cache key and immutable browser cache headers; dependent mesh
resources without a version query are revalidated. Unchanged meshes therefore remain in the browser cache, while
editing a primary file changes its URL and causes a fresh download. The frontend also
uses color-managed output, brighter key/fill/rim lighting, a ground plane, and soft shadows so dark robot materials
remain readable. For color-only glTF assets such as Talos, the URDF material color is used instead of near-black
imported vertex colors.

Panda and Talos contain URDF mimic declarations. By default they are rejected;
`UrdfOptions::allow_mimic_joints` loads them as independent coordinates (the
fixture example does this), and `UrdfOptions::constrain_mimic_joints` enforces
them as slaved joints with no public coordinates (kinematics, Jacobians, and
RNEA today; see [Mimic joints](../concepts/mimic.md)).

## Python

`arti.viz` (`None` when the package was built without `ARTICULUS_BUILD_VIEWER`; the wheel enables it) serves a live
3D view to a browser:

```python
viewer = arti.viz.Viewer(model, "go2.urdf", port=8765)   # the URDF file supplies the meshes; port=0 picks a free port
print(viewer.url)                                        # open it in a browser; viewer.connected_clients counts tabs
viewer.update(q)                                         # or viewer.update_poses(arti.forward_kinematics(model, q))
```

`update_poses` and `update_model_poses` accept a numpy array with shape `(num_bodies, 4, 4)` (row-major homogeneous
matrices); input dtype and strides are normalized before validation. Wrong matrix dimensions and non-finite values raise
`ValueError`; the model-specific pose count is checked as well. The same finite-value checks apply to
`update_model_pose`, `update_object`, and the `ModelInstance`/`SceneObject` constructors. An object-only scene is
valid (`arti.viz.Viewer([], objects=[...])`), but the model update methods require the corresponding model to exist.

While a tab loads the meshes it shows a progress bar and reports back when done: `viewer.loaded_clients` counts the
currently connected tabs that finished, and `viewer.wait_until_loaded(timeout=60.0)` blocks (with the GIL released)
until every connected tab has, so a simulation does not start before the robot is visible (it returns `False` on
timeout or with no tab). The latest frame is retained and sent to tabs that connect later. Updates are dropped for
slow tabs and do not perform network work when no tab is connected, although `update` still runs forward kinematics
and updates the retained state. The `examples/python` programs use it through `--viewer` ([Examples](../examples/index.md)).
Viewer operations synchronize with one another; keep the `Viewer` alive while another thread is using it.

For a scene with several robots and independent primitives, wrap each model in a named `ModelInstance` and pass
`SceneObject` values in `objects`:

```python
left_pose = np.eye(4); left_pose[0, 3] = -1.0
right_pose = np.eye(4); right_pose[0, 3] = 1.0
left = arti.viz.ModelInstance(left_model, "left.urdf", name="left", pose=left_pose)
right = arti.viz.ModelInstance(right_model, "right.urdf", name="right", pose=right_pose)
box = arti.viz.SceneObject(
    "obstacle", kind="box", size=np.array([0.5, 0.5, 0.3]),
    pose=np.eye(4), color=np.array([0.9, 0.25, 0.05, 1.0]))
viewer = arti.viz.Viewer([left, right], objects=[box], port=0)
viewer.update_model(0, left_q)
viewer.update_model(1, right_q)
viewer.update_model_pose(1, right_pose)  # move a whole model after construction
viewer.update_object(0, obstacle_pose)
```

`SceneObject` also accepts `kind="cylinder"` with `radius` and `length`, `kind="sphere"` with `radius`, or
`kind="mesh"` with a `mesh` path and optional `scale`. Primary mesh URLs use a modification-sensitive cache key and
immutable browser headers; dependent resources requested without a version query are revalidated, so unchanged assets
are reused while edited files acquire a new cache key. The viewer uses a brighter key/fill/rim-light setup,
color-managed output, and soft shadows for scenes
containing dark robot materials; color-only glTF assets such as Talos also fall back to their URDF material colors
instead of rendering near-black imported vertex colors.
