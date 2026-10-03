# 11 — multi_robot_viewer

Two different robot models and two independent scene objects in one viewer scene, each animated on
its own schedule. Snippets below are C++; the Python port is a line-for-line translation.

## Walkthrough

A `ViewerScene` places each model at its own world pose and adds freestanding objects (a box, a
cylinder) in their own local frames, independent of either robot:

```cpp
viz::ViewerScene scene;
scene.models.push_back({ moving.name, moving.model,
    viz::load_urdf_visual_geometry(moving.urdf_path, moving.model), moving_pose });
scene.models.push_back({ "panda", arm.model,
    viz::load_urdf_visual_geometry(arm.urdf_path, arm.model), arm_pose });

viz::VisualShape box;
box.kind = viz::ShapeKind::Box;
box.box_size = { 0.5, 0.5, 0.3 };
scene.objects.push_back({ "box", box_pose, { box } });
```

Each robot gets its own velocity profile and its own `integrate` call, with its own joint-limit
clamping — they do not share a workspace or a configuration:

```cpp
for (int i = 0; i < moving.model.nv(); ++i) {
    moving_v[i] = 0.35 * std::cos(0.7 * t + 0.31 * i);
}
integrate(moving.model, moving_q.data(), moving_v.data(), dt, moving_q.data());
integrate(arm.model, arm_q.data(), arm_v.data(), dt, arm_q.data());
```

A model pose change, two model configuration updates, and an object pose change are staged into one
`Update` and applied together — one WebSocket frame for a connected tab, not four:

```cpp
viz::Viewer::Update update;
update.model_pose(1, arm_pose)
    .model(0, moving_q)
    .model(1, arm_q)
    .object_pose(0, box_pose);
viewer->apply(update);
```

The viewer-only code is guarded so the exact same two animations run headlessly when `--viewer` is
not given:

```cpp
#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
    ...
#else
    if (viewer_enabled) {
        throw std::runtime_error("this build has no viewer (configure with -DARTICULUS_BUILD_VIEWER=ON)");
    }
#endif
```

## Options

`--robot go2|a1` (the moving quadruped; the panda is always the second model), `--seconds`,
`--viewer`, `--collision`, `--port`, `--wait`.

## Try it

```sh
./articulus_example_11_multi_robot_viewer --viewer --seconds 20
```

Watch the box and the arm's pose both drift sinusoidally while the quadruped and panda animate
independently — a good way to confirm a scene's objects and models don't interfere with each other.
