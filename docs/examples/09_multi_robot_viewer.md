# 09. Multi-robot viewer

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/09_multi_robot_viewer.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/09_multi_robot_viewer.py){ .md-button }

## The big picture

Real use cases often need more than one robot in a scene — two robots at
different placements, plus scene geometry that belongs to neither (a box, a cylinder) — so this
example builds a `ViewerScene` with two models and two objects, animates each robot independently,
and demonstrates batching several simultaneous pose updates into one WebSocket frame rather than
sending them one at a time.

## Walkthrough

A `ViewerScene` places each model at its own world pose and adds freestanding objects in their own
local frames, independent of either robot:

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

> **`viz::ViewerScene`** — a list of `{name, model, visual geometry, world pose}` model entries plus
> a list of `ViewerObject`s (primitive shapes with their own pose, unrelated to any model).
> **`load_urdf_visual_geometry(urdf_path, model)`** — parses the URDF's visual meshes into the
> viewer's geometry format, matched up with the already-loaded `model`'s body indices.

Each robot gets its own velocity profile and its own `integrate` call — two independent applications
of the same manifold retraction example 10 describes, each advancing its own `q` on its own model's
manifold with its own joint-limit clamping. They do not share a workspace or a configuration, which
is what makes it safe to animate two structurally different robots (a floating-base quadruped and a
fixed-base arm) in the same loop — nothing about one robot's retraction depends on the other's:

```cpp
for (int i = 0; i < moving.model.nv(); ++i) {
    moving_v[i] = 0.35 * std::cos(0.7 * t + 0.31 * i);
}
integrate(moving.model, moving_q.data(), moving_v.data(), dt, moving_q.data());
integrate(arm.model, arm_q.data(), arm_v.data(), dt, arm_q.data());
```

A model pose change, two model configuration updates, and an object pose change are staged into one
`Update` and applied together — one WebSocket frame for a connected tab, not four separate ones:

```cpp
viz::Viewer::Update update;
update.model_pose(1, arm_pose)
    .model(0, moving_q)
    .model(1, arm_q)
    .object_pose(0, box_pose);
viewer->apply(update);
```

> **`Viewer::Update`** — a builder that stages several scene changes (`model`, `model_pose`,
> `object_pose`, each returning `*this` for chaining); **`Viewer::apply(update)`** sends them all as
> one consistent frame, so a connected tab never renders a half-updated scene.

The viewer-only code is guarded so the exact same two animations run headlessly when `--viewer` is
not given — the check that matters (both final configurations are valid) does not depend on whether
anyone is watching:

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

=== "C++"

    ```sh
    ./articulus_example_09_multi_robot_viewer --viewer --seconds 20
    ```

=== "Python"

    ```sh
    python examples/python/09_multi_robot_viewer.py --viewer --seconds 20
    ```

Watch the box and the arm's pose both drift sinusoidally while the quadruped and panda animate
independently — a good way to confirm a scene's objects and models don't interfere with each other.
