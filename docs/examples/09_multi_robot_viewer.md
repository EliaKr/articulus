# 09. Multi-robot viewer

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/09_multi_robot_viewer.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/09_multi_robot_viewer.py){ .md-button }

**Robots:** Unitree Go2 / A1 (`go2` default, floating base) + Franka Emika Panda (`panda`, fixed base) + geometric primitives (`box`, `cylinder`)

Visualize multiple distinct robots (a floating-base Go2/A1 quadruped and a fixed-base Panda arm) together with independent geometric primitives (an animated box and a static cylinder) in a single browser-based 3-D scene, while exercising manifold configuration integration and joint-limit clamping.

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/09_multi_robot.mp4" type="video/mp4">
</video>

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `viz::ViewerScene` / `arti.viz.ModelInstance` | Describes every robot instance in the scene: its `Model`, URDF visual or collision geometry (`load_urdf_visual_geometry` / `load_urdf_collision_geometry` or `collision=True`), display name, and initial world placement `SE3` / `4x4` matrix. |
| `viz::VisualShape` / `arti.viz.SceneObject` | Adds standalone geometric primitives (`Box`, `Cylinder`, `Sphere`) with pose and RGBA color to `scene.objects` / `objects=[...]`. |
| `viz::Viewer(scene, options)` / `arti.viz.Viewer(models, objects, port=...)` | Starts the embedded HTTP/WebSocket viewer server on `options.port` (default `8765`), exposes `url()` / `connected_clients()` (`url` / `connected_clients` properties in Python), and `wait_until_loaded(timeout)` waits for browser meshes to finish loading. |
| `viz::Viewer::Update` / `arti.viz.Update` | Batches multiple changes into one atomic frame: `.model(idx, q)` updates a robot's joint configuration, `.model_pose(idx, pose)` moves a robot's base placement, and `.object_pose(idx, pose)` moves a scene primitive. Send with `viewer->apply(update)`. |
| `integrate` + `is_configuration_valid` | Integrates sinusoidal velocities on both robots' configuration manifolds (preserving unit quaternions on the floating-base quadruped) and verifies configuration validity (`is_configuration_valid(model, q, 1e-9)`). |

### Scene construction

=== "Python"

    ```python
    --8<-- "examples/python/09_multi_robot_viewer.py:scene"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/09_multi_robot_viewer.cpp:scene"
    ```

### Atomic multi-entity frame updates

=== "Python"

    ```python
    --8<-- "examples/python/09_multi_robot_viewer.py:update"
    ```

=== "C++"

    ```cpp
    --8<-- "examples/cpp/09_multi_robot_viewer.cpp:update"
    ```

Without `--viewer`, the example runs the exact same 60 Hz manifold integration and limit-clamping loop headlessly, so it executes cleanly in CI environments without a browser or display.

## Checks

- Both `go2`/`a1` and `panda` configurations pass `is_configuration_valid(model, q, 1e-9)`.
- All configuration coordinates remain finite over the full 10 s animation.

## Options

- `--robot go2|a1` — quadruped model paired with Panda (default `go2`)
- `--seconds T` — animation duration (default `10.0`)
- `--viewer` — launch the live browser viewer
- `--collision` — render URDF collision geometry instead of visual meshes
- `--port P`, `--wait W` — viewer HTTP port (default `8765`) and browser connection timeout in seconds (default `20.0`)

## Try it

=== "Python"

    ```sh
    python examples/python/09_multi_robot_viewer.py
    python examples/python/09_multi_robot_viewer.py --viewer --collision
    ```

=== "C++"

    ```sh
    ./build/articulus_example_09_multi_robot_viewer
    ./build/articulus_example_09_multi_robot_viewer --viewer --collision
    ```
