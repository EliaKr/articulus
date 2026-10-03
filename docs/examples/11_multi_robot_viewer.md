# 11 — multi_robot_viewer

Two different robot models and two independent scene objects (a box and a cylinder) in one viewer
scene, each animated on its own schedule — the API for anything beyond "one robot, one viewer."

## What it demonstrates

`ViewerScene`/`ViewerObject`, per-model and per-object pose updates, and batching several updates
into one `Update` so a tab receives one consistent frame instead of several partial ones.

## Walkthrough

1. **The scene.** A floating-base quadruped (go2/a1) and a fixed-base panda are placed side by side
   (`x = -1`/`x = +1`) via each model's own `pose`; a box and a cylinder are added as `ViewerObject`s
   in their own local frames, independent of either robot.
2. **Two independent animations.** Each robot gets its own velocity profile and its own `integrate`
   call, with its own joint-limit clamping — they do not share a workspace or a configuration.
3. **Batched updates.** `viz::Viewer::Update` (Python: `arti.viz.Update`) stages a model pose change,
   two model configuration updates, and an object pose change, then applies all four in one `apply`
   call — one WebSocket frame for the tab, not four.
4. **Headless fallback.** Without `--viewer` the exact same two animations run (so the checks are
   identical either way); the viewer-only code is behind `#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)`
   in C++ and an `if self.viewer:` guard in Python.

## Output

The largest per-robot joint-limit correction for each of the two models.

## Checks

Both final configurations are valid and finite.

## Options

`--robot go2|a1` (the moving quadruped; the panda is always the second model), `--seconds`,
`--viewer`, `--collision`, `--port`, `--wait`.

## Try it

```sh
./articulus_example_11_multi_robot_viewer --viewer --seconds 20
```

Watch the box and the arm's `x`-pose both drift sinusoidally while the quadruped and panda animate
independently — a good way to confirm a scene's objects and models don't interfere with each other's
updates.
