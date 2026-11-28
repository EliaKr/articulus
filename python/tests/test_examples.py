"""The guided examples in examples/python check their own results (a non-zero exit status is a failure), so
running them is a test of the whole stack."""
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import pytest

import articulus as arti

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples" / "python"
pytestmark = pytest.mark.skipif(
    not EXAMPLES.exists() or not arti.has_urdf, reason="the examples or the URDF loader are not available")

CASES = [
    ["01_basics.py"],
    ["02_fixed_base_simulation.py"],
    ["03_floating_base_simulation.py", "--support", "gantry"],
    ["03_floating_base_simulation.py", "--support", "ground"],
    ["04_inverse_kinematics.py"],
    ["04_inverse_kinematics.py", "--position-only", "--targets", "3"],
    ["05_inverse_dynamics_control.py"],
    ["06_gravity_compensation.py"],
    ["07_floating_base_control.py"],
    ["03_floating_base_simulation.py", "--robot", "a1", "--support", "ground"],
    ["07_floating_base_control.py", "--robot", "a1"],
    ["01_basics.py", "--robot", "talos"],
    ["08_simd_batch.py"],
    ["08_simd_batch.py", "--robot", "panda", "--threads", "2", "--robots", "100"],   # a batch that is not a multiple of the SIMD width
    ["09_cuda_batch.py"],
    ["10_visualize_robot.py"],
    ["10_visualize_robot.py", "--robot", "panda"],
    ["11_multi_robot_viewer.py", "--seconds", "0.5"],
    ["12_dynamics_derivatives.py"],
    ["13_directional_derivatives_jvp.py"],
    ["13_directional_derivatives_jvp.py", "--robot", "a1"],
    ["14_cotangents_vjp.py"],
    ["15_pytorch_se3.py"],
    ["16_pytorch_policy_training.py"],
    ["17_pytorch_cuda_dynamics.py"],
    ["18_pytorch_randomized_reaching.py", "--epochs", "60", "--batch", "16"],
    ["18_pytorch_randomized_reaching.py", "--epochs", "60", "--batch", "16", "--device", "cpu"],
    ["19_pytorch_cuda_graphs.py", "--steps", "20", "--repetitions", "2"],
    ["20_zero_copy_simd.py", "--robots", "100", "--threads", "2", "--steps", "10", "--repetitions", "1"],
    ["21_zero_copy_cuda.py", "--robots", "256", "--steps", "10", "--repetitions", "1"],
    ["22_pytorch_zero_copy.py", "--robots", "256", "--steps", "10", "--repetitions", "1"],
    ["23_pytorch_compile.py", "--robots", "8", "--steps", "5", "--repetitions", "1"],
]


def run(arguments, timeout=120):
    environment = dict(os.environ)
    # Make the examples import the same articulus package as this test run.
    package_root = str(pathlib.Path(arti.__file__).resolve().parents[1])
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, environment.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, *arguments], cwd=EXAMPLES, env=environment, capture_output=True,
                          text=True, timeout=timeout)


@pytest.mark.parametrize("case", CASES, ids=lambda case: " ".join(case))
def test_example_passes_its_own_checks(case):
    result = run(case)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all checks passed" in result.stdout or (
        case == ["09_cuda_batch.py"] and "no CUDA build or device available: skipping" in result.stdout
    ) or (
        case[0] in ("15_pytorch_se3.py", "16_pytorch_policy_training.py", "17_pytorch_cuda_dynamics.py",
                    "18_pytorch_randomized_reaching.py", "19_pytorch_cuda_graphs.py", "21_zero_copy_cuda.py",
                    "22_pytorch_zero_copy.py", "23_pytorch_compile.py")
        and "PyTorch is not installed" in result.stdout
    ) or (
        case[0] in ("17_pytorch_cuda_dynamics.py", "19_pytorch_cuda_graphs.py", "21_zero_copy_cuda.py")
        and "no CUDA build or device available" in result.stdout
    )


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_runs_in_real_time_without_a_browser():
    start = time.monotonic()
    result = run(["02_fixed_base_simulation.py", "--viewer", "--wait", "0", "--seconds", "1", "--port", "0"])
    elapsed = time.monotonic() - start
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Viewer: open http://" in result.stdout
    assert elapsed >= 1.0   # paced to real time


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_serves_its_page_and_converts_poses(go2_path):
    import urllib.request

    model = arti.load_urdf(go2_path)
    viewer = arti.viz.Viewer(model, go2_path, port=0)
    assert viewer.port > 0 and viewer.connected_clients == 0
    assert b"<html" in urllib.request.urlopen(viewer.url).read().lower()
    viewer.update(arti.neutral(model))
    viewer.update_poses(arti.forward_kinematics(model, arti.neutral(model)))
    with pytest.raises(ValueError):
        viewer.update_poses(np.zeros((model.num_bodies, 3, 3)))   # not 4x4 matrices
    poses = arti.forward_kinematics(model, arti.neutral(model))
    viewer.update_model_poses(0, poses)
    with pytest.raises(ValueError):
        viewer.update_model_poses(0, np.zeros((model.num_bodies, 3, 3)))
    with pytest.raises(ValueError):
        viewer.update_model_poses(0, poses[:-1])
    with pytest.raises(ValueError):
        viewer.update_model_poses(0, np.full((model.num_bodies, 4, 4), np.nan))


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_supports_multiple_models_and_scene_objects(go2_path):
    model = arti.load_urdf(go2_path)
    left = arti.viz.ModelInstance(model, go2_path, name="left")
    right = arti.viz.ModelInstance(model, go2_path, name="right")
    box = arti.viz.SceneObject(
        "box", size=np.array([0.4, 0.3, 0.2]), color=np.array([0.8, 0.2, 0.05, 1.0]))
    viewer = arti.viz.Viewer([left, right], objects=[box], port=0)
    assert viewer.model_count == 2 and viewer.object_count == 1
    q = arti.neutral(model)
    viewer.update_model(0, q)
    viewer.update_model(1, q)
    model_pose = np.eye(4)
    model_pose[1, 3] = -0.5
    viewer.update_model_pose(1, model_pose)
    pose = np.eye(4)
    pose[0, 3] = 0.5
    viewer.update_object(0, pose)


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_batched_update_matches_individual_updates(go2_path):
    """Staging several changes on an Update and applying it once must publish the same frame as
    issuing the equivalent update_* calls individually, read back over the real websocket wire
    protocol (as a connected tab would see it)."""
    import base64
    import socket

    def read_frame(reader):
        header = reader.read(2)
        assert len(header) == 2
        length = header[1] & 0x7F
        if length == 126:
            length = int.from_bytes(reader.read(2), "big")
        elif length == 127:
            length = int.from_bytes(reader.read(8), "big")
        return json.loads(reader.read(length))

    def connect(viewer):
        key = base64.b64encode(os.urandom(16)).decode()
        tab = socket.create_connection(("127.0.0.1", viewer.port))
        tab.sendall((f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{viewer.port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                     f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        reader = tab.makefile("rb")
        while reader.readline() != b"\r\n":
            pass
        assert read_frame(reader)["type"] == "scene"
        assert read_frame(reader)["type"] == "frame"   # initial, identity-pose frame
        return tab, reader

    model = arti.load_urdf(go2_path)
    q = arti.neutral(model)
    model_pose = np.eye(4)
    model_pose[1, 3] = -0.5
    object_pose = np.eye(4)
    object_pose[0, 3] = 0.5

    def make_viewer():
        box = arti.viz.SceneObject("box", size=np.array([0.4, 0.3, 0.2]))
        return arti.viz.Viewer(
            [arti.viz.ModelInstance(model, go2_path, name="left"),
             arti.viz.ModelInstance(model, go2_path, name="right")],
            objects=[box], port=0)

    sequential = make_viewer()
    tab_s, reader_s = connect(sequential)
    sequential.update_model(0, q)
    read_frame(reader_s)
    sequential.update_model(1, q)
    read_frame(reader_s)
    sequential.update_model_pose(1, model_pose)
    read_frame(reader_s)
    sequential.update_object(0, object_pose)
    sequential_frame = read_frame(reader_s)

    batched = make_viewer()
    tab_b, reader_b = connect(batched)
    update = arti.viz.Update()
    result = update.model(0, q).model(1, q).model_pose(1, model_pose).object_pose(0, object_pose)
    assert result is update   # chaining returns the same staged batch, not a copy
    batched.apply(update)
    batched_frame = read_frame(reader_b)

    assert sequential_frame == batched_frame
    tab_s.close()
    tab_b.close()

    with pytest.raises(IndexError):
        batched.apply(arti.viz.Update().model(5, q))
    with pytest.raises(ValueError):
        batched.apply(arti.viz.Update().model(0, q[:-1]))


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_uses_cache_headers_for_meshes(go2_path, tmp_path):
    mesh = tmp_path / "cached.stl"
    mesh.write_bytes(b"solid cached\nendsolid cached\n")
    model = arti.load_urdf(go2_path)
    instance = arti.viz.ModelInstance(model)
    object_ = arti.viz.SceneObject("mesh", kind="mesh", mesh=str(mesh))
    viewer = arti.viz.Viewer([instance], objects=[object_], port=0)
    import urllib.request

    response = urllib.request.urlopen(viewer.url + "mesh/cached.stl")
    assert response.headers["Cache-Control"] == "no-cache"
    assert response.read() == b"solid cached\nendsolid cached\n"
    response = urllib.request.urlopen(viewer.url + "mesh/cached.stl?v=test")
    assert response.headers["Cache-Control"] == "public, max-age=31536000, immutable"


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_waits_until_a_tab_reports_its_meshes_loaded(go2_path):
    """A tab connects, receives a private token, and later reports its meshes loaded."""
    import base64
    import socket
    import threading
    import urllib.request

    def read_frame(reader):
        header = reader.read(2)
        assert len(header) == 2
        length = header[1] & 0x7F
        if length == 126:
            length = int.from_bytes(reader.read(2), "big")
        elif length == 127:
            length = int.from_bytes(reader.read(8), "big")
        return json.loads(reader.read(length))

    model = arti.load_urdf(go2_path)
    viewer = arti.viz.Viewer(model, go2_path, port=0)
    assert not viewer.wait_until_loaded(0.2)            # no tab at all
    shifted = np.eye(4)
    shifted[0, 3] = 2.0
    viewer.update_model_pose(0, shifted)
    key = base64.b64encode(os.urandom(16)).decode()
    tab = socket.create_connection(("127.0.0.1", viewer.port))
    tab.sendall((f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{viewer.port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                 f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    reader = tab.makefile("rb")
    while reader.readline() != b"\r\n":
        pass
    scene = read_frame(reader)
    assert scene["type"] == "scene"
    token = scene["readyToken"]
    frame = read_frame(reader)
    assert frame["type"] == "frame" and frame["models"][0]["pose"][0] == 2.0
    deadline = time.monotonic() + 5
    while viewer.connected_clients == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert viewer.connected_clients == 1 and viewer.loaded_clients == 0
    assert not viewer.wait_until_loaded(0.2)            # connected but still loading
    threading.Timer(0.3, lambda: urllib.request.urlopen(
        viewer.url + "ready?token=" + str(token)).read()).start()
    assert viewer.wait_until_loaded(5.0)
    assert viewer.loaded_clients == 1
    tab.close()
    reader.close()
    viewer.update_poses(arti.forward_kinematics(model, arti.neutral(model)))
    deadline = time.monotonic() + 5
    while viewer.connected_clients != 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert viewer.connected_clients == 0 and viewer.loaded_clients == 0


def test_an_example_rejects_robots_it_was_not_written_for():
    result = run(["02_fixed_base_simulation.py", "--robot", "go2"])
    assert result.returncode != 0 and "invalid choice" in result.stderr
