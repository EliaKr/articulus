"""The guided examples in examples/python check their own results (a non-zero exit status is a failure), so
running them is a test of the whole stack."""
import os
import pathlib
import subprocess
import sys
import time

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
    assert "all checks passed" in result.stdout


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_runs_in_real_time_without_a_browser():
    start = time.monotonic()
    result = run(["02_fixed_base_simulation.py", "--viewer", "--wait", "0", "--seconds", "1", "--port", "0"])
    elapsed = time.monotonic() - start
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Viewer: open http://" in result.stdout
    assert elapsed >= 1.0   # paced to real time


@pytest.mark.skipif(arti.viz is None, reason="built without the viewer")
def test_viewer_serves_its_page_and_validates_input(go2_path):
    import urllib.request

    model = arti.load_urdf(go2_path)
    viewer = arti.viz.Viewer(model, go2_path, port=0)
    assert viewer.port > 0 and viewer.connected_clients == 0
    assert b"<html" in urllib.request.urlopen(viewer.url).read().lower()
    viewer.update(arti.neutral(model))
    viewer.update_poses(arti.forward_kinematics(model, arti.neutral(model)))
    with pytest.raises(ValueError):
        viewer.update(arti.neutral(model)[:-1])
    with pytest.raises(ValueError):
        viewer.update_poses(arti.forward_kinematics(model, arti.neutral(model))[:-1])
