import hashlib
import os
import pathlib
import random

# Prevent JAX from pre-allocating 75% of GPU VRAM on import so PyTorch CUDA tests and child
# subprocesses can coexist cleanly in the same pytest session on a single GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import pytest

import articulus as arti

ASSETS = pathlib.Path(__file__).resolve().parents[2] / "assets" / "urdf"


@pytest.fixture(autouse=True)
def _seed_rngs(request):
    """Deterministically seed Python, NumPy, and PyTorch RNGs from each test's node ID."""
    seed = int.from_bytes(hashlib.sha256(request.node.nodeid.encode("utf-8")).digest()[:4], "little")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@pytest.fixture(scope="session")
def go2_path():
    path = ASSETS / "go2" / "go2.urdf"
    if not path.exists() or not arti.has_urdf:
        pytest.skip("the URDF assets or the URDF loader are not available")
    return str(path)


def make_tree(seed=0, floating=False, mimic=True, count=8):
    """A random tree with scalar and multi-DoF joints, a tool frame and, optionally, mimic joints."""
    rng = np.random.default_rng(seed)
    model = arti.Model()
    if floating:
        base = model.add_free_floating_base("base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    else:
        model.add_root()
        base = 0
    scalar_bodies = []
    for i in range(count):
        parent = int(rng.integers(base if floating else 0, model.num_bodies))
        axis = rng.uniform(-1, 1, 3) + np.array([0, 0, 1.5])
        axis /= np.linalg.norm(axis)
        placement = np.eye(4)
        placement[:3, 3] = 0.3 * rng.uniform(-1, 1, 3)
        inertia = arti.Inertia(0.5 + 0.4 * rng.uniform(0, 2), 0.1 * rng.uniform(-1, 1, 3), np.eye(3) * 0.02)
        if mimic and scalar_bodies and rng.uniform() > 0.4:
            joint = [arti.Joint.revolute, arti.Joint.prismatic, arti.Joint.continuous][int(rng.integers(0, 3))](axis)
            source = scalar_bodies[int(rng.integers(0, len(scalar_bodies)))]
            multiplier = float(rng.choice([-1, 1]) * (0.4 + 0.6 * rng.uniform()))
            model.add_mimic_body(f"n{i}", parent, joint, placement, source, multiplier, 0.2 * rng.uniform(-1, 1), inertia)
            continue
        kind = int(rng.integers(0, 6))
        if kind == 0:
            joint = arti.Joint.revolute(axis)
        elif kind == 1:
            joint = arti.Joint.prismatic(axis)
        elif kind == 2:
            joint = arti.Joint.continuous(axis)
        elif kind == 3:
            joint = arti.Joint.so3()
        elif kind == 4:
            joint = arti.Joint.se3()
        else:
            joint = arti.Joint.se2()
        body = model.add_body(f"n{i}", parent, joint, placement, inertia)
        if kind <= 2:
            scalar_bodies.append(body)
    tool = np.eye(4)
    tool[:3, 3] = [0.1, 0.0, 0.05]
    model.add_frame("tool", model.num_bodies - 1, tool)
    return model


def random_state(model, seed=0):
    rng = np.random.default_rng(seed)
    q = arti.random_configuration(model, seed=seed)
    return q, rng.uniform(-1, 1, model.nv), rng.uniform(-1, 1, model.nv)


TREES = [(seed, floating, mimic) for seed in (1, 2, 3) for floating in (False, True) for mimic in (False, True)]


needs_validation = pytest.mark.skipif(
    not arti.has_runtime_validation, reason="needs a build with ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON")
