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


def sample_q(model, count, seed=0):
    """Sample `count` random configurations stacked on axis 0."""
    return np.stack([arti.random_configuration(model, seed=seed + i) for i in range(count)])


def batch_states(model, count, seed=0, num_vectors=2):
    """Sample `(q, *vecs)` for a batch: `q` of shape `(count, nq)` and `num_vectors` uniform `[-1, 1]`
    arrays of shape `(count, nv)`."""
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 1000 + i) for i in range(count)])
    return (q, *(rng.uniform(-1, 1, (count, model.nv)) for _ in range(num_vectors)))


def random_batch_state(model, batch, seed=42, dtype=np.float64):
    """Sample `(q, v, a, tau)` with normal velocity/accel/torque scaled by 0.5, cast to `dtype`."""
    rng = np.random.default_rng(seed)
    q = sample_q(model, batch, seed=seed).astype(dtype)
    v = (rng.standard_normal((batch, model.nv)) * 0.5).astype(dtype)
    a = (rng.standard_normal((batch, model.nv)) * 0.5).astype(dtype)
    tau = (rng.standard_normal((batch, model.nv)) * 0.5).astype(dtype)
    return q, v, a, tau


def stacked(results):
    """Stack per-robot results (arrays or nested tuples of arrays) along axis 0."""
    if isinstance(results[0], tuple):
        return tuple(stacked([r[k] for r in results]) for k in range(len(results[0])))
    return np.stack([np.asarray(r) for r in results])


def per_robot(function, *arrays):
    """Apply a scalar function to every robot (axis 0) and stack results along axis 0."""
    return stacked([function(*(a[i] for a in arrays)) for i in range(arrays[0].shape[0])])


def fixed_base_model(count=3, *, com=(0.05, 0.0, 0.0), massive_root=False):
    """A `count`-link revolute chain with alternating z/x axes."""
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array(com), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        parent = 0 if i == 0 else model.num_bodies - 1
        model.add_body(f"link{i}", parent, arti.Joint.revolute(axis), placement, inertia)
    if massive_root:
        model = model.with_inertia(0, arti.Inertia(5.0, np.array([0.3, 0.1, 0.2]), np.eye(3) * 0.1))
    return model


def floating_base_model(leg_count=2):
    """A free-floating base with `leg_count` revolute legs attached to it."""
    model = arti.Model()
    base = model.add_free_floating_base(
        "base", arti.Inertia(2.0, np.array([0.05, 0.0, 0.0]), np.eye(3) * 0.02))
    inertia = arti.Inertia(0.7, np.array([0.05, 0.0, 0.0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(leg_count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        model.add_body(f"leg{i}", base, arti.Joint.revolute(axis), placement, inertia)
    return model


def make_three_link_model(dtype=np.float64, mimic=False):
    """A 3-link revolute chain (optional mimic link) with two frames (`ee1`, `ee2`)."""
    m = arti.Model()
    root = m.add_root()
    T1 = np.eye(4)
    T1[:3, 3] = [0.0, 0.0, 0.2]
    b1 = m.add_body(
        "link1",
        root,
        arti.Joint.revolute(np.array([0.0, 0.0, 1.0])),
        T1,
        arti.Inertia(1.5, np.array([0.1, -0.05, 0.08]), np.diag([0.04, 0.05, 0.03])),
    )
    T2 = np.eye(4)
    T2[:3, 3] = [0.25, 0.0, 0.0]
    b2 = m.add_body(
        "link2",
        b1,
        arti.Joint.revolute(np.array([0.0, 1.0, 0.0])),
        T2,
        arti.Inertia(1.2, np.array([0.08, 0.03, -0.04]), np.diag([0.03, 0.02, 0.04])),
    )
    T3 = np.eye(4)
    T3[:3, 3] = [0.2, 0.05, -0.05]
    b3 = m.add_body(
        "link3",
        b2,
        arti.Joint.revolute(np.array([1.0, 0.0, 0.0])),
        T3,
        arti.Inertia(0.9, np.array([0.05, -0.02, 0.06]), np.diag([0.02, 0.03, 0.025])),
    )
    if mimic:
        T4 = np.eye(4)
        T4[:3, 3] = [0.15, 0.0, 0.0]
        m.add_mimic_body(
            "link4_mimic",
            b3,
            arti.Joint.revolute(np.array([0.0, 0.0, 1.0])),
            T4,
            b1,
            0.5,
            0.1,
            arti.Inertia(0.7, np.array([0.04, 0.01, -0.02]), np.diag([0.015, 0.02, 0.01])),
        )
    Tf1 = np.eye(4)
    Tf1[:3, 3] = [0.12, -0.03, 0.04]
    f1 = m.add_frame("ee1", b3, Tf1)
    Tf2 = np.eye(4)
    Tf2[:3, 3] = [0.05, 0.07, -0.02]
    f2 = m.add_frame("ee2", b2, Tf2)
    if dtype == np.float32:
        m = m.to_float32()
    return m, [f1, f2], b3


TREES = [(seed, floating, mimic) for seed in (1, 2, 3) for floating in (False, True) for mimic in (False, True)]

HAS_CUDA = arti.cuda is not None and arti.cuda.is_available()
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="no CUDA build or device")
needs_validation = pytest.mark.skipif(
    not arti.has_runtime_validation, reason="needs a build with ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON")
