import os
import signal
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch
from conftest import make_tree


def make_case(count=256, seed=3):
    model = make_tree(seed, True, True, 40)
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=i) for i in range(count)])
    v = rng.uniform(-1, 1, (count, model.nv))
    a = rng.uniform(-1, 1, (count, model.nv))
    return model, q, v, a


@pytest.mark.parametrize("release_gil", [True, False])
def test_threads_with_own_workspaces_agree(release_gil):
    model, q, v, a = make_case()
    reference = batch.rnea(batch.BatchWorkspace(model, q.shape[0]), q, v, a)
    results = [None] * 4

    def work(i):
        ws = batch.BatchWorkspace(model, q.shape[0])
        for _ in range(20):
            results[i] = batch.rnea(ws, q, v, a, release_gil=release_gil)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for r in results:
        np.testing.assert_allclose(r, reference)


def test_shared_workspace_is_serialized_not_crashing():
    model, q, v, a = make_case(64)
    ws = batch.BatchWorkspace(model, 64)
    reference = batch.rnea(ws, q, v, a)
    errors = []

    def work():
        try:
            for _ in range(30):
                batch.crba(ws, q)
                batch.rnea(ws, q, v, a)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    np.testing.assert_allclose(batch.rnea(ws, q, v, a), reference)


def spin_counter(release_gil):
    """Count how much another Python thread progresses during a long batch call."""
    model, q, v, a = make_case(4096, seed=5)
    ws = batch.BatchWorkspace(model, 4096, threads=1)
    batch.rnea(ws, q, v, a)  # warm up
    count = [0]
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            count[0] += 1
            time.sleep(0)

    t = threading.Thread(target=spin)
    t.start()
    time.sleep(0.05)
    start = count[0]
    for _ in range(5):
        batch.rnea(ws, q, v, a, release_gil=release_gil)
    progress = count[0] - start
    stop.set()
    t.join()
    return progress


def test_gil_is_released_only_on_request():
    released = spin_counter(True)
    held = spin_counter(False)
    assert released > 5 * max(held, 1)


def test_release_gil_is_keyword_only():
    model, q, v, a = make_case(8)
    ws = batch.BatchWorkspace(model, 8)
    with pytest.raises(TypeError):
        batch.rnea(ws, q, v, a, None, False, False, False, False)


# ---- articulus.torch on PyTorch's own threads ---------------------------------------------------


def _chain(count=6):
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        model.add_body(f"link{i}", model.num_bodies - 1, arti.Joint.revolute(axis), placement, inertia)
    return model


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="needs /proc")
def test_torch_default_runs_on_pytorchs_threads():
    torch = pytest.importorskip("torch")
    at = pytest.importorskip("articulus.torch")
    if at._find_openmp_parallel(torch)[0] is None:
        pytest.skip("this PyTorch cannot share its threads")
    # Run in a clean subprocess so unrelated background threads (e.g. JAX/CUDA pools from
    # earlier tests in the same pytest session) cannot exit and perturb /proc/self/task.
    script = """
import os, numpy as np, torch, articulus as arti, articulus.torch as at

def thread_count():
    return len(os.listdir("/proc/self/task"))

torch.set_num_threads(4)
model = arti.Model()
model.add_root()
inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
placement = np.eye(4)
placement[:3, 3] = [0.1, 0.0, 0.1]
for i in range(6):
    axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
    model.add_body(f"link{i}", model.num_bodies - 1, arti.Joint.revolute(axis), placement, inertia)

count = 64
q = torch.rand(count, model.nv, dtype=torch.float64)
v = torch.rand(count, model.nv, dtype=torch.float64)
tau = torch.rand(count, model.nv, dtype=torch.float64)
expected = at.aba(model, q, v, tau, threads=1)

torch.ones(1 << 22).sum()  # PyTorch's team now exists
before = thread_count()
workspace = at.make_workspace(model, count)
assert workspace.uses_external_team
torch.testing.assert_close(at.aba(model, q, v, tau, workspace=workspace), expected)
torch.testing.assert_close(at.aba(model, q, v, tau), expected)
torch.ones(1 << 22).sum()
assert thread_count() == before, (thread_count(), before)

# A pool of our own is the way out: it starts threads, which also shows the count works.
own = at.make_workspace(model, count, threads=3)
assert not own.uses_external_team
torch.testing.assert_close(at.aba(model, q, v, tau, workspace=own), expected)
assert thread_count() > before, (thread_count(), before)
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_torch_thread_count_follows_pytorch():
    torch = pytest.importorskip("torch")
    at = pytest.importorskip("articulus.torch")
    previous = torch.get_num_threads()
    try:
        if at._find_openmp_parallel(torch)[0] is None:
            pytest.skip("this PyTorch cannot share its threads")
        model = _chain()
        count = 64
        q, v, tau = (torch.rand(count, model.nv, dtype=torch.float64) for _ in range(3))
        torch.set_num_threads(2)
        two = at._workspace(model, count, 0)
        torch.set_num_threads(3)
        three = at._workspace(model, count, 0)
        assert two is not three and two.uses_external_team and three.uses_external_team
        torch.testing.assert_close(at.aba(model, q, v, tau), at.aba(model, q, v, tau, threads=1))
    finally:
        torch.set_num_threads(previous)


def test_torch_warns_once_and_falls_back_when_it_cannot_share_threads(monkeypatch):
    torch = pytest.importorskip("torch")
    at = pytest.importorskip("articulus.torch")
    monkeypatch.setattr(at, "_OPENMP_PARALLEL", None)
    monkeypatch.setattr(at, "_find_openmp_parallel", lambda _: (None, "a test reason"))
    monkeypatch.setattr(at, "_WORKSPACE_CACHE", {})
    model = _chain()
    count = 16
    q, v, tau = (torch.rand(count, model.nv, dtype=torch.float64) for _ in range(3))
    with pytest.warns(RuntimeWarning, match="a test reason"):
        result = at.aba(model, q, v, tau)
    torch.testing.assert_close(result, at.aba(model, q, v, tau, threads=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        at.aba(model, q, v, tau)
        workspace = at.make_workspace(model, count)
    assert not workspace.uses_external_team


def test_torch_explicit_threads_never_warn(monkeypatch):
    torch = pytest.importorskip("torch")
    at = pytest.importorskip("articulus.torch")
    monkeypatch.setattr(at, "_OPENMP_PARALLEL", None)
    monkeypatch.setattr(at, "_find_openmp_parallel", lambda _: (None, "a test reason"))
    monkeypatch.setattr(at, "_WORKSPACE_CACHE", {})
    model = _chain()
    q, v, tau = (torch.rand(16, model.nv, dtype=torch.float64) for _ in range(3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        at.aba(model, q, v, tau, threads=2)
        at.make_workspace(model, 16, threads=2)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
def test_workspace_threads_survive_fork():
    """A forked child (multiprocessing, a DataLoader's workers) uses a workspace whose threads ran
    in the parent: the child starts threads of its own instead of hanging."""
    model, q, v, a = make_case(256)
    ws = batch.BatchWorkspace(model, q.shape[0], threads=4)
    reference = batch.rnea(ws, q, v, a)
    read_end, write_end = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork() of a multi-threaded process
        pid = os.fork()
    if pid == 0:  # pragma: no cover - the child
        passed = False
        try:
            os.close(read_end)
            signal.alarm(20)
            passed = all(np.array_equal(batch.rnea(ws, q, v, a), reference) for _ in range(3))
        finally:
            os.write(write_end, b"1" if passed else b"0")
            os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end, "rb") as pipe:
        answer = pipe.read()
    _, status = os.waitpid(pid, 0)
    assert answer == b"1" and os.WIFEXITED(status), (answer, status)
    np.testing.assert_array_equal(batch.rnea(ws, q, v, a), reference)
