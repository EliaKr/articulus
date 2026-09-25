import threading
import time

import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch
from conftest import make_tree


def make_case(count=256, seed=3):
    model = make_tree(seed, True, True, 40)
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=i) for i in range(count)], axis=1)
    v = rng.uniform(-1, 1, (model.nv, count))
    a = rng.uniform(-1, 1, (model.nv, count))
    return model, q, v, a


@pytest.mark.parametrize("release_gil", [True, False])
def test_threads_with_own_workspaces_agree(release_gil):
    model, q, v, a = make_case()
    reference = batch.rnea(batch.BatchWorkspace(model, q.shape[1]), q, v, a)
    results = [None] * 4

    def work(i):
        ws = batch.BatchWorkspace(model, q.shape[1])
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
