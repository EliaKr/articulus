"""articulus.torch's cached CUDA batches are shared scratch: one per stream, one native call at a
time across threads, and a call that raises leaves nothing attached for the next one."""
import sys
import threading

import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

from test_constrained_dynamics import chain  # noqa: E402

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

BATCH = 64


def inputs(model, seed):
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed + i) for i in range(BATCH)])
    v, tau = rng.uniform(-1, 1, (2, BATCH, model.nv))
    return [torch.tensor(x, device="cuda") for x in (q, v, tau)]


def test_a_failed_call_leaves_no_wrenches_behind(monkeypatch):
    model, _ = chain()
    q, v, tau = inputs(model, 0)
    expected = at.aba(model, q, v, tau)
    wrenches = torch.ones(BATCH, model.num_bodies, 6, dtype=torch.float64, device="cuda")

    def failing(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(at._cuda, "aba_cuda", failing)
    with pytest.raises(RuntimeError, match="injected"):
        at.aba(model, q, v, tau, external_forces=wrenches)
    monkeypatch.undo()
    torch.testing.assert_close(at.aba(model, q, v, tau), expected)


def test_a_failed_call_detaches_the_contacts_of_a_callers_workspace(monkeypatch):
    model, contacts = chain()
    q, v, a = inputs(model, 1)
    workspace = at.make_workspace(model, BATCH, device="cuda")
    expected = at.contact_acceleration(model, contacts, q, v, a, workspace=workspace)
    assert not workspace.has_contacts

    def failing(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(at._cuda, "contact_acceleration_cuda", failing)
    with pytest.raises(RuntimeError, match="injected"):
        at.contact_acceleration(model, contacts, q, v, a, workspace=workspace)
    assert not workspace.has_contacts
    monkeypatch.undo()
    torch.testing.assert_close(
        at.contact_acceleration(model, contacts, q, v, a, workspace=workspace), expected)


def test_each_stream_has_its_own_batch():
    model, _ = chain()
    first, second = inputs(model, 2), inputs(model, 3)
    expected = [at.aba(model, *first), at.aba(model, *second)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    results = []
    for _ in range(20):          # both streams in flight at once
        for stream, state in zip(streams, (first, second)):
            with torch.cuda.stream(stream):
                results.append(at.aba(model, *state))
    torch.cuda.synchronize()
    for index, result in enumerate(results):
        torch.testing.assert_close(result, expected[index % 2])
    handles = {stream.cuda_stream for stream in streams}
    keys = [key for key, entry in at._CUDA_WORKSPACE_CACHE.items() if entry[0] is model]
    assert handles <= {key[-1] for key in keys}


def test_threads_share_a_streams_batch():
    model, _ = chain()
    states = [inputs(model, 10 + i) for i in range(4)]
    expected = [at.aba(model, *state) for state in states]
    torch.cuda.synchronize()
    failures = []

    def work(index):
        try:
            for _ in range(200):
                torch.testing.assert_close(at.aba(model, *states[index]), expected[index])
        except Exception as error:  # pragma: no cover - reported below
            failures.append(error)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)     # switch threads between a call's uploads and its launch
    try:
        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(4)]
        [thread.start() for thread in threads]
        [thread.join(timeout=60) for thread in threads]
    finally:
        sys.setswitchinterval(interval)
    assert not any(thread.is_alive() for thread in threads), "the threads hang"
    assert not failures, failures[0]
