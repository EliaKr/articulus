"""Unit tests for `articulus.torch.CudaGraph` and `articulus.torch.cuda_graph`: capture, replay
parity with eager execution, input mutation replay, float32/float64, autograd-inside-graph,
structured/manifold arguments, close lifecycle, and invalid usage errors."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402
from torch_helpers import (  # noqa: E402
    build_floating_config,
    fixed_base_model,
    floating_base_model,
    leaf,
    needs_cuda,
)

pytestmark = needs_cuda


def _model_for_dtype(model, dtype):
    return model.to_float32() if dtype == torch.float32 else model


def _tol_for_dtype(dtype):
    return dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_graph_capture_and_replay_parity(dtype):
    """Captured dynamics + multi-step rollout matches eager execution in float32 and float64."""
    model = _model_for_dtype(fixed_base_model(4), dtype)
    B, nv = 8, model.nv
    tol = _tol_for_dtype(dtype)

    def rollout(q, v, tau):
        for _ in range(3):
            q, v = at.step(model, q, v, tau, 0.01)
        return q, v, at.rnea(model, q, v, at.aba(model, q, v, tau))

    q0 = leaf((B, nv), 1, "cuda", dtype=dtype, requires_grad=False)
    v0 = leaf((B, nv), 2, "cuda", dtype=dtype, requires_grad=False)
    tau0 = leaf((B, nv), 3, "cuda", dtype=dtype, requires_grad=False)

    graph = at.cuda_graph(rollout, q0, v0, tau0)
    assert isinstance(graph, at.CudaGraph)
    try:
        # Replay with initial inputs matches eager.
        got = graph(q0, v0, tau0)
        want = rollout(q0, v0, tau0)
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w, **tol)

        # Replay with completely new inputs matches eager.
        q1 = leaf((B, nv), 11, "cuda", dtype=dtype, requires_grad=False)
        v1 = leaf((B, nv), 12, "cuda", dtype=dtype, requires_grad=False)
        tau1 = leaf((B, nv), 13, "cuda", dtype=dtype, requires_grad=False)
        got1 = graph(q1, v1, tau1)
        want1 = rollout(q1, v1, tau1)
        for g, w in zip(got1, want1):
            torch.testing.assert_close(g, w, **tol)
    finally:
        graph.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_graph_input_mutation_and_output_buffer_reuse(dtype):
    """In-place mutation of caller inputs drives updated replays, and graph outputs are reused
    in-place across calls (requiring `.clone()` to retain earlier results)."""
    model = _model_for_dtype(fixed_base_model(3), dtype)
    B, nv = 6, model.nv
    tol = _tol_for_dtype(dtype)

    def fn(q, v, tau):
        return at.aba(model, q, v, tau)

    q = leaf((B, nv), 21, "cuda", dtype=dtype, requires_grad=False)
    v = leaf((B, nv), 22, "cuda", dtype=dtype, requires_grad=False)
    tau = leaf((B, nv), 23, "cuda", dtype=dtype, requires_grad=False)

    graph = at.cuda_graph(fn, q, v, tau)
    try:
        out_ref = graph(q, v, tau)
        first_snapshot = out_ref.clone()
        eager_first = fn(q, v, tau)
        torch.testing.assert_close(first_snapshot, eager_first, **tol)

        # Mutate the caller's input tensors in-place and replay.
        q.add_(0.25)
        v.mul_(-0.7)
        tau.sub_(0.4)

        out_second = graph(q, v, tau)
        eager_second = fn(q, v, tau)
        torch.testing.assert_close(out_second, eager_second, **tol)

        # Output buffer is owned by the graph and overwritten on replay, while the clone survived.
        assert out_second.data_ptr() == out_ref.data_ptr()
        torch.testing.assert_close(out_ref, eager_second, **tol)
        assert not torch.allclose(first_snapshot, eager_second)
    finally:
        graph.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_graph_autograd_inside_capture(dtype):
    """`torch.autograd.grad` inside the captured function differentiates w.r.t. static inputs."""
    model = _model_for_dtype(fixed_base_model(3), dtype)
    B, nv = 5, model.nv
    tol = dict(atol=5e-4, rtol=5e-4) if dtype == torch.float32 else dict(atol=1e-10, rtol=1e-10)

    def value_and_grads(q, v, tau):
        acc = at.aba(model, q, v, tau)
        loss = (acc * acc).sum()
        dq, dv, dtau = torch.autograd.grad(loss, (q, v, tau))
        return loss, dq, dv, dtau

    q0 = leaf((B, nv), 31, "cuda", dtype=dtype, requires_grad=True)
    v0 = leaf((B, nv), 32, "cuda", dtype=dtype, requires_grad=True)
    tau0 = leaf((B, nv), 33, "cuda", dtype=dtype, requires_grad=True)

    graph = at.cuda_graph(value_and_grads, q0, v0, tau0)
    try:
        q1 = leaf((B, nv), 41, "cuda", dtype=dtype, requires_grad=True)
        v1 = leaf((B, nv), 42, "cuda", dtype=dtype, requires_grad=True)
        tau1 = leaf((B, nv), 43, "cuda", dtype=dtype, requires_grad=True)

        got = graph(q1, v1, tau1)
        want = value_and_grads(q1, v1, tau1)
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w, **tol)
    finally:
        graph.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_graph_floating_configuration_and_structured_args(dtype):
    """Capture and replay with `Configuration`, `SE3`, nested containers (`tuple`/`list`/`dict`),
    and non-tensor constants."""
    model = _model_for_dtype(floating_base_model(2), dtype)
    B, nv = 4, model.nv
    tol = _tol_for_dtype(dtype)

    def make_inputs(seed):
        xi = leaf((B, 6), seed, "cuda", dtype=dtype, requires_grad=False, bound=0.4)
        a0 = leaf((B, 1), seed + 1, "cuda", dtype=dtype, requires_grad=False, bound=0.5)
        a1 = leaf((B, 1), seed + 2, "cuda", dtype=dtype, requires_grad=False, bound=0.5)
        q = build_floating_config(model, xi, [a0, a1])
        pose = at.SE3.exp(xi)
        state = {"v": leaf((B, nv), seed + 3, "cuda", dtype=dtype, requires_grad=False),
                 "tau": leaf((B, nv), seed + 4, "cuda", dtype=dtype, requires_grad=False)}
        extra = [leaf((B, 3), seed + 5, "cuda", dtype=dtype, requires_grad=False)]
        return q, pose, state, extra, 0.01

    def fn(q, pose, state, extra, dt):
        q_next, v_next = at.step(model, q, state["v"], state["tau"], dt)
        moved = pose.act(extra[0])
        return q_next.assemble()[0], v_next, moved

    args0 = make_inputs(50)
    graph = at.cuda_graph(fn, *args0)
    try:
        args1 = make_inputs(60)
        got = graph(*args1)
        want = fn(*args1)
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w, **tol)
    finally:
        graph.close()


def test_cuda_graph_constrained_dynamics():
    """Constrained ABA and impulse dynamics capture and replay with parity against eager."""
    model = fixed_base_model(4)
    tip = np.eye(4)
    tip[:3, 3] = [0.1, -0.05, 0.08]
    model.add_frame("tip", model.num_bodies - 1, tip)
    contacts = arti.ContactSet(model, [("tip", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)])
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, mu=1e-2)
    B, nv = 4, model.nv

    def fn(q, v, tau):
        a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=settings)
        vp, imp = at.impulse_dynamics(model, contacts, q, v, restitution=0.2, settings=settings)
        return a, lam, vp, imp

    q0 = leaf((B, nv), 71, "cuda", requires_grad=False)
    v0 = leaf((B, nv), 72, "cuda", requires_grad=False)
    tau0 = leaf((B, nv), 73, "cuda", requires_grad=False)

    graph = at.cuda_graph(fn, q0, v0, tau0)
    try:
        q1 = leaf((B, nv), 81, "cuda", requires_grad=False)
        v1 = leaf((B, nv), 82, "cuda", requires_grad=False)
        tau1 = leaf((B, nv), 83, "cuda", requires_grad=False)
        for g, w in zip(graph(q1, v1, tau1), fn(q1, v1, tau1)):
            torch.testing.assert_close(g, w, atol=1e-9, rtol=1e-9)
    finally:
        graph.close()


def test_cuda_graph_invalid_usage_errors():
    """Verify validation errors on capture and replay: CPU tensors, wrong arity, shape, dtype,
    device mismatch, and replay after close()."""
    model = fixed_base_model(3)
    B, nv = 4, model.nv
    fn = lambda q, v, tau: at.aba(model, q, v, tau)  # noqa: E731

    # Capture with CPU tensor -> ValueError
    q_cpu = leaf((B, nv), 1, "cpu", requires_grad=False)
    v_cuda = leaf((B, nv), 2, "cuda", requires_grad=False)
    tau_cuda = leaf((B, nv), 3, "cuda", requires_grad=False)
    with pytest.raises(ValueError, match="CUDA tensor"):
        at.cuda_graph(fn, q_cpu, v_cuda, tau_cuda)

    q_cuda = q_cpu.cuda()
    graph = at.cuda_graph(fn, q_cuda, v_cuda, tau_cuda)
    try:
        # Wrong number of tensor arguments
        with pytest.raises(ValueError, match="captured with 3 tensors, called with 2"):
            graph(q_cuda, v_cuda)

        # Wrong shape
        q_bad_shape = leaf((B + 1, nv), 4, "cuda", requires_grad=False)
        with pytest.raises(ValueError, match="captured a"):
            graph(q_bad_shape, v_cuda, tau_cuda)

        # Wrong dtype (float32 passed to float64 graph)
        with pytest.raises(ValueError, match="captured a"):
            graph(q_cuda.to(torch.float32), v_cuda, tau_cuda)

        # Wrong device (CPU tensor passed to CUDA graph)
        with pytest.raises(ValueError, match="captured a"):
            graph(q_cpu, v_cuda, tau_cuda)
    finally:
        graph.close()

    # Replay after close() -> RuntimeError
    assert graph.graph is None
    with pytest.raises(RuntimeError, match="closed CudaGraph"):
        graph(q_cuda, v_cuda, tau_cuda)


def test_cuda_graph_capture_failure_reports_runtime_error():
    """Uncapturable operations (host synchronization inside `fn`) raise a descriptive RuntimeError.
    Executed in a subprocess so the failed CUDA capture cannot poison the test runner's context."""
    script = (
        "import torch, articulus.torch as at\n"
        "x = torch.ones(4, device='cuda')\n"
        "def bad(t):\n"
        "    if float(t.sum().item()) > 0:\n"
        "        return t + 1\n"
        "    return t\n"
        "try:\n"
        "    at.cuda_graph(bad, x, warmup=1)\n"
        "except RuntimeError as err:\n"
        "    assert 'could not be captured' in str(err), str(err)\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
