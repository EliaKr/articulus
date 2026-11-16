"""The derivatives of integrate, difference and interpolate: the scalar JVPs against finite
differences on the manifold, the VJPs as their adjoints, the dense Jacobians against both, and
articulus.batch (both layouts) and articulus.cuda against the scalar ones."""
import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch
from conftest import TREES, make_tree

DT, ALPHA, DALPHA = 0.3, 0.35, 0.7
cu = arti.cuda
needs_cuda = pytest.mark.skipif(cu is None or not cu.is_available(), reason="no CUDA build or device")


def every_joint():
    """One body per joint type, a fixed and a mimic body."""
    model = arti.Model()
    model.add_root()
    place = np.eye(4)
    place[:3, 3] = [0.1, 0.05, 0.0]
    joints = [arti.Joint.revolute(np.array([0, 0, 1], dtype=float)), arti.Joint.prismatic(np.array([1, 0, 0], dtype=float)),
              arti.Joint.continuous(np.array([0, 1, 0], dtype=float)), arti.Joint.so2(), arti.Joint.so3(), arti.Joint.fixed(),
              arti.Joint.se2(), arti.Joint.se3(), arti.Joint.screw(np.array([0, 0, 1], dtype=float), 0.05),
              arti.Joint.cylindrical(np.array([1, 0, 0], dtype=float)), arti.Joint.translation3()]
    parent = 0
    for index, joint in enumerate(joints):
        parent = model.add_body(f"b{index}", parent, joint, place)
        if index == 3:
            parent = model.add_mimic_body("mimic", parent, arti.Joint.revolute(np.array([1, 0, 0], dtype=float)), place, 1, -0.5, 0.2)
    return model


MODELS = [pytest.param(every_joint, id="every_joint")] + [
    pytest.param(lambda s=s, f=f, m=m: make_tree(s, f, m), id=f"tree{s}-{'floating' if f else 'fixed'}"
                 + ("-mimic" if m else "")) for s, f, m in TREES[:4]]


def states(model, count, seed):
    """(q0, q1, v, dq0, dq1, dv, bar), each (n, count): q1 is q0 moved by a moderate tangent."""
    rng = np.random.default_rng(seed)
    q0 = np.stack([arti.random_configuration(model, seed=seed * 100 + i) for i in range(count)], axis=1)
    q1 = np.stack([arti.integrate(model, q0[:, i], 0.5 * rng.standard_normal(model.nv), 1.0)
                   for i in range(count)], axis=1)
    return (q0, q1, *(rng.standard_normal((model.nv, count)) for _ in range(5)))


@pytest.mark.parametrize("make", MODELS)
def test_jvps_match_finite_differences(make):
    model = make()
    q0, q1, v, dq0, dq1, dv, _ = (x[:, 0] for x in states(model, 1, 3))
    h = 1e-6

    def moved(q, d, s):
        return arti.integrate(model, q, s * d, 1.0)

    q_next, dq_next = arti.integrate_jvp(model, q0, v, DT, dq0, dv)
    np.testing.assert_allclose(q_next, arti.integrate(model, q0, v, DT))
    plus = arti.integrate(model, moved(q0, dq0, h), v + h * dv, DT)
    minus = arti.integrate(model, moved(q0, dq0, -h), v - h * dv, DT)
    np.testing.assert_allclose(dq_next, arti.difference(model, minus, plus) / (2 * h), atol=1e-7)

    d, dd = arti.difference_jvp(model, q0, q1, dq0, dq1)
    np.testing.assert_allclose(d, arti.difference(model, q0, q1))
    expected = (arti.difference(model, moved(q0, dq0, h), moved(q1, dq1, h))
                - arti.difference(model, moved(q0, dq0, -h), moved(q1, dq1, -h))) / (2 * h)
    np.testing.assert_allclose(dd, expected, atol=1e-7)

    q, dq = arti.interpolate_jvp(model, q0, q1, ALPHA, dq0, dq1, DALPHA)
    np.testing.assert_allclose(q, arti.interpolate(model, q0, q1, ALPHA))
    plus = arti.interpolate(model, moved(q0, dq0, h), moved(q1, dq1, h), ALPHA + h * DALPHA)
    minus = arti.interpolate(model, moved(q0, dq0, -h), moved(q1, dq1, -h), ALPHA - h * DALPHA)
    np.testing.assert_allclose(dq, arti.difference(model, minus, plus) / (2 * h), atol=1e-7)


@pytest.mark.parametrize("make", MODELS)
def test_vjps_are_adjoints_and_jacobians_match(make):
    model = make()
    q0, q1, v, dq0, dq1, dv, bar = (x[:, 0] for x in states(model, 1, 5))
    tol = dict(rtol=1e-10, atol=1e-10)

    _, tangent = arti.integrate_jvp(model, q0, v, DT, dq0, dv)
    q_bar, v_bar = arti.integrate_vjp(model, q0, v, DT, bar)
    np.testing.assert_allclose(bar @ tangent, q_bar @ dq0 + v_bar @ dv, **tol)
    A, B = arti.integrate_derivatives(model, q0, v, DT)
    np.testing.assert_allclose(A @ dq0 + B @ dv, tangent, **tol)

    _, tangent = arti.difference_jvp(model, q0, q1, dq0, dq1)
    q0_bar, q1_bar = arti.difference_vjp(model, q0, q1, bar)
    np.testing.assert_allclose(bar @ tangent, q0_bar @ dq0 + q1_bar @ dq1, **tol)
    A, B = arti.difference_derivatives(model, q0, q1)
    np.testing.assert_allclose(A @ dq0 + B @ dq1, tangent, **tol)

    _, tangent = arti.interpolate_jvp(model, q0, q1, ALPHA, dq0, dq1, DALPHA)
    q0_bar, q1_bar, alpha_bar = arti.interpolate_vjp(model, q0, q1, ALPHA, bar)
    np.testing.assert_allclose(bar @ tangent, q0_bar @ dq0 + q1_bar @ dq1 + alpha_bar * DALPHA, **tol)
    A, B, c = arti.interpolate_derivatives(model, q0, q1, ALPHA)
    np.testing.assert_allclose(A @ dq0 + B @ dq1 + c * DALPHA, tangent, **tol)
    np.testing.assert_allclose(c, arti.difference(model, q0, q1), **tol)


def scalar(model, q0, q1, v, dq0, dq1, dv, bar):
    """Every result of the scalar functions, robot by robot, stacked on a last axis."""
    count = q0.shape[1]

    def each(function):
        results = [function(*(x[:, i] for x in (q0, q1, v, dq0, dq1, dv, bar))) for i in range(count)]
        return tuple(np.stack([np.asarray(r[k]) for r in results], axis=-1) for k in range(len(results[0])))

    return {
        "integrate_jvp": each(lambda a, b, v_, d0, d1, dv_, w: arti.integrate_jvp(model, a, v_, DT, d0, dv_)),
        "integrate_vjp": each(lambda a, b, v_, d0, d1, dv_, w: arti.integrate_vjp(model, a, v_, DT, w)),
        "integrate_derivatives": each(lambda a, b, v_, *_: arti.integrate_derivatives(model, a, v_, DT)),
        "difference_jvp": each(lambda a, b, v_, d0, d1, dv_, w: arti.difference_jvp(model, a, b, d0, d1)),
        "difference_vjp": each(lambda a, b, v_, d0, d1, dv_, w: arti.difference_vjp(model, a, b, w)),
        "difference_derivatives": each(lambda a, b, *_: arti.difference_derivatives(model, a, b)),
        "interpolate_jvp": each(
            lambda a, b, v_, d0, d1, dv_, w: arti.interpolate_jvp(model, a, b, ALPHA, d0, d1, DALPHA)),
        "interpolate_vjp": each(lambda a, b, v_, d0, d1, dv_, w: arti.interpolate_vjp(model, a, b, ALPHA, w)),
        "interpolate_derivatives": each(lambda a, b, *_: arti.interpolate_derivatives(model, a, b, ALPHA)),
    }


def assert_results(got, expected, tol):
    for g, e in zip(got, expected):
        np.testing.assert_allclose(np.asarray(g), e, **tol)


@pytest.mark.parametrize("make", MODELS)
def test_batch_matches_scalar(make):
    model = make()
    count = 11   # a partial trailing pack at every width
    q0, q1, v, dq0, dq1, dv, bar = data = states(model, count, 7)
    expected = scalar(model, *data)
    ws = batch.BatchWorkspace(model, count)
    tol = dict(rtol=1e-12, atol=1e-12)
    assert_results(batch.integrate_jvp(ws, q0, v, DT, dq0, dv), expected["integrate_jvp"], tol)
    assert_results(batch.integrate_vjp(ws, q0, v, DT, bar), expected["integrate_vjp"], tol)
    assert_results(batch.integrate_derivatives(ws, q0, v, DT), expected["integrate_derivatives"], tol)
    assert_results(batch.difference_jvp(ws, q0, q1, dq0, dq1), expected["difference_jvp"], tol)
    assert_results(batch.difference_vjp(ws, q0, q1, bar), expected["difference_vjp"], tol)
    assert_results(batch.difference_derivatives(ws, q0, q1), expected["difference_derivatives"], tol)
    assert_results(batch.interpolate_jvp(ws, q0, q1, ALPHA, dq0, dq1, DALPHA), expected["interpolate_jvp"], tol)
    assert_results(batch.interpolate_vjp(ws, q0, q1, ALPHA, bar), expected["interpolate_vjp"], tol)
    assert_results(batch.interpolate_derivatives(ws, q0, q1, ALPHA), expected["interpolate_derivatives"], tol)

    # The robot-major entry points articulus.torch uses: (batch, n) arrays, a missing tangent zero.
    rows = {name: np.ascontiguousarray(x.T) for name, x in zip(("q0", "q1", "v", "dq0", "dq1", "dv", "bar"), data)}
    np.testing.assert_allclose(batch._integrate_robot_major(ws, rows["q0"], rows["v"], DT),
                               expected["integrate_jvp"][0].T, **tol)
    np.testing.assert_allclose(batch._integrate_jvp_robot_major(ws, rows["v"], DT, rows["dq0"], rows["dv"]),
                               expected["integrate_jvp"][1].T, **tol)
    np.testing.assert_allclose(batch._integrate_jvp_robot_major(ws, rows["v"], DT, None, rows["dv"]),
                               batch.integrate_jvp(ws, q0, v, DT, 0 * dq0, dv)[1].T, **tol)
    assert_results([x.T for x in batch._integrate_vjp_robot_major(ws, rows["v"], DT, rows["bar"])],
                   expected["integrate_vjp"], tol)
    np.testing.assert_allclose(batch._difference_robot_major(ws, rows["q0"], rows["q1"]),
                               expected["difference_jvp"][0].T, **tol)
    np.testing.assert_allclose(batch._difference_jvp_robot_major(ws, rows["q0"], rows["q1"], rows["dq0"], rows["dq1"]),
                               expected["difference_jvp"][1].T, **tol)
    assert_results([x.T for x in batch._difference_vjp_robot_major(ws, rows["q0"], rows["q1"], rows["bar"])],
                   expected["difference_vjp"], tol)
    np.testing.assert_allclose(batch._interpolate_robot_major(ws, rows["q0"], rows["q1"], ALPHA),
                               expected["interpolate_jvp"][0].T, **tol)
    np.testing.assert_allclose(batch._interpolate_jvp_robot_major(
        ws, rows["q0"], rows["q1"], ALPHA, rows["dq0"], rows["dq1"], DALPHA), expected["interpolate_jvp"][1].T, **tol)
    q0_bar, q1_bar, alpha_bar = batch._interpolate_vjp_robot_major(ws, rows["q0"], rows["q1"], ALPHA, rows["bar"])
    assert_results((q0_bar.T, q1_bar.T, alpha_bar), expected["interpolate_vjp"], tol)


def test_batch_float32_matches_float64():
    model = make_tree(2, floating=True, mimic=True)
    count = 9
    data = states(model, count, 11)
    single = [x.astype(np.float32) for x in data]
    q0, q1, v, dq0, dq1, dv, bar = single
    ws64, ws32 = batch.BatchWorkspace(model, count), batch.BatchWorkspace32(model.to_float32(), count)
    tol = dict(rtol=2e-4, atol=2e-4)
    for name, call in {
            "integrate_jvp": lambda ws, a, b, v_, d0, d1, dv_, w: ws_call(batch.integrate_jvp, ws, a, v_, DT, d0, dv_),
            "integrate_vjp": lambda ws, a, b, v_, d0, d1, dv_, w: ws_call(batch.integrate_vjp, ws, a, v_, DT, w),
            "difference_jvp": lambda ws, a, b, v_, d0, d1, dv_, w: ws_call(batch.difference_jvp, ws, a, b, d0, d1),
            "difference_vjp": lambda ws, a, b, v_, d0, d1, dv_, w: ws_call(batch.difference_vjp, ws, a, b, w),
            "interpolate_jvp": lambda ws, a, b, v_, d0, d1, dv_, w: ws_call(
                batch.interpolate_jvp, ws, a, b, ALPHA, d0, d1, DALPHA),
            "interpolate_vjp": lambda ws, a, b, v_, d0, d1, dv_, w: ws_call(batch.interpolate_vjp, ws, a, b, ALPHA, w),
            "interpolate_derivatives": lambda ws, a, b, *_: ws_call(batch.interpolate_derivatives, ws, a, b, ALPHA),
    }.items():
        got = call(ws32, *single)
        expected = call(ws64, *data)
        for g, e in zip(got, expected):
            assert np.asarray(g).dtype == np.float32, name
            np.testing.assert_allclose(g, e, **tol, err_msg=name)


def ws_call(function, ws, *args):
    return function(ws, *args)


@needs_cuda
@pytest.mark.parametrize("float32", [False, True])
@pytest.mark.parametrize("make", MODELS[:3])
def test_cuda_matches_scalar(make, float32):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device for torch")
    model = make()
    count = 37   # not a multiple of any block size
    data = states(model, count, 13)
    expected = scalar(model, *data)
    if float32:
        device_model, kind, dtype = cu.DeviceModel32(model.to_float32()), cu.Batch32, torch.float32
        b = kind(device_model, model.to_float32(), count)
        tol = dict(rtol=1e-4, atol=1e-4)
    else:
        device_model, kind, dtype = cu.DeviceModel(model), cu.Batch, torch.float64
        b = kind(device_model, model, count)
        tol = dict(rtol=1e-10, atol=1e-10)
    q0, q1, v, dq0, dq1, dv, bar = (torch.tensor(np.ascontiguousarray(x.T), dtype=dtype, device="cuda") for x in data)

    def check(got, expected_rows, dense=()):
        got = got if isinstance(got, tuple) else (got,)
        for index, (g, e) in enumerate(zip(got, expected_rows)):
            g = g.double().cpu().numpy()
            e = np.asarray(e)
            if index in dense:                      # (batch, nv * nv) row-major per robot
                e = e.reshape(model.nv * model.nv, -1)
            np.testing.assert_allclose(g.reshape(count, -1), e.reshape(-1, count).T, **tol)

    check(cu.integrate_cuda(b, q0, v, DT), expected["integrate_jvp"][:1])
    check(cu.integrate_jvp_cuda(b, q0, v, DT, dq0, dv), expected["integrate_jvp"])
    check(cu.integrate_vjp_cuda(b, q0, v, DT, bar), expected["integrate_vjp"])
    check(cu.integrate_derivatives_cuda(b, q0, v, DT), expected["integrate_derivatives"], dense=(0, 1))
    check(cu.difference_cuda(b, q0, q1), expected["difference_jvp"][:1])
    check(cu.difference_jvp_cuda(b, q0, q1, dq0, dq1), expected["difference_jvp"])
    check(cu.difference_vjp_cuda(b, q0, q1, bar), expected["difference_vjp"])
    check(cu.difference_derivatives_cuda(b, q0, q1), expected["difference_derivatives"], dense=(0, 1))
    check(cu.interpolate_cuda(b, q0, q1, ALPHA), expected["interpolate_jvp"][:1])
    check(cu.interpolate_jvp_cuda(b, q0, q1, ALPHA, dq0, dq1, DALPHA), expected["interpolate_jvp"])
    check(cu.interpolate_vjp_cuda(b, q0, q1, ALPHA, bar), expected["interpolate_vjp"])
    check(cu.interpolate_derivatives_cuda(b, q0, q1, ALPHA), expected["interpolate_derivatives"], dense=(0, 1))

    out = torch.empty(count, model.nq, dtype=dtype, device="cuda")
    assert cu.integrate_cuda(b, q0, v, DT, out=out) is out
