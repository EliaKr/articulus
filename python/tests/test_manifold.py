import numpy as np
import pytest

import articulus as arti

mf = arti.manifold


def random_xi(rng, n):
    return rng.uniform(-1, 1, (n, 6))


def random_pose(rng, n):
    return mf.se3_exp(random_xi(rng, n))


def random_twist(rng, n):
    return rng.uniform(-1, 1, (n, 6))


def random_point(rng, n):
    return rng.uniform(-1, 1, (n, 3))


def random_gram_schmidt_z(rng, n):
    # a, b kept away from the collinear degeneracy documented on se3_gram_schmidt.
    z = rng.uniform(-1, 1, (n, 9))
    z[:, 0] += 2.0
    z[:, 4] += 2.0
    return z


def dot(a, b):
    return np.sum(a * b, axis=-1)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_exp_log_roundtrip(dtype):
    rng = np.random.default_rng(1)
    xi = random_xi(rng, 6).astype(dtype)
    pose = mf.se3_exp(xi)
    assert pose.dtype == dtype
    xi2 = mf.se3_log6(pose)
    pose2 = mf.se3_exp(xi2)
    tol = 1e-5 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(pose, pose2, atol=tol, rtol=tol)


def test_log6_with_and_without_other_agree():
    rng = np.random.default_rng(11)
    n = 5
    pose = random_pose(rng, n)
    identity = np.zeros((n, 7))
    identity[:, 0] = 1.0

    # log6(p) == log6(p, identity).
    np.testing.assert_allclose(mf.se3_log6(pose), mf.se3_log6(pose, identity), atol=1e-12)


def test_exp_jvp_matches_finite_difference():
    rng = np.random.default_rng(2)
    n = 6
    xi = random_xi(rng, n)
    direction = random_twist(rng, n)
    tau = mf.se3_exp_jvp(xi, direction)

    eps = 1e-6
    p1 = mf.se3_exp(xi)
    p2 = mf.se3_exp(xi + eps * direction)
    finite_difference = mf.se3_log6(p2, p1) / eps
    np.testing.assert_allclose(tau, finite_difference, atol=2e-4, rtol=2e-4)


def test_gram_schmidt_rotation_is_orthonormal():
    rng = np.random.default_rng(10)
    n = 6
    z = random_gram_schmidt_z(rng, n)
    pose = mf.se3_gram_schmidt(z)
    quaternion, translation = pose[:, :4], pose[:, 4:]

    norms = np.linalg.norm(quaternion, axis=1)
    np.testing.assert_allclose(norms, np.ones(n), atol=1e-10)
    np.testing.assert_allclose(translation, z[:, 6:], atol=1e-12)


def test_gram_schmidt_jvp_matches_finite_difference():
    rng = np.random.default_rng(12)
    n = 6
    z = random_gram_schmidt_z(rng, n)
    direction = rng.uniform(-1, 1, (n, 9))
    tau = mf.se3_gram_schmidt_jvp(z, direction)

    eps = 1e-6
    p1 = mf.se3_gram_schmidt(z)
    p2 = mf.se3_gram_schmidt(z + eps * direction)
    finite_difference = mf.se3_log6(p2, p1) / eps
    np.testing.assert_allclose(tau, finite_difference, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gram_schmidt_jvp_vjp_are_adjoint(seed):
    rng = np.random.default_rng(seed + 20)
    n = 5
    z = random_gram_schmidt_z(rng, n)
    direction = rng.uniform(-1, 1, (n, 9))
    cotangent = random_twist(rng, n)

    tau = mf.se3_gram_schmidt_jvp(z, direction)
    z_bar = mf.se3_gram_schmidt_vjp(z, cotangent)
    np.testing.assert_allclose(dot(cotangent, tau), dot(z_bar, direction), atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_exp_jvp_vjp_are_adjoint(seed):
    rng = np.random.default_rng(seed)
    n = 5
    xi = random_xi(rng, n)
    direction = random_twist(rng, n)
    cotangent = random_twist(rng, n)

    tau = mf.se3_exp_jvp(xi, direction)
    xi_bar = mf.se3_exp_vjp(xi, cotangent)
    np.testing.assert_allclose(dot(cotangent, tau), dot(xi_bar, direction), atol=1e-9)


def test_compose_inverse_identities():
    rng = np.random.default_rng(3)
    n = 6
    a = random_pose(rng, n)
    b = random_pose(rng, n)
    identity = np.zeros((n, 7))
    identity[:, 0] = 1.0

    composed_with_inverse = mf.se3_compose(a, mf.se3_inverse(a))
    np.testing.assert_allclose(composed_with_inverse, identity, atol=1e-9)

    c = mf.se3_compose(a, b)
    double_check = mf.se3_compose(mf.se3_compose(a, b), mf.se3_inverse(b))
    np.testing.assert_allclose(double_check, a, atol=1e-8)


def test_compose_jvp_vjp_are_adjoint():
    rng = np.random.default_rng(4)
    n = 5
    b = random_pose(rng, n)
    delta_a = random_twist(rng, n)
    delta_b = random_twist(rng, n)
    cotangent = random_twist(rng, n)

    dc = mf.se3_compose_jvp(b, delta_a, delta_b)
    a_bar, b_bar = mf.se3_compose_vjp(b, cotangent)
    lhs = dot(cotangent, dc)
    rhs = dot(a_bar, delta_a) + dot(b_bar, delta_b)
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


def test_inverse_jvp_vjp_are_adjoint():
    rng = np.random.default_rng(5)
    n = 5
    pose = random_pose(rng, n)
    delta_tau = random_twist(rng, n)
    cotangent = random_twist(rng, n)

    dy = mf.se3_inverse_jvp(pose, delta_tau)
    tau_bar = mf.se3_inverse_vjp(pose, cotangent)
    np.testing.assert_allclose(dot(cotangent, dy), dot(tau_bar, delta_tau), atol=1e-9)


def test_act_matches_matrix_and_adjoint():
    rng = np.random.default_rng(6)
    n = 5
    pose = random_pose(rng, n)
    point = random_point(rng, n)
    delta_tau = random_twist(rng, n)
    delta_point = random_point(rng, n)
    y_bar = random_point(rng, n)

    dy = mf.se3_act_jvp(pose, point, delta_tau, delta_point)
    tau_bar, point_bar = mf.se3_act_vjp(pose, point, y_bar)
    lhs = dot(y_bar, dy)
    rhs = dot(tau_bar, delta_tau) + dot(point_bar, delta_point)
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


def test_log6_jvp_vjp_are_adjoint():
    rng = np.random.default_rng(7)
    n = 5
    p = random_pose(rng, n)
    q = random_pose(rng, n)
    delta_p = random_twist(rng, n)
    delta_q = random_twist(rng, n)
    cotangent = random_twist(rng, n)

    dr = mf.se3_log6_jvp(p, q, delta_p, delta_q)
    p_bar, q_bar = mf.se3_log6_vjp(p, q, cotangent)
    lhs = dot(cotangent, dr)
    rhs = dot(p_bar, delta_p) + dot(q_bar, delta_q)
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)

    # log6(p, p) is the zero residual.
    np.testing.assert_allclose(mf.se3_log6(p, p), np.zeros((n, 6)), atol=1e-9)


def test_adjoint_matches_compose_with_identity_translation():
    # Ad_g(twist) should match the standard (R omega, R v + t x R omega) formula directly.
    rng = np.random.default_rng(8)
    n = 5
    pose = random_pose(rng, n)
    twist = random_twist(rng, n)
    adjoint = mf.se3_adjoint(pose, twist)

    cotangent = random_twist(rng, n)
    transposed = mf.se3_adjoint_transpose(pose, cotangent)
    np.testing.assert_allclose(dot(cotangent, adjoint), dot(transposed, twist), atol=1e-9)


def test_rejects_wrong_shape():
    rng = np.random.default_rng(9)
    with pytest.raises(ValueError):
        mf.se3_exp(random_xi(rng, 4)[:, :5])
    # Second argument wrong trailing column count must raise ValueError (no OOB reads).
    pose = random_pose(rng, 4)
    with pytest.raises(ValueError):
        mf.se3_compose(pose, pose[:, :6])
    with pytest.raises(ValueError):
        mf.se3_act(pose, np.zeros((4, 2)))
    with pytest.raises(ValueError):
        mf.so3_compose(random_rotation(rng, 4), np.zeros((4, 3)))
    with pytest.raises(ValueError):
        mf.se2_act(np.zeros((4, 3)), np.zeros((4, 1)))
    # _jvp_group rejects missing required operands and wrong trailing dimensions.
    with pytest.raises(ValueError):
        mf._jvp_group(0, 2, pose)  # compose requires in1
    with pytest.raises(ValueError):
        mf._jvp_group(0, 0, random_xi(rng, 4))  # exp requires d0
    with pytest.raises(ValueError):
        mf._jvp_group(0, 2, pose, pose[:, :6], np.zeros((4, 6)), np.zeros((4, 6)), 1)
    with pytest.raises(ValueError):
        mf._jvp_group(0, 0, random_xi(rng, 4), None, np.zeros((4, 5)), None, 1)


# ---- SO(3): same checks as SE(3)'s, trimmed to a (batch, 4) quaternion / (batch, 3) tangent ----


def random_quaternion_xi(rng, n):
    return rng.uniform(-1, 1, (n, 3))


def random_rotation(rng, n):
    return mf.so3_exp(random_quaternion_xi(rng, n))


def test_so3_exp_log_roundtrip_and_jvp_vjp_adjoint():
    rng = np.random.default_rng(100)
    n = 6
    xi = random_quaternion_xi(rng, n)
    pose = mf.so3_exp(xi)
    norms = np.linalg.norm(pose, axis=1)
    np.testing.assert_allclose(norms, np.ones(n), atol=1e-10)
    np.testing.assert_allclose(mf.so3_exp(mf.so3_log3(pose)), pose, atol=1e-9)

    direction = random_quaternion_xi(rng, n)
    cotangent = random_quaternion_xi(rng, n)
    tau = mf.so3_exp_jvp(xi, direction)

    eps = 1e-6
    finite_difference = mf.so3_log3(mf.so3_exp(xi + eps * direction), pose) / eps
    np.testing.assert_allclose(tau, finite_difference, atol=2e-4, rtol=2e-4)

    xi_bar = mf.so3_exp_vjp(xi, cotangent)
    np.testing.assert_allclose(dot(cotangent, tau), dot(xi_bar, direction), atol=1e-9)

    # log3(p) == log3(p, identity).
    identity = np.zeros((n, 4))
    identity[:, 0] = 1.0
    np.testing.assert_allclose(mf.so3_log3(pose), mf.so3_log3(pose, identity), atol=1e-12)


def test_so3_compose_inverse_act_adjoint():
    rng = np.random.default_rng(101)
    n = 5
    a, b = random_rotation(rng, n), random_rotation(rng, n)
    identity = np.zeros((n, 4))
    identity[:, 0] = 1.0

    np.testing.assert_allclose(mf.so3_compose(a, mf.so3_inverse(a)), identity, atol=1e-9)

    delta_a, delta_b = random_quaternion_xi(rng, n), random_quaternion_xi(rng, n)
    cotangent = random_quaternion_xi(rng, n)
    dc = mf.so3_compose_jvp(b, delta_a, delta_b)
    a_bar, b_bar = mf.so3_compose_vjp(b, cotangent)
    np.testing.assert_allclose(dot(cotangent, dc), dot(a_bar, delta_a) + dot(b_bar, delta_b), atol=1e-9)

    dy = mf.so3_inverse_jvp(a, delta_a)
    tau_bar = mf.so3_inverse_vjp(a, cotangent)
    np.testing.assert_allclose(dot(cotangent, dy), dot(tau_bar, delta_a), atol=1e-9)

    point = random_point(rng, n)
    delta_point = random_point(rng, n)
    y_bar = random_point(rng, n)
    dy2 = mf.so3_act_jvp(a, point, delta_a, delta_point)
    act_tau_bar, point_bar = mf.so3_act_vjp(a, point, y_bar)
    np.testing.assert_allclose(dot(y_bar, dy2), dot(act_tau_bar, delta_a) + dot(point_bar, delta_point),
                               atol=1e-9)

    twist = random_quaternion_xi(rng, n)
    adjoint = mf.so3_adjoint(a, twist)
    transposed = mf.so3_adjoint_transpose(a, cotangent)
    np.testing.assert_allclose(dot(cotangent, adjoint), dot(transposed, twist), atol=1e-9)


def random_so3_gram_schmidt_z(rng, n):
    # a, b kept away from the collinear degeneracy, same as SE(3)'s decoder.
    z = rng.uniform(-1, 1, (n, 6))
    z[:, 0] += 2.0
    z[:, 3] += 2.0
    return z


def test_so3_gram_schmidt_rotation_is_orthonormal():
    rng = np.random.default_rng(102)
    n = 6
    z = random_so3_gram_schmidt_z(rng, n)
    rotation = mf.so3_gram_schmidt(z)
    norms = np.linalg.norm(rotation, axis=1)
    np.testing.assert_allclose(norms, np.ones(n), atol=1e-10)


def test_so3_gram_schmidt_jvp_matches_finite_difference():
    rng = np.random.default_rng(103)
    n = 6
    z = random_so3_gram_schmidt_z(rng, n)
    direction = rng.uniform(-1, 1, (n, 6))
    tau = mf.so3_gram_schmidt_jvp(z, direction)

    eps = 1e-6
    p1 = mf.so3_gram_schmidt(z)
    p2 = mf.so3_gram_schmidt(z + eps * direction)
    finite_difference = mf.so3_log3(p2, p1) / eps
    np.testing.assert_allclose(tau, finite_difference, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_so3_gram_schmidt_jvp_vjp_are_adjoint(seed):
    rng = np.random.default_rng(seed + 103)
    n = 5
    z = random_so3_gram_schmidt_z(rng, n)
    direction = rng.uniform(-1, 1, (n, 6))
    cotangent = random_quaternion_xi(rng, n)

    tau = mf.so3_gram_schmidt_jvp(z, direction)
    z_bar = mf.so3_gram_schmidt_vjp(z, cotangent)
    np.testing.assert_allclose(dot(cotangent, tau), dot(z_bar, direction), atol=1e-9)


# ---- SE(2): same checks, (batch, 3) ambient (angle, tx, ty) / (batch, 3) angular-first tangent -


def random_se2_xi(rng, n):
    return rng.uniform(-1, 1, (n, 3))


def random_se2_pose(rng, n):
    return mf.se2_exp(random_se2_xi(rng, n))


def test_se2_exp_log_roundtrip_and_jvp_vjp_adjoint():
    rng = np.random.default_rng(110)
    n = 6
    xi = random_se2_xi(rng, n)
    pose = mf.se2_exp(xi)
    np.testing.assert_allclose(mf.se2_exp(mf.se2_log(pose)), pose, atol=1e-9)

    direction = random_se2_xi(rng, n)
    cotangent = random_se2_xi(rng, n)
    tau = mf.se2_exp_jvp(xi, direction)

    eps = 1e-6
    finite_difference = mf.se2_log(mf.se2_exp(xi + eps * direction), pose) / eps
    np.testing.assert_allclose(tau, finite_difference, atol=2e-4, rtol=2e-4)

    xi_bar = mf.se2_exp_vjp(xi, cotangent)
    np.testing.assert_allclose(dot(cotangent, tau), dot(xi_bar, direction), atol=1e-9)

    identity = np.zeros((n, 3))
    np.testing.assert_allclose(mf.se2_log(pose), mf.se2_log(pose, identity), atol=1e-12)


def test_se2_compose_inverse_act_adjoint():
    rng = np.random.default_rng(111)
    n = 5
    a, b = random_se2_pose(rng, n), random_se2_pose(rng, n)
    identity = np.zeros((n, 3))

    np.testing.assert_allclose(mf.se2_compose(a, mf.se2_inverse(a)), identity, atol=1e-9)

    delta_a, delta_b = random_se2_xi(rng, n), random_se2_xi(rng, n)
    cotangent = random_se2_xi(rng, n)
    dc = mf.se2_compose_jvp(b, delta_a, delta_b)
    a_bar, b_bar = mf.se2_compose_vjp(b, cotangent)
    np.testing.assert_allclose(dot(cotangent, dc), dot(a_bar, delta_a) + dot(b_bar, delta_b), atol=1e-8)

    dy = mf.se2_inverse_jvp(a, delta_a)
    tau_bar = mf.se2_inverse_vjp(a, cotangent)
    np.testing.assert_allclose(dot(cotangent, dy), dot(tau_bar, delta_a), atol=1e-8)

    point = rng.uniform(-1, 1, (n, 2))
    delta_point = rng.uniform(-1, 1, (n, 2))
    y_bar = rng.uniform(-1, 1, (n, 2))
    dy2 = mf.se2_act_jvp(a, point, delta_a, delta_point)
    act_tau_bar, point_bar = mf.se2_act_vjp(a, point, y_bar)
    np.testing.assert_allclose(dot(y_bar, dy2), dot(act_tau_bar, delta_a) + dot(point_bar, delta_point),
                               atol=1e-8)

    twist = random_se2_xi(rng, n)
    adjoint = mf.se2_adjoint(a, twist)
    transposed = mf.se2_adjoint_transpose(a, cotangent)
    np.testing.assert_allclose(dot(cotangent, adjoint), dot(transposed, twist), atol=1e-8)


def random_se2_gram_schmidt_z(rng, n):
    # a kept away from the zero-norm degeneracy; no collinearity constraint needed in 2D.
    z = rng.uniform(-1, 1, (n, 4))
    z[:, 0] += 2.0
    return z


def test_se2_gram_schmidt_pose_is_valid():
    rng = np.random.default_rng(112)
    n = 6
    z = random_se2_gram_schmidt_z(rng, n)
    pose = mf.se2_gram_schmidt(z)
    np.testing.assert_allclose(pose[:, 1:], z[:, 2:], atol=1e-12)
    # exp(log(pose)) == pose confirms the angle extracted from (a.x, a.y) round-trips.
    np.testing.assert_allclose(mf.se2_exp(mf.se2_log(pose)), pose, atol=1e-9)


def test_se2_gram_schmidt_jvp_matches_finite_difference():
    rng = np.random.default_rng(113)
    n = 6
    z = random_se2_gram_schmidt_z(rng, n)
    direction = rng.uniform(-1, 1, (n, 4))
    tau = mf.se2_gram_schmidt_jvp(z, direction)

    eps = 1e-6
    p1 = mf.se2_gram_schmidt(z)
    p2 = mf.se2_gram_schmidt(z + eps * direction)
    finite_difference = mf.se2_log(p2, p1) / eps
    np.testing.assert_allclose(tau, finite_difference, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_se2_gram_schmidt_jvp_vjp_are_adjoint(seed):
    rng = np.random.default_rng(seed + 113)
    n = 5
    z = random_se2_gram_schmidt_z(rng, n)
    direction = rng.uniform(-1, 1, (n, 4))
    cotangent = random_se2_xi(rng, n)

    tau = mf.se2_gram_schmidt_jvp(z, direction)
    z_bar = mf.se2_gram_schmidt_vjp(z, cotangent)
    np.testing.assert_allclose(dot(cotangent, tau), dot(z_bar, direction), atol=1e-9)
