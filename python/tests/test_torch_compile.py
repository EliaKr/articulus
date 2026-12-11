"""articulus.torch under torch.compile(fullgraph=True): every op traces without a graph break and gives
the eager values and gradients, on the CPU and CUDA."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

cuda = pytest.mark.skipif(arti.cuda is None or not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]


@pytest.fixture(autouse=True, scope="module")
def release_compiled_code():
    """Compiled code keeps the models it was compiled for alive: drop it after this module."""
    yield
    import gc
    torch._dynamo.reset()
    gc.collect()


def backend(device):
    """Inductor where it can run (on CUDA it needs Triton), AOTAutograd's eager backend otherwise:
    either traces the whole graph, which is what these tests check."""
    if device == "cuda":
        try:
            import triton  # noqa: F401
        except ImportError:
            return "aot_eager"
    return "inductor"


def leaves(device, seed, *shapes):
    rng = np.random.default_rng(seed)
    return [torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, device=device,
                         requires_grad=True) for shape in shapes]


def assert_compiles(function, inputs, device, atol=1e-10):
    """`function(*inputs)` (a tensor or a tuple of them) compiled with fullgraph=True: the same
    values as eager, and the same gradients of a weighted sum of the outputs."""
    torch._dynamo.reset()
    compiled = torch.compile(function, fullgraph=True, backend=backend(device))
    results = []
    for run in (function, compiled):
        outputs = run(*inputs)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        loss = sum((output * (index + 1)).sum() for index, output in enumerate(outputs))
        grads = torch.autograd.grad(loss, [x for x in inputs if x.requires_grad], allow_unused=True)
        results.append((outputs, grads))
    (expected, expected_grads), (actual, actual_grads) = results
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=atol, rtol=1e-9)
    for a, b in zip(actual_grads, expected_grads):
        if a is None or b is None:
            assert a is None and b is None
        else:
            torch.testing.assert_close(a, b, atol=atol, rtol=1e-9)


GROUPS = [(at.SE3, at.log6, 6, 9, 3), (at.SO3, at.log3, 3, 6, 3), (at.SE2, at.se2_log, 3, 4, 2)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group", GROUPS, ids=["se3", "so3", "se2"])
def test_manifold_operations(device, group):
    kind, log, tangent, raw, point = group

    def chain(xi, z, step, p):
        a = kind.exp(xi)
        b = kind.from_gram_schmidt(z + torch.tensor([2.0] + [0.0] * (raw - 1), dtype=z.dtype,
                                                    device=z.device))
        c = (a @ b.inverse()).integrate(step)
        return log(c), log(c, a), c.act(p)

    inputs = leaves(device, 0, (5, tangent), (5, raw), (5, tangent), (5, point))
    assert_compiles(chain, inputs, device)


def arm():
    """A fixed-base chain: a plain tensor q."""
    model = arti.Model()
    model.add_root()
    parent = 0
    inertia = arti.Inertia(1.0, np.array([0.0, 0.0, 0.1]), np.eye(3) * 0.01)
    for joint in range(5):
        placement = np.eye(4)
        placement[2, 3] = 0.2
        axis = np.array([0.0, 1.0, 0.0]) if joint % 2 else np.array([0.0, 0.0, 1.0])
        parent = model.add_body(f"link{joint}", parent, arti.Joint.revolute(axis), placement,
                                inertia)
    model.add_frame("tool", parent, np.eye(4))
    return model


def floating():
    from test_constrained_dynamics import legged
    return legged()[0]


def floating_q(model, xi, joints):
    return at.Configuration.from_blocks(model, at.SE3.exp(0.3 * xi), joints)


DYNAMICS = [
    ("aba", lambda model, q, v, x: at.aba(model, q, v, x)),
    ("rnea", lambda model, q, v, x: at.rnea(model, q, v, x)),
    ("mass_matvec", lambda model, q, v, x: at.mass_matvec(model, q, x)),
    ("inverse_mass_matvec", lambda model, q, v, x: at.inverse_mass_matvec(model, q, x)),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", DYNAMICS, ids=[name for name, _ in DYNAMICS])
def test_dynamics_plain_q(device, op):
    model = arm()
    _, call = op
    inputs = leaves(device, 1, (6, model.nv), (6, model.nv), (6, model.nv))
    assert_compiles(lambda q, v, x: call(model, q, v, x), inputs, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", DYNAMICS, ids=[name for name, _ in DYNAMICS])
def test_dynamics_floating_base(device, op):
    model = floating()
    _, call = op
    inputs = leaves(device, 2, (6, 6), (6, model.nq - 7), (6, model.nv), (6, model.nv))
    assert_compiles(lambda xi, joints, v, x: call(model, floating_q(model, xi, joints), v, x),
                    inputs, device)


@pytest.mark.parametrize("device", DEVICES)
def test_rollout_with_per_robot_parameters(device):
    """A short BPTT rollout on a workspace whose robots have their own gravity, recompiled for no
    new batch size."""
    model = arm()
    workspace = at.make_workspace(model, 4, device=device)
    at.upload_gravity(workspace, torch.tensor([[0.0, 0.0, -9.81 + robot] for robot in range(4)],
                                              dtype=torch.float64, device=device))

    def rollout(q, v, taus):
        for k in range(taus.shape[0]):
            v = v + 0.01 * at.aba(model, q, v, taus[k], workspace=workspace)
            q = q + 0.01 * v
        return q, v

    q, v = leaves(device, 3, (4, model.nv), (4, model.nv))
    taus, = leaves(device, 4, (5, 4, model.nv))
    assert_compiles(rollout, [q, v, taus], device)


def test_parameter_change_between_forward_and_backward_raises():
    model = arm()
    workspace = at.make_workspace(model, 3)
    compiled = torch.compile(lambda q: at.aba(model, q, q, q, workspace=workspace).sum(),
                             fullgraph=True, backend=backend("cpu"))
    q, = leaves("cpu", 5, (3, model.nv))
    loss = compiled(q)
    at.upload_gravity(workspace, torch.zeros(3, 3, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="parameters changed"):
        loss.backward()


def test_forward_mode_under_compile_raises():
    """Forward mode is an eager feature: the compiled Functions have no jvp, and PyTorch says so."""
    import torch.autograd.forward_ad as fwad
    model = arm()
    q, v, tau = (x.detach() for x in leaves("cpu", 6, (2, model.nv), (2, model.nv), (2, model.nv)))
    compiled = torch.compile(lambda q, v, tau: at.aba(model, q, v, tau), fullgraph=True,
                             backend=backend("cpu"))
    with fwad.dual_level():
        with pytest.raises(Exception, match="dual tensor"):
            compiled(q, fwad.make_dual(v, torch.ones_like(v)), tau)


R = arti.ReferenceFrame
REFERENCES = [R.LOCAL, R.LOCAL_WORLD_ALIGNED, R.WORLD]


def floating_inputs(model, device, seed, extra=1):
    """xi, joints and `extra` (batch, nv) tensors."""
    return leaves(device, seed, (5, 6), (5, model.nq - 7), *[(5, model.nv)] * extra)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", REFERENCES, ids=["local", "lwa", "world"])
def test_frame_kinematics_and_jacobians(device, reference):
    model = floating()
    frames = [model.frame_index("foot+1"), model.frame_index("foot-1")]

    def kinematics(xi, joints, v, a):
        q = floating_q(model, xi, joints)
        pose, velocity, acceleration = at.frame_kinematics(model, q, v, a, frames,
                                                           reference=reference)
        rotation, translation = at.frame_placement(model, q, frames[0])
        return (at.log6(pose), velocity, acceleration, rotation, translation,
                at.frame_velocity(model, q, v, frames[1], reference=reference),
                at.frame_jacobian(model, q, frames[0], reference=reference),
                at.body_jacobian(model, q, 2))

    assert_compiles(kinematics, floating_inputs(model, device, 7, extra=2), device)


@pytest.mark.parametrize("device", DEVICES)
def test_center_of_mass(device):
    model = floating()

    def com(xi, joints, v, a):
        q = floating_q(model, xi, joints)
        return (at.center_of_mass(model, q), *at.center_of_mass(model, q, v, a),
                at.center_of_mass_jacobian(model, q))

    assert_compiles(com, floating_inputs(model, device, 8, extra=2), device)


PRODUCTS = [
    ("nonlinear_effects", lambda m, q, v, x, f: at.nonlinear_effects(m, q, v)),
    ("generalized_gravity", lambda m, q, v, x, f: at.generalized_gravity(m, q)),
    ("energies", lambda m, q, v, x, f: (at.potential_energy(m, q), at.kinetic_energy(m, q, v))),
    ("coriolis", lambda m, q, v, x, f: (at.coriolis_matrix(m, q, v), at.coriolis_matvec(m, q, v, x),
                                        at.coriolis_transpose_matvec(m, q, v, x))),
    ("centroidal_momentum", lambda m, q, v, x, f: (
        at.centroidal_momentum(m, q, v), at.centroidal_momentum_time_variation(m, q, v, x))),
    ("centroidal_map", lambda m, q, v, x, f: (
        at.centroidal_map(m, q), *at.centroidal_map(m, q, v), at.centroidal_map_matvec(m, q, x),
        at.centroidal_map_transpose_matvec(m, q, f))),
    ("centroidal_map_time_variation", lambda m, q, v, x, f: (
        at.centroidal_map_time_variation(m, q, v),
        at.centroidal_map_time_variation_matvec(m, q, v, x),
        at.centroidal_map_time_variation_transpose_matvec(m, q, v, f))),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", PRODUCTS, ids=[name for name, _ in PRODUCTS])
def test_products(device, op):
    model = floating()
    _, call = op

    def product(xi, joints, v, x, f):
        result = call(model, floating_q(model, xi, joints), v, x, f)
        return result if isinstance(result, tuple) else (result,)

    inputs = floating_inputs(model, device, 9, extra=2) + leaves(device, 10, (5, 6))
    assert_compiles(product, inputs, device)


def legged_set():
    from test_constrained_dynamics import legged
    return legged()


def wrench_leaf(model, device, seed, batch=5):
    return leaves(device, seed, (batch, model.num_bodies, 6))[0]


@pytest.mark.parametrize("device", DEVICES)
def test_contact_dynamics(device):
    model, contacts = legged_set()

    def dynamics(xi, joints, v, x, forces, wrenches):
        q = floating_q(model, xi, joints)
        return (at.aba(model, q, v, x, contacts=contacts, contact_forces=forces,
                       external_forces=wrenches),
                at.rnea(model, q, v, x, contacts=contacts, contact_forces=forces),
                at.nonlinear_effects(model, q, v, external_forces=wrenches),
                at.contact_acceleration(model, contacts, q, v, x),
                at.contact_jacobian_transpose_matvec(model, contacts, q, forces))

    inputs = (floating_inputs(model, device, 11, extra=2)
              + leaves(device, 12, (5, contacts.force_dimension)) + [wrench_leaf(model, device, 13)])
    assert_compiles(dynamics, inputs, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [arti.ConstraintSolver.RECURSIVE, arti.ConstraintSolver.DIRECT])
def test_constrained_dynamics(device, solver):
    model, contacts = legged_set()
    s = arti.ConstraintSettings(solver=solver)

    def constrained(xi, joints, v, tau, wrenches):
        q = floating_q(model, xi, joints)
        a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=s, external_forces=wrenches)
        warm, _ = at.constrained_aba(model, contacts, q, v, tau, settings=s, lambda_guess=lam.detach())
        v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, restitution=0.2, settings=s)
        return a, lam, warm, v_plus, impulse

    inputs = floating_inputs(model, device, 14, extra=2) + [wrench_leaf(model, device, 15)]
    assert_compiles(constrained, inputs, device, atol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [arti.ConstraintSolver.RECURSIVE, arti.ConstraintSolver.DIRECT])
def test_steps(device, solver):
    model, contacts = legged_set()
    applied = arti.ContactSet(model, [("foot+1", arti.ContactKind.WRENCH, R.LOCAL)])
    s = arti.ConstraintSettings(solver=solver)

    def steps(xi, joints, v, tau, forces, applied_forces, wrenches):
        q = floating_q(model, xi, joints)
        q_next, v_next = at.step(model, q, v, tau, 0.01, contacts=contacts, contact_forces=forces,
                                 external_forces=wrenches)
        base, joints_next = q_next.blocks()
        q_c, v_c, lam = at.constrained_step(model, contacts, q, v, tau, 0.01, settings=s,
                                            external_forces=wrenches, applied=applied,
                                            applied_forces=applied_forces)
        base_c, joints_c = q_c.blocks()
        return at.log6(base), joints_next, v_next, at.log6(base_c), joints_c, v_c, lam

    inputs = (floating_inputs(model, device, 16, extra=2)
              + leaves(device, 17, (5, contacts.force_dimension), (5, applied.force_dimension))
              + [wrench_leaf(model, device, 18)])
    assert_compiles(steps, inputs, device, atol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
def test_plain_q_step(device):
    model = arm()

    def rollout(q, v, taus):
        for k in range(taus.shape[0]):
            q, v = at.step(model, q, v, taus[k], 0.01)
        return q, v

    q, v = leaves(device, 19, (3, model.nv), (3, model.nv))
    taus, = leaves(device, 20, (4, 3, model.nv))
    assert_compiles(rollout, [q, v, taus], device)


@pytest.mark.parametrize("device", DEVICES)
def test_out(device):
    """out= under torch.compile: the result is copied into it."""
    model = floating()
    xi, joints, v, tau = (x.detach() for x in floating_inputs(model, device, 21, extra=2))
    a = torch.empty_like(v)

    def outs(xi, joints, v, tau, a):
        q = floating_q(model, xi, joints)
        return (at.aba(model, q, v, tau, out=a),
                at.centroidal_map(model, q, v, out=(None, None, None)))

    torch._dynamo.reset()
    with torch.no_grad():
        result, state = torch.compile(outs, fullgraph=True, backend=backend(device))(
            xi, joints, v, tau, a)
        expected = at.aba(model, floating_q(model, xi, joints), v, tau)
    assert result is a
    torch.testing.assert_close(a, expected)
    assert len(state) == 3


def test_batch_size_changes_compile_once_more():
    """A new batch size recompiles once, with a dynamic batch dimension; later ones reuse it."""
    from torch._dynamo.utils import counters
    model = arm()
    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(lambda q, v, tau: at.aba(model, q, v, tau), fullgraph=True,
                             backend=backend("cpu"))
    for batch in (2, 3, 5, 8):
        q, v, tau = leaves("cpu", batch, (batch, model.nv), (batch, model.nv), (batch, model.nv))
        torch.testing.assert_close(compiled(q, v, tau), at.aba(model, q, v, tau))
    assert counters["stats"]["unique_graphs"] == 2


def every_op(model, contacts, applied, xi, joints, v, x, f6, forces, applied_forces, wrenches):
    """The output of every op of articulus.torch, with every input differentiable."""
    q = floating_q(model, xi, joints)
    frames = [model.frame_index("foot+1")]
    return [
        at.log6(at.SE3.from_gram_schmidt(torch.cat([f6, f6[:, :3]], dim=1) + 2).inverse()
                @ at.SE3.exp(xi)), at.SE3.exp(xi).integrate(xi).act(f6[:, :3]),
        at.log3(at.SO3.from_gram_schmidt(f6 + 2).inverse() @ at.SO3.exp(xi[:, :3])),
        at.SO3.exp(xi[:, :3]).integrate(xi[:, 3:]).act(f6[:, :3]),
        at.se2_log(at.SE2.from_gram_schmidt(f6[:, :4] + 2).inverse() @ at.SE2.exp(xi[:, :3])),
        at.SE2.exp(xi[:, :3]).integrate(xi[:, 3:]).act(f6[:, :2]),
        at.aba(model, q, v, x), at.rnea(model, q, v, x), at.mass_matvec(model, q, x),
        at.aba(model, q, v, x, workspace=at.make_workspace(model, v.shape[0], device=v.device)),
        at.inverse_mass_matvec(model, q, x),
        *at.frame_kinematics(model, q, v, x, frames)[1:],
        at.frame_jacobian(model, q, frames[0]),
        at.frame_jacobian(model, q, frames[0], reference=R.WORLD),
        at.frame_jacobian(model, q, [frames[0], frames[0]]),
        at.body_jacobian(model, q, 2), at.body_jacobian(model, q, [2, 2]),
        *at.center_of_mass(model, q, v), *at.center_of_mass(model, q, v, x),
        at.center_of_mass(model, q), at.center_of_mass_jacobian(model, q),
        at.nonlinear_effects(model, q, v), at.generalized_gravity(model, q),
        at.potential_energy(model, q), at.kinetic_energy(model, q, v),
        at.coriolis_matrix(model, q, v), at.coriolis_matvec(model, q, v, x),
        at.coriolis_transpose_matvec(model, q, v, x), at.centroidal_momentum(model, q, v),
        at.centroidal_momentum_time_variation(model, q, v, x), at.centroidal_map(model, q),
        *at.centroidal_map(model, q, v), at.centroidal_map_matvec(model, q, x),
        at.centroidal_map_transpose_matvec(model, q, f6),
        at.centroidal_map_time_variation(model, q, v),
        at.centroidal_map_time_variation_matvec(model, q, v, x),
        at.centroidal_map_time_variation_transpose_matvec(model, q, v, f6),
        at.aba(model, q, v, x, contacts=contacts, contact_forces=forces, external_forces=wrenches),
        at.rnea(model, q, v, x, contacts=contacts, contact_forces=forces),
        at.contact_acceleration(model, contacts, q, v, x),
        at.contact_jacobian_transpose_matvec(model, contacts, q, forces),
        *at.constrained_aba(model, contacts, q, v, x, external_forces=wrenches),
        *at.impulse_dynamics(model, contacts, q, v),
        at.step(model, q, v, x, 0.01, contacts=contacts, contact_forces=forces,
                external_forces=wrenches)[1],
        *at.constrained_step(model, contacts, q, v, x, 0.01, external_forces=wrenches,
                             applied=applied, applied_forces=applied_forces)[1:],
        at.aba(model, q, v, x, contacts=contacts, contact_forces=forces, external_forces=wrenches,
               gravity=f6[:, :3]),
        at.rnea(model, q, v, x, contacts=contacts, contact_forces=forces, gravity=f6[:, :3]),
        *at.constrained_aba(model, contacts, q, v, x, external_forces=wrenches, gravity=f6[:, :3]),
        *at.impulse_dynamics(model, contacts, q, v, gravity=f6[:, :3]),
        at.step(model, q, v, x, 0.01, contacts=contacts, contact_forces=forces,
                external_forces=wrenches, gravity=f6[:, :3])[1],
        *at.constrained_step(model, contacts, q, v, x, 0.01, external_forces=wrenches,
                             applied=applied, applied_forces=applied_forces,
                             gravity=f6[:, :3])[1:],
        *configuration_outputs(model, q, v, x),
    ]


def configuration_outputs(model, q, v, x):
    """integrate, difference and interpolate, each configuration by its blocks."""
    moved = at.integrate(model, q, x, 0.1)
    base, joints = at.integrate(model, q, v, 0.01).blocks()
    middle, middle_joints = at.interpolate(model, q, moved, 0.3).blocks()
    return [at.log6(base), joints, at.difference(model, q, moved), at.log6(middle), middle_joints]


def recorded_natives(device):
    """(name, arguments) of the first call of every native that every op makes on `device`, in
    both derivative modes."""
    import torch.autograd.forward_ad as fwad
    calls = {}
    call = at._call

    def record(name, *args):
        calls.setdefault(name, args)
        return call(name, *args)

    at._call = record
    try:
        model, contacts = legged_set()
        applied = arti.ContactSet(model, [("foot+1", arti.ContactKind.WRENCH, R.LOCAL)])
        inputs = (leaves(device, 22, (3, 6), (3, model.nq - 7), (3, model.nv), (3, model.nv),
                         (3, 6), (3, contacts.force_dimension), (3, applied.force_dimension))
                  + [wrench_leaf(model, device, 24, batch=3)])
        outputs = every_op(model, contacts, applied, *inputs)
        sum((output * (k + 1)).sum() for k, output in enumerate(outputs)).backward()
        model_fric = model.with_friction(
            np.full(model.nv, 0.1, dtype=np.float64), np.full(model.nv, 0.05, dtype=np.float64))
        q_reg = floating_q(model_fric, inputs[0].detach(), inputs[1].detach())
        at.joint_torque_regressor(model_fric, q_reg, inputs[2].detach(), inputs[3].detach(),
                                  placements=True, gravity=True, joint_dynamics=True)
        at.rnea_gravity_jacobian(model_fric, q_reg)
        at.rnea_joint_dynamics_jacobian(model_fric, inputs[2].detach(), inputs[3].detach())
        # On the CPU the backward of aba starts from its forward's factorization; the backward
        # that runs ABA again (aba_vjp) is the one without it.
        keep = at._KEEP_FORWARD_STATE
        at._KEEP_FORWARD_STATE = False
        try:
            outputs = every_op(model, contacts, applied, *inputs)
            sum((output * (k + 1)).sum() for k, output in enumerate(outputs)).backward()
        finally:
            at._KEEP_FORWARD_STATE = keep
        with fwad.dual_level():
            duals = [fwad.make_dual(x.detach(), torch.ones_like(x)) for x in inputs]
            fused_outputs = every_op(model, contacts, applied, *duals)
            unfused_duals = [fwad.make_dual(x, torch.ones_like(x)) for x in inputs]
            unfused_outputs = every_op(model, contacts, applied, *unfused_duals)
            for fused, unfused in zip(fused_outputs, unfused_outputs):
                fp, ft = fwad.unpack_dual(fused)
                up, ut = fwad.unpack_dual(unfused)
                assert ft is not None
                torch.testing.assert_close(fp, up.detach(), atol=1e-10, rtol=1e-9)
                torch.testing.assert_close(ft, ut.detach(), atol=1e-9, rtol=1e-8)
    finally:
        at._call = call
    return calls


@pytest.mark.parametrize("device", DEVICES)
def test_native_ops_pass_opcheck(device):
    """Every native op the representative calls reach agrees with its registered shape function,
    schema and dispatch (torch.library.opcheck), on the arguments it was called with."""
    calls = recorded_natives(device)
    other_device = ({"aba_keep_cuda", "aba_vjp_kept_cuda", "rnea_keep_cuda", "rnea_vjp_kept_cuda",
                     "nonlinear_effects_keep_cuda", "nonlinear_effects_vjp_kept_cuda",
                     "generalized_gravity_keep_cuda", "generalized_gravity_vjp_kept_cuda",
                     "step_keep_cuda", "step_vjp_kept_cuda", "inverse_mass_matvec_keep_cuda",
                     "inverse_mass_matvec_vjp_kept_cuda", "centroidal_momentum_keep_cuda",
                     "centroidal_momentum_vjp_kept_cuda",
                     "centroidal_map_transpose_matvec_keep_cuda",
                     "centroidal_map_transpose_matvec_vjp_kept_cuda",
                     "centroidal_momentum_time_variation_keep_cuda",
                     "centroidal_momentum_time_variation_vjp_kept_cuda",
                     "constrained_dynamics_keep_cuda",
                     "constrained_dynamics_vjp_kept_cuda", "constrained_step_keep_cuda",
                     "constrained_step_vjp_kept_cuda", "impulse_dynamics_keep_cuda",
                     "impulse_dynamics_vjp_kept_cuda"}
                    if device == "cpu" else {"aba_keep", "aba_vjp_kept", "step_keep",
                                             "step_vjp_kept", "inverse_mass_matvec_keep",
                                             "inverse_mass_matvec_vjp_kept",
                                             "centroidal_momentum_keep",
                                             "centroidal_momentum_vjp_kept",
                                             "centroidal_map_transpose_matvec_keep",
                                             "centroidal_map_transpose_matvec_vjp_kept",
                                             "centroidal_momentum_time_variation_keep",
                                             "centroidal_momentum_time_variation_vjp_kept",
                                             "constrained_dynamics_keep",
                                             "constrained_dynamics_vjp_kept",
                                             "constrained_step_keep",
                                             "constrained_step_vjp_kept",
                                             "impulse_dynamics_keep",
                                             "impulse_dynamics_vjp_kept"})
    assert set(calls) == set(at._NATIVES) - other_device
    for name, args in sorted(calls.items()):
        args = tuple(arg.detach().clone() if isinstance(arg, torch.Tensor) else arg for arg in args)
        if name == "checked_parameters":   # eager mode passes the version as an int
            args = (args[0], torch.tensor(args[1]), *args[2:])
        torch.library.opcheck(getattr(torch.ops.articulus, name).default, args,
                              test_utils=("test_schema", "test_faketensor",
                                          "test_aot_dispatch_dynamic"))


@cuda
@pytest.mark.parametrize("group", ["se3", "so3"])
def test_identity_log_traces_no_cpu_constant(group):
    """log6(p) and log3(p) compare against the identity: building it must not leave a CPU tensor
    constant in a CUDA graph, which would keep the cudagraphs backend from capturing it."""
    from torch._dynamo.backends.common import aot_autograd

    constants = []

    def collect(graph, _inputs):
        for node in graph.graph.nodes:
            if node.op == "get_attr":
                value = getattr(graph, node.target)
                if isinstance(value, torch.Tensor):
                    constants.append(value.device.type)
        return graph

    torch._dynamo.reset()
    (xi,) = leaves("cuda", 3, (4, 6 if group == "se3" else 3))
    if group == "se3":
        function = lambda xi: at.log6(at.SE3.exp(xi)).square().sum()  # noqa: E731
    else:
        function = lambda xi: at.log3(at.SO3.exp(xi)).square().sum()  # noqa: E731
    compiled = torch.compile(function, fullgraph=True,
                             backend=aot_autograd(fw_compiler=collect, bw_compiler=collect))
    compiled(xi).backward()
    assert "cpu" not in constants


def test_compiled_graphs_keep_the_objects_they_traced():
    """A compiled graph keeps an object's handle, not the object: a temporary contact set it traced
    stays valid after the caches drop what nothing else holds (a call of another batch size)."""
    import gc

    from test_constrained_dynamics import chain

    model, _ = chain()
    rng = np.random.default_rng(0)
    q, v, tau = (torch.tensor(rng.uniform(-1, 1, (4, n))) for n in (model.nq, model.nv, model.nv))
    point = [("tip", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL)]
    compiled = torch.compile(
        lambda q, v, tau, contacts: at.constrained_aba(model, contacts, q, v, tau)[0])
    expected = compiled(q, v, tau, arti.ContactSet(model, point))
    for robots in range(1, 6):
        gc.collect()
        at.aba(model, q[:robots], v[:robots], tau[:robots])   # a cache miss: drops unused objects
        torch.testing.assert_close(compiled(q, v, tau, arti.ContactSet(model, point)), expected)


def test_clear_traced_objects_cache_reclaims_unused_without_breaking_active():
    """`clear_traced_objects_cache()` drops unused traced models after dynamo reset while keeping
    models held by active compiled functions valid."""
    import gc

    torch._dynamo.reset()
    at.clear_traced_objects_cache()

    # Compile with a temporary model, then discard both the compiled fn and the model.
    temp_model = arm()
    temp_id = id(temp_model)
    q, v, tau = leaves("cpu", 7, (3, temp_model.nq), (3, temp_model.nv), (3, temp_model.nv))
    compiled_temp = torch.compile(
        lambda q, v, tau: at.aba(temp_model, q, v, tau), fullgraph=True, backend="inductor")
    _ = compiled_temp(q, v, tau)
    assert temp_id in at._TRACED_OBJECTS

    del compiled_temp, temp_model
    torch._dynamo.reset()
    gc.collect()
    cleared = at.clear_traced_objects_cache()
    assert cleared > 0
    assert temp_id not in at._TRACED_OBJECTS
    assert temp_id not in at._OBJECTS

    # An active compiled function whose model is still held remains valid after clearing.
    active_model = arm()
    q2, v2, tau2 = leaves("cpu", 8, (3, active_model.nq), (3, active_model.nv), (3, active_model.nv))
    compiled_active = torch.compile(
        lambda q, v, tau: at.aba(active_model, q, v, tau), fullgraph=True, backend="inductor")
    expected = compiled_active(q2, v2, tau2)
    at.clear_traced_objects_cache()
    actual = compiled_active(q2, v2, tau2)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
