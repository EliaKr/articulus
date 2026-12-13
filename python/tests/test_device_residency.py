"""Device residency: CPU inputs stay on the CPU (outputs, gradients and tangents, without ever
initializing CUDA), and CUDA inputs stay on CUDA with no host round trip on the way.

The CUDA side is checked with the CUDA profiler (CUPTI, through `torch.profiler`), which sees every
copy, synchronization and allocation in the process, our own bindings' included: after a warm-up
call, an op must issue no host<->device copy, no synchronous copy, no stream, event or device
synchronization and no device allocation. That covers every `articulus.torch` op (forward,
backward and forward mode) and every tensor-in `articulus.cuda.*_cuda` binding; the NumPy entry
points of `articulus.cuda` copy by design and are not checked."""
import collections
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")

cu = arti.cuda
needs_cuda = pytest.mark.skipif(cu is None or not cu.is_available() or not torch.cuda.is_available(),
                                reason="needs CUDA")

# The ops, each a function of (at, model, contacts, q, v, a, tau, wrenches, forces) returning a
# tensor or a tuple of tensors (Configurations by their blocks). Shared with the CPU subprocess.
OPS = textwrap.dedent('''
    import articulus as arti

    def flat(out):
        out = out if isinstance(out, tuple) else (out,)
        result = []
        for item in out:
            if isinstance(item, (tuple, list)):
                result += flat(tuple(item))
            elif isinstance(item, at.Configuration):
                base, joints = item.blocks()
                result += [at.log6(base), joints]
            elif isinstance(item, at.SE3):
                result.append(at.log6(item))
            else:
                result.append(item)
        return result

    def ops(at, model, contacts, frames):
        direct = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)
        return {
            "aba": lambda q, v, a, tau, w, f: at.aba(model, q, v, tau),
            "aba_wrenches_contacts": lambda q, v, a, tau, w, f: at.aba(
                model, q, v, tau, external_forces=w, contacts=contacts, contact_forces=f),
            "rnea": lambda q, v, a, tau, w, f: at.rnea(model, q, v, a, external_forces=w),
            "nonlinear_effects": lambda q, v, a, tau, w, f: at.nonlinear_effects(model, q, v),
            "generalized_gravity": lambda q, v, a, tau, w, f: at.generalized_gravity(model, q),
            "energies": lambda q, v, a, tau, w, f: (at.kinetic_energy(model, q, v), at.potential_energy(model, q)),
            "mass_matvec": lambda q, v, a, tau, w, f: (at.mass_matvec(model, q, v), at.inverse_mass_matvec(model, q, v)),
            "coriolis": lambda q, v, a, tau, w, f: (at.coriolis_matrix(model, q, v), at.coriolis_matvec(model, q, v, a)),
            "centroidal": lambda q, v, a, tau, w, f: (at.centroidal_map(model, q, v),
                                                     at.centroidal_momentum_time_variation(model, q, v, a)),
            "center_of_mass": lambda q, v, a, tau, w, f: (at.center_of_mass(model, q, v, a),
                                                         at.center_of_mass_jacobian(model, q)),
            "frames": lambda q, v, a, tau, w, f: (
                at.frame_kinematics(model, q, v, a, frames, reference=arti.ReferenceFrame.WORLD),
                at.frame_jacobian(model, q, frames[0], reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED),
                at.body_jacobian(model, q, model.num_bodies - 1)),
            "contacts": lambda q, v, a, tau, w, f: (at.contact_acceleration(model, contacts, q, v, a),
                                                   at.contact_jacobian_transpose_matvec(model, contacts, q, f)),
            "constrained_aba": lambda q, v, a, tau, w, f: at.constrained_aba(
                model, contacts, q, v, tau, settings=direct, external_forces=w),
            "constrained_aba_proximal": lambda q, v, a, tau, w, f: at.constrained_aba(
                model, contacts, q, v, tau, external_forces=w),
            "step": lambda q, v, a, tau, w, f: at.step(model, q, v, tau, 0.01, external_forces=w),
            "constrained_step": lambda q, v, a, tau, w, f: at.constrained_step(
                model, contacts, q, v, tau, 0.01, settings=direct, external_forces=w),
            "constrained_step_proximal": lambda q, v, a, tau, w, f: at.constrained_step(
                model, contacts, q, v, tau, 0.01, external_forces=w),
            "configuration": lambda q, v, a, tau, w, f: (
                at.integrate(model, q, v, 0.01), at.difference(model, q, at.integrate(model, q, a, 0.1)),
                at.interpolate(model, q, at.integrate(model, q, tau, 0.1), 0.3)),
        }
''')


def _model():
    from test_constrained_dynamics import legged
    model, contacts = legged()
    frames = [model.frame_index("foot+1"), model.frame_index("foot-1")]
    return model, contacts, frames


def _inputs(at, model, contacts, device, batch=3):
    generator = torch.Generator().manual_seed(0)

    def rand(*shape, scale=1.0):
        return (scale * (2 * torch.rand(*shape, generator=generator, dtype=torch.float64) - 1)).to(device)

    xi = rand(batch, 6, scale=0.3).requires_grad_()
    joints = rand(batch, model.nq - 7, scale=0.4).requires_grad_()
    leaves = [xi, joints] + [rand(batch, model.nv).requires_grad_() for _ in range(3)]
    leaves.append(rand(batch, model.num_bodies, 6).requires_grad_())
    leaves.append(rand(batch, contacts.force_dimension).requires_grad_())
    return leaves


def test_cpu_inputs_never_touch_cuda():
    """In a fresh interpreter: every op on CPU tensors, forward, backward and forward mode, gives CPU
    results and leaves CUDA uninitialized."""
    script = OPS + textwrap.dedent('''
        import sys
        import torch
        import articulus.torch as at
        import torch.autograd.forward_ad as fwad
        sys.path.insert(0, sys.argv[1])
        from test_device_residency import _inputs, _model
        model, contacts, frames = _model()
        for name, op in ops(at, model, contacts, frames).items():
            xi, joints, v, a, tau, w, f = _inputs(at, model, contacts, "cpu")
            q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
            outputs = flat(op(q, v, a, tau, w, f))
            loss = sum(out.square().sum() for out in outputs)
            grads = torch.autograd.grad(loss, (xi, joints, v, a, tau, w, f), allow_unused=True)
            for out in outputs + [g for g in grads if g is not None]:
                assert out.device.type == "cpu", (name, out.device)
            with fwad.dual_level():
                dual_v = fwad.make_dual(v.detach(), torch.ones_like(v))
                q0 = at.Configuration.from_blocks(model, at.SE3.exp(xi.detach()), joints.detach())
                for out in flat(op(q0, dual_v, a.detach(), tau.detach(), w.detach(), f.detach())):
                    tangent = fwad.unpack_dual(out).tangent
                    assert tangent is None or tangent.device.type == "cpu", name
        assert not torch.cuda.is_initialized(), "CUDA was initialized by a CPU call"
        print("ok")
    ''')
    tests = os.path.dirname(os.path.abspath(__file__))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
    result = subprocess.run([sys.executable, "-c", script, tests], capture_output=True, text=True,
                            env=environment, cwd=tests, timeout=600)
    assert result.returncode == 0 and "ok" in result.stdout, result.stdout + result.stderr


# ---- CUDA: what the profiler records -------------------------------------------------------------

# Runtime calls that block the host or allocate; any memcpy activity other than device-to-device.
_BLOCKING_CALLS = {"cudaMemcpy", "cudaMemcpy2D", "cudaMemcpyToSymbol", "cudaMemcpyFromSymbol",
                   "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize",
                   "cudaStreamQuery", "cudaMalloc", "cudaFree", "cudaMallocHost", "cudaFreeHost",
                   "cudaHostAlloc", "cudaMallocAsync", "cudaFreeAsync"}


def _profiled(function):
    """The blocking calls and host copies `function` makes, counted (the profiler's own, from an empty
    run, subtracted)."""
    from torch.profiler import ProfilerActivity, profile

    def record(body):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            body()
            torch.cuda.synchronize()
        return collections.Counter(
            event.name for event in trace.events()
            if event.name in _BLOCKING_CALLS
            or (event.name.startswith("Memcpy") and not event.name.startswith("Memcpy DtoD")))

    return record(function) - record(lambda: None)


def _check(name, function, failures):
    function()          # warm up: the first call allocates the cached workspaces
    traffic = _profiled(function)
    if traffic:
        failures.append(f"{name}: {dict(traffic)}")


@needs_cuda
def test_the_profiler_sees_host_round_trips():
    """The check itself: a host copy, a synchronization and an allocation are all caught."""
    x = torch.ones(4, device="cuda")
    assert _profiled(lambda: x.cpu())
    assert _profiled(lambda: torch.cuda.current_stream().synchronize())
    assert not _profiled(lambda: x + 1)


@needs_cuda
def test_torch_ops_stay_on_the_device():
    """Every articulus.torch op on CUDA tensors, forward + backward and forward mode: results on the
    device and no host round trip."""
    import torch.autograd.forward_ad as fwad

    import articulus.torch as at
    namespace = {"at": at}
    exec(OPS, namespace)
    flat = namespace["flat"]
    model, contacts, frames = _model()
    device = torch.device("cuda", 0)
    failures = []
    for name, op in namespace["ops"](at, model, contacts, frames).items():
        xi, joints, v, a, tau, w, f = leaves = _inputs(at, model, contacts, device)
        results = []

        def reverse():
            q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
            outputs = flat(op(q, v, a, tau, w, f))
            loss = sum(out.square().sum() for out in outputs)
            grads = torch.autograd.grad(loss, leaves, allow_unused=True)
            results[:] = outputs + [g for g in grads if g is not None]

        def forward():
            with fwad.dual_level():
                dual_v = fwad.make_dual(v.detach(), torch.ones_like(v))
                q = at.Configuration.from_blocks(model, at.SE3.exp(xi.detach()), joints.detach())
                for out in flat(op(q, dual_v, a.detach(), tau.detach(), w.detach(), f.detach())):
                    primal, tangent = fwad.unpack_dual(out)
                    results.extend([primal] + ([tangent] if tangent is not None else []))

        _check(f"{name} (reverse)", reverse, failures)
        _check(f"{name} (forward mode)", forward, failures)
        failures += [f"{name}: a result on {out.device}" for out in results if out.device != device]
    assert not failures, "\n".join(failures)


# ---- articulus.cuda's tensor bindings ------------------------------------------------------------

ROBOTS = 4


def _mimic():
    from test_torch_mimic import mimic_model
    model = mimic_model()
    contacts = arti.ContactSet(model, [("tip", arti.ContactKind.POINT, arti.ReferenceFrame.WORLD)])
    return model, contacts, [model.frame_index("tip"), model.frame_index("branch_tip")]


def _batch_calls(model, contacts, frames):
    """name -> function of a Batch, for every Batch-taking *_cuda binding; a cotangent has the
    shape of its primal (the forward call's output, as (batch, -1))."""
    nv, fd, n = model.nv, contacts.force_dimension, ROBOTS

    def rand(*shape):       # drawn on the device: a host-built tensor would be a copy of its own
        return 2 * torch.rand(*shape, dtype=torch.float64, device="cuda") - 1

    def like(x):
        return rand(*x.reshape(n, -1).shape)

    f6, df6, a_bar, lam = rand(n, 6), rand(n, 6), rand(n, nv), rand(n, fd)
    frame, body = frames[0], model.num_bodies - 1
    lwa = arti.ReferenceFrame.LOCAL_WORLD_ALIGNED
    direct = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)
    calls = {}
    for suffix, settings in (("", None), (" (direct)", direct)):
        calls.update({
            "constrained_aba_cuda" + suffix: lambda b, s=settings: cu.constrained_aba_cuda(b, settings=s),
            "constrained_aba_jvp_cuda" + suffix: lambda b, s=settings: cu.constrained_aba_jvp_cuda(b, settings=s),
            "constrained_aba_derivatives_cuda" + suffix:
                lambda b, s=settings: cu.constrained_aba_derivatives_cuda(b, settings=s),
            "constrained_aba_vjp_cuda" + suffix: lambda b, s=settings: cu.constrained_aba_vjp_cuda(
                b, a_bar, lambda_bar=lam, settings=s),
            "constrained_step_cuda" + suffix: lambda b, s=settings: cu.constrained_step_cuda(b, 0.01, settings=s),
            "constrained_step_jvp_cuda" + suffix:
                lambda b, s=settings: cu.constrained_step_jvp_cuda(b, 0.01, settings=s),
            "constrained_step_vjp_cuda" + suffix: lambda b, s=settings: cu.constrained_step_vjp_cuda(
                b, 0.01, cu.constrained_step_cuda(b, 0.01, settings=s)[1], q_next_bar=a_bar,
                v_next_bar=a_bar, lambda_bar=lam, settings=s),
            "impulse_dynamics_cuda" + suffix: lambda b, s=settings: cu.impulse_dynamics_cuda(b, settings=s),
            "impulse_dynamics_jvp_cuda" + suffix: lambda b, s=settings: cu.impulse_dynamics_jvp_cuda(b, settings=s),
            "impulse_dynamics_derivatives_cuda" + suffix:
                lambda b, s=settings: cu.impulse_dynamics_derivatives_cuda(b, settings=s),
            "impulse_dynamics_vjp_cuda" + suffix: lambda b, s=settings: cu.impulse_dynamics_vjp_cuda(
                b, a_bar, impulse_bar=lam, settings=s),
        })
    simple = ["aba", "aba_derivatives", "aba_jvp", "aba_vjp", "body_jacobian_jvp", "center_of_mass_jacobian",
              "center_of_mass_jacobian_jvp", "center_of_mass_jacobian_time_derivative", "center_of_mass_jvp",
              "centroidal_dynamics_derivatives", "centroidal_map_matvec", "centroidal_map_matvec_jvp",
              "centroidal_map_time_variation", "centroidal_map_time_variation_jvp",
              "centroidal_map_time_variation_matvec", "centroidal_map_time_variation_matvec_jvp",
              "centroidal_momentum", "centroidal_momentum_jvp", "centroidal_momentum_time_variation",
              "centroidal_momentum_time_variation_jvp", "contact_acceleration", "contact_acceleration_jvp",
              "contact_jacobian", "contact_jacobian_transpose_matvec", "contact_jacobian_transpose_matvec_jvp",
              "coriolis_matrix", "coriolis_matrix_jvp", "coriolis_matvec", "coriolis_matvec_jvp",
              "coriolis_matvec_vjp", "coriolis_transpose_matvec", "coriolis_transpose_matvec_jvp",
              "coriolis_transpose_matvec_vjp", "crba", "delassus", "forward_kinematics", "generalized_gravity",
              "generalized_gravity_jvp", "generalized_gravity_vjp", "inverse_mass_matrix", "inverse_mass_matvec",
              "inverse_mass_matvec_vjp", "kinetic_energy", "mass_matvec", "mass_matvec_vjp", "nonlinear_effects",
              "nonlinear_effects_jvp", "nonlinear_effects_vjp", "potential_energy", "rnea", "rnea_derivatives",
              "rnea_jvp", "rnea_vjp"]
    for name in simple:
        function = getattr(cu, name + "_cuda")
        if name == "body_jacobian_jvp":
            calls[name + "_cuda"] = lambda b, g=function: g(b, body)
        else:
            calls[name + "_cuda"] = lambda b, g=function: g(b)
    calls.update({
        "body_jacobian_cuda": lambda b: cu.body_jacobian_cuda(b, body, reference=lwa),
        "body_jacobian_time_derivative_cuda": lambda b: cu.body_jacobian_time_derivative_cuda(b, body, lwa),
        "body_jacobian_vjp_cuda": lambda b: cu.body_jacobian_vjp_cuda(b, body, like(cu.body_jacobian_cuda(b, body))),
        "body_velocity_derivatives_cuda": lambda b: cu.body_velocity_derivatives_cuda(b, body, lwa),
        "frame_jacobian_cuda": lambda b: cu.frame_jacobian_cuda(b, frame, reference=lwa),
        "frame_jacobian_jvp_cuda": lambda b: cu.frame_jacobian_jvp_cuda(b, frame),
        "frame_jacobian_time_derivative_cuda": lambda b: cu.frame_jacobian_time_derivative_cuda(b, frame, lwa),
        "frame_jacobian_vjp_cuda": lambda b: cu.frame_jacobian_vjp_cuda(
            b, frame, like(cu.frame_jacobian_cuda(b, frame))),
        "frame_velocity_derivatives_cuda": lambda b: cu.frame_velocity_derivatives_cuda(b, frame, lwa),
        "frame_kinematics_cuda": lambda b: cu.frame_kinematics_cuda(
            b, frames, velocity=True, acceleration=True, reference=arti.ReferenceFrame.WORLD),
        "frame_kinematics_jvp_cuda": lambda b: cu.frame_kinematics_jvp_cuda(b, frames, velocity=True, acceleration=True),
        "frame_kinematics_vjp_cuda": lambda b: cu.frame_kinematics_vjp_cuda(
            b, frames, *map(like, cu.frame_kinematics_cuda(b, frames, velocity=True, acceleration=True))),
        "forward_velocities_cuda": lambda b: cu.forward_velocities_cuda(b, lwa),
        "forward_accelerations_cuda": lambda b: cu.forward_accelerations_cuda(b, lwa),
        "center_of_mass_cuda": lambda b: cu.center_of_mass_cuda(b, velocity=True, acceleration=True),
        "center_of_mass_vjp_cuda": lambda b: cu.center_of_mass_vjp_cuda(b, like(cu.center_of_mass_cuda(b))),
        "center_of_mass_velocity_vjp_cuda": lambda b: cu.center_of_mass_velocity_vjp_cuda(
            b, *map(like, cu.center_of_mass_cuda(b, velocity=True))),
        "center_of_mass_acceleration_vjp_cuda": lambda b: cu.center_of_mass_acceleration_vjp_cuda(
            b, *map(like, cu.center_of_mass_cuda(b, velocity=True, acceleration=True))),
        "center_of_mass_jacobian_vjp_cuda": lambda b: cu.center_of_mass_jacobian_vjp_cuda(
            b, like(cu.center_of_mass_jacobian_cuda(b))),
        "centroidal_map_cuda": lambda b: cu.centroidal_map_cuda(b, velocity=True),
        "centroidal_map_jvp_cuda": lambda b: cu.centroidal_map_jvp_cuda(b, velocity=True),
        "centroidal_map_vjp_cuda": lambda b: cu.centroidal_map_vjp_cuda(
            b, *map(like, cu.centroidal_map_cuda(b, velocity=True)[:1]), inertia_bar=rand(n, 36), momentum_bar=f6),
        "centroidal_map_matvec_vjp_cuda": lambda b: cu.centroidal_map_matvec_vjp_cuda(b, f6),
        "centroidal_map_time_variation_vjp_cuda": lambda b: cu.centroidal_map_time_variation_vjp_cuda(
            b, like(cu.centroidal_map_time_variation_cuda(b))),
        "centroidal_map_time_variation_matvec_vjp_cuda":
            lambda b: cu.centroidal_map_time_variation_matvec_vjp_cuda(b, f6),
        "centroidal_map_transpose_matvec_cuda": lambda b: cu.centroidal_map_transpose_matvec_cuda(b, f6),
        "centroidal_map_transpose_matvec_jvp_cuda": lambda b: cu.centroidal_map_transpose_matvec_jvp_cuda(b, f6, df6),
        "centroidal_map_transpose_matvec_vjp_cuda": lambda b: cu.centroidal_map_transpose_matvec_vjp_cuda(b, f6),
        "centroidal_map_time_variation_transpose_matvec_cuda":
            lambda b: cu.centroidal_map_time_variation_transpose_matvec_cuda(b, f6),
        "centroidal_map_time_variation_transpose_matvec_jvp_cuda":
            lambda b: cu.centroidal_map_time_variation_transpose_matvec_jvp_cuda(b, f6, df6),
        "centroidal_map_time_variation_transpose_matvec_vjp_cuda":
            lambda b: cu.centroidal_map_time_variation_transpose_matvec_vjp_cuda(b, f6),
        "centroidal_momentum_vjp_cuda": lambda b: cu.centroidal_momentum_vjp_cuda(b, f6),
        "centroidal_momentum_time_variation_vjp_cuda": lambda b: cu.centroidal_momentum_time_variation_vjp_cuda(b, f6),
        "contact_acceleration_vjp_cuda": lambda b: cu.contact_acceleration_vjp_cuda(b, lam),
        "contact_jacobian_transpose_matvec_vjp_cuda": lambda b: cu.contact_jacobian_transpose_matvec_vjp_cuda(b, a_bar),
        "coriolis_matrix_vjp_cuda": lambda b: cu.coriolis_matrix_vjp_cuda(b, like(cu.coriolis_matrix_cuda(b))),
        "kinetic_energy_jvp_cuda": lambda b: cu.kinetic_energy_jvp_cuda(b),
        "kinetic_energy_vjp_cuda": lambda b: cu.kinetic_energy_vjp_cuda(b, like(cu.kinetic_energy_cuda(b))),
        "potential_energy_jvp_cuda": lambda b: cu.potential_energy_jvp_cuda(b),
        "potential_energy_vjp_cuda": lambda b: cu.potential_energy_vjp_cuda(b, like(cu.potential_energy_cuda(b))),
        "mass_matvec_jvp_cuda": lambda b: cu.mass_matvec_jvp_cuda(b),
        "inverse_mass_matvec_jvp_cuda": lambda b: cu.inverse_mass_matvec_jvp_cuda(b),
        "step_cuda": lambda b: cu.step_cuda(b, 0.01),
        "step_jvp_cuda": lambda b: cu.step_jvp_cuda(b, 0.01),
        "step_vjp_cuda": lambda b: cu.step_vjp_cuda(
            b, 0.01, cu.step_cuda(b, 0.01)[1], q_next_bar=a_bar, v_next_bar=a_bar),
        "step_derivatives_cuda": lambda b: cu.step_derivatives_cuda(b, 0.01),
        "constrained_step_derivatives_cuda": lambda b: cu.constrained_step_derivatives_cuda(b, 0.01),
        "frame_velocity_derivatives_cuda": lambda b: cu.frame_velocity_derivatives_cuda(b, frames),
        "frame_acceleration_derivatives_cuda": lambda b: cu.frame_acceleration_derivatives_cuda(b, frames),
        "contact_force_bar_cuda": lambda b: (cu.aba_vjp_cuda(b), b.contact_force_bar_cuda()),
    })
    # integrate, difference, interpolate and their derivatives: configurations of the model.
    q0, q1 = (torch.tensor(np.stack([np.asarray(arti.random_configuration(model, seed=seed + i)) for i in range(n)]),
                           dtype=torch.float64, device="cuda") for seed in (0, n))
    calls.update({
        "integrate_cuda": lambda b: cu.integrate_cuda(b, q0, a_bar, 0.01),
        "integrate_jvp_cuda": lambda b: cu.integrate_jvp_cuda(b, q0, a_bar, 0.01, a_bar, a_bar),
        "integrate_vjp_cuda": lambda b: cu.integrate_vjp_cuda(b, q0, a_bar, 0.01, a_bar),
        "integrate_derivatives_cuda": lambda b: cu.integrate_derivatives_cuda(b, q0, a_bar, 0.01),
        "difference_cuda": lambda b: cu.difference_cuda(b, q0, q1),
        "difference_jvp_cuda": lambda b: cu.difference_jvp_cuda(b, q0, q1, a_bar, a_bar),
        "difference_vjp_cuda": lambda b: cu.difference_vjp_cuda(b, q0, q1, a_bar),
        "difference_derivatives_cuda": lambda b: cu.difference_derivatives_cuda(b, q0, q1),
        "interpolate_cuda": lambda b: cu.interpolate_cuda(b, q0, q1, 0.3),
        "interpolate_jvp_cuda": lambda b: cu.interpolate_jvp_cuda(b, q0, q1, 0.3, a_bar, a_bar, 0.5),
        "interpolate_vjp_cuda": lambda b: cu.interpolate_vjp_cuda(b, q0, q1, 0.3, a_bar),
        "interpolate_derivatives_cuda": lambda b: cu.interpolate_derivatives_cuda(b, q0, q1, 0.3),
        "distance_cuda": lambda b: cu.distance_cuda(b, q0, q1),
        "zero_cuda": lambda b: cu.zero_cuda(b),
        "neutral_cuda": lambda b: cu.neutral_cuda(b),
        "random_configuration_cuda": lambda b: cu.random_configuration_cuda(b, seed=7),
        "is_configuration_valid_cuda": lambda b: cu.is_configuration_valid_cuda(b, q0),
        "joint_torque_regressor_cuda": lambda b: cu.joint_torque_regressor_cuda(
            b, placements=True, gravity=True, armature=True, damping=True),
        "rnea_gravity_jacobian_cuda": lambda b: cu.rnea_gravity_jacobian_cuda(b),
        "rnea_joint_dynamics_jacobian_cuda": lambda b: cu.rnea_joint_dynamics_jacobian_cuda(
            b, friction=False),
    })
    # The per-robot parameter uploads, of the model's own values (all robots, then two of them).
    inertias = [model.inertia(body) for body in range(model.num_bodies)]

    def tiled(values):
        return torch.tensor(np.asarray(values, dtype=np.float64).reshape(1, -1), device="cuda").repeat(n, 1)

    mass, com = tiled([i.mass for i in inertias]), tiled([i.com for i in inertias])
    inertia_com, gravity = tiled([i.inertia_com for i in inertias]), tiled(model.gravity)
    joint = torch.full((n, nv), 0.1, dtype=torch.float64, device="cuda")
    poses = torch.zeros((n, model.num_bodies, 7), dtype=torch.float64, device="cuda")
    poses[:, :, 0] = 1.0
    poses_flat = poses.reshape(n, -1).contiguous()
    trans_flat = poses[:, :, 4:].reshape(n, -1).contiguous()
    two = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    calls.update({
        "upload_inertias_cuda": lambda b: (b.upload_inertias_cuda(mass, com, inertia_com),
                                           b.upload_inertias_cuda(mass[:2], com[:2], inertia_com[:2], robots=two)),
        "upload_placements_cuda": lambda b: (b.upload_placements_cuda(poses_flat),
                                             b.upload_placements_cuda(poses_flat[:2], robots=two)),
        "upload_translations_cuda": lambda b: (b.upload_translations_cuda(trans_flat),
                                               b.upload_translations_cuda(trans_flat[:2], robots=two)),
        "upload_gravity_cuda": lambda b: (b.upload_gravity_cuda(gravity),
                                          b.upload_gravity_cuda(gravity[:2], robots=two)),
        "upload_armature_cuda": lambda b: (b.upload_armature_cuda(joint),
                                           b.upload_armature_cuda(joint[:2], robots=two)),
        "upload_damping_cuda": lambda b: (b.upload_damping_cuda(joint),
                                          b.upload_damping_cuda(joint[:2], robots=two)),
        "upload_friction_cuda": lambda b: (b.upload_friction_cuda(joint, joint),
                                           b.upload_friction_cuda(joint[:2], joint[:2], robots=two)),
    })
    return calls


def _upload(b, model, contacts, n, rng):
    """Every per-call input of a Batch, through the tensor uploads."""
    def rand(*shape):
        return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, device="cuda")

    q = torch.tensor(np.stack([np.asarray(arti.random_configuration(model, seed=i)) for i in range(n)]),
                     dtype=torch.float64, device="cuda")
    nv, fd, wrenches = model.nv, contacts.force_dimension, model.num_bodies * 6
    x = [rand(n, nv) for _ in range(10)] + [rand(n, fd), rand(n, fd), rand(n, wrenches), rand(n, wrenches)]
    return lambda: (
        b.upload_cuda(q=q, v=x[0], a=x[1], tau=x[2]),
        b.upload_tangents_cuda(da=x[3], dtau=x[4], dq=x[5], dv=x[6]),
        b.upload_cotangents_cuda(tau_bar=x[7], a_bar=x[8], y_bar=x[9]),
        b.upload_contact_forces_cuda(x[10], x[11]),
        b.upload_external_forces_cuda(x[12], x[13]))


@needs_cuda
@pytest.mark.parametrize("which", ["legged", "mimic"])
def test_cuda_tensor_bindings_stay_on_the_device(which):
    """Every Batch-taking articulus.cuda.*_cuda binding (and the tensor uploads before it): no host
    round trip, and its results on the device."""
    model, contacts, frames = _model() if which == "legged" else _mimic()
    b = cu.Batch(cu.DeviceModel(model), model, ROBOTS)
    b.upload_contacts(contacts)
    upload = _upload(b, model, contacts, ROBOTS, np.random.default_rng(0))
    calls = _batch_calls(model, contacts, frames)
    failures = []
    for name, call in calls.items():
        results = []
        _check(name, lambda: (upload(), results.append(call(b))), failures)
        tensors = [x for x in results[-1:] for x in (x if isinstance(x, tuple) else (x,))]
        tensors = [y for x in tensors for y in (x if isinstance(x, tuple) else (x,))]
        failures += [f"{name}: a result on {t.device}" for t in tensors
                     if isinstance(t, torch.Tensor) and not t.is_cuda]
    assert not failures, "\n".join(failures)


def test_every_batch_binding_is_checked():
    if cu is None:
        pytest.skip("no CUDA build")
    model, contacts, frames = _model()
    checked = {name.split(" ")[0] for name in _batch_calls(model, contacts, frames)}
    # The private bindings (a leading underscore) are articulus.torch's kept-state pairs, checked by
    # its own tests; multi-tangent JVP group bindings are checked by test_tangent_group.py.
    bindings = {name for name in dir(cu) if name.endswith("_cuda")
                and not name.startswith(("se3_", "so3_", "se2_", "_"))
                and not name.endswith("_jvp_group_cuda")}
    bindings |= {name for name in dir(cu.Batch) if name.endswith("_cuda")}
    # The state uploads run before every call (_upload); every other one is checked by name.
    state = {"upload_cuda", "upload_tangents_cuda", "upload_cotangents_cuda", "upload_contact_forces_cuda",
             "upload_external_forces_cuda"}
    assert bindings - checked - state == set()


# The Lie-group bindings: name -> the widths of their (batch, width) inputs, "V" a group value.
def _manifold_calls():
    calls = {}
    for group, V, D, P, log, Z in (("se3", 7, 6, 3, "log6", 9), ("so3", 4, 3, 3, "log3", 6),
                                   ("se2", 3, 3, 2, "log", 4)):
        table = {"compose": "VV", "compose_jvp": "VDD", "compose_vjp": "VD", "inverse": "V", "inverse_jvp": "VD",
                 "inverse_vjp": "VD", "act": "VP", "act_jvp": "VPDP", "act_vjp": "VPP", log: "VV",
                 log + "_jvp": "VVDD", log + "_vjp": "VVD", "adjoint": "VD", "adjoint_transpose": "VD",
                 "exp": "D", "exp_jvp": "DD", "exp_vjp": "DD", "gram_schmidt": "Z", "gram_schmidt_jvp": "ZZ",
                 "gram_schmidt_vjp": "ZD"}
        calls.update({f"{group}_{op}_cuda": (group, kinds, {"D": D, "P": P, "Z": Z}) for op, kinds in table.items()})
    return calls


def test_every_manifold_binding_is_checked():
    if cu is None:
        pytest.skip("no CUDA build")
    bindings = {name for name in dir(cu) if name.endswith("_cuda") and name.startswith(("se3_", "so3_", "se2_"))}
    assert bindings == set(_manifold_calls())


@needs_cuda
def test_cuda_manifold_bindings_stay_on_the_device():
    rng = np.random.default_rng(2)
    failures = []
    for name, (group, kinds, widths) in _manifold_calls().items():
        def tensor(kind):
            if kind == "V":
                return getattr(cu, f"{group}_exp_cuda")(tensor("D"))
            return torch.tensor(rng.uniform(-0.5, 0.5, (ROBOTS, widths[kind])), dtype=torch.float64, device="cuda")

        args = [tensor(kind) for kind in kinds]
        function = getattr(cu, name)
        _check(name, lambda: function(*args), failures)
    assert not failures, "\n".join(failures)


@needs_cuda
@pytest.mark.parametrize("solver", ["proximal", "direct"])
def test_constrained_ops_capture_in_a_cuda_graph(solver):
    """constrained_aba, impulse_dynamics and constrained_step, forward and backward, as one CUDA graph
    replaying what they compute eagerly (the recursive VJP decides its projected pass on the device)."""
    import articulus.torch as at
    model, contacts, _ = _model()
    xi, joints, v, _, tau, _, _ = _inputs(at, model, contacts, torch.device("cuda", 0))
    kw = {} if solver == "proximal" else {"settings": arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)}

    def fn(xi, joints, v, tau):
        xi, joints, v, tau = (x.detach().requires_grad_(True) for x in (xi, joints, v, tau))
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
        a, lam = at.constrained_aba(model, contacts, q, v, tau, **kw)
        v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, **kw)
        _, v_next, lam_next = at.constrained_step(model, contacts, q, v, tau, 0.01, **kw)
        loss = sum(x.square().sum() for x in (a, lam, v_plus, impulse, v_next, lam_next))
        return torch.autograd.grad(loss, (xi, joints, v, tau))

    graph = at.cuda_graph(fn, xi, joints, v, tau)
    for eager, replayed in zip(fn(xi, joints, v, tau), graph(xi, joints, v, tau)):
        assert torch.equal(eager, replayed)


@needs_cuda
@pytest.mark.parametrize("home,stray", [("cpu", "cuda:0"), ("cuda:0", "cpu")])
def test_mixed_devices_are_refused(home, stray):
    """Every op, with one argument on the other device: a ValueError naming the devices, never a
    silent copy (a call that succeeds must not have used the stray argument)."""
    import articulus.torch as at
    namespace = {"at": at}
    exec(OPS, namespace)
    model, contacts, frames = _model()
    failures = []
    for name, op in namespace["ops"](at, model, contacts, frames).items():
        for moved in range(7):          # xi (the Configuration), joints, v, a, tau, wrenches, forces
            leaves = _inputs(at, model, contacts, torch.device(home))
            inputs = [x.detach().to(stray).requires_grad_() if k == moved else x for k, x in enumerate(leaves)]
            xi, joints, v, a, tau, w, f = inputs
            try:
                q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
                outputs = namespace["flat"](op(q, v, a, tau, w, f))
            except ValueError as error:
                if "one device" not in str(error):
                    failures.append(f"{name}, input {moved}: {error}")
                continue
            loss = sum(out.square().sum() for out in outputs)
            if torch.autograd.grad(loss, inputs[moved], allow_unused=True)[0] is not None:
                failures.append(f"{name}: input {moved} on {stray} was used")
    assert not failures, "\n".join(failures)


@needs_cuda
def test_mixed_device_poses_are_refused():
    import articulus.torch as at
    xi = torch.zeros(2, 6, dtype=torch.float64)
    cpu, cuda = at.SE3.exp(xi), at.SE3.exp(xi.cuda())
    point = torch.zeros(2, 3, dtype=torch.float64, device="cuda")
    for call in (lambda: cpu @ cuda, lambda: cpu.act(point), lambda: cpu.integrate(xi.cuda()),
                 lambda: at.log6(cpu, cuda)):
        with pytest.raises(ValueError, match="one device"):
            call()


@needs_cuda
def test_torch_parameter_uploads_stay_on_the_device():
    """at.upload_* of CUDA tensors into a CUDA workspace, for every robot and for some: no host
    round trip (and so no synchronization) after the first, allocating, upload."""
    import articulus.torch as at
    model, _, _ = _model()
    n, nv = ROBOTS, model.nv
    workspace = at.make_workspace(model, n, device="cuda")
    inertias = [model.inertia(body) for body in range(model.num_bodies)]

    def tiled(values, *shape):
        return torch.tensor(np.asarray(values, dtype=np.float64), device="cuda").expand(n, *shape).clone()

    mass = tiled([i.mass for i in inertias], model.num_bodies)
    com = tiled([i.com for i in inertias], model.num_bodies, 3)
    inertia_com = tiled([i.inertia_com for i in inertias], model.num_bodies, 3, 3)
    gravity, joint = tiled(model.gravity, 3), torch.full((n, nv), 0.1, dtype=torch.float64, device="cuda")
    poses = torch.zeros((n, model.num_bodies, 7), dtype=torch.float64, device="cuda")
    poses[:, :, 0] = 1.0
    trans = torch.zeros((n, model.num_bodies, 3), dtype=torch.float64, device="cuda")
    robots = torch.tensor([1, 3], device="cuda")

    def upload():
        at.upload_inertias(workspace, mass, com, inertia_com)
        at.upload_inertias(workspace, mass[:2], com[:2], inertia_com[:2], robots=robots)
        at.upload_placements(workspace, poses)
        at.upload_placements(workspace, poses[:2], robots=robots)
        at.upload_placements(workspace, trans)
        at.upload_placements(workspace, trans[:2], robots=robots)
        at.upload_gravity(workspace, gravity)
        at.upload_armature(workspace, joint)
        at.upload_damping(workspace, joint[:2], robots=robots)
        at.upload_friction(workspace, joint, joint)

    failures = []
    _check("at.upload_*", upload, failures)
    assert not failures, "\n".join(failures)


@needs_cuda
def test_parameter_uploads_capture_in_a_cuda_graph():
    """Domain randomization inside a graph: each replay uploads that call's parameters on the device."""
    import articulus.torch as at
    from test_parameters import fixed_base_model
    model, n = fixed_base_model(), ROBOTS
    workspace = at.make_workspace(model, n, device="cuda")
    q, v, tau = (torch.randn(n, model.nv, dtype=torch.float64, device="cuda") for _ in range(3))

    def fn(gravity, damping, q, v, tau):
        at.upload_gravity(workspace, gravity)
        at.upload_damping(workspace, damping)
        q = q.detach().requires_grad_(True)
        a = at.aba(model, q, v, tau, workspace=workspace)
        return a, torch.autograd.grad(a.square().sum(), q)[0]

    gravity = torch.tensor([[0.0, 0.0, -9.81]], dtype=torch.float64, device="cuda").repeat(n, 1)
    damping = torch.full((n, model.nv), 0.1, dtype=torch.float64, device="cuda")
    graph = at.cuda_graph(fn, gravity, damping, q, v, tau)
    replayed = [x.clone() for x in graph(0.5 * gravity, 3 * damping, q, v, tau)]
    for got, want in zip(replayed, fn(0.5 * gravity, 3 * damping, q, v, tau)):
        assert torch.equal(got, want)
    assert not torch.equal(replayed[0], fn(gravity, damping, q, v, tau)[0])
