"""Device residency of articulus.torch: CPU inputs stay on the CPU (outputs, gradients and tangents,
without ever initializing CUDA), and CUDA inputs stay on CUDA (outputs and gradients on the device,
and no host synchronization on the way, which `torch.cuda.set_sync_debug_mode("error")` turns
into an error)."""
import os
import subprocess
import sys
import textwrap

import pytest

import articulus as arti

torch = pytest.importorskip("torch")

# The ops, each a function of (at, model, contacts, q, v, a, tau, wrenches, forces) returning a
# tensor or a tuple of tensors (Configurations by their blocks). Shared with the CPU subprocess.
OPS = textwrap.dedent('''
    import articulus as arti

    def blocks(x):
        return tuple(x.blocks()) if isinstance(x, at.Configuration) else (x,)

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
        settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)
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
                model, contacts, q, v, tau, settings=settings, external_forces=w),
            "step": lambda q, v, a, tau, w, f: at.step(model, q, v, tau, 0.01, external_forces=w),
            "constrained_step": lambda q, v, a, tau, w, f: at.constrained_step(
                model, contacts, q, v, tau, 0.01, settings=settings, external_forces=w),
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


@pytest.mark.skipif(arti.cuda is None or not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_inputs_stay_on_the_device():
    import articulus.torch as at
    namespace = {"at": at}
    exec(OPS, namespace)
    model, contacts, frames = _model()
    device = torch.device("cuda", 0)
    failures = []
    for name, op in namespace["ops"](at, model, contacts, frames).items():
        xi, joints, v, a, tau, w, f = _inputs(at, model, contacts, device)
        # Warm up (first calls allocate the cached workspaces), then check a second call.
        for attempt in range(2):
            torch.cuda.synchronize()
            if attempt == 1:
                torch.cuda.set_sync_debug_mode("error")
            try:
                q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
                outputs = namespace["flat"](op(q, v, a, tau, w, f))
                loss = sum(out.square().sum() for out in outputs)
                grads = torch.autograd.grad(loss, (xi, joints, v, a, tau, w, f), allow_unused=True)
            except RuntimeError as error:
                failures.append(f"{name}: {error}")
                break
            finally:
                torch.cuda.set_sync_debug_mode("default")
            for out in outputs + [g for g in grads if g is not None]:
                if out.device != device:
                    failures.append(f"{name}: a result on {out.device}")
    assert not failures, "\n".join(failures)
