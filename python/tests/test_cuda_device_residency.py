"""Device-residency and parity tests for native GPU energy JVPs and public mass-matvec JVPs."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

ROBOTS = 32


@pytest.fixture(scope="module")
def go2(go2_path):
    return arti.load_urdf(go2_path, free_floating_base=True)


@pytest.mark.parametrize("use_float32,atol", [
    (False, 1e-10),
    (True, 1e-4),
])
def test_energy_and_mass_matvec_jvps_stay_device_resident(go2, use_float32, atol):
    if use_float32:
        model = go2.to_float32()
        dtype = np.float32
        torch_dtype = torch.float32
        dm = cu.DeviceModel32(model)
        batch = cu.Batch32(dm, model, ROBOTS)
    else:
        model = go2
        dtype = np.float64
        torch_dtype = torch.float64
        dm = cu.DeviceModel(model)
        batch = cu.Batch(dm, model, ROBOTS)

    rng = np.random.default_rng(123)
    q_np = np.stack([np.asarray(arti.random_configuration(model, seed=i), dtype=dtype)
                     for i in range(ROBOTS)])
    v_np = rng.uniform(-1, 1, (ROBOTS, model.nv)).astype(dtype)
    x_np = rng.uniform(-1, 1, (ROBOTS, model.nv)).astype(dtype)
    dq_np = rng.uniform(-1, 1, (ROBOTS, model.nv)).astype(dtype)
    dv_np = rng.uniform(-1, 1, (ROBOTS, model.nv)).astype(dtype)
    dx_np = rng.uniform(-1, 1, (ROBOTS, model.nv)).astype(dtype)

    q = torch.tensor(q_np, dtype=torch_dtype, device="cuda")
    v = torch.tensor(v_np, dtype=torch_dtype, device="cuda")
    x = torch.tensor(x_np, dtype=torch_dtype, device="cuda")
    dq = torch.tensor(dq_np, dtype=torch_dtype, device="cuda")
    dv = torch.tensor(dv_np, dtype=torch_dtype, device="cuda")
    dx = torch.tensor(dx_np, dtype=torch_dtype, device="cuda")

    # 1. potential_energy_jvp_cuda (DeviceModel + Batch + host-NumPy wrapper parity)
    V_dm, dV_dm = cu.potential_energy_jvp_cuda(dm, q, dq)
    assert V_dm.is_cuda and dV_dm.is_cuda
    assert V_dm.shape == (ROBOTS, 1) and dV_dm.shape == (ROBOTS, 1)
    assert V_dm.dtype == torch_dtype and dV_dm.dtype == torch_dtype

    batch.upload_cuda(q=q, v=v, a=x, tau=x)
    batch.upload_tangents_cuda(dq=dq, dv=dv, da=dx, dtau=dx)
    V_b, dV_b = cu.potential_energy_jvp_cuda(batch)
    V_host, dV_host = cu.potential_energy_jvp(batch, dq_np)
    V_vjp, q_bar = cu.potential_energy_vjp_cuda(dm, q)
    dV_ref = (q_bar * dq).sum(dim=1, keepdim=True)
    torch.testing.assert_close(V_dm, V_vjp, rtol=atol, atol=atol)
    torch.testing.assert_close(dV_dm, dV_ref, rtol=atol, atol=atol)
    torch.testing.assert_close(V_b, V_dm, rtol=atol, atol=atol)
    torch.testing.assert_close(dV_b, dV_dm, rtol=atol, atol=atol)
    np.testing.assert_allclose(V_host, V_dm.cpu().numpy(), rtol=atol, atol=atol)
    np.testing.assert_allclose(dV_host, dV_dm.cpu().numpy(), rtol=atol, atol=atol)

    # 2. kinetic_energy_jvp_cuda (DeviceModel + Batch + host-NumPy wrapper parity)
    T_dm, dT_dm = cu.kinetic_energy_jvp_cuda(dm, q, v, dq, dv)
    assert T_dm.is_cuda and dT_dm.is_cuda
    assert T_dm.shape == (ROBOTS, 1) and dT_dm.shape == (ROBOTS, 1)
    assert T_dm.dtype == torch_dtype and dT_dm.dtype == torch_dtype

    T_b, dT_b = cu.kinetic_energy_jvp_cuda(batch)
    T_host, dT_host = cu.kinetic_energy_jvp(batch, dq_np, dv_np)
    T_vjp, t_q_bar, t_v_bar = cu.kinetic_energy_vjp_cuda(dm, q, v)
    dT_ref = (t_q_bar * dq + t_v_bar * dv).sum(dim=1, keepdim=True)
    torch.testing.assert_close(T_dm, T_vjp, rtol=atol, atol=atol)
    torch.testing.assert_close(dT_dm, dT_ref, rtol=atol, atol=atol)
    torch.testing.assert_close(T_b, T_dm, rtol=atol, atol=atol)
    torch.testing.assert_close(dT_b, dT_dm, rtol=atol, atol=atol)
    np.testing.assert_allclose(T_host, T_dm.cpu().numpy(), rtol=atol, atol=atol)
    np.testing.assert_allclose(dT_host, dT_dm.cpu().numpy(), rtol=atol, atol=atol)

    # 3. Public mass_matvec_jvp_cuda & inverse_mass_matvec_jvp_cuda
    y_pub, dy_pub = cu.mass_matvec_jvp_cuda(dm, q, x, dq, dx)
    y_priv, dy_priv = cu._mass_matvec_jvp_cuda(batch)
    torch.testing.assert_close(y_pub, y_priv, rtol=atol, atol=atol)
    torch.testing.assert_close(dy_pub, dy_priv, rtol=atol, atol=atol)

    # Re-upload tau=x since _mass_matvec_jvp_cuda writes its output into the batch's tau slot.
    batch.upload_cuda(tau=x)
    z_pub, dz_pub = cu.inverse_mass_matvec_jvp_cuda(dm, q, x, dq, dx)
    z_priv, dz_priv = cu._inverse_mass_matvec_jvp_cuda(batch)
    torch.testing.assert_close(z_pub, z_priv, rtol=atol, atol=atol)
    torch.testing.assert_close(dz_pub, dz_priv, rtol=atol, atol=atol)

    # 4. Verify zero host sync / zero host transfer via CUDA Graph capture!
    v_out = torch.empty((ROBOTS, 1), dtype=torch_dtype, device="cuda")
    dv_out = torch.empty((ROBOTS, 1), dtype=torch_dtype, device="cuda")
    t_out = torch.empty((ROBOTS, 1), dtype=torch_dtype, device="cuda")
    dt_out = torch.empty((ROBOTS, 1), dtype=torch_dtype, device="cuda")

    # Warmup on a side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cu.potential_energy_jvp_cuda(batch, stream=s.cuda_stream, out=(v_out, dv_out))
        cu.kinetic_energy_jvp_cuda(batch, stream=s.cuda_stream, out=(t_out, dt_out))
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        cu.potential_energy_jvp_cuda(batch, stream=s.cuda_stream, out=(v_out, dv_out))
        cu.kinetic_energy_jvp_cuda(batch, stream=s.cuda_stream, out=(t_out, dt_out))
    v_out.zero_()
    dv_out.zero_()
    t_out.zero_()
    dt_out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(v_out, V_dm, rtol=atol, atol=atol)
    torch.testing.assert_close(dv_out, dV_dm, rtol=atol, atol=atol)
    torch.testing.assert_close(t_out, T_dm, rtol=atol, atol=atol)
    torch.testing.assert_close(dt_out, dT_dm, rtol=atol, atol=atol)
