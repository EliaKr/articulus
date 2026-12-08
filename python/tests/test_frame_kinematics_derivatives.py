"""Tests for closed-form single-walk frame_velocity_derivatives and frame_acceleration_derivatives."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import articulus as arti

URDF_DIR = Path(__file__).resolve().parents[2] / "assets" / "urdf"
HAS_CUDA = arti.cuda is not None
REFS = [
    arti.ReferenceFrame.LOCAL,
    arti.ReferenceFrame.LOCAL_WORLD_ALIGNED,
    arti.ReferenceFrame.WORLD,
]


def _load_model(kind: str, dtype):
    if kind == "panda_mimic":
        model = arti.load_urdf(str(URDF_DIR / "panda" / "panda.urdf"), constrain_mimic_joints=True)
        frames = [model.num_frames - 2, model.num_frames - 1]
    elif kind == "go2_floating":
        model = arti.load_urdf(str(URDF_DIR / "go2" / "go2.urdf"), free_floating_base=True)
        frames = [model.frame_index("FL_foot"), model.frame_index("RR_foot")]
    else:
        raise ValueError(kind)
    return (model.to_float32() if dtype is np.float32 else model), frames


@pytest.mark.parametrize("kind", ["panda_mimic", "go2_floating"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("ref", REFS)
def test_frame_velocity_and_acceleration_derivatives(kind, dtype, ref):
    model, frames = _load_model(kind, dtype)
    rng = np.random.default_rng(123)
    q = arti.random_configuration(model, seed=123)
    v = rng.uniform(-0.5, 0.5, model.nv).astype(dtype)
    a = rng.uniform(-0.5, 0.5, model.nv).astype(dtype)
    dq = rng.uniform(-0.3, 0.3, model.nv).astype(dtype)
    dv = rng.uniform(-0.3, 0.3, model.nv).astype(dtype)
    da = rng.uniform(-0.3, 0.3, model.nv).astype(dtype)
    tol = 1e-11 if dtype is np.float64 else 1e-4

    # Ground-truth directional derivatives via frame_kinematics_jvp
    _, dvel_jvp, dacc_jvp = arti.frame_kinematics_jvp(
        model, q, frames, dq, v=v, dv=dv, a=a, da=da, reference=ref
    )

    # Scalar multi-frame
    dv_dq, dv_dv = arti.frame_velocity_derivatives(model, q, v, frames, ref)
    da_dq, da_dv, da_da = arti.frame_acceleration_derivatives(model, q, v, a, frames, ref)
    for i in range(len(frames)):
        np.testing.assert_allclose(dv_dq[i] @ dq + dv_dv[i] @ dv, dvel_jvp[i], atol=tol, rtol=tol)
        np.testing.assert_allclose(
            da_dq[i] @ dq + da_dv[i] @ dv + da_da[i] @ da, dacc_jvp[i], atol=tol, rtol=tol
        )

    # Scalar single-frame matches slice [0]
    dv_dq0, dv_dv0 = arti.frame_velocity_derivatives(model, q, v, frames[0], ref)
    da_dq0, da_dv0, da_da0 = arti.frame_acceleration_derivatives(model, q, v, a, frames[0], ref)
    np.testing.assert_allclose(dv_dq0, dv_dq[0], atol=tol, rtol=tol)
    np.testing.assert_allclose(dv_dv0, dv_dv[0], atol=tol, rtol=tol)
    np.testing.assert_allclose(da_dq0, da_dq[0], atol=tol, rtol=tol)
    np.testing.assert_allclose(da_dv0, da_dv[0], atol=tol, rtol=tol)
    np.testing.assert_allclose(da_da0, da_da[0], atol=tol, rtol=tol)

    # SIMD parity (multi-frame + single-frame)
    ws = (
        arti.batch.BatchWorkspace(model, 2)
        if dtype is np.float64
        else arti.batch.BatchWorkspace32(model, 2)
    )
    Q, V, A = np.stack([q, q]), np.stack([v, v]), np.stack([a, a])
    for s_arr, b_arr in zip(
        (dv_dq, dv_dv), arti.batch.frame_velocity_derivatives(ws, Q, V, frames, ref)
    ):
        np.testing.assert_allclose(b_arr[0], s_arr, atol=tol, rtol=tol)
    for s_arr, b_arr in zip(
        (da_dq, da_dv, da_da),
        arti.batch.frame_acceleration_derivatives(ws, Q, V, A, frames, ref),
    ):
        np.testing.assert_allclose(b_arr[0], s_arr, atol=tol, rtol=tol)

    # CUDA parity (host NumPy + _cuda tensors)
    if HAS_CUDA:
        torch = pytest.importorskip("torch")
        if torch.cuda.is_available():
            dm = (
                arti.cuda.DeviceModel(model)
                if dtype is np.float64
                else arti.cuda.DeviceModel32(model)
            )
            batch = (
                arti.cuda.Batch(dm, model, 2)
                if dtype is np.float64
                else arti.cuda.Batch32(dm, model, 2)
            )
            batch.upload(q=Q, v=V, a=A)
            for s_arr, c_arr in zip(
                (dv_dq, dv_dv), arti.cuda.frame_velocity_derivatives(batch, frames, ref)
            ):
                np.testing.assert_allclose(c_arr[0], s_arr, atol=tol, rtol=tol)
            for s_arr, c_arr in zip(
                (da_dq, da_dv, da_da),
                arti.cuda.frame_acceleration_derivatives(batch, frames, ref),
            ):
                np.testing.assert_allclose(c_arr[0], s_arr, atol=tol, rtol=tol)

            # Tensor-native _cuda
            fcount, nv = len(frames), model.nv
            tv = arti.cuda.frame_velocity_derivatives_cuda(batch, frames, reference=ref)
            ta = arti.cuda.frame_acceleration_derivatives_cuda(batch, frames, reference=ref)
            for idx, s_arr in enumerate((dv_dq, dv_dv)):
                arr = tv[idx][0].cpu().numpy().reshape(fcount, nv, 6).transpose(0, 2, 1)
                np.testing.assert_allclose(arr, s_arr, atol=tol, rtol=tol)
            for idx, s_arr in enumerate((da_dq, da_dv, da_da)):
                arr = ta[idx][0].cpu().numpy().reshape(fcount, nv, 6).transpose(0, 2, 1)
                np.testing.assert_allclose(arr, s_arr, atol=tol, rtol=tol)
