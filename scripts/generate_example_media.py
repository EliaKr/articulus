#!/usr/bin/env python3
"""Generate publication-quality light/dark SVG plots and 3-D viewer MP4 videos for all 11 examples.

Usage:
    PYTHONPATH=build-ninja/python python3 scripts/generate_example_media.py --plots
    PYTHONPATH=build-ninja/python python3 scripts/generate_example_media.py --videos
    PYTHONPATH=build-ninja/python python3 scripts/generate_example_media.py --all
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-articulus")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "examples"
sys.path.insert(0, str(ROOT / "examples" / "python"))

import articulus as arti
import common as py_common

THEMES = {
    "light": {
        "bg": "none",
        "fg": "#1e293b",
        "muted": "#64748b",
        "grid": "#cbd5e1",
        "spine": "#94a3b8",
        "c1": "#2563eb",
        "c2": "#dc2626",
        "c3": "#059669",
        "c4": "#d97706",
        "c5": "#7c3aed",
    },
    "dark": {
        "bg": "none",
        "fg": "#e2e8f0",
        "muted": "#94a3b8",
        "grid": "#334155",
        "spine": "#475569",
        "c1": "#60a5fa",
        "c2": "#f87171",
        "c3": "#34d399",
        "c4": "#fbbf24",
        "c5": "#a78bfa",
    },
}


def save_themed(name: str, draw_fn):
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, th in THEMES.items():
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": th["spine"],
            "axes.labelcolor": th["fg"],
            "xtick.color": th["fg"],
            "ytick.color": th["fg"],
            "text.color": th["fg"],
            "axes.grid": True,
            "grid.color": th["grid"],
            "grid.alpha": 0.5,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        })
        fig = draw_fn(th)
        for ax in fig.axes:
            ax.set_facecolor("none")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.patch.set_alpha(0.0)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", transparent=True, bbox_inches="tight")
        plt.close(fig)
    print(f"  [plot] {name}-{{light,dark}}.svg")


# ---------------------------------------------------------------------------
# 3-D geometry helpers (matching articulus_rss_paper viewer visuals)
# ---------------------------------------------------------------------------
def make_pose(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return np.ascontiguousarray(T)


def rotation_align_z(direction: np.ndarray) -> np.ndarray:
    d = np.asarray(direction, dtype=np.float64)
    n = np.linalg.norm(d)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    d = d / n
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return np.column_stack([x, y, d])


def compute_arrow(origin: np.ndarray, vec: np.ndarray, head_frac: float = 0.24, max_head_len: float = 0.05):
    L = float(np.linalg.norm(vec))
    if L < 1e-4:
        p_hide = origin + np.array([0.0, 0.0, -10.0])
        return make_pose(np.eye(3), p_hide), 1e-4, make_pose(np.eye(3), p_hide), 1e-4
    d = vec / L
    head_len = min(head_frac * L, max_head_len, 0.48 * L)
    shaft_len = max(L - head_len, 1e-4)
    R = rotation_align_z(d)
    return (
        make_pose(R, origin + d * (0.5 * shaft_len)),
        shaft_len,
        make_pose(R, origin + d * (shaft_len + 0.5 * head_len)),
        head_len,
    )


def add_arrow_objects(objects: list, name_prefix: str, r_shaft: float, r_head: float, color: list[float]):
    rgba = np.array(color, dtype=np.float64)
    p0 = make_pose(np.eye(3), np.array([0.0, 0.0, -10.0]))
    idx_s = len(objects)
    objects.append(arti.viz.SceneObject(f"{name_prefix}_shaft", kind="cylinder", radius=r_shaft, length=1.0, pose=p0, color=rgba))
    idx_h = len(objects)
    objects.append(arti.viz.SceneObject(f"{name_prefix}_head", kind="cone", radius=r_head, length=1.0, pose=p0, color=rgba))
    return idx_s, idx_h


def add_friction_cone(objects: list, name: str, apex: np.ndarray, mu: float, height: float, color: list[float]):
    R_flip = np.diag([1.0, -1.0, -1.0])
    center = np.array([apex[0], apex[1], apex[2] + 0.5 * height], dtype=np.float64)
    idx = len(objects)
    objects.append(arti.viz.SceneObject(name, kind="cone", radius=mu * height, length=height, pose=make_pose(R_flip, center), color=np.array(color, dtype=np.float64)))
    return idx


# ---------------------------------------------------------------------------
# Plots (03, 04 with CUDA, 06 updated)
# ---------------------------------------------------------------------------
def plot_03_contact():
    robot = py_common.load_robot("go2", True)
    model = robot.model
    nv = model.nv
    weight = float(arti.total_mass(model) * (-model.gravity[2]))
    q = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    for leg in ("FL", "FR", "RL", "RR"):
        q[py_common.coordinate_of(model, f"{leg}_thigh")] = 0.75
        q[py_common.coordinate_of(model, f"{leg}_calf")] = -1.50
    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    foot_ids = [model.frame_index(f) for f in feet]
    _, frames = arti.forward_frame_kinematics(model, q)
    q[6] = -float(frames[foot_ids[0]][2, 3])
    _, frames = arti.forward_frame_kinematics(model, q)
    foot_init = [frames[fid][:3, 3].copy() for fid in foot_ids]
    q_stand = q.copy()
    z0 = np.zeros(nv)
    g0 = np.asarray(arti.rnea(model, q_stand, z0, z0))
    Jc = np.vstack([np.asarray(arti.frame_jacobian(model, q_stand, fid, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED))[3:6, :] for fid in foot_ids])
    lam0, *_ = np.linalg.lstsq(Jc[:, :6].T, g0[:6], rcond=None)
    tau_eq = g0[6:] - Jc[:, 6:].T @ lam0
    contacts = arti.ContactSet(model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet])
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    v = np.zeros(nv)
    base_body = model.body_index("base")
    dt = 0.002
    ts, fz_sum, max_ratio, drift_mm = [], [], [], []
    for step in range(1000):
        t = step * dt
        q_ref = q_stand.copy()
        if t > 0.5:
            c = 0.08 * (1.0 - np.cos(2.0 * np.pi * 0.4 * (t - 0.5)))
            for leg in ("FL", "FR", "RL", "RR"):
                q_ref[py_common.coordinate_of(model, f"{leg}_thigh")] += c
                q_ref[py_common.coordinate_of(model, f"{leg}_calf")] -= 2.0 * c
        tau = np.zeros(nv)
        tau[6:] = tau_eq + 24.0 * (q_ref[7:] - q[7:]) - 2.2 * v[6:]
        f_ext = None
        if 0.9 <= t <= 1.2:
            w = float(np.sin(np.pi * (t - 0.9) / 0.3))
            f_ext = np.zeros((model.num_bodies, 6))
            f_ext[base_body, 3] = 28.0 * w
            f_ext[base_body, 4] = -18.0 * w
        q, v, lam, _ = arti.constrained_step(model, contacts, q, v, tau, dt, settings=settings, external_forces=f_ext)
        if step % 4 == 0:
            _, fr = arti.forward_frame_kinematics(model, q)
            d = max(float(np.linalg.norm(fr[fid][:3, 3] - p0)) for fid, p0 in zip(foot_ids, foot_init))
            f4 = lam.reshape(4, 3)
            ratio = float(np.max(np.linalg.norm(f4[:, :2], axis=1) / np.maximum(f4[:, 2], 1.0)))
            ts.append(t)
            fz_sum.append(float(f4[:, 2].sum()))
            max_ratio.append(ratio)
            drift_mm.append(d * 1e3)

    def draw(th):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))
        ax1.plot(ts, fz_sum, lw=1.8, color=th["c1"], label="$\\sum_i \\lambda_{i,z}$")
        ax1.axhline(weight, color=th["c2"], ls="--", lw=1.3, label=f"Robot weight ({weight:.1f} N)")
        ax1.axvspan(0.9, 1.2, color=th["c4"], alpha=0.18, label="Lateral push")
        ax1.set_xlabel("Time [s]"); ax1.set_ylabel("Vertical GRF [N]")
        ax1.set_title("Total vertical ground reaction force")
        ax1.legend(frameon=False, fontsize=8.5)

        ax2.plot(ts, max_ratio, lw=1.8, color=th["c3"], label="$\\max_i \\|\\mathbf{f}_{t,i}\\| / f_{n,i}$")
        ax2.axhline(0.4, color=th["c2"], ls="--", lw=1.3, label="Friction limit ($\\mu = 0.4$)")
        ax2.axvspan(0.9, 1.2, color=th["c4"], alpha=0.18)
        ax2.set_xlabel("Time [s]"); ax2.set_ylabel("Friction ratio $\\|f_t\\|/f_n$")
        ax2.set_title("Contact forces stay inside friction cone")
        ax2.legend(frameon=False, fontsize=8.5)
        return fig

    save_themed("03_contact_forces", draw)


def plot_04_zero_copy():
    import articulus.batch as batch
    model = py_common.load_robot("go2", True).model
    N, nq, nv = 1024, model.nq, model.nv
    ws = batch.BatchWorkspace(model, N, threads=0)
    q0, v0, _ = py_common.random_states(model, N)
    dt, kd, steps = 1e-3, 2.0, 30

    def run_conv():
        x = np.concatenate([q0, v0], axis=1)
        q, v = x[:, :nq], x[:, nq:]
        for _ in range(steps):
            a = batch.aba(ws, q, v, -kd * v); v += dt * a; q[:] = batch.integrate(ws, q, v, dt)

    def run_inplace():
        q, v = q0.copy(), v0.copy()
        for _ in range(steps):
            a = batch.aba(ws, q, v, -kd * v); v += dt * a; q = batch.integrate(ws, q, v, dt)

    def run_fused():
        q, v = q0.copy(), v0.copy()
        for _ in range(steps):
            q, v = batch.step(ws, q, v, -kd * v, dt)

    py_us = [1e6 * py_common.seconds_per_call(4, fn) / steps for fn in (run_conv, run_inplace, run_fused)]

    cpp_us = None
    cpp_bin = ROOT / "build-ninja" / "articulus_example_04_zero_copy_batched_rollouts"
    if cpp_bin.exists():
        out = subprocess.check_output([str(cpp_bin), "--robot", "go2", "--robots", "1024", "--steps", "30", "--repetitions", "4"], text=True)
        vals = [float(l.split(" us")[0].split()[-1]) for l in out.splitlines() if " us  (" in l]
        if len(vals) == 4:
            cpp_us = vals

    cuda_us = None
    cuda_bin = ROOT / "build-ninja" / "articulus_example_04_zero_copy_batched_rollouts_cuda"
    if cuda_bin.exists():
        try:
            out = subprocess.check_output([str(cuda_bin), "--robot", "go2", "--robots", "4096", "--steps", "30", "--repetitions", "4"], text=True)
            vals = [float(l.split(" us")[0].split()[-1]) for l in out.splitlines() if " us  (" in l]
            if len(vals) == 3:
                cuda_us = vals
        except subprocess.CalledProcessError:
            pass

    def draw(th):
        panels = [("Python SIMD (1024 Go2)", ["Slices\n(copied)", "Contiguous\n(in-place)", "Fused\n(batch.step)"], py_us, [th["c2"], th["c4"], th["c3"]])]
        if cpp_us:
            panels.append(("C++ SIMD (1024 Go2)", ["upload/\ndownload", "Batch\nresident", "BatchView\n(borrowed)", "Workspace\nfused step"], cpp_us, [th["c2"], th["c4"], th["c1"], th["c3"]]))
        if cuda_us:
            panels.append(("C++ CUDA (4096 Go2)", ["Host\nround-trips", "Batch\ndevice", "Bound\nzero-copy"], cuda_us, [th["c2"], th["c1"], th["c3"]]))
        fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 3.3))
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, labels, vals, cols) in zip(axes, panels):
            bars = ax.bar(labels, vals, color=cols, width=0.55)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f} µs", ha="center", va="bottom", fontsize=8.5)
            ax.set_title(title, fontsize=10)
            ax.set_ylim(0, max(vals) * 1.22)
        axes[0].set_ylabel("Latency per step [µs]")
        return fig

    save_themed("04_zero_copy_bench", draw)


def plot_06_jvp_lm():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "examples" / "python" / "06_jvp_gauss_newton_contacts.py"), "--batch", "8", "--steps", "30", "--iters", "8"],
        text=True,
    )
    iters, costs, slips = [], [], []
    for line in out.splitlines():
        if line.startswith("iter "):
            parts = line.replace(",", "").replace("%", "").split()
            iters.append(int(parts[1].rstrip(":")))
            costs.append(float(parts[4]))
            slips.append(float(parts[7]) if "peak_slip" in line else (slips[-1] if slips else 0.0))

    def draw(th):
        fig, ax = plt.subplots(figsize=(6.8, 3.2))
        ax.plot(iters, costs, marker="o", lw=2.0, color=th["c1"])
        ax.set_xlabel("Levenberg–Marquardt iteration")
        ax.set_ylabel("Balance objective")
        ax.set_title("JVP Gauss–Newton convergence (Go2, 4 point contacts)")
        return fig

    save_themed("06_jvp_lm", draw)


# ---------------------------------------------------------------------------
# Fast, camera-controlled 3-D Viewer Video Recorder (Playwright + ffmpeg)
# ---------------------------------------------------------------------------
def record_viewer_video(
    out_mp4: Path,
    viewer,
    frames_fn,
    cam_pos: list[float],
    cam_target: list[float],
    cam_fov: float = 38.0,
    fps: int = 24,
    width: int = 840,
    height: int = 520,
    setup_js: str | None = None,
    setup_arg: dict | None = None,
):
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="arti_vid_"))
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
            )
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            page.goto(viewer.url, wait_until="domcontentloaded")
            t0 = time.monotonic()
            while viewer.connected_clients == 0 and time.monotonic() - t0 < 15.0:
                time.sleep(0.05)
            viewer.wait_until_loaded(40.0)
            time.sleep(0.35)

            page.evaluate(
                """({camPos, camTarget, camFov}) => {
                    for (const id of ["status", "badge", "loading"]) {
                        const el = document.getElementById(id);
                        if (el) el.style.display = "none";
                    }
                    const v = window.__articulusViewer;
                    const T = v.THREE;
                    v.scene.traverse((obj) => { if (obj.type === "AxesHelper") obj.visible = false; });
                    v.scene.background = new T.Color(0x161920);
                    v.ground.material.color.setHex(0x1e232d);
                    v.camera.fov = camFov;
                    v.camera.aspect = window.innerWidth / window.innerHeight;
                    v.camera.position.set(camPos[0], camPos[1], camPos[2]);
                    v.camera.updateProjectionMatrix();
                    v.controls.target.set(camTarget[0], camTarget[1], camTarget[2]);
                    v.controls.update();
                    v.renderer.setAnimationLoop(null);
                    v.renderer.render(v.scene, v.camera);
                }""",
                {"camPos": cam_pos, "camTarget": cam_target, "camFov": cam_fov},
            )
            if setup_js:
                page.evaluate(setup_js, setup_arg or {})

            idx = 0
            for item in frames_fn():
                if isinstance(item, tuple):
                    update_cb, scales, colors = item
                else:
                    update_cb, scales, colors = item, None, None
                update_cb()
                page.evaluate(
                    """({scales, colors}) => new Promise(resolve => {
                        setTimeout(() => {
                            const v = window.__articulusViewer;
                            if (scales || colors) {
                                const map = {};
                                v.scene.traverse((o) => { if (o.name) map[o.name] = o; });
                                if (scales) {
                                    for (const [k, len] of Object.entries(scales)) {
                                        if (map[k]) map[k].scale.set(1, 1, len);
                                    }
                                }
                                if (colors) {
                                    for (const [k, hex] of Object.entries(colors)) {
                                        if (map[k]) {
                                            map[k].traverse((c) => {
                                                if (c.isMesh && c.material && c.material.color) c.material.color.setHex(hex);
                                            });
                                        }
                                    }
                                }
                            }
                            v.renderer.render(v.scene, v.camera);
                            resolve();
                        }, 8);
                    })""",
                    {"scales": scales, "colors": colors},
                )
                page.screenshot(path=str(tmpdir / f"frame_{idx:04d}.png"))
                idx += 1
            browser.close()

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", str(tmpdir / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "23", "-preset", "medium", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
        print(f"  [video] {out_mp4.name} ({idx} frames, {out_mp4.stat().st_size / 1024:.0f} KiB)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def record_all_videos():
    if arti.viz is None:
        print("articulus.viz not built; skipping videos")
        return

    port = 18865
    LWA = arti.ReferenceFrame.LOCAL_WORLD_ALIGNED
    R_flip = np.diag([1.0, -1.0, -1.0])

    # ------------------------------------------------------------------
    # 01. Panda IK reaching 4 SE(3) targets with target sphere
    # ------------------------------------------------------------------
    panda = py_common.load_robot("panda", False)
    pm = panda.model
    ee = pm.frame_index("panda_ee")
    ws, scratch = arti.Workspace(pm), arti.Workspace(pm)
    q_start = arti.neutral(pm)
    lower, upper = pm.lower_q_limits, pm.upper_q_limits
    ik_frames = []
    for tidx in range(4):
        q_goal = arti.interpolate(pm, q_start, arti.random_configuration(pm, seed=3000 + tidx), 0.72)
        goal = arti.forward_frame_kinematics(pm, q_goal, workspace=scratch)[1][ee]
        q = q_start.copy()
        for _ in range(16):
            ik_frames.append((q.copy(), goal[:3, 3].copy()))
            pose = arti.forward_frame_kinematics(pm, q, workspace=ws)[1][ee]
            e = np.concatenate([py_common.rotation_log(goal[:3, :3] @ pose[:3, :3].T), goal[:3, 3] - pose[:3, 3]])
            if float(np.linalg.norm(e)) < 1e-6:
                break
            J = arti.frame_jacobian(pm, ee, LWA, workspace=ws)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
            m = np.abs(dq).max()
            if m > 0.35:
                dq *= 0.35 / m
            q = np.clip(arti.integrate(pm, q, dq, 1.0), lower, upper)
        for _ in range(6):
            ik_frames.append((q.copy(), goal[:3, 3].copy()))
    tgt01 = arti.viz.SceneObject("target", kind="sphere", radius=0.035, pose=make_pose(np.eye(3), ik_frames[0][1]), color=np.array([0.15, 0.92, 0.50, 0.9]))
    v01 = arti.viz.Viewer([arti.viz.ModelInstance(pm, panda.urdf_path, name="panda")], objects=[tgt01], port=port); port += 1
    def gen01():
        for q, p_t in ik_frames:
            yield lambda q=q, p_t=p_t: v01.apply(arti.viz.Update().model(0, q).object_pose(0, make_pose(np.eye(3), p_t)))
    record_viewer_video(OUT / "01_ik.mp4", v01, gen01, cam_pos=[1.35, -1.35, 0.95], cam_target=[0.12, 0.0, 0.45], cam_fov=38, fps=16)

    # ------------------------------------------------------------------
    # 02. Panda inverse-dynamics sinusoidal tracking + payload sphere
    # ------------------------------------------------------------------
    nv = pm.nv; dt = 1e-3; kp, kd = 400.0, 40.0
    effort = np.asarray(pm.effort_limits); carrier = pm.num_bodies - 3
    amp = np.where(np.arange(nv) < 7, 0.35, 0.0); phase = 0.5 * np.arange(nv)
    q, v = q_start.copy(), np.zeros(nv)
    q[0] += 0.1; q[3] -= 0.1
    c_ws, p_ws, fk_ws = arti.Workspace(pm), arti.Workspace(pm), arti.Workspace(pm)
    id_frames = []
    for s in range(3000):
        t = s * dt
        qr = q_start + amp * np.sin(2.0 * t + phase)
        vr = amp * 2.0 * np.cos(2.0 * t + phase)
        ar = -amp * 4.0 * np.sin(2.0 * t + phase)
        tau = np.clip(arti.rnea(pm, q, v, ar + kp * (qr - q) + kd * (vr - v), workspace=c_ws), -effort, effort)
        pose = arti.forward_kinematics(pm, q, workspace=fk_ws)[carrier]
        load = np.zeros((pm.num_bodies, 6)); load[carrier, 3:] = pose[:3, :3].T @ (pm.gravity * 1.0)
        q, v = py_common.step_dynamics(pm, p_ws, q, v, tau, dt, load)
        if s % 40 == 0:
            p_ee = arti.forward_frame_kinematics(pm, q, workspace=fk_ws)[1][ee][:3, 3].copy()
            id_frames.append((q.copy(), p_ee))
    pay02 = arti.viz.SceneObject("payload", kind="sphere", radius=0.045, pose=make_pose(np.eye(3), id_frames[0][1]), color=np.array([0.95, 0.30, 0.20, 0.95]))
    v02 = arti.viz.Viewer([arti.viz.ModelInstance(pm, panda.urdf_path, name="panda")], objects=[pay02], port=port); port += 1
    def gen02():
        for q, p_e in id_frames:
            yield lambda q=q, p_e=p_e: v02.apply(arti.viz.Update().model(0, q).object_pose(0, make_pose(np.eye(3), p_e)))
    record_viewer_video(OUT / "02_id_control.mp4", v02, gen02, cam_pos=[1.40, -1.40, 0.95], cam_target=[0.05, 0.0, 0.45], cam_fov=38, fps=24)

    # ------------------------------------------------------------------
    # 03. Go2 standing, crouching & push rejection WITH friction cones & force arrows
    # ------------------------------------------------------------------
    go2 = py_common.load_robot("go2", True)
    gm = go2.model; gnv = gm.nv
    gq = np.asarray(arti.neutral(gm), dtype=np.float64).copy()
    for leg in ("FL", "FR", "RL", "RR"):
        gq[py_common.coordinate_of(gm, f"{leg}_thigh")] = 0.75
        gq[py_common.coordinate_of(gm, f"{leg}_calf")] = -1.50
    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    fids = [gm.frame_index(f) for f in feet]
    gq[6] = -float(arti.forward_frame_kinematics(gm, gq)[1][fids[0]][2, 3])
    gq_stand = gq.copy()
    z03 = np.zeros(gnv)
    g03 = np.asarray(arti.rnea(gm, gq_stand, z03, z03))
    Jc03 = np.vstack([np.asarray(arti.frame_jacobian(gm, gq_stand, fid, LWA))[3:6, :] for fid in fids])
    lam03, *_ = np.linalg.lstsq(Jc03[:, :6].T, g03[:6], rcond=None)
    tau_eq03 = g03[6:] - Jc03[:, 6:].T @ lam03
    cset = arti.ContactSet(gm, [(f, arti.ContactKind.POINT, LWA) for f in feet])
    cset_s = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    gv = np.zeros(gnv); bbody = gm.body_index("base")
    mu03 = 0.4
    cone_h03 = 0.22
    f_vis03 = cone_h03 / (float(arti.total_mass(gm) * 9.81) / 4.0)
    go2_frames = []
    for step in range(1000):
        t = step * 0.002
        q_ref = gq_stand.copy()
        if t > 0.5:
            c = 0.08 * (1.0 - np.cos(2.0 * np.pi * 0.4 * (t - 0.5)))
            for leg in ("FL", "FR", "RL", "RR"):
                q_ref[py_common.coordinate_of(gm, f"{leg}_thigh")] += c
                q_ref[py_common.coordinate_of(gm, f"{leg}_calf")] -= 2.0 * c
        tau = np.zeros(gnv); tau[6:] = tau_eq03 + 24.0 * (q_ref[7:] - gq[7:]) - 2.2 * gv[6:]
        f_ext = None
        push_vec = np.zeros(3)
        if 0.9 <= t <= 1.2:
            w = float(np.sin(np.pi * (t - 0.9) / 0.3))
            f_ext = np.zeros((gm.num_bodies, 6)); f_ext[bbody, 3] = 28.0 * w; f_ext[bbody, 4] = -18.0 * w
            push_vec = np.array([28.0 * w, -18.0 * w, 0.0])
        gq, gv, lam, _ = arti.constrained_step(gm, cset, gq, gv, tau, 0.002, settings=cset_s, external_forces=f_ext)
        if step % 15 == 0:
            _, fr = arti.forward_frame_kinematics(gm, gq)
            fpos = [fr[fid][:3, 3].copy() for fid in fids]
            go2_frames.append((gq.copy(), fpos, lam.reshape(4, 3).copy(), push_vec.copy()))
    objs03 = []
    cone_idx03, arr_idx03 = [], []
    for i in range(4):
        cone_idx03.append(add_friction_cone(objs03, f"cone_{i}", go2_frames[0][1][i], mu03, cone_h03, [0.25, 0.65, 1.0, 0.28]))
        arr_idx03.append(add_arrow_objects(objs03, f"arr_{i}", 0.008, 0.018, [0.15, 0.92, 0.50, 0.95]))
    push_idx03 = add_arrow_objects(objs03, "push_arr", 0.012, 0.026, [1.0, 0.45, 0.10, 0.98])
    v03 = arti.viz.Viewer([arti.viz.ModelInstance(gm, go2.urdf_path, name="go2")], objects=objs03, port=port); port += 1
    def gen03():
        for q, fpos, f4, push_v in go2_frames:
            upd = arti.viz.Update().model(0, q)
            scales, colors = {}, {}
            for i in range(4):
                p = np.array([fpos[i][0], fpos[i][1], 0.0])
                upd.object_pose(cone_idx03[i], make_pose(R_flip, p + np.array([0.0, 0.0, 0.5 * cone_h03])))
                vec = f4[i] * f_vis03
                n = np.linalg.norm(vec)
                if n > 1.35 * cone_h03:
                    vec = vec * (1.35 * cone_h03 / n)
                sp, sl, hp, hl = compute_arrow(p, vec, 0.24, 0.04)
                upd.object_pose(arr_idx03[i][0], sp); upd.object_pose(arr_idx03[i][1], hp)
                scales[f"arr_{i}_shaft"] = sl; scales[f"arr_{i}_head"] = hl
                slip = np.linalg.norm(f4[i, :2]) > mu03 * max(f4[i, 2], 0.0)
                hex_c = 0xff453a if slip else 0x22e58b
                colors[f"arr_{i}_shaft"] = hex_c; colors[f"arr_{i}_head"] = hex_c
            # External push arrow acting on the base (tip arrives at torso center)
            pv_vis = push_v * 0.014
            base_pos = q[4:7].copy() + np.array([0.0, 0.0, 0.05])
            p_orig = base_pos - pv_vis if np.linalg.norm(pv_vis) > 1e-4 else base_pos
            psp, psl, php, phl = compute_arrow(p_orig, pv_vis, 0.26, 0.055)
            upd.object_pose(push_idx03[0], psp); upd.object_pose(push_idx03[1], php)
            scales["push_arr_shaft"] = psl; scales["push_arr_head"] = phl
            yield (lambda u=upd: v03.apply(u), scales, colors)
    record_viewer_video(OUT / "03_contact_sim.mp4", v03, gen03, cam_pos=[1.02, -1.02, 0.56], cam_target=[0.0, 0.0, 0.22], cam_fov=36, fps=24)

    # ------------------------------------------------------------------
    # 05. Panda trajectory optimization tracking a smooth zero-init-vel 3-D sinusoid + gripper close
    # ------------------------------------------------------------------
    pm_d05 = pm.with_damping(np.array([2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.5]))
    q0 = np.asarray(arti.neutral(pm_d05), dtype=np.float64).copy()
    q0[1], q0[3], q0[5] = -0.3, -1.8, 1.5
    q0[7:] = 0.04  # start gripper open
    v0 = np.zeros(nv)
    p0_05 = arti.forward_frame_kinematics(pm_d05, q0)[1][ee][:3, 3].copy()
    T05, dt05 = 50, 0.025
    t_grid05 = np.linspace(0.0, 1.0, T05)
    env05 = np.sin(np.pi * t_grid05)
    p_traj05 = np.repeat(p0_05[None, :], T05, axis=0)
    p_traj05[:, 0] += 0.08 * (env05 ** 2)
    p_traj05[:, 1] += 0.18 * np.sin(2.0 * np.pi * t_grid05) * env05
    p_traj05[:, 2] += 0.11 * (env05 ** 2)
    U = np.repeat(arti.rnea(pm_d05, q0, v0, v0)[None, :], T05, axis=0)
    m_a, v_a = np.zeros_like(U), np.zeros_like(U)
    n_iters05 = 450
    for it in range(1, n_iters05 + 1):
        q, v = q0.copy(), v0.copy(); jacs = []; qs_it = []
        for t in range(T05):
            j = arti.step_derivatives(pm_d05, q, v, U[t], dt05); jacs.append(j[:6]); q, v = j[6], j[7]
            qs_it.append(q.copy())
        qb, vb = np.zeros(nv), 0.02 * v
        g = np.zeros_like(U)
        for t in range(T05 - 1, -1, -1):
            qt = qs_it[t]
            dp = arti.forward_frame_kinematics(pm_d05, qt)[1][ee][:3, 3] - p_traj05[t]
            J_ee = arti.frame_jacobian(pm_d05, qt, ee, LWA)
            qb = qb + (1000.0 / T05) * (J_ee[3:, :].T @ dp)
            grip_tgt = 0.04 - 0.035 * t_grid05[t]
            qb[7:] += (1200.0 / T05) * (qt[7:] - grip_tgt)
            dq_dq, dq_dv, dq_du, dv_dq, dv_dv, dv_du = jacs[t]
            g[t] = 1e-5 * U[t] + dq_du.T @ qb + dv_du.T @ vb
            qb, vb = dq_dq.T @ qb + dv_dq.T @ vb, dq_dv.T @ qb + dv_dv.T @ vb
        g = np.clip(g, -200.0, 200.0)
        m_a = 0.9 * m_a + 0.1 * g; v_a = 0.999 * v_a + 0.001 * (g * g)
        cos_s = 0.5 * (1.0 + np.cos(np.pi * it / n_iters05))
        lr_step = np.full_like(U, 0.04 + 0.65 * cos_s); lr_step[:, 7:] = 0.002 + 0.015 * cos_s
        U -= lr_step * (m_a / (1.0 - 0.9 ** it)) / (np.sqrt(v_a / (1.0 - 0.999 ** it)) + 1e-8)
    q, v = q0.copy(), v0.copy()
    to_frames = [(np.clip(q, lower, upper), p_traj05[0])]
    for t in range(T05):
        q, v = arti.step(pm_d05, q, v, U[t], dt05)
        to_frames.append((np.clip(q, lower, upper), p_traj05[t]))
    objs05 = [arti.viz.SceneObject("target", kind="sphere", radius=0.034, pose=make_pose(np.eye(3), p_traj05[0]), color=np.array([0.15, 0.92, 0.50, 0.95]))]
    for i in range(0, T05 - 1, 2):
        seg = p_traj05[i + 1] - p_traj05[i]
        L_seg = float(np.linalg.norm(seg))
        if L_seg > 1e-5:
            objs05.append(arti.viz.SceneObject(f"path_{i}", kind="cylinder", radius=0.005, length=L_seg, pose=make_pose(rotation_align_z(seg), 0.5 * (p_traj05[i] + p_traj05[i + 1])), color=np.array([0.20, 0.85, 1.0, 0.55])))
    v05 = arti.viz.Viewer([arti.viz.ModelInstance(pm, panda.urdf_path, name="panda")], objects=objs05, port=port); port += 1
    def gen05():
        for q_f, p_f in to_frames:
            yield lambda q_f=q_f, p_f=p_f: v05.apply(arti.viz.Update().model(0, q_f).object_pose(0, make_pose(np.eye(3), p_f)))
    record_viewer_video(OUT / "05_trajopt.mp4", v05, gen05, cam_pos=[1.42, -1.42, 0.98], cam_target=[0.18, 0.0, 0.48], cam_fov=38, fps=24)

    # ------------------------------------------------------------------
    # 06. JVP Gauss-Newton Go2 smooth vertical CoM squat (5.0 s, dt=0.002) + lateral pushes
    # ------------------------------------------------------------------
    spec6 = importlib.util.spec_from_file_location("ex06", ROOT / "examples" / "python" / "06_jvp_gauss_newton_contacts.py")
    ex06 = importlib.util.module_from_spec(spec6); spec6.loader.exec_module(ex06)
    ws6 = arti.batch.BatchWorkspace(gm, 1)
    q_s6 = ex06.standing_go2(gm)
    tau_eq6 = ex06.static_equilibrium_torques(gm, q_s6, feet)
    q0_6 = q_s6[None].copy(); v0_6 = np.zeros((1, gnv)); bref6 = q0_6[:, :7].copy()
    T06, dt06 = 2500, 0.002  # 5.0 s horizon at 500 Hz
    tg06 = np.linspace(0.0, 1.0, T06)
    squat06 = 0.16 * (np.sin(3.0 * np.pi * tg06) ** 2)  # three smooth down-and-up squats over 5 s
    f_ext6 = np.zeros((T06, 1, gm.num_bodies, 6))
    for t in range(T06):
        t_s = t * dt06
        if 1.0 <= t_s <= 1.45:
            w = float(np.sin(np.pi * (t_s - 1.0) / 0.45))
            f_ext6[t, 0, bbody, 3] = 22.0 * w
        elif 3.2 <= t_s <= 3.65:
            w = float(np.sin(np.pi * (t_s - 3.2) / 0.45))
            f_ext6[t, 0, bbody, 3] = -22.0 * w
    nj6 = gnv - 6
    kp6 = np.full(nj6, 32.0)
    kd6 = np.full(nj6, 2.8)
    thigh_j = [py_common.coordinate_of(gm, f"{l}_thigh") - 7 for l in ("FL", "FR", "RL", "RR")]
    calf_j = [py_common.coordinate_of(gm, f"{l}_calf") - 7 for l in ("FL", "FR", "RL", "RR")]
    q6, v6 = q0_6.copy(), v0_6.copy()
    frames06 = []
    for t in range(T06):
        q_ref_t = q0_6.copy()
        q_ref_t[:, [7 + j for j in thigh_j]] += squat06[t]
        q_ref_t[:, [7 + j for j in calf_j]] -= 2.0 * squat06[t]
        u = tau_eq6[None, :] + kp6 * (q_ref_t[:, 7:] - q6[:, 7:]) - kd6 * v6[:, 6:]
        tau = np.zeros((1, gnv)); tau[:, 6:] = 35.0 * np.tanh(u / 35.0)
        q6, v6, lam6, _ = arti.batch.constrained_step(ws6, cset, q6, v6, tau, dt06, settings=cset_s, external_forces=f_ext6[t])
        if t % 17 == 0:
            X_b6, fr = arti.forward_frame_kinematics(gm, q6[0])
            com6 = arti.batch.center_of_mass(ws6, q6)[0].copy()
            f_w6 = X_b6[bbody][:3, :3] @ f_ext6[t, 0, bbody, 3:6]
            frames06.append((q6[0].copy(), [fr[fid][:3, 3].copy() for fid in fids], lam6[0].reshape(4, 3).copy(), com6, f_w6))
    objs06 = []
    cone_idx06, arr_idx06 = [], []
    for i in range(4):
        cone_idx06.append(add_friction_cone(objs06, f"cone6_{i}", frames06[0][1][i], 0.6, cone_h03, [0.25, 0.65, 1.0, 0.28]))
        arr_idx06.append(add_arrow_objects(objs06, f"arr6_{i}", 0.008, 0.018, [0.15, 0.92, 0.50, 0.95]))
    com_idx06 = len(objs06)
    objs06.append(arti.viz.SceneObject("com6", kind="sphere", radius=0.028, pose=make_pose(np.eye(3), frames06[0][3]), color=np.array([0.20, 0.90, 1.0, 0.95])))
    push_idx06 = add_arrow_objects(objs06, "push6_arr", 0.012, 0.026, [1.0, 0.45, 0.10, 0.98])
    v06 = arti.viz.Viewer([arti.viz.ModelInstance(gm, go2.urdf_path, name="go2")], objects=objs06, port=port); port += 1
    def gen06():
        for q, fpos, f4, com6, push_v in frames06:
            upd = arti.viz.Update().model(0, q).object_pose(com_idx06, make_pose(np.eye(3), com6))
            scales, colors = {}, {}
            for i in range(4):
                p = np.array([fpos[i][0], fpos[i][1], 0.0])
                upd.object_pose(cone_idx06[i], make_pose(R_flip, p + np.array([0.0, 0.0, 0.5 * cone_h03])))
                vec = f4[i] * f_vis03
                n = np.linalg.norm(vec)
                if n > 1.35 * cone_h03:
                    vec = vec * (1.35 * cone_h03 / n)
                sp, sl, hp, hl = compute_arrow(p, vec, 0.24, 0.04)
                upd.object_pose(arr_idx06[i][0], sp); upd.object_pose(arr_idx06[i][1], hp)
                scales[f"arr6_{i}_shaft"] = sl; scales[f"arr6_{i}_head"] = hl
                slip = np.linalg.norm(f4[i, :2]) > 0.6 * max(f4[i, 2], 0.0)
                hex_c = 0xff453a if slip else 0x22e58b
                colors[f"arr6_{i}_shaft"] = hex_c; colors[f"arr6_{i}_head"] = hex_c
            pv_vis = push_v * 0.018
            base_pos = q[4:7].copy() + np.array([0.0, 0.0, 0.05])
            p_orig = base_pos - pv_vis if np.linalg.norm(pv_vis) > 1e-4 else base_pos
            psp, psl, php, phl = compute_arrow(p_orig, pv_vis, 0.26, 0.055)
            upd.object_pose(push_idx06[0], psp); upd.object_pose(push_idx06[1], php)
            scales["push6_arr_shaft"] = psl; scales["push6_arr_head"] = phl
            yield (lambda u=upd: v06.apply(u), scales, colors)
    record_viewer_video(OUT / "06_jvp_go2.mp4", v06, gen06, cam_pos=[1.02, -1.02, 0.56], cam_target=[0.0, 0.0, 0.22], cam_fov=36, fps=30)

    # ------------------------------------------------------------------
    # 07. Unitree G1 single-leg balancing: whole-body VJP with arm counter-swing under lateral pushes (2.0 s, dt=0.005)
    # ------------------------------------------------------------------
    import torch
    import articulus.torch as at
    spec7 = importlib.util.spec_from_file_location("ex07", ROOT / "examples" / "python" / "07_vjp_contact_policy_friction.py")
    ex07 = importlib.util.module_from_spec(spec7); spec7.loader.exec_module(ex07)
    g1 = py_common.load_robot("g1", True)
    m1 = g1.model
    sole_pose = np.eye(4); sole_pose[:3, 3] = [0.035, 0.0, -0.03]
    sole = m1.add_frame("left_sole", m1.body_index("left_ankle_roll_link"), sole_pose)
    head_fid = m1.frame_index("d435_link")
    torso_b = m1.body_index("torso_link")
    lhand_b = m1.body_index("left_wrist_roll_rubber_hand")
    lhand_tip_pose = np.eye(4); lhand_tip_pose[:3, 3] = [0.12, 0.0, 0.0]
    lhand_tip = m1.add_frame("left_hand_tip", lhand_b, lhand_tip_pose)
    arm_j = [int(m1.v_index[b]) - 6 for b in range(1, m1.num_bodies) if any(k in m1.joint_name(b) for k in ("shoulder", "elbow", "wrist"))]
    nj1 = m1.nv - 6
    c1 = arti.ContactSet(m1, [("left_sole", arti.ContactKind.WRENCH, LWA)])
    s1 = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=0.0, Kd=20.0)
    dev7 = torch.device("cuda:0" if torch.cuda.is_available() and arti.cuda is not None and arti.cuda.is_available() else "cpu")
    ws1_t = at.make_workspace(m1, 1, device=dev7)
    q_st = ex07.g1_single_leg_stance(m1, sole)
    tau_eq, kp1, kd1 = ex07.static_equilibrium_and_gains(m1, q_st, sole)
    kp1_wb = kp1.copy(); kd1_wb = kd1.copy()
    for j in arm_j:
        kp1_wb[j] *= 1.8; kd1_wb[j] *= 1.35
    f_sc = float(arti.total_mass(m1) * (-m1.gravity[2]))
    mu07 = 0.25
    q0_t = torch.tensor(q_st[None], device=dev7, dtype=torch.float64)
    v0_t = torch.zeros(1, m1.nv, device=dev7, dtype=torch.float64)
    tau_eq_t = torch.tensor(tau_eq[None], device=dev7, dtype=torch.float64)
    kp1_t = torch.tensor(kp1_wb[None], device=dev7, dtype=torch.float64)
    kd1_t = torch.tensor(kd1_wb[None], device=dev7, dtype=torch.float64)
    z_base_t = torch.zeros(1, 6, device=dev7, dtype=torch.float64)
    with torch.no_grad():
        q0_cfg = at.Configuration.from_blocks(m1, at.SE3.from_value(q0_t[:, :7]), q0_t[:, 7:])
        com0_t = at.center_of_mass(m1, q0_cfg, workspace=ws1_t)
        _, head0_t = at.frame_placement(m1, q0_cfg, head_fid, workspace=ws1_t)
    T07, dt07 = 480, 0.005  # 2.4 s horizon at 200 Hz (0.95 s settling tail)
    torso_fid = m1.add_frame("torso_push_pt", torso_b, np.eye(4))
    r_lh_off = torch.tensor([0.12, 0.0, 0.0], device=dev7, dtype=torch.float64)
    f_tor_w = torch.tensor([0.0, 80.0, 0.0], device=dev7, dtype=torch.float64)      # +80 N world +Y push on torso
    f_lh_w = torch.tensor([48.0, 10.0, -32.0], device=dev7, dtype=torch.float64)    # world forward (+X) + downward (-Z) pull at left hand
    def ext_wrench_at(ti: int, qc_cur):
        t_s = ti * dt07
        fe = torch.zeros(1, m1.num_bodies, 6, device=dev7, dtype=torch.float64)
        if 0.20 <= t_s <= 0.55:
            w = float(np.sin(np.pi * (t_s - 0.20) / 0.35))
            with torch.no_grad():
                R_tor, _ = at.frame_placement(m1, qc_cur, torso_fid, workspace=ws1_t)
            fe[:, torso_b, 3:6] = (R_tor.transpose(-1, -2) @ (f_tor_w * w).view(1, 3, 1)).squeeze(-1)
        elif 0.90 <= t_s <= 1.45:
            w = float(np.sin(np.pi * (t_s - 0.90) / 0.55))
            with torch.no_grad():
                R_lh, _ = at.frame_placement(m1, qc_cur, lhand_tip, workspace=ws1_t)
            f_loc = (R_lh.transpose(-1, -2) @ (f_lh_w * w).view(1, 3, 1)).squeeze(-1)
            fe[:, lhand_b, :3] = torch.linalg.cross(r_lh_off.unsqueeze(0), f_loc)
            fe[:, lhand_b, 3:6] = f_loc
        return fe
    # Causal zero-bias closed-loop MLP policy pi(log6(base_ref, base), qj - q0_j, v): strictly zero at equilibrium
    torch.manual_seed(7)
    base_ref07 = at.SE3.from_value(q0_t[:, :7])
    in_dim07, hid07 = 6 + nj1 + m1.nv, 48
    W1_07 = (torch.randn(in_dim07, hid07, device=dev7, dtype=torch.float64) * 0.15).requires_grad_(True)
    W2_07 = torch.zeros(hid07, nj1, device=dev7, dtype=torch.float64, requires_grad=True)
    amp07 = torch.full((1, nj1), 0.35, device=dev7, dtype=torch.float64)
    for j in arm_j:
        amp07[0, j] = 0.65
    opt7 = torch.optim.Adam([W1_07, W2_07], lr=1.5e-2)
    sched7 = torch.optim.lr_scheduler.CosineAnnealingLR(opt7, T_max=110, eta_min=1.5e-3)
    best_loss7, best_w7 = float("inf"), (W1_07.detach().clone(), W2_07.detach().clone())
    for _ in range(110):
        opt7.zero_grad()
        qc = at.Configuration.from_blocks(m1, at.SE3.from_value(q0_t[:, :7]), q0_t[:, 7:])
        vc = v0_t
        loss7 = torch.zeros((), device=dev7, dtype=torch.float64)
        for ti in range(T07):
            bp, qj = qc.blocks()
            obs = torch.cat([3.0 * at.log6(base_ref07, bp), qj - q0_t[:, 7:], 0.25 * vc], dim=1)
            q_delta = amp07 * torch.tanh(torch.tanh(obs @ W1_07) @ W2_07)
            tau_j = tau_eq_t + kp1_t * (q0_t[:, 7:] + q_delta - qj) - kd1_t * vc[:, 6:]
            qc, vc, lam_t = at.constrained_step(m1, c1, qc, vc, torch.cat([z_base_t, tau_j], dim=1), dt07, settings=s1, workspace=ws1_t, external_forces=ext_wrench_at(ti, qc))
            if ti % 4 == 0:
                com_c = at.center_of_mass(m1, qc, workspace=ws1_t)
                _, h_pos = at.frame_placement(m1, qc, head_fid, workspace=ws1_t)
                bp_n, qj_n = qc.blocks()
                f = lam_t[:, 3:] / f_sc; m_w = lam_t[:, :3] / (0.15 * f_sc)
                f_tan = torch.sqrt(f[:, 0] ** 2 + f[:, 1] ** 2 + 1e-6)
                f_n = torch.relu(f[:, 2])
                cone_l = torch.relu(f_tan - 0.72 * mu07 * f_n).pow(2) + 2.0 * torch.relu(-f[:, 2]).pow(2) + 0.08 * m_w.pow(2).sum(dim=-1)
                w_settle = 1.0 if ti < 320 else 8.0
                ori_l = at.log6(base_ref07, bp_n)[:, :3].pow(2).sum()
                post_l = (qj_n - q0_t[:, 7:]).pow(2).sum()
                loss7 = loss7 + (2500.0 * cone_l.mean() + (55.0 * w_settle) * (com_c[:, :2] - com0_t[:, :2]).pow(2).sum() + (12.0 * w_settle) * ori_l + (3.5 * w_settle) * post_l + (4.0 * w_settle) * (h_pos - head0_t).pow(2).sum() + (0.8 * w_settle) * vc.pow(2).mean()) / (T07 // 4)
        lv7 = float(loss7.item())
        if np.isfinite(lv7) and lv7 < best_loss7:
            best_loss7 = lv7
            best_w7 = (W1_07.detach().clone(), W2_07.detach().clone())
        loss7.backward()
        if W1_07.grad is not None and W2_07.grad is not None and torch.isfinite(W1_07.grad).all() and torch.isfinite(W2_07.grad).all():
            torch.nn.utils.clip_grad_norm_([W1_07, W2_07], 10.0)
            opt7.step()
        sched7.step()
    W1_b, W2_b = best_w7
    g1_frames = []
    with torch.no_grad():
        qc = at.Configuration.from_blocks(m1, at.SE3.from_value(q0_t[:, :7]), q0_t[:, 7:])
        vc = v0_t
        for ti in range(T07):
            bp, qj = qc.blocks()
            obs = torch.cat([3.0 * at.log6(base_ref07, bp), qj - q0_t[:, 7:], 0.25 * vc], dim=1)
            q_delta = amp07 * torch.tanh(torch.tanh(obs @ W1_b) @ W2_b)
            tau_j = tau_eq_t + kp1_t * (q0_t[:, 7:] + q_delta - qj) - kd1_t * vc[:, 6:]
            qc, vc, lam_t = at.constrained_step(m1, c1, qc, vc, torch.cat([z_base_t, tau_j], dim=1), dt07, settings=s1, workspace=ws1_t, external_forces=ext_wrench_at(ti, qc))
            if ti % 7 == 0:
                b_p, q_j = qc.blocks()
                q_np = torch.cat([b_p.value[0], q_j[0]]).cpu().numpy()
                X_b, fr = arti.forward_frame_kinematics(m1, q_np)
                com_np = at.center_of_mass(m1, qc, workspace=ws1_t)[0].cpu().numpy()
                t_s = ti * dt07
                if 0.90 <= t_s <= 1.45:
                    w = float(np.sin(np.pi * (t_s - 0.90) / 0.55))
                    ext_info = (fr[lhand_tip][:3, 3].copy(), np.array([48.0, 10.0, -32.0]) * w, True)
                elif 0.20 <= t_s <= 0.55:
                    w = float(np.sin(np.pi * (t_s - 0.20) / 0.35))
                    ext_info = (X_b[torso_b][:3, 3].copy(), np.array([0.0, 80.0, 0.0]) * w, False)
                else:
                    ext_info = (X_b[torso_b][:3, 3].copy(), np.zeros(3), False)
                g1_frames.append((q_np, fr[sole][:3, 3].copy(), lam_t[0, 3:].cpu().numpy(), com_np, ext_info))
    cone_h07 = 0.42
    f_vis07 = cone_h07 / f_sc
    objs07 = []
    cone_idx07 = add_friction_cone(objs07, "g1_cone", g1_frames[0][1], mu07, cone_h07, [0.25, 0.65, 1.0, 0.30])
    arr_idx07 = add_arrow_objects(objs07, "g1_arr", 0.012, 0.026, [0.15, 0.92, 0.50, 0.95])
    com_idx07 = len(objs07)
    objs07.append(arti.viz.SceneObject("g1_com", kind="sphere", radius=0.030, pose=make_pose(np.eye(3), g1_frames[0][3]), color=np.array([0.20, 0.90, 1.0, 0.95])))
    push_idx07 = add_arrow_objects(objs07, "g1_push", 0.014, 0.030, [1.0, 0.45, 0.10, 0.98])
    v07 = arti.viz.Viewer([arti.viz.ModelInstance(m1, g1.urdf_path, name="g1")], objects=objs07, port=port); port += 1
    def gen07():
        for q, p_sole, f3, com3, (ext_p, push_v, is_pull) in g1_frames:
            p = np.array([p_sole[0], p_sole[1], 0.0])
            upd = arti.viz.Update().model(0, q)
            upd.object_pose(cone_idx07, make_pose(R_flip, p + np.array([0.0, 0.0, 0.5 * cone_h07])))
            upd.object_pose(com_idx07, make_pose(np.eye(3), com3))
            vec = f3 * f_vis07
            n = np.linalg.norm(vec)
            if n > 1.35 * cone_h07:
                vec = vec * (1.35 * cone_h07 / n)
            sp, sl, hp, hl = compute_arrow(p, vec, 0.24, 0.055)
            upd.object_pose(arr_idx07[0], sp); upd.object_pose(arr_idx07[1], hp)
            slip = np.linalg.norm(f3[:2]) > mu07 * max(f3[2], 0.0)
            hex_c = 0xff453a if slip else 0x22e58b
            pv_vis = push_v * (0.0068 if is_pull else 0.0055)
            pv_n = np.linalg.norm(pv_vis)
            if is_pull or pv_n <= 1e-4:
                p_orig = ext_p
            else:
                p_orig = ext_p - pv_vis - (0.12 / pv_n) * pv_vis  # keep arrowhead outside torso surface
            psp, psl, php, phl = compute_arrow(p_orig, pv_vis, 0.26, 0.06)
            upd.object_pose(push_idx07[0], psp); upd.object_pose(push_idx07[1], php)
            yield (lambda u=upd: v07.apply(u), {"g1_arr_shaft": sl, "g1_arr_head": hl, "g1_push_shaft": psl, "g1_push_head": phl}, {"g1_arr_shaft": hex_c, "g1_arr_head": hex_c})
    record_viewer_video(OUT / "07_vjp_g1.mp4", v07, gen07, cam_pos=[1.55, -1.55, 0.95], cam_target=[0.05, -0.04, 0.68], cam_fov=38, fps=29)

    # ------------------------------------------------------------------
    # 09. Multi-robot viewer (Go2 raised cleanly above ground + Panda + box + cylinder)
    # ------------------------------------------------------------------
    def place(x, y=0.0, z=0.0):
        return make_pose(np.eye(3), np.array([x, y, z]))
    m_inst = arti.viz.ModelInstance(gm, go2.urdf_path, name="go2", pose=place(-1.0, 0.0, 0.85))
    a_inst = arti.viz.ModelInstance(pm, panda.urdf_path, name="panda", pose=place(1.0, 0.0, 0.0))
    box = arti.viz.SceneObject("box", kind="box", size=np.array([0.5, 0.5, 0.3]), pose=place(0.0, -0.45, 0.15), color=np.array([0.9, 0.2, 0.05, 1.0]))
    cyl = arti.viz.SceneObject("cylinder", kind="cylinder", radius=0.16, length=0.6, pose=place(0.0, 0.45, 0.3), color=np.array([0.1, 0.45, 0.95, 1.0]))
    v09 = arti.viz.Viewer([m_inst, a_inst], objects=[box, cyl], port=port); port += 1
    mq, aq = arti.neutral(gm), arti.neutral(pm)
    scene_frames = []
    idx_m = np.arange(gm.nv)
    amp_m = np.where(idx_m < 6, np.where(idx_m == 5, 0.12, 0.20), 0.35)
    phase_m = np.where(idx_m < 6, 0.0, 0.31 * idx_m)
    for s in range(96):
        t = s / 24.0
        mv = amp_m * np.sin(0.5 * np.pi * t + phase_m)
        av = 0.30 * np.sin(0.5 * np.pi * t + 0.23 * np.arange(pm.nv))
        mq = np.clip(arti.integrate(gm, mq, mv, 1.0 / 24.0), gm.lower_q_limits, gm.upper_q_limits)
        aq = np.clip(arti.integrate(pm, aq, av, 1.0 / 24.0), pm.lower_q_limits, pm.upper_q_limits)
        ap = place(1.0, 0.14 * np.sin(0.5 * np.pi * t), 0.0)
        bp = place(0.0, -0.45 + 0.12 * np.sin(0.5 * np.pi * t), 0.15)
        scene_frames.append((mq.copy(), aq.copy(), ap, bp))
    def gen09():
        for mq_, aq_, ap_, bp_ in scene_frames:
            u = arti.viz.Update().model_pose(1, ap_).model(0, mq_).model(1, aq_).object_pose(0, bp_)
            yield lambda u=u: v09.apply(u)
    record_viewer_video(OUT / "09_multi_robot.mp4", v09, gen09, cam_pos=[2.35, -2.45, 1.45], cam_target=[0.0, 0.0, 0.42], cam_fov=40, fps=24)

    # ------------------------------------------------------------------
    # 10. Domain-randomized 3x3 Panda grid (tinted by per-robot mass scale)
    # ------------------------------------------------------------------
    import torch
    import articulus.torch as at
    src10 = (ROOT / "examples" / "pytorch" / "10_pytorch_domain_randomized_learning.py").read_text().split("# See example 16")[0]
    ns10 = {}
    exec(compile(src10, "ex10", "exec"), ns10)
    dev10 = torch.device("cuda:0" if torch.cuda.is_available() and arti.cuda is not None and arti.cuda.is_available() else "cpu")
    B10 = 9
    rng10 = np.random.default_rng(3); torch.manual_seed(3)
    ws10 = at.make_workspace(pm, B10, device=dev10)
    mass_nom, com_nom, I_nom = ns10["nominal_inertias"](pm)
    scales10 = np.linspace(0.8, 1.2, B10)  # spread visibly from light blue (0.8x) to heavy orange (1.2x)
    scale_mat = scales10[:, None] * np.ones((1, pm.num_bodies))
    at.upload_inertias(ws10, scale_mat * mass_nom, np.broadcast_to(com_nom, (B10, *com_nom.shape)), scale_mat[..., None, None] * I_nom)
    at.upload_gravity(ws10, np.column_stack([rng10.uniform(-0.3, 0.3, B10), rng10.uniform(-0.3, 0.3, B10), rng10.uniform(-10.2, -9.4, B10)]))
    at.upload_armature(ws10, rng10.uniform(0.01, 0.1, (B10, nv)))
    at.upload_damping(ws10, rng10.uniform(0.5, 2.0, (B10, nv)))
    at.upload_friction(ws10, rng10.uniform(0.05, 0.2, (B10, nv)), np.full((B10, nv), 0.2))
    q0_10 = torch.tensor(0.5 * (pm.lower_q_limits + pm.upper_q_limits), dtype=torch.float64, device=dev10).expand(B10, nv).clone()
    q0_10[:, :7] += torch.tensor(rng10.uniform(-0.12, 0.12, (B10, 7)), dtype=torch.float64, device=dev10)
    q0_10[:, 7:] = 0.04  # start grippers open
    with torch.no_grad():
        _, start10 = at.frame_placement(pm, q0_10, ee, workspace=ws10)
    T10, dt10 = 48, 0.025
    t_g10 = torch.linspace(0.0, 1.0, T10, device=dev10, dtype=torch.float64)
    env10 = torch.sin(np.pi * t_g10)
    target10 = start10.unsqueeze(0).repeat(T10, 1, 1)
    target10[:, :, 1] += 0.16 * (torch.sin(2.0 * np.pi * t_g10) * env10)[:, None]
    target10[:, :, 2] += 0.10 * (env10 ** 2)[:, None]
    torques10 = torch.zeros(T10, B10, nv, dtype=torch.float64, device=dev10, requires_grad=True)
    opt10 = torch.optim.Adam([torques10], lr=0.6)
    sched10 = torch.optim.lr_scheduler.CosineAnnealingLR(opt10, T_max=360, eta_min=0.05)
    for _ in range(360):
        opt10.zero_grad()
        q_c, v_c = q0_10, torch.zeros_like(q0_10)
        z_c = torch.zeros_like(q0_10)
        loss10 = torch.zeros((), device=dev10, dtype=torch.float64)
        for t_i in range(T10):
            g_c = at.rnea(pm, q_c, z_c, z_c, workspace=ws10)
            v_c = v_c + dt10 * at.aba(pm, q_c, v_c, g_c + torques10[t_i], workspace=ws10)
            q_c = q_c + dt10 * v_c
            _, pos_c = at.frame_placement(pm, q_c, ee, workspace=ws10)
            grip_t = 0.04 - 0.035 * t_g10[t_i]
            loss10 = loss10 + 100.0 * ((pos_c - target10[t_i]) ** 2).sum(dim=-1).mean() / T10 + 40.0 * ((q_c[:, 7:] - grip_t) ** 2).mean() / T10
        loss10 = loss10 + 1e-5 * (torques10 ** 2).mean()
        loss10.backward(); torch.nn.utils.clip_grad_norm_([torques10], 50.0); opt10.step(); sched10.step()
    # Roll out learned sinusoidal trajectories for all 9 randomized Pandas
    q10_traj = []
    with torch.no_grad():
        q_cur, v_cur = q0_10.clone(), torch.zeros_like(q0_10)
        z_cur = torch.zeros_like(q0_10)
        q10_traj.append(np.clip(q_cur.cpu().numpy(), lower, upper))
        for t_i in range(T10):
            g_cur = at.rnea(pm, q_cur, z_cur, z_cur, workspace=ws10)
            v_cur = v_cur + dt10 * at.aba(pm, q_cur, v_cur, g_cur + torques10[t_i], workspace=ws10)
            q_cur = q_cur + dt10 * v_cur
            q10_traj.append(np.clip(q_cur.cpu().numpy(), lower, upper))
    spacing = 1.05
    offsets10 = [np.array([(r // 3 - 1) * spacing, (r % 3 - 1) * spacing, 0.0]) for r in range(B10)]
    insts10 = [arti.viz.ModelInstance(pm, panda.urdf_path, name=f"panda_{r}", pose=make_pose(np.eye(3), offsets10[r])) for r in range(B10)]
    tgt_np10 = target10.cpu().numpy()  # (T10, B10, 3)
    objs10 = [arti.viz.SceneObject(f"tgt_{r}", kind="sphere", radius=0.030, pose=make_pose(np.eye(3), tgt_np10[0, r] + offsets10[r]), color=np.array([0.15, 0.92, 0.50, 0.92])) for r in range(B10)]
    v10 = arti.viz.Viewer(insts10, objects=objs10, port=port); port += 1
    tint_js = """({scales}) => {
        const v = window.__articulusViewer;
        const T = v.THREE;
        const cool = new T.Color(0x6fb0ff), warm = new T.Color(0xff944d);
        scales.forEach((m, r) => {
            const root = v.scene.getObjectByName(`panda_${r}`);
            if (!root) return;
            const k = Math.min(1, Math.max(0, (m - 0.8) / 0.4));
            const tint = cool.clone().lerp(warm, k);
            root.traverse((child) => {
                if (child.isMesh && child.material) {
                    const mats = Array.isArray(child.material) ? child.material : [child.material];
                    const cloned = mats.map((mat) => { const c = mat.clone(); if (c.color) c.color.multiply(tint); return c; });
                    child.material = Array.isArray(child.material) ? cloned : cloned[0];
                }
            });
        });
        v.renderer.render(v.scene, v.camera);
    }"""
    def gen10():
        for t_i, qs in enumerate(q10_traj):
            ti = min(t_i, T10 - 1)
            u = arti.viz.Update()
            for r in range(B10):
                u.model(r, qs[r]).object_pose(r, make_pose(np.eye(3), tgt_np10[ti, r] + offsets10[r]))
            yield lambda u=u: v10.apply(u)
    record_viewer_video(OUT / "10_dr_learning.mp4", v10, gen10, cam_pos=[3.15, -3.15, 2.35], cam_target=[0.0, 0.0, 0.42], cam_fov=40, fps=24, setup_js=tint_js, setup_arg={"scales": scales10.tolist()})


def plot_11_cuda_graph():
    """Measure eager PyTorch CUDA vs at.cuda_graph GPU rollout latency on Go2 (float32) across batch sizes."""
    import torch
    import articulus.torch as at

    if arti.cuda is None or not arti.cuda.is_available() or not torch.cuda.is_available():
        print("  [skip] no PyTorch CUDA device for 11_cuda_graph_speedup")
        return
    model = py_common.load_robot("go2", True).model.to_float32()
    nj = model.nv - 6
    dt = 1e-3
    steps = 100
    reps = 10
    batches = [16, 64, 256, 1024]
    eager_ms, graph_ms = [], []
    options = dict(dtype=torch.float32, device="cuda")

    for B in batches:
        gen = torch.Generator(device="cuda").manual_seed(1)
        base0 = at.SE3.exp(0.1 * torch.randn(B, 6, generator=gen, **options))
        joints0 = 0.2 * torch.randn(B, nj, generator=gen, **options)
        v0 = 0.1 * torch.randn(B, model.nv, generator=gen, **options)
        target0 = torch.zeros(B, nj, **options)

        def rollout(base, joints, v, target):
            for _ in range(steps):
                tau = torch.cat([torch.zeros_like(v[:, :6]),
                                 20.0 * (target - joints) - 1.0 * v[:, 6:]], dim=1)
                cfg = at.Configuration.from_blocks(model, base, joints)
                v = v + dt * at.aba(model, cfg, v, tau)
                base = base.integrate(dt * v[:, :6])
                joints = joints + dt * v[:, 6:]
            return base, joints, v

        graphed = at.cuda_graph(rollout, base0, joints0, v0, target0)
        rollout(base0, joints0, v0, target0)
        graphed(base0, joints0, v0, target0)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(reps):
            rollout(base0, joints0, v0, target0)
        torch.cuda.synchronize()
        e_ms = 1e3 * (time.perf_counter() - t0) / reps

        t0 = time.perf_counter()
        for _ in range(reps):
            graphed(base0, joints0, v0, target0)
        torch.cuda.synchronize()
        g_ms = 1e3 * (time.perf_counter() - t0) / reps

        eager_ms.append(e_ms)
        graph_ms.append(g_ms)
        print(f"    B={B:4d}: eager={e_ms:.2f} ms, cuda_graph={g_ms:.2f} ms ({e_ms / g_ms:.1f}x)")

    def draw(th):
        fig, ax = plt.subplots(figsize=(6.8, 3.2))
        x = np.arange(len(batches))
        w = 0.36
        ax.bar(x - w / 2, eager_ms, w, label="Eager PyTorch CUDA", color=th["c2"], alpha=0.88)
        ax.bar(x + w / 2, graph_ms, w, label="at.cuda_graph replay", color=th["c1"], alpha=0.92)
        for xi, e, g in zip(x, eager_ms, graph_ms):
            ax.text(
                xi + w / 2,
                g + 0.025 * max(eager_ms),
                f"{e / g:.1f}×",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=th["c1"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"B = {b}" for b in batches])
        ax.set_ylabel("100-step rollout [ms]")
        ax.set_ylim(0, max(eager_ms) * 1.28)
        ax.set_title("GPU rollout latency: eager vs at.cuda_graph (float32)")
        ax.legend(loc="upper center", ncol=2, frameon=False)
        return fig

    save_themed("11_cuda_graph_speedup", draw)


def plot_11_jax_jit():
    """Measure eager JAX vs jax.jit + jax.lax.scan GPU rollout latency on Go2 (float32) across batch sizes."""
    import jax
    import jax.numpy as jnp
    import articulus.jax as aj

    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpus:
        print("  [skip] no JAX GPU device for 11_jax_jit_speedup")
        return
    gpu = gpus[0]
    model = py_common.load_robot("go2", True).model
    nj = model.nv - 6
    dt = 1e-3
    steps = 100
    reps = 10
    batches = [16, 64, 256, 1024]
    eager_ms, scan_ms = [], []
    rng = np.random.default_rng(1)

    for B in batches:
        xi0 = jax.device_put(jnp.asarray(0.1 * rng.standard_normal((B, 6)), dtype=jnp.float32), gpu)
        base0 = aj.SE3.exp(xi0)
        joints0 = jax.device_put(jnp.asarray(0.2 * rng.standard_normal((B, nj)), dtype=jnp.float32), gpu)
        v0 = jax.device_put(jnp.asarray(0.1 * rng.standard_normal((B, model.nv)), dtype=jnp.float32), gpu)
        target0 = jax.device_put(jnp.zeros((B, nj), dtype=jnp.float32), gpu)
        zeros6 = jax.device_put(jnp.zeros((B, 6), dtype=jnp.float32), gpu)

        def rollout_eager(base, joints, v, target):
            for _ in range(steps):
                tau = jnp.concatenate([zeros6, 20.0 * (target - joints) - 1.0 * v[:, 6:]], axis=1)
                cfg = aj.Configuration.from_blocks(model, base, joints)
                v = v + dt * aj.aba(model, cfg, v, tau)
                base = base.integrate(dt * v[:, :6])
                joints = joints + dt * v[:, 6:]
            return base, joints, v

        @jax.jit
        def rollout_scan(base, joints, v, target):
            def body(carry, _):
                b, j, vel = carry
                tau = jnp.concatenate([zeros6, 20.0 * (target - j) - 1.0 * vel[:, 6:]], axis=1)
                cfg = aj.Configuration.from_blocks(model, b, j)
                vel = vel + dt * aj.aba(model, cfg, vel, tau)
                b = b.integrate(dt * vel[:, :6])
                j = j + dt * vel[:, 6:]
                return (b, j, vel), None

            (b_f, j_f, v_f), _ = jax.lax.scan(body, (base, joints, v), None, length=steps)
            return b_f, j_f, v_f

        # Warm up
        jax.block_until_ready(rollout_eager(base0, joints0, v0, target0)[2])
        jax.block_until_ready(rollout_scan(base0, joints0, v0, target0)[2])

        t0 = time.perf_counter()
        for _ in range(reps):
            out = rollout_eager(base0, joints0, v0, target0)[2]
        jax.block_until_ready(out)
        e_ms = 1e3 * (time.perf_counter() - t0) / reps

        t0 = time.perf_counter()
        for _ in range(reps):
            out = rollout_scan(base0, joints0, v0, target0)[2]
        jax.block_until_ready(out)
        s_ms = 1e3 * (time.perf_counter() - t0) / reps

        eager_ms.append(e_ms)
        scan_ms.append(s_ms)
        print(f"    B={B:4d}: eager={e_ms:.2f} ms, jit+scan={s_ms:.2f} ms ({e_ms / s_ms:.1f}x)")

    def draw(th):
        fig, ax = plt.subplots(figsize=(6.8, 3.2))
        x = np.arange(len(batches))
        w = 0.36
        ax.bar(x - w / 2, eager_ms, w, label="Eager JAX CUDA", color=th["c2"], alpha=0.88)
        bars_s = ax.bar(x + w / 2, scan_ms, w, label="jax.jit + lax.scan", color=th["c1"], alpha=0.92)
        for xi, e, s, b in zip(x, eager_ms, scan_ms, bars_s):
            ax.text(
                xi + w / 2,
                s + 0.025 * max(eager_ms),
                f"{e / s:.1f}×",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=th["c1"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"B = {b}" for b in batches])
        ax.set_ylabel("100-step rollout [ms]")
        ax.set_ylim(0, max(eager_ms) * 1.28)
        ax.set_title("GPU rollout latency: eager vs jax.jit + lax.scan (float32)")
        ax.legend(loc="upper center", ncol=2, frameon=False)
        return fig

    save_themed("11_jax_jit_speedup", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    do_plots = args.plots or args.all or (not args.plots and not args.videos)
    do_videos = args.videos or args.all

    if do_plots:
        print("Regenerating updated light/dark SVG plots (03, 04 w/ CUDA, 06, 11 JAX)...")
        plot_03_contact()
        plot_04_zero_copy()
        plot_06_jvp_lm()
        plot_11_cuda_graph()
        plot_11_jax_jit()

    if do_videos:
        print("Recording camera-framed 3-D viewer MP4 videos...")
        record_all_videos()


if __name__ == "__main__":
    main()
