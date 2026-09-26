"""Many robots at once on the GPU. The batch lives on the device (batch = last axis); the host uploads the
states once, launches algorithms (asynchronous), and downloads only what it needs. Here: RNEA, CRBA, a frame
Jacobian and an ABA round trip on N random states, checked against the scalar algorithms and timed."""
import sys

import numpy as np

import articulus as arti
from common import Report, default_frame, load_robot, parse_args, random_states, scalar_reference, seconds_per_call

args = parse_args("CUDA batches of robots.", robots=("go2", "a1", "g1", "talos", "panda"),
                  options=[("robots", int, 16384, "number of robots in the batch"),
                           ("frame", str, None, "frame whose Jacobian is computed"),
                           ("repetitions", int, 20, "timing repetitions")])
cu = arti.cuda
if cu is None or not cu.is_available():
    print("no CUDA build or device available: skipping")
    sys.exit(0)

model = load_robot(args.robot, args.robot != "panda").model
N, nv = args.robots, model.nv
frame = model.frame_index(args.frame or default_frame(args.robot))
q, v, a = random_states(model, N)

device = cu.DeviceModel(model)            # the model copied to the GPU (a snapshot)
gpu = cu.Batch(device, model, N)
gpu.upload(q=q, v=v, a=a)                 # host -> device, once
print(f"{args.robot}: {N} robots, nv={nv} on the GPU")

# ---- results, checked against the scalar algorithms -----------------------------------------------------
# Every function launches the kernel and, by default, downloads the result. download=False keeps it on the device
# (asynchronous) for the batch.download_*() methods.
cu.rnea(gpu, download=False)
cu.crba(gpu, download=False)
cu.frame_jacobian(gpu, frame, download=False)
tau, M, J = gpu.download_tau(), gpu.download_mass_matrix(), gpu.download_jacobian()

report = Report()
worst = 0.0
for sample in (0, N // 2, N - 1):
    tau_ref, M_ref, J_ref = scalar_reference(model, q, v, a, sample, frame)
    worst = max(worst, np.abs(tau[:, sample] - tau_ref).max(), np.abs(M[..., sample] - M_ref).max(),
                np.abs(J[..., sample] - J_ref).max())
report.small(worst, 1e-9, "RNEA, CRBA and Jacobian of 3 sample robots match the scalar algorithms")

# ABA reads the device's q, v and the tau RNEA just left there.
report.small(np.abs(cu.aba(gpu) - a).max(), 1e-7, "ABA(RNEA(a)) = a for every robot")

# ---- speed (from Python: each call also pays about a microsecond of argument handling) -------------------------
rnea_us = 1e6 * seconds_per_call(args.repetitions, lambda: cu.rnea(gpu, download=False) or cu.synchronize()) / N
aba_us = 1e6 * seconds_per_call(args.repetitions, lambda: cu.aba(gpu, download=False) or cu.synchronize()) / N
download_us = 1e6 * seconds_per_call(args.repetitions, gpu.download_tau) / N
upload_us = 1e6 * seconds_per_call(args.repetitions, lambda: gpu.upload(q=q, v=v, a=a)) / N
print(f"per robot: RNEA {rnea_us:.4f} us, ABA {aba_us:.4f} us on the device; download tau {download_us:.4f} us, "
      f"upload q,v,a {upload_us:.4f} us")
print("(transfers cost as much as the kernels: upload once, chain algorithms with nothing downloaded in between, "
      "download what you need)")
sys.exit(report.finish())
