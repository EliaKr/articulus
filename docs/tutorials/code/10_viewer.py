# Tutorial 10: looking at a robot in the browser viewer. Run from the repository root.
import math
import sys
import time
import numpy as np
import articulus as arti

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0

# --8<-- [start:open]
path = "assets/urdf/go2/go2.urdf"
model = arti.load_urdf(path, free_floating_base=True)
viewer = arti.viz.Viewer(model, path, port=0)    # port=0: any free port; the URDF gives the meshes
print("open", viewer.url)
# --8<-- [end:open]

# --8<-- [start:animate]
q = arti.neutral(model)
q[6] = 0.35                                      # lift the base 35 cm (q[4:7] is its position)
start = time.monotonic()
while time.monotonic() - start < seconds:
    t = time.monotonic() - start
    for leg in range(4):                         # every leg's thigh and calf joints
        q[7 + 3 * leg + 1] = 0.9 + 0.3 * math.sin(2.0 * t + leg)
        q[7 + 3 * leg + 2] = -1.8 + 0.3 * math.sin(2.0 * t + leg)
    viewer.update(q)                             # cheap: call it every simulation step
    time.sleep(1.0 / 60.0)
# --8<-- [end:animate]
