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

# --8<-- [start:scene]
panda_path = "assets/urdf/panda/panda.urdf"
panda = arti.load_urdf(panda_path, constrain_mimic_joints=True)


def placed(x, y=0.0, z=0.0):                     # a pose in the world, 4x4
    pose = np.eye(4)
    pose[:3, 3] = [x, y, z]
    return pose


scene = arti.viz.Viewer(
    [arti.viz.ModelInstance(model, path, name="go2", pose=placed(-1.0)),           # model 0
     arti.viz.ModelInstance(panda, panda_path, name="panda", pose=placed(1.0))],   # model 1
    objects=[arti.viz.SceneObject("box", kind="box", size=np.array([0.5, 0.5, 0.3]),  # object 0
                                  pose=placed(0.0, -0.45, 0.15), color=np.array([0.9, 0.2, 0.05, 1.0]))],
    port=0)
print("open", scene.url)

q_arm = arti.neutral(panda)
start = time.monotonic()
while time.monotonic() - start < seconds:
    t = time.monotonic() - start
    q_arm[0] = math.sin(t)                       # swing the arm's first joint
    update = arti.viz.Update()                   # one message for the whole scene
    update.model(0, q).model(1, q_arm)           # each model's configuration, by index
    update.object_pose(0, placed(0.0, -0.45 + 0.1 * math.sin(t), 0.15))   # move the box
    scene.apply(update)
    time.sleep(1.0 / 60.0)
# --8<-- [end:scene]
