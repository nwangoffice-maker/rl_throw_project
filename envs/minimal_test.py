import mujoco
import mujoco.viewer
import numpy as np
import time

model = mujoco.MjModel.from_xml_path("mujoco_models/arm_throw.xml")
data = mujoco.MjData(model)

# 强力测试：设定 constant joint velocity 控制
data.ctrl[0] = 1.0
data.ctrl[1] = -1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    for i in range(500):
        mujoco.mj_step(model, data)
        viewer.sync()
        print(f"Step {i}, qpos: {data.qpos[:2]}, qvel: {data.qvel[:2]}, ctrl: {data.ctrl[:2]}")
        time.sleep(0.01)

