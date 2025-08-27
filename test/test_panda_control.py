import mujoco
import mujoco.viewer
import numpy as np
import time

# 加载 Panda 模型
model = mujoco.MjModel.from_xml_path("panda.xml")
data = mujoco.MjData(model)

# 控制关节的数量（前7个关节控制主机械臂）
n_ctrl = model.nu  # 控制输入数量
print(f"控制维度: {n_ctrl}")  # 应该是8（含gripper），我们只动前7个

with mujoco.viewer.launch_passive(model, data) as viewer:
    print("开始摆动 Panda 机械臂...")

    t = 0
    while viewer.is_running():
        # 控制信号为一个周期变化的正弦函数（随时间变化）
        for i in range(7):  # 控制前7个关节
            data.ctrl[i] = 0.5 * np.sin(t)

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
        t += model.opt.timestep

