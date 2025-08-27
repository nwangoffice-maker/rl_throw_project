import mujoco
import time

def execute_throw_trajectory(model, data, viewer, q_traj, open_last_steps=5, steps_per_action=10, sim_dt=None):
    """
    播放轨迹，并在最后 open_last_steps 步张开 gripper。

    参数：
    - model: Mujoco MjModel
    - data: Mujoco MjData
    - viewer: Mujoco viewer
    - q_traj: (N, 7) numpy array，关节空间轨迹（不含夹爪）
    - open_last_steps: 在最后多少步时张开夹爪（默认5）
    - steps_per_action: 每个轨迹点保持多少仿真步
    - sim_dt: 仿真步长（默认None自动读取）
    """
    if sim_dt is None:
        sim_dt = model.opt.timestep

    total_steps = len(q_traj)
    step_index = 0


    # while viewer.is_running() and step_index < total_steps:
    #     # 设置关节位置
    #     data.ctrl[:7] = q_traj[step_index]

    #     # 控制夹爪
    #     if step_index >= total_steps - open_last_steps:
    #         data.ctrl[7] = 255  # 张开
    #     else:
    #         data.ctrl[7] = 0    # 夹紧

    #     # 执行若干仿真步
    #     for _ in range(steps_per_action):
    #         mujoco.mj_step(model, data)
    #         viewer.sync()

    #     step_index += 1
    while step_index < total_steps:
        # 设置关节位置
        data.ctrl[:7] = q_traj[step_index]

        # 控制夹爪
        if step_index >= total_steps - open_last_steps:
            data.ctrl[7] = 255  # 张开
        else:
            data.ctrl[7] = 0    # 夹紧

        # 执行若干仿真步
        for _ in range(steps_per_action):
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()

        step_index += 1
