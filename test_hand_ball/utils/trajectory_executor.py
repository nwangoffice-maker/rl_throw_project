# utils/trajectory_executor.py

import mujoco
import time

def execute_trajectory(model, data, viewer, q_traj, gripper_action, steps_per_action=10, sim_dt=None, gripper_close_time=None):
    """
    通用函数，用来执行给定的关节轨迹，同时控制夹爪。

    参数：
    - model: Mujoco MjModel
    - data: Mujoco MjData
    - viewer: Mujoco viewer
    - q_traj: (N, 7) numpy array，关节空间轨迹（不含夹爪）
    - gripper_action: int，255表示张开，0表示夹紧
    - steps_per_action: 每个动作保持多少步
    - sim_dt: 仿真时间步长，若为None则自动读取 model.opt.timestep
    - gripper_close_time: 可选，若提供，则在播放轨迹后执行关闭夹爪动作，单位秒
    """
    if sim_dt is None:
        sim_dt = model.opt.timestep

    step_index = 0
    total_steps = len(q_traj)

    while (viewer is None or viewer.is_running()) and step_index < total_steps:
        # 设置关节位置控制
        data.ctrl[:7] = q_traj[step_index]
        data.ctrl[7] = gripper_action  # 夹爪动作

        # 在这个姿态下执行若干仿真步
        for _ in range(steps_per_action):
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()

        step_index += 1

    # 如果指定了 gripper_close_time，则执行夹爪闭合动作
    if gripper_close_time is not None:
        close_steps = int(gripper_close_time / sim_dt)
        step_index = 0
        if viewer is not None:
            while viewer.is_running() and step_index < close_steps:
                data.ctrl[7] = 0  # 关闭夹爪
                mujoco.mj_step(model, data)
                viewer.sync()
                step_index += 1
        else:
            while step_index < close_steps:
                data.ctrl[7] = 0
                mujoco.mj_step(model, data)
                step_index += 1

