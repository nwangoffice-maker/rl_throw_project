import numpy as np

def compute_ready_to_throw_qpos(model, data, box_pos):
    """
    计算准备投掷的小臂姿态。
    Args:
      model: MjModel
      data: MjData
      box_pos: (3,) numpy array, 目标盒子位置
    Returns:
      ready_qpos: (nq,) numpy array, 需要设置的关节角度
    """
    ready_qpos = data.qpos.copy()

    # Step 1. 计算theta：base到box在XY平面的朝向
    dx, dy = box_pos[0] - 0.0, box_pos[1] - 0.0
    theta = np.arctan2(dy, dx)

    # Step 2. 设置关节角度
    ready_qpos[0] = theta          # joint1 = actuator1
    ready_qpos[1] = 0.0            # joint2
    ready_qpos[2] = 0.0            # joint3
    ready_qpos[3] = -2.6           # joint4
    ready_qpos[4] = 0.0            # joint5
    ready_qpos[5] = 2.5            # joint6
    # joint7 保持原值（ready_qpos[6]）

    return ready_qpos
