import numpy as np
from utils.release_planner import plan_release_trajectory

def main():
    # 设置基座（机器人底座）和目标物体的位置
    base_pos = np.array([0.0, 0.0, 0.0])    # 机器人基座在世界系的坐标
    target_pos = np.array([1.0, 0.0, 0.0])    # 世界系目标位置
    release_xp = 0.5                          # 在 x'方向释放的位置
    release_z = 0.5                           # 释放高度
    launch_angle_deg = 45                     # 释放角度 45度

    q_traj, release_pos, release_dir = plan_release_trajectory(
        target_pos, release_xp, release_z, launch_angle_deg, num_steps=200
    )

    print(q_traj.shape)  # (200, 3) 


if __name__ == "__main__":
    main()
