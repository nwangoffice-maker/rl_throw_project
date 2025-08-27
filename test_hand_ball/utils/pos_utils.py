import numpy as np

def compute_release_pos_dir_fixed_base(target_pos, xprime, z, launch_angle_deg):
    """
    假设 base_pos = (0,0,0)，根据 x'z 平面上的坐标和倾角，计算 release_pos 和 release_dir。

    Args:
        target_pos: np.ndarray shape=(3,), 目标点坐标
        xprime: float, 在x'轴方向的位置
        z: float, 高度
        launch_angle_deg: float, 释放方向与x'轴的夹角，单位度

    Returns:
        release_pos: np.ndarray shape=(3,)
        release_dir: np.ndarray shape=(3,), 单位向量
    """
    base_pos = np.zeros(3)  # 固定 base_pos 为 (0,0,0)

    xprime_axis = target_pos - base_pos
    xprime_axis[2] = 0  # 忽略z方向，只考虑x'y平面方向
    xprime_axis /= np.linalg.norm(xprime_axis)

    z_axis = np.array([0, 0, 1])
    yprime_axis = np.cross(z_axis, xprime_axis)  # (虽然这次用不到)

    # 计算释放位置
    release_pos = base_pos + xprime * xprime_axis + z * z_axis

    # 计算释放方向（在 x'z 平面内）
    theta = np.deg2rad(launch_angle_deg)
    dir_in_plane = np.cos(theta) * xprime_axis + np.sin(theta) * z_axis
    release_dir = dir_in_plane / np.linalg.norm(dir_in_plane)

    return release_pos, release_dir
