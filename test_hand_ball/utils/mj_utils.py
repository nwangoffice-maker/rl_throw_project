import numpy as np
import mujoco

def set_release_arrow_pose(model, release_body_id, release_pos, release_dir, half_length=0.1):
    """
    设置释放箭头的位置和姿态。
    
    Args:
        model: mujoco.MjModel
        release_body_id: int，释放箭头的body id
        release_pos: np.ndarray, shape=(3,)
        release_dir: np.ndarray, shape=(3,)
        half_length: float, capsule的一半长度，默认0.1
    """
    release_dir = release_dir / np.linalg.norm(release_dir)

    z_axis = release_dir
    x_axis = np.array([1, 0, 0]) if abs(z_axis[0]) < 0.9 else np.array([0, 1, 0])
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    R = np.column_stack((x_axis, y_axis, z_axis))

    geom_center = release_pos + half_length * release_dir

    model.body_pos[release_body_id] = geom_center
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    model.body_quat[release_body_id] = quat
