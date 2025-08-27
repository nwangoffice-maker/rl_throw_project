import mujoco
import numpy as np

def draw_release_marker(model, data, release_pos, release_dir):
    # 添加小球（release点）
    mujoco.mjv_addMarker(
        scn = data.scn,
        model = model,
        data = data,
        type = mujoco.mjtGeom.mjGEOM_SPHERE,
        size = np.array([0.02, 0.02, 0.02]),
        pos = release_pos,
        mat = np.eye(3).flatten(),
        rgba = np.array([1.0, 0.0, 0.0, 1.0])
    )

    # 添加箭头（release方向）
    mujoco.mjv_addMarker(
        scn = data.scn,
        model = model,
        data = data,
        type = mujoco.mjtGeom.mjGEOM_ARROW,
        size = np.array([0.005, 0.005, 0.2]),  # 后面是箭头长度
        pos = release_pos,
        mat = np.eye(3).flatten(),
        rgba = np.array([0.0, 0.0, 1.0, 1.0]),
        dir = release_dir
    )
