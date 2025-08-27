import mujoco
import numpy as np

def get_ee_pos(model, data, qpos, grasp_site_id)-> np.ndarray:
    data.qpos[:7] = qpos
    mujoco.mj_forward(model, data)
    return data.site_xpos[grasp_site_id]

