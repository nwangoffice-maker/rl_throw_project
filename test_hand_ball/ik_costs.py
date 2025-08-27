import numpy as np
import mujoco

# IK 代价函数
def ik_cost_xy(qpos, model, data, grasp_site_id, hand_body_id, ball_pos, target_above, ):
    data.qpos[:7] = qpos
    mujoco.mj_forward(model, data)
    ee_pos = data.site_xpos[grasp_site_id]
    pos_err = np.linalg.norm(ee_pos[:2] - target_above)

    link6_R = data.xmat[hand_body_id].reshape(3,3)
    z_axis  = link6_R[:, 2]                  # world frame 中 link6 的局部 Z
    target = np.array([0,0,-1])
    cosine = np.dot(z_axis, target)
    cosine = np.clip(cosine, -1.0, +1.0)
    angle_error = np.arccos(cosine)
     # ori_err = np.linalg.norm(z_axis - np.array([0,0,-1]))

    hand_x_axis = data.xmat[hand_body_id, 0:3]
    finger_vector = hand_x_axis / np.linalg.norm(hand_x_axis)

    ball_vector = ball_pos - np.array([0, 0, 0])  # 假设基座在世界原点
    ball_vector /= np.linalg.norm(ball_vector)        # 单位向量

    # 两个向量的内积
    cos_theta = np.dot(finger_vector, ball_vector)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    perpendicular_error = 1 - cos_theta**2  # 越接近0越好

    return pos_err + 1 * angle_error + 1 * perpendicular_error

def ee_height_constraint(qpos, model, data, grasp_site_id):
    data.qpos[:7] = qpos
    mujoco.mj_forward(model, data)
    ee_pos = data.site_xpos[grasp_site_id]
    return ee_pos[2]  # 末端 Z 高度

def ik_cost_grasp(qpos, model, data, grasp_site_id, hand_body_id, target_grasp, ):
    data.qpos[:7] = qpos
    mujoco.mj_forward(model, data)
    ee_pos = data.site_xpos[grasp_site_id]
    pos_err = np.linalg.norm(ee_pos - target_grasp)

    link6_R = data.xmat[hand_body_id].reshape(3,3)
    z_axis  = link6_R[:, 2]                  # world frame 中 link6 的局部 Z
    target = np.array([0,0,-1])
    cosine = np.dot(z_axis, target)
    cosine = np.clip(cosine, -1.0, +1.0)
    angle_error = np.arccos(cosine)

     # ori_err = np.linalg.norm(z_axis - np.array([0,0,-1]))

    return pos_err + 0.1 * angle_error

