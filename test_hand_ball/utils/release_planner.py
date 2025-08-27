# import mujoco
# import numpy as np
# from scipy.optimize import minimize

# def plan_release_trajectory_to_release_pose(qpos_init, release_pos, release_dir, model, data, grasp_site_id, steps=50):
#     """
#     规划控制量2/4/6，使 EE 在 release_pos 处，并且 x轴/y轴 对齐 release_dir。
    
#     Args:
#         qpos_init: 初始关节角（7维）
#         release_pos: 期望释放位置 (3维)
#         release_dir: 期望释放方向 (3维)
#         model, data: MuJoCo模型和数据
#         grasp_site_id: EE的site id
#         steps: 插值步数
        
#     Returns:
#         q_traj: 插值后的7维关节轨迹
#     """
#     def cost(q_partial):
#         # 把 partial q (q2,q4,q6) 填回完整的 qpos
#         q_full = qpos_init.copy()
#         q_full[[1,3,5]] = q_partial

#         # 正向运动学
#         data.qpos[:7] = q_full
#         mujoco.mj_forward(model, data)

#         ee_pos = data.site_xpos[grasp_site_id]
#         ee_mat = data.site_xmat[grasp_site_id].reshape(3,3)
#         ee_xaxis = ee_mat[:,0]  # 取x轴方向
#         # ee_yaxis = ee_mat[:,1]  # 如果要用y轴，改这里
        
#         pos_error = np.linalg.norm(ee_pos - release_pos)

#         dir_error = 1 - np.dot(ee_xaxis, release_dir)  # cos(夹角)越接近1越好

#         total_cost = pos_error + 0.5 * dir_error  # 权重可以调

#         return total_cost

#     # 初始猜测
#     q_init_partial = qpos_init[[1,3,5]]

#     # 优化
#     result = minimize(cost, q_init_partial, method='SLSQP')

#     q_solution_partial = result.x

#     # 生成完整qpos
#     q_solution_full = qpos_init.copy()
#     q_solution_full[[1,3,5]] = q_solution_partial

#     # 插值轨迹
#     q_traj = np.linspace(qpos_init, q_solution_full, steps)

#     return q_traj


# import mujoco
# import numpy as np
# from scipy.optimize import minimize

# def plan_release_trajectory_to_release_pose(q_init, release_pos, release_dir, model, data, grasp_site_id, steps=50, v_desired=3.0, total_time=0.5):
#     """
#     给定初始关节状态、目标释放位置和释放方向，规划轨迹并输出倒数第几步松开gripper。
    
#     返回：
#     - q_traj: (steps,7)关节轨迹
#     - open_last_steps: 倒数第几步松开gripper
#     """
#     def cost(q):
#         data.qpos[:7] = q
#         mujoco.mj_forward(model, data)
#         ee_pos = data.site_xpos[grasp_site_id]
#         ee_xaxis = data.site_xmat[grasp_site_id].reshape(3, 3)[:, 0]

#         pos_error = np.linalg.norm(ee_pos - release_pos)
#         dir_cos = np.clip(np.dot(ee_xaxis, release_dir), -1.0, 1.0)
#         dir_error = np.arccos(dir_cos)

#         return pos_error + 0.5 * dir_error

#     def optimize_partial(q_init):
#         q_partial_init = q_init[[1,3,5]]
        
#         def partial_cost(q_partial):
#             q_full = q_init.copy()
#             q_full[[1,3,5]] = q_partial
#             return cost(q_full)

#         result = minimize(partial_cost, q_partial_init, method='SLSQP')
#         q_full = q_init.copy()
#         q_full[[1,3,5]] = result.x
#         return q_full

#     q_target = optimize_partial(q_init)

#     # 插值轨迹
#     q_traj = np.linspace(q_init, q_target, steps)

#     # 重新计算位移和速度
#     start_pos = forward_kinematics(q_init, model, data, grasp_site_id)
#     move_distance = np.linalg.norm(release_pos - start_pos)
#     v_total = move_distance / total_time

#     # 判断v_total和v_desired关系
#     if v_total <= v_desired:
#         # 说明总速度太慢，直接在最后几步释放
#         open_last_steps = 2
#     else:
#         proportion = v_desired / v_total
#         release_step = int(steps * (1 - proportion))
#         release_step = np.clip(release_step, 0, steps-2)  # 至少保留2步来插值
#         open_last_steps = steps - release_step

#     return q_traj, open_last_steps

# def forward_kinematics(q, model, data, grasp_site_id):
#     data.qpos[:7] = q
#     mujoco.mj_forward(model, data)
#     ee_pos = data.site_xpos[grasp_site_id]
#     return ee_pos

import numpy as np
import mujoco
from scipy.optimize import minimize

def plan_release_trajectory_physics_accelerated(q_init, release_pos, release_dir, model, data, grasp_site_id, *,
                                                 steps_per_action=10, sim_dt=0.002, v_desired=3.0,
                                                 alpha_resolution=1e-4):
    """
    高保真物理一致性释放轨迹规划器：线性插值q，沿轨迹积分计算加速度，合理分配采样点。

    Args:
        q_init: 初始关节角 (7,)
        release_pos: 释放位置 (3,)
        release_dir: 释放方向 (单位向量) (3,)
        model, data: Mujoco模型与数据
        grasp_site_id: 夹爪site id
        steps_per_action: 每个q点执行多少仿真步
        sim_dt: 单步仿真时间
        v_desired: 希望释放时末端速度 (m/s)
        alpha_resolution: alpha插值精度

    Returns:
        q_traj: (N,7) 关节轨迹
        open_last_steps: 最后多少步时松开夹爪
    """

    # --- Step 1: 先优化出q_target ---
    def cost(q):
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        ee_pos = data.site_xpos[grasp_site_id]
        ee_xaxis = data.site_xmat[grasp_site_id].reshape(3,3)[:,0]

        pos_error = np.linalg.norm(ee_pos - release_pos)
        dir_cos = np.clip(np.dot(ee_xaxis, release_dir), -1.0, 1.0)
        dir_error = np.arccos(dir_cos)

        return pos_error + 0.5 * dir_error

    def optimize_partial(q_init):
        q_partial_init = q_init[[1,3,5]]
        def partial_cost(q_partial):
            q_full = q_init.copy()
            q_full[[1,3,5]] = q_partial
            return cost(q_full)

        result = minimize(partial_cost, q_partial_init, method='SLSQP')
        q_full = q_init.copy()
        q_full[[1,3,5]] = result.x
        return q_full

    q_target = optimize_partial(q_init)

    # --- Step 2: 沿轨迹积分s ---
    alphas = np.arange(0, 1+alpha_resolution, alpha_resolution)
    qs = (1 - alphas[:,None]) * q_init[None,:] + alphas[:,None] * q_target[None,:]

    ee_positions = []
    for q in qs:
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        ee_positions.append(data.site_xpos[grasp_site_id].copy())
    ee_positions = np.array(ee_positions)

    s_total = np.sum(np.linalg.norm(np.diff(ee_positions, axis=0), axis=1))

    # --- Step 3: 根据s_total, v_desired求a和T ---
    a = v_desired**2 / (2 * s_total)
    T = v_desired / a
    dt_action = steps_per_action * sim_dt

    # --- Step 4: 根据物理推轨迹 ---
    q_traj = []
    v_now = 0.0
    s_now = 0.0
    alpha_idx = 0
    last_pos = ee_positions[0]

    while alpha_idx < len(alphas)-1:
        # 每一个动作的位移增量
        ds = v_now * dt_action + 0.5 * a * dt_action**2

        # 从当前alpha出发，找一个新的alpha，使得位移是ds
        s_accum = 0.0
        next_idx = alpha_idx
        while next_idx < len(alphas)-1:
            delta = np.linalg.norm(ee_positions[next_idx+1] - ee_positions[next_idx])
            s_accum += delta
            if s_accum >= ds:
                break
            next_idx += 1

        if next_idx == alpha_idx:
            # 已经到头了
            break

        alpha_idx = next_idx
        alpha = alphas[alpha_idx]
        q_new = (1-alpha) * q_init + alpha * q_target
        q_traj.append(q_new)

        # 更新状态
        s_now += ds
        v_now += a * dt_action

        if v_now > v_desired:
            v_now = v_desired

    # --- Step 5: 返回 ---
    q_traj = np.array(q_traj)
    open_last_steps = 1  # 最后一步释放

    return q_traj, open_last_steps


# ===== 小工具函数（必要） =====
def forward_kinematics(q, model, data, grasp_site_id):
    data.qpos[:7] = q
    mujoco.mj_forward(model, data)
    return data.site_xpos[grasp_site_id]
