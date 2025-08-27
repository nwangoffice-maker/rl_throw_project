import numpy as np
import mujoco
import mujoco.viewer
from scipy.optimize import minimize, Bounds, NonlinearConstraint
import time

# 加载模型
model = mujoco.MjModel.from_xml_path("panda_with_ball.xml")
data = mujoco.MjData(model)

# ✅ 先设置为 home 状态（来自 keyframe）
home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
mujoco.mj_resetDataKeyframe(model, data, home_id)

# 获取 grasp site 和 ball 的 ID
grasp_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
hand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

# 小球上方目标位置
mujoco.mj_forward(model, data)
ball_pos = data.xpos[ball_body_id]
target_above = ball_pos[:2]

# IK 代价函数
def ik_cost(qpos):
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

    return pos_err + 1 * angle_error

def ee_height_constraint(qpos):
    data.qpos[:7] = qpos
    mujoco.mj_forward(model, data)
    ee_pos = data.site_xpos[grasp_site_id]
    return ee_pos[2]  # 末端 Z 高度

# 设置高度约束：ee 的高度 >= 0.1（你可以根据需要调整这个阈值）
height_constraint = NonlinearConstraint(ee_height_constraint, 0.1, np.inf)

# ✅ 获取当前初始状态（home）
initial_qpos = data.qpos[:7].copy()

# 求解 IK
result = minimize(
    ik_cost,
    initial_qpos,
    method="SLSQP",  # SLSQP 支持非线性约束
    constraints=[height_constraint]
)
ik_qpos = result.x
print("IK result:", ik_qpos)

data.qpos[:7] = ik_qpos
mujoco.mj_forward(model, data)
ee_pos = data.site_xpos[grasp_site_id]
ee_rot = data.site_xmat[grasp_site_id].reshape(3, 3)

print("IK result:", ik_qpos)
print("EE position under IK result:", ee_pos)
print("EE z-axis (should point down):", ee_rot[:, 2])

# 插值生成轨迹
steps = 200
q_traj = np.linspace(initial_qpos, ik_qpos, steps)

data.qpos[:7] = initial_qpos

# 执行动画


viewer = mujoco.viewer.launch_passive(model, data)

sim_dt = model.opt.timestep  # 每一步的仿真时间，默认 0.002
duration_per_action = 0.02   # 每个控制点保持 0.02 秒
steps_per_action = int(duration_per_action / sim_dt)

step_index = 0
while viewer.is_running() and step_index < len(q_traj):
    data.ctrl[:7] = q_traj[step_index]
    for _ in range(steps_per_action):
        mujoco.mj_step(model, data)
        hand_R = data.xmat[hand_body_id].reshape(3,3)
        z_axis  = hand_R[:, 2]
        ee_pos = data.site_xpos[grasp_site_id]
        print("hand z axis: ", z_axis, "grasp site position: ", ee_pos, "ball position: ", ball_pos)
        viewer.sync()  # 让 viewer 同步仿真状态

    step_index += 1

print("轨迹播放完成")

# 播放完后保持 viewer 打开
while viewer.is_running():
    mujoco.mj_step(model, data)
    viewer.sync()
