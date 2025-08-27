import numpy as np
import mujoco
import mujoco.viewer
from scipy.optimize import minimize, Bounds, NonlinearConstraint
import time
from plan_trajectory import plan_trajectory
from get_ee_pos import get_ee_pos
from utils.trajectory_executor import execute_trajectory
from ik_costs import ik_cost_xy, ik_cost_grasp, ee_height_constraint
from utils.ready_to_throw_planner import compute_ready_to_throw_qpos
from utils.mj_utils import set_release_arrow_pose
from utils.pos_utils import compute_release_pos_dir_fixed_base
from utils.release_planner import plan_release_trajectory_physics_accelerated
from utils.release_executor import execute_throw_trajectory


# 加载模型
model = mujoco.MjModel.from_xml_path("panda_with_ball.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# ✅ 先设置为 home 状态（来自 keyframe）
# home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
# mujoco.mj_resetDataKeyframe(model, data, home_id)

# 获取 grasp site 和 ball 的 ID
grasp_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
target_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
ball_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
hand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
fingerleft_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
fingerright_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
release_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "release_arrow_body")

mujoco.mj_forward(model, data)
ball_pos = data.xpos[ball_body_id]
box_pos = data.site_xpos[target_site_id]

# 1. Move the Gripper above the ball
target_above = ball_pos.copy()[:2]
initial_qpos = data.qpos[:7].copy()
current_qpos = initial_qpos

ik_qpos_above, q_traj_above = plan_trajectory(
    model=model,
    data=data,
    initial_qpos=initial_qpos,
    ik_cost_fn=lambda q: ik_cost_xy(q, model, data, grasp_site_id, hand_body_id, ball_pos, target_above),
    height_constraint_fn=lambda q: ee_height_constraint(q, model, data, grasp_site_id),
    steps=200,
    height_lower=0.1,
)
current_qpos = q_traj_above[-1]

# 2. Move the Gripper downward and catch the ball
target_grasp = ball_pos.copy()
target_grasp[2] -= 0.03

ik_qpos_grasp, q_traj_grasp = plan_trajectory(
    model=model,
    data=data,
    initial_qpos=current_qpos,
    ik_cost_fn=lambda q: ik_cost_grasp(q, model, data, grasp_site_id, hand_body_id, target_grasp),
    height_constraint_fn=lambda q: ee_height_constraint(q, model, data, grasp_site_id),
    steps=200,
    height_lower=0,
)
current_qpos = q_traj_grasp[-1]

# 3. Move the Gripper with the ball upward and toward the target_site
ready_qpos = compute_ready_to_throw_qpos(model, data, box_pos)
q_traj_ready = np.linspace(data.qpos[:7], ready_qpos[:7], 100)
current_qpos = q_traj_ready[-1]

data.qpos[:7] = initial_qpos
viewer = mujoco.viewer.launch_passive(model, data)


sim_dt = model.opt.timestep  # 每一步的仿真时间，默认 0.002
duration_per_action = 0.02   # 每个控制点保持 0.02 秒
steps_per_action = int(duration_per_action / sim_dt)

xprime = 0.8                        # 沿 base→target 方向走 0.8m
z = 0.5                              # 高度 0.5m
launch_angle_deg = 60                # 释放方向45度向上倾斜

release_pos, release_dir = compute_release_pos_dir_fixed_base(box_pos, xprime, z, launch_angle_deg)
set_release_arrow_pose(model, release_body_id, release_pos, release_dir)

# q_traj_throw = plan_release_trajectory_to_release_pose(
#     qpos_init=current_qpos,
#     release_pos=release_pos,
#     release_dir=release_dir,
#     model=model,
#     data=data,
#     grasp_site_id=grasp_site_id,
#     steps=50
# )

# q_traj_throw, open_last_steps = plan_release_trajectory_to_release_pose(
#     q_init=current_qpos,
#     release_pos=release_pos,
#     release_dir=release_dir,
#     model=model,
#     data=data,
#     grasp_site_id=grasp_site_id,
#     steps=50,
#     v_desired=3.0,
# )

q_traj_throw, open_last_steps = plan_release_trajectory_physics_accelerated(
    q_init=current_qpos,
    release_pos=release_pos,
    release_dir=release_dir,
    model=model,
    data=data,
    grasp_site_id=grasp_site_id,
    steps_per_action=10,
    sim_dt=0.002,
    v_desired=5.0
)

# 执行

# 手动刷新模型（关键步骤！！）
mujoco.mj_forward(model, data)
viewer.sync()

execute_trajectory(model, data, viewer, q_traj_above, gripper_action=255, steps_per_action=10)
execute_trajectory(model, data, viewer, q_traj_grasp, gripper_action=255, steps_per_action=10)
execute_trajectory(model, data, viewer, q_traj=[], gripper_action=0, steps_per_action=10, gripper_close_time=10)
execute_trajectory(model, data, viewer, q_traj_ready, gripper_action=0, steps_per_action=10)
execute_throw_trajectory(
    model, data, viewer,
    q_traj_throw,
    open_last_steps=open_last_steps,
)

print("轨迹播放完成")

# 播放完后保持 viewer 打开
while viewer.is_running():
    mujoco.mj_step(model, data)
    viewer.sync()
