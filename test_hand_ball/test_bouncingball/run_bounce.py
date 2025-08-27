import mujoco
import mujoco.viewer
from mujoco import mj_step, mj_name2id, mjtObj
import time
import test_bouncingball.run_bounce

# --- 加载模型 ---
model = mujoco.MjModel.from_xml_path("bounce_force.xml")
data = mujoco.MjData(model)

# --- 查找 ID ---
ball_body_id = mj_name2id(model, mjtObj.mjOBJ_BODY, "ball")
ball_geom_id = mj_name2id(model, mjtObj.mjOBJ_GEOM, "ball_geom")
ground_geom_id = mj_name2id(model, mjtObj.mjOBJ_GEOM, "ground")

# --- 参数 ---
n_steps = int(5.0 / model.opt.timestep)
RESTITUTION = 0.8  # 反弹系数
JUMP_HEIGHT = 0.001  # 每次抬高1mm避免再碰撞
dt = model.opt.timestep

# --- 状态控制 ---
pending_modify = False
impact_vz = 0.0

# --- 打开 Viewer ---
with mujoco.viewer.launch_passive(model, data) as viewer:
    data.qvel[0] = 1.0
    for _ in range(n_steps):

        if pending_modify:
            # 修改速度
            data.qvel[2] = -RESTITUTION * impact_vz   # qvel 里 z 方向一般是索引2
            data.qpos[2] += JUMP_HEIGHT               # 把位置抬高一点
            mujoco.mj_forward(model, data)            # 更新推导量
            pending_modify = False

        else:
            mj_step(model, data)

        time.sleep(dt)

        # 碰撞检测
        for i in range(data.ncon):
            c = data.contact[i]
            if (c.geom1 == ball_geom_id and c.geom2 == ground_geom_id) or \
               (c.geom2 == ball_geom_id and c.geom1 == ground_geom_id):
                vz = data.cvel[ball_body_id, 5]
                if vz < 0:
                    impact_vz = vz
                    pending_modify = True

        # 打印
        t = data.time
        height = data.xipos[ball_body_id, 2]
        vz = data.cvel[ball_body_id, 5]
        print(f"t={t:.3f}s, height={height:.4f}m, vz={vz:.4f}m/s")

        viewer.sync()
