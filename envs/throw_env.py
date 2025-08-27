import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer
import time

class ThrowEnv(gym.Env):
    def __init__(self, model_path="mujoco_models/arm_throw.xml", render_mode=False):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.viewer = None

        # Environment settings
        self.time_step = 0.002
        self.max_steps = 200
        self.step_ctr = 0

        # Observation space: joint pos (2) + joint vel (2) + ball pos (3)
        obs_high = np.array([np.pi, np.pi, 10, 10, 10, 10, 10], dtype=np.float32)
        self.observation_space = spaces.Box(-obs_high, obs_high)

        # Action space: joint velocities
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Useful IDs
        self.joint_names = ["joint1", "joint2"]
        self.ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.goal_pos = np.array([1.0, 0.0, 0.03])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.data = mujoco.MjData(self.model)
        self.step_ctr = 0

        # Reset joint
        self.data.qpos[:2] = np.random.uniform(-0.1, 0.1, size=2)
        self.data.qvel[:] = 0.0

        # Reset ball
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        ball_qpos_addr = self.model.jnt_qposadr[joint_id]
        self.data.qpos[ball_qpos_addr:ball_qpos_addr+7] = np.array([0.6, 0, 0, 1, 0, 0, 0])
        self.data.qvel[ball_qpos_addr:ball_qpos_addr+6] = 0.0

        obs = self._get_obs()
        return obs, {}  # gymnasium expects (obs, info)


    def _get_obs(self):
        joint_pos = self.data.qpos[:2]
        joint_vel = self.data.qvel[:2]
        ball_pos = self.data.xpos[self.ball_body_id]
        return np.concatenate([joint_pos, joint_vel, ball_pos]).astype(np.float32)


    def step(self, action):
        action = np.clip(action, -1.0, 1.0)

        for i, name in enumerate(self.joint_names):
            self.data.ctrl[i] = action[i]

        mujoco.mj_step(self.model, self.data)
        self.step_ctr += 1

        obs = self._get_obs()
        ball_pos = self.data.xpos[self.ball_body_id]
        dist_to_goal = np.linalg.norm(ball_pos[:2] - self.goal_pos[:2])

        reward = -dist_to_goal

        # 鼓励小球飞起来
        reward += 0.1 * ball_pos[2]

        # 命中目标加分
        if dist_to_goal < 0.1 and ball_pos[2] < 0.05:
            reward += 5.0

        terminated = False  # 或者只在 step >= max_steps 时才终止
        truncated = bool(self.step_ctr >= self.max_steps)


        return obs, reward, terminated, truncated, {}


    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()


    def close(self):
        if self.viewer is not None:
            self.viewer.close()

