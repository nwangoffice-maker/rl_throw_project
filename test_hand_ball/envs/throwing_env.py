import os
import numpy as np
import gym
from gym import spaces
import mujoco
from mujoco import viewer

from plan_trajectory import plan_trajectory
from utils.trajectory_executor import execute_trajectory
from utils.ready_to_throw_planner import compute_ready_to_throw_qpos
from utils.pos_utils import compute_release_pos_dir_fixed_base
from utils.mj_utils import set_release_arrow_pose
from utils.release_planner import plan_release_trajectory_physics_accelerated
from utils.release_executor import execute_throw_trajectory
from ik_costs import ik_cost_xy, ik_cost_grasp, ee_height_constraint

class ThrowBallEnv(gym.Env):
    def __init__(self, model_path="panda_with_ball.xml", viewer_enabled=False):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.sim_dt = self.model.opt.timestep
        self.viewer_enabled = viewer_enabled
        self.viewer = None

        self.grasp_site_id = None
        self.target_site_id = None
        self.ball_body_id = None
        self.hand_body_id = None
        self.release_body_id = None

        self.action_space = spaces.Box(
            low=np.array([0.5, 0.2, 3]),    # x', z, 速度
            high=np.array([1.0, 1.0, 8]),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.inf, -np.inf]),
            high=np.array([np.inf, np.inf, np.inf]),
            dtype=np.float32
        )

    def reset(self):
        self.grasp_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
        self.target_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
        self.ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.hand_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.release_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "release_arrow_body")

        mujoco.mj_resetData(self.model, self.data)

        self.current_qpos = self._simulate_grasp_and_prepare()
        return self._get_obs()
    
    def _get_obs(self):
        return self.data.site_xpos[self.target_site_id].copy()

    
    def step(self, action):
        xprime, z, v_desired = action
        # xprime = 0.8
        # z = 0.5
        # v_desired = 5
        ball_pos = self.data.xpos[self.ball_body_id]
        box_pos = self.data.site_xpos[self.target_site_id]

        release_pos, release_dir = compute_release_pos_dir_fixed_base(box_pos, xprime, z, 60)
        set_release_arrow_pose(self.model, self.release_body_id, release_pos, release_dir)

        snapshot = self.save_data_snapshot()
        q_traj_throw, open_last_steps = plan_release_trajectory_physics_accelerated(
            q_init=self.current_qpos,
            release_pos=release_pos,
            release_dir=release_dir,
            model=self.model,
            data=self.data,
            grasp_site_id=self.grasp_site_id,
            steps_per_action=10,
            sim_dt=0.002,
            v_desired=v_desired
        )
        self.load_data_snapshot(snapshot)
        mujoco.mj_forward(self.model, self.data)
        execute_throw_trajectory(self.model, self.data, self.viewer if self.viewer_enabled else None, 
                                 q_traj_throw, open_last_steps=open_last_steps)
        
        # 额外模拟
        extra_sim_time = 5.0
        sim_steps = int(extra_sim_time / self.sim_dt)
        for _ in range(sim_steps):
            mujoco.mj_step(self.model, self.data)
            if self.viewer_enabled and self.viewer is not None:
                self.viewer.sync()

        # 计算奖励
        ball_final_pos = self.data.xpos[self.ball_body_id]
        target_pos = self.data.site_xpos[self.target_site_id]
        reward = -np.linalg.norm(ball_final_pos[:2] - target_pos[:2])

        done = True
        info = {'ball_final_pos': ball_final_pos.copy()}

        obs = self._get_obs()

        if self.viewer_enabled and self.viewer is not None:
            self.viewer.sync()

        return obs, reward, done, info

    def _simulate_grasp_and_prepare(self):
        ball_pos = self.data.xpos[self.ball_body_id]
        target_above = ball_pos[:2]

        initial_qpos = self.data.qpos[:7].copy()
        current_qpos = initial_qpos
        ik_qpos_above, q_traj_above = plan_trajectory(
            model=self.model, data=self.data, initial_qpos=initial_qpos,
            ik_cost_fn=lambda q: ik_cost_xy(q, self.model, self.data, self.grasp_site_id, self.hand_body_id, ball_pos, target_above),
            height_constraint_fn=lambda q: ee_height_constraint(q, self.model, self.data, self.grasp_site_id),
            steps=200, height_lower=0.1
        )
        current_qpos = q_traj_above[-1]

        target_grasp = ball_pos.copy()
        target_grasp[2] -= 0.03
        ik_qpos_grasp, q_traj_grasp = plan_trajectory(
            model=self.model, data=self.data, initial_qpos=current_qpos,
            ik_cost_fn=lambda q: ik_cost_grasp(q, self.model, self.data, self.grasp_site_id, self.hand_body_id, target_grasp),
            height_constraint_fn=lambda q: ee_height_constraint(q, self.model, self.data, self.grasp_site_id),
            steps=200, height_lower=0
        )
        current_qpos = q_traj_grasp[-1]

        box_pos = self.data.site_xpos[self.target_site_id]
        ready_qpos = compute_ready_to_throw_qpos(self.model, self.data, box_pos)
        q_traj_ready = np.linspace(current_qpos, ready_qpos[:7], 100)
        current_qpos = q_traj_ready[-1]


        self.data.qpos[:7] = initial_qpos
        if self.viewer_enabled and self.viewer is None:
            self.viewer = viewer.launch_passive(self.model, self.data)

        execute_trajectory(self.model, self.data, self.viewer if self.viewer_enabled else None,
                           q_traj_above, gripper_action=255, steps_per_action=10)
        execute_trajectory(self.model, self.data, self.viewer if self.viewer_enabled else None,
                           q_traj_grasp, gripper_action=255, steps_per_action=10)
        execute_trajectory(self.model, self.data, self.viewer if self.viewer_enabled else None,
                           q_traj = [], gripper_action=0, steps_per_action=10, gripper_close_time=10)
        execute_trajectory(self.model, self.data, self.viewer if self.viewer_enabled else None,
                           q_traj_ready, gripper_action=0, steps_per_action=10)

        return q_traj_ready[-1]
    
    def save_data_snapshot(self):
        return {
            'qpos': self.data.qpos.copy(),
            'qvel': self.data.qvel.copy(),
            'act': self.data.act.copy(),
            'ctrl': self.data.ctrl.copy()
        }

    def load_data_snapshot(self, snapshot):
        self.data.qpos[:] = snapshot['qpos']
        self.data.qvel[:] = snapshot['qvel']
        self.data.act[:] = snapshot['act']
        self.data.ctrl[:] = snapshot['ctrl']
