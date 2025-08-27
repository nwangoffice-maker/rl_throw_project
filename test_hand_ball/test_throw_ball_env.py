# test_throw_ball_env.py

import gym
import numpy as np
from envs.throwing_env import ThrowBallEnv

def test_throw_ball_env():
    # 创建环境
    env = ThrowBallEnv(viewer_enabled=True)

    # 重置环境（自动完成小球抓取和准备）
    obs = env.reset()
    print("Environment reset successfully.")
    print("Initial observation:", obs)

    # 随便采样一个动作 (action空间就是 [x', z, angle])
    random_action = env.action_space.sample()
    print("Sampled random action:", random_action)

    # 执行一步
    next_obs, reward, done, info = env.step(random_action)
    print("After step:")
    print("Next observation:", next_obs)
    print("Reward:", reward)
    print("Done:", done)
    print("Info:", info)

    # 环境关闭
    env.close()

if __name__ == "__main__":
    test_throw_ball_env()
