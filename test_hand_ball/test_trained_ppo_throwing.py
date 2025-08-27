# test_trained_ppo_throwing.py

import time
import numpy as np
from stable_baselines3 import PPO
from envs.throwing_env import ThrowBallEnv

def main():
    # 加载环境
    env = ThrowBallEnv(viewer_enabled=True)  # 打开viewer方便可视化

    # 加载模型
    model = PPO.load("./ppo_throwing_model", env=env)

    obs = env.reset()

    for i in range(10):  # 让机器人扔10次
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)

        print(f"[{i}] Reward: {reward:.4f}, Info: {info}")

        if done:
            obs = env.reset()
        time.sleep(1.0)  # 每次之间暂停一下，让viewer可以看到动作

    env.close()

if __name__ == "__main__":
    main()
