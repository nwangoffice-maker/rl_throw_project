import time
import numpy as np
from stable_baselines3 import PPO
from envs.throw_env import ThrowEnv

# Load trained PPO model
model = PPO.load("models/ppo_throw")

# Create environment with rendering enabled
env = ThrowEnv(render_mode=True)
obs, _ = env.reset()

total_reward = 0
for step in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)
    total_reward += reward

    env.render()
    time.sleep(0.01)  # slow down for visualization

    if terminated or truncated:
        print(f"Episode finished after {step+1} steps with total reward: {total_reward:.3f}")
        time.sleep(2)  # 保留 GUI 两秒
        break


env.close()

