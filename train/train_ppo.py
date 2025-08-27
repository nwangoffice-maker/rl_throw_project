import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gymnasium as gym
from gymnasium import spaces

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from envs.throw_env import ThrowEnv

# Create output directory
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Wrap environment
def make_env():
    env = ThrowEnv(render_mode=False)
    env = Monitor(env, filename="logs/")  # record episode reward
    return env

env = DummyVecEnv([make_env])

# Check environment
check_env(env.envs[0], warn=True)

# Initialize PPO agent
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log="logs/tensorboard/",
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    device="auto"
)

# Train
model.learn(total_timesteps=500_000)

# Save model
model.save("models/ppo_throw")

print("\n✅ Training complete. Model saved at models/ppo_throw")

