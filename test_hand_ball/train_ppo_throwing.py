# train_ppo_throwing.py

import os
import gym
from stable_baselines3 import PPO
from envs.throwing_env import ThrowBallEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

class TensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TensorboardCallback, self).__init__(verbose)

    def _on_step(self) -> bool:
        self.logger.record('train/reward', self.locals['rewards'][0])
        return True

def main():
    env = ThrowBallEnv(viewer_enabled=False)

    checkpoint_callback = CheckpointCallback(
        save_freq=5000,                    # 每 5000 步保存一次模型
        save_path="./ppo_checkpoints/",   # 保存文件夹
        name_prefix="ppo_throwing",       # 保存文件前缀
        save_replay_buffer=True,
        save_vecnormalize=True
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        tensorboard_log="./ppo_throwing_tensorboard/"
    )

    model.learn(
        total_timesteps=100_000,
        callback=[TensorboardCallback(), checkpoint_callback]
    )

    model.save("./ppo_throwing_model")
    print("Model saved.")

    env.close()

if __name__ == "__main__":
    main()
