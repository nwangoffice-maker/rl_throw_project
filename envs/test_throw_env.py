from throw_env import ThrowEnv
import time

env = ThrowEnv(render_mode=True)
obs = env.reset()

for _ in range(300):
    action = env.action_space.sample()  # 随机动作
    obs, reward, done, info = env.step(action)
    print(f"Reward: {reward:.3f}")
    time.sleep(0.01)
    if done:
        print("Episode finished!")
        break

env.close()

