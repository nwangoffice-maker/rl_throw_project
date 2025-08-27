import time
import numpy as np
from envs.throw_env import ThrowEnv

def main():
    env = ThrowEnv(render_mode=True)
    obs, info = env.reset()

    print("Initial joint positions:", obs[:2])
    print("Ball pos:", obs[-3:])

    for i in range(500):
        # 强一点的正弦控制，0.8 幅值；第三个是 release=0
        joint_velocity = np.array([0.8 * np.sin(0.01 * i), 0.8 * np.cos(0.01 * i)])
        release_signal = 0.0
        action = np.concatenate([joint_velocity, [release_signal]])

        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        print(f"step {i} | joint_vel: {joint_velocity} | reward: {reward:.3f}")
        time.sleep(0.01)

        if terminated or truncated:
            break

    env.close()

if __name__ == "__main__":
    main()

