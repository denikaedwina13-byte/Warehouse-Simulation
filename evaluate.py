import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from envs import WarehouseEnv
from stable_baselines3 import PPO
import time


def run():
    env = WarehouseEnv(render_mode="human")
    model_path = os.path.join(ROOT, "results", "ppo_single_robot.zip")
    model = PPO.load(model_path)

    obs, info = env.reset()
    for _ in range(300):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        time.sleep(0.05)

        if terminated or truncated:
            obs, info = env.reset()

    env.close()


if __name__ == "__main__":
    run()