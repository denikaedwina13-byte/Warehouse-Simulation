import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.warehouse_env_multi import WarehouseEnvMulti
from stable_baselines3 import PPO
import numpy as np


# -----------------------------------
# TRAIN ONE ROBOT AT A TIME
# -----------------------------------

def train_robot(robot_id):

    print("\n==============================")
    print("Training", robot_id)
    print("==============================")

    env = WarehouseEnvMulti(render_mode=None)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=1024,
        batch_size=64
    )

    total_timesteps = 300000

    obs, _ = env.reset()

    for step in range(total_timesteps):

        action, _ = model.predict(obs[robot_id])

        actions = {agent: 0 for agent in env.agents}
        actions[robot_id] = action

        obs, rewards, terminated, truncated, _ = env.step(actions)

        if terminated or truncated:
            obs, _ = env.reset()

    model.save(f"results/ppo_{robot_id}")

    print(robot_id, "training finished")


# -----------------------------------
# MAIN
# -----------------------------------

robots = ["robot_0", "robot_1", "robot_2"]

for robot in robots:
    train_robot(robot)


print("\nALL ROBOTS TRAINED")