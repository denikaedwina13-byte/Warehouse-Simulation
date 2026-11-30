import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.warehouse_env_multi import WarehouseEnvMulti
import numpy as np
import time

env = WarehouseEnvMulti(render_mode="human")

obs, info = env.reset()

print("Robots spawned:", env.robot_positions)

for step in range(200):

    action = np.random.randint(0,7)

    obs, reward, terminated, truncated, info = env.step(action)

    env.render()

    time.sleep(0.1)

    if terminated or truncated:
        break

env.close()