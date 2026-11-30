import gymnasium as gym
import numpy as np
from envs.warehouse_env_multi import WarehouseEnvMulti


class MARLWrapper(gym.Env):

    def __init__(self):
        super().__init__()

        self.env = WarehouseEnvMulti()

        # 25 grid + battery + distance + agent_id = 28 per agent → 84 total
        self.observation_space = gym.spaces.Box(
            low=0, high=10, shape=(84,), dtype=np.float32
        )

        self.action_space = gym.spaces.MultiDiscrete([5, 5, 5])

    def reset(self, seed=None, options=None):
        obs, _ = self.env.reset()
        return self._flatten_obs(obs), {}

    def step(self, action):

        actions = {}
        for i, agent in enumerate(self.env.agents):
            actions[agent] = action[i]

        obs, rewards, done, truncated, _ = self.env.step(actions)

        total_reward = sum(rewards.values())

        return self._flatten_obs(obs), total_reward, done, truncated, {}

    def _flatten_obs(self, obs):

        flat = []

        for i, agent in enumerate(self.env.agents):

            r, c = self.env.robot_positions[agent]

            patch = obs.get(agent, np.zeros((5, 5))).flatten()

            dr, dc = self.env.delivery_pos
            dist = abs(r - dr) + abs(c - dc)

            battery = self.env.battery[agent] / 100.0
            agent_id = i / len(self.env.agents)

            flat.extend(patch)
            flat.extend([battery, dist / 30.0, agent_id])

        return np.array(flat, dtype=np.float32)