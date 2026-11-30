import sys
import os

# 🔧 Make project root importable
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.warehouse_env_multi import WarehouseEnvMulti


# -------------------------------------------------
# 🔥 MARL WRAPPER (CTDE - Shared Policy)
# -------------------------------------------------
class MARLWrapper(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super().__init__()

        self.env = WarehouseEnvMulti()
        self.agents = self.env.agents
        self.current_agent_idx = 0

        # --- 🔥 IMPORTANT ---
        # We convert each agent observation into a fixed-size vector
        # Adjust size if your observation changes
        self.obs_size = 25  # assuming 5x5 local grid

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_size,),
            dtype=np.float32
        )

        # 5 actions (up/down/left/right/stay)
        self.action_space = spaces.Discrete(5)

    # -------------------------------------------------
    # Convert observation to flat vector
    # -------------------------------------------------
    def _process_obs(self, obs):
        if isinstance(obs, np.ndarray):
            return obs.flatten().astype(np.float32)

        # If dict → flatten values
        if isinstance(obs, dict):
            vals = []
            for v in obs.values():
                if isinstance(v, np.ndarray):
                    vals.extend(v.flatten())
                else:
                    vals.append(v)
            return np.array(vals, dtype=np.float32)

        return np.zeros(self.obs_size, dtype=np.float32)

    # -------------------------------------------------
    def reset(self, seed=None, options=None):
        obs, _ = self.env.reset()

        self.current_agent_idx = 0
        agent = self.agents[self.current_agent_idx]

        return self._process_obs(obs.get(agent, np.zeros((5,5)))), {}

    # -------------------------------------------------
    def step(self, action):

        # Same action applied to all agents (shared policy training)
        actions = {agent: action for agent in self.agents}

        obs, rewards, done, truncated, _ = self.env.step(actions)

        # Average reward (team objective)
        reward = np.mean(list(rewards.values()))

        # Cycle through agents (important for learning diversity)
        self.current_agent_idx = (self.current_agent_idx + 1) % len(self.agents)
        agent = self.agents[self.current_agent_idx]

        next_obs = self._process_obs(obs.get(agent, np.zeros((5,5))))

        done = done or truncated

        return next_obs, reward, done, False, {}

    # -------------------------------------------------
    def render(self):
        self.env.render()


# -------------------------------------------------
# 🚀 TRAINING
# -------------------------------------------------
def main():

    print("🚀 Starting MARL (CTDE) Training...")

    env = DummyVecEnv([lambda: MARLWrapper()])

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        gamma=0.99
    )

    model.learn(total_timesteps=300000)

    os.makedirs("results", exist_ok=True)
    model.save("results/ppo_marl_shared")

    print("✅ Training Complete!")


if __name__ == "__main__":
    main()