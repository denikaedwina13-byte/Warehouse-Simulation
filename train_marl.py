from stable_baselines3 import PPO
from marl_wrapper import MARLWrapper

env = MARLWrapper()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0001,
    n_steps=1024,
    batch_size=64,
    gamma=0.99
)

model.learn(total_timesteps=150000)

model.save("marl_model")

print("✅ Training Complete")