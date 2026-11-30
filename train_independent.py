import os
import sys

# Add project root to Python path so "envs" can be imported
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from envs import WarehouseEnv
from stable_baselines3 import PPO


def main():
    print("Initializing environment...")
    env = WarehouseEnv()  # single-robot env
    print("Environment ready. Creating PPO model...")

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        batch_size=64,
        learning_rate=3e-4,
        n_steps=512,
        gamma=0.99,
    )

    print("Starting training...")
    model.learn(total_timesteps=20_000)

    # Make sure results dir exists
    results_dir = os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    model_path = os.path.join(results_dir, "ppo_single_robot")
    print(f"Training complete. Saving model to: {model_path}")
    model.save(model_path)
    print("Model saved successfully!")


if __name__ == "__main__":
    main()