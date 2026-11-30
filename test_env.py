import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import numpy as np
from envs.warehouse_env import WarehouseEnv

def run_test(render_delay=0.25, max_steps=300):
    """
    Manual interactive test of the WarehouseEnv.
    Runs the environment with a random policy and renders every step.
    """

    print("\n===== WAREHOUSE ENV TEST STARTED =====\n")

    env = WarehouseEnv(render_mode="human")
    obs, info = env.reset()

    total_reward = 0.0
    carrying_status = False

    for step in range(max_steps):

        # === RANDOM POLICY (can replaced with trained model) ===
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # === Detect events ===
        if reward > 2:
            print(f"[STEP {step}] PICK or DROP event! Reward = {reward:.2f}")
        if reward < -0.5:
            print(f"[STEP {step}] Collision or wrong action. Penalty = {reward:.2f}")

        # === Print brief step info ===
        print(f"Step {step:03d} | Action: {action} | Reward: {reward:+.3f} | Total: {total_reward:+.3f}")

        # === Render ===
        env.render()
        time.sleep(render_delay)

        if terminated:
            print("\n📦  All packages delivered! Episode terminated.\n")
            break

        if truncated:
            print("\n⏳ Step limit reached. Episode truncated.\n")
            break

    print("===== FINAL RESULTS =====")
    print(f"Total Reward: {total_reward:.3f}")
    print(f"Steps Run: {step+1}")

    env.close()


if __name__ == "__main__":
    run_test()