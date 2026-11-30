import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.warehouse_env_multi import WarehouseEnvMulti
from tabulate import tabulate
import numpy as np


def main():

    print("\n🚀 Running Warehouse Simulation (Stable + Smart)...\n")

    env = WarehouseEnvMulti()

    obs, _ = env.reset()

    step = 0

    while True:

        # ✅ No model needed anymore
        # Environment handles decisions internally
        actions = {agent: 0 for agent in env.agents}

        obs, rewards, terminated, truncated, _ = env.step(actions)

        env.render()

        step += 1

        if terminated or truncated:
            break

    # -------------------------------------------------
    # 📊 PERFORMANCE METRICS
    # -------------------------------------------------

    total_deliveries = env.total_deliveries
    total_steps = env.steps

    throughput = total_deliveries / total_steps if total_steps > 0 else 0
    throughput_100 = throughput * 100

    avg_time = np.mean(env.delivery_steps) if env.delivery_steps else 0

    print("\n🚀 PERFORMANCE")
    print("----------------------------")
    print(f"Total Deliveries: {total_deliveries}")
    print(f"Total Steps: {total_steps}")

    print("\n📊 Throughput:")
    print(f"{throughput:.3f} deliveries/step")
    print(f"{throughput_100:.2f} deliveries per 100 steps")

    print("\n⏱ Avg Delivery Time:")
    print(f"{avg_time:.2f} steps")
    print(f"1 delivery every {avg_time:.2f} steps")

    print(f"\n⚠️ Collisions: {env.total_collisions}")

    # -------------------------------------------------
    # 📦 DELIVERY TABLE
    # -------------------------------------------------

    print("\n📦 DELIVERY TABLE")

    headers = ["Package", "Robot", "Time"]
    table = env.delivery_log

    print(tabulate(table, headers=headers, tablefmt="grid"))

    print(f"\nStep: {step}")
    print("✅ Simulation Finished\n")


if __name__ == "__main__":
    main()