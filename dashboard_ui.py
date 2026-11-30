import matplotlib.pyplot as plt
import numpy as np


class WarehouseDashboard:

    def __init__(self, env):

        self.env = env

        plt.ion()

        self.fig, self.ax = plt.subplots(2, 2, figsize=(10, 8))

        self.delivery_history = []
        self.collision_history = []
        self.step_history = []

    def update(self):

        self.delivery_history.append(self.env.total_deliveries)
        self.collision_history.append(self.env.total_collisions)
        self.step_history.append(self.env.total_steps)

        self.ax[0, 0].clear()
        self.ax[0, 1].clear()
        self.ax[1, 0].clear()
        self.ax[1, 1].clear()

        # Deliveries
        self.ax[0, 0].plot(self.delivery_history, color="green")
        self.ax[0, 0].set_title("Total Deliveries")

        # Collisions
        self.ax[0, 1].plot(self.collision_history, color="red")
        self.ax[0, 1].set_title("Collision Count")

        # Robot battery
        batteries = list(self.env.battery.values())
        robots = list(self.env.battery.keys())

        self.ax[1, 0].bar(robots, batteries, color="orange")
        self.ax[1, 0].set_title("Robot Battery Levels")
        self.ax[1, 0].set_ylim(0, 100)

        # Robot utilization
        utilization = []

        total_steps = max(1, sum(self.env.robot_active_steps.values()))

        for r in self.env.agents:

            u = (self.env.robot_active_steps[r] / total_steps) * 100
            utilization.append(u)

        self.ax[1, 1].bar(self.env.agents, utilization, color="blue")
        self.ax[1, 1].set_title("Robot Utilization (%)")

        plt.tight_layout()
        plt.pause(0.01)