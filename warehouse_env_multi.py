import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from utils.path_planner import astar


class WarehouseEnvMulti(gym.Env):

    def __init__(self, width=30, height=30, num_packages=6, num_agents=3, max_steps=300):

        super().__init__()

        self.width = width
        self.height = height
        self.num_agents = num_agents
        self.num_packages = num_packages
        self.max_steps = max_steps

        self.agents = [f"robot_{i}" for i in range(num_agents)]

        self.robot_positions = {}
        self.carrying = {}
        self.battery = {}

        self.grid = np.zeros((height, width), dtype=int)

        self.delivery_pos = None
        self.human_positions = []

        self.charging_stations = [(2, 2), (27, 27), (2, 27), (27, 2)]

        self.total_deliveries = 0
        self.total_collisions = 0
        self.steps = 0

        self.delivery_log = []
        self.delivery_steps = []
        self.last_delivery_step = 0

        self._fig = None
        self._ax = None

    # -------------------------------------------------
    # 🔥 SMART DECISION (MARL-like)
    # -------------------------------------------------
    def choose_target(self, agent):

        r, c = self.robot_positions[agent]

        # Battery priority
        if self.battery[agent] < 25:
            return min(self.charging_stations,
                       key=lambda p: abs(r - p[0]) + abs(c - p[1]))

        # Deliver if carrying
        if self.carrying[agent]:
            return self.delivery_pos

        # Choose best package
        packages = list(zip(*np.where(self.grid == 3)))
        if not packages:
            return None

        def score(pkg):
            pr, pc = pkg
            dist = abs(r - pr) + abs(c - pc)
            return dist

        return min(packages, key=score)

    # -------------------------------------------------
    def reset(self, seed=None, options=None):

        self.grid[:] = 0

        # Walls
        self.grid[0, :] = 1
        self.grid[-1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, -1] = 1

        # Shelves
        for r, c in [(6,6),(6,20),(12,6),(12,20),(18,6),(18,20)]:
            self.grid[r, c] = 2

        # Initial packages
        placed = 0
        while placed < self.num_packages:
            r = np.random.randint(1, self.height-1)
            c = np.random.randint(1, self.width-1)
            if self.grid[r, c] == 0:
                self.grid[r, c] = 3
                placed += 1

        # Delivery
        self.delivery_pos = (self.height//2, self.width//2)
        self.grid[self.delivery_pos] = 4

        # Charging
        for r, c in self.charging_stations:
            self.grid[r, c] = 5

        # Robots
        for agent in self.agents:
            while True:
                r = np.random.randint(1, self.height-1)
                c = np.random.randint(1, self.width-1)
                if self.grid[r, c] == 0:
                    self.robot_positions[agent] = (r, c)
                    self.carrying[agent] = False
                    self.battery[agent] = np.random.randint(60, 100)
                    break

        # Humans (dynamic obstacles)
        self.human_positions = []
        for _ in range(2):
            while True:
                r = np.random.randint(1, self.height-1)
                c = np.random.randint(1, self.width-1)
                if self.grid[r, c] == 0:
                    self.human_positions.append((r, c))
                    break

        self.total_deliveries = 0
        self.total_collisions = 0
        self.steps = 0
        self.delivery_log = []
        self.delivery_steps = []
        self.last_delivery_step = 0

        return {}, {}

    # -------------------------------------------------
    def move_humans(self):
        new_positions = []

        for r, c in self.human_positions:

            moves = [(0,1),(0,-1),(1,0),(-1,0)]
            dr, dc = moves[np.random.randint(0,4)]

            nr, nc = r + dr, c + dc

            if self.grid[nr, nc] == 0:
                new_positions.append((nr, nc))
            else:
                new_positions.append((r, c))

        self.human_positions = new_positions

    # -------------------------------------------------
    def spawn_packages(self):
        if self.steps % 25 == 0:
            r = np.random.randint(1, self.height-1)
            c = np.random.randint(1, self.width-1)

            if self.grid[r, c] == 0:
                self.grid[r, c] = 3

    # -------------------------------------------------
    def step(self, actions):

        self.steps += 1
        rewards = {agent: 0 for agent in self.agents}

        # 🔥 Dynamic environment updates
        self.move_humans()
        self.spawn_packages()

        occupied_positions = set()

        for agent in self.agents:

            r, c = self.robot_positions[agent]

            # Battery drain
            self.battery[agent] -= 0.05

            target = self.choose_target(agent)
            if target is None:
                continue

            # A* replanning every step
            path = astar(self.grid, (r, c), target)
            if not path:
                continue

            nr, nc = path[0]

            # Collision avoidance (robots)
            if (nr, nc) in occupied_positions:
                continue

            # Collision with humans
            if (nr, nc) in self.human_positions:
                self.total_collisions += 1
                continue

            occupied_positions.add((nr, nc))
            self.robot_positions[agent] = (nr, nc)

            # Charging
            if (nr, nc) in self.charging_stations:
                self.battery[agent] += 2

            # Pickup
            if not self.carrying[agent] and self.grid[nr, nc] == 3:
                self.grid[nr, nc] = 0
                self.carrying[agent] = True

            # Delivery
            if self.carrying[agent] and (nr, nc) == self.delivery_pos:
                self.carrying[agent] = False
                self.total_deliveries += 1

                dt = self.steps - self.last_delivery_step
                self.last_delivery_step = self.steps

                self.delivery_steps.append(dt)
                self.delivery_log.append([self.total_deliveries, agent, dt])

        done = self.total_deliveries >= self.num_packages
        truncated = self.steps >= self.max_steps

        return {}, rewards, done, truncated, {}

    # -------------------------------------------------
    def render(self):

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(6,6))

        self._ax.clear()
        self._ax.imshow(self.grid, cmap="Blues")

        # Robots
        for agent, pos in self.robot_positions.items():
            r, c = pos
            self._ax.scatter(c, r, color="white", edgecolors="black", marker="s", s=200)

        # Humans
        for r, c in self.human_positions:
            self._ax.scatter(c, r, color="black", marker="^", s=200)

        # Delivery
        dr, dc = self.delivery_pos
        self._ax.scatter(dc, dr, color="purple", marker="D", s=250)

        # Charging stations
        for r, c in self.charging_stations:
            self._ax.scatter(c, r, color="yellow", marker="P", s=250, edgecolors="black")

        self._ax.set_title(f"Warehouse Simulation | Step {self.steps}")
        self._ax.set_xticks([])
        self._ax.set_yticks([])

        plt.pause(0.01)