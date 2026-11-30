import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt


class WarehouseEnv(gym.Env):
    """
    Single-robot warehouse environment compatible with Stable-Baselines3.

    Grid codes:
      0 = empty
      1 = wall
      2 = shelf
      3 = package
      4 = delivery zone
      5 = robot (render only)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        width=12,
        height=12,
        num_packages=3,
        max_steps=200,
        render_mode=None,
    ):
        super().__init__()

        self.width = width
        self.height = height
        self.num_packages = num_packages
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Robot state
        self.robot_pos = (0, 0)
        self.carrying = False
        self.steps = 0

        # Distance reward memory
        self.prev_distance = None

        # Grid
        self.grid = np.zeros((self.height, self.width), dtype=np.int8)

        # Observation = 5×5 patch
        self.observation_space = spaces.Box(
            low=0, high=6, shape=(5, 5), dtype=np.int8
        )

        # Actions
        self.action_space = spaces.Discrete(7)

        # Render
        self._fig = None
        self._ax = None

    # ==================================================
    #                    HELPERS
    # ==================================================

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _create_grid(self):
        """Walls, shelves, packages, delivery area."""
        self.grid[:] = 0

        # Borders
        self.grid[0, :] = 1
        self.grid[-1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, -1] = 1

        # Shelves layout
        shelves = [(2, 3), (2, 8), (5, 3), (5, 8)]
        for r, c in shelves:
            self.grid[r, c] = 2

        # Random packages
        placed = 0
        while placed < self.num_packages:
            r = np.random.randint(1, self.height - 1)
            c = np.random.randint(1, self.width - 1)
            if self.grid[r, c] == 0:
                self.grid[r, c] = 3
                placed += 1

        # Delivery zone
        self.delivery_pos = (self.height // 2, self.width // 2)
        self.grid[self.delivery_pos] = 4

    def _place_robot(self):
        """Start robot on a free cell."""
        placed = False
        while not placed:
            r = np.random.randint(1, self.height - 1)
            c = np.random.randint(1, self.width - 1)
            if self.grid[r, c] == 0:
                self.robot_pos = (r, c)
                placed = True

    def _get_observation(self):
        """5×5 local patch around robot."""
        r, c = self.robot_pos
        patch = np.ones((5, 5), dtype=np.int8)

        for i in range(5):
            for j in range(5):
                rr = r - 2 + i
                cc = c - 2 + j
                if 0 <= rr < self.height and 0 <= cc < self.width:
                    patch[i, j] = self.grid[rr, cc]

        return patch

    # ==================================================
    #                GYM API — RESET
    # ==================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.carrying = False
        self.steps = 0

        self._create_grid()
        self._place_robot()

        # Set initial navigation distance
        self.prev_distance = self._closest_target_dist()

        obs = self._get_observation()
        info = {}

        return obs, info

    # ==================================================
    #           HELPER: DISTANCE TO GOAL OR PACKAGE
    # ==================================================
    def _closest_target_dist(self):
        """Distance to nearest package (or delivery zone if carrying)."""
        r, c = self.robot_pos

        if self.carrying:
            return self._manhattan((r, c), self.delivery_pos)

        # nearest package
        package_locs = np.argwhere(self.grid == 3)
        if len(package_locs) == 0:
            return 0

        distances = [self._manhattan((r, c), tuple(p)) for p in package_locs]
        return min(distances)

    # ==================================================
    #                GYM API — STEP
    # ==================================================
    def step(self, action):
        self.steps += 1

        reward = 0.0
        terminated = False
        truncated = False
        info = {}

        r, c = self.robot_pos

        # ---------------- MOVEMENT ----------------
        nr, nc = r, c
        if action == 1: nr, nc = r - 1, c
        elif action == 2: nr, nc = r + 1, c
        elif action == 3: nr, nc = r, c - 1
        elif action == 4: nr, nc = r, c + 1

        # Check collision
        if self.grid[nr, nc] in (1, 2):  
            reward -= 0.05  # penalty
        else:
            self.robot_pos = (nr, nc)
            r, c = nr, nc

        # ---------- REWARD SHAPING: DISTANCE BONUS ----------
        new_dist = self._closest_target_dist()
        if new_dist < self.prev_distance:
            reward += 0.02   # small bonus for moving toward target
        self.prev_distance = new_dist

        # ------------------ PICK -------------------
        if action == 5 and not self.carrying and self.grid[r, c] == 3:
            self.carrying = True
            self.grid[r, c] = 0
            reward += 1.0
            print(f"[REWARD] Picked package at {self.robot_pos} → +1")

        # ------------------ DROP -------------------
        if action == 6 and self.carrying and (r, c) == self.delivery_pos:
            self.carrying = False
            reward += 5.0
            print(f"[REWARD] Delivered package at {self.robot_pos} → +5")

        # ------------------ STEP COST -------------------
        reward -= 0.01

        # ------------------ TERMINATION -------------------
        if (np.sum(self.grid == 3) == 0) and (not self.carrying):
            terminated = True

        if self.steps >= self.max_steps:
            truncated = True

        obs = self._get_observation()
        return obs, reward, terminated, truncated, info

    # ==================================================
    #                 RENDERING
    # ==================================================
    def render(self):
        if self.render_mode != "human":
            return

        vis = self.grid.copy()
        r, c = self.robot_pos
        vis[r, c] = 5

        if self._fig is None:
            self._fig, self._ax = plt.subplots()

        self._ax.clear()
        self._ax.imshow(vis, cmap="tab20", vmin=0, vmax=5)
        self._ax.set_title(f"Step {self.steps} | Carrying: {self.carrying}")
        plt.pause(0.01)

    def close(self):
        if self._fig is not None:
            plt.close(self._fig)
            self._fig = None
            self._ax = None