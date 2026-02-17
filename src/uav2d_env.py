import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt


class UAV2DEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        # Simulation params
        self.dt = 0.1
        self.max_speed = 1.0

        # World bounds
        self.world_min = 0.0
        self.world_max = 10.0

        # Obstacle
        self.obstacle = np.array([5.0, 5.0], dtype=np.float32)
        self.obstacle_radius = 1.0

        # Goal radius
        self.goal_radius = 0.5

        # Episode limit
        self.max_steps = 300
        self.step_count = 0

        # State
        self.pos = np.zeros(2, dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)

        self.prev_dist_to_goal = 0.0

        # RNG
        self.rng = np.random.default_rng()

        # Action space: acceleration ax, ay
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Observation:
        # [x, y, vx, vy, goal_dx, goal_dy, obs_dx, obs_dy, dist_goal, dist_obs]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
        )

        # Render
        self.fig = None
        self.ax = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0

        # Start position
        while True:
            self.pos = self.rng.uniform(self.world_min, self.world_max, size=2).astype(np.float32)
            if np.linalg.norm(self.pos - self.obstacle) > (self.obstacle_radius + 2.5):
                break

        self.vel = np.zeros(2, dtype=np.float32)

        # Goal position
        self.goal = self.rng.uniform(self.world_min, self.world_max, size=2).astype(np.float32)

        # 40%: goal near obstacle
        if self.rng.random() < 0.4:
            angle = self.rng.uniform(0, 2*np.pi)
            radius = self.obstacle_radius + 2.5
            self.goal = (self.obstacle + radius * np.array([np.cos(angle), np.sin(angle)])).astype(np.float32)

        self.prev_dist_to_goal = float(np.linalg.norm(self.pos - self.goal))

        if self.render_mode == "human":
            self._render()

        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1

        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # Update velocity
        self.vel += action * self.dt

        # Speed limit
        speed = np.linalg.norm(self.vel)
        if speed > self.max_speed:
            self.vel = (self.vel / speed) * self.max_speed

        # Update position
        self.pos += self.vel * self.dt

        # Keep inside world
        self.pos = np.clip(self.pos, self.world_min, self.world_max)

        # Distances
        dist_to_goal = float(np.linalg.norm(self.pos - self.goal))
        dist_to_obstacle = float(np.linalg.norm(self.pos - self.obstacle))

        # -------------------
        # Reward shaping
        # -------------------
        reward = 0.0

        # Encourage progress
        reward += (self.prev_dist_to_goal - dist_to_goal) * 20.0

        # Small time penalty
        reward -= 0.02

        # Penalize large actions
        reward -= 0.01 * float(np.linalg.norm(action))

        # Obstacle shaping penalty
        safe_distance = self.obstacle_radius + 2.0
        if dist_to_obstacle < safe_distance:
            reward -= (safe_distance - dist_to_obstacle) * 25.0

        terminated = False
        truncated = False

        # Collision
        if dist_to_obstacle < self.obstacle_radius:
            reward -= 250.0
            terminated = True

        # Goal reached
        if dist_to_goal < self.goal_radius:
            reward += 500.0
            terminated = True

        # Time limit truncation
        if self.step_count >= self.max_steps and not terminated:
            truncated = True
            reward -= 80.0

        self.prev_dist_to_goal = dist_to_goal

        if self.render_mode == "human":
            self._render()

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        goal_vec = self.goal - self.pos
        obs_vec = self.obstacle - self.pos

        dist_goal = np.linalg.norm(goal_vec)
        dist_obs = np.linalg.norm(obs_vec)

        return np.array([
            self.pos[0], self.pos[1],
            self.vel[0], self.vel[1],
            goal_vec[0], goal_vec[1],
            obs_vec[0], obs_vec[1],
            dist_goal,
            dist_obs
        ], dtype=np.float32)

    def _render(self):
        if self.fig is None or self.ax is None:
            plt.ion()
            self.fig, self.ax = plt.subplots()

        self.ax.clear()

        # Obstacle
        obstacle_circle = plt.Circle(self.obstacle, self.obstacle_radius, color="red")
        self.ax.add_patch(obstacle_circle)

        # Goal
        goal_circle = plt.Circle(self.goal, self.goal_radius, color="green")
        self.ax.add_patch(goal_circle)

        # UAV
        uav_circle = plt.Circle(self.pos, 0.15, color="blue")
        self.ax.add_patch(uav_circle)

        self.ax.set_xlim(self.world_min, self.world_max)
        self.ax.set_ylim(self.world_min, self.world_max)
        self.ax.set_aspect("equal")

        self.ax.set_title(f"UAV 2D Navigation (Step {self.step_count}/{self.max_steps})")

        plt.draw()
        plt.pause(0.001)
