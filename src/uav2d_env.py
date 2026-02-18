import numpy as np
import gymnasium as gym
from gymnasium import spaces


class UAV2DEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self):
        super(UAV2DEnv, self).__init__()

        # Action: ax, ay
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation:
        # [uav_x, uav_y, uav_vx, uav_vy,
        #  goal_dx, goal_dy,
        #  obs_dx, obs_dy, obs_vx, obs_vy,
        #  wind_x, wind_y]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)

        # Environment settings
        self.world_size = 10.0
        self.max_steps = 500
        self.step_count = 0

        # UAV
        self.uav_pos = np.zeros(2, dtype=np.float32)
        self.uav_vel = np.zeros(2, dtype=np.float32)

        # Goal
        self.goal_pos = np.zeros(2, dtype=np.float32)

        # Obstacles
        self.num_obstacles = 5
        self.obstacle_radius_range = (0.5, 1.2)
        self.obstacles = []

        # Physics params
        self.dt = 0.1
        self.acc_scale = 1.0
        self.vel_limit = 2.0

        # Moving obstacle params
        self.obs_speed_range = (0.2, 0.8)

        # Wind
        self.wind = np.zeros(2, dtype=np.float32)
        self.wind_range = (-0.4, 0.4)  # شدت باد

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0

        # Random UAV and Goal
        self.uav_pos = np.random.uniform(0, self.world_size, size=(2,)).astype(np.float32)
        self.uav_vel = np.zeros(2, dtype=np.float32)

        self.goal_pos = np.random.uniform(0, self.world_size, size=(2,)).astype(np.float32)

        # Random wind per episode
        self.wind = np.random.uniform(self.wind_range[0], self.wind_range[1], size=(2,)).astype(np.float32)

        # Generate obstacles
        self.obstacles = []
        for _ in range(self.num_obstacles):
            while True:
                pos = np.random.uniform(0, self.world_size, size=(2,)).astype(np.float32)

                if np.linalg.norm(pos - self.uav_pos) > 2.0 and np.linalg.norm(pos - self.goal_pos) > 2.0:
                    radius = np.random.uniform(*self.obstacle_radius_range)

                    # random velocity for obstacle
                    vel = np.random.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                    vel_norm = np.linalg.norm(vel)
                    if vel_norm > 0:
                        vel = vel / vel_norm

                    speed = np.random.uniform(*self.obs_speed_range)
                    vel = vel * speed

                    self.obstacles.append({"pos": pos, "radius": radius, "vel": vel})
                    break

        obs = self._get_obs()
        info = {}
        return obs, info

    def _get_nearest_obstacle(self):
        nearest_obs = min(self.obstacles, key=lambda o: np.linalg.norm(o["pos"] - self.uav_pos))
        return nearest_obs

    def _get_obs(self):
        goal_vec = self.goal_pos - self.uav_pos

        nearest_obs = self._get_nearest_obstacle()
        obs_vec = nearest_obs["pos"] - self.uav_pos
        obs_vel = nearest_obs["vel"]

        obs = np.concatenate([
            self.uav_pos,
            self.uav_vel,
            goal_vec,
            obs_vec,
            obs_vel,
            self.wind
        ]).astype(np.float32)

        return obs

    def _update_obstacles(self):
        for obs in self.obstacles:
            obs["pos"] += obs["vel"] * self.dt

            # Bounce on walls
            if obs["pos"][0] < 0.0 or obs["pos"][0] > self.world_size:
                obs["vel"][0] *= -1
                obs["pos"][0] = np.clip(obs["pos"][0], 0.0, self.world_size)

            if obs["pos"][1] < 0.0 or obs["pos"][1] > self.world_size:
                obs["vel"][1] *= -1
                obs["pos"][1] = np.clip(obs["pos"][1], 0.0, self.world_size)

    def step(self, action):
        self.step_count += 1

        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Move obstacles
        self._update_obstacles()

        # UAV physics: action acceleration
        self.uav_vel += action * self.acc_scale * self.dt

        # Wind effect
        self.uav_vel += self.wind * self.dt

        # Velocity limit
        speed = np.linalg.norm(self.uav_vel)
        if speed > self.vel_limit:
            self.uav_vel = (self.uav_vel / speed) * self.vel_limit

        # Update position
        self.uav_pos += self.uav_vel * self.dt
        self.uav_pos = np.clip(self.uav_pos, 0.0, self.world_size)

        # Distance to goal
        dist_goal = np.linalg.norm(self.goal_pos - self.uav_pos)

        # Reward shaping
        reward = -dist_goal * 0.1

        if dist_goal < 2.0:
            reward += 0.5

        terminated = False
        truncated = False

        # Collision check
        collision = False
        min_dist_obs = 999.0

        for obs in self.obstacles:
            d = np.linalg.norm(obs["pos"] - self.uav_pos)
            min_dist_obs = min(min_dist_obs, d)

            if d < obs["radius"]:
                collision = True
                break

        # Penalty if too close to obstacle
        if min_dist_obs < 1.5:
            reward -= (1.5 - min_dist_obs) * 2.5

        if collision:
            reward -= 100.0
            terminated = True

        # Goal reached
        if dist_goal < 0.5:
            reward += 150.0
            terminated = True

        # Max steps
        if self.step_count >= self.max_steps:
            truncated = True

        obs = self._get_obs()
        info = {}

        return obs, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass
