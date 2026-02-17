from pathlib import Path
from stable_baselines3 import PPO
from uav2d_env import UAV2DEnv

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "ppo_uav2d_safe.zip"

env = UAV2DEnv(render_mode="human")
model = PPO.load(str(MODEL_PATH))

obs, info = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()
