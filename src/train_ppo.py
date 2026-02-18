import gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from uav2d_env import UAV2DEnv
import os

# فولدر ذخیره مدل‌ها
models_dir = "models/"
os.makedirs(models_dir, exist_ok=True)

# ساخت environment
env = UAV2DEnv()

# checkpoint برای ذخیره دوره‌ای مدل
checkpoint_callback = CheckpointCallback(save_freq=1000, save_path=models_dir,
                                         name_prefix="ppo_uav2d_v2")

# تعریف مدل PPO
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
)

# شروع آموزش
model.learn(total_timesteps=100_000, callback=checkpoint_callback)

# ذخیره نهایی مدل
model.save(os.path.join(models_dir, "ppo_uav2d_v2_final"))

print("✅ آموزش کامل شد و مدل ذخیره شد!")
