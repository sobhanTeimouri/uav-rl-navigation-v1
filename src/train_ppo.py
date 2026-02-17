from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from uav2d_env import UAV2DEnv


def make_env():
    return UAV2DEnv(render_mode=None)   # 🔥 بدون نمایش = سریع


env = DummyVecEnv([make_env])

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    ent_coef=0.0
)

model.learn(total_timesteps=1_200_000)
model.save("ppo_uav2d_safe")

print("Training finished! Model saved as ppo_uav2d_safe.zip")
