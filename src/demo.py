import pygame
import numpy as np
from stable_baselines3 import PPO
from uav2d_env import UAV2DEnv

# -----------------------------
# تنظیمات Pygame
# -----------------------------
SCREEN_SIZE = 600
SCALE = 50

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED   = (255, 0, 0)
BLUE  = (0, 0, 255)
GREEN = (0, 200, 0)
PURPLE = (150, 0, 150)

# -----------------------------
# بارگذاری env و مدل
# -----------------------------
env = UAV2DEnv()
model = PPO.load("models/ppo_uav2d_v2_final")

pygame.init()
screen = pygame.display.set_mode((SCREEN_SIZE, SCREEN_SIZE))
pygame.display.set_caption("UAV 2D Demo V2.2 (Wind + Moving Obstacles)")
clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 18)

done = False
obs, info = env.reset()

while not done:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True

    # پیش‌بینی اکشن با مدل
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    # -----------------------------
    # رسم محیط
    # -----------------------------
    screen.fill(WHITE)

    # Obstacles
    for o in env.obstacles:
        pygame.draw.circle(
            screen,
            RED,
            (int(o['pos'][0] * SCALE), int(o['pos'][1] * SCALE)),
            int(o['radius'] * SCALE)
        )

    # Goal
    pygame.draw.circle(
        screen,
        GREEN,
        (int(env.goal_pos[0] * SCALE), int(env.goal_pos[1] * SCALE)),
        10
    )

    # UAV
    pygame.draw.circle(
        screen,
        BLUE,
        (int(env.uav_pos[0] * SCALE), int(env.uav_pos[1] * SCALE)),
        8
    )

    # -----------------------------
    # نمایش باد (Wind Arrow)
    # -----------------------------
    wind_start = np.array([1.0, 1.0])  # گوشه پایین سمت چپ (در مختصات محیط)
    wind_end = wind_start + env.wind * 5.0  # فلش باد بزرگتر دیده بشه

    x1, y1 = int(wind_start[0] * SCALE), int(wind_start[1] * SCALE)
    x2, y2 = int(wind_end[0] * SCALE), int(wind_end[1] * SCALE)

    pygame.draw.line(screen, PURPLE, (x1, y1), (x2, y2), 4)
    pygame.draw.circle(screen, PURPLE, (x1, y1), 6)

    # Wind Text
    wind_text = font.render(f"Wind: [{env.wind[0]:.2f}, {env.wind[1]:.2f}]", True, BLACK)
    screen.blit(wind_text, (10, SCREEN_SIZE - 30))

    pygame.display.flip()
    clock.tick(30)

    if terminated or truncated:
        pygame.time.wait(2000)
        done = True

pygame.quit()
env.close()
