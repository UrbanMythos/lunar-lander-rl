"""Prettier view of a trained model. Physics is unchanged.
Usage: python realistic.py ppo_fixed_seed0   (or: python realistic.py autopilot)"""
import random
import sys

import gymnasium as gym
import pygame

S = 60                      # pixels per world unit
W, H = 1200, 800
name = sys.argv[1] if len(sys.argv) > 1 else "ppo_fixed_seed0"

env = gym.make("LunarLander-v3")
game = env.unwrapped
if name == "autopilot":
    from gymnasium.envs.box2d.lunar_lander import heuristic
    policy = lambda obs: heuristic(game, obs)
else:
    from stable_baselines3 import PPO
    model = PPO.load(name, device="cpu")
    policy = lambda obs: int(model.predict(obs, deterministic=True)[0])

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption(name)
clock = pygame.time.Clock()
rng = random.Random(1)
stars = [(rng.randrange(W), rng.randrange(H), rng.randrange(80, 255)) for _ in range(250)]


def px(p):
    return (p[0] * S, H - p[1] * S)


def body(b, points):
    return [px(b.GetWorldPoint(p)) for p in points]


def draw(action, particles, craters):
    screen.fill((5, 7, 18))
    for x, y, c in stars:
        screen.set_at((x, y), (c, c, c))
    pygame.draw.circle(screen, (45, 100, 180), (1020, 130), 55)      # Earth
    pygame.draw.circle(screen, (90, 160, 110), (1005, 118), 22)

    ground = [px(poly[0]) for poly in game.sky_polys] + [px(game.sky_polys[-1][1])]
    pygame.draw.polygon(screen, (95, 95, 100), ground + [(W, H), (0, H)])
    pygame.draw.lines(screen, (180, 180, 185), False, ground, 4)
    for x, y, r in craters:
        pygame.draw.ellipse(screen, (72, 72, 78), (x, y, r * 2, r * 0.7))

    pad = [px((game.helipad_x1, game.helipad_y)), px((game.helipad_x2, game.helipad_y))]
    pygame.draw.line(screen, (240, 200, 60), *pad, 8)
    for x, y in pad:
        pygame.draw.line(screen, (220, 220, 220), (x, y), (x, y - 60), 3)
        pygame.draw.polygon(screen, (230, 70, 60), [(x, y - 60), (x + 28, y - 50), (x, y - 40)])

    for p in particles:                                              # exhaust
        x, y, vx, vy, life = p
        pygame.draw.circle(screen, (255, int(60 + life * 7), 30), (x, y), 2 + life // 6)

    ship = game.lander
    for leg in game.legs:
        hip = px(ship.GetWorldPoint((0, -0.2)))
        foot = px(leg.GetWorldPoint((0, -0.25)))
        pygame.draw.line(screen, (170, 170, 180), hip, foot, 6)
        pygame.draw.circle(screen, (200, 170, 80), foot, 8)
    hull = body(ship, [(-0.3, 0.75), (0.3, 0.75), (0.55, 0.2), (0.55, -0.3), (-0.55, -0.3), (-0.55, 0.2)])
    pygame.draw.polygon(screen, (215, 218, 225), hull)
    pygame.draw.polygon(screen, (190, 150, 60), body(ship, [(-0.55, 0), (0.55, 0), (0.55, -0.3), (-0.55, -0.3)]))
    pygame.draw.polygon(screen, (70, 70, 80), body(ship, [(-0.18, -0.3), (0.18, -0.3), (0.28, -0.52), (-0.28, -0.52)]))
    pygame.draw.circle(screen, (60, 150, 220), px(ship.GetWorldPoint((0, 0.35))), 11)


def exhaust(action, particles):
    nozzles = {1: ((-0.6, 0.25), (-1, 0), 3), 2: ((0, -0.55), (0, -1), 14), 3: ((0.6, 0.25), (1, 0), 3)}
    if action in nozzles:
        pos, direction, count = nozzles[action]
        x, y = px(game.lander.GetWorldPoint(pos))
        d = game.lander.GetWorldVector(direction)
        for _ in range(count):
            particles.append([x, y, d[0] * 7 + rng.uniform(-1.5, 1.5),
                              -d[1] * 7 + rng.uniform(-1.5, 1.5), rng.randrange(8, 24)])
    return [[x + vx, y + vy, vx, vy, life - 1] for x, y, vx, vy, life in particles if life > 1]


for episode in range(5):
    obs, _ = env.reset(seed=1000 + episode)
    particles, done = [], False
    craters = [(rng.randrange(W), rng.randrange(690, 790), rng.randrange(10, 40)) for _ in range(14)]
    while not done:
        if pygame.event.peek(pygame.QUIT):
            pygame.quit()
            sys.exit()
        action = policy(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        particles = exhaust(action, particles)
        draw(action, particles, craters)
        pygame.display.flip()
        clock.tick(50)
    pygame.time.wait(1000)
pygame.quit()
