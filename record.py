import argparse
import torch
import numpy as np
import imageio
import pygame
from envs.car_env import CarDriftEnv
from agent.ppo import PPO


def record_gif(checkpoint: str, output: str = "gameplay.gif", max_frames: int = 500):
    env = CarDriftEnv(render_mode="rgb_array")
    agent = PPO(device="cpu")
    agent.load(checkpoint)
    agent.policy.eval()

    frames = []
    state, _ = env.reset()

    for _ in range(max_frames):
        action, _, _ = agent.select_action(state, deterministic=True)
        state, reward, done, truncated, _ = env.step(action)
        frame = env._render_frame_rgb()
        frames.append(frame)
        if done or truncated:
            break

    imageio.mimsave(output, frames, fps=30, loop=0)
    print(f"Saved {len(frames)} frames to {output}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record gameplay GIF")
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint .pt file")
    parser.add_argument("--output", type=str, default="gameplay.gif")
    parser.add_argument("--max-frames", type=int, default=500)
    args = parser.parse_args()
    record_gif(args.checkpoint, args.output, args.max_frames)
