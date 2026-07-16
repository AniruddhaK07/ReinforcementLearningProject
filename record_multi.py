import argparse
import torch
import numpy as np
import imageio
from envs.multi_car_env import MultiCarDriftEnv
from agent.ppo import PPO


def record_multi(ghost_path, red_path, output_file, max_steps=1000):
    # Load Ghost
    ghost_agent = PPO(obs_dim=12, act_dim=2, device="cpu")
    ghost_agent.load(ghost_path)
    ghost_agent.policy.eval()

    # render_mode="rgb_array" allows us to capture frames
    env = MultiCarDriftEnv(ghost_policy=ghost_agent.policy, render_mode="rgb_array")
    
    # Load Red Agent (or use random if not provided)
    if red_path:
        red_agent = PPO(obs_dim=15, act_dim=2, device="cpu")
        red_agent.load(red_path)
        red_agent.policy.eval()
    else:
        red_agent = None

    state, _ = env.reset()
    done = False
    
    frames = []
    print(f"Recording Multi-Car race to {output_file}...")
    
    steps = 0
    while not done and steps < max_steps:
        # Capture frame
        frame = env._render_frame_rgb()
        frames.append(frame)
        
        if red_agent:
            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                mean, _ = red_agent.policy(state_t)
                action = mean.squeeze(0).numpy()
        else:
            action = env.action_space.sample()  # Random if not trained yet
            
        state, reward, done, truncated, _ = env.step(action)
        steps += 1
        
        if done or truncated:
            break

    print(f"Captured {len(frames)} frames. Saving GIF...")
    imageio.mimsave(output_file, frames, fps=60)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ghost_model", help="Path to the trained ghost model (e.g., checkpoints/ppo_iter_300.pt)")
    parser.add_argument("--red_model", default=None, help="Path to trained red model (optional)")
    parser.add_argument("--output", default="multi_race.gif", help="Output GIF filename")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max frames to record")
    args = parser.parse_args()
    
    record_multi(args.ghost_model, args.red_model, args.output, args.max_steps)
