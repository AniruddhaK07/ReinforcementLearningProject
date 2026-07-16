import argparse
import torch
import numpy as np
from envs.multi_car_env import MultiCarDriftEnv
from agent.ppo import PPO


def play_multi(ghost_path, red_path):
    # Load Ghost
    ghost_agent = PPO(obs_dim=12, act_dim=2, device="cpu")
    ghost_agent.load(ghost_path)
    ghost_agent.policy.eval()

    env = MultiCarDriftEnv(ghost_policy=ghost_agent.policy, render_mode="human")
    
    # Load Red Agent (or use random if not provided)
    if red_path:
        red_agent = PPO(obs_dim=15, act_dim=2, device="cpu")
        red_agent.load(red_path)
        red_agent.policy.eval()
    else:
        red_agent = None

    state, _ = env.reset()
    done = False
    
    print("Starting Multi-Car race! Close the window to exit.")
    
    while not done:
        if red_agent:
            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                mean, _ = red_agent.policy(state_t)
                action = mean.squeeze(0).numpy()
        else:
            action = env.action_space.sample()  # Random if not trained yet
            
        state, reward, done, truncated, _ = env.step(action)
        
        if done or truncated:
            state, _ = env.reset()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ghost_model", help="Path to the trained ghost model (e.g., checkpoints/ppo_iter_300.pt)")
    parser.add_argument("--red_model", default=None, help="Path to trained red model (optional)")
    args = parser.parse_args()
    play_multi(args.ghost_model, args.red_model)
