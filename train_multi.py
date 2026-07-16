import os
import argparse
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from envs.multi_car_env import MultiCarDriftEnv
from agent.ppo import PPO
from agent.rollout_buffer import RolloutBuffer


def train_multi(ghost_path, run_name, max_iters, rollout_steps, resume_red_path=None, save_every=50):
    os.makedirs("checkpoints", exist_ok=True)
    writer = SummaryWriter(log_dir=f"runs/{run_name}")

    # Load Ghost Model (Green Car)
    ghost_agent = PPO(obs_dim=12, act_dim=2, device="cpu")
    ghost_agent.load(ghost_path)
    ghost_agent.policy.eval()

    # Initialize New Learning Model (Red Car)
    red_agent = PPO(obs_dim=15, act_dim=2, device="cpu")
    if resume_red_path:
        red_agent.load(resume_red_path)
        print(f"Resumed Red Agent from {resume_red_path}")
        
    buffer = RolloutBuffer()
    
    env = MultiCarDriftEnv(ghost_policy=ghost_agent.policy, render_mode=None)
    
    state, _ = env.reset()
    episode_reward = 0
    episode_steps = 0
    episodes_completed = 0

    print(f"Starting Multi-Agent Training vs Ghost ({ghost_path})")
    
    for i in range(1, max_iters + 1):
        buffer.clear()
        
        for _ in range(rollout_steps):
            action, log_prob, value = red_agent.select_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            
            buffer.store(state, action, log_prob, reward, value, done)

            state = next_state
            episode_reward += reward
            episode_steps += 1

            if done or truncated:
                writer.add_scalar("Train/Reward", episode_reward, episodes_completed)
                writer.add_scalar("Train/Steps", episode_steps, episodes_completed)
                print(f"Episode {episodes_completed:4d} | Reward: {episode_reward:8.1f} | Steps: {episode_steps}")
                state, _ = env.reset()
                episode_reward = 0
                episode_steps = 0
                episodes_completed += 1

        # PPO Update
        _, _, next_value = red_agent.select_action(state)
        advantages, returns = buffer.compute_gae(next_value)
        buffer_data = buffer.get_tensors(advantages, returns)
        metrics = red_agent.update(buffer_data)
        
        pl = metrics["policy_loss"]
        vl = metrics["value_loss"]
        ent = metrics["entropy"]
        kl = metrics["approx_kl"]
        
        writer.add_scalar("Train/PolicyLoss", pl, i)
        writer.add_scalar("Train/ValueLoss", vl, i)
        writer.add_scalar("Train/Entropy", ent, i)
        print(f"  Iter {i:4d} | PL: {pl:.4f} | VL: {vl:.4f} | Ent: {ent:.4f} | KL: {kl:.4f}")

        if i % save_every == 0:
            red_agent.save(f"checkpoints/red_ppo_iter_{i}.pt")

    red_agent.save("checkpoints/red_ppo_final.pt")
    print("Multi-agent training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ghost_model", help="Path to the trained ghost model (e.g., checkpoints/ppo_iter_300.pt)")
    parser.add_argument("--resume-red", type=str, default=None, help="Path to resume red model training")
    parser.add_argument("--run-name", type=str, default="red_vs_green", help="TensorBoard run name")
    parser.add_argument("--max-iterations", type=int, default=500, help="Number of PPO iterations")
    parser.add_argument("--rollout-steps", type=int, default=2048, help="Steps per iteration")
    args = parser.parse_args()
    
    train_multi(args.ghost_model, args.run_name, args.max_iterations, args.rollout_steps, args.resume_red)
