import os
import argparse
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from envs.multi_car_env import MultiCarDriftEnv
from agent.ppo import PPO
from agent.rollout_buffer import RolloutBuffer


def train_multi(ghost_path, run_name, max_iters, rollout_steps, resume_red_path=None, save_every=50, use_cuda=False):
    device = "cuda" if torch.cuda.is_available() and use_cuda else "cpu"
    print(f"Training multi-agent on: {device}")

    os.makedirs("checkpoints", exist_ok=True)
    writer = SummaryWriter(log_dir=f"runs/{run_name}")

    # Load Ghost Model (Green Car)
    ghost_agent = PPO(obs_dim=12, act_dim=2, device=device)
    ghost_agent.load(ghost_path)
    ghost_agent.policy.eval()

    # Initialize New Learning Model (Red Car)
    red_agent = PPO(obs_dim=15, act_dim=2, device=device)
    if resume_red_path:
        red_agent.load(resume_red_path)
        print(f"Resumed Red Agent from {resume_red_path}")
        
    buffer = RolloutBuffer(rollout_steps, obs_dim=15, act_dim=2)
    
    # Use frame_skip=2 for faster training
    env = MultiCarDriftEnv(ghost_policy=ghost_agent.policy, render_mode=None, frame_skip=2)
    
    state, _ = env.reset()
    action, log_prob, value = red_agent.select_action(state)

    episode_reward = 0
    episode_steps = 0
    episodes_completed = 0
    episode_rewards_history = []
    early_stop = False

    print(f"Starting Multi-Agent Training vs Ghost ({ghost_path})")
    
    for i in range(1, max_iters + 1):
        if early_stop:
            break

        buffer.clear()
        
        for step in range(rollout_steps):
            next_state, reward, done, truncated, _ = env.step(action)
            episode_reward += reward
            episode_steps += 1
            
            # Determine next_value (bootstrap value for GAE)
            if done:
                next_value = 0.0
                writer.add_scalar("Train/Reward", episode_reward, episodes_completed)
                writer.add_scalar("Train/Steps", episode_steps, episodes_completed)
                print(f"Episode {episodes_completed:4d} | Reward: {episode_reward:8.1f} | Steps: {episode_steps}")
                
                episode_rewards_history.append(episode_reward)
                if len(episode_rewards_history) > 10:
                    episode_rewards_history.pop(0)

                # Check early stopping condition (consistently dominating)
                if len(episode_rewards_history) >= 10 and np.mean(episode_rewards_history) >= 350.0:
                    print(f"Early stopping triggered! Mean reward over last 10 episodes: {np.mean(episode_rewards_history):.1f} >= 350.0")
                    early_stop = True
                
                episode_reward = 0
                episode_steps = 0
                episodes_completed += 1
                
                next_state_reset, _ = env.reset()
                next_action, next_log_prob, next_value_for_next_step = red_agent.select_action(next_state_reset)
            elif truncated:
                # We need the value of the actual next_state (before reset) to bootstrap correctly
                with torch.no_grad():
                    next_state_t = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                    _, _, _, next_value_tensor = red_agent.policy.get_action_and_value(next_state_t)
                    next_value = next_value_tensor.item()

                writer.add_scalar("Train/Reward", episode_reward, episodes_completed)
                writer.add_scalar("Train/Steps", episode_steps, episodes_completed)
                print(f"Episode {episodes_completed:4d} | Reward: {episode_reward:8.1f} | Steps: {episode_steps}")
                
                episode_rewards_history.append(episode_reward)
                if len(episode_rewards_history) > 10:
                    episode_rewards_history.pop(0)

                episode_reward = 0
                episode_steps = 0
                episodes_completed += 1
                
                next_state_reset, _ = env.reset()
                next_action, next_log_prob, next_value_for_next_step = red_agent.select_action(next_state_reset)
            else:
                next_action, next_log_prob, next_value = red_agent.select_action(next_state)
                next_value_for_next_step = next_value
                next_state_reset = next_state
                
            buffer.store(state, action, log_prob, reward, value, done, truncated, next_value)

            state = next_state_reset if (done or truncated) else next_state
            action = next_action
            log_prob = next_log_prob
            value = next_value_for_next_step

        if early_stop:
            break

        # PPO Update
        advantages, returns = buffer.compute_gae(red_agent.gamma, red_agent.lam)
        buffer_data = buffer.get_tensors(advantages, returns, device)
        metrics = red_agent.update(buffer_data)
        
        pl = metrics["policy_loss"]
        vl = metrics["value_loss"]
        ent = metrics["entropy"]
        kl = metrics["approx_kl"]
        
        writer.add_scalar("Train/PolicyLoss", pl, i)
        writer.add_scalar("Train/ValueLoss", vl, i)
        writer.add_scalar("Train/Entropy", ent, i)
        writer.add_scalar("Train/ApproxKL", kl, i)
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
    parser.add_argument("--cuda", action="store_true", help="Use CUDA for training")
    args = parser.parse_args()
    
    train_multi(args.ghost_model, args.run_name, args.max_iterations, args.rollout_steps, args.resume_red, use_cuda=args.cuda)
