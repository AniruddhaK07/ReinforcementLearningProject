import argparse
import os
import time
import numpy as np
import torch
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter
from envs.car_env import CarDriftEnv
from agent.ppo import PPO
from agent.rollout_buffer import RolloutBuffer


def make_env(render_mode=None, frame_skip=2):
    def thunk():
        return CarDriftEnv(render_mode=render_mode, frame_skip=frame_skip)
    return thunk


def train_vector(args):
    device = "cuda" if torch.cuda.is_available() and args.cuda else "cpu"
    print(f"Training vectorized on: {device}")

    # Set up vectorized environments
    num_envs = args.num_envs
    envs = gym.vector.AsyncVectorEnv(
        [make_env(frame_skip=args.frame_skip) for _ in range(num_envs)]
    )

    agent = PPO(
        obs_dim=12, act_dim=2, lr=args.lr, gamma=args.gamma, lam=args.lam,
        eps_clip=args.eps_clip, entropy_coef=args.entropy_coef,
        update_epochs=args.update_epochs, mini_batch_size=args.batch_size,
        device=device,
    )

    if args.resume:
        agent.load(args.resume)
        print(f"Resumed from {args.resume}")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    writer = SummaryWriter(log_dir=f"runs/{args.run_name}")
    
    # Total batch size collected per iteration is num_envs * rollout_steps
    buffer_size = num_envs * args.rollout_steps
    buffer = RolloutBuffer(buffer_size, obs_dim=12, act_dim=2)

    global_step = 0
    episode = 0
    
    # Track episode returns and lengths for each environment
    env_rewards = np.zeros(num_envs)
    env_steps = np.zeros(num_envs)
    episode_rewards_history = []
    
    states, _ = envs.reset()
    actions, log_probs, values = agent.select_action(states, is_batched=True)

    early_stop = False
    start_time = time.time()

    for iteration in range(1, args.max_iterations + 1):
        if early_stop:
            break
            
        buffer.clear()

        # ── Rollout Phase ──────────────────────────────────
        for step in range(args.rollout_steps):
            next_states, rewards, dones, truncateds, infos = envs.step(actions)
            env_rewards += rewards
            env_steps += 1
            global_step += num_envs

            # Determine next_value for GAE for each environment
            # If done, next_value is 0.0. If truncated, we bootstrap with the true next state's value.
            # If normal, next_value is the value of next_state.
            
            next_actions = np.zeros_like(actions)
            next_log_probs = np.zeros_like(log_probs)
            next_values_for_next_step = np.zeros_like(values)
            next_values = np.zeros(num_envs)
            
            # Capture final observations for truncated environments
            terminal_obs = np.copy(next_states)
            if "final_observation" in infos:
                for idx, has_final in enumerate(infos.get("_final_observation", [False] * num_envs)):
                    if has_final:
                        terminal_obs[idx] = infos["final_observation"][idx]

            # Compute next action, log_prob and value estimates for the states returned by the step
            next_act_all, next_log_prob_all, next_val_all = agent.select_action(next_states, is_batched=True)
            
            for idx in range(num_envs):
                done_env = dones[idx]
                truncated_env = truncateds[idx]
                
                if done_env:
                    next_values[idx] = 0.0
                    
                    writer.add_scalar("charts/episode_reward", env_rewards[idx], global_step)
                    writer.add_scalar("charts/episode_length", env_steps[idx], global_step)
                    episode += 1
                    
                    episode_rewards_history.append(env_rewards[idx])
                    if len(episode_rewards_history) > 100:
                        episode_rewards_history.pop(0)
                        
                    # Early stopping condition based on mean reward
                    if not args.no_early_stop and len(episode_rewards_history) >= 20 and np.mean(episode_rewards_history[-20:]) >= 180.0:
                        print(f"Early stopping triggered! Mean reward over last 20 episodes: {np.mean(episode_rewards_history[-20:]):.1f} >= 180.0")
                        early_stop = True
                        
                    env_rewards[idx] = 0.0
                    env_steps[idx] = 0
                    
                    next_actions[idx] = next_act_all[idx]
                    next_log_probs[idx] = next_log_prob_all[idx]
                    next_values_for_next_step[idx] = next_val_all[idx]
                    
                elif truncated_env:
                    # Truncated: bootstrap with the value of the actual terminal state
                    with torch.no_grad():
                        t_obs_t = torch.FloatTensor(terminal_obs[idx]).unsqueeze(0).to(device)
                        _, _, _, next_val_t = agent.policy.get_action_and_value(t_obs_t)
                        next_values[idx] = next_val_t.item()
                        
                    writer.add_scalar("charts/episode_reward", env_rewards[idx], global_step)
                    writer.add_scalar("charts/episode_length", env_steps[idx], global_step)
                    episode += 1
                    
                    episode_rewards_history.append(env_rewards[idx])
                    if len(episode_rewards_history) > 100:
                        episode_rewards_history.pop(0)
                        
                    env_rewards[idx] = 0.0
                    env_steps[idx] = 0
                    
                    next_actions[idx] = next_act_all[idx]
                    next_log_probs[idx] = next_log_prob_all[idx]
                    next_values_for_next_step[idx] = next_val_all[idx]
                    
                else:
                    # Normal step transition
                    next_values[idx] = next_val_all[idx]
                    next_actions[idx] = next_act_all[idx]
                    next_log_probs[idx] = next_log_prob_all[idx]
                    next_values_for_next_step[idx] = next_val_all[idx]

            # Store batched transitions in buffer
            buffer.store_batch(states, actions, log_probs, rewards, values, dones, truncateds, next_values)

            # Advance states, actions, log_probs, values
            states = next_states
            actions = next_actions
            log_probs = next_log_probs
            values = next_values_for_next_step

        if early_stop:
            break

        # ── Compute GAE ────────────────────────────────────
        advantages, returns = buffer.compute_gae(args.gamma, args.lam)
        data = buffer.get_tensors(advantages, returns, device)

        # ── PPO Update ─────────────────────────────────────
        metrics = agent.update(data)

        # ── Logging ────────────────────────────────────────
        fps = int(global_step / (time.time() - start_time))
        writer.add_scalar("losses/policy_loss", metrics["policy_loss"], global_step)
        writer.add_scalar("losses/value_loss", metrics["value_loss"], global_step)
        writer.add_scalar("losses/entropy", metrics["entropy"], global_step)
        writer.add_scalar("losses/approx_kl", metrics["approx_kl"], global_step)
        writer.add_scalar("charts/learning_rate", args.lr, global_step)
        writer.add_scalar("charts/fps", fps, global_step)
        
        print(f"Iter {iteration:>4d} | FPS: {fps:>5d} | PL: {metrics['policy_loss']:.4f} | VL: {metrics['value_loss']:.4f} | Ent: {metrics['entropy']:.4f} | KL: {metrics['approx_kl']:.4f}")

        # ── Checkpoint ─────────────────────────────────────
        if iteration % args.save_every == 0:
            path = f"checkpoints/ppo_iter_{iteration}.pt"
            agent.save(path)
            print(f"Checkpoint saved: {path}")

    # Save final checkpoint
    agent.save("checkpoints/ppo_final.pt")
    print("Final checkpoint saved.")
    writer.close()
    envs.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO with Vectorized Envs")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--eps-clip", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128, help="PPO update mini-batch size")
    parser.add_argument("--rollout-steps", type=int, default=1024, help="Steps collected per environment per iteration")
    parser.add_argument("--num-envs", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--run-name", type=str, default="vector_ppo")
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-early-stop", action="store_true", help="Disable early stopping")
    args = parser.parse_args()
    train_vector(args)
