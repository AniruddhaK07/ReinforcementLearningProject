import argparse
import os
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from envs.car_env import CarDriftEnv
from agent.ppo import PPO
from agent.rollout_buffer import RolloutBuffer


def train(args):
    device = "cuda" if torch.cuda.is_available() and args.cuda else "cpu"
    print(f"Training on: {device}")

    # Use frame_skip=2 for faster training unless rendering is enabled
    frame_skip = 1 if args.render else 2
    env = CarDriftEnv(render_mode="human" if args.render else None, frame_skip=frame_skip)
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
    buffer = RolloutBuffer(args.rollout_steps, obs_dim=12, act_dim=2)
    rollout_steps = args.rollout_steps

    global_step = 0
    episode = 0
    episode_reward = 0.0
    episode_rewards_history = []
    
    state, _ = env.reset()
    action, log_prob, value = agent.select_action(state)

    early_stop = False

    for iteration in range(1, args.max_iterations + 1):
        if early_stop:
            break
            
        buffer.clear()

        # ── Rollout Phase ──────────────────────────────────
        for step in range(rollout_steps):
            next_state, reward, done, truncated, _ = env.step(action)
            episode_reward += reward
            global_step += 1

            # Determine next_value (bootstrap value for GAE)
            if done:
                next_value = 0.0
                writer.add_scalar("charts/episode_reward", episode_reward, global_step)
                writer.add_scalar("charts/episode_length", env.step_count, global_step)
                episode += 1
                print(f"Episode {episode:>5d} | Reward: {episode_reward:>8.1f} | Steps: {env.step_count}")
                
                episode_rewards_history.append(episode_reward)
                if len(episode_rewards_history) > 10:
                    episode_rewards_history.pop(0)
                
                # Check early stopping condition
                if len(episode_rewards_history) >= 10 and np.mean(episode_rewards_history) >= 180.0:
                    print(f"Early stopping triggered! Mean reward over last 10 episodes: {np.mean(episode_rewards_history):.1f} >= 180.0")
                    early_stop = True
                
                episode_reward = 0.0
                next_state_reset, _ = env.reset()
                next_action, next_log_prob, next_value_for_next_step = agent.select_action(next_state_reset)
            elif truncated:
                # We need the value of the actual next_state (before reset) to bootstrap correctly
                with torch.no_grad():
                    next_state_t = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                    _, _, _, next_value_tensor = agent.policy.get_action_and_value(next_state_t)
                    next_value = next_value_tensor.item()
                
                writer.add_scalar("charts/episode_reward", episode_reward, global_step)
                writer.add_scalar("charts/episode_length", env.step_count, global_step)
                episode += 1
                print(f"Episode {episode:>5d} | Reward: {episode_reward:>8.1f} | Steps: {env.step_count}")
                
                episode_rewards_history.append(episode_reward)
                if len(episode_rewards_history) > 10:
                    episode_rewards_history.pop(0)
                    
                episode_reward = 0.0
                next_state_reset, _ = env.reset()
                next_action, next_log_prob, next_value_for_next_step = agent.select_action(next_state_reset)
            else:
                # Normal step: get value of next_state to act as next_value
                next_action, next_log_prob, next_value = agent.select_action(next_state)
                next_value_for_next_step = next_value
                next_state_reset = next_state

            # Store the transition
            buffer.store(state, action, log_prob, reward, value, done, truncated, next_value)

            # Advance state, action, log_prob, value to next step
            state = next_state_reset if (done or truncated) else next_state
            action = next_action
            log_prob = next_log_prob
            value = next_value_for_next_step

        if early_stop:
            break

        # ── Compute GAE ────────────────────────────────────
        advantages, returns = buffer.compute_gae(args.gamma, args.lam)
        data = buffer.get_tensors(advantages, returns, device)

        # ── PPO Update ─────────────────────────────────────
        metrics = agent.update(data)

        # ── Logging ────────────────────────────────────────
        writer.add_scalar("losses/policy_loss", metrics["policy_loss"], global_step)
        writer.add_scalar("losses/value_loss", metrics["value_loss"], global_step)
        writer.add_scalar("losses/entropy", metrics["entropy"], global_step)
        writer.add_scalar("losses/approx_kl", metrics["approx_kl"], global_step)
        writer.add_scalar("charts/learning_rate", args.lr, global_step)
        print(f"  Iter {iteration:>4d} | PL: {metrics['policy_loss']:.4f} | VL: {metrics['value_loss']:.4f} | Ent: {metrics['entropy']:.4f} | KL: {metrics['approx_kl']:.4f}")

        # ── Checkpoint ─────────────────────────────────────
        if iteration % args.save_every == 0:
            path = f"checkpoints/ppo_iter_{iteration}.pt"
            agent.save(path)
            print(f"Checkpoint saved: {path}")

    # Save final checkpoint
    agent.save("checkpoints/ppo_final.pt")
    print("Final checkpoint saved.")
    writer.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO on Car Drift Env")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--eps-clip", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--run-name", type=str, default="car_drift_ppo")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    train(args)
