import argparse
import torch
from envs.car_env import CarDriftEnv
from agent.ppo import PPO


def play(checkpoint_path: str):
    env = CarDriftEnv(render_mode="human")
    agent = PPO(device="cpu")
    agent.load(checkpoint_path)
    agent.policy.eval()

    state, _ = env.reset()
    total_reward = 0

    while True:
        action, _, _ = agent.select_action(state, deterministic=True)
        state, reward, done, truncated, _ = env.step(action)
        total_reward += reward
        if done or truncated:
            print(f"Episode reward: {total_reward:.1f}")
            total_reward = 0
            state, _ = env.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play trained agent")
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint .pt file")
    args = parser.parse_args()
    play(args.checkpoint)
