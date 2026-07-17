import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, buffer_size: int, obs_dim: int, act_dim: int):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.states = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, act_dim), dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        self.truncateds = np.zeros(buffer_size, dtype=np.float32)
        self.next_values = np.zeros(buffer_size, dtype=np.float32)

        self.ptr = 0

    def store(self, state, action, log_prob, reward, value, done, truncated, next_value):
        if self.ptr < self.buffer_size:
            self.states[self.ptr] = state
            self.actions[self.ptr] = action
            self.log_probs[self.ptr] = log_prob
            self.rewards[self.ptr] = reward
            self.values[self.ptr] = value
            self.dones[self.ptr] = done
            self.truncateds[self.ptr] = truncated
            self.next_values[self.ptr] = next_value
            self.ptr += 1

    def store_batch(self, states, actions, log_probs, rewards, values, dones, truncateds, next_values):
        n = len(states)
        if self.ptr + n <= self.buffer_size:
            self.states[self.ptr : self.ptr + n] = states
            self.actions[self.ptr : self.ptr + n] = actions
            self.log_probs[self.ptr : self.ptr + n] = log_probs
            self.rewards[self.ptr : self.ptr + n] = rewards
            self.values[self.ptr : self.ptr + n] = values
            self.dones[self.ptr : self.ptr + n] = dones
            self.truncateds[self.ptr : self.ptr + n] = truncateds
            self.next_values[self.ptr : self.ptr + n] = next_values
            self.ptr += n

    def compute_gae(self, gamma: float = 0.99, lam: float = 0.95):
        """Compute Generalized Advantage Estimation and returns across trajectory boundaries."""
        advantages = np.zeros_like(self.rewards)
        gae = 0.0

        for t in reversed(range(self.buffer_size)):
            # If done, bootstrap is 0. If truncated or normal, bootstrap is next_values[t].
            bootstrap = 0.0 if self.dones[t] else self.next_values[t]
            delta = self.rewards[t] + gamma * bootstrap - self.values[t]
            
            # GAE resets if the episode ended (done or truncated)
            episode_ended = self.dones[t] or self.truncateds[t]
            gae = delta + (0.0 if episode_ended else gamma * lam * gae)
            advantages[t] = gae

        returns = advantages + self.values
        return advantages, returns

    def get_tensors(self, advantages, returns, device="cpu"):
        return {
            "states": torch.as_tensor(self.states, device=device),
            "actions": torch.as_tensor(self.actions, device=device),
            "old_log_probs": torch.as_tensor(self.log_probs, device=device),
            "old_values": torch.as_tensor(self.values, device=device),
            "advantages": torch.as_tensor(advantages, dtype=torch.float32, device=device),
            "returns": torch.as_tensor(returns, dtype=torch.float32, device=device),
        }

    def clear(self):
        self.ptr = 0
