import torch
import torch.nn as nn
from agent.policy_network import ActorCritic


class PPO:
    def __init__(self, obs_dim=12, act_dim=2, lr=3e-4, gamma=0.99, lam=0.95,
                 eps_clip=0.2, entropy_coef=0.01, value_coef=0.5,
                 max_grad_norm=0.5, update_epochs=10, mini_batch_size=64,
                 device="cpu"):
        self.device = device
        self.gamma = gamma
        self.lam = lam
        self.eps_clip = eps_clip
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.mini_batch_size = mini_batch_size

        self.policy = ActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

    @torch.no_grad()
    def select_action(self, state, is_batched=False, deterministic=False):
        if is_batched:
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        else:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        action, log_prob, _, value = self.policy.get_action_and_value(state_t, deterministic=deterministic)
        
        if is_batched:
            return (
                action.cpu().numpy(),
                log_prob.cpu().numpy(),
                value.cpu().numpy(),
            )
        else:
            return (
                action.squeeze(0).cpu().numpy(),
                log_prob.item(),
                value.item(),
            )

    def update(self, buffer_data: dict) -> dict:
        states = buffer_data["states"]
        actions = buffer_data["actions"]
        old_log_probs = buffer_data["old_log_probs"]
        advantages = buffer_data["advantages"]
        returns = buffer_data["returns"]
        old_values = buffer_data["old_values"]

        total_samples = len(states)
        metrics = {"policy_loss": 0, "value_loss": 0, "entropy": 0, "approx_kl": 0}

        for epoch in range(self.update_epochs):
            indices = torch.randperm(total_samples)

            for start in range(0, total_samples, self.mini_batch_size):
                end = start + self.mini_batch_size
                idx = indices[start:end]

                _, new_log_probs, entropy, new_values = self.policy.get_action_and_value(
                    states[idx], actions[idx]
                )

                # Normalize advantages per mini-batch
                mb_advantages = advantages[idx]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss (clipped surrogate)
                ratio = (new_log_probs - old_log_probs[idx]).exp()
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss with dual clipping
                value_pred_clipped = old_values[idx] + torch.clamp(
                    new_values - old_values[idx],
                    -self.eps_clip,
                    self.eps_clip
                )
                value_losses_unclipped = (new_values - returns[idx]) ** 2
                value_losses_clipped = (value_pred_clipped - returns[idx]) ** 2
                value_loss = torch.max(value_losses_unclipped, value_losses_clipped).mean()

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - ratio.log()).mean().item()
                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += -entropy_loss.item()
                metrics["approx_kl"] += approx_kl

        n_updates = self.update_epochs * (total_samples // self.mini_batch_size)
        for k in metrics:
            metrics[k] /= max(n_updates, 1)

        return metrics

    def save(self, path: str):
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
