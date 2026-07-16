import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 2):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )

        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
            nn.Tanh(),
        )

        self.log_std = nn.Parameter(torch.zeros(act_dim))

        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, obs: torch.Tensor):
        features = self.backbone(obs)
        action_mean = self.actor(features)
        value = self.critic(features)
        return action_mean, value

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor = None):
        action_mean, value = self.forward(obs)
        std = self.log_std.exp().clamp(min=1e-3, max=2.0).expand_as(action_mean)
        dist = Normal(action_mean, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy, value.squeeze(-1)
