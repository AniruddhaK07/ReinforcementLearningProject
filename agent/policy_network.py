import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 2):
        super().__init__()

        # Separate Actor network
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
            nn.Tanh(),  # bound actions to [-1, 1]
        )

        # Learnable log standard deviations (one per action dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

        # Separate Critic network
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor):
        action_mean = self.actor(obs)
        value = self.critic(obs)
        return action_mean, value

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor = None, deterministic: bool = False):
        action_mean, value = self.forward(obs)
        std = self.log_std.exp().clamp(min=1e-3, max=2.0).expand_as(action_mean)
        dist = Normal(action_mean, std)

        if action is None:
            if deterministic:
                action = action_mean
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy, value.squeeze(-1)
