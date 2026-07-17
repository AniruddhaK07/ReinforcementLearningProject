# AI Sandbox — Deep Reinforcement Learning on a Custom 2D Physics Game

> **Build a PPO agent from scratch that learns to drift a car through a 2D track using PyGame + PyTorch.**

---

## Table of Contents

1. [Project Overview & Architecture](#1-project-overview--architecture)
2. [Environment Setup](#2-environment-setup)
3. [Game Design (PyGame Physics Engine)](#3-game-design-pygame-physics-engine)
4. [Deep RL — How It Actually Works](#4-deep-rl--how-it-actually-works)
5. [Training Loop — Step-by-Step](#5-training-loop--step-by-step)
6. [Hyperparameter Reference Table](#6-hyperparameter-reference-table)
7. [Training Workflow — Full CLI Commands](#7-training-workflow--full-cli-commands)
8. [Debugging & Common Failure Modes](#8-debugging--common-failure-modes)
9. [Visualizations & Portfolio Packaging](#9-visualizations--portfolio-packaging)

---

## 1. Project Overview & Architecture

### What We're Building

A self-contained RL pipeline where:
- A **2D car drifting game** (built in PyGame) acts as the environment
- A **PPO agent** (built in PyTorch) learns to navigate the track by trial and error
- **TensorBoard** logs training metrics in real time
- The trained agent can be replayed visually or exported as a portfolio piece

### System Architecture

```mermaid
flowchart LR
    subgraph GameEnv["PyGame Environment"]
        Physics["Physics Engine\n(velocity, friction, collision)"]
        Renderer["Renderer\n(PyGame display)"]
        RewardFn["Reward Function"]
    end

    subgraph Agent["PPO Agent (PyTorch)"]
        Actor["Actor Head\n(action probabilities)"]
        Critic["Critic Head\n(state value)"]
        Buffer["Rollout Buffer\n(s, a, r, logp, v, done)"]
    end

    subgraph Training["Training Loop"]
        Rollout["Collect Rollout\n(N timesteps)"]
        GAE["Compute GAE\n& Returns"]
        Update["Mini-batch PPO\nUpdate (K epochs)"]
        Log["TensorBoard\nLogging"]
    end

    GameEnv -- "obs, reward, done" --> Rollout
    Rollout -- "action" --> GameEnv
    Rollout -- "transitions" --> Buffer
    Buffer --> GAE --> Update
    Update -- "updated weights" --> Actor
    Update -- "updated weights" --> Critic
    Update --> Log
```

### The RL Loop (One Timestep)

```
┌─────────────────────────────────────────────────────────────────┐
│  1. Environment emits observation (state)                       │
│  2. Policy network maps state → action distribution             │
│  3. Agent samples action from distribution                      │
│  4. Environment executes action, returns (next_state, reward)   │
│  5. Transition stored in buffer                                 │
│  6. After N steps: compute advantages, update policy            │
│  7. Repeat until convergence                                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Environment Setup

### Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| OS | Windows / Linux / macOS |
| GPU | Optional (CUDA 11.8+ for GPU training) |

### Virtual Environment & Dependencies

```bash
# Create and activate venv
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

# Install all dependencies
pip install pygame==2.6.1 torch==2.3.1 numpy==1.26.4 gymnasium==0.29.1 tensorboard==2.17.0 imageio==2.34.2
```

> **Note**: If you have an NVIDIA GPU, install the CUDA variant of PyTorch:
> `pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118`

### Project Folder Structure

```
ai-sandbox/
├── envs/
│   ├── __init__.py              # Makes envs a package
│   ├── car_env.py               # Gymnasium-compatible car environment
│   ├── physics.py               # Velocity, friction, collision math
│   └── track.py                 # Track geometry and wall definitions
├── agent/
│   ├── __init__.py
│   ├── ppo.py                   # PPO algorithm (update logic)
│   ├── policy_network.py        # Actor-Critic neural network
│   └── rollout_buffer.py        # Stores transitions for training
├── configs/
│   └── hyperparams.yaml         # All tunable hyperparameters
├── utils/
│   ├── logger.py                # TensorBoard wrapper
│   └── recorder.py              # GIF recording utility
├── checkpoints/                 # Saved model weights
├── runs/                        # TensorBoard log directory
├── train.py                     # Main training script
├── play.py                      # Run trained agent with rendering
├── record.py                    # Record gameplay to GIF
└── requirements.txt
```

---

## 3. Game Design (PyGame Physics Engine)

### 3.1 Physics Model

The car is a rigid body with position `(x, y)`, heading angle `θ`, speed `v`, and angular velocity `ω`.

```python
# envs/physics.py

import numpy as np

class CarPhysics:
    """Simplified 2D car physics with drift mechanics."""

    def __init__(self):
        self.x: float = 0.0
        self.y: float = 0.0
        self.angle: float = 0.0        # radians
        self.speed: float = 0.0        # pixels/frame
        self.angular_vel: float = 0.0  # radians/frame

        # Tunable constants
        self.MAX_SPEED = 8.0
        self.ACCELERATION = 0.3
        self.BRAKE_FORCE = 0.5
        self.FRICTION = 0.05           # linear drag
        self.ANGULAR_FRICTION = 0.1    # rotational drag
        self.TURN_RATE = 0.04          # steering sensitivity
        self.DRIFT_FACTOR = 0.92       # <1 = rear slides out

    def update(self, throttle: float, steering: float, dt: float = 1.0):
        """
        Args:
            throttle: [-1, 1] where -1=brake, 1=full gas
            steering: [-1, 1] where -1=left, 1=right
            dt: timestep multiplier
        """
        # Acceleration / braking
        if throttle > 0:
            self.speed += self.ACCELERATION * throttle * dt
        else:
            self.speed += self.BRAKE_FORCE * throttle * dt  # throttle is negative

        # Clamp speed
        self.speed = np.clip(self.speed, -self.MAX_SPEED * 0.3, self.MAX_SPEED)

        # Steering (only effective when moving)
        turn = self.TURN_RATE * steering * min(self.speed / 2.0, 1.0)
        self.angular_vel += turn * dt
        self.angular_vel *= (1.0 - self.ANGULAR_FRICTION)

        # Apply drift: blend forward direction with momentum direction
        self.angle += self.angular_vel * dt

        # Friction
        self.speed *= (1.0 - self.FRICTION)

        # Drift physics: lateral velocity bleeds off slower than forward
        forward_x = np.cos(self.angle) * self.speed * self.DRIFT_FACTOR
        forward_y = np.sin(self.angle) * self.speed * self.DRIFT_FACTOR

        # Update position
        self.x += forward_x * dt
        self.y += forward_y * dt

    def reset(self, x: float, y: float, angle: float = 0.0):
        self.x, self.y, self.angle = x, y, angle
        self.speed = 0.0
        self.angular_vel = 0.0
```

### 3.2 Track Design

The track is defined as two polylines (inner wall and outer wall). Checkpoints placed along the track measure forward progress.

```python
# envs/track.py

import numpy as np

class Track:
    """Defines track walls and checkpoints."""

    def __init__(self):
        # Define track as center-line points + width
        self.center_points = self._generate_oval(cx=400, cy=300, rx=300, ry=200, n=60)
        self.track_width = 80
        self.inner_walls, self.outer_walls = self._build_walls()
        self.checkpoints = self._build_checkpoints(n=20)

    def _generate_oval(self, cx, cy, rx, ry, n):
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        # Add noise for more interesting track shape
        noise = np.random.RandomState(42).uniform(-20, 20, n)
        points = []
        for i, a in enumerate(angles):
            x = cx + (rx + noise[i]) * np.cos(a)
            y = cy + (ry + noise[i]) * np.sin(a)
            points.append((x, y))
        return np.array(points)

    def _build_walls(self):
        """Build inner/outer walls using averaged normals to prevent jagged edges."""
        pts = self.center_points
        n = len(pts)

        # Compute per-segment normals
        seg_normals = []
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            length = np.hypot(dx, dy) + 1e-8
            seg_normals.append((-dy / length, dx / length))

        # Average normals at each vertex (from the segment before and after)
        # to produce smooth wall offsets
        inner, outer = [], []
        half_w = self.track_width / 2
        for i in range(n):
            nx = (seg_normals[(i - 1) % n][0] + seg_normals[i][0]) / 2
            ny = (seg_normals[(i - 1) % n][1] + seg_normals[i][1]) / 2
            nl = np.hypot(nx, ny) + 1e-8
            nx, ny = nx / nl, ny / nl  # re-normalize
            inner.append((pts[i][0] + nx * half_w, pts[i][1] + ny * half_w))
            outer.append((pts[i][0] - nx * half_w, pts[i][1] - ny * half_w))

        return np.array(inner), np.array(outer)

    def _build_checkpoints(self, n=20):
        indices = np.linspace(0, len(self.center_points) - 1, n, dtype=int)
        return [(self.inner_walls[i], self.outer_walls[i]) for i in indices]

    def get_wall_segments(self):
        """Returns list of ((x1,y1),(x2,y2)) line segments for collision."""
        segments = []
        for wall in [self.inner_walls, self.outer_walls]:
            for i in range(len(wall)):
                segments.append((wall[i], wall[(i + 1) % len(wall)]))
        return segments
```

### 3.3 Observation Space — What the Agent Sees

The agent receives a **1D vector** (no pixels), containing:

| Index | Feature | Range | Description |
|---|---|---|---|
| 0–7 | Raycast distances | [0, 1] | 8 rays evenly spaced around car, normalized by max distance (200px). 1=far, 0=touching wall |
| 8 | Speed | [0, 1] | Current speed / MAX_SPEED |
| 9 | Angular velocity | [-1, 1] | Normalized angular velocity |
| 10 | Drift angle | [-1, 1] | Angle between velocity vector and car heading (normalized by π) |
| 11 | Checkpoint direction | [-1, 1] | Signed angle to next checkpoint / π |

**Total observation size: 12**

```python
def _cast_rays(self, n_rays=8, max_dist=200.0):
    """Cast rays from car position, return normalized distances to nearest wall."""
    angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False) + self.car.angle
    distances = np.ones(n_rays)  # default = max (no hit)
    segments = self.track.get_wall_segments()

    for i, ray_angle in enumerate(angles):
        ray_end = (
            self.car.x + np.cos(ray_angle) * max_dist,
            self.car.y + np.sin(ray_angle) * max_dist,
        )
        closest = max_dist
        for seg_start, seg_end in segments:
            hit = self._ray_segment_intersection(
                (self.car.x, self.car.y), ray_end, seg_start, seg_end
            )
            if hit is not None:
                dist = np.hypot(hit[0] - self.car.x, hit[1] - self.car.y)
                closest = min(closest, dist)
        distances[i] = closest / max_dist

    return distances
```

### 3.4 Action Space

We use a **continuous** action space with 2 dimensions:

| Action | Range | Meaning |
|---|---|---|
| `throttle` | [-1.0, 1.0] | Brake ← 0 → Accelerate |
| `steering` | [-1.0, 1.0] | Left ← 0 → Right |

The PPO agent outputs the **mean** of a Gaussian for each action dimension. Standard deviations are learnable parameters.

### 3.5 Reward Function

> **⚠ Critical**: The reward function is the single most impactful design decision in RL. A bad reward function will prevent learning entirely.

**Dense reward** (given every timestep) + **sparse bonuses/penalties**:

| Event | Reward | Rationale |
|---|---|---|
| Checkpoint passed | **+10.0** | Primary progress signal |
| Speed while on track | **+0.1 × normalized_speed** | Encourages moving, not idling |
| Drift bonus | **+2.0 × abs(drift_angle) × speed** | Rewards controlled drifting |
| Directional progress | **+1.0 × speed × cos(angle_to_cp)** | Rewards heading toward next checkpoint |
| Wall collision | **−50.0** | Episode terminates |
| Idle penalty (speed < 0.5 for 60 frames) | **−10.0** | Prevents standing still |
| Lap completed | **+100.0** | Major milestone bonus |
| Time penalty | **−0.1** per step | Encourages faster completion |

```python
def _compute_reward(self, collision: bool) -> tuple[float, bool]:
    reward = 0.0
    done = False

    if collision:
        return -50.0, True

    # Progress reward: checkpoint crossing
    if self._crossed_checkpoint():
        reward += 10.0
        self.checkpoints_hit += 1
        if self.checkpoints_hit >= len(self.track.checkpoints):
            reward += 100.0  # lap complete
            done = True

    # Speed reward (only positive speed counts)
    norm_speed = max(self.car.speed, 0) / self.car.MAX_SPEED
    reward += 0.1 * norm_speed

    # Drift bonus
    drift_angle = self._get_drift_angle()
    if abs(drift_angle) > 0.15 and self.car.speed > 2.0:
        reward += 2.0 * abs(drift_angle) * norm_speed

    # Directional progress bonus (encourages heading toward checkpoint)
    cp_dir_angle = self._checkpoint_direction()
    progress_reward = (self.car.speed * np.cos(cp_dir_angle)) / self.car.MAX_SPEED
    reward += 1.0 * progress_reward

    # Idle penalty
    if self.car.speed < 0.5:
        self.idle_frames += 1
        if self.idle_frames > 60:
            reward -= 10.0
            done = True
    else:
        self.idle_frames = 0

    # Time penalty
    reward -= 0.1

    return reward, done
```

### 3.6 Full Environment (Gymnasium-Compatible)

```python
# envs/car_env.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from envs.physics import CarPhysics
from envs.track import Track

class CarDriftEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array", None], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.track = Track()
        self.car = CarPhysics()

        # Spaces
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # State tracking
        self.checkpoints_hit = 0
        self.idle_frames = 0
        self.step_count = 0
        self.max_steps = 2000

        # PyGame (lazy init)
        self.screen = None
        self.clock = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        start = self.track.center_points[0]
        self.car.reset(x=start[0], y=start[1], angle=0.0)
        self.checkpoints_hit = 0
        self.idle_frames = 0
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        self.car.update(throttle=action[0], steering=action[1])
        self.step_count += 1

        collision = self._check_collision()
        reward, done = self._compute_reward(collision)
        truncated = self.step_count >= self.max_steps

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), reward, done, truncated, {}

    def _get_obs(self):
        rays = self._cast_rays(n_rays=8)
        norm_speed = self.car.speed / self.car.MAX_SPEED
        norm_angvel = np.clip(self.car.angular_vel / 0.2, -1, 1)
        drift = self._get_drift_angle() / np.pi
        cp_dir = self._checkpoint_direction() / np.pi
        return np.concatenate([rays, [norm_speed, norm_angvel, drift, cp_dir]]).astype(np.float32)

    def _render_frame(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((800, 600))
            self.clock = pygame.time.Clock()
            pygame.display.set_caption("AI Sandbox — Car Drift")

        self.screen.fill((30, 30, 30))

        # Draw track walls
        if len(self.track.inner_walls) > 2:
            pygame.draw.lines(self.screen, (100, 100, 100), True,
                              self.track.inner_walls.astype(int).tolist(), 2)
            pygame.draw.lines(self.screen, (100, 100, 100), True,
                              self.track.outer_walls.astype(int).tolist(), 2)

        # Draw car
        car_rect = pygame.Surface((30, 16), pygame.SRCALPHA)
        car_rect.fill((0, 200, 80))
        rotated = pygame.transform.rotate(car_rect, -np.degrees(self.car.angle))
        rect = rotated.get_rect(center=(int(self.car.x), int(self.car.y)))
        self.screen.blit(rotated, rect)

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    # ... (_check_collision, _cast_rays, _ray_segment_intersection,
    #      _get_drift_angle, _checkpoint_direction, _crossed_checkpoint
    #      are implemented as described in sections above)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
```

---

## 4. Deep RL — How It Actually Works

### 4.1 Core Concepts (Quick Reference)

```
Agent    — the learner (our neural network)
State    — what the agent observes (12-dim vector)
Action   — what the agent does (throttle + steering)
Reward   — scalar feedback signal from the environment
Policy   — π(a|s): probability distribution over actions given state
Value    — V(s): expected cumulative future reward from state s
```

### 4.2 Why PPO Over DQN?

| Feature | DQN | PPO |
|---|---|---|
| Action space | Discrete only | Discrete + **Continuous** ✓ |
| Stability | Brittle, needs target networks + replay buffer | Clipping keeps updates stable ✓ |
| Sample efficiency | Better (replay buffer) | Worse (on-policy) |
| Implementation | Moderate | Moderate |
| Suitable for physics control | Poor | **Excellent** ✓ |

Our car needs continuous throttle/steering → **PPO is the natural choice**.

### 4.3 PPO Explained

```mermaid
flowchart TB
    A["1. Collect rollout\n(N=2048 steps)"] --> B["2. Compute advantages\nusing GAE(λ=0.95)"]
    B --> C["3. For K=10 epochs:"]
    C --> D["Split buffer into\nmini-batches of 64"]
    D --> E["Compute ratio:\nr(θ) = π_new(a|s) / π_old(a|s)"]
    E --> F["Clipped objective:\nmin(r·A, clip(r, 1±ε)·A)"]
    F --> G["Loss = -policy_loss\n+ 0.5·value_loss\n- 0.01·entropy"]
    G --> H["Backprop + optimizer step"]
    H --> D
```

**Key PPO Ideas:**

1. **Actor-Critic**: Two "heads" share a backbone. The **actor** outputs action probabilities; the **critic** estimates state value `V(s)`.

2. **Clipped Surrogate Objective**: Instead of trusting the gradient blindly, PPO clips the policy ratio `r(θ)` to `[1-ε, 1+ε]` (ε=0.2). This prevents destructively large updates.

3. **Generalized Advantage Estimation (GAE)**: Instead of raw returns, we compute a smoothed advantage that balances bias vs variance via parameter λ:

```
δ_t = r_t + γ·V(s_{t+1}) - V(s_t)           # TD error
A_t = Σ_{l=0}^{T-t} (γλ)^l · δ_{t+l}        # GAE
```

4. **Entropy Bonus**: Adding `H[π(·|s)]` to the loss encourages exploration. Without it, the policy collapses to deterministic actions too early.

### 4.4 Neural Network Architecture

```
Input (12) ──→ Linear(12, 128) ──→ Tanh
                                     │
                                     ├──→ Linear(128, 128) ──→ Tanh ──→ [Shared Backbone]
                                     │
                          ┌──────────┴──────────┐
                          │                     │
                   Actor Head              Critic Head
              Linear(128, 64) Tanh      Linear(128, 64) Tanh
              Linear(64, 2)  Tanh       Linear(64, 1)
                    │                         │
              action_mean               state_value V(s)
              (2 dims)                   (scalar)
                    │
              action_log_std
              (learnable param, 2 dims)
```

### 4.5 Full Policy Network Code

```python
# agent/policy_network.py

import torch
import torch.nn as nn
from torch.distributions import Normal

class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 2):
        super().__init__()

        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )

        # Actor head (outputs action means)
        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
            nn.Tanh(),  # bound actions to [-1, 1]
        )

        # Learnable log standard deviations (one per action dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

        # Critic head (outputs scalar value)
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
        """
        If action is None: sample a new action.
        If action is given: evaluate log_prob of that action (for PPO update).
        """
        action_mean, value = self.forward(obs)
        std = self.log_std.exp().expand_as(action_mean)
        dist = Normal(action_mean, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)  # sum over action dims
        entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy, value.squeeze(-1)
```

---

## 5. Training Loop — Step-by-Step

### 5.1 Rollout Buffer

```python
# agent/rollout_buffer.py

import numpy as np
import torch

class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def store(self, state, action, log_prob, reward, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, last_value: float, gamma: float = 0.99, lam: float = 0.95):
        """Compute Generalized Advantage Estimation and discounted returns."""
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        dones = np.array(self.dones)

        advantages = np.zeros_like(rewards)
        gae = 0.0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values[:-1]
        return advantages, returns

    def get_tensors(self, advantages, returns, device="cpu"):
        return {
            "states": torch.FloatTensor(np.array(self.states)).to(device),
            "actions": torch.FloatTensor(np.array(self.actions)).to(device),
            "old_log_probs": torch.FloatTensor(np.array(self.log_probs)).to(device),
            "advantages": torch.FloatTensor(advantages).to(device),
            "returns": torch.FloatTensor(returns).to(device),
        }

    def clear(self):
        self.__init__()
```

### 5.2 PPO Update Logic

```python
# agent/ppo.py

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
    def select_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action, log_prob, _, value = self.policy.get_action_and_value(state_t)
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

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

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

                # Policy loss (clipped surrogate)
                ratio = (new_log_probs - old_log_probs[idx]).exp()
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * advantages[idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(new_values, returns[idx])

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Track metrics
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - ratio.log()).mean().item()
                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += -entropy_loss.item()
                metrics["approx_kl"] += approx_kl

        # Average metrics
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
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
```

### 5.3 Main Training Script

```python
# train.py

import argparse
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from envs.car_env import CarDriftEnv
from agent.ppo import PPO
from agent.rollout_buffer import RolloutBuffer

def train(args):
    device = "cuda" if torch.cuda.is_available() and args.cuda else "cpu"
    print(f"Training on: {device}")

    env = CarDriftEnv(render_mode="human" if args.render else None)
    agent = PPO(
        obs_dim=12, act_dim=2, lr=args.lr, gamma=args.gamma, lam=args.lam,
        eps_clip=args.eps_clip, entropy_coef=args.entropy_coef,
        update_epochs=args.update_epochs, mini_batch_size=args.batch_size,
        device=device,
    )

    if args.resume:
        agent.load(args.resume)
        print(f"Resumed from {args.resume}")

    writer = SummaryWriter(log_dir=f"runs/{args.run_name}")
    buffer = RolloutBuffer()
    rollout_steps = args.rollout_steps  # e.g., 2048

    global_step = 0
    episode = 0
    episode_reward = 0.0
    state, _ = env.reset()

    for iteration in range(1, args.max_iterations + 1):
        buffer.clear()

        # ── Rollout Phase ──────────────────────────────────
        for step in range(rollout_steps):
            action, log_prob, value = agent.select_action(state)
            next_state, reward, done, truncated, _ = env.step(action)

            buffer.store(state, action, log_prob, reward, value, done or truncated)
            episode_reward += reward
            global_step += 1

            if done or truncated:
                writer.add_scalar("charts/episode_reward", episode_reward, global_step)
                writer.add_scalar("charts/episode_length", env.step_count, global_step)
                episode += 1
                print(f"Episode {episode:>5d} | Reward: {episode_reward:>8.1f} | Steps: {env.step_count}")
                episode_reward = 0.0
                state, _ = env.reset()
            else:
                state = next_state

        # ── Compute GAE ────────────────────────────────────
        with torch.no_grad():
            _, _, _, last_value = agent.policy.get_action_and_value(
                torch.FloatTensor(state).unsqueeze(0).to(device)
            )
            last_value = last_value.item()

        advantages, returns = buffer.compute_gae(last_value, args.gamma, args.lam)
        data = buffer.get_tensors(advantages, returns, device)

        # ── PPO Update ─────────────────────────────────────
        metrics = agent.update(data)

        # ── Logging ────────────────────────────────────────
        writer.add_scalar("losses/policy_loss", metrics["policy_loss"], global_step)
        writer.add_scalar("losses/value_loss", metrics["value_loss"], global_step)
        writer.add_scalar("losses/entropy", metrics["entropy"], global_step)
        writer.add_scalar("losses/approx_kl", metrics["approx_kl"], global_step)
        writer.add_scalar("charts/learning_rate", args.lr, global_step)

        # ── Checkpoint ─────────────────────────────────────
        if iteration % args.save_every == 0:
            path = f"checkpoints/ppo_iter_{iteration}.pt"
            agent.save(path)
            print(f"Checkpoint saved: {path}")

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
```

---

## 6. Hyperparameter Reference Table

| Parameter | Flag | Default | Effect | If Training is Unstable |
|---|---|---|---|---|
| **Learning rate** | `--lr` | `3e-4` | How fast weights update. Too high → divergence | Lower to `1e-4` |
| **Gamma (γ)** | `--gamma` | `0.99` | Discount factor. Higher → agent cares more about future | Keep 0.99 for most tasks |
| **Lambda (λ)** | `--lam` | `0.95` | GAE smoothing. Higher → lower bias, higher variance | Lower to 0.9 if noisy |
| **Epsilon clip** | `--eps-clip` | `0.2` | PPO clipping range. Smaller → more conservative updates | Lower to 0.1 |
| **Entropy coef** | `--entropy-coef` | `0.01` | Exploration strength. Higher → more random actions | Increase to 0.05 if stuck |
| **Value coef** | (code) | `0.5` | Weight of value loss in total loss | Rarely needs changing |
| **Update epochs** | `--update-epochs` | `10` | Passes over buffer per iteration | Lower to 4 if KL spikes |
| **Mini-batch size** | `--batch-size` | `64` | Samples per gradient step | Increase to 128 for stability |
| **Rollout steps** | `--rollout-steps` | `2048` | Steps collected before each update | Increase to 4096 for complex envs |
| **Max grad norm** | (code) | `0.5` | Gradient clipping threshold | Lower to 0.3 if exploding |
| **Log std init** | (code) | `0.0` | Initial action noise (exp(0)=1.0) | Start at -0.5 for less noise |
| **Max steps/episode** | (code) | `2000` | Prevents infinite episodes | Increase for larger tracks |

> **Tip**: If reward oscillates wildly, reduce `lr` and `eps_clip`. If reward flatlines, increase `entropy_coef` and `rollout_steps`.

---

## 7. Training Workflow — Full CLI Commands

### Launch Training

```bash
# Basic training (CPU, headless)
python train.py --max-iterations 500 --run-name experiment_01

# GPU training
python train.py --cuda --max-iterations 1000 --run-name gpu_run_01

# Training with live rendering (slower, for debugging)
python train.py --render --max-iterations 100
```

### Resume from Checkpoint

```bash
python train.py --resume checkpoints/ppo_iter_200.pt --max-iterations 500 --run-name resumed_run
```

### Monitor Training (separate terminal)

```bash
tensorboard --logdir runs/
# Open http://localhost:6006
```

### Play Trained Agent

```python
# play.py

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
        action, _, _ = agent.select_action(state)
        state, reward, done, truncated, _ = env.step(action)
        total_reward += reward
        if done or truncated:
            print(f"Episode reward: {total_reward:.1f}")
            total_reward = 0
            state, _ = env.reset()

if __name__ == "__main__":
    play("checkpoints/ppo_iter_500.pt")
```

### Expected Training Timeline

| Iteration | Episodes | Expected Behavior |
|---|---|---|
| 0–50 | ~0–100 | Random movement. Car crashes immediately. Reward: -50 to -40 |
| 50–150 | ~100–500 | Car learns to move forward, occasionally passes 1–2 checkpoints. Reward: -20 to +10 |
| 150–300 | ~500–2000 | Car navigates partial track, starts turning. Reward: +10 to +50 |
| 300–400 | ~2000–4000 | Consistent partial laps, early drift attempts. Reward: +50 to +120 |
| 400–500+ | ~4000+ | Full laps, controlled drifting, optimized racing line. Reward: +120 to +200+ |

---

## 8. Debugging & Common Failure Modes

### 8.1 Reward Not Increasing

| Cause | Diagnosis | Fix |
|---|---|---|
| Reward too sparse | Agent rarely gets positive signal | Add dense rewards (speed bonus, checkpoint proximity) |
| Learning rate too high | Loss oscillates, reward drops suddenly | Lower `lr` to `1e-4` or `5e-5` |
| Observation not informative | Agent can't distinguish states | Add more raycasts, verify normalization to [-1, 1] |
| Bug in reward function | Reward always returns same value | Log raw reward components separately |

### 8.2 Agent Stuck in Local Optima

**Symptom**: Agent learns to drive in circles or stay still.

```bash
# Fix 1: Increase entropy coefficient
python train.py --entropy-coef 0.05

# Fix 2: Reset log_std to encourage exploration (in code)
agent.policy.log_std.data.fill_(0.0)

# Fix 3: Add curriculum — start with wider track, narrow over time
```

### 8.3 Exploding Gradients

**Symptom**: `NaN` in loss values, reward shoots to ±inf.

```python
# Already handled in code — verify these are set:
nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)

# Additional safeguard: clamp log_std
self.log_std = nn.Parameter(torch.zeros(act_dim))
# In forward:
std = self.log_std.exp().clamp(min=1e-3, max=2.0)
```

### 8.4 PyGame Rendering Slowing Training

**Symptom**: Training runs at 60 FPS instead of thousands of steps/sec.

```python
# Fix: use render_mode=None during training (default)
env = CarDriftEnv(render_mode=None)  # No rendering, maximum speed

# Only render when playing the trained agent:
env = CarDriftEnv(render_mode="human")  # 60 FPS rendering
```

> **⚠ Warning**: Never train with `render_mode="human"`. It locks the game loop to 60 FPS. A single training run that takes 10 minutes headless will take **10+ hours** with rendering enabled.

### 8.5 Quick Diagnostic Checklist

```
□ Observation values are normalized to [-1, 1]?
□ Actions clipped to valid range?
□ Reward components logged separately in TensorBoard?
□ Advantages normalized before update?
□ Environment reset() returns correct initial state?
□ done flag set correctly on collision AND truncation?
□ No PyGame rendering during training?
□ Checkpoint loads correctly (test with play.py)?
```

### 8.6 Car Dies Instantly at Spawn

**Symptom**: Every episode ends at step 1 with reward −50.0.

**Cause**: Wall construction uses per-segment normals. When track noise creates sharp direction changes between adjacent center points, the normals flip and walls zigzag across the centerline, trapping the car inside a wall at spawn.

**Fix**: Average normals from adjacent segments at each vertex (implemented in `_build_walls`). This smooths the wall offset direction and prevents walls from crossing the centerline.

---

## 9. Visualizations & Portfolio Packaging

### 9.1 Record Gameplay GIFs

```python
# record.py

import torch
import numpy as np
import imageio
import pygame
from envs.car_env import CarDriftEnv
from agent.ppo import PPO

def record_gif(checkpoint: str, output: str = "gameplay.gif", max_frames: int = 500):
    env = CarDriftEnv(render_mode="rgb_array")
    agent = PPO(device="cpu")
    agent.load(checkpoint)
    agent.policy.eval()

    frames = []
    state, _ = env.reset()

    for _ in range(max_frames):
        action, _, _ = agent.select_action(state)
        state, reward, done, truncated, _ = env.step(action)

        # Capture frame
        frame = env._render_frame_rgb()  # returns np.array (H, W, 3)
        frames.append(frame)

        if done or truncated:
            break

    imageio.mimsave(output, frames, fps=30, loop=0)
    print(f"Saved {len(frames)} frames to {output}")
    env.close()

if __name__ == "__main__":
    record_gif("checkpoints/ppo_iter_500.pt")
```

### 9.2 TensorBoard Reward Curves

**Healthy training run:**
```
Reward
 200 ┤                                          ╭──────
 150 ┤                                    ╭─────╯
 100 ┤                              ╭─────╯
  50 ┤                     ╭────────╯
   0 ┤            ╭────────╯
 -50 ┤────────────╯
     └──────────────────────────────────────────────────
      0    100   200   300   400   500  iterations
```
Smooth upward curve with decreasing variance.

**Unhealthy training run (learning rate too high):**
```
Reward
 100 ┤      ╭╮          ╭╮
  50 ┤  ╭╮╭╯ ╰╮  ╭╮  ╭╯ ╰╮      ╭╮
   0 ┤╭╯ ╰╯   ╰╮╭╯╰╮╭╯   ╰╮╭╮╭─╯╰╮
 -50 ┤╯        ╰╯   ╰╯     ╰╯╰╯    ╰──
     └──────────────────────────────────────
      0    100   200   300   400   500
```
Wild oscillations — reduce `lr` and `eps_clip`.

### 9.3 Portfolio README Template

```markdown
# 🏎️ AI Sandbox — Deep RL Car Drifting Agent

> A PPO agent learns to drift a car around a procedural track,
> trained from scratch using PyTorch and a custom PyGame environment.

![Demo](gameplay.gif)

## Highlights
- **Custom physics engine** with realistic drift mechanics
- **PPO with GAE** implemented from scratch (no stable-baselines)
- **12-dimensional observation space** with raycasting
- Trained in ~30 minutes on CPU

## Results
| Metric | Value |
|--------|-------|
| Final avg reward | 187.3 |
| Training time | 28 min (CPU) |
| Convergence | ~350 iterations |

## Quick Start
pip install -r requirements.txt
python train.py --max-iterations 500
python play.py  # watch the trained agent

## Tech Stack
Python · PyTorch · PyGame · Gymnasium · TensorBoard
```

> **What makes this project stand out in a portfolio:**
> - You built the environment *and* the agent from scratch
> - The GIF shows a visually clear before/after (random → skilled)
> - The TensorBoard curves prove real training happened
> - The code is modular and well-documented

---

## Quick Reference — File → Responsibility Map

| File | Lines (approx) | Core Responsibility |
|---|---|---|
| `envs/physics.py` | ~60 | Car physics: velocity, drift, friction |
| `envs/track.py` | ~70 | Track generation, walls, checkpoints |
| `envs/car_env.py` | ~180 | Gymnasium env: obs, reward, render |
| `agent/policy_network.py` | ~55 | Actor-Critic neural network |
| `agent/rollout_buffer.py` | ~60 | Transition storage + GAE computation |
| `agent/ppo.py` | ~110 | PPO update algorithm |
| `train.py` | ~90 | Training loop + TensorBoard logging |
| `play.py` | ~25 | Render trained agent |
| `record.py` | ~30 | Record gameplay to GIF |

**Total**: ~680 lines of meaningful code for a complete deep RL project.

---

## 9. Multi-Agent Competitive Racing

### Setup
- **Green Car (Ghost)**: 12-dim observation space, policy frozen via `torch.no_grad()`.
- **Red Car (Competitor)**: 15-dim observation space (includes distance to Green, relative angle, and relative speed).

### Reward System
- Continuous `+1.0` reward for every frame spent ahead of Green.
- Massive `+200.0` jackpot for finishing the lap before Green.

### Future Grand Prix Curriculum Strategy
- **Step 1**: Transfer-learn Green on the new track (solo).
- **Step 2**: Transfer-learn Red against the new Green Ghost.
