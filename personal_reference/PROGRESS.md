# AI Sandbox — Build Progress

> **Last updated**: 2026-07-16 18:08 IST  
> **Status**: Multi-Agent (Red vs Green) environment created.

---

## ✅ Completed Steps

### 1. All 16 source files created
Every file from the documentation has been written in full, including all helper methods that were only stubs in the doc.

| Package | File | Status |
|---------|------|--------|
| `envs/` | `__init__.py` | ✅ Done |
| `envs/` | `physics.py` (~50 lines) | ✅ Done (constants fixed) |
| `envs/` | `track.py` (~55 lines) | ✅ Done (rewritten — see below) |
| `envs/` | `car_env.py` (~280 lines, all helpers implemented) | ✅ Done (reward fixed) |
| `agent/` | `__init__.py` | ✅ Done |
| `agent/` | `policy_network.py` (~55 lines) | ✅ Done |
| `agent/` | `rollout_buffer.py` (~55 lines) | ✅ Done |
| `agent/` | `ppo.py` (~110 lines) | ✅ Done |
| `configs/` | `hyperparams.yaml` | ✅ Done |
| `utils/` | `__init__.py` | ✅ Done |
| `utils/` | `logger.py` | ✅ Done |
| `utils/` | `recorder.py` | ✅ Done |
| root | `train.py` (~100 lines) | ✅ Done |
| root | `play.py` (~25 lines) | ✅ Done |
| root | `record.py` (~35 lines) | ✅ Done |
| root | `requirements.txt` | ✅ Done |

### 2. Virtual environment created
- `venv/` exists at project root
- Created with `python -m venv venv`

### 3. Dependencies installed
- All packages confirmed installed: `pygame`, `numpy`, `gymnasium`, `tensorboard`, `imageio`, `torch` (CUDA 12.8)
- Smoke test passed: `from envs.car_env import CarDriftEnv; from agent.ppo import PPO; print('OK')`

### 4. Bugs from previous session fixed (2026-07-16)
A previous lower-model session introduced several bugs. All were identified and fixed:

| Bug | File | What Was Wrong | Fix Applied |
|-----|------|---------------|-------------|
| Open track | `track.py` | Changed from closed oval (`_generate_oval`) to open sine-wave path (`_generate_path`) | Restored closed oval with noise, `get_wall_segments` wraps with `% n` |
| Jagged walls | `track.py` | Per-segment normals caused zigzag walls, car spawned inside walls (instant collision) | Averaged vertex normals from adjacent segments for smooth walls |
| Wrong physics | `physics.py` | `ANGULAR_FRICTION=0.2` (should be 0.1), `DRIFT_FACTOR=1.0` (should be 0.92) | Restored to spec values from `hyperparams.yaml` |
| Bad reward | `car_env.py` | Missing speed bonus (+0.1×speed), missing drift bonus (+2.0×drift×speed), replaced with untested progress reward | Restored all 3 reward components: speed bonus, drift bonus, plus kept progress reward at 1.0× |

### 5. Training started
- Sanity check (5 iterations, 256 rollout steps) passed — episodes surviving 28–306 steps
- Full training (500 iterations, 2048 rollout steps) launched headless on CPU

### 6. Multi-Agent Competitive Racing (Red vs Green)
- Created `envs/multi_car_env.py` featuring a `MultiCarDriftEnv`.
- Architecture: "Ghost" Pace Car (Green) driven by a frozen, pre-trained policy vs. Learning Competitor (Red).
- The Red Car's observation space is 15-dimensional (includes distance, relative angle, and relative speed to Green Car).
- Reward function for Red includes overtaking bonuses (`+1` for leading, `+200` jackpot for winning).
- Created `train_multi.py` and `play_multi.py` for this new architecture.
- Red car has successfully trained against Green up to 200 iterations and dominates the race.
- Created `record_multi.py` for GIF generation.
- Added `--resume-red` flag to `train_multi.py` for picking up training from checkpoints.

---

## ❌ Remaining Steps (Resume Here)

### Step A — Monitor training with TensorBoard
```bash
venv\Scripts\tensorboard --logdir runs/
# Open http://localhost:6006
```

### Step B — Play trained agent
```bash
venv\Scripts\python play.py checkpoints/ppo_iter_500.pt
# Or use ppo_final.pt if training completed
venv\Scripts\python play.py checkpoints/ppo_final.pt
```

### Step C — Record GIF
```bash
venv\Scripts\python record.py checkpoints/ppo_final.pt --output gameplay.gif
```

### Step D — If learning flatlines again
```bash
# Increase entropy coefficient for more exploration
venv\Scripts\python train.py --entropy-coef 0.05 --resume checkpoints/ppo_final.pt --run-name entropy_boost

# Or increase rollout steps for better advantage estimates
venv\Scripts\python train.py --rollout-steps 4096 --resume checkpoints/ppo_final.pt --run-name longer_rollout
```

---

## ⏳ Upcoming Steps
- Step A: Design a massive "Grand Prix" track with more hairpins and straights.
- Step B: Use 2-Step Curriculum Learning (Transfer learn Green solo, then Transfer learn Red against Green).

---

## Notes
- The `car_env.py` includes fully implemented: `_check_collision`, `_point_segment_distance`, `_ray_segment_intersection`, `_get_drift_angle`, `_checkpoint_direction`, `_crossed_checkpoint`, `_render_frame_rgb` — these were stubs in the doc.
- `log_std` clamping (`min=1e-3, max=2.0`) added to `policy_network.py` as recommended in Section 8.3.
- `train.py` creates `checkpoints/` and `runs/` dirs automatically via `os.makedirs`.
- If GPU is available and CUDA works, use `--cuda` flag and install torch with CUDA index URL instead.
- **Track geometry**: Uses vertex-averaged normals for wall construction to prevent jagged walls at noisy points. This is a deviation from the doc's per-segment normal approach but is necessary for correctness.
- **Reward function**: Includes an extra "directional progress" reward (+1.0 × speed × cos(angle_to_checkpoint) / MAX_SPEED) not in the original doc. This encourages the agent to head toward the next checkpoint and was kept from the previous session's changes.

---

## 🚀 Codebase Optimization & Audit (2026-07-17)

We conducted a comprehensive audit of the reinforcement learning pipeline and implemented several critical upgrades to training speed, stability, network architecture, physics simulation correctness, and performance.

### 1. Training Stability & Speed
- **Mini-Batch Advantage Normalization**: Shifted advantage normalization from global (across the whole rollout buffer) to per-mini-batch. This standardizes gradient steps during updates and mitigates outlier gradient spikes.
- **Value Loss Clipping (Dual Clipping)**: Implemented PPO value function clipping. The value function loss is now clipped based on `eps_clip` relative to `old_values`, stabilizing critic updates and preventing policy deterioration.
- **Done vs. Truncation Boundary GAE**: Corrected GAE bootstrapping. When an episode is truncated (reaches `max_steps`), the bootstrap value is computed using the critic network on the true `next_state` rather than resetting to `0.0`. GAE recursion is now correctly masked at trajectory boundaries (`dones` or `truncateds`) to prevent information leakage across episodes.

### 2. Neural Network Architecture
- **Separate Actor & Critic Networks**: Decoupled the actor and critic networks by replacing the shared backbone with separate hidden trunks (256 units wide). This prevents representation conflicts where large value prediction gradients corrupt policy representation.
- **Orthogonal Weight Initialization**: Implemented orthogonal initialization (the gold standard for PPO) with specific variance scaling:
  - Policy output layer weight scaled by `0.01` to encourage maximum initial exploration.
  - Critic output layer weight scaled by `1.0` to match returns.
  - Intermediate linear layers with Tanh activations scaled by `sqrt(2)`.

### 3. Physics & Environment Correctness
- **Real Drifting Dynamics**: Fixed a critical physics bug in `physics.py` where the car's 2D velocity vector was mathematically locked to its heading (`self.angle`). We now track the 2D velocity vector `(vx, vy)` explicitly, updating it by blending target velocity and current velocity via `DRIFT_FACTOR` (sideslip).
- **Drift Angle Correction**: Fixed `_get_drift_angle()` in `car_env.py` and `multi_car_env.py` to use `self.car.vy` and `self.car.vx` instead of heading trigonometric components, resolving a bug where the drift angle was always `0.0` and the drift bonus was never awarded.
- **Frame-Skipping Option**: Introduced a `frame_skip` constructor parameter to `CarDriftEnv` and `MultiCarDriftEnv`. By setting `frame_skip=2` during training, training updates are accelerated by ~2x without losing physical fidelity, while rendering and recording default to `frame_skip=1` for smooth 60 FPS visuals.

### 4. Performance & Logging
- **Pre-allocated Rollout Buffer**: Replaced the dynamically growing list-based rollout buffer with pre-allocated NumPy arrays of static size `rollout_steps`. This eliminates frequent CPU allocations and memory copying, leveraging `torch.as_tensor()` to load data to devices.
- **CUDA Support in Multi-Car Training**: Added the `--cuda` flag to `train_multi.py` to support GPU-accelerated training.
- **Logging & Observability**: Added TensorBoard logging of Approximated KL Divergence to multi-agent training.
- **Early Stopping**: Added an early stopping condition in `train.py` (when the last 10 episodes' mean reward is $\ge 180.0$) and `train_multi.py` ($\ge 350.0$) to avoid redundant iteration runs.

---

## ⚡ Parallel Vectorized Training (Added 2026-07-17)

To unlock maximum GPU utilization and solve the CPU raycasting bottleneck, we implemented **Option 1: Parallel Vectorized Environments**:

- **Multiprocessing Environments**: Created [train_vector.py](file:///C:/Users/ASUS/Desktop/A/projects/new/train_vector.py) using Gymnasium's `AsyncVectorEnv`. It launches multiple parallel environment instances across separate CPU cores, parallelizing physics updates and raycast collision computations.
- **Batched Decision-Making**: Upgraded the PPO agent's `select_action` and the `RolloutBuffer` to natively support batched observation tensors and store batch transitions in a single indexing operation.
- **Bootstrapping terminal states in vector spaces**: Handled GAE boundary conditions for parallel environments by extracting terminal observations from `infos` during automatic environment resets and calculating true bootstrapped values when truncated.

### How to Run:
```powershell
# Train 8 parallel environments using CPU multiprocessing (extremely fast, ~2-4 minutes to converge)
venv\Scripts\python train_vector.py --num-envs 8

# Train 8 parallel environments using GPU-accelerated CUDA policy updates
venv\Scripts\python train_vector.py --num-envs 8 --cuda
```

---

## 🏁 Current Status & Transfer Learning Plan (2026-07-18)

### 1. Rebalanced Environment Dynamics
- **Steering Smoothness Penalty**: Added a wiggling penalty to `envs/car_env.py` and `envs/multi_car_env.py` (`-0.05 * abs(current_steering - last_steering)`) to eliminate high-frequency wiggling/hesitation.
- **Straight vs Curve Rewards**:
  - **Straights**: High speed reward (`0.3 * norm_speed`) and 0 drift bonus to encourage full acceleration.
  - **Curves**: Lower speed reward (`0.05 * norm_speed`) to encourage deceleration, and higher drift bonus (`0.8 * abs(drift_angle) * norm_speed`).
- **Deterministic Inference**: Configured `play.py` and `record.py` to evaluate the agent deterministically (`deterministic=True`), bypassing exploratory Gaussian noise during visual checks.

### 2. Horseshoe Turnaround (Track Modification)
- Updated [envs/track.py](file:///C:/Users/ASUS/Desktop/A/projects/new/envs/track.py) to smooth the sharp chicane into a wide, sweeping horseshoe turnaround loop. This prevents track self-intersection/pinching and allows the car to maintain speed, making it navigable with standard observations.

### 3. Next Steps (Transfer Learning Fine-Tuning)
In the next session, you can perform transfer learning to adapt the pre-trained agent (`checkpoints/ppo_final.pt`) to the new track layout using this command:

```powershell
# Fine-tune the pre-trained model on the new track layout (runs 50 iterations, ~15 mins)
venv\Scripts\python train_vector.py --num-envs 8 --max-iterations 50 --no-early-stop --resume checkpoints/ppo_final.pt --run-name vector_transfer_learning
```
