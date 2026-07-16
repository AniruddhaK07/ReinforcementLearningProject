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
