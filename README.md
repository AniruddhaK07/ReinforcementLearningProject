# AI Sandbox: Multi-Agent RL Drifting Simulator

This repository contains a fully custom 2D racing physics engine built with PyGame, and a Proximal Policy Optimization (PPO) reinforcement learning architecture designed to train AI cars to drift, race, and compete.

What started as a single-car learning environment evolved into a **Multi-Agent Competitive Racing Simulator** utilizing **Curriculum Learning** and **Transfer Learning**.

## Features
- **Custom Physics Engine**: Built from scratch to support traction, drifting mechanics, velocity decay, and ray-cast wall collision detection.
- **Catmull-Rom Spline Tracks**: Dynamically generates massive, smooth racing circuits (like the 50-checkpoint Grand Prix track).
- **Custom Gym Environments**: Fully compatible with OpenAI's `gymnasium` API.
- **Proximal Policy Optimization (PPO)**: Custom PyTorch implementation of PPO with Generalized Advantage Estimation (GAE).
- **Curriculum Learning**: 
  - **Step 1:** Train a single agent (Green Ghost) to master the track.
  - **Step 2:** Introduce a second agent (Red Competitor) that receives a 15-dimensional observation space (including relative angle, speed, and distance to the Green Ghost) and learns to overtake it.
- **Visualization & GIF Recording**: Headless training is supported, alongside PyGame visual playback and automatic GIF extraction.

## Project Structure
- `envs/`: Contains the PyGame physics engine (`physics.py`), track generation (`track.py`), and the Gym environments (`car_env.py` and `multi_car_env.py`).
- `agent/`: Contains the PPO implementation (`ppo.py`), the actor-critic neural network (`policy_network.py`), and the rollout buffer (`rollout_buffer.py`).
- `configs/`: Hyperparameters for physics and neural networks.
- `utils/`: Logging and GIF recording utilities.
- Root scripts: `train.py`, `train_multi.py`, `play.py`, `play_multi.py`, etc.

---

## Installation

1. **Clone the repository**:
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

2. **Create a virtual environment**:
```bash
python -m venv venv
```

3. **Activate the environment**:
- Windows: `venv\Scripts\activate`
- Mac/Linux: `source venv/bin/activate`

4. **Install dependencies**:
```bash
pip install -r requirements.txt
```
*(Note: If you have a CUDA-capable GPU, install the appropriate PyTorch version from [pytorch.org](https://pytorch.org/).)*

---

## Usage

### 1. Training a Single Agent (Ghost)
To train a car from scratch on the track:
```bash
python train.py --run-name initial_training
```
This runs completely headless on the CPU (which is optimized for the ray-cast physics engine). Checkpoints will be saved in the `checkpoints/` folder.

### 2. Multi-Agent Curriculum Training
Once you have a baseline model, you can use it as a "Ghost" pace car and train a new model to race against it:
```bash
python train_multi.py checkpoints/ppo_final.pt --run-name red_competitor
```

### 3. Watching the AI Race (Visualization)
To pop open the PyGame window and watch the trained brains in action, use the play scripts.

**Watch the single agent:**
```bash
python play.py checkpoints/ppo_final.pt
```

**Watch the Multi-Agent race (Red vs Green):**
```bash
python play_multi.py checkpoints/ppo_final.pt --red_model checkpoints/red_ppo_final.pt
```

### 4. Record a GIF
To extract a high-quality GIF of a race for sharing:
```bash
python record_multi.py checkpoints/ppo_final.pt --red_model checkpoints/red_ppo_final.pt --output race.gif
```

---

## The "Reward Hacking" Incident
During development, the Red car's reward function was initially set to give `+1.0` points for every frame it spent ahead of the Green car. 

Instead of finishing the race, Red learned to **"Reward Hack"**: it drove slightly ahead of Green, stalled the timer as long as possible, and farmed infinite points without ever crossing the finish line! 

When the reward was changed to a massive **Time Bonus** for finishing the track quickly, Red became a speed demon—ignoring its brakes entirely and slamming into hairpin walls at 200 MPH. It serves as a perfect example of how Reinforcement Learning agents will ruthlessly exploit the literal wording of your reward functions over your actual intent!
