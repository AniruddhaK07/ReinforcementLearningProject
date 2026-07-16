import numpy as np
import imageio


def record_gif(env, agent, output_path: str = "gameplay.gif", max_frames: int = 500):
    """Record an episode as a GIF."""
    frames = []
    state, _ = env.reset()

    for _ in range(max_frames):
        action, _, _ = agent.select_action(state)
        state, reward, done, truncated, _ = env.step(action)
        frame = env._render_frame_rgb()
        frames.append(frame)
        if done or truncated:
            break

    imageio.mimsave(output_path, frames, fps=30, loop=0)
    print(f"Saved {len(frames)} frames to {output_path}")
