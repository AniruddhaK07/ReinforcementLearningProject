import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from envs.physics import CarPhysics
from envs.track import Track


class CarDriftEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array", None], "render_fps": 60}

    def __init__(self, render_mode=None, frame_skip=1):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.track = Track()
        self.car = CarPhysics()

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.checkpoints_hit = 0
        self.next_checkpoint = 0
        self.idle_frames = 0
        self.step_count = 0
        self.max_steps = 2000

        self.screen = None
        self.clock = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        start = self.track.center_points[0]
        # Compute initial angle toward second center point
        p1 = self.track.center_points[1]
        angle = np.arctan2(p1[1] - start[1], p1[0] - start[0])
        self.car.reset(x=start[0], y=start[1], angle=angle)
        self.checkpoints_hit = 0
        self.next_checkpoint = 0
        self.idle_frames = 0
        self.step_count = 0
        self.last_steering = 0.0
        return self._get_obs(), {}

    def step(self, action):
        reward_sum = 0.0
        done = False
        truncated = False

        # Penalize steering changes (hesitation/wiggling)
        steering_change = abs(float(action[1]) - self.last_steering)
        self.last_steering = float(action[1])

        for _ in range(self.frame_skip):
            self.car.update(throttle=float(action[0]), steering=float(action[1]))
            self.step_count += 1

            collision = self._check_collision()
            reward, done = self._compute_reward(collision)
            truncated = self.step_count >= self.max_steps
            reward_sum += reward

            if done or truncated:
                break

        # Apply steering change penalty
        reward_sum -= 0.05 * steering_change

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), reward_sum, done, truncated, {}

    def _get_obs(self):
        rays = self._cast_rays(n_rays=8)
        norm_speed = self.car.speed / self.car.MAX_SPEED
        norm_angvel = np.clip(self.car.angular_vel / 0.2, -1, 1)
        drift = self._get_drift_angle() / np.pi
        cp_dir = self._checkpoint_direction() / np.pi
        return np.concatenate([rays, [norm_speed, norm_angvel, drift, cp_dir]]).astype(np.float32)

    def _cast_rays(self, n_rays=8, max_dist=200.0):
        angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False) + self.car.angle
        distances = np.ones(n_rays)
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

    def _ray_segment_intersection(self, ray_origin, ray_end, seg_start, seg_end):
        """Compute intersection of ray (origin->end) with segment (start->end).
        Returns (x, y) of intersection or None."""
        ox, oy = ray_origin
        dx, dy = ray_end[0] - ox, ray_end[1] - oy
        sx, sy = seg_start
        ex, ey = seg_end
        sdx, sdy = ex - sx, ey - sy

        denom = dx * sdy - dy * sdx
        if abs(denom) < 1e-10:
            return None

        t = ((sx - ox) * sdy - (sy - oy) * sdx) / denom
        u = ((sx - ox) * dy - (sy - oy) * dx) / denom

        if 0 <= t <= 1 and 0 <= u <= 1:
            return (ox + t * dx, oy + t * dy)
        return None

    def _check_collision(self):
        """Check if car collides with any wall segment."""
        car_radius = 15.0  # approximate car as circle
        for seg_start, seg_end in self.track.get_wall_segments():
            dist = self._point_segment_distance(
                (self.car.x, self.car.y), seg_start, seg_end
            )
            if dist < car_radius:
                return True
        return False

    def _point_segment_distance(self, point, seg_start, seg_end):
        """Distance from a point to a line segment."""
        px, py = point
        sx, sy = seg_start
        ex, ey = seg_end
        dx, dy = ex - sx, ey - sy
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq < 1e-10:
            return np.hypot(px - sx, py - sy)
        t = max(0, min(1, ((px - sx) * dx + (py - sy) * dy) / seg_len_sq))
        proj_x = sx + t * dx
        proj_y = sy + t * dy
        return np.hypot(px - proj_x, py - proj_y)

    def _get_drift_angle(self):
        """Angle between car heading and velocity direction."""
        if abs(self.car.speed) < 0.1:
            return 0.0
        vel_angle = np.arctan2(self.car.vy, self.car.vx)
        drift = self.car.angle - vel_angle
        # Normalize to [-pi, pi]
        drift = (drift + np.pi) % (2 * np.pi) - np.pi
        return drift

    def _checkpoint_direction(self):
        """Signed angle from car heading to the next checkpoint midpoint."""
        if self.next_checkpoint >= len(self.track.checkpoints):
            return 0.0
        cp_inner, cp_outer = self.track.checkpoints[self.next_checkpoint]
        mid_x = (cp_inner[0] + cp_outer[0]) / 2
        mid_y = (cp_inner[1] + cp_outer[1]) / 2
        angle_to_cp = np.arctan2(mid_y - self.car.y, mid_x - self.car.x)
        diff = angle_to_cp - self.car.angle
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        return diff

    def _crossed_checkpoint(self):
        """Check if car has crossed the next checkpoint."""
        if self.next_checkpoint >= len(self.track.checkpoints):
            return False
        cp_inner, cp_outer = self.track.checkpoints[self.next_checkpoint]
        mid_x = (cp_inner[0] + cp_outer[0]) / 2
        mid_y = (cp_inner[1] + cp_outer[1]) / 2
        dist = np.hypot(self.car.x - mid_x, self.car.y - mid_y)
        if dist < self.track.track_width * 0.8:
            self.next_checkpoint += 1
            return True
        return False

    def _compute_reward(self, collision: bool) -> tuple:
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

        # Speed reward & Drift bonus rebalanced based on straight vs turn
        norm_speed = max(self.car.speed, 0) / self.car.MAX_SPEED
        cp_dir_angle = self._checkpoint_direction()
        
        is_turn = abs(cp_dir_angle) > 0.2
        if is_turn:
            # On turns: lower speed reward (encourage braking/control), higher drift reward
            reward += 0.05 * norm_speed
            drift_angle = self._get_drift_angle()
            if abs(drift_angle) > 0.15 and self.car.speed > 2.0 and np.cos(cp_dir_angle) > 0.5:
                reward += 0.8 * abs(drift_angle) * norm_speed
        else:
            # On straights: higher speed reward, no drift reward
            reward += 0.3 * norm_speed

        # Directional progress bonus (encourages heading toward checkpoint)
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

    def _render_frame(self):
        if self.screen is None:
            import os
            os.environ['SDL_VIDEO_WINDOW_POS'] = "100,100"
            pygame.init()
            self.screen = pygame.display.set_mode((1280, 720))
            self.clock = pygame.time.Clock()
            pygame.display.set_caption("AI Sandbox \u2014 Grand Prix Solo")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                import sys
                sys.exit(0)

        self.screen.fill((30, 30, 30))

        # Draw track walls
        if len(self.track.inner_walls) > 2:
            pygame.draw.lines(self.screen, (100, 100, 100), True,
                              self.track.inner_walls.astype(int).tolist(), 2)
            pygame.draw.lines(self.screen, (100, 100, 100), True,
                              self.track.outer_walls.astype(int).tolist(), 2)

        # Draw checkpoints
        for i, (cp_inner, cp_outer) in enumerate(self.track.checkpoints):
            if i == len(self.track.checkpoints) - 1:
                color = (255, 0, 0) # Finish line
            elif i == self.next_checkpoint:
                color = (255, 255, 0) # Current target
            elif i == 0:
                color = (0, 255, 0) # Start line
            elif i < self.next_checkpoint:
                color = (0, 80, 0)
            else:
                color = (60, 60, 60)
            width = 3 if i in [0, len(self.track.checkpoints)-1] else 1
            pygame.draw.line(self.screen, color,
                             (int(cp_inner[0]), int(cp_inner[1])),
                             (int(cp_outer[0]), int(cp_outer[1])), width)

        # Draw car
        car_surface = pygame.Surface((30, 16), pygame.SRCALPHA)
        car_surface.fill((0, 200, 80))
        rotated = pygame.transform.rotate(car_surface, -np.degrees(self.car.angle))
        rect = rotated.get_rect(center=(int(self.car.x), int(self.car.y)))
        self.screen.blit(rotated, rect)

        # HUD
        font = pygame.font.SysFont(None, 24)
        info = f"Speed: {self.car.speed:.1f}  CP: {self.checkpoints_hit}/{len(self.track.checkpoints)}  Step: {self.step_count}"
        text_surf = font.render(info, True, (200, 200, 200))
        self.screen.blit(text_surf, (10, 10))

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def _render_frame_rgb(self):
        """Render frame and return as numpy RGB array."""
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((1280, 720), pygame.HIDDEN)
            self.clock = pygame.time.Clock()

        self._render_frame()
        return np.transpose(
            np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
        ).copy()

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
