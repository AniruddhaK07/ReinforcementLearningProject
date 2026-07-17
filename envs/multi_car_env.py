import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import torch
from envs.physics import CarPhysics
from envs.track import Track


class MultiCarDriftEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array", None], "render_fps": 60}

    def __init__(self, ghost_policy=None, render_mode=None, frame_skip=1):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.track = Track()
        
        # Red car (Learner) and Green car (Ghost)
        self.car_red = CarPhysics()
        self.car_green = CarPhysics()
        
        self.ghost_policy = ghost_policy

        # Red car's observation space: 12 (standard) + 3 (relative ghost info) = 15
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(15,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.cp_hit_red = 0
        self.cp_hit_green = 0
        self.next_cp_red = 0
        self.next_cp_green = 0
        
        self.idle_frames = 0
        self.step_count = 0
        self.max_steps = 2000

        self.screen = None
        self.clock = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        start = self.track.center_points[0]
        p1 = self.track.center_points[1]
        angle = np.arctan2(p1[1] - start[1], p1[0] - start[0])
        
        # Spawn cars side-by-side or slightly staggered
        # Offset them from the centerline
        nx, ny = -np.sin(angle), np.cos(angle)
        
        self.car_red.reset(x=start[0] - nx * 15, y=start[1] - ny * 15, angle=angle)
        self.car_green.reset(x=start[0] + nx * 15, y=start[1] + ny * 15, angle=angle)
        
        self.cp_hit_red = 0
        self.cp_hit_green = 0
        self.next_cp_red = 0
        self.next_cp_green = 0
        self.idle_frames = 0
        self.step_count = 0
        self.last_steering_red = 0.0
        
        return self._get_obs_red(), {}

    def step(self, action_red):
        # 1. Get Ghost action
        action_green = np.array([0.0, 0.0])
        if self.ghost_policy is not None:
            obs_green = self._get_obs_green()
            with torch.no_grad():
                device = next(self.ghost_policy.parameters()).device
                obs_t = torch.tensor(obs_green, dtype=torch.float32).unsqueeze(0).to(device)
                mean, _ = self.ghost_policy(obs_t)
                action_green = mean.squeeze(0).cpu().numpy()
        else:
            action_green = np.array([0.5, 0.0])  # fallback

        steering_change = abs(float(action_red[1]) - self.last_steering_red)
        self.last_steering_red = float(action_red[1])

        for _ in range(self.frame_skip):
            # 2. Update physics
            self.car_red.update(throttle=float(action_red[0]), steering=float(action_red[1]))
            self.car_green.update(throttle=float(action_green[0]), steering=float(action_green[1]))
            self.step_count += 1

            # 3. Handle ghost logic
            self._check_and_update_cp_green()
            if self._check_collision(self.car_green):
                self.car_green.speed *= 0.5 

            # 4. Red car logic & reward
            collision_red = self._check_collision(self.car_red)
            reward, done = self._compute_reward_red(collision_red)
            truncated = self.step_count >= self.max_steps
            reward_sum += reward

            if done or truncated:
                break

        # Apply steering change penalty
        reward_sum -= 0.05 * steering_change

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs_red(), reward_sum, done, truncated, {}

    def _get_obs_green(self):
        # Ghost needs standard 12-dim observation to function
        rays = self._cast_rays(self.car_green, n_rays=8)
        norm_speed = self.car_green.speed / self.car_green.MAX_SPEED
        norm_angvel = np.clip(self.car_green.angular_vel / 0.2, -1, 1)
        drift = self._get_drift_angle(self.car_green) / np.pi
        cp_dir = self._checkpoint_direction(self.car_green, self.next_cp_green) / np.pi
        return np.concatenate([rays, [norm_speed, norm_angvel, drift, cp_dir]]).astype(np.float32)

    def _get_obs_red(self):
        # Red gets 12-dim + 3-dim opponent info
        rays = self._cast_rays(self.car_red, n_rays=8)
        norm_speed = self.car_red.speed / self.car_red.MAX_SPEED
        norm_angvel = np.clip(self.car_red.angular_vel / 0.2, -1, 1)
        drift = self._get_drift_angle(self.car_red) / np.pi
        cp_dir = self._checkpoint_direction(self.car_red, self.next_cp_red) / np.pi
        
        # Opponent info
        dist_to_green = np.hypot(self.car_green.x - self.car_red.x, self.car_green.y - self.car_red.y) / 800.0
        angle_to_green = np.arctan2(self.car_green.y - self.car_red.y, self.car_green.x - self.car_red.x)
        rel_angle = (angle_to_green - self.car_red.angle + np.pi) % (2 * np.pi) - np.pi
        rel_speed = (self.car_green.speed - self.car_red.speed) / self.car_red.MAX_SPEED
        
        opp_info = [dist_to_green, rel_angle / np.pi, rel_speed]
        
        return np.concatenate([rays, [norm_speed, norm_angvel, drift, cp_dir], opp_info]).astype(np.float32)

    def _cast_rays(self, car, n_rays=8, max_dist=200.0):
        angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False) + car.angle
        distances = np.ones(n_rays)
        segments = self.track.get_wall_segments()
        for i, ray_angle in enumerate(angles):
            ray_end = (car.x + np.cos(ray_angle) * max_dist, car.y + np.sin(ray_angle) * max_dist)
            closest = max_dist
            for seg_start, seg_end in segments:
                hit = self._ray_segment_intersection((car.x, car.y), ray_end, seg_start, seg_end)
                if hit is not None:
                    dist = np.hypot(hit[0] - car.x, hit[1] - car.y)
                    closest = min(closest, dist)
            distances[i] = closest / max_dist
        return distances

    def _ray_segment_intersection(self, ray_origin, ray_end, seg_start, seg_end):
        ox, oy = ray_origin
        dx, dy = ray_end[0] - ox, ray_end[1] - oy
        sx, sy = seg_start
        ex, ey = seg_end
        sdx, sdy = ex - sx, ey - sy
        denom = dx * sdy - dy * sdx
        if abs(denom) < 1e-10: return None
        t = ((sx - ox) * sdy - (sy - oy) * sdx) / denom
        u = ((sx - ox) * dy - (sy - oy) * dx) / denom
        if 0 <= t <= 1 and 0 <= u <= 1:
            return (ox + t * dx, oy + t * dy)
        return None

    def _check_collision(self, car):
        car_radius = 15.0
        for seg_start, seg_end in self.track.get_wall_segments():
            dist = self._point_segment_distance((car.x, car.y), seg_start, seg_end)
            if dist < car_radius:
                return True
        return False

    def _point_segment_distance(self, point, seg_start, seg_end):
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

    def _get_drift_angle(self, car):
        if abs(car.speed) < 0.1: return 0.0
        vel_angle = np.arctan2(car.vy, car.vx)
        drift = car.angle - vel_angle
        return (drift + np.pi) % (2 * np.pi) - np.pi

    def _checkpoint_direction(self, car, next_cp):
        if next_cp >= len(self.track.checkpoints): return 0.0
        cp_inner, cp_outer = self.track.checkpoints[next_cp]
        mid_x = (cp_inner[0] + cp_outer[0]) / 2
        mid_y = (cp_inner[1] + cp_outer[1]) / 2
        angle_to_cp = np.arctan2(mid_y - car.y, mid_x - car.x)
        diff = angle_to_cp - car.angle
        return (diff + np.pi) % (2 * np.pi) - np.pi

    def _check_and_update_cp_green(self):
        if self.next_cp_green >= len(self.track.checkpoints): return
        cp_inner, cp_outer = self.track.checkpoints[self.next_cp_green]
        mid_x = (cp_inner[0] + cp_outer[0]) / 2
        mid_y = (cp_inner[1] + cp_outer[1]) / 2
        dist = np.hypot(self.car_green.x - mid_x, self.car_green.y - mid_y)
        if dist < self.track.track_width * 0.8:
            self.next_cp_green += 1
            self.cp_hit_green += 1

    def _check_and_update_cp_red(self):
        if self.next_cp_red >= len(self.track.checkpoints): return False
        cp_inner, cp_outer = self.track.checkpoints[self.next_cp_red]
        mid_x = (cp_inner[0] + cp_outer[0]) / 2
        mid_y = (cp_inner[1] + cp_outer[1]) / 2
        dist = np.hypot(self.car_red.x - mid_x, self.car_red.y - mid_y)
        if dist < self.track.track_width * 0.8:
            self.next_cp_red += 1
            self.cp_hit_red += 1
            return True
        return False

    def _compute_reward_red(self, collision: bool):
        reward = 0.0
        done = False

        if collision:
            return -50.0, True

        # Progress reward
        if self._check_and_update_cp_red():
            reward += 10.0
            
            # Did we cross this checkpoint before Green did?
            if self.cp_hit_red > self.cp_hit_green:
                reward += 15.0  # Checkpoint overtaking bonus
                
            if self.cp_hit_red >= len(self.track.checkpoints):
                # Finished lap!
                time_bonus = max(0.0, (2000 - self.step_count) * 0.5)
                reward += 200.0 + time_bonus
                done = True

        # Speed reward & Drift bonus rebalanced based on straight vs turn
        norm_speed = max(self.car_red.speed, 0) / self.car_red.MAX_SPEED
        cp_dir_angle = self._checkpoint_direction(self.car_red, self.next_cp_red)
        
        is_turn = abs(cp_dir_angle) > 0.2
        if is_turn:
            # On turns: lower speed reward (encourage braking/control), higher drift reward
            reward += 0.05 * norm_speed
            drift_angle = self._get_drift_angle(self.car_red)
            if abs(drift_angle) > 0.15 and self.car_red.speed > 2.0 and np.cos(cp_dir_angle) > 0.5:
                reward += 0.8 * abs(drift_angle) * norm_speed
        else:
            # On straights: higher speed reward, no drift reward
            reward += 0.3 * norm_speed

        # Directional progress bonus (encourages heading toward checkpoint)
        progress_reward = (self.car_red.speed * np.cos(cp_dir_angle)) / self.car_red.MAX_SPEED
        reward += 1.0 * progress_reward

        # ---> COMPETITIVE REWARDS <---
        # Tie breaker: who is physically closer to the next checkpoint?
        if not done and self.cp_hit_red == self.cp_hit_green:
            if self.next_cp_red < len(self.track.checkpoints):
                cp_i, cp_o = self.track.checkpoints[self.next_cp_red]
                mx, my = (cp_i[0]+cp_o[0])/2, (cp_i[1]+cp_o[1])/2
                dist_red = np.hypot(self.car_red.x - mx, self.car_red.y - my)
                dist_green = np.hypot(self.car_green.x - mx, self.car_green.y - my)
                if dist_red < dist_green:
                    reward += 0.1  # Slight continuous gradient for staying just ahead
        
        # Overtaking / Winning bonus
        if done and self.cp_hit_red > self.cp_hit_green:
            reward += 300.0  # Massive jackpot for actually winning the race

        # Idle penalty
        if self.car_red.speed < 0.5:
            self.idle_frames += 1
            if self.idle_frames > 60:
                reward -= 10.0
                done = True
        else:
            self.idle_frames = 0

        reward -= 0.1 # Time penalty
        return reward, done

    def _render_frame(self):
        if self.screen is None:
            import os
            os.environ['SDL_VIDEO_WINDOW_POS'] = "100,100"  # keep window nicely positioned
            pygame.init()
            self.screen = pygame.display.set_mode((1280, 720))
            self.clock = pygame.time.Clock()
            pygame.display.set_caption("AI Sandbox \u2014 Grand Prix")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                import sys; sys.exit(0)

        self.screen.fill((30, 30, 30))

        # Track walls
        if len(self.track.inner_walls) > 2:
            pygame.draw.lines(self.screen, (100, 100, 100), True, self.track.inner_walls.astype(int).tolist(), 2)
            pygame.draw.lines(self.screen, (100, 100, 100), True, self.track.outer_walls.astype(int).tolist(), 2)

        # Checkpoints
        for i, (cp_inner, cp_outer) in enumerate(self.track.checkpoints):
            color = (60, 60, 60)
            if i == len(self.track.checkpoints) - 1: color = (255, 0, 0)
            elif i == self.next_cp_red: color = (255, 100, 100)
            elif i == self.next_cp_green: color = (100, 255, 100)
            
            width = 3 if i in [0, len(self.track.checkpoints)-1] else 1
            pygame.draw.line(self.screen, color, (int(cp_inner[0]), int(cp_inner[1])), (int(cp_outer[0]), int(cp_outer[1])), width)

        # Draw Green Car (Ghost)
        car_surf_g = pygame.Surface((30, 16), pygame.SRCALPHA)
        car_surf_g.fill((0, 200, 80))
        rot_g = pygame.transform.rotate(car_surf_g, -np.degrees(self.car_green.angle))
        rect_g = rot_g.get_rect(center=(int(self.car_green.x), int(self.car_green.y)))
        self.screen.blit(rot_g, rect_g)

        # Draw Red Car (Learner)
        car_surf_r = pygame.Surface((30, 16), pygame.SRCALPHA)
        car_surf_r.fill((255, 50, 50))
        rot_r = pygame.transform.rotate(car_surf_r, -np.degrees(self.car_red.angle))
        rect_r = rot_r.get_rect(center=(int(self.car_red.x), int(self.car_red.y)))
        self.screen.blit(rot_r, rect_r)

        # HUD
        font = pygame.font.SysFont(None, 24)
        info1 = f"Red (You): Speed {self.car_red.speed:.1f} | CP: {self.cp_hit_red}/{len(self.track.checkpoints)}"
        info2 = f"Green (Ghost): Speed {self.car_green.speed:.1f} | CP: {self.cp_hit_green}/{len(self.track.checkpoints)}"
        
        self.screen.blit(font.render(info1, True, (255, 100, 100)), (10, 10))
        self.screen.blit(font.render(info2, True, (100, 255, 100)), (10, 30))

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def _render_frame_rgb(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((1280, 720), pygame.HIDDEN)  # Use HIDDEN for offscreen rendering
            self.clock = pygame.time.Clock()
        self._render_frame()
        return np.transpose(np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)).copy()

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
