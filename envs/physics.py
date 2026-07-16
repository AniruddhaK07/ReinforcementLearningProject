import numpy as np

class CarPhysics:
    """Simplified 2D car physics with drift mechanics."""

    def __init__(self):
        self.x: float = 0.0
        self.y: float = 0.0
        self.angle: float = 0.0
        self.speed: float = 0.0
        self.angular_vel: float = 0.0

        self.MAX_SPEED = 8.0
        self.ACCELERATION = 0.3
        self.BRAKE_FORCE = 0.5
        self.FRICTION = 0.05
        self.ANGULAR_FRICTION = 0.1
        self.TURN_RATE = 0.04
        self.DRIFT_FACTOR = 0.92

    def update(self, throttle: float, steering: float, dt: float = 1.0):
        if throttle > 0:
            self.speed += self.ACCELERATION * throttle * dt
        else:
            self.speed += self.BRAKE_FORCE * throttle * dt

        self.speed = np.clip(self.speed, -self.MAX_SPEED * 0.3, self.MAX_SPEED)

        turn = self.TURN_RATE * steering * min(self.speed / 2.0, 1.0)
        self.angular_vel += turn * dt
        self.angular_vel *= (1.0 - self.ANGULAR_FRICTION)

        self.angle += self.angular_vel * dt

        self.speed *= (1.0 - self.FRICTION)

        forward_x = np.cos(self.angle) * self.speed * self.DRIFT_FACTOR
        forward_y = np.sin(self.angle) * self.speed * self.DRIFT_FACTOR

        self.x += forward_x * dt
        self.y += forward_y * dt

    def reset(self, x: float, y: float, angle: float = 0.0):
        self.x, self.y, self.angle = x, y, angle
        self.speed = 0.0
        self.angular_vel = 0.0
