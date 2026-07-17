import numpy as np


class Track:
    """Defines a smooth racing circuit with straights, sweeping curves, and a hairpin."""

    def __init__(self):
        self.track_width = 100
        self.center_points = self._generate_circuit(n_per_segment=10)
        self.inner_walls, self.outer_walls = self._build_walls()
        self.checkpoints = self._build_checkpoints(n=50)

    def _generate_circuit(self, n_per_segment=10):
        """Generate a smooth racing circuit using Catmull-Rom spline interpolation.

        Control points define the overall shape: a long bottom straight,
        a sweeping right curve, a tight hairpin at top, a back straight,
        and a sweeping left curve returning to start.
        """
        control = np.array([
            [200, 650],   # Start of main straight (Bottom left)
            [900, 650],   # End of main straight (Bottom right)
            [1150, 580],  # Wide, sweeping turn entry
            [1180, 450],  # Apex of turnaround loop (heading North)
            [1050, 360],  # Turnaround loop exit (heading West-Left)
            [850, 420],   # Gentle S-bend exit
            [500, 450],   # Back straight
            [350, 430],   # Hairpin entry
            [250, 350],   # Hairpin apex (pushed further left for wider radius)
            [350, 270],   # Hairpin exit curve
            [500, 250],   # Hairpin exit straight
            [900, 250],   # Short straight
            [1150, 150],  # Sweeping curve right
            [900, 80],    # Top straight
            [400, 80],    # Top straight end
            [150, 200],   # Long sweeper left
            [100, 450],   # Return straight
        ], dtype=float)

        return self._catmull_rom_chain(control, n_per_segment)

    @staticmethod
    def _catmull_rom_chain(points, n_per_segment):
        """Interpolate a closed loop through control points using Catmull-Rom splines.

        For each pair of adjacent control points, a smooth cubic curve is
        generated using the two neighboring points as tangent guides.
        """
        n_ctrl = len(points)
        result = []

        for i in range(n_ctrl):
            p0 = points[(i - 1) % n_ctrl]
            p1 = points[i]
            p2 = points[(i + 1) % n_ctrl]
            p3 = points[(i + 2) % n_ctrl]

            for j in range(n_per_segment):
                t = j / n_per_segment
                tt = t * t
                ttt = tt * t

                # Catmull-Rom matrix form
                q = 0.5 * (
                    (2 * p1) +
                    (-p0 + p2) * t +
                    (2 * p0 - 5 * p1 + 4 * p2 - p3) * tt +
                    (-p0 + 3 * p1 - 3 * p2 + p3) * ttt
                )
                result.append(q)

        return np.array(result)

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
