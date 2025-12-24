# environment.py
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

@dataclass
class Obstacle:
    center: Tuple[float, float]
    radius: float

class Environment:
    def __init__(self, width: float = 10.0, height: float = 10.0):
        self.width = width
        self.height = height
        self.bounds = (0, width, 0, height)
        self.obstacles: List[Obstacle] = []

        # Возвращена сплошная основная линия + верхний обход
        self.lines = [
            ((0.0, 5.0), (10.0, 5.0)),          # Сплошная основная линия (визуально как раньше)
            ((3.5, 5.0), (4.5, 6.5)),           # Диагональ вверх
            ((4.5, 6.5), (5.5, 6.5)),           # Горизонтальный участок обхода
            ((5.5, 6.5), (6.5, 5.0))            # Диагональ вниз
        ]
        self.line_width = 0.2

    def add_obstacle(self, center: Tuple[float, float], radius: float):
        self.obstacles.append(Obstacle(center, radius))

    def distance_to_segment(self, px, py, seg):
        (x1, y1), (x2, y2) = seg
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return np.sqrt((px - x1)**2 + (py - y1)**2)
        t = ((px - x1) * dx + (py - y1) * dy) / (dx**2 + dy**2)
        t = max(0, min(1, t))
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        return np.sqrt((px - proj_x)**2 + (py - proj_y)**2)

    def is_on_line(self, sx, sy):
        for seg in self.lines:
            if self.distance_to_segment(sx, sy, seg) <= self.line_width / 2:
                return True
        return False

    def get_sensor_reading(self, robot_pos: Tuple[float, float], robot_theta: float, sensor_type: str = "line") -> List[float]:
        if sensor_type == "line":
            n_sensors = 5
            spacing = 0.05

            sensor_offsets = np.linspace(-(n_sensors-1)/2 * spacing, (n_sensors-1)/2 * spacing, n_sensors)

            raw_values = []
            rx, ry = robot_pos

            for offset in sensor_offsets:
                perp_dx = -np.sin(robot_theta)
                perp_dy = np.cos(robot_theta)

                sx = rx + offset * perp_dx
                sy = ry + offset * perp_dy

                on_line = self.is_on_line(sx, sy)
                value = 0.0 if on_line else 1.0
                value += np.random.uniform(-0.05, 0.05)
                value = max(0.0, min(1.0, value))
                raw_values.append(value)

            return raw_values

        elif sensor_type == "distance":
            max_range = 2.0
            n_rays = 3
            angle_spread = 0.2

            distances = []
            radii_estimates = []

            for ray_idx in range(n_rays):
                ray_angle = robot_theta + (ray_idx - 1) * angle_spread
                min_dist = max_range
                obs_radius = 0.0

                for obs in self.obstacles:
                    ocx, ocy = obs.center
                    dist_to_center = np.sqrt((ocx - robot_pos[0])**2 + (ocy - robot_pos[1])**2)
                    proj_dist = dist_to_center - obs.radius
                    if proj_dist < min_dist:
                        min_dist = max(0.0, proj_dist + np.random.uniform(-0.1, 0.1))
                        obs_radius = obs.radius + np.random.uniform(-0.05, 0.05)

                distances.append(min_dist if min_dist < max_range else max_range)
                radii_estimates.append(obs_radius)

            avg_dist = np.mean(distances)
            avg_radius = np.mean([r for r in radii_estimates if r > 0]) if any(r > 0 for r in radii_estimates) else 0.0
            return [avg_dist, avg_radius]

        else:
            raise NotImplementedError(f"Sensor type {sensor_type} not implemented")

    def check_collision(self, pos: Tuple[float, float], robot_radius: float = 0.2) -> bool:
        for obs in self.obstacles:
            dist = np.sqrt((pos[0] - obs.center[0])**2 + (pos[1] - obs.center[1])**2)
            if dist < robot_radius + obs.radius:
                return True
        return False

    @staticmethod
    def create_line_track(width: float, height: float) -> 'Environment':
        return Environment(width, height)