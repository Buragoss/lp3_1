# environment.py (updated)
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

@dataclass
class Obstacle:
    """Круглое препятствие."""
    center: Tuple[float, float]
    radius: float

class Environment:
    """
    Окружение для симуляции.
    Адаптировано под вариант 1: белая комната с черной линией и препятствиями.
    """
    
    def __init__(self, width: float = 10.0, height: float = 10.0):
        """
        :param width: Ширина области (м)
        :param height: Высота области (м)
        """
        self.width = width
        self.height = height
        self.bounds = (0, width, 0, height)
        self.obstacles: List[Obstacle] = []  # Список препятствий
    
    def add_obstacle(self, center: Tuple[float, float], radius: float):
        """Добавить круглое препятствие."""
        self.obstacles.append(Obstacle(center, radius))
    
    def line_center(self, x):
        """Центр линии как функция x (прямая линия)."""
        return np.full_like(x, self.height / 2)
    
    def get_sensor_reading(self, robot_pos: Tuple[float, float], 
                           robot_theta: float, 
                           sensor_type: str = "line") -> List[float]:
        """
        Симулировать показания сенсоров.
        
        :param robot_pos: (x, y) робота
        :param robot_theta: Ориентация робота
        :param sensor_type: "line" для ИК-датчиков, "distance" для дальномера
        :return: Список значений
        """
        if sensor_type == "line":
            # Параметры сенсоров: 5 сенсоров, расстояние между ними 0.05m
            n_sensors = 5
            spacing = 0.05
            line_width = 0.2  # Толщина линии (м)
            
            # Позиции сенсоров относительно робота (поперек направления)
            sensor_offsets = np.linspace(- (n_sensors-1)/2 * spacing, 
                                         (n_sensors-1)/2 * spacing, n_sensors)
            
            raw_values = []
            rx, ry = robot_pos
            
            for offset in sensor_offsets:
                # Позиция сенсора: вперед на 0 (под роботом), поперек на offset
                # Перпендикулярное направление
                perp_dx = -np.sin(robot_theta)  # Влево от theta
                perp_dy = np.cos(robot_theta)
                
                sx = rx + offset * perp_dx
                sy = ry + offset * perp_dy
                
                # Центр линии в этой x
                center_y = self.line_center(np.array([sx]))[0]
                
                # Расстояние до центра линии
                dist_to_line = abs(sy - center_y)
                
                # Если внутри ширины линии - черный (0), иначе белый (1)
                if dist_to_line <= line_width / 2:
                    value = 0.0  # Черный
                else:
                    value = 1.0  # Белый
                
                # Добавить небольшой шум
                value += np.random.uniform(-0.05, 0.05)
                value = max(0.0, min(1.0, value))
                
                raw_values.append(value)
            
            return raw_values
        
        elif sensor_type == "distance":
            # Симуляция дальномера: расстояние до ближайшего препятствия впереди
            # + оценка размера (радиуса) на основе нескольких лучей (упрощенно)
            max_range = 2.0  # Максимальная дальность (м)
            n_rays = 3  # Три луча: центр, лево, право
            angle_spread = 0.2  # Распространение угла (рад)
            
            distances = []
            radii_estimates = []
            
            for ray_idx in range(n_rays):
                ray_angle = robot_theta + (ray_idx - 1) * angle_spread
                dx = np.cos(ray_angle)
                dy = np.sin(ray_angle)
                
                min_dist = max_range
                obs_radius = 0.0
                
                for obs in self.obstacles:
                    ocx, ocy = obs.center
                    dist_to_center = np.sqrt((ocx - robot_pos[0])**2 + (ocy - robot_pos[1])**2)
                    proj_dist = dist_to_center - obs.radius
                    
                    # Упрощенная проверка пересечения луча с препятствием
                    # (предполагаем, что луч бесконечный, но ограничиваем max_range)
                    if proj_dist < min_dist:
                        # Для оценки радиуса: используем дистанцию и предположение о круге
                        # Здесь упрощенно: если видим, оцениваем как dist_to_center - proj_dist / 2 или реальный
                        min_dist = max(0.0, proj_dist + np.random.uniform(-0.1, 0.1))
                        obs_radius = obs.radius + np.random.uniform(-0.05, 0.05)
                
                distances.append(min_dist if min_dist < max_range else max_range)
                radii_estimates.append(obs_radius)
            
            # Возвращаем среднюю дистанцию и средний радиус
            avg_dist = np.mean(distances)
            avg_radius = np.mean([r for r in radii_estimates if r > 0]) if any(r > 0 for r in radii_estimates) else 0.0
            return [avg_dist, avg_radius]
        
        else:
            raise NotImplementedError(f"Sensor type {sensor_type} not implemented")
    
    def check_collision(self, pos: Tuple[float, float], robot_radius: float = 0.2) -> bool:
        """Проверить столкновение с препятствиями."""
        for obs in self.obstacles:
            dist = np.sqrt((pos[0] - obs.center[0])**2 + (pos[1] - obs.center[1])**2)
            if dist < robot_radius + obs.radius:
                return True
        return False
    
    @staticmethod
    def create_line_track(width: float, height: float) -> 'Environment':
        """Создать трек с линией (для варианта 1)."""
        return Environment(width, height)