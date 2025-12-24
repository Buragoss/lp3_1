# simulator.py (unchanged, but added collision check in main.py)
from dataclasses import dataclass
from typing import Tuple
import numpy as np

@dataclass
class State2D:
    """Состояние объекта в 2D (универсальное)."""
    x: float = 0.0          # Позиция X (м)
    y: float = 0.0          # Позиция Y (м)
    theta: float = 0.0      # Ориентация (радианы)
    vx: float = 0.0         # Скорость X (м/с)
    vy: float = 0.0         # Скорость Y (м/с)
    omega: float = 0.0      # Угловая скорость (рад/с)

class PhysicsEngine:
    """
    Упрощённый физический движок.
    Адаптировано под вариант 1: дифференциальный привод.
    """
    
    def __init__(self, dt: float = 0.05):
        """
        :param dt: Шаг симуляции (секунды), например 0.05 = 20 FPS
        """
        self.dt = dt
        self.time = 0.0
    
    def step_2d(self, state: State2D, control: Tuple[float, float]) -> State2D:
        """
        Обновить состояние 2D-объекта за один шаг.
        
        :param state: Текущее состояние
        :param control: (v_left, v_right) для дифференциального привода
        :return: Новое состояние
        """
        v_left, v_right = control
        wheel_base = 0.3  # Расстояние между колёсами (м)
        
        # Линейная и угловая скорость
        v = (v_left + v_right) / 2.0
        omega = (v_right - v_left) / wheel_base
        
        # Обновление позиции (кинематическая модель)
        new_state = State2D(
            x=state.x + v * np.cos(state.theta) * self.dt,
            y=state.y + v * np.sin(state.theta) * self.dt,
            theta=state.theta + omega * self.dt,
            vx=v * np.cos(state.theta),
            vy=v * np.sin(state.theta),
            omega=omega
        )
        
        self.time += self.dt
        return new_state
    
    def check_bounds(self, pos: Tuple[float, float], 
                     bounds: Tuple[float, float, float, float]) -> bool:
        """
        Проверка выхода за границы.
        
        :param pos: (x, y)
        :param bounds: (x_min, x_max, y_min, y_max)
        :return: True если вышел за границы
        """
        x, y = pos
        x_min, x_max, y_min, y_max = bounds
        return x < x_min or x > x_max or y < y_min or y > y_max