# simulator.py (без изменений, но для полноты)
from dataclasses import dataclass
from typing import Tuple
import numpy as np

@dataclass
class State2D:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0

class PhysicsEngine:
    def __init__(self, dt: float = 0.05):
        self.dt = dt
        self.time = 0.0

    def step_2d(self, state: State2D, control: Tuple[float, float]) -> State2D:
        v_left, v_right = control
        wheel_base = 0.3

        v = (v_left + v_right) / 2.0
        omega = (v_right - v_left) / wheel_base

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

    def check_bounds(self, pos: Tuple[float, float], bounds: Tuple[float, float, float, float]) -> bool:
        x, y = pos
        x_min, x_max, y_min, y_max = bounds
        return x < x_min or x > x_max or y < y_min or y > y_max