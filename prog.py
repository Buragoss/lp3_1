# prog.py
import random
import numpy as np

class PIDController:
    def __init__(self, kp, ki, kd, dt=0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.prev_error = 0.0
        self.integral = 0.0

    def update(self, error):
        self.integral += error * self.dt
        derivative = (error - self.prev_error) / self.dt
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        return max(-1.0, min(1.0, output))


class IRLineSensor:
    def __init__(self, n_sensors):
        self.n = n_sensors
        self.white = [1.0] * n_sensors
        self.black = [0.0] * n_sensors

    def calibrate(self, white_levels, black_levels):
        for i in range(self.n):
            noise_w = random.uniform(-0.05, 0)
            noise_b = random.uniform(0, 0.05)
            self.white[i] = min(1.0, max(0.0, white_levels[i] + noise_w))
            self.black[i] = min(1.0, max(0.0, black_levels[i] + noise_b))

    def read_normalized(self, raw_values):
        result = []
        for i in range(self.n):
            w, b = self.white[i], self.black[i]
            value = (raw_values[i] - b) / (w - b + 1e-6)
            result.append(max(0.0, min(1.0, value)))
        return result


class MotorPair:
    def drive(self, base_speed, diff):
        left = max(-1, min(1, base_speed - diff))
        right = max(-1, min(1, base_speed + diff))
        return left, right


class LineFollowerRobot:
    def __init__(self, n_sensors=5, dt=0.05):
        self.sensor = IRLineSensor(n_sensors)
        self.pid_line = PIDController(kp=1.4, ki=0.0, kd=0.5, dt=dt)
        self.motors = MotorPair()

        # Зоны принудительного манёвра
        self.entry_turn_start = 3.0
        self.entry_turn_end = 4.8
        self.vertical_zone_start = 4.5
        self.vertical_zone_end = 5.5
        self.exit_turn_start = 5.5

        self.obstacle_detection_dist = 1.4  # чуть раньше реагируем

        self.state = "follow_main"

    def calibrate(self):
        white = [1.0] * self.sensor.n
        black = [0.0] * self.sensor.n
        self.sensor.calibrate(white, black)

    def process_sensors(self, line_raw, dist_raw):
        norm_line = self.sensor.read_normalized(line_raw)
        dist, est_radius = dist_raw
        obstacle_detected = dist < self.obstacle_detection_dist
        return norm_line, obstacle_detected, dist, est_radius

    def compute_control(self, norm_line, obstacle_detected, dist, est_radius, current_theta, current_x):
        avg_sensor = sum(norm_line) / len(norm_line)

        # === Переходы состояний ===
        if self.state == "follow_main":
            if obstacle_detected and self.entry_turn_start <= current_x <= self.entry_turn_end:
                self.state = "forced_turn_right_entry"

        elif self.state == "forced_turn_right_entry":
            if avg_sensor < 0.65:  # надёжно потеряли основную линию
                self.state = "follow_bypass"

        elif self.state == "follow_bypass":
            if current_x >= self.exit_turn_start and dist > 1.8:
                self.state = "forced_turn_right_exit"

        elif self.state == "forced_turn_right_exit":
            if avg_sensor < 0.65:
                self.state = "follow_main"

        # === Управление ===
        if self.state in ("forced_turn_right_entry", "forced_turn_right_exit"):
            return 0.98, self.state  # очень сильный поворот вправо

        elif self.state == "follow_bypass" and self.vertical_zone_start <= current_x <= self.vertical_zone_end:
            return 0.0, self.state  # строго прямо на горизонтали

        else:
            # PID по линии
            position = sum((i - (self.sensor.n - 1)/2) * (1 - norm_line[i]) for i in range(self.sensor.n))
            error = position / ((self.sensor.n - 1)/2)
            pid_out = self.pid_line.update(error)
            return pid_out, self.state