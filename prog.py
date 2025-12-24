# prog.py (updated)
import random
import numpy as np

# PID-регулятор
class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp # чувствительность (пропорциональная)
        self.ki = ki # накопление ошибки (интегральная)
        self.kd = kd # реакция на изменения (дифференциальная)
        # ошибки
        self.prev_error = 0
        self.integral = 0

    def update(self, error, dt=0.1):
        self.integral += error * dt # Накпление ошибки
        derivative = (error - self.prev_error) / dt # Скоросить измение ошибки
        output = self.kp * error + self.ki * self.integral + self.kd * derivative # Управляющий сигнал
        self.prev_error = error
        return max(-1, min(1, output)) # Ограничение корректирующего сигнала

# Имитация работы датчиков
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
            value = (raw_values[i] - b) / (w - b + 1e-6) # нормализация
            result.append(max(0.0, min(1.0, value)))
        return result

# Моторы
class MotorPair:
    def drive(self, base_speed, diff):
        left = max(-1, min(1, base_speed - diff))
        right = max(-1, min(1, base_speed + diff))
        return left, right  # Возвращаем для симуляции

# Состояние линии
class TrackState:
    def update(self, normalized_values):
        avg = sum(normalized_values) / len(normalized_values)
        return 0.2 <= avg <= 0.8

# Основной класс робота с добавлением обхода препятствий
class LineFollowerRobot:
    def __init__(self, n_sensors=5):
        self.sensor = IRLineSensor(n_sensors)
        self.pid_line = PIDController(0.8, 0.0, 0.2)  # PID для линии
        self.pid_obstacle = PIDController(1.0, 0.0, 0.5)  # PID для обхода
        self.motors = MotorPair()
        self.track = TrackState()
        self.mode = "line_following"  # Режимы: "line_following", "obstacle_avoidance"
        self.obstacle_side = "left"  # Сторона обхода (left/right, можно рандомизировать)
        self.safe_margin = 0.3  # Запас расстояния (м)
        self.obstacle_radius = 0.0
        self.bypass_radius = 0.0
        self.bypass_angle = 0.0
        self.initial_theta = 0.0
        self.bypass_progress = 0.0

    def calibrate(self):
        white = [1.0] * self.sensor.n
        black = [0.0] * self.sensor.n
        self.sensor.calibrate(white, black)

    def process_sensors(self, line_raw, dist_raw):
        # Обработка сенсоров линии
        norm_line = self.sensor.read_normalized(line_raw)
        
        # Обработка дальномера
        dist, est_radius = dist_raw
        obstacle_detected = dist < 1.0  # Порог обнаружения (м)
        
        return norm_line, obstacle_detected, dist, est_radius

    def compute_control(self, norm_line, obstacle_detected, dist, est_radius, current_theta):
        if self.mode == "line_following":
            if obstacle_detected:
                # Переход в режим обхода
                self.mode = "obstacle_avoidance"
                self.obstacle_radius = est_radius
                self.bypass_radius = est_radius + self.safe_margin
                self.bypass_angle = np.pi  # Обход на 180 градусов (полукруг)
                self.initial_theta = current_theta
                self.bypass_progress = 0.0
                # Выбор стороны: предположим left для простоты
                self.obstacle_side = "left"
            
            # Вычисление для следования линии
            position = sum((i - (self.sensor.n - 1)/2) * (1 - norm_line[i]) for i in range(self.sensor.n))
            error = position / ((self.sensor.n - 1)/2)
            pid_out = self.pid_line.update(error)
            return pid_out, "line_following"

        elif self.mode == "obstacle_avoidance":
            # Обход по дуге с радиусом bypass_radius
            # Упрощенная логика: поворот с постоянной угловой скоростью
            angular_speed = 0.5 if self.obstacle_side == "left" else -0.5  # рад/с
            self.bypass_progress += angular_speed * 0.05  # dt=0.05
            
            # Проверка завершения обхода
            if abs(self.bypass_progress) >= self.bypass_angle:
                self.mode = "line_following"
                return 0.0, "line_following"  # Вернуться к линии
            
            # Для обхода: базовая скорость + дифференциал для поворота
            turn_diff = angular_speed * 0.3 / 0.5  # wheel_base / base_speed
            return turn_diff, "obstacle_avoidance"
        
        return 0.0, self.mode