# main.py (updated)
import numpy as np
from simulator import PhysicsEngine, State2D
from environment import Environment
from visualizer import Visualizer
from prog import LineFollowerRobot, MotorPair

class AdaptedMotorPair(MotorPair):
    def drive(self, base_speed, diff):
        left = max(-1, min(1, base_speed - diff))
        right = max(-1, min(1, base_speed + diff))
        return left, right

def main():
    # Создать окружение
    env = Environment.create_line_track(width=10.0, height=10.0)
    
    # Добавить препятствие (круглое, на линии)
    env.add_obstacle(center=(5.0, 5.0), radius=0.5)  # Центр на линии (y=5.0), радиус 0.5m
    
    # Создать физический движок
    physics = PhysicsEngine(dt=0.05)
    
    # Начальное состояние робота (не на линии)
    state = State2D(x=0.0, y=5.0, theta=0.0)  # На линии, theta=0 (вправо)
    
    # Создать визуализатор
    viz = Visualizer(env)
    
    # Создать робота
    robot = LineFollowerRobot(n_sensors=5)
    robot.calibrate()
    robot.motors = AdaptedMotorPair()
    
    # Главный цикл симуляции
    max_steps = 2000  # Увеличили для обхода
    for step in range(max_steps):
        # 1. Получить показания сенсоров
        line_raw = env.get_sensor_reading((state.x, state.y), state.theta, "line")
        dist_raw = env.get_sensor_reading((state.x, state.y), state.theta, "distance")
        
        # 2. Обработать в роботе
        norm_line, obs_detected, dist, est_radius = robot.process_sensors(line_raw, dist_raw)
        pid_out, current_mode = robot.compute_control(norm_line, obs_detected, dist, est_radius, state.theta)
        
        # 3. Получить управление
        v_left, v_right = robot.motors.drive(0.5, pid_out)
        control = (v_left, v_right)
        
        # 4. Обновить состояние
        state = physics.step_2d(state, control)
        
        # 5. Проверить границы и столкновения
        if physics.check_bounds((state.x, state.y), env.bounds):
            print(f"Out of bounds at step {step}!")
            break
        if env.check_collision((state.x, state.y)):
            print(f"Collision at step {step}!")
            break
        
        # 6. Обновить визуализацию
        sensor_reading = sum(norm_line) / len(norm_line)
        velocity = np.sqrt(state.vx**2 + state.vy**2)
        extra_info = f"Step: {step}/{max_steps}\nMode: {current_mode}\nObs dist: {dist:.2f}m\nEst radius: {est_radius:.2f}m"
        viz.update(state, sensor_reading, velocity, physics.time, extra_info=extra_info)
    
    viz.show()

if __name__ == "__main__":
    main()