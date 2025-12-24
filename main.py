# main.py
import numpy as np
import matplotlib.pyplot as plt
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
    env = Environment.create_line_track(width=10.0, height=10.0)
    env.add_obstacle(center=(5.0, 5.0), radius=0.5)

    physics = PhysicsEngine(dt=0.05)
    state = State2D(x=0.0, y=5.0, theta=0.0)

    viz = Visualizer(env)
    robot = LineFollowerRobot(n_sensors=5)
    robot.calibrate()
    robot.motors = AdaptedMotorPair()

    max_steps = 3000
    for step in range(max_steps):
        line_raw = env.get_sensor_reading((state.x, state.y), state.theta, "line")
        dist_raw = env.get_sensor_reading((state.x, state.y), state.theta, "distance")

        norm_line, obs_detected, dist, est_radius = robot.process_sensors(line_raw, dist_raw)
        pid_out, current_mode = robot.compute_control(norm_line, obs_detected, dist, est_radius, state.theta, state.x)

        v_left, v_right = robot.motors.drive(0.5, pid_out)
        control = (v_left, v_right)

        state = physics.step_2d(state, control)

        if physics.check_bounds((state.x, state.y), env.bounds):
            print(f"Out of bounds at step {step}!")
            break
        if env.check_collision((state.x, state.y)):
            print(f"Collision at step {step}!")
            break

        sensor_reading = sum(norm_line) / len(norm_line)
        velocity = np.sqrt(state.vx**2 + state.vy**2)
        extra_info = (
            f"Step: {step}/{max_steps}\n"
            f"Mode: {current_mode}\n"
            f"Obs dist: {dist:.2f}m\n"
            f"State: {robot.state}"
        )
        viz.update(state, sensor_reading, velocity, physics.time, extra_info=extra_info)

    plt.show()

if __name__ == "__main__":
    main()