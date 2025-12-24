# visualizer.py (updated to draw obstacles)
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button
import numpy as np
from collections import deque

class Visualizer:
    """
    Визуализация симуляции робота.
    Адаптировано под вариант 1: робот следует по линии с препятствиями.
    """
    
    def __init__(self, environment, figsize=(12, 8)):
        """
        :param environment: Объект Environment
        :param figsize: Размер окна
        """
        self.env = environment
        
        # Создать фигуру с несколькими подграфиками
        self.fig = plt.figure(figsize=figsize)
        
        # Основная область (робот и окружение)
        self.ax_main = plt.subplot2grid((3, 3), (0, 0), colspan=2, rowspan=2)
        
        # Графики телеметрии
        self.ax_sensor = plt.subplot2grid((3, 3), (0, 2))
        self.ax_velocity = plt.subplot2grid((3, 3), (1, 2))
        
        # Настройка основной области
        self.ax_main.set_xlim(0, environment.width)
        self.ax_main.set_ylim(0, environment.height)
        self.ax_main.set_aspect('equal')
        self.ax_main.grid(True, alpha=0.3)
        self.ax_main.set_xlabel('X (m)')
        self.ax_main.set_ylabel('Y (m)')
        self.ax_main.set_title('Robot Simulation')
        
        # Отрисовать статические элементы окружения (линия и препятствия)
        self._draw_environment()
        
        # Робот (круг + направление)
        self.robot_body = patches.Circle((0, 0), 0.2, 
                                         edgecolor='blue', facecolor='cyan', 
                                         linewidth=2, zorder=10)
        self.ax_main.add_patch(self.robot_body)
        
        # Стрелка направления
        self.robot_arrow = patches.FancyArrow(0, 0, 0.3, 0, 
                                              width=0.05, head_width=0.15, 
                                              head_length=0.1, 
                                              fc='darkblue', ec='darkblue', 
                                              zorder=11)
        self.ax_main.add_patch(self.robot_arrow)
        
        # Траектория робота
        self.trajectory_line, = self.ax_main.plot([], [], 'b--', 
                                                   linewidth=1, alpha=0.5, 
                                                   label='Trajectory')
        self.trajectory_x = deque(maxlen=500)
        self.trajectory_y = deque(maxlen=500)
        
        # Графики телеметрии
        self.sensor_data = deque(maxlen=100)
        self.velocity_data = deque(maxlen=100)
        
        self.sensor_line, = self.ax_sensor.plot([], [], 'r-', linewidth=2)
        self.ax_sensor.set_xlim(0, 100)
        self.ax_sensor.set_ylim(0, 1)  # Для нормализованных сенсоров
        self.ax_sensor.set_title('Sensor Avg')
        self.ax_sensor.grid(True)
        
        self.velocity_line, = self.ax_velocity.plot([], [], 'g-', linewidth=2)
        self.ax_velocity.set_xlim(0, 100)
        self.ax_velocity.set_ylim(0, 1)  # Скорость до 1 m/s
        self.ax_velocity.set_title('Velocity')
        self.ax_velocity.grid(True)
        
        # Текстовая информация
        self.info_text = self.ax_main.text(0.02, 0.98, '', 
                                           transform=self.ax_main.transAxes, 
                                           verticalalignment='top', 
                                           fontfamily='monospace', 
                                           bbox=dict(boxstyle='round', 
                                                     facecolor='wheat', alpha=0.8))
        
        # Кнопки управления (только пауза для минимума)
        self._create_controls()
        
        # Флаги состояния
        self.paused = False
        
        plt.subplots_adjust(bottom=0.1)
    
    def _draw_environment(self):
        """Нарисовать статические элементы окружения (линия и препятствия)."""
        # Границы
        bounds_rect = patches.Rectangle((0, 0), self.env.width, self.env.height,
                                        linewidth=2, edgecolor='black', 
                                        facecolor='none')
        self.ax_main.add_patch(bounds_rect)
        
        # Линия (черная прямая линия)
        x_line = np.linspace(0, self.env.width, 100)
        y_line = self.env.line_center(x_line)
        self.ax_main.plot(x_line, y_line, 'k-', linewidth=3)
        
        # Препятствия (круги)
        for obs in self.env.obstacles:
            obs_patch = patches.Circle(obs.center, obs.radius, 
                                       edgecolor='red', facecolor='orange', 
                                       linewidth=2, alpha=0.7)
            self.ax_main.add_patch(obs_patch)
    
    def _create_controls(self):
        """Создать кнопку паузы."""
        ax_pause = plt.axes([0.7, 0.02, 0.1, 0.04])
        self.btn_pause = Button(ax_pause, 'Pause')
        self.btn_pause.on_clicked(self._on_pause)
    
    def _on_pause(self, event):
        """Обработчик кнопки паузы."""
        self.paused = not self.paused
        self.btn_pause.label.set_text('Resume' if self.paused else 'Pause')
    
    def update(self, state, sensor_reading: float, velocity: float, 
               time: float, extra_info: str = ""):
        """
        Обновить визуализацию.
        
        :param state: State2D
        :param sensor_reading: Среднее показание сенсоров
        :param velocity: Текущая скорость
        :param time: Время симуляции
        :param extra_info: Дополнительная информация
        """
        if self.paused:
            return
        
        # Обновить позицию робота
        self.robot_body.center = (state.x, state.y)
        
        # Обновить стрелку направления
        arrow_len = 0.3
        dx = arrow_len * np.cos(state.theta)
        dy = arrow_len * np.sin(state.theta)
        
        self.robot_arrow.remove()
        self.robot_arrow = patches.FancyArrow(
            state.x, state.y, dx, dy,
            width=0.05, head_width=0.15, head_length=0.1,
            fc='darkblue', ec='darkblue', zorder=11
        )
        self.ax_main.add_patch(self.robot_arrow)
        
        # Обновить траекторию
        self.trajectory_x.append(state.x)
        self.trajectory_y.append(state.y)
        self.trajectory_line.set_data(list(self.trajectory_x), 
                                      list(self.trajectory_y))
        
        # Обновить графики телеметрии
        self.sensor_data.append(sensor_reading)
        self.velocity_data.append(velocity)
        
        x_axis = list(range(len(self.sensor_data)))
        self.sensor_line.set_data(x_axis, list(self.sensor_data))
        self.velocity_line.set_data(x_axis, list(self.velocity_data))
        
        # Обновить текстовую информацию
        info = f"Time: {time:.2f}s\n"
        info += f"Pos: ({state.x:.2f}, {state.y:.2f})\n"
        info += f"θ: {np.degrees(state.theta):.1f}°\n"
        info += f"Sensor Avg: {sensor_reading:.2f}\n"
        info += f"Velocity: {velocity:.2f} m/s\n"
        info += extra_info
        self.info_text.set_text(info)
        
        self.fig.canvas.draw()
        plt.pause(0.001)
    
    def show(self):
        """Показать окно."""
        plt.show()