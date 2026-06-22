import logging
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox, QGridLayout
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

from src.core.state import state
from src.learning.metrics import load_recent_metrics

logger = logging.getLogger("training_panel")

class TrainingPanel(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._init_ui()
        
        # Setup polling timer (every 500ms) to update stats and refresh curves
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_stats)
        self.timer.start(500)

    def _init_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setSpacing(10)

        # 1. Right Sidebar: Numerical Stats & Telemetry
        stats_group = QGroupBox("Training Stats")
        stats_layout = QGridLayout(stats_group)
        stats_layout.setSpacing(15)

        self.lbl_episode = QLabel("Episode: 0")
        self.lbl_steps = QLabel("Total Steps: 0")
        self.lbl_reward = QLabel("Episode Reward: 0.0")
        self.lbl_loss = QLabel("Batch Loss: 0.000")
        self.lbl_buffer = QLabel("Buffer Size: 0 / 30000")
        self.lbl_epsilon = QLabel("Epsilon (Exploration): 1.00")
        self.lbl_ram = QLabel("Process RAM: 0.0 MB")
        self.lbl_vram = QLabel("VRAM Usage: 0.0 MB")
        self.lbl_safety = QLabel("Safety Lock: OK")
        self.lbl_safety.setStyleSheet("color: green; font-weight: bold;")

        # Add labels to grid layout
        stats_layout.addWidget(self.lbl_episode, 0, 0)
        stats_layout.addWidget(self.lbl_steps, 1, 0)
        stats_layout.addWidget(self.lbl_reward, 2, 0)
        stats_layout.addWidget(self.lbl_loss, 3, 0)
        stats_layout.addWidget(self.lbl_buffer, 4, 0)
        stats_layout.addWidget(self.lbl_epsilon, 5, 0)
        stats_layout.addWidget(self.lbl_ram, 6, 0)
        stats_layout.addWidget(self.lbl_vram, 7, 0)
        stats_layout.addWidget(self.lbl_safety, 8, 0)
        
        layout.addWidget(stats_group, stretch=1)

        # 2. Left side: Embedded Matplotlib Plots
        plot_group = QGroupBox("Real-time Metrics Plots")
        plot_layout = QVBoxLayout(plot_group)
        
        # Build Figure
        self.figure = Figure(figsize=(6, 4), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        
        # Add subplots: top for rewards, bottom for losses
        self.ax_reward = self.figure.add_subplot(2, 1, 1)
        self.ax_loss = self.figure.add_subplot(2, 1, 2)
        
        self.figure.tight_layout()
        
        plot_layout.addWidget(self.canvas)
        layout.addWidget(plot_group, stretch=3)

    @Slot()
    def _refresh_stats(self) -> None:
        # 1. Update text telemetry fields from shared state
        episode_id = state.get("episode_id")
        steps = state.get("step_count")
        curr_reward = state.get("episode_reward")
        loss = state.get("training_loss")
        buf_size = state.get("replay_buffer_size")
        max_buf = self.controller.config.replay.capacity
        eps = state.get("epsilon")
        ram = state.get("ram_usage_mb")
        vram = state.get("vram_usage_mb")
        paused = state.get("agent_paused")

        self.lbl_episode.setText(f"Episode: {episode_id}")
        self.lbl_steps.setText(f"Total Steps: {steps}")
        self.lbl_reward.setText(f"Episode Reward: {curr_reward:.2f}")
        self.lbl_loss.setText(f"Batch Loss: {loss:.4f}")
        self.lbl_buffer.setText(f"Buffer Size: {buf_size} / {max_buf}")
        self.lbl_epsilon.setText(f"Epsilon (Explore): {eps:.3f}")
        self.lbl_ram.setText(f"Process RAM: {ram:.1f} MB")
        self.lbl_vram.setText(f"VRAM Usage: {vram:.1f} MB")
        
        if paused:
            self.lbl_safety.setText("Safety Lock: PAUSED")
            self.lbl_safety.setStyleSheet("color: red; font-weight: bold;")
        else:
            self.lbl_safety.setText("Safety Lock: OK")
            self.lbl_safety.setStyleSheet("color: green; font-weight: bold;")

        # 2. Load metrics and update Matplotlib plots
        df = load_recent_metrics(max_points=500)
        if df.empty:
            return

        # Clear axes
        self.ax_reward.clear()
        self.ax_loss.clear()

        episodes = df["episode"].values
        rewards = df["reward"].values
        losses = df["average_loss"].values

        # Plot Reward Curve
        self.ax_reward.plot(episodes, rewards, color="#1565c0", label="Reward", alpha=0.5)
        # Compute and plot moving average (window of 20)
        if len(rewards) >= 20:
            moving_avg = np.convolve(rewards, np.ones(20)/20, mode='valid')
            self.ax_reward.plot(episodes[19:], moving_avg, color="#0d47a1", label="MA (20)", linewidth=2)
            
        self.ax_reward.set_title("Reward history per Episode")
        self.ax_reward.set_ylabel("Total Reward")
        self.ax_reward.legend(loc="upper left")
        self.ax_reward.grid(True, linestyle="--", alpha=0.5)

        # Plot Loss Curve
        self.ax_loss.plot(episodes, losses, color="#c62828", label="Huber Loss")
        self.ax_loss.set_title("Mean Loss per Episode")
        self.ax_loss.set_xlabel("Episodes")
        self.ax_loss.set_ylabel("DQN Loss")
        self.ax_loss.legend(loc="upper left")
        self.ax_loss.grid(True, linestyle="--", alpha=0.5)

        self.figure.tight_layout()
        self.canvas.draw()

    def closeEvent(self, event) -> None:
        self.timer.stop()
        super().closeEvent(event)
