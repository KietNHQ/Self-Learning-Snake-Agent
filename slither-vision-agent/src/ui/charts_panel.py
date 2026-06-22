import os
import csv
import logging
import pandas as pd
from PySide6.QtCore import Slot, Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QCheckBox, QGroupBox, QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from src.utils.paths import get_absolute_path

logger = logging.getLogger("charts_panel")

class ChartsPanel(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # 1. Header controls
        controls_group = QGroupBox("Select Agents to Evaluate & Compare")
        ctrl_layout = QHBoxLayout(controls_group)
        
        self.chk_random = QCheckBox("Random Agent")
        self.chk_random.setChecked(True)
        self.chk_rule = QCheckBox("Rule Agent")
        self.chk_rule.setChecked(True)
        self.chk_bc = QCheckBox("Behavioral Cloning")
        self.chk_bc.setChecked(True)
        self.chk_dqn = QCheckBox("Double DQN")
        self.chk_dqn.setChecked(True)
        
        btn_compare = QPushButton("Run Comparison")
        btn_compare.setStyleSheet("font-weight: bold; background-color: #1565c0; color: white;")
        btn_compare.clicked.connect(self._run_comparison)
        
        btn_export = QPushButton("Export Summary")
        btn_export.clicked.connect(self._export_summary)

        ctrl_layout.addWidget(self.chk_random)
        ctrl_layout.addWidget(self.chk_rule)
        ctrl_layout.addWidget(self.chk_bc)
        ctrl_layout.addWidget(self.chk_dqn)
        ctrl_layout.addWidget(btn_compare)
        ctrl_layout.addWidget(btn_export)
        
        layout.addWidget(controls_group)

        # 2. Main content area (Chart left, Table right)
        content_layout = QHBoxLayout()

        # Embedded chart
        chart_group = QGroupBox("Survival and Reward Comparison")
        chart_layout = QVBoxLayout(chart_group)
        self.figure = Figure(figsize=(5, 4), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(1, 1, 1)
        chart_layout.addWidget(self.canvas)
        content_layout.addWidget(chart_group, stretch=2)

        # Tabular Summary
        table_group = QGroupBox("Performance Statistics")
        table_layout = QVBoxLayout(table_group)
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels([
            "Agent", "Episodes", "Mean Steps", "Mean Reward", "Mean Survival (s)"
        ])
        # Auto stretch headers
        self.table.horizontalHeader().setStretchLastSection(True)
        table_layout.addWidget(self.table)
        content_layout.addWidget(table_group, stretch=2)

        layout.addLayout(content_layout)
        
        # Initial draw
        self._run_comparison()

    @Slot()
    def _run_comparison(self) -> None:
        csv_path = get_absolute_path("data", "metrics", "history.csv")
        if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
            self.ax.clear()
            self.ax.text(0.5, 0.5, "No metrics data found yet.\nPlay some episodes first!", 
                         ha="center", va="center")
            self.canvas.draw()
            return

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            logger.error(f"Error loading metrics in chart panel: {e}")
            return

        # Determine checked agents
        checked_agents = []
        if self.chk_random.isChecked(): checked_agents.append("random")
        if self.chk_rule.isChecked(): checked_agents.append("rule")
        if self.chk_bc.isChecked(): checked_agents.append("behavior")
        if self.chk_dqn.isChecked(): checked_agents.append("dqn")

        # Filter metrics
        filtered_df = df[df["agent"].isin(checked_agents)]
        
        # Calculate summary metrics
        summary = []
        for agent in checked_agents:
            agent_data = filtered_df[filtered_df["agent"] == agent]
            if agent_data.empty:
                continue
                
            summary.append({
                "agent": agent,
                "episodes": len(agent_data),
                "mean_steps": float(agent_data["steps"].mean()),
                "mean_reward": float(agent_data["reward"].mean()),
                "mean_survival": float(agent_data["survival_seconds"].mean())
            })

        # Update QTableWidget
        self.table.setRowCount(len(summary))
        for row, s in enumerate(summary):
            self.table.setItem(row, 0, QTableWidgetItem(s["agent"].upper()))
            self.table.setItem(row, 1, QTableWidgetItem(str(s["episodes"])))
            self.table.setItem(row, 2, QTableWidgetItem(f"{s['mean_steps']:.1f}"))
            self.table.setItem(row, 3, QTableWidgetItem(f"{s['mean_reward']:.2f}"))
            self.table.setItem(row, 4, QTableWidgetItem(f"{s['mean_survival']:.1f}s"))

        # Update Matplotlib bars
        self.ax.clear()
        
        if not summary:
            self.ax.text(0.5, 0.5, "No data matches filters.", ha="center", va="center")
            self.canvas.draw()
            return
            
        agents = [s["agent"].upper() for s in summary]
        mean_rewards = [s["mean_reward"] for s in summary]
        mean_survivals = [s["mean_survival"] for s in summary]

        x = np.arange(len(agents))
        width = 0.35

        # Plot double bars: blue for reward, green for survival seconds
        self.ax.bar(x - width/2, mean_rewards, width, label="Mean Reward", color="#1565c0")
        self.ax.bar(x + width/2, mean_survivals, width, label="Mean Survival (s)", color="#2e7d32")

        self.ax.set_title("Agent Comparison")
        self.ax.set_xticks(x)
        self.ax.set_xticklabels(agents)
        self.ax.legend()
        self.ax.grid(True, linestyle="--", alpha=0.3)
        self.canvas.draw()

    @Slot()
    def _export_summary(self) -> None:
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Evaluation Summary", "", "CSV Files (*.csv)"
        )
        if not file_path:
            return

        try:
            # Write current table content directly to CSV file
            with open(file_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Agent", "Episodes", "Mean Steps", "Mean Reward", "Mean Survival (s)"])
                for row in range(self.table.rowCount()):
                    row_data = [self.table.item(row, col).text() for col in range(self.table.columnCount())]
                    writer.writerow(row_data)
            QMessageBox.information(self, "Export Success", f"Summary successfully saved to:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to save summary: {e}")
