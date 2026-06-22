from PySide6.QtWidgets import QMainWindow, QTabWidget, QWidget, QVBoxLayout
from PySide6.QtCore import Qt

from src.app import ApplicationController
from src.ui.control_panel import ControlPanel
from src.ui.vision_panel import VisionPanel
from src.ui.agent_panel import AgentPanel
from src.ui.training_panel import TrainingPanel
from src.ui.charts_panel import ChartsPanel
from src.ui.logs_panel import LogsPanel

class MainWindow(QMainWindow):
    def __init__(self, controller: ApplicationController):
        super().__init__()
        self.controller = controller
        
        self._init_ui()

    def _init_ui(self) -> None:
        self.setWindowTitle("Slither Vision Learning Agent - Desktop Dashboard")
        self.resize(1100, 800)

        # Main Widget and layout
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # Create Tab Widget
        self.tabs = QTabWidget()
        
        # 1. Setup Tab
        self.tab_setup = ControlPanel(self.controller)
        self.tabs.addTab(self.tab_setup, "Setup")

        # 2. Vision Tab
        self.tab_vision = VisionPanel(self.controller)
        self.tabs.addTab(self.tab_vision, "Vision Debug")

        # 3. Agent Tab
        self.tab_agent = AgentPanel(self.controller)
        self.tabs.addTab(self.tab_agent, "Agent")

        # 4. Training Tab
        self.tab_training = TrainingPanel(self.controller)
        self.tabs.addTab(self.tab_training, "RL Training")

        # 5. Evaluation Tab
        self.tab_charts = ChartsPanel(self.controller)
        self.tabs.addTab(self.tab_charts, "Evaluation")

        # 6. Logs Tab
        self.tab_logs = LogsPanel()
        self.tabs.addTab(self.tab_logs, "Logs Console")

        main_layout.addWidget(self.tabs)
        
        # Set Status Bar
        self.statusBar().showMessage("Ready | Default configuration loaded.")

    def closeEvent(self, event) -> None:
        # Guarantee background threads stop on GUI exit
        self.controller.stop_agent()
        super().closeEvent(event)
