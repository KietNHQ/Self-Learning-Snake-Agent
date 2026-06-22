import os
import threading
from PySide6.QtCore import Qt, Slot, QMetaObject, Q_ARG
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QComboBox, QFileDialog, QGroupBox, QCheckBox, QLineEdit
)
from src.core.state import state
from src.core.events import broker, Events
from src.capture.region_selector import RegionSelector

class ControlPanel(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        # 1. Screen Capture Configuration Group
        capture_group = QGroupBox("1. Screen Capture & Setup")
        cap_layout = QVBoxLayout(capture_group)
        
        # Region selection
        reg_row = QHBoxLayout()
        self.lbl_region = QLabel("Game Region: Not Selected")
        btn_select = QPushButton("Select Game Region")
        btn_select.clicked.connect(self._select_region)
        reg_row.addWidget(self.lbl_region)
        reg_row.addWidget(btn_select)
        cap_layout.addLayout(reg_row)

        # Backend selection
        back_row = QHBoxLayout()
        back_row.addWidget(QLabel("Capture Backend:"))
        self.cmb_backend = QComboBox()
        self.cmb_backend.addItems(["auto", "dxcam", "mss"])
        self.cmb_backend.currentTextChanged.connect(self._change_backend)
        back_row.addWidget(self.cmb_backend)
        cap_layout.addLayout(back_row)
        
        layout.addWidget(capture_group)

        # 2. Config & Directory Selection
        config_group = QGroupBox("2. Project Paths")
        cfg_layout = QVBoxLayout(config_group)
        
        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Config File:"))
        self.txt_config = QLineEdit(state.get("config_path"))
        btn_browse = QPushButton("Browse")
        btn_browse.clicked.connect(self._browse_config)
        path_row.addWidget(self.txt_config)
        path_row.addWidget(btn_browse)
        cfg_layout.addLayout(path_row)
        
        layout.addWidget(config_group)

        # 3. Agent & Mode Controls
        agent_group = QGroupBox("3. Mode & Agent Control")
        ag_layout = QVBoxLayout(agent_group)

        # Operational Mode
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Operation Mode:"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems([
            "Vision Debug", 
            "Manual Data Collection", 
            "Rule Agent", 
            "Behavioral Cloning", 
            "Reinforcement Learning", 
            "Evaluation"
        ])
        self.cmb_mode.currentTextChanged.connect(self._change_mode)
        mode_row.addWidget(self.cmb_mode)
        ag_layout.addLayout(mode_row)

        # Safety control toggle
        self.chk_safe_demo = QCheckBox("Safe Demo (Simulate only, NO mouse actions)")
        self.chk_safe_demo.setChecked(state.get("safe_demo"))
        self.chk_safe_demo.stateChanged.connect(self._toggle_safe_demo)
        ag_layout.addWidget(self.chk_safe_demo)

        # Boost toggle
        self.chk_boost = QCheckBox("Enable Snake Boosting (RL/Manual)")
        self.chk_boost.setChecked(state.get("boost_enabled"))
        self.chk_boost.stateChanged.connect(self._toggle_boost)
        ag_layout.addWidget(self.chk_boost)

        # Execution Controls
        exec_row = QHBoxLayout()
        self.btn_start = QPushButton("START AGENT")
        self.btn_start.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold;")
        self.btn_start.clicked.connect(self._start_agent)
        
        self.btn_pause = QPushButton("PAUSE")
        self.btn_pause.clicked.connect(self._pause_agent)
        self.btn_pause.setEnabled(False)

        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setStyleSheet("background-color: #c62828; color: white; font-weight: bold;")
        self.btn_stop.clicked.connect(self._stop_agent)
        self.btn_stop.setEnabled(False)

        exec_row.addWidget(self.btn_start)
        exec_row.addWidget(self.btn_pause)
        exec_row.addWidget(self.btn_stop)
        ag_layout.addLayout(exec_row)

        layout.addWidget(agent_group)

        # 4. Model Training Controls
        train_group = QGroupBox("4. Model Offline Training")
        train_layout = QHBoxLayout(train_group)
        self.btn_train_bc = QPushButton("Train Imitation Model (BC)")
        self.btn_train_bc.setStyleSheet("font-weight: bold; background-color: #0288d1; color: white;")
        self.btn_train_bc.clicked.connect(self._train_bc)
        self.lbl_train_status = QLabel("BC Status: Ready")
        train_layout.addWidget(self.btn_train_bc)
        train_layout.addWidget(self.lbl_train_status)
        layout.addWidget(train_group)

        layout.addStretch()

    def _select_region(self) -> None:
        self.selector = RegionSelector()
        self.selector.region_selected.connect(self._on_region_selected)

    def _on_region_selected(self, x: int, y: int, w: int, h: int) -> None:
        region = (x, y, w, h)
        state.set("game_region", region)
        self.lbl_region.setText(f"Game Region: {x},{y} [{w}x{h}]")
        
    def _change_backend(self, text: str) -> None:
        self.controller.config.capture.backend = text

    def _browse_config(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Config File", "", "YAML Files (*.yaml)"
        )
        if file_path:
            self.txt_config.setText(file_path)
            state.set("config_path", file_path)

    def _change_mode(self, mode: str) -> None:
        self.controller.set_agent_mode(mode)
        broker.emit(Events.AGENT_MODE_CHANGED, mode)

    def _toggle_safe_demo(self, check_state: int) -> None:
        is_safe = check_state == Qt.CheckState.Checked.value
        state.set("safe_demo", is_safe)

    def _toggle_boost(self, check_state: int) -> None:
        boost_active = check_state == Qt.CheckState.Checked.value
        state.set("boost_enabled", boost_active)

    def _start_agent(self) -> None:
        # Trigger capture and agent threads via controller
        success = self.controller.start_agent()
        if success:
            self.btn_start.setEnabled(False)
            self.btn_pause.setEnabled(True)
            self.btn_stop.setEnabled(True)

    def _pause_agent(self) -> None:
        is_paused = state.get("agent_paused")
        state.set("agent_paused", not is_paused)
        self.btn_pause.setText("RESUME" if not is_paused else "PAUSE")

    def _stop_agent(self) -> None:
        self.controller.stop_agent()
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_pause.setText("PAUSE")

    def _train_bc(self) -> None:
        self.lbl_train_status.setText("Training BC... Check logs tab")
        self.btn_train_bc.setEnabled(False)
        
        def run():
            try:
                from src.learning.behavior_trainer import BehaviorTrainer
                trainer = BehaviorTrainer(self.controller.config)
                train_loss, val_loss = trainer.train(epochs=20)
                
                # Signal completion back to main thread
                QMetaObject.invokeMethod(self, "_on_bc_trained", Qt.QueuedConnection,
                                         Q_ARG(float, train_loss),
                                         Q_ARG(float, val_loss))
            except Exception as e:
                # String argument needs to be passed correctly
                QMetaObject.invokeMethod(self, "_on_bc_failed", Qt.QueuedConnection,
                                         Q_ARG(str, str(e)))
                
        threading.Thread(target=run, daemon=True).start()

    @Slot(float, float)
    def _on_bc_trained(self, train_loss: float, val_loss: float) -> None:
        self.lbl_train_status.setText(f"Success! Val Loss: {val_loss:.3f}")
        self.btn_train_bc.setEnabled(True)
        # Invalidate loaded agent so it reloads latest weights next time it runs
        self.controller.behavior_agent = None

    @Slot(str)
    def _on_bc_failed(self, error_msg: str) -> None:
        self.lbl_train_status.setText("Failed! Check dataset files.")
        self.btn_train_bc.setEnabled(True)

