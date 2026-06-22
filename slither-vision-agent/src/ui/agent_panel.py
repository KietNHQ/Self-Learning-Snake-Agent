from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QGroupBox, QGridLayout
)
from src.core.state import state
from src.core.types import Action

class AgentPanel(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._init_ui()
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_stats)
        self.timer.start(200)

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        # 1. Status overview
        overview_group = QGroupBox("Agent Current State")
        overview_layout = QGridLayout(overview_group)
        
        self.lbl_agent_type = QLabel("Agent: Random")
        self.lbl_action = QLabel("Selected Action: None")
        self.lbl_angle = QLabel("Steering Angle: 0.0 rad (0 deg)")
        self.lbl_boost = QLabel("Boost Active: False")
        
        overview_layout.addWidget(self.lbl_agent_type, 0, 0)
        overview_layout.addWidget(self.lbl_action, 0, 1)
        overview_layout.addWidget(self.lbl_angle, 1, 0)
        overview_layout.addWidget(self.lbl_boost, 1, 1)
        
        layout.addWidget(overview_group)

        # 2. Q-Values visualization (For DQN)
        q_group = QGroupBox("DQN Action Value Approximations (Q-Values)")
        q_layout = QVBoxLayout(q_group)
        
        self.action_labels = [
            "Keep Direction", "Turn Left Light (15deg)", "Turn Left Medium (45deg)", "Turn Left Hard (90deg)",
            "Turn Right Light (15deg)", "Turn Right Medium (45deg)", "Turn Right Hard (90deg)", "Boost Mode", 
            "Safest Direction"
        ]
        
        self.progress_bars = []
        self.val_labels = []
        
        for name in self.action_labels:
            row = QHBoxLayout()
            row.addWidget(QLabel(name), stretch=2)
            
            pbar = QProgressBar()
            pbar.setRange(0, 100)
            pbar.setValue(0)
            pbar.setTextVisible(False)
            row.addWidget(pbar, stretch=3)
            
            val_lbl = QLabel("0.00")
            row.addWidget(val_lbl, stretch=1)
            
            q_layout.addLayout(row)
            self.progress_bars.append(pbar)
            self.val_labels.append(val_lbl)
            
        layout.addWidget(q_group)
        layout.addStretch()

    @Slot()
    def _update_stats(self) -> None:
        # Resolve active agent
        mode = state.get("agent_mode")
        self.lbl_agent_type.setText(f"Operation Mode: {mode}")
        
        # Action names
        action_names = [
            "KEEP_DIRECTION", "TURN_LEFT_LIGHT", "TURN_LEFT_MEDIUM", "TURN_LEFT_HARD",
            "TURN_RIGHT_LIGHT", "TURN_RIGHT_MEDIUM", "TURN_RIGHT_HARD", "BOOST", "SAFEST_DIRECTION"
        ]
        
        latest_act = state.get("latest_action")
        if latest_act < len(action_names):
            self.lbl_action.setText(f"Selected Action: {action_names[latest_act]} (ID: {latest_act})")
            
        # Heading angle
        obs = state.get("latest_state_vector")
        if obs is not None:
            # We reconstruct angle
            angle = np.arctan2(obs.current_sin, obs.current_cos)
            if angle < 0:
                angle += 2 * np.pi
            deg = np.degrees(angle)
            self.lbl_angle.setText(f"Steering Angle: {angle:.2f} rad ({int(deg)} deg)")
            self.lbl_boost.setText(f"Boost Active: {obs.boost_active}")
        else:
            self.lbl_angle.setText("Steering Angle: 0.0 rad (0 deg)")
            self.lbl_boost.setText("Boost Active: False")

        # Update Q-Values if available (RL mode)
        q_vals = state.get("latest_q_values")
        if q_vals is not None and len(q_vals) == 9:
            # Normalize to [0, 100] for display
            min_q = np.min(q_vals)
            max_q = np.max(q_vals)
            span = max_q - min_q if max_q != min_q else 1.0
            
            for i, val in enumerate(q_vals):
                norm_val = int((val - min_q) / span * 100)
                self.progress_bars[i].setValue(norm_val)
                self.val_labels[i].setText(f"{val:.2f}")
                # Highlight highest value head
                if i == np.argmax(q_vals):
                    self.progress_bars[i].setStyleSheet("QProgressBar::chunk { background-color: #2e7d32; }")
                else:
                    self.progress_bars[i].setStyleSheet("")
        else:
            # Reset bars
            for i in range(9):
                self.progress_bars[i].setValue(0)
                self.val_labels[i].setText("0.00")
                self.progress_bars[i].setStyleSheet("")

    def closeEvent(self, event) -> None:
        self.timer.stop()
        super().closeEvent(event)
