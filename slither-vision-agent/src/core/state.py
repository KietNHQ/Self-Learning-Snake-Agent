import threading
from typing import Tuple, Optional, Any, Dict
import numpy as np
from src.core.types import StateVector

class SharedState:
    def __init__(self):
        self._lock = threading.RLock()
        
        # Capture settings
        self.game_region: Optional[Tuple[int, int, int, int]] = None  # (left, top, width, height)
        self.capture_active: bool = False
        self.actual_capture_fps: float = 0.0
        self.actual_process_fps: float = 0.0
        
        # Agent execution controls
        self.agent_mode: str = "Vision Debug"  # "Vision Debug", "Manual Data Collection", "Rule Agent", "Behavioral Cloning", "Reinforcement Learning", "Evaluation"
        self.agent_running: bool = False
        self.agent_paused: bool = False
        
        # Safety controls
        self.safe_demo: bool = True  # Safe mode by default (no mouse moves)
        self.boost_enabled: bool = False
        
        # Game states
        self.is_playing: bool = False
        self.episode_id: int = 0
        self.step_count: int = 0
        self.current_reward: float = 0.0
        self.episode_reward: float = 0.0
        
        # Latest data buffers
        self.latest_raw_frame: Optional[np.ndarray] = None
        self.latest_state_vector: Optional[StateVector] = None
        self.latest_action: int = 0
        self.latest_q_values: Optional[np.ndarray] = None
        self.epsilon: float = 1.0
        
        # Training / Replay statistics
        self.replay_buffer_size: int = 0
        self.training_loss: float = 0.0
        self.learning_rate: float = 0.0005
        
        # Hardware Stats
        self.ram_usage_mb: float = 0.0
        self.vram_usage_mb: float = 0.0
        
        # Paths
        self.config_path: str = "config/default.yaml"
        self.model_dir: str = "models"
        
    def get(self, attr_name: str) -> Any:
        with self._lock:
            return getattr(self, attr_name)

    def set(self, attr_name: str, value: Any) -> None:
        with self._lock:
            setattr(self, attr_name, value)

    def update(self, updates: Dict[str, Any]) -> None:
        with self._lock:
            for k, v in updates.items():
                setattr(self, k, v)

# Global shared state instance
state = SharedState()
