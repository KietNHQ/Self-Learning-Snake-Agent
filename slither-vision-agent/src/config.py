import os
from typing import List
import yaml
from pydantic import BaseModel, Field, ValidationError

class AppConfig(BaseModel):
    safe_demo: bool = True
    random_seed: int = 42

class CaptureConfig(BaseModel):
    backend: str = "auto"
    target_fps: int = Field(default=12, ge=1, le=60)
    roi_size: int = Field(default=480, ge=64, le=2048)
    process_size: int = Field(default=160, ge=32, le=512)
    queue_size: int = Field(default=2, ge=1, le=10)

class VisionConfig(BaseModel):
    rays: int = Field(default=16, ge=4, le=64)
    food_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    danger_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    morphology_kernel: int = Field(default=3, ge=1, le=15)

class ControlConfig(BaseModel):
    smoothing: float = Field(default=0.3, ge=0.0, le=1.0)
    max_turn_degrees: float = Field(default=35.0, ge=1.0, le=180.0)
    boost_enabled: bool = False

class RewardConfig(BaseModel):
    survival: float = 0.01
    safer_direction: float = 0.05
    food_progress: float = 0.10
    growth: float = 0.20
    danger: float = -0.10
    critical_danger: float = -0.30
    unnecessary_turn: float = -0.05
    unnecessary_boost: float = -0.10
    death: float = -10.0

class ReplayConfig(BaseModel):
    capacity: int = Field(default=30000, ge=100)
    state_dtype: str = "float16"

class TrainingConfig(BaseModel):
    batch_size: int = Field(default=64, ge=1)
    gamma: float = Field(default=0.99, ge=0.0, le=1.0)
    learning_rate: float = Field(default=0.0005, gt=0.0)
    warmup_steps: int = Field(default=1000, ge=0)
    target_update_steps: int = Field(default=1000, ge=1)
    checkpoint_episodes: int = Field(default=50, ge=1)

class EpsilonConfig(BaseModel):
    start: float = Field(default=1.0, ge=0.0, le=1.0)
    end: float = Field(default=0.05, ge=0.0, le=1.0)
    decay_steps: int = Field(default=50000, ge=1)

class NetworkConfig(BaseModel):
    hidden_sizes: List[int] = Field(default_factory=lambda: [128, 128])

class SafetyConfig(BaseModel):
    max_ram_mb: int = Field(default=4000, ge=500)
    emergency_stop_corner: bool = True

class AgentConfig(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    epsilon: EpsilonConfig = Field(default_factory=EpsilonConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)

def load_config(path: str) -> AgentConfig:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found at: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML format: {e}")
            
    try:
        return AgentConfig(**data)
    except ValidationError as e:
        # Format errors into a readable message
        errors = []
        for error in e.errors():
            loc = ".".join(str(x) for x in error["loc"])
            errors.append(f"  - {loc}: {error['msg']}")
        err_msg = "\n".join(errors)
        raise ValueError(f"Configuration validation failed:\n{err_msg}")
