from enum import IntEnum
from dataclasses import dataclass
from typing import Tuple, List, Optional
import numpy as np

class Action(IntEnum):
    KEEP_DIRECTION = 0
    TURN_LEFT_LIGHT = 1
    TURN_LEFT_MEDIUM = 2
    TURN_LEFT_HARD = 3
    TURN_RIGHT_LIGHT = 4
    TURN_RIGHT_MEDIUM = 5
    TURN_RIGHT_HARD = 6
    BOOST = 7
    SAFEST_DIRECTION = 8

@dataclass
class Point:
    x: float
    y: float

@dataclass
class FoodParticle:
    center: Tuple[int, int]
    radius: float
    area: float
    intensity: float

@dataclass
class StateVector:
    danger_distances: np.ndarray  # float16 array of size N
    food_densities: np.ndarray    # float16 array of size N
    free_spaces: np.ndarray       # float16 array of size N
    current_sin: float
    current_cos: float
    angular_velocity: float
    boost_active: bool
    estimated_size: float
    overall_risk: float

    def to_array(self) -> np.ndarray:
        """Converts state vector to a flat numpy array of shape (STATE_DIM,)."""
        # Pack danger, food, free spaces, followed by scalar attributes
        scalars = np.array([
            self.current_sin,
            self.current_cos,
            self.angular_velocity,
            float(self.boost_active),
            self.estimated_size,
            self.overall_risk
        ], dtype=np.float16)
        
        return np.concatenate([
            self.danger_distances.astype(np.float16),
            self.food_densities.astype(np.float16),
            self.free_spaces.astype(np.float16),
            scalars
        ])

@dataclass
class FrameMetadata:
    timestamp: float
    fps: float
    processing_time_ms: float
