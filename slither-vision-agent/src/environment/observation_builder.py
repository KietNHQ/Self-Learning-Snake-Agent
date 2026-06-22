import numpy as np
from src.core.types import StateVector

class ObservationBuilder:
    def __init__(self, num_rays: int = 16):
        self.num_rays = num_rays

    def build_observation(
        self,
        danger_distances: np.ndarray,
        food_densities: np.ndarray,
        free_spaces: np.ndarray,
        risk_scores: np.ndarray,
        current_angle: float,
        angular_velocity: float,
        boost_active: bool,
        estimated_size: float
    ) -> StateVector:
        """
        Aggregates raw sensor readings and scalar metrics into a structured StateVector.
        """
        # Sin and Cos of heading angle
        current_sin = np.sin(current_angle)
        current_cos = np.cos(current_angle)
        
        # Calculate overall risk as the maximum risk score across all rays
        overall_risk = np.max(risk_scores) if len(risk_scores) > 0 else 0.0
        
        # Normalize estimated size to range [0.0, 1.0] (cap size at 1000.0)
        norm_size = min(1.0, estimated_size / 1000.0)

        # Angular velocity is typically already normalized, but let's clamp it to [-1.0, 1.0]
        norm_w = np.clip(angular_velocity, -1.0, 1.0)

        return StateVector(
            danger_distances=danger_distances.astype(np.float16),
            food_densities=food_densities.astype(np.float16),
            free_spaces=free_spaces.astype(np.float16),
            current_sin=float(current_sin),
            current_cos=float(current_cos),
            angular_velocity=float(norm_w),
            boost_active=boost_active,
            estimated_size=float(norm_size),
            overall_risk=float(overall_risk)
        )
        
    @property
    def state_dim(self) -> int:
        # 16 danger + 16 food + 16 free space + 6 scalars (sin, cos, angular_velocity, boost, size, risk)
        return self.num_rays * 3 + 6
