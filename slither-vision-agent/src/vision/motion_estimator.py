import numpy as np
from typing import Tuple

class MotionEstimator:
    def __init__(self, smoothing: float = 0.3):
        self.current_angle = 0.0        # in radians, relative to center
        self.angular_velocity = 0.0     # radians per second
        self.smoothing = smoothing

    def update(self, target_angle: float, dt: float = 1.0/12.0) -> Tuple[float, float]:
        """
        Updates the estimated heading angle and angular velocity.
        Returns:
            Tuple of:
            - current_angle (float): in range [0, 2*pi]
            - angular_velocity (float): normalized angular velocity
        """
        # Difference in angle
        diff = target_angle - self.current_angle
        
        # Handle boundary wrap-around into range [-pi, pi]
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        
        # Calculate raw velocity
        raw_velocity = diff / dt if dt > 0 else 0.0
        
        # Smoothly interpolate angle
        self.current_angle = (self.current_angle + self.smoothing * diff) % (2 * np.pi)
        
        # Apply smoothing to velocity
        self.angular_velocity = self.angular_velocity * 0.7 + raw_velocity * 0.3
        
        return self.current_angle, self.angular_velocity
