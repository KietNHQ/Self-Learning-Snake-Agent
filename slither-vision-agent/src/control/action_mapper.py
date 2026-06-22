import numpy as np
from typing import Tuple
from src.core.types import Action

class ActionMapper:
    def __init__(self, num_rays: int = 16):
        self.num_rays = num_rays
        # Ray angles in radians
        self.ray_angles = np.array([i * (2 * np.pi) / num_rays for i in range(num_rays)])

    def action_to_angle(
        self,
        action: int,
        current_angle: float,
        danger_distances: np.ndarray,
        free_spaces: np.ndarray
    ) -> Tuple[float, bool]:
        """
        Maps action ID to (target_angle_rad, boost_active).
        """
        # Resolve target angle and boost state
        target_angle = current_angle
        boost = False

        if action == Action.KEEP_DIRECTION:
            target_angle = current_angle
            
        elif action == Action.TURN_LEFT_LIGHT:
            target_angle = current_angle - np.radians(15.0)
            
        elif action == Action.TURN_LEFT_MEDIUM:
            target_angle = current_angle - np.radians(45.0)
            
        elif action == Action.TURN_LEFT_HARD:
            target_angle = current_angle - np.radians(90.0)
            
        elif action == Action.TURN_RIGHT_LIGHT:
            target_angle = current_angle + np.radians(15.0)
            
        elif action == Action.TURN_RIGHT_MEDIUM:
            target_angle = current_angle + np.radians(45.0)
            
        elif action == Action.TURN_RIGHT_HARD:
            target_angle = current_angle + np.radians(90.0)
            
        elif action == Action.BOOST:
            target_angle = current_angle
            boost = True
            
        elif action == Action.SAFEST_DIRECTION:
            # Pick ray index that maximizes free space
            # If multiple have the same max, choose the one closest to current angle
            max_val = np.max(free_spaces)
            candidate_indices = np.where(free_spaces == max_val)[0]
            
            best_idx = candidate_indices[0]
            min_diff = 2 * np.pi
            
            for idx in candidate_indices:
                angle_diff = abs((self.ray_angles[idx] - current_angle + np.pi) % (2 * np.pi) - np.pi)
                if angle_diff < min_diff:
                    min_diff = angle_diff
                    best_idx = idx
                    
            target_angle = self.ray_angles[best_idx]

        # Bound target angle to [0, 2*pi]
        target_angle = target_angle % (2 * np.pi)

        return target_angle, boost
