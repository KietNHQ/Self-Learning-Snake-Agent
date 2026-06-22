import numpy as np
from src.agents.base_agent import BaseAgent
from src.core.types import Action

class RuleAgent(BaseAgent):
    def select_action(self, state_vector: np.ndarray) -> int:
        """
        Runs rule-based logic to navigate the snake.
        Rules:
        - If danger is ahead, steer to SAFEST_DIRECTION.
        - Otherwise, steer towards maximum food density.
        - Avoid sharp turns.
        """
        # 1. Resolve number of rays from the state vector dimension
        # state_dim = 3 * num_rays + 6
        num_rays = (len(state_vector) - 6) // 3
        
        danger_distances = state_vector[0:num_rays]
        food_densities = state_vector[num_rays:2*num_rays]
        
        # Extract heading angle using current sin and cos in state vector
        current_sin = state_vector[3*num_rays + 0]
        current_cos = state_vector[3*num_rays + 1]
        current_angle = np.arctan2(current_sin, current_cos)
        if current_angle < 0:
            current_angle += 2 * np.pi
            
        # Heading ray index
        heading_ray_idx = int(round(current_angle * num_rays / (2 * np.pi))) % num_rays
        
        # 2. Check for danger ahead (evaluate heading ray and adjacent 2 rays)
        danger_ahead = min(
            danger_distances[heading_ray_idx],
            danger_distances[(heading_ray_idx - 1) % num_rays],
            danger_distances[(heading_ray_idx + 1) % num_rays]
        )
        
        # If danger is close (dist < 0.45)
        if danger_ahead < 0.45:
            # Dangerous: trigger emergency steer
            return int(Action.SAFEST_DIRECTION)
            
        # 3. Otherwise, search for food density
        max_food_val = np.max(food_densities)
        if max_food_val > 0.02:
            # Find indices with max food
            candidate_indices = np.where(food_densities == max_food_val)[0]
            # Pick the candidate closest to heading to avoid sharp turns
            best_food_idx = candidate_indices[0]
            min_diff = num_rays
            
            for idx in candidate_indices:
                diff = abs((idx - heading_ray_idx + num_rays // 2) % num_rays - num_rays // 2)
                if diff < min_diff:
                    min_diff = diff
                    best_food_idx = idx
            
            # Map best food direction relative to heading
            diff = (best_food_idx - heading_ray_idx + num_rays // 2) % num_rays - num_rays // 2
            
            if diff == 0:
                return int(Action.KEEP_DIRECTION)
            elif diff < 0:
                # Need to turn left
                if diff >= -1:
                    return int(Action.TURN_LEFT_LIGHT)
                else:
                    return int(Action.TURN_LEFT_MEDIUM)  # Avoid TURN_LEFT_HARD to avoid sharp turns
            else:
                # Need to turn right
                if diff <= 1:
                    return int(Action.TURN_RIGHT_LIGHT)
                else:
                    return int(Action.TURN_RIGHT_MEDIUM)  # Avoid TURN_RIGHT_HARD
                    
        # 4. Default: keep heading
        return int(Action.KEEP_DIRECTION)
