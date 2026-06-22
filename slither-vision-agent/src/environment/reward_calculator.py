import numpy as np
from typing import Tuple, Dict
from src.config import RewardConfig
from src.core.types import Action

class RewardCalculator:
    def __init__(self, cfg: RewardConfig):
        self.cfg = cfg

    def calculate(
        self,
        danger_distances: np.ndarray,
        food_densities: np.ndarray,
        action: int,
        current_angle: float,
        prev_angle: float,
        size_increased: bool,
        is_dead: bool,
        boost_active: bool,
        num_rays: int = 16
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculates step reward and returns individual reward components.
        Returns:
            Tuple of:
            - total_reward (float): clipped reward
            - components (Dict[str, float]): individual unclipped components
        """
        components = {
            "survival": 0.0,
            "safer_direction": 0.0,
            "food_progress": 0.0,
            "growth": 0.0,
            "danger_penalty": 0.0,
            "critical_danger": 0.0,
            "unnecessary_turn": 0.0,
            "unnecessary_boost": 0.0,
            "death": 0.0
        }

        # 1. Death check (immediate terminate penalty)
        if is_dead:
            components["death"] = self.cfg.death
            total = sum(components.values())
            return float(np.clip(total, -10.0, 10.0)), components

        # 2. Survival reward
        components["survival"] = self.cfg.survival

        # Resolve index of ray matching current angle
        heading_ray_idx = int(round(current_angle * num_rays / (2 * np.pi))) % num_rays
        
        # 3. Safer direction reward
        # Check if the danger distance of the heading ray is high (path is open)
        heading_danger_dist = danger_distances[heading_ray_idx]
        if heading_danger_dist > 0.6:
            components["safer_direction"] = self.cfg.safer_direction

        # 4. Food Progress reward
        # Steering towards food that is safe (danger distance > 0.4)
        heading_food_density = food_densities[heading_ray_idx]
        if heading_food_density > 0.1 and heading_danger_dist > 0.4:
            components["food_progress"] = self.cfg.food_progress

        # 5. Size Growth reward
        if size_increased:
            components["growth"] = self.cfg.growth

        # 6. Danger proximity penalty
        min_danger_dist = np.min(danger_distances)
        if min_danger_dist < 0.4:
            components["danger_penalty"] = self.cfg.danger  # negative penalty

        # 7. Critical danger penalty (danger directly ahead is too close)
        # Check heading ray and adjacent 2 rays
        danger_ahead = min(
            danger_distances[heading_ray_idx],
            danger_distances[(heading_ray_idx - 1) % num_rays],
            danger_distances[(heading_ray_idx + 1) % num_rays]
        )
        if danger_ahead < 0.2:
            components["critical_danger"] = self.cfg.critical_danger

        # 8. Unnecessary turn penalty (heavy oscillations)
        angle_diff = abs((current_angle - prev_angle + np.pi) % (2 * np.pi) - np.pi)
        if angle_diff > np.radians(45.0):
            components["unnecessary_turn"] = self.cfg.unnecessary_turn

        # 9. Unnecessary boost penalty (boosting when no food is nearby, or in danger)
        if boost_active:
            if heading_food_density < 0.05 or danger_ahead < 0.5:
                components["unnecessary_boost"] = self.cfg.unnecessary_boost

        total = sum(components.values())
        # Clip reward to [-10, 10]
        clipped_total = float(np.clip(total, -10.0, 10.0))

        return clipped_total, components
