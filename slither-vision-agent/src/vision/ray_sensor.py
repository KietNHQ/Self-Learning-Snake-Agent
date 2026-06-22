import numpy as np
from typing import List, Tuple, Dict
from src.core.types import FoodParticle

class RaySensor:
    def __init__(
        self,
        num_rays: int = 16,
        process_size: int = 160,
        inner_radius: int = 15,
        outer_radius: int = 80
    ):
        self.num_rays = num_rays
        self.process_size = process_size
        self.inner_radius = inner_radius
        self.outer_radius = outer_radius
        self.center = process_size // 2
        
        # Precompute ray pixel coordinates for high-speed lookup
        self.ray_paths: List[List[Tuple[int, int]]] = []
        self._precompute_rays()

    def _precompute_rays(self) -> None:
        cx, cy = self.center, self.center
        for i in range(self.num_rays):
            angle = i * (2 * np.pi) / self.num_rays
            dx = np.cos(angle)
            dy = np.sin(angle)
            
            path = []
            # Walk from inner head boundary to outer border
            for r in range(self.inner_radius, self.outer_radius):
                px = int(cx + r * dx)
                py = int(cy + r * dy)
                
                # Check frame bounds
                if 0 <= px < self.process_size and 0 <= py < self.process_size:
                    path.append((px, py))
            self.ray_paths.append(path)

    def sense(
        self, 
        danger_mask: np.ndarray, 
        food_particles: List[FoodParticle]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes distance vectors, food densities, free spaces, and risks for all rays.
        Returns:
            Tuple of four numpy float16 arrays of size (num_rays,):
            - danger_distances: normalized distance to danger [0, 1]
            - food_densities: normalized food density [0, 1]
            - free_spaces: normalized free space [0, 1]
            - risk_scores: risk score per ray [0, 1]
        """
        danger_distances = np.ones(self.num_rays, dtype=np.float16)
        free_spaces = np.ones(self.num_rays, dtype=np.float16)
        
        # 1. Danger Distance & Free Space via precomputed ray walking
        for i in range(self.num_rays):
            path = self.ray_paths[i]
            if not path:
                continue
            
            hit_danger = False
            for step, (px, py) in enumerate(path):
                if danger_mask[py, px] > 0:
                    # Normalized distance: step index / total path length
                    norm_dist = step / len(path)
                    danger_distances[i] = norm_dist
                    free_spaces[i] = norm_dist
                    hit_danger = True
                    break
                    
            if not hit_danger:
                danger_distances[i] = 1.0
                free_spaces[i] = 1.0

        # 2. Food Density Binning
        food_densities = np.zeros(self.num_rays, dtype=np.float16)
        cx = self.center
        for particle in food_particles:
            px, py = particle.center
            # Calculate angle and distance
            angle = np.arctan2(py - cx, px - cx)
            if angle < 0:
                angle += 2 * np.pi
                
            # Find closest ray
            ray_idx = int(round(angle * self.num_rays / (2 * np.pi))) % self.num_rays
            
            dist = np.sqrt((px - cx)**2 + (py - cx)**2)
            norm_dist = dist / self.outer_radius
            
            # Particle contribution increases with area and proximity
            contribution = particle.area * (1.0 - min(1.0, norm_dist))
            food_densities[ray_idx] += contribution
            
        # Normalize food densities to [0.0, 1.0] (clipping at an empirical maximum of 50.0)
        food_densities = np.clip(food_densities / 50.0, 0.0, 1.0).astype(np.float16)

        # 3. Risk Score calculation
        # Risk is high if danger distance is low
        risk_scores = (1.0 - danger_distances).astype(np.float16)
        
        return danger_distances, food_densities, free_spaces, risk_scores
