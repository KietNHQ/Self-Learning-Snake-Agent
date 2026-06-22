import cv2
import numpy as np
from typing import List, Tuple, Dict
from src.core.types import FoodParticle

class FoodDetector:
    def __init__(
        self,
        process_size: int = 160,
        food_threshold: float = 0.65,
        player_mask_radius: int = 15,
        morphology_kernel: int = 3
    ):
        self.process_size = process_size
        self.food_threshold = food_threshold
        self.player_mask_radius = player_mask_radius
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morphology_kernel, morphology_kernel)
        )

    def detect(self, hsv_frame: np.ndarray) -> Tuple[np.ndarray, List[FoodParticle], np.ndarray]:
        """
        Detects food particles.
        Returns:
            Tuple of:
            - food_mask (np.ndarray): binary mask of food pixels
            - particles (List[FoodParticle]): list of structured particles
            - food_densities (np.ndarray): density of food across N slots (normalized to [0,1])
        """
        # Threshold: Value (brightness) and Saturation
        # Scale food_threshold (0.0 to 1.0) to OpenCV V range (0 to 255)
        v_thresh = int(self.food_threshold * 255)
        s_thresh = 90  # Saturation threshold
        
        lower_bound = np.array([0, s_thresh, v_thresh])
        upper_bound = np.array([180, 255, 255])
        
        mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)
        
        # Apply morphology opening to remove tiny noise pixels
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        
        # Mask out player snake head at the center
        cx, cy = self.process_size // 2, self.process_size // 2
        cv2.circle(mask, (cx, cy), self.player_mask_radius, 0, -1)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        particles = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter by area: food particles are small but visible
            if 0.5 <= area <= 150:
                (x, y), radius = cv2.minEnclosingCircle(cnt)
                
                # Calculate mean intensity (V channel) in the contour
                c_mask = np.zeros_like(mask)
                cv2.drawContours(c_mask, [cnt], -1, 255, -1)
                mean_val = cv2.mean(hsv_frame[:, :, 2], mask=c_mask)[0]
                
                particles.append(FoodParticle(
                    center=(int(x), int(y)),
                    radius=float(radius),
                    area=float(area),
                    intensity=float(mean_val / 255.0)
                ))
                
        return mask, particles
