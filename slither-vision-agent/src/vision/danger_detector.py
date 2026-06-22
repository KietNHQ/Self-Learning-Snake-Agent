import cv2
import numpy as np
from typing import Tuple

class DangerDetector:
    def __init__(
        self,
        process_size: int = 160,
        danger_threshold: float = 0.55,
        player_mask_radius: int = 20,
        morphology_kernel: int = 3
    ):
        self.process_size = process_size
        self.danger_threshold = danger_threshold
        self.player_mask_radius = player_mask_radius
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morphology_kernel, morphology_kernel)
        )

    def detect(self, hsv_frame: np.ndarray, food_mask: np.ndarray) -> np.ndarray:
        """
        Detects obstacles (danger zones) on screen.
        Returns:
            danger_mask (np.ndarray): binary mask of danger pixels
        """
        # Threshold: any pixel with enough brightness/value
        # Scale danger_threshold (0.0 to 1.0) to OpenCV V range (0 to 255)
        v_thresh = int(self.danger_threshold * 255)
        
        # We look for anything sufficiently bright that is NOT background
        # Background in Slither.io is dark/grid
        _, _, v = cv2.split(hsv_frame)
        mask = cv2.threshold(v, v_thresh, 255, cv2.THRESH_BINARY)[1]
        
        # Exclude food particles from danger
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(food_mask))
        
        # Exclude player's own snake at the center of screen
        cx, cy = self.process_size // 2, self.process_size // 2
        cv2.circle(mask, (cx, cy), self.player_mask_radius, 0, -1)
        
        # Clean up using morphology opening then closing
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        
        return mask
