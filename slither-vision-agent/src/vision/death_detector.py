import cv2
import numpy as np
from typing import List

class DeathDetector:
    def __init__(self, process_size: int = 160, history_length: int = 5, death_confirm_threshold: int = 4):
        self.process_size = process_size
        self.history_length = history_length
        self.death_confirm_threshold = death_confirm_threshold
        
        # Ring buffer for recent death signals
        self.history: List[bool] = []
        
        # To detect static screens (game menu / loading / crash)
        self.last_center_patch: Optional[np.ndarray] = None
        self.static_count = 0

    def reset(self) -> None:
        self.history.clear()
        self.last_center_patch = None
        self.static_count = 0

    def is_dead(self, hsv_frame: np.ndarray, raw_bgr: np.ndarray) -> bool:
        """
        Analyzes frames to detect death state.
        Returns True if death is confirmed over multiple frames.
        """
        cx, cy = self.process_size // 2, self.process_size // 2
        
        # 1. Check if the center (where snake head should be) is just dark background grid
        # In Slither.io, background grid is dark (V < 50)
        center_patch_hsv = hsv_frame[cy-5:cy+5, cx-5:cx+5]
        mean_v = np.mean(center_patch_hsv[:, :, 2])
        
        # If mean V is low, the snake head has likely dissolved into food/background
        head_missing = mean_v < 65.0
        
        # 2. Check for static screen in the center
        # (Usually menu button / nickname entry box does not move)
        center_patch_bgr = raw_bgr[cy-10:cy+10, cx-10:cx+10]
        is_static = False
        if self.last_center_patch is not None:
            # Calculate pixel differences
            diff = cv2.absdiff(center_patch_bgr, self.last_center_patch)
            mean_diff = np.mean(diff)
            if mean_diff < 1.5:  # Very little variation
                self.static_count += 1
            else:
                self.static_count = 0
        self.last_center_patch = center_patch_bgr.copy()
        
        # If static for more than 10 frames, it's probably menu/dead
        screen_static = self.static_count > 10
        
        # 3. Check for specific menu buttons color signature (optional/fallback)
        # Combine cues: if head is missing or screen is static/menu
        frame_signal = head_missing or screen_static
        
        # Update history buffer
        self.history.append(frame_signal)
        if len(self.history) > self.history_length:
            self.history.pop(0)
            
        # Require agreement of at least death_confirm_threshold frames
        confirmed_dead = sum(self.history) >= self.death_confirm_threshold
        
        return confirmed_dead
