import cv2
import numpy as np
from typing import Tuple

class ImagePreprocessor:
    def __init__(self, roi_size: int = 480, process_size: int = 160):
        self.roi_size = roi_size
        self.process_size = process_size

    def preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Takes raw capture frame, crops center ROI, resizes, and converts to HSV.
        Returns:
            Tuple of (resized_bgr_frame, resized_hsv_frame)
        """
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        
        # Determine crop bounds
        half_roi = self.roi_size // 2
        x0 = max(0, cx - half_roi)
        y0 = max(0, cy - half_roi)
        x1 = min(w, cx + half_roi)
        y1 = min(h, cy + half_roi)
        
        # Crop central region
        roi = frame[y0:y1, x0:x1]
        
        # Resize to process size
        resized = cv2.resize(roi, (self.process_size, self.process_size), interpolation=cv2.INTER_LINEAR)
        
        # Convert to HSV
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        
        return resized, hsv
