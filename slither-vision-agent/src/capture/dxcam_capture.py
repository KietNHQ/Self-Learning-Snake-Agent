import logging
from typing import Tuple, Optional
import cv2
import numpy as np

from src.capture.base_capture import BaseScreenCapture

logger = logging.getLogger("dxcam_capture")

class DXCamScreenCapture(BaseScreenCapture):
    def __init__(self, region: Tuple[int, int, int, int], target_fps: int):
        super().__init__(region, target_fps)
        self.camera = None
        self._actual_fps = 0.0

    def start(self) -> None:
        if self.is_running:
            return
        
        try:
            import dxcam
            # Create DXCam instance
            self.camera = dxcam.create()
            if self.camera is None:
                raise RuntimeError("dxcam.create() returned None. DXGI might not be supported.")

            left, top, width, height = self.region
            right = left + width
            bottom = top + height
            
            # Start camera with direct screen coordinate bounds (left, top, right, bottom)
            self.camera.start(
                region=(int(left), int(top), int(right), int(bottom)),
                target_fps=self.target_fps
            )
            self.is_running = True
            logger.info(f"DXCam capture started successfully on region {(left, top, right, bottom)}.")
        except Exception as e:
            logger.error(f"Failed to start DXCam: {e}")
            self.is_running = False
            self.camera = None
            raise RuntimeError(f"DXCam initialization error: {e}")

    def read_latest(self) -> Optional[np.ndarray]:
        if not self.is_running or self.camera is None:
            return None
        
        # DXCam gets the latest frame as a numpy array in RGB format
        frame = self.camera.get_latest_frame()
        if frame is not None:
            # OpenCV operates on BGR format by default. Convert RGB -> BGR
            return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return None

    def get_actual_fps(self) -> float:
        # DXCam manages its own internal FPS. Return target_fps as a target estimate.
        return float(self.target_fps)

    def stop(self) -> None:
        if not self.is_running:
            return
        try:
            if self.camera is not None:
                self.camera.stop()
        except Exception as e:
            logger.error(f"Error while stopping DXCam: {e}")
        self.is_running = False
        logger.info("DXCam capture stopped.")
        self.camera = None
