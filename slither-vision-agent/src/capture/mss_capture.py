import threading
import time
import logging
from typing import Tuple, Optional
import mss
import numpy as np

from src.capture.base_capture import BaseScreenCapture
from src.capture.frame_buffer import FrameBuffer

logger = logging.getLogger("mss_capture")

class MSSScreenCapture(BaseScreenCapture):
    def __init__(self, region: Tuple[int, int, int, int], target_fps: int, queue_size: int = 2):
        super().__init__(region, target_fps)
        self.frame_buffer = FrameBuffer(queue_size)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._actual_fps = 0.0

    def start(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="MSSCaptureThread", daemon=True)
        self._thread.start()
        logger.info(f"MSS capture started on region {self.region} at target {self.target_fps} FPS.")

    def _capture_loop(self) -> None:
        left, top, width, height = self.region
        monitor = {"top": int(top), "left": int(left), "width": int(width), "height": int(height)}
        
        frame_interval = 1.0 / self.target_fps
        last_fps_time = time.perf_counter()
        frame_count = 0
        
        with mss.mss() as sct:
            while not self._stop_event.is_set():
                start_time = time.perf_counter()
                
                try:
                    # Capture region
                    sct_img = sct.grab(monitor)
                    # Convert to numpy array and strip alpha channel (BGRA -> BGR)
                    frame = np.array(sct_img, dtype=np.uint8)[:, :, :3]
                    self.frame_buffer.push(frame)
                    frame_count += 1
                except Exception as e:
                    logger.error(f"MSS grab failed: {e}")
                    time.sleep(0.1)
                    continue

                # Measure actual FPS
                now = time.perf_counter()
                if now - last_fps_time >= 1.0:
                    self._actual_fps = frame_count / (now - last_fps_time)
                    frame_count = 0
                    last_fps_time = now
                
                # Regulate loop speed
                elapsed = time.perf_counter() - start_time
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    def read_latest(self) -> Optional[np.ndarray]:
        return self.frame_buffer.read_latest()

    def get_actual_fps(self) -> float:
        return self._actual_fps

    def stop(self) -> None:
        if not self.is_running:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        self.is_running = False
        self.frame_buffer.clear()
        logger.info("MSS capture stopped.")
