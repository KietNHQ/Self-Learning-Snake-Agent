from abc import ABC, abstractmethod
from typing import Tuple, Optional
import numpy as np

class BaseScreenCapture(ABC):
    def __init__(self, region: Tuple[int, int, int, int], target_fps: int):
        """
        Args:
            region: Tuple of (left, top, width, height) indicating screen area
            target_fps: Frame rate at which capture loop attempts to run
        """
        self.region = region
        self.target_fps = target_fps
        self.is_running = False

    @abstractmethod
    def start(self) -> None:
        """Starts the capture background thread/loop."""
        pass

    @abstractmethod
    def read_latest(self) -> Optional[np.ndarray]:
        """
        Reads the most recent frame as a uint8 BGR (or RGB) numpy array.
        Returns None if no frame is available.
        """
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stops the capture background thread/loop."""
        pass
