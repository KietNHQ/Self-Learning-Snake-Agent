import threading
from typing import Optional
import numpy as np

class FrameBuffer:
    def __init__(self, max_size: int = 2):
        self.max_size = max_size
        self._buffer = []
        self._lock = threading.Lock()

    def push(self, frame: np.ndarray) -> None:
        """Adds a frame, dropping older ones if the capacity limit is exceeded."""
        with self._lock:
            self._buffer.append(frame)
            while len(self._buffer) > self.max_size:
                self._buffer.pop(0)  # Evict oldest frame

    def read_latest(self) -> Optional[np.ndarray]:
        """Returns the most recent frame without removing it from the buffer."""
        with self._lock:
            if not self._buffer:
                return None
            return self._buffer[-1]

    def pop(self) -> Optional[np.ndarray]:
        """Pops and returns the oldest frame available in the buffer."""
        with self._lock:
            if not self._buffer:
                return None
            return self._buffer.pop(0)

    def clear(self) -> None:
        """Removes all frames from the buffer."""
        with self._lock:
            self._buffer.clear()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)
