from abc import ABC, abstractmethod
import numpy as np

class BaseAgent(ABC):
    @abstractmethod
    def select_action(self, state_vector: np.ndarray) -> int:
        """
        Receives a flat 1D state array and selects a discrete action ID.
        Args:
            state_vector: np.ndarray of shape (STATE_DIM,)
        Returns:
            action_id: int in range [0, 8]
        """
        pass
