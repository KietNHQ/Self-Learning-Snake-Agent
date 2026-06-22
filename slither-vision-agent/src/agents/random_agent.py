import numpy as np
from src.agents.base_agent import BaseAgent

class RandomAgent(BaseAgent):
    def select_action(self, state_vector: np.ndarray) -> int:
        """Randomly samples an action from the discrete action set."""
        return int(np.random.randint(0, 9))
