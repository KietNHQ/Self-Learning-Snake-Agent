import logging
import torch
import numpy as np

from src.agents.base_agent import BaseAgent
from src.learning.network import PolicyNetwork
from src.learning.checkpoint import load_checkpoint
from src.config import AgentConfig

logger = logging.getLogger("behavior_agent")

class BehaviorAgent(BaseAgent):
    def __init__(self, cfg: AgentConfig, checkpoint_type: str = "best_reward"):
        """
        Policy imitation agent executing inference from behavioral cloning weights.
        """
        self.cfg = cfg
        state_dim = cfg.vision.rays * 3 + 6
        self.action_dim = 9

        # Instantiate policy network without dropout for inference
        self.model = PolicyNetwork(
            state_dim=state_dim,
            action_dim=self.action_dim,
            hidden_sizes=cfg.network.hidden_sizes,
            dropout=0.0
        )
        self.model.eval()

        try:
            load_checkpoint(self.model, checkpoint_type=checkpoint_type)
            logger.info("Successfully loaded behavioral cloning weights for agent.")
        except Exception as e:
            logger.warning(f"Could not load BC checkpoint: {e}. Model will run untrained.")

    def select_action(self, state_vector: np.ndarray) -> int:
        # Convert state vector array to single sample batch tensor
        state_tensor = torch.tensor(state_vector, dtype=torch.float32).unsqueeze(0)
        
        # Inference mode prevents gradient history logging and saves VRAM/CPU
        with torch.inference_mode():
            logits = self.model(state_tensor)
            action = torch.argmax(logits, dim=1).item()
            
        return int(action)
