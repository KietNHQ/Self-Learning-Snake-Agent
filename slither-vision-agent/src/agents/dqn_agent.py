import logging
import torch
import numpy as np

from src.agents.base_agent import BaseAgent
from src.learning.trainer import DQNTrainer
from src.config import AgentConfig
from src.core.state import state

logger = logging.getLogger("dqn_agent")

class DQNAgent(BaseAgent):
    def __init__(self, cfg: AgentConfig, trainer: DQNTrainer):
        self.cfg = cfg
        self.trainer = trainer

        self.epsilon_start = cfg.epsilon.start
        self.epsilon_end = cfg.epsilon.end
        self.decay_steps = cfg.epsilon.decay_steps
        
        self.total_steps = 0

    def select_action(self, state_vector: np.ndarray, evaluate: bool = False) -> int:
        """
        Selects discrete action using epsilon-greedy strategy.
        """
        # Calculate linear decaying epsilon
        if evaluate:
            # During evaluation, use tiny exploration or purely greedy
            epsilon = 0.05
        else:
            fraction = min(1.0, self.total_steps / self.decay_steps)
            epsilon = self.epsilon_start - fraction * (self.epsilon_start - self.epsilon_end)
            self.total_steps += 1
            
        state.set("epsilon", epsilon)

        # Exploration phase
        if np.random.rand() < epsilon:
            return int(np.random.randint(0, 9))

        # Exploitation phase (greedy)
        state_tensor = torch.tensor(
            state_vector, 
            dtype=torch.float32, 
            device=self.trainer.device
        ).unsqueeze(0)

        with torch.inference_mode():
            q_values = self.trainer.policy_net(state_tensor)
            
            # Save Q values to shared state to render on dashboard
            q_vals_cpu = q_values.cpu().numpy()[0]
            state.set("latest_q_values", q_vals_cpu)
            
            action = torch.argmax(q_values, dim=1).item()

        return int(action)
