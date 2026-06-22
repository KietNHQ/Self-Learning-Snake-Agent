import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional

from src.config import TrainingConfig
from src.learning.network import QNetwork
from src.learning.replay_buffer import ReplayBuffer

logger = logging.getLogger("trainer")

class DQNTrainer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        cfg: TrainingConfig,
        hidden_sizes: list[int]
    ):
        self.cfg = cfg
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 1. Active Device Selection (GPU if available, fallback to CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"DQN Trainer initializing on device: {self.device}")

        # 2. Policy and Target Networks
        self.policy_net = QNetwork(state_dim, action_dim, hidden_sizes).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target net stays in eval mode

        # 3. Optimizer & Criterion
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.learning_rate)
        self.loss_fn = nn.HuberLoss()  # Huber loss as specified in build spec

        self.steps_done = 0

    def train_step(self, replay_buffer: ReplayBuffer) -> Optional[float]:
        """
        Samples a batch from the replay buffer and runs a single gradient update step.
        Returns:
            loss_val (float): calculated batch loss or None if buffer is not ready.
        """
        if replay_buffer.size < self.cfg.batch_size:
            return None

        # 1. Sample batch and transfer arrays directly to torch tensors on device
        states_arr, actions_arr, rewards_arr, next_states_arr, dones_arr = replay_buffer.sample(self.cfg.batch_size)
        
        states = torch.tensor(states_arr, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions_arr, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards_arr, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(next_states_arr, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones_arr, dtype=torch.float32, device=self.device)

        # 2. Current Q Values (action-value approximations)
        # Gather Q values for the selected actions
        q_values = self.policy_net(states).gather(1, actions)

        # 3. Double DQN Target Calculation
        # a. Choose actions that maximize Q-values using the policy network
        with torch.no_grad():
            next_state_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
            # b. Evaluate these actions using the target network
            next_q_values = self.target_net(next_states).gather(1, next_state_actions).squeeze(1)
            # c. Bellman Target: Q_target = reward + gamma * Q_target_net(s', argmax(Q_net(s', a')))
            expected_q_values = rewards + (self.cfg.gamma * next_q_values * (1.0 - dones))

        # 4. Compute Loss
        loss = self.loss_fn(q_values.squeeze(1), expected_q_values)

        # 5. Optimize Parameters
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping at 10.0 to stabilize training updates
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.steps_done += 1

        # 6. Synchronize Target Network periodically
        if self.steps_done % self.cfg.target_update_steps == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            logger.info("Synchronized Target Network weights with Policy Network.")

        return float(loss.item())

    def update_learning_rate(self, lr: float) -> None:
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
