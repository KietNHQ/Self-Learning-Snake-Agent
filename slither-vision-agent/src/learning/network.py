import torch
import torch.nn as nn
from typing import List

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: List[int]):
        """
        DQN Network.
        Args:
            state_dim: Size of the flat state vector (e.g. 54)
            action_dim: Size of action space (9)
            hidden_sizes: List of hidden layer dimensions
        """
        super().__init__()
        
        layers = []
        prev_dim = state_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(prev_dim, hidden))
            layers.append(nn.ReLU())
            prev_dim = hidden
            
        # Final action value heads
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: List[int], dropout: float = 0.1):
        """
        Behavioral Cloning network with Dropout to prevent overfitting.
        """
        super().__init__()
        
        layers = []
        prev_dim = state_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(prev_dim, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden
            
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
