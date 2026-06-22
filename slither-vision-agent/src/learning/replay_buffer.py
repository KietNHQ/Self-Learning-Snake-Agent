import os
import numpy as np
from typing import Tuple

class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int):
        self.capacity = capacity
        self.state_dim = state_dim
        
        self.ptr = 0
        self.size = 0
        
        # Pre-allocate numpy arrays to bypass dynamic memory fragmentation
        self.states = np.zeros((capacity, state_dim), dtype=np.float16)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float16)
        self.actions = np.zeros(capacity, dtype=np.uint8)
        self.rewards = np.zeros(capacity, dtype=np.float16)
        self.dones = np.zeros(capacity, dtype=np.bool_)

    def add(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool
    ) -> None:
        """Appends transition step to the circular buffer."""
        self.states[self.ptr] = state.astype(np.float16)
        self.next_states[self.ptr] = next_state.astype(np.float16)
        self.actions[self.ptr] = np.uint8(action)
        self.rewards[self.ptr] = np.float16(reward)
        self.dones[self.ptr] = np.bool_(done)

        # Advance write pointer and update capacity count
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Uniformly samples random batch transitions."""
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices]
        )

    def save(self, filepath: str) -> None:
        """Serializes current replay buffer contents to a compressed npz file."""
        np.savez_compressed(
            filepath,
            states=self.states[:self.size],
            next_states=self.next_states[:self.size],
            actions=self.actions[:self.size],
            rewards=self.rewards[:self.size],
            dones=self.dones[:self.size],
            ptr=self.ptr,
            size=self.size
        )

    def load(self, filepath: str) -> None:
        """Loads and populates buffer from an npz file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Replay buffer checkpoint not found: {filepath}")
        
        with np.load(filepath) as data:
            loaded_size = int(data["size"])
            self.states[:loaded_size] = data["states"]
            self.next_states[:loaded_size] = data["next_states"]
            self.actions[:loaded_size] = data["actions"]
            self.rewards[:loaded_size] = data["rewards"]
            self.dones[:loaded_size] = data["dones"]
            self.ptr = int(data["ptr"])
            self.size = loaded_size

    def memory_usage_mb(self) -> float:
        """Calculates memory allocated by pre-allocated numpy arrays in Megabytes."""
        bytes_total = (
            self.states.nbytes +
            self.next_states.nbytes +
            self.actions.nbytes +
            self.rewards.nbytes +
            self.dones.nbytes
        )
        return bytes_total / (1024 * 1024)
