import os
import glob
import logging
from typing import Tuple
import numpy as np
import torch
from torch.utils.data import Dataset
from src.utils.paths import get_absolute_path

logger = logging.getLogger("behavior_dataset")

class BehavioralDataset(Dataset):
    def __init__(self, behavior_dir: str = "data/behavior"):
        self.behavior_dir = get_absolute_path(behavior_dir)
        self.states = []
        self.actions = []
        
        self._load_all_npz_chunks()

    def _load_all_npz_chunks(self) -> None:
        """Finds and reads all npz chunks inside the behavior directory."""
        search_pattern = os.path.join(self.behavior_dir, "*.npz")
        chunk_files = glob.glob(search_pattern)
        
        for filepath in chunk_files:
            try:
                # mmap_mode allows reading elements efficiently
                with np.load(filepath, mmap_mode="r") as data:
                    # In collect_behavior.py we write: states, actions
                    if "states" in data and "actions" in data:
                        self.states.append(data["states"])
                        self.actions.append(data["actions"])
            except Exception as e:
                logger.error(f"Error loading behavior chunk '{filepath}': {e}")

        if len(self.states) > 0:
            self.states = np.concatenate(self.states, axis=0)
            self.actions = np.concatenate(self.actions, axis=0)
            logger.info(f"Behavioral dataset loaded: {len(self.states)} transitions.")
        else:
            # Create empty arrays with correct shape if no chunks exist
            self.states = np.empty((0, 54), dtype=np.float16)
            self.actions = np.empty((0,), dtype=np.uint8)
            logger.warning(f"No behavior recording chunks found in: {self.behavior_dir}")

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Convert NumPy float16 to Torch float32
        state = torch.tensor(self.states[idx], dtype=torch.float32)
        # Convert Action uint8 to Torch long int
        action = torch.tensor(self.actions[idx], dtype=torch.long)
        return state, action
