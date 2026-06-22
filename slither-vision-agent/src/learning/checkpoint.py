import os
import glob
import logging
from typing import Dict, Any, Tuple, Optional
import torch

from src.utils.paths import get_absolute_path, ensure_directory_exists

logger = logging.getLogger("checkpoint")

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch_or_episode: int,
    metrics: Dict[str, Any],
    checkpoint_type: str = "latest",
    model_dir: str = "models"
) -> str:
    """
    Saves state dictionary checkpoint and purges old checkpoints.
    checkpoint_type should be: 'latest', 'best_reward', or 'best_survival'
    """
    abs_model_dir = get_absolute_path(model_dir)
    ensure_directory_exists(abs_model_dir)
    
    # Restrict filenames
    assert checkpoint_type in ["latest", "best_reward", "best_survival"], \
        f"Invalid checkpoint type: {checkpoint_type}"

    filepath = os.path.join(abs_model_dir, f"{checkpoint_type}.pt")
    
    checkpoint_data = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "epoch_or_episode": epoch_or_episode,
        "metrics": metrics
    }
    
    try:
        torch.save(checkpoint_data, filepath)
        logger.info(f"Checkpoint saved: {filepath}")
    except Exception as e:
        logger.error(f"Failed to save model checkpoint: {e}")
        return ""

    # Rotational Clean: remove any *.pt in the directory that is not part of the allowed trio
    allowed_filenames = {"latest.pt", "best_reward.pt", "best_survival.pt"}
    for f in glob.glob(os.path.join(abs_model_dir, "*.pt")):
        if os.path.basename(f) not in allowed_filenames:
            try:
                os.remove(f)
                logger.info(f"Purged old unneeded checkpoint: {f}")
            except OSError as e:
                logger.warning(f"Could not delete old checkpoint {f}: {e}")
                
    return filepath

def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    checkpoint_type: str = "latest",
    model_dir: str = "models"
) -> Tuple[int, Dict[str, Any]]:
    """
    Loads model state from a checkpoint.
    Returns:
        Tuple of:
        - epoch_or_episode (int)
        - metrics (Dict[str, Any])
    """
    abs_model_dir = get_absolute_path(model_dir)
    filepath = os.path.join(abs_model_dir, f"{checkpoint_type}.pt")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file does not exist: {filepath}")
        
    try:
        # Load initially onto CPU to ensure cross-device safety
        checkpoint = torch.load(filepath, map_location=torch.device("cpu"))
        
        model.load_state_dict(checkpoint["model_state"])
        if optimizer is not None and checkpoint.get("optimizer_state") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            
        epoch_or_episode = checkpoint.get("epoch_or_episode", 0)
        metrics = checkpoint.get("metrics", {})
        
        logger.info(f"Loaded checkpoint '{checkpoint_type}.pt' from step {epoch_or_episode}.")
        return epoch_or_episode, metrics
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        raise e
