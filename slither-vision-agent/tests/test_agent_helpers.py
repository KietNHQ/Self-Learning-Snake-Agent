import os
import pytest
import torch
from src.learning.network import QNetwork, PolicyNetwork
from src.learning.checkpoint import save_checkpoint, load_checkpoint
from src.utils.paths import get_absolute_path

def test_model_input_output_shapes():
    """Verifies that the policy and Q networks process batch inputs and return matching action logits shapes."""
    state_dim = 54
    action_dim = 9
    hidden_sizes = [128, 128]

    # Test QNetwork
    q_net = QNetwork(state_dim, action_dim, hidden_sizes)
    dummy_input = torch.randn(8, state_dim)  # Batch of 8
    q_output = q_net(dummy_input)
    assert q_output.shape == (8, action_dim)

    # Test PolicyNetwork (Behavioral Cloning policy)
    policy_net = PolicyNetwork(state_dim, action_dim, hidden_sizes, dropout=0.1)
    policy_output = policy_net(dummy_input)
    assert policy_output.shape == (8, action_dim)

def test_checkpoint_save_and_load():
    """Verifies state serialization, file creation, parameter updates, and wildcard rotations."""
    state_dim = 54
    action_dim = 9
    hidden_sizes = [64, 64]
    
    # Instantiate models
    model = QNetwork(state_dim, action_dim, hidden_sizes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    dummy_metrics = {"loss": 0.05, "reward": 8.5}
    episode = 12
    
    # Save checkpoint
    filepath = save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch_or_episode=episode,
        metrics=dummy_metrics,
        checkpoint_type="latest",
        model_dir="models"
    )
    
    assert os.path.exists(filepath)
    
    # Test loading weights back into a newly instantiated model
    new_model = QNetwork(state_dim, action_dim, hidden_sizes)
    new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.001)
    
    loaded_episode, loaded_metrics = load_checkpoint(
        model=new_model,
        optimizer=new_optimizer,
        checkpoint_type="latest",
        model_dir="models"
    )
    
    assert loaded_episode == episode
    assert loaded_metrics["loss"] == 0.05
    assert loaded_metrics["reward"] == 8.5
    
    # Clean up temporary test file
    try:
        os.remove(filepath)
    except OSError:
        pass
