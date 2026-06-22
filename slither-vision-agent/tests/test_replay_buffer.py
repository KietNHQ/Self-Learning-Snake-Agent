import numpy as np
import pytest
from src.learning.replay_buffer import ReplayBuffer

def test_replay_buffer_allocation_and_circular():
    """Verifies pre-allocation bounds, sequential insertion, and circular pointer wraps."""
    capacity = 10
    state_dim = 8
    
    buf = ReplayBuffer(capacity, state_dim)
    
    assert buf.capacity == 10
    assert buf.size == 0
    assert buf.ptr == 0
    assert buf.memory_usage_mb() > 0.0
    
    # Insert 15 items (exceeds capacity, causing circular overwrites)
    for i in range(15):
        dummy_state = np.arange(state_dim) + i
        dummy_next_state = dummy_state + 1
        buf.add(
            state=dummy_state,
            action=i % 9,
            reward=float(i),
            next_state=dummy_next_state,
            done=(i == 14)
        )
        
    # Size must be capped at capacity
    assert buf.size == 10
    # Pointer must wrap: 15 % 10 = 5
    assert buf.ptr == 5
    
    # Overwritten states: indices 0-4 should hold values from items 10-14
    # The oldest element remaining in buffer should be at ptr=5 (item 5)
    # Check that self.states[5] matches the state array for i = 5
    expected_state = np.arange(state_dim) + 5
    assert np.allclose(buf.states[5], expected_state)

def test_replay_buffer_sampling_shapes():
    """Checks that sampled torch batches match input configurations."""
    capacity = 100
    state_dim = 16
    buf = ReplayBuffer(capacity, state_dim)
    
    # Add 20 transitions
    for i in range(20):
        dummy_s = np.zeros(state_dim)
        buf.add(dummy_s, 2, 1.0, dummy_s, False)
        
    # Sample batch
    batch_size = 8
    states, actions, rewards, next_states, dones = buf.sample(batch_size)
    
    assert states.shape == (batch_size, state_dim)
    assert actions.shape == (batch_size,)
    assert rewards.shape == (batch_size,)
    assert next_states.shape == (batch_size, state_dim)
    assert dones.shape == (batch_size,)
    
    # Assert dtype matches specifications
    assert states.dtype == np.float16
    assert actions.dtype == np.uint8
    assert rewards.dtype == np.float16
    assert dones.dtype == np.bool_
