import numpy as np
from src.environment.reward_calculator import RewardCalculator
from src.config import RewardConfig

def test_reward_calculator_death():
    """Verify that death overrides all positive components and outputs clipped death penalty."""
    cfg = RewardConfig(
        survival=0.01,
        safer_direction=0.05,
        food_progress=0.10,
        growth=0.20,
        danger=-0.10,
        critical_danger=-0.30,
        unnecessary_turn=-0.05,
        unnecessary_boost=-0.10,
        death=-10.0
    )
    calc = RewardCalculator(cfg)
    
    danger_distances = np.ones(16, dtype=np.float16)
    food_densities = np.zeros(16, dtype=np.float16)
    
    reward, comps = calc.calculate(
        danger_distances=danger_distances,
        food_densities=food_densities,
        action=0,
        current_angle=0.0,
        prev_angle=0.0,
        size_increased=True,  # Even if growth occurred
        is_dead=True,
        boost_active=False
    )
    
    assert reward == -10.0
    assert comps["death"] == -10.0

def test_reward_calculator_survival_and_danger():
    """Verify reward components during active play, danger presence, and steering checks."""
    cfg = RewardConfig(
        survival=0.01,
        safer_direction=0.05,
        food_progress=0.10,
        growth=0.20,
        danger=-0.10,
        critical_danger=-0.30,
        unnecessary_turn=-0.05,
        unnecessary_boost=-0.10,
        death=-10.0
    )
    calc = RewardCalculator(cfg)
    
    # Place a critical danger directly ahead (ray index 0)
    danger_distances = np.ones(16, dtype=np.float16)
    danger_distances[0] = 0.05  # Critical danger ahead!
    
    food_densities = np.zeros(16, dtype=np.float16)
    
    reward, comps = calc.calculate(
        danger_distances=danger_distances,
        food_densities=food_densities,
        action=0,
        current_angle=0.0,  # Steering directly towards ray 0 (danger)
        prev_angle=0.0,
        size_increased=False,
        is_dead=False,
        boost_active=False
    )
    
    # We should get survival (+0.01) + danger proximity penalty (-0.10) + critical danger penalty (-0.30)
    # Safer direction should be 0.0 since heading_danger_dist (0.05) is <= 0.6
    expected_unclipped = 0.01 - 0.10 - 0.30
    assert np.allclose(reward, expected_unclipped)
    assert comps["critical_danger"] == -0.30
    assert comps["danger_penalty"] == -0.10
