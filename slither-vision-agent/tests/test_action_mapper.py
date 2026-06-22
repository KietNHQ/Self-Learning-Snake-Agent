import numpy as np
from src.control.action_mapper import ActionMapper
from src.core.types import Action

def test_action_mapper_steering():
    """Checks left/right turning mathematical offsets and boost toggling."""
    mapper = ActionMapper(num_rays=16)
    
    # 1. Light Left (-15 degrees)
    angle, boost = mapper.action_to_angle(
        action=Action.TURN_LEFT_LIGHT,
        current_angle=2.0,
        danger_distances=np.ones(16),
        free_spaces=np.ones(16)
    )
    assert not boost
    expected_angle = (2.0 - np.radians(15.0)) % (2 * np.pi)
    assert np.allclose(angle, expected_angle)

    # 2. Medium Right (+45 degrees)
    angle, boost = mapper.action_to_angle(
        action=Action.TURN_RIGHT_MEDIUM,
        current_angle=1.0,
        danger_distances=np.ones(16),
        free_spaces=np.ones(16)
    )
    assert not boost
    expected_angle = (1.0 + np.radians(45.0)) % (2 * np.pi)
    assert np.allclose(angle, expected_angle)

    # 3. Boost action (Keep direction and toggle boost true)
    angle, boost = mapper.action_to_angle(
        action=Action.BOOST,
        current_angle=3.0,
        danger_distances=np.ones(16),
        free_spaces=np.ones(16)
    )
    assert boost
    assert np.allclose(angle, 3.0)

def test_action_mapper_safest_direction():
    """Checks that the mapper steer index resolves to the ray indices maximizing free space."""
    mapper = ActionMapper(num_rays=16)
    
    # Set all free spaces to 0.1, except index 4 which is 1.0 (safest path)
    # Ray index 4 = 4 * 2*pi / 16 = pi/2 radians (90 degrees, facing straight up)
    free_spaces = np.ones(16) * 0.1
    free_spaces[4] = 1.0
    
    angle, boost = mapper.action_to_angle(
        action=Action.SAFEST_DIRECTION,
        current_angle=0.0,
        danger_distances=np.ones(16),
        free_spaces=free_spaces
    )
    
    assert not boost
    assert np.allclose(angle, np.pi / 2.0)
