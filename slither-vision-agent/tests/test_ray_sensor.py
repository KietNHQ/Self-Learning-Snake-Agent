import numpy as np
from src.vision.ray_sensor import RaySensor
from src.core.types import FoodParticle

def test_ray_sensor_no_obstacles():
    """Verify that an empty environment registers zero risk, max distance, and zero food."""
    sensor = RaySensor(num_rays=8, process_size=160, inner_radius=10, outer_radius=80)
    danger_mask = np.zeros((160, 160), dtype=np.uint8)
    food_particles = []
    
    d_dist, f_dense, f_space, r_score = sensor.sense(danger_mask, food_particles)
    
    assert np.allclose(d_dist, 1.0)
    assert np.allclose(f_space, 1.0)
    assert np.allclose(r_score, 0.0)
    assert np.allclose(f_dense, 0.0)

def test_ray_sensor_obstacle_intersection():
    """Verify that putting a danger pixel along a specific ray results in registered risk and shortened distance."""
    # center = 50, inner_radius = 10, outer_radius = 50
    sensor = RaySensor(num_rays=4, process_size=100, inner_radius=10, outer_radius=50)
    
    danger_mask = np.zeros((100, 100), dtype=np.uint8)
    
    # Ray 0 goes strictly right: theta = 0, dx=1, dy=0. Path elements: (50+r, 50).
    # Let's put a danger pixel at (x=70, y=50)
    danger_mask[50, 70] = 255
    
    d_dist, _, _, r_score = sensor.sense(danger_mask, [])
    
    # Ray 0 should report danger intersection
    assert d_dist[0] < 1.0
    assert r_score[0] > 0.0
    
    # Rays 1, 2, and 3 should remain clear (1.0 distance, 0.0 risk)
    assert d_dist[1] == 1.0
    assert d_dist[2] == 1.0
    assert d_dist[3] == 1.0
    assert r_score[1] == 0.0

def test_ray_sensor_food_density():
    """Verify that placing a food particle nearby registers food density on the closest ray direction."""
    # center = 50, outer_radius = 50
    sensor = RaySensor(num_rays=4, process_size=100, inner_radius=10, outer_radius=50)
    danger_mask = np.zeros((100, 100), dtype=np.uint8)
    
    # Place food particle at (50, 80) which is strictly downward (theta = 90 deg = ray index 1)
    food_particles = [
        FoodParticle(center=(50, 80), radius=5.0, area=25.0, intensity=1.0)
    ]
    
    _, f_dense, _, _ = sensor.sense(danger_mask, food_particles)
    
    # Ray 1 should show positive food density
    assert f_dense[1] > 0.0
    # Other rays should show zero density
    assert f_dense[0] == 0.0
    assert f_dense[2] == 0.0
    assert f_dense[3] == 0.0
