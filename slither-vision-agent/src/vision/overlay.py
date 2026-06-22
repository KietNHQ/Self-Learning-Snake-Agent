import cv2
import numpy as np
from typing import List, Tuple
from src.core.types import FoodParticle

def draw_overlay(
    bgr_frame: np.ndarray,
    food_particles: List[FoodParticle],
    danger_mask: np.ndarray,
    ray_paths: List[List[Tuple[int, int]]],
    danger_distances: np.ndarray,
    food_densities: np.ndarray,
    chosen_action: int = 0,
    action_angle: float = 0.0,
    boost: bool = False
) -> np.ndarray:
    """
    Renders visual debug overlays onto the BGR process frame.
    Returns:
        overlayed_img (np.ndarray): BGR image with overlays drawn
    """
    img = bgr_frame.copy()
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    # 1. Overlay Danger Mask in transparent red tint
    red_mask = np.zeros_like(img)
    red_mask[:, :, 2] = danger_mask  # BGR Red channel
    img = cv2.addWeighted(img, 1.0, red_mask, 0.4, 0)

    # 2. Draw Food Particles (as yellow circles)
    for p in food_particles:
        cv2.circle(img, p.center, int(max(2, p.radius)), (0, 255, 255), 1)

    # 3. Draw Rays
    num_rays = len(ray_paths)
    for i in range(num_rays):
        path = ray_paths[i]
        if not path:
            continue
            
        dist_norm = danger_distances[i]
        # End coordinates of the ray
        end_idx = int(dist_norm * (len(path) - 1)) if dist_norm < 1.0 else len(path) - 1
        px, py = path[end_idx]
        
        # Ray color: transitions from Red (close danger) to Green (safe)
        if dist_norm < 1.0:
            # Danger hit (Red)
            color = (0, 0, 255)
            # Draw collision dot
            cv2.circle(img, (px, py), 2, (0, 0, 255), -1)
        else:
            # Clear path (Green)
            color = (0, 255, 0)
            
        # Draw ray line
        start_px, start_py = path[0]
        cv2.line(img, (start_px, start_py), (px, py), color, 1)
        
        # Draw a small food indicator dot near the outer edge if food density > 0
        if food_densities[i] > 0.1:
            outer_px, outer_py = path[-1]
            cv2.circle(img, (outer_px, outer_py), 2, (255, 255, 0), -1)

    # 4. Draw Selected Action Arrow
    # Arrow length 30 pixels from center
    arrow_len = 35
    arrow_x = int(cx + arrow_len * np.cos(action_angle))
    arrow_y = int(cy + arrow_len * np.sin(action_angle))
    
    arrow_color = (255, 255, 255) if not boost else (0, 165, 255)  # Orange if boosting
    cv2.arrowedLine(img, (cx, cy), (arrow_x, arrow_y), arrow_color, 2, tipLength=0.3)
    
    # 5. Text Label
    action_labels = [
        "Keep Dir", "Turn L1", "Turn L2", "Turn L3", 
        "Turn R1", "Turn R2", "Turn R3", "Boost", "Seek Safe"
    ]
    lbl = action_labels[chosen_action] if chosen_action < len(action_labels) else f"Act {chosen_action}"
    cv2.putText(
        img, 
        f"A: {lbl}", 
        (5, h - 10), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.4, 
        (255, 255, 255), 
        1, 
        cv2.LINE_AA
    )
    
    return img
