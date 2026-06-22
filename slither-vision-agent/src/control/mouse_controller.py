import logging
import numpy as np
from typing import Tuple, Optional
from pynput.mouse import Controller

from src.core.state import state

logger = logging.getLogger("mouse_controller")

class MouseController:
    def __init__(
        self,
        radius: int = 120,
        dead_zone: int = 15,
        smoothing: float = 0.3,
        max_turn_degrees: float = 35.0
    ):
        self.mouse = Controller()
        self.radius = radius
        self.dead_zone = dead_zone
        self.smoothing = smoothing
        self.max_turn_rad = np.radians(max_turn_degrees)
        self.current_angle = 0.0

    def move_to_angle(self, angle: float, boost: bool = False) -> None:
        """
        Calculates screen coordinate for the given heading angle and moves physical cursor.
        Respects SAFE_DEMO state.
        """
        # 1. Check if mouse control is allowed
        if state.get("safe_demo") or not state.get("agent_running") or state.get("agent_paused"):
            return

        # 2. Get game window region
        region = state.get("game_region")
        if region is None:
            return
            
        left, top, width, height = region
        center_x = left + width // 2
        center_y = top + height // 2
        
        # 3. Limit change rate of angle (max turn speed)
        angle_diff = angle - self.current_angle
        # Wrap to [-pi, pi]
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi
        
        # Clamp to max turn speed
        if abs(angle_diff) > self.max_turn_rad:
            angle_diff = np.sign(angle_diff) * self.max_turn_rad
            
        # Apply smoothing
        self.current_angle = (self.current_angle + self.smoothing * angle_diff) % (2 * np.pi)

        # 4. Convert angle to target pixel coordinate
        target_x = int(center_x + self.radius * np.cos(self.current_angle))
        target_y = int(center_y + self.radius * np.sin(self.current_angle))

        # Enforce dead zone checks
        dist_from_center = np.sqrt((target_x - center_x)**2 + (target_y - center_y)**2)
        if dist_from_center < self.dead_zone:
            # Shift outwards along target angle
            target_x = int(center_x + self.dead_zone * np.cos(self.current_angle))
            target_y = int(center_y + self.dead_zone * np.sin(self.current_angle))

        # 5. Check screen boundaries to avoid moving mouse offscreen
        # (pynput natively clamps, but let's be safe)
        try:
            self.mouse.position = (target_x, target_y)
            
            # Click or double click to simulate boost if active
            # (In Slither.io, holding mouse click or Space activates boost)
            if boost and state.get("boost_enabled"):
                # Simulates holding left click if possible, or simple rapid clicking
                self.mouse.press(Controller.Button.left)
            else:
                self.mouse.release(Controller.Button.left)
                
        except Exception as e:
            logger.error(f"Error moving mouse cursor: {e}")

    def release_clicks(self) -> None:
        """Release mouse button state safely."""
        try:
            self.mouse.release(Controller.Button.left)
        except Exception:
            pass
