import time
import logging
import numpy as np
from typing import Tuple, Dict, Any, Optional

from src.config import AgentConfig
from src.capture.mss_capture import MSSScreenCapture
from src.capture.dxcam_capture import DXCamScreenCapture
from src.vision.preprocessor import ImagePreprocessor
from src.vision.food_detector import FoodDetector
from src.vision.danger_detector import DangerDetector
from src.vision.ray_sensor import RaySensor
from src.vision.motion_estimator import MotionEstimator
from src.vision.death_detector import DeathDetector
from src.vision.overlay import draw_overlay
from src.control.mouse_controller import MouseController
from src.control.action_mapper import ActionMapper
from src.control.respawn_helper import RespawnHelper
from src.environment.observation_builder import ObservationBuilder
from src.environment.reward_calculator import RewardCalculator
from src.core.state import state
from src.core.events import broker, Events

logger = logging.getLogger("slither_env")

class SlitherEnv:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        
        # 1. Initialize capture backend based on system compatibility
        self.capture = None
        self._init_capture()

        # 2. Vision Pipeline
        self.preprocessor = ImagePreprocessor(
            roi_size=cfg.capture.roi_size,
            process_size=cfg.capture.process_size
        )
        self.food_detector = FoodDetector(
            process_size=cfg.capture.process_size,
            food_threshold=cfg.vision.food_threshold,
            player_mask_radius=15,
            morphology_kernel=cfg.vision.morphology_kernel
        )
        self.danger_detector = DangerDetector(
            process_size=cfg.capture.process_size,
            danger_threshold=cfg.vision.danger_threshold,
            player_mask_radius=20,
            morphology_kernel=cfg.vision.morphology_kernel
        )
        self.ray_sensor = RaySensor(
            num_rays=cfg.vision.rays,
            process_size=cfg.capture.process_size,
            inner_radius=15,
            outer_radius=cfg.capture.process_size // 2
        )
        self.motion_estimator = MotionEstimator(smoothing=cfg.control.smoothing)
        self.death_detector = DeathDetector(process_size=cfg.capture.process_size)
        
        # 3. Control & Helpers
        self.mouse_controller = MouseController(
            smoothing=cfg.control.smoothing,
            max_turn_degrees=cfg.control.max_turn_degrees
        )
        self.action_mapper = ActionMapper(num_rays=cfg.vision.rays)
        self.respawn_helper = RespawnHelper()

        # 4. RL State Builders
        self.obs_builder = ObservationBuilder(num_rays=cfg.vision.rays)
        self.reward_calculator = RewardCalculator(cfg.reward)

        # Loop variables
        self.last_step_time = time.perf_counter()
        self.target_frame_time = 1.0 / cfg.capture.target_fps
        self.step_count = 0
        self.episode_reward = 0.0
        self.current_angle = 0.0
        
        # For estimating size growth
        self.base_food_count = 0
        self.estimated_size = 10.0

    def _init_capture(self) -> None:
        region = state.get("game_region")
        if region is None:
            # Placeholder region (typically center of a 1080p screen)
            region = (720, 300, 480, 480)
            state.set("game_region", region)
            
        backend = self.cfg.capture.backend
        fps = self.cfg.capture.target_fps
        q_size = self.cfg.capture.queue_size

        if backend == "dxcam" or backend == "auto":
            try:
                self.capture = DXCamScreenCapture(region, fps)
                self.capture.start()
                logger.info("DXCam screen capture backend initialized.")
            except Exception as e:
                logger.warning(f"DXCam initialization failed: {e}. Falling back to MSS.")
                self.capture = MSSScreenCapture(region, fps, q_size)
                self.capture.start()
        else:
            self.capture = MSSScreenCapture(region, fps, q_size)
            self.capture.start()

        state.set("capture_active", True)

    def close(self) -> None:
        if self.capture:
            self.capture.stop()
        self.mouse_controller.release_clicks()
        state.set("capture_active", False)

    def reset(self) -> np.ndarray:
        """Resets the environment (respawns if dead)."""
        logger.info("Resetting Slither environment...")
        self.mouse_controller.release_clicks()
        
        # Check if dead - if so, trigger respawn sequence
        self.respawn_helper.respawn()
        time.sleep(1.0)  # Wait for loading / respawn animation
        
        self.death_detector.reset()
        self.step_count = 0
        self.episode_reward = 0.0
        self.estimated_size = 10.0
        self.current_angle = 0.0
        
        # Capture first valid frame
        frame = self._get_valid_frame()
        bgr, hsv = self.preprocessor.preprocess(frame)
        
        # Detect initial state
        food_mask, food_particles = self.food_detector.detect(hsv)
        danger_mask = self.danger_detector.detect(hsv, food_mask)
        
        # Ray sensor reading
        d_dist, f_dense, f_space, r_score = self.ray_sensor.sense(danger_mask, food_particles)
        
        # Initial heading estimates
        self.current_angle, _ = self.motion_estimator.update(0.0)
        
        # Build state observation
        obs = self.obs_builder.build_observation(
            danger_distances=d_dist,
            food_densities=f_dense,
            free_spaces=f_space,
            risk_scores=r_score,
            current_angle=self.current_angle,
            angular_velocity=0.0,
            boost_active=False,
            estimated_size=self.estimated_size
        )
        
        state.update({
            "is_playing": True,
            "step_count": 0,
            "episode_reward": 0.0,
            "latest_state_vector": obs
        })
        
        return obs.to_array()

    def _get_valid_frame(self) -> np.ndarray:
        frame = None
        for _ in range(30):  # Retry up to 30 times (approx 3 seconds)
            if self.capture:
                frame = self.capture.read_latest()
            if frame is not None:
                return frame
            time.sleep(0.1)
        # Fallback dummy frame
        h, w, _ = self.cfg.capture.roi_size, self.cfg.capture.roi_size, 3
        return np.zeros((h, w, 3), dtype=np.uint8)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Executes action and processes the resulting frame.
        Returns:
            Tuple of (next_state_arr, reward, done, info)
        """
        t_start = time.perf_counter()
        
        # 1. Map action to target heading angle and boost
        obs_prev = state.get("latest_state_vector")
        if obs_prev is not None:
            danger_dist_prev = obs_prev.danger_distances
            free_space_prev = obs_prev.free_spaces
        else:
            danger_dist_prev = np.ones(self.cfg.vision.rays, dtype=np.float16)
            free_space_prev = np.ones(self.cfg.vision.rays, dtype=np.float16)
            
        target_angle, boost = self.action_mapper.action_to_angle(
            action=action,
            current_angle=self.current_angle,
            danger_distances=danger_dist_prev,
            free_spaces=free_space_prev
        )

        # 2. Control physical cursor (if safe_demo is disabled)
        self.mouse_controller.move_to_angle(target_angle, boost)

        # 3. Regulate framerate/time delta
        elapsed = time.perf_counter() - self.last_step_time
        sleep_needed = self.target_frame_time - elapsed
        if sleep_needed > 0:
            time.sleep(sleep_needed)
            
        dt = time.perf_counter() - self.last_step_time
        self.last_step_time = time.perf_counter()

        # 4. Grab latest frame
        frame = self._get_valid_frame()
        bgr, hsv = self.preprocessor.preprocess(frame)
        
        # 5. Vision processing
        food_mask, food_particles = self.food_detector.detect(hsv)
        danger_mask = self.danger_detector.detect(hsv, food_mask)
        
        # Ray sensing
        d_dist, f_dense, f_space, r_score = self.ray_sensor.sense(danger_mask, food_particles)
        
        # Heading & velocity update
        prev_angle = self.current_angle
        self.current_angle, w_vel = self.motion_estimator.update(target_angle, dt)

        # Estimate size growth based on food particles eaten
        # (Simple approximation: if particles count increases drastically, or size changes)
        size_increased = False
        num_food = len(food_particles)
        if num_food > self.base_food_count:
            # We collected particles or they appeared
            self.base_food_count = num_food
        elif num_food < self.base_food_count - 2:
            # Food count dropped, likely eaten
            self.estimated_size += 0.5
            size_increased = True
            self.base_food_count = num_food

        # 6. Death detection
        done = self.death_detector.is_dead(hsv, bgr)

        # 7. Compute reward
        reward, r_components = self.reward_calculator.calculate(
            danger_distances=d_dist,
            food_densities=f_dense,
            action=action,
            current_angle=self.current_angle,
            prev_angle=prev_angle,
            size_increased=size_increased,
            is_dead=done,
            boost_active=boost,
            num_rays=self.cfg.vision.rays
        )

        self.episode_reward += reward
        self.step_count += 1

        # 8. Build state observation
        obs = self.obs_builder.build_observation(
            danger_distances=d_dist,
            food_densities=f_dense,
            free_spaces=f_space,
            risk_scores=r_score,
            current_angle=self.current_angle,
            angular_velocity=w_vel,
            boost_active=boost,
            estimated_size=self.estimated_size
        )

        # 9. Create debug overlay frame for GUI
        overlay_frame = draw_overlay(
            bgr_frame=bgr,
            food_particles=food_particles,
            danger_mask=danger_mask,
            ray_paths=self.ray_sensor.ray_paths,
            danger_distances=d_dist,
            food_densities=f_dense,
            chosen_action=action,
            action_angle=self.current_angle,
            boost=boost
        )

        # Update Shared State variables
        state.update({
            "latest_raw_frame": frame,
            "latest_state_vector": obs,
            "latest_action": action,
            "current_reward": reward,
            "episode_reward": self.episode_reward,
            "step_count": self.step_count,
            "is_playing": not done,
            "actual_process_fps": 1.0 / dt if dt > 0 else 0.0
        })

        # Emit processed frame for the Vision panel in UI
        broker.emit(Events.PROCESSED_FRAME, overlay_frame, food_mask, danger_mask, obs)

        info = {
            "components": r_components,
            "raw_frame": frame,
            "overlay_frame": overlay_frame,
            "estimated_size": self.estimated_size
        }

        return obs.to_array(), reward, done, info
