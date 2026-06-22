import os
import time
import logging
import threading
import numpy as np
from typing import Optional

from src.config import AgentConfig
from src.core.state import state
from src.core.events import broker, Events
from src.core.safety import SafetyGuard
from src.core.types import Action

from src.environment.slither_env import SlitherEnv
from src.environment.episode_manager import EpisodeManager

from src.agents.random_agent import RandomAgent
from src.agents.rule_agent import RuleAgent
from src.agents.behavior_agent import BehaviorAgent
from src.agents.dqn_agent import DQNAgent

from src.learning.trainer import DQNTrainer
from src.learning.replay_buffer import ReplayBuffer
from src.learning.checkpoint import save_checkpoint
from src.control.emergency_stop import EmergencyStopListener

logger = logging.getLogger("app_controller")

class ApplicationController:
    def __init__(self, config: AgentConfig):
        self.config = config
        
        # Safety watchdog
        self.safety_guard = SafetyGuard(max_ram_mb=config.safety.max_ram_mb)
        
        # Emergency stop listeners (global hotkeys)
        self.emergency_listener = EmergencyStopListener(
            corner_stop=config.safety.emergency_stop_corner
        )
        self.emergency_listener.start()

        # Late initialization elements
        self.env: Optional[SlitherEnv] = None
        self.agent_thread: Optional[threading.Thread] = None
        
        # Episode recorders
        self.episode_manager = EpisodeManager(agent_name="random")
        
        # RL replay and trainer instances
        self.state_dim = config.vision.rays * 3 + 6
        self.action_dim = 9
        self.replay_buffer = ReplayBuffer(config.replay.capacity, self.state_dim)
        self.dqn_trainer = DQNTrainer(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            cfg=config.training,
            hidden_sizes=config.network.hidden_sizes
        )

        # Buffers for manual data collection
        self.collected_states = []
        self.collected_actions = []
        self.collected_timestamps = []
        self.collected_episodes = []
        
        # Load agents
        self.random_agent = RandomAgent()
        self.rule_agent = RuleAgent()
        self.behavior_agent = None  # Lazy load weights when requested
        self.dqn_agent = DQNAgent(config, self.dqn_trainer)

    def start_agent(self) -> bool:
        """Starts the active running loop inside a background worker thread."""
        if state.get("agent_running"):
            return False
            
        # Re-initialize capture/environment on start
        try:
            if self.env is None:
                self.env = SlitherEnv(self.config)
        except Exception as e:
            logger.error(f"Failed to initialize environment: {e}")
            return False

        # Load behavior cloning agent weights if selected
        current_mode = state.get("agent_mode")
        if current_mode == "Behavioral Cloning" and self.behavior_agent is None:
            self.behavior_agent = BehaviorAgent(self.config)

        # Set running flags
        state.set("agent_running", True)
        state.set("agent_paused", False)
        
        # Configure logging name
        mode_str = current_mode.lower().replace(" ", "_")
        self.episode_manager.agent_name = mode_str

        # Spawn loop thread
        self.agent_thread = threading.Thread(
            target=self._run_loop, 
            name="AgentLoopThread", 
            daemon=True
        )
        self.agent_thread.start()
        return True

    def stop_agent(self) -> None:
        """Kills the active agent thread."""
        state.set("agent_running", False)
        state.set("agent_paused", False)
        if self.agent_thread:
            self.agent_thread.join(timeout=1.5)
            self.agent_thread = None
        
        # Release clicks and close capture
        if self.env:
            self.env.close()
            self.env = None
        
        # Write any un-saved manual behavior recordings
        self._flush_collected_behavior()

    def set_agent_mode(self, mode: str) -> None:
        """Changes the current operation mode."""
        logger.info(f"Changing agent mode to: {mode}")
        state.set("agent_mode", mode)
        self.episode_manager.agent_name = mode.lower().replace(" ", "_")

    def _run_loop(self) -> None:
        """Core execution loop running in background."""
        logger.info("Agent execution thread loop started.")
        
        # Trigger reset
        obs = self.env.reset()
        
        ep_steps = 0
        ep_loss = []
        ep_reward = 0.0
        start_time = time.perf_counter()
        
        episode_id = state.get("episode_id")
        
        while state.get("agent_running"):
            # A. Check Pause hooks
            if state.get("agent_paused"):
                time.sleep(0.1)
                continue
                
            # B. Safety limits checks
            if not self.safety_guard.check_resources():
                time.sleep(0.5)
                continue

            current_mode = state.get("agent_mode")

            # C. Select Action based on Mode
            action = 0
            if current_mode == "Vision Debug":
                # In debug, don't execute any real action or mouse moves, keep mouse safe
                action = int(Action.KEEP_DIRECTION)
                
            elif current_mode == "Manual Data Collection":
                # User drives mouse, we intercept direction to label sample
                action = self._record_manual_sample(obs, episode_id)
                
            elif current_mode == "Rule Agent":
                action = self.rule_agent.select_action(obs)
                
            elif current_mode == "Behavioral Cloning":
                if self.behavior_agent:
                    action = self.behavior_agent.select_action(obs)
                else:
                    action = int(Action.KEEP_DIRECTION)
                    
            elif current_mode == "Reinforcement Learning":
                action = self.dqn_agent.select_action(obs, evaluate=False)
                
            elif current_mode == "Evaluation":
                # Runs Double DQN greedily for comparison
                action = self.dqn_agent.select_action(obs, evaluate=True)

            # D. Execute Step in Environment
            next_obs, reward, done, info = self.env.step(action)
            ep_reward += reward
            ep_steps += 1

            # E. Trainer / Buffer Append block
            if current_mode == "Reinforcement Learning":
                # Store transition
                self.replay_buffer.add(obs, action, reward, next_obs, done)
                state.set("replay_buffer_size", self.replay_buffer.size)
                
                # Perform training update
                if ep_steps > self.config.training.warmup_steps:
                    loss_val = self.dqn_trainer.train_step(self.replay_buffer)
                    if loss_val is not None:
                        ep_loss.append(loss_val)
                        state.set("training_loss", loss_val)

            # F. Transition state
            obs = next_obs

            # G. Check death condition
            if done:
                duration = time.perf_counter() - start_time
                avg_loss = float(np.mean(ep_loss)) if ep_loss else 0.0
                
                # Log stats to disk
                metrics_record = self.episode_manager.log_episode(
                    episode=episode_id,
                    reward=ep_reward,
                    steps=ep_steps,
                    survival_seconds=duration,
                    estimated_growth=info.get("estimated_size", 10.0) - 10.0,
                    epsilon=state.get("epsilon"),
                    average_loss=avg_loss,
                    fps=state.get("actual_process_fps"),
                    ram_mb=state.get("ram_usage_mb"),
                    vram_mb=state.get("vram_usage_mb")
                )
                
                # Trigger callback events
                broker.emit(
                    Events.EPISODE_END, 
                    episode_id=episode_id, 
                    reward=ep_reward, 
                    steps=ep_steps, 
                    survival_time=duration
                )

                # Rotate RL models checkpoints if in RL training
                if current_mode == "Reinforcement Learning":
                    if episode_id % self.config.training.checkpoint_episodes == 0:
                        save_checkpoint(
                            model=self.dqn_trainer.policy_net,
                            optimizer=self.dqn_trainer.optimizer,
                            epoch_or_episode=episode_id,
                            metrics=metrics_record,
                            checkpoint_type="latest"
                        )
                
                # Trigger reset
                episode_id += 1
                state.set("episode_id", episode_id)
                broker.emit(Events.EPISODE_START, episode_id)
                
                obs = self.env.reset()
                ep_steps = 0
                ep_reward = 0.0
                ep_loss.clear()
                start_time = time.perf_counter()

        logger.info("Agent execution thread loop stopped.")

    def _record_manual_sample(self, state_vector: np.ndarray, episode_id: int) -> int:
        """Reads mouse position, estimates steering angle, and maps to Action ID."""
        try:
            from pynput.mouse import Controller
            mouse = Controller()
            x, y = mouse.position
            
            region = state.get("game_region")
            if region is None:
                return int(Action.KEEP_DIRECTION)
                
            left, top, w, h = region
            cx, cy = left + w // 2, top + h // 2
            
            # Angle relative to center
            dx, dy = x - cx, y - cy
            user_angle = np.arctan2(dy, dx)
            if user_angle < 0:
                user_angle += 2 * np.pi
                
            # Intercept click state as boost
            # Note: We can check if left click is down, but pynput's global mouse.Listener is better.
            # For simplicity, we default boost to False unless boost_enabled is checked
            boost_active = False

            # Map user_angle to closest discrete ray angle
            num_rays = self.config.vision.rays
            ray_angles = np.array([i * (2 * np.pi) / num_rays for i in range(num_rays)])
            
            best_idx = int(round(user_angle * num_rays / (2 * np.pi))) % num_rays
            
            # Convert user ray back to discrete steering action relative to current snake angle
            current_obs = state.get("latest_state_vector")
            if current_obs is not None:
                curr_sin = current_obs.current_sin
                curr_cos = current_obs.current_cos
                curr_angle = np.arctan2(curr_sin, curr_cos)
                if curr_angle < 0:
                    curr_angle += 2 * np.pi
            else:
                curr_angle = 0.0
                
            heading_ray_idx = int(round(curr_angle * num_rays / (2 * np.pi))) % num_rays
            diff = (best_idx - heading_ray_idx + num_rays // 2) % num_rays - num_rays // 2
            
            # Map diff to discrete action ID
            if diff == 0:
                action = int(Action.KEEP_DIRECTION)
            elif diff < 0:
                if diff >= -1: action = int(Action.TURN_LEFT_LIGHT)
                elif diff >= -3: action = int(Action.TURN_LEFT_MEDIUM)
                else: action = int(Action.TURN_LEFT_HARD)
            else:
                if diff <= 1: action = int(Action.TURN_RIGHT_LIGHT)
                elif diff <= 3: action = int(Action.TURN_RIGHT_MEDIUM)
                else: action = int(Action.TURN_RIGHT_HARD)

            # Store in buffer
            self.collected_states.append(state_vector.astype(np.float16))
            self.collected_actions.append(np.uint8(action))
            self.collected_timestamps.append(np.float32(time.time()))
            self.collected_episodes.append(np.int32(episode_id))
            
            # Save in chunk of 1000 samples
            if len(self.collected_states) >= 1000:
                self._flush_collected_behavior()
                
            return action
        except Exception as e:
            logger.error(f"Error recording manual sample: {e}")
            return int(Action.KEEP_DIRECTION)

    def _flush_collected_behavior(self) -> None:
        """Writes buffered manual recordings to a compressed chunk file."""
        if not self.collected_states:
            return
            
        dest_dir = get_absolute_path("data", "behavior")
        os.makedirs(dest_dir, exist_ok=True)
        
        filepath = os.path.join(dest_dir, f"recording_{int(time.time())}.npz")
        try:
            np.savez_compressed(
                filepath,
                states=np.array(self.collected_states, dtype=np.float16),
                actions=np.array(self.collected_actions, dtype=np.uint8),
                timestamps=np.array(self.collected_timestamps, dtype=np.float32),
                episodes=np.array(self.collected_episodes, dtype=np.int32)
            )
            logger.info(f"Buffered behavior chunk written: {filepath} ({len(self.collected_states)} samples)")
        except Exception as e:
            logger.error(f"Failed to save behavior recording chunk: {e}")
            
        self.collected_states.clear()
        self.collected_actions.clear()
        self.collected_timestamps.clear()
        self.collected_episodes.clear()
        
    def __del__(self):
        self.emergency_listener.stop()
