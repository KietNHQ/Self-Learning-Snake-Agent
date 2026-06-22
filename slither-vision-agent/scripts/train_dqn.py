import sys
import os
import argparse
import time
import logging

# Setup pathing
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.app import ApplicationController
from src.core.state import state
from src.utils.logging import setup_logging

logger = logging.getLogger("train_dqn")

def main():
    parser = argparse.ArgumentParser(description="Train Double DQN Agent")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default.yaml", 
        help="Path to configuration file"
    )
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Failed to load config: {e}")
        sys.exit(1)

    setup_logging("INFO")
    
    logger.info("=== DOUBLE DQN TRAINING LOOP INITIALIZING ===")
    logger.info("Keys: [F8] Pause training | [F9] Resume training | [F10] Terminate training")
    logger.info("Make sure Slither.io is loaded in the selected browser region.")
    logger.info("Starting loops in 3 seconds...")
    time.sleep(3)

    controller = ApplicationController(cfg)
    controller.set_agent_mode("Reinforcement Learning")
    
    # Start agent loops
    controller.start_agent()

    try:
        while state.get("agent_running"):
            time.sleep(1.0)
            ep_id = state.get("episode_id")
            step_cnt = state.get("step_count")
            reward = state.get("episode_reward")
            loss = state.get("training_loss")
            epsilon = state.get("epsilon")
            ram = state.get("ram_usage_mb")
            
            print(
                f"Episode: {ep_id:03d} | Steps: {step_cnt:6d} | "
                f"Ep Reward: {reward:6.2f} | Loss: {loss:6.4f} | "
                f"Epsilon: {epsilon:.3f} | RAM: {ram:.1f}MB ", 
                end="\r"
            )
            
    except KeyboardInterrupt:
        logger.info("Interrupt detected. Terminating training...")
    finally:
        controller.stop_agent()
        logger.info("DQN training loops completed. Models saved under models/")

if __name__ == "__main__":
    main()
