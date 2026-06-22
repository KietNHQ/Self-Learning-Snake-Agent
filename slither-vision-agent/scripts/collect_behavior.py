import sys
import os
import argparse
import time
import logging

# Insert project root in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.app import ApplicationController
from src.core.state import state
from src.utils.logging import setup_logging

logger = logging.getLogger("collect_behavior")

def main():
    parser = argparse.ArgumentParser(description="Slither BC Data Collection CLI")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default.yaml", 
        help="Path to configuration file"
    )
    args = parser.parse_args()

    # Load configuration & initialize logging
    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Failed to load config: {e}")
        sys.exit(1)
        
    setup_logging("INFO")
    
    logger.info("=== MANUAL DATA COLLECTION SCRIPT INITIALIZING ===")
    logger.info("Make sure Slither.io is running in your browser in the center of the screen.")
    logger.info("Keys: [F8] Pause Agent | [F9] Resume Agent | [F10] Terminate Agent")
    logger.info("You can also stop and flush recorded chunks by pressing Ctrl+C in this console.")
    logger.info("Starting in 3 seconds... Prepare to play!")
    
    time.sleep(3)

    controller = ApplicationController(cfg)
    controller.set_agent_mode("Manual Data Collection")
    
    # Run loop
    controller.start_agent()
    
    try:
        while state.get("agent_running"):
            time.sleep(0.5)
            # Log current buffer size
            buffered_count = len(controller.collected_states)
            print(f"Collected samples buffered: {buffered_count} (flushes automatically at 1000) ", end="\r")
    except KeyboardInterrupt:
        logger.info("Received interrupt. Halting collection...")
    finally:
        # Stop loops and flush any leftover transitions
        controller.stop_agent()
        logger.info("Manual data collection halted successfully. Records are written in: data/behavior/")

if __name__ == "__main__":
    main()
