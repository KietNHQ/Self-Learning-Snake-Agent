import sys
import os
import argparse
import logging
from PySide6.QtWidgets import QApplication

# Bootstrap: Add project root to sys.path to resolve 'src' imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.utils.logging import setup_logging
from src.utils.validation import validate_environment
from src.core.state import state
from src.app import ApplicationController
from src.ui.main_window import MainWindow

logger = logging.getLogger("main")

def main():
    parser = argparse.ArgumentParser(description="Slither Vision Agent")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default.yaml", 
        help="Path to YAML configuration file"
    )
    args = parser.parse_args()

    # 1. Load config
    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Error loading configuration: {e}")
        sys.exit(1)

    # 2. Setup Logging
    # Default to INFO, but could be loaded from config
    setup_logging("INFO")
    logger.info("Initializing Slither Vision Learning Agent...")

    # 3. Validate and build directory environment
    if not validate_environment():
        logger.critical("Project directories could not be initialized. Exiting.")
        sys.exit(1)

    # Store initial path inside state
    state.set("config_path", args.config)
    state.set("safe_demo", cfg.app.safe_demo)

    # 4. Initialize PySide6 application
    app = QApplication(sys.argv)
    
    # 5. Create Controller and main UI
    controller = ApplicationController(cfg)
    window = MainWindow(controller)
    window.show()

    logger.info("Starting Desktop GUI Event Loop.")
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
