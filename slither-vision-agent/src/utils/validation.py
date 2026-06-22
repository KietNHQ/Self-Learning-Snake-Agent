import os
import logging
from src.utils.paths import get_absolute_path

logger = logging.getLogger("validation")

def validate_environment() -> bool:
    """
    Ensures directories needed for writing models, behavior records,
    screenshots, and metrics are successfully created.
    """
    required_directories = [
        "models",
        "data/sessions",
        "data/behavior",
        "data/metrics",
        "screenshots",
        "logs"
    ]
    
    success = True
    for directory in required_directories:
        abs_path = get_absolute_path(directory)
        try:
            os.makedirs(abs_path, exist_ok=True)
            # Test write access
            test_file = os.path.join(abs_path, ".write_test")
            with open(test_file, "w") as f:
                f.write("test")
            os.remove(test_file)
        except Exception as e:
            logger.error(f"Directory validation/creation failed for '{directory}': {e}")
            success = False
            
    return success
