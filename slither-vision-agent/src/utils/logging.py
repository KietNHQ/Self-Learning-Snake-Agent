import logging
import os
from logging.handlers import RotatingFileHandler
from rich.logging import RichHandler
from src.utils.paths import get_absolute_path, ensure_directory_exists

def setup_logging(level: str = "INFO") -> None:
    """Sets up root logging with rotating file handler and colored console handler."""
    log_dir = get_absolute_path("logs")
    ensure_directory_exists(log_dir)
    log_file = os.path.join(log_dir, "agent.log")

    # String format for raw file logging
    log_formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s:%(lineno)d] - %(message)s"
    )

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Avoid duplicate handlers if setup is called multiple times
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # 1. Console Rich Handler
    try:
        console_handler = RichHandler(
            level=numeric_level,
            show_path=False,
            markup=True,
            rich_tracebacks=True
        )
        root_logger.addHandler(console_handler)
    except Exception:
        # Fallback to standard StreamHandler if Rich fails to initialize
        fallback_handler = logging.StreamHandler()
        fallback_handler.setFormatter(log_formatter)
        root_logger.addHandler(fallback_handler)

    # 2. Rotating File Handler (Max 5MB per file, keeping 3 backups)
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )
    file_handler.setFormatter(log_formatter)
    file_handler.setLevel(numeric_level)
    root_logger.addHandler(file_handler)

    logging.info(f"Logging initialized. Level: {level}. Log file: {log_file}")
