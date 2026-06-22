import sys
import subprocess
import os

# Put path to project root in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.paths import get_absolute_path

def main():
    """Launches the primary GUI application main module."""
    main_py_path = get_absolute_path("src", "main.py")
    
    cmd = [sys.executable, main_py_path]
    if len(sys.argv) > 1:
        cmd.extend(sys.argv[1:])
    else:
        # Default config path
        cmd.extend(["--config", "config/default.yaml"])
        
    logger_str = "Launching Desktop Dashboard: " + " ".join(cmd)
    print(logger_str)
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
