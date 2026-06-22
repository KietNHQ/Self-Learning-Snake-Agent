import os
from pathlib import Path

def get_project_root() -> Path:
    """Returns the root directory of the slither-vision-agent project."""
    # File is at: src/utils/paths.py
    return Path(__file__).resolve().parent.parent.parent

def get_absolute_path(*path_parts: str) -> str:
    """Resolves relative path elements against the project root."""
    root = get_project_root()
    return str(root.joinpath(*path_parts))

def ensure_directory_exists(path_str: str) -> None:
    """Creates parent directory/directories if they do not exist."""
    path = Path(path_str)
    # If the path has an extension, assume it's a file, otherwise directory
    if path.suffix:
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path.mkdir(parents=True, exist_ok=True)
