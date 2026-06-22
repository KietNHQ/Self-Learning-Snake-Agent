import csv
import json
import os
from typing import Dict, Any
from src.utils.paths import get_absolute_path, ensure_directory_exists

class EpisodeManager:
    def __init__(self, agent_name: str = "random"):
        self.agent_name = agent_name
        self.csv_path = get_absolute_path("data", "metrics", "history.csv")
        self.jsonl_path = get_absolute_path("data", "metrics", "history.jsonl")
        
        # Ensure directories exist
        ensure_directory_exists(self.csv_path)
        ensure_directory_exists(self.jsonl_path)
        
        self._init_csv()

    def _init_csv(self) -> None:
        """Writes headers to the CSV metrics log if the file is newly created."""
        if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
            headers = [
                "episode", "agent", "reward", "steps", "survival_seconds",
                "estimated_growth", "deaths", "epsilon", "average_loss",
                "fps", "ram_mb", "vram_mb"
            ]
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    def log_episode(
        self,
        episode: int,
        reward: float,
        steps: int,
        survival_seconds: float,
        estimated_growth: float,
        epsilon: float,
        average_loss: float,
        fps: float,
        ram_mb: float,
        vram_mb: float
    ) -> Dict[str, Any]:
        """
        Appends a completed episode metric record to disk.
        Returns:
            record (Dict[str, Any]): Dictionary of values logged.
        """
        record = {
            "episode": int(episode),
            "agent": self.agent_name,
            "reward": float(round(reward, 2)),
            "steps": int(steps),
            "survival_seconds": float(round(survival_seconds, 2)),
            "estimated_growth": float(round(estimated_growth, 2)),
            "deaths": 1,
            "epsilon": float(round(epsilon, 3)),
            "average_loss": float(round(average_loss, 4)),
            "fps": float(round(fps, 1)),
            "ram_mb": float(round(ram_mb, 1)),
            "vram_mb": float(round(vram_mb, 1))
        }

        # 1. Append JSONL
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        # 2. Append CSV
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            writer.writerow(record)

        return record
