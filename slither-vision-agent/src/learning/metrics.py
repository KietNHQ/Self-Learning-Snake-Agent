import os
import logging
import pandas as pd
from src.utils.paths import get_absolute_path

logger = logging.getLogger("metrics")

def load_recent_metrics(max_points: int = 1000) -> pd.DataFrame:
    """
    Reads the episode history CSV and returns the latest records as a pandas DataFrame.
    Caps load at max_points to protect system memory.
    """
    csv_path = get_absolute_path("data", "metrics", "history.csv")
    
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        # Return empty dataframe with correct structure
        columns = [
            "episode", "agent", "reward", "steps", "survival_seconds",
            "estimated_growth", "deaths", "epsilon", "average_loss",
            "fps", "ram_mb", "vram_mb"
        ]
        return pd.DataFrame(columns=columns)

    try:
        df = pd.read_csv(csv_path)
        if len(df) > max_points:
            df = df.iloc[-max_points:]
        return df
    except Exception as e:
        logger.error(f"Failed to load recent metrics from CSV: {e}")
        return pd.DataFrame()
