import os
import psutil
import torch

def get_process_ram_mb() -> float:
    """Returns the RAM used by the current python process in Megabytes."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def get_gpu_memory_mb() -> float:
    """Returns PyTorch CUDA GPU memory utilization in Megabytes, or 0.0 if CUDA is not available."""
    if torch.cuda.is_available():
        # Get allocated memory
        allocated = torch.cuda.memory_allocated()
        # Or reserved memory
        reserved = torch.cuda.memory_reserved()
        return max(allocated, reserved) / (1024 * 1024)
    return 0.0
