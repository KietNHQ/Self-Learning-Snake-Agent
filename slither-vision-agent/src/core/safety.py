import logging
import psutil
from src.core.state import state
from src.core.events import broker, Events
from src.utils.memory import get_process_ram_mb, get_gpu_memory_mb

logger = logging.getLogger("safety")

class SafetyGuard:
    def __init__(self, max_ram_mb: int = 4000):
        self.max_ram_mb = max_ram_mb
        self.paused_by_safety = False

    def check_resources(self) -> bool:
        """
        Checks current system memory.
        Returns True if safe, False if memory threshold is breached.
        """
        try:
            ram = get_process_ram_mb()
            gpu_ram = get_gpu_memory_mb()
            
            # Update shared state
            state.set("ram_usage_mb", ram)
            state.set("vram_usage_mb", gpu_ram)
            
            if ram > self.max_ram_mb:
                if not self.paused_by_safety:
                    self.paused_by_safety = True
                    logger.warning(
                        f"Memory usage critical: {ram:.1f} MB (Limit: {self.max_ram_mb} MB). "
                        "Suspending agent and training loop."
                    )
                    # Trigger pause in shared state
                    state.set("agent_paused", True)
                    # Dispatch event
                    broker.emit(
                        Events.SAFETY_ALERT,
                        reason=f"Process RAM exceeded limit: {ram:.1f}MB > {self.max_ram_mb}MB",
                        is_critical=True
                    )
                return False
            else:
                if self.paused_by_safety:
                    self.paused_by_safety = False
                    logger.info("Memory usage recovered below safety threshold.")
                return True
        except Exception as e:
            logger.error(f"Error checking safety bounds: {e}")
            return True
