import time
import logging
from pynput.keyboard import Controller, Key

logger = logging.getLogger("respawn_helper")

class RespawnHelper:
    def __init__(self):
        self.keyboard = Controller()

    def respawn(self) -> None:
        """
        Attempts to respawn by simulating pressing the 'Enter' key,
        which triggers the default play/restart action on Slither.io.
        """
        logger.info("Attempting to respawn the snake...")
        try:
            # Press Enter
            self.keyboard.press(Key.enter)
            time.sleep(0.05)
            self.keyboard.release(Key.enter)
            
            time.sleep(0.5)
            
            # Fallback extra press
            self.keyboard.press(Key.enter)
            time.sleep(0.05)
            self.keyboard.release(Key.enter)
            
        except Exception as e:
            logger.error(f"Error executing respawn sequence: {e}")
