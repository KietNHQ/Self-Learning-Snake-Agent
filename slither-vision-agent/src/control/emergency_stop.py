import logging
import threading
from pynput import keyboard, mouse
from src.core.state import state
from src.core.events import broker, Events

logger = logging.getLogger("emergency_stop")

class EmergencyStopListener:
    def __init__(self, corner_stop: bool = True):
        self.corner_stop = corner_stop
        self._keyboard_listener = None
        self._mouse_listener = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """Starts the keyboard and mouse listener threads."""
        with self._lock:
            if self._keyboard_listener is not None:
                return
                
            # Keyboard global listener
            self._keyboard_listener = keyboard.Listener(
                on_press=self._on_key_press
            )
            self._keyboard_listener.start()
            
            # Mouse global listener for top-left check
            if self.corner_stop:
                self._mouse_listener = mouse.Listener(
                    on_move=self._on_mouse_move
                )
                self._mouse_listener.start()
                
            logger.info("Emergency stop listeners started (F8=Pause, F9=Resume, F10=Terminate, (0,0)=Escape).")

    def stop(self) -> None:
        """Stops the listener threads."""
        with self._lock:
            if self._keyboard_listener:
                self._keyboard_listener.stop()
                self._keyboard_listener = None
            if self._mouse_listener:
                self._mouse_listener.stop()
                self._mouse_listener = None
            logger.info("Emergency stop listeners stopped.")

    def _on_key_press(self, key) -> None:
        try:
            # Check key code or function keys
            if key == keyboard.Key.f8:
                if not state.get("agent_paused"):
                    state.set("agent_paused", True)
                    logger.warning("[HOTKEY] F8 Pressed: Agent PAUSED.")
                    broker.emit(Events.SAFETY_ALERT, reason="Hotkey F8 Pressed", is_critical=False)
                    
            elif key == keyboard.Key.f9:
                if state.get("agent_paused"):
                    state.set("agent_paused", False)
                    logger.info("[HOTKEY] F9 Pressed: Agent RESUMED.")
                    
            elif key == keyboard.Key.f10:
                if state.get("agent_running"):
                    state.set("agent_running", False)
                    state.set("agent_paused", False)
                    logger.warning("[HOTKEY] F10 Pressed: Agent TERMINATED completely.")
                    broker.emit(Events.SAFETY_ALERT, reason="Hotkey F10 Pressed", is_critical=True)
        except Exception as e:
            logger.error(f"Error handling key press in safety listener: {e}")

    def _on_mouse_move(self, x: float, y: float) -> None:
        # Check if cursor is in top-left corner (0, 0) or close to it
        if x <= 5 and y <= 5:
            if state.get("agent_running") and not state.get("agent_paused"):
                state.set("agent_running", False)
                state.set("agent_paused", False)
                logger.warning("[SAFETY CORNER] Mouse moved to top-left corner. Agent TERMINATED.")
                broker.emit(
                    Events.SAFETY_ALERT, 
                    reason="Mouse cursor moved to safety corner", 
                    is_critical=True
                )
