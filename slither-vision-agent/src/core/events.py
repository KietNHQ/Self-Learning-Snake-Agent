import threading
from typing import Callable, Dict, List, Any

class EventBroker:
    def __init__(self):
        self._listeners: Dict[str, List[Callable[..., None]]] = {}
        self._lock = threading.RLock()

    def subscribe(self, event_type: str, callback: Callable[..., None]) -> None:
        with self._lock:
            if event_type not in self._listeners:
                self._listeners[event_type] = []
            if callback not in self._listeners[event_type]:
                self._listeners[event_type].append(callback)

    def unsubscribe(self, event_type: str, callback: Callable[..., None]) -> None:
        with self._lock:
            if event_type in self._listeners:
                try:
                    self._listeners[event_type].remove(callback)
                except ValueError:
                    pass

    def emit(self, event_type: str, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            callbacks = self._listeners.get(event_type, []).copy()
        
        for callback in callbacks:
            try:
                callback(*args, **kwargs)
            except Exception as e:
                # Basic traceback/stderr print to prevent breaking event dispatch
                import sys
                print(f"Error in event callback for {event_type}: {e}", file=sys.stderr)

# Global event broker instance
broker = EventBroker()

# Predefined Event Types
class Events:
    FRAME_CAPTURED = "frame_captured"          # arg: raw_frame (np.ndarray)
    PROCESSED_FRAME = "processed_frame"        # args: frame (np.ndarray), food_mask, danger_mask, state_vector
    ACTION_TAKEN = "action_taken"              # args: action (Action), angle (float), boost (bool)
    STATE_UPDATED = "state_updated"            # arg: state_vector (StateVector)
    EPISODE_START = "episode_start"            # arg: episode_id (int)
    EPISODE_END = "episode_end"                # args: episode_id (int), reward (float), steps (int), survival_time (float)
    SAFETY_ALERT = "safety_alert"              # args: reason (str), is_critical (bool)
    LOG_MESSAGE = "log_message"                # args: level (str), message (str)
    AGENT_MODE_CHANGED = "agent_mode_changed"  # arg: mode (str)
