import pytest
from src.control.emergency_stop import EmergencyStopListener

def test_emergency_stop_listener_lifecycle():
    """Verifies that the emergency stop hook starts and stops its background threads cleanly."""
    listener = EmergencyStopListener(corner_stop=False)
    
    try:
        # Start the global key hook thread
        listener.start()
        assert listener._keyboard_listener is not None
        assert listener._keyboard_listener.is_alive()
        assert listener._mouse_listener is None  # corner_stop=False
    finally:
        # Stop threads and release hooks
        listener.stop()
        assert listener._keyboard_listener is None
