import os
import pytest
import yaml
from src.config import load_config, AgentConfig
from src.utils.paths import get_absolute_path

def test_load_default_config():
    """Verifies that the default yaml config loads correctly and contains appropriate defaults."""
    default_path = get_absolute_path("config", "default.yaml")
    assert os.path.exists(default_path)
    
    cfg = load_config(default_path)
    assert isinstance(cfg, AgentConfig)
    assert cfg.app.safe_demo is True
    assert cfg.capture.roi_size == 480
    assert cfg.vision.rays == 16
    assert cfg.safety.max_ram_mb == 4000

def test_load_low_memory_config():
    """Verifies that the low-memory profile config loads correctly."""
    low_mem_path = get_absolute_path("config", "low_memory.yaml")
    assert os.path.exists(low_mem_path)
    
    cfg = load_config(low_mem_path)
    assert isinstance(cfg, AgentConfig)
    assert cfg.capture.roi_size == 320
    assert cfg.vision.rays == 12
    assert cfg.replay.capacity == 15000

def test_config_validation_bounds():
    """Checks that Pydantic enforces valid boundaries (e.g. positive integers/floats)."""
    import tempfile
    
    # Write an invalid config to a temp file
    invalid_data = {
        "capture": {
            "roi_size": -5  # Out of range (ge=64)
        }
    }
    
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(invalid_data, f)
        temp_name = f.name
        
    try:
        with pytest.raises(ValueError) as exc_info:
            load_config(temp_name)
        assert "Configuration validation failed" in str(exc_info.value)
    finally:
        os.remove(temp_name)
