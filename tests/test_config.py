"""
Test configuration loading and logging setup.
Verifies Phase 1 implementation is correct.
"""

import pytest
from pathlib import Path


def test_config_loads():
    """Test that configuration loads successfully."""
    from src.config import Settings
    
    settings = Settings()
    assert settings.project_name == "Gender Detection System"
    assert settings.image_size == 96
    assert settings.epochs == 100
    assert settings.batch_size == 64


def test_settings_paths_exist():
    """Test that settings creates necessary directories."""
    from src.config import Settings
    
    settings = Settings()
    assert settings.model_path.exists()
    assert settings.log_path.exists()
    assert settings.data_path.exists()


def test_logger_initializes():
    """Test that logger initializes without errors."""
    from src.core import logger
    
    logger.info("Test log message")
    assert logger is not None


def test_exceptions_work():
    """Test that custom exceptions are raised correctly."""
    from src.core import (
        GenderDetectionException,
        ModelError,
        DataError,
        InferenceError,
    )
    
    with pytest.raises(ModelError):
        raise ModelError("Test model error")
    
    with pytest.raises(DataError):
        raise DataError("Test data error")
    
    with pytest.raises(InferenceError):
        raise InferenceError("Test inference error")


def test_constants_defined():
    """Test that constants are properly defined."""
    from src.core.constants import Gender, GenderLabel
    
    assert Gender.MAN.value == "man"
    assert Gender.WOMAN.value == "woman"
    assert GenderLabel.MAN == 0
    assert GenderLabel.WOMAN == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
