"""
Application constants and enums.
Centralized constants for the entire application.
"""

from enum import Enum


class Gender(str, Enum):
    """Gender classifications."""
    MAN = "man"
    WOMAN = "woman"


class GenderLabel:
    """Gender label indices for model output."""
    MAN = 0
    WOMAN = 1


# Image processing
DEFAULT_IMAGE_SIZE = 96
DEFAULT_IMAGE_DEPTH = 3
IMAGE_NORMALIZATION_SCALE = 255.0

# Model
DEFAULT_MODEL_NAME = "gender_detection.h5"
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

# Data
DEFAULT_TEST_SPLIT = 0.2
DEFAULT_RANDOM_SEED = 42

# Training
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_VALIDATION_SPLIT = 0.2

# Face detection
DEFAULT_MIN_FACE_SIZE = 10

# Logging
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
