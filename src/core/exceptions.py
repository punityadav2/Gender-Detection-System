"""
Custom exception classes for the Gender Detection System.
Enables precise error handling and debugging.
"""


class GenderDetectionException(Exception):
    """
    Base exception class for Gender Detection System.
    All custom exceptions should inherit from this.
    """
    
    def __init__(self, message: str, error_code: str = "UNKNOWN_ERROR"):
        """
        Initialize exception.
        
        Args:
            message: Human-readable error message
            error_code: Machine-readable error code
        """
        self.message = message
        self.error_code = error_code
        super().__init__(f"[{error_code}] {message}")


class ModelError(GenderDetectionException):
    """Exception raised for model-related errors."""
    
    def __init__(self, message: str):
        super().__init__(message, error_code="MODEL_ERROR")


class DataError(GenderDetectionException):
    """Exception raised for data loading/preprocessing errors."""
    
    def __init__(self, message: str):
        super().__init__(message, error_code="DATA_ERROR")


class InferenceError(GenderDetectionException):
    """Exception raised for inference/prediction errors."""
    
    def __init__(self, message: str):
        super().__init__(message, error_code="INFERENCE_ERROR")


class ConfigError(GenderDetectionException):
    """Exception raised for configuration errors."""
    
    def __init__(self, message: str):
        super().__init__(message, error_code="CONFIG_ERROR")


class TrainingError(GenderDetectionException):
    """Exception raised for training pipeline errors."""
    
    def __init__(self, message: str):
        super().__init__(message, error_code="TRAINING_ERROR")
