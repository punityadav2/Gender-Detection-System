"""
Configuration management using Pydantic v2 BaseSettings.
Supports .env file loading and environment variable override.
"""

from pathlib import Path
from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration loaded from environment variables and .env file.
    
    Priority order:
    1. Environment variables
    2. .env file
    3. Default values
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow",
    )
    
    # ==================== PROJECT SETTINGS ====================
    project_name: str = "Gender Detection System"
    project_version: str = "2.0.0"
    debug: bool = Field(default=False, description="Enable debug mode")
    
    # ==================== MODEL SETTINGS ====================
    model_name: str = Field(default="gender_detection.h5", description="Model filename")
    model_path: Path = Field(default=Path("models"), description="Path to models directory")
    image_size: int = Field(default=96, description="Input image size (96x96)")
    image_depth: int = Field(default=3, description="Image channels (RGB=3)")
    
    # ==================== DATA SETTINGS ====================
    data_path: Path = Field(default=Path("data"), description="Path to dataset directory")
    raw_data_path: Path = Field(default=Path("data/raw"), description="Path to raw images")
    processed_data_path: Path = Field(default=Path("data/processed"), description="Path to processed cache")
    test_split: float = Field(default=0.2, description="Train/test split ratio")
    random_seed: int = Field(default=42, description="Random seed for reproducibility")
    
    # ==================== TRAINING SETTINGS ====================
    epochs: int = Field(default=100, description="Number of training epochs")
    batch_size: int = Field(default=64, description="Training batch size")
    learning_rate: float = Field(default=1e-3, description="Initial learning rate")
    validation_split: float = Field(default=0.2, description="Validation split during training")
    
    # Data augmentation
    rotation_range: int = Field(default=25, description="Random rotation range in degrees")
    width_shift_range: float = Field(default=0.1, description="Random width shift")
    height_shift_range: float = Field(default=0.1, description="Random height shift")
    shear_range: float = Field(default=0.2, description="Shear transformation range")
    zoom_range: float = Field(default=0.2, description="Zoom range")
    horizontal_flip: bool = Field(default=True, description="Apply horizontal flip")
    
    # ==================== INFERENCE SETTINGS ====================
    confidence_threshold: float = Field(default=0.5, description="Confidence threshold for predictions")
    use_gpu: bool = Field(default=True, description="Use GPU if available")
    inference_batch_size: int = Field(default=8, description="Batch size for inference")
    enable_caching: bool = Field(default=True, description="Enable prediction caching")
    
    # ==================== FACE DETECTION SETTINGS ====================
    min_face_size: int = Field(default=10, description="Minimum face size in pixels")
    
    # ==================== LOGGING SETTINGS ====================
    log_path: Path = Field(default=Path("logs"), description="Path to logs directory")
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format string"
    )
    log_to_file: bool = Field(default=True, description="Log to file")
    log_to_console: bool = Field(default=True, description="Log to console")
    
    # ==================== MONITORING & EXPERIMENT TRACKING ====================
    track_experiments: bool = Field(default=False, description="Enable experiment tracking (MLflow/WandB)")
    experiment_name: str = Field(default="gender_detection", description="Experiment name")
    
    # ==================== FEATURE FLAGS ====================
    enable_model_quantization: bool = Field(default=False, description="Enable model quantization")
    enable_explainability: bool = Field(default=False, description="Enable model explainability (Grad-CAM)")
    
    @field_validator("model_path", "data_path", "log_path", "raw_data_path", "processed_data_path", mode="before")
    @classmethod
    def resolve_paths(cls, v: str | Path) -> Path:
        """Convert string paths to Path objects and resolve relative paths."""
        if isinstance(v, str):
            v = Path(v)
        # Resolve relative to project root
        if not v.is_absolute():
            v = Path(__file__).parent.parent.parent / v
        return v
    
    def __init__(self, **data):
        super().__init__(**data)
        # Ensure directories exist
        self.model_path.mkdir(parents=True, exist_ok=True)
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.processed_data_path.mkdir(parents=True, exist_ok=True)
    
    @property
    def full_model_path(self) -> Path:
        """Get full path to model file."""
        return self.model_path / self.model_name
    
    def __repr__(self) -> str:
        """Pretty print settings."""
        lines = [f"{self.__class__.__name__}("]
        for field_name, field_value in self.model_dump().items():
            lines.append(f"    {field_name}={field_value}")
        lines.append(")")
        return "\n".join(lines)


# Global settings instance
settings = Settings()
