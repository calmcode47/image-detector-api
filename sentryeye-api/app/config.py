from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # API
    APP_TITLE: str = "SentryEye Prediction API"
    APP_VERSION: str = "1.0.0"
    API_KEY: str = "changeme_in_production"

    # Model
    WEIGHTS_DIR: Path = Path("weights")
    MODEL_V3_PATH: Path = Path("weights/model_v3.pt")
    MODEL_V2_PATH: Path = Path("weights/model_v2.pt")
    MODEL_V4_PATH: Path = Path("weights/detector_v4_best.pth")
    CALIBRATION_PATH: Path = Path("weights/calibration.json")

    # Inference
    DEFAULT_THRESHOLD: float = 0.38
    TTA_ENABLED: bool = True
    GRADCAM_ENABLED: bool = True
    MAX_IMAGE_SIZE_MB: int = 10
    MAX_BATCH_SIZE: int = 16

    # Rate limiting
    RATE_LIMIT: str = "30/minute"

    class Config:
        env_file = ".env"


settings = Settings()
