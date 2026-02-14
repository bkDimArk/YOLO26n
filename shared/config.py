"""Shared configuration for all Chess AI services.

Environment-based configuration using Pydantic Settings.
Provides centralized access to model paths, ClearML config,
MinIO credentials, and service settings.
"""

import os

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


path_to_env = os.path.join(os.getcwd(), ".env")


class SharedConfig(BaseSettings):
    """Central configuration for all Chess AI microservices."""

    model_config = SettingsConfigDict(
        env_file=path_to_env,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Service model paths (override per service via env vars)
    BOARD_DETECTOR_MODEL_PATH: str = "yolo26n.pt"
    CORNER_DETECTOR_MODEL_PATH: str = ""
    PIECE_RECOGNIZER_MODEL_PATH: str = ""

    # Artifact output directories (separate per service)
    BOARD_DETECTOR_ARTIFACT_DIR: str = "./artifacts/board_detector"
    CORNER_DETECTOR_ARTIFACT_DIR: str = "./artifacts/corner_detector"
    PIECE_RECOGNIZER_ARTIFACT_DIR: str = "./artifacts/piece_recognizer"

    # MinIO configuration
    MINIO_ENDPOINT: str = ""
    MINIO_ACCESS_KEY: str = ""
    MINIO_SECRET_KEY: SecretStr = SecretStr("")
    MINIO_BUCKET_NAME: str = "training-service-test"
    MINIO_REGION: str = ""
    MINIO_SECURE: str = "true"

    # ClearML configuration
    CLEARML_WEB_HOST: str = ""
    CLEARML_API_HOST: str = ""
    CLEARML_FILES_HOST: str = ""
    CLEARML_API_ACCESS_KEY: str = ""
    CLEARML_API_SECRET_KEY: SecretStr = SecretStr("")

    # Cloudflare Access (for ClearML behind CF Zero Trust)
    CF_ACCESS_CLIENT_ID: str = ""
    CF_ACCESS_CLIENT_SECRET: SecretStr = SecretStr("")


shared_config = SharedConfig()
