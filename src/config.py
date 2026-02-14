import os

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


path_to_env = os.path.join(os.getcwd(), ".env")
print("path_to_env", path_to_env, os.path.exists(path_to_env))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=path_to_env,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # MinIO configuration (primary data source)
    MINIO_ENDPOINT: str = ""
    MINIO_ACCESS_KEY: str = ""
    MINIO_SECRET_KEY: SecretStr = SecretStr("")
    MINIO_BUCKET_NAME: str = "training-service-test"
    MINIO_REGION: str = ""
    MINIO_SECURE: str = "true"

    # CVAT configuration (optional, only needed for CVAT source)
    CVAT_USERNAME: str = ""
    CVAT_PASSWORD: SecretStr = SecretStr("")
    CVAT_ORGANIZATION: str = ""
    CVAT_FORMAT_DATA: str = "COCO 1.0"
    CVAT_HOST: str = "http://localhost:8080"
    CVAT_OUTPUT_DIR: str = "./tmp-cvat"


settings = Settings()
if settings.CVAT_HOST:
    settings.CVAT_HOST = settings.CVAT_HOST.replace("\\x3a", ":")

TMP_DIR_CVAT = "./tmp-cvat"
print("Environment variables loaded successfully.")
