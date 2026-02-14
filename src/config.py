import os

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


path_to_env = os.path.join(os.getcwd(), ".env")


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


settings = Settings()
