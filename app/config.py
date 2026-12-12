from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_live_model: str = Field(default="gemini-3.8-live", alias="GEMINI_LIVE_MODEL")
    vertex_location: str = Field(default="us-central1", alias="VERTEX_LOCATION")
    data_backend: Literal["firestore", "memory"] = Field(
        default="memory", alias="DATA_BACKEND"
    )
    google_cloud_project: Optional[str] = Field(
        default=None, alias="GOOGLE_CLOUD_PROJECT"
    )
    google_application_credentials: Optional[str] = Field(
        default=None, alias="GOOGLE_APPLICATION_CREDENTIALS"
    )
    firestore_emulator_host: Optional[str] = Field(
        default=None, alias="FIRESTORE_EMULATOR_HOST"
    )

    @property
    def use_vertex_ai(self) -> bool:
        proj = (self.google_cloud_project or "").strip()
        return bool(proj) and not proj.startswith("your_")

    @property
    def has_gemini_auth(self) -> bool:
        return self.use_vertex_ai


@lru_cache
def get_settings() -> Settings:
    return Settings()
