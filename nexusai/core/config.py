from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Mistral Settings
    mistral_api_key: str = ""
    mistral_model: str = "mistral-large-latest"
    
    # Search Settings
    tavily_api_key: str = ""
    min_confidence_threshold: float = 0.70
    
    # Project Paths
    base_path: Path = Path(__file__).resolve().parents[2]
    documents_path: Path = base_path / "data" / "documents"
    
    # App Settings
    app_name: str = "Nexus AI"
    environment: str = "local"
    app_port: int = 8001
    llm_provider: str = "mistral" # Always mistral now

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

def get_settings() -> Settings:
    return Settings()
