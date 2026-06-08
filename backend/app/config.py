import os
from pathlib import Path
from pydantic_settings import BaseSettings

# Find .env relative to this file
ENV_PATH = Path(__file__).parent.parent / ".env"


class Settings(BaseSettings):
    openai_api_key: str = ""
    database_path: str = str(Path(__file__).resolve().parent.parent.parent / "hpemsal.db")
    chroma_db_path: str = str(Path(__file__).resolve().parent.parent.parent / "data" / "chroma_db")
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    chunk_size: int = 2500
    chunk_overlap: int = 400
    top_k: int = 30

    model_config = {"env_file": str(ENV_PATH), "extra": "ignore"}


settings = Settings()
