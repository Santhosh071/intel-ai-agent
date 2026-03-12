from pydantic_settings import BaseSettings
from pydantic import field_validator
from functools import lru_cache
from loguru import logger


class Settings(BaseSettings):
    GROQ_API_KEY: str
    OPENWEATHER_API_KEY: str
    NASA_API_KEY: str = "DEMO_KEY"
    LLM_MODEL: str = "qwen/qwen3-32b"
    EMBED_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    RETRIEVAL_K: int = 5
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    DATA_PATH: str = "data"
    INDEX_PATH: str = "faiss_index"
    QDRANT_API_KEY: str | None = None
    QDRANT_URL: str | None = None
    QDRANT_COLLECTION_NAME: str = "intel_agent_docs"
    SUPABASE_URL: str | None = None
    SUPABASE_KEY: str | None = None
    DATABASE_URL: str | None = None
    TAVILY_API_KEY: str | None = None
    NEWSAPI_KEY: str | None = None
    REDIS_URL: str | None = None
    REDIS_TOKEN: str | None = None
    ALPHAVANTAGE_KEY: str | None = None
    CRICKETDATA_KEY: str | None = None

    @field_validator("GROQ_API_KEY")
    @classmethod
    def groq_key_must_be_real(cls, v: str) -> str:
        if v.strip() in ("", "paste_your_groq_key_here", "Enter API Key"):
            raise ValueError(
                "\n\nGROQ_API_KEY is not set!"
                "\n    Open .env and paste your real key."
                "\n    Get one free at: console.groq.com\n"
            )
        return v

    @field_validator("OPENWEATHER_API_KEY")
    @classmethod
    def weather_key_must_be_real(cls, v: str) -> str:
        if v.strip() in ("", "paste_your_openweather_key_here", "Enter API Key"):
            raise ValueError(
                "\n\n  OPENWEATHER_API_KEY is not set!"
                "\n    Open .env and paste your real key."
                "\n    Get one free at: openweathermap.org\n"
            )
        return v

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"

@lru_cache()
def get_settings() -> Settings:
    """Returns cached Settings instance. Call this everywhere."""
    try:
        s = Settings()
        logger.info(f"✓ Settings loaded | env={s.APP_ENV} | model={s.LLM_MODEL}")
        return s
    except Exception as e:
        logger.error(f"Failed to load settings: {e}")
        raise