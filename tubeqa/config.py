"""Settings from .env plus pipeline configs from configs/*.yaml."""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"

SUPPORTED_LANGS = ["en", "es", "hi", "fr", "de", "pt"]
LANG_NAMES = {"en": "English", "es": "Spanish", "hi": "Hindi", "fr": "French", "de": "German", "pt": "Portuguese"}

# USD per 1M tokens: (input, output). Embedding models only have input.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "groq/openai/gpt-oss-120b": (0.15, 0.60),
    "groq/openai/gpt-oss-20b": (0.075, 0.30),
    "groq/qwen/qwen3.8-27b": (0.29, 0.59),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    openai_api_key: str = ""
    groq_api_key: str = ""
    active_config: str = "v2_multilingual"
    judge_model: str = "groq/qwen/qwen3.8-27b"
    llm_max_retries: int = 2  # batch scripts raise this to ride out per-minute rate limits
    database_url: str = "postgresql+psycopg://tubeqa:tubeqa@localhost:5432/tubeqa"
    api_url: str = "http://localhost:8000"


class PipelineConfig(BaseModel):
    name: str
    embedding_model: str = "BAAI/bge-m3"
    llm_model: str = "groq/openai/gpt-oss-120b"
    aux_model: str | None = None  # translation / paraphrasing; defaults to llm_model
    translate_question: bool = False
    chunker: str = "time60_o15"
    top_k: int = 5
    refusal_threshold: float = 0.30
    dense_k: int = 20
    keyword_k: int = 20
    rrf_k: int = 60

    @property
    def helper_model(self) -> str:
        return self.aux_model or self.llm_model


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def load_config(name: str | None = None) -> PipelineConfig:
    name = name or get_settings().active_config
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"Unknown config '{name}'. Available: {', '.join(list_configs())}")
    return PipelineConfig(**yaml.safe_load(path.read_text()))


def list_configs() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


def cost_usd(model: str, tokens_in: int, tokens_out: int = 0) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000
