
import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class AppConfig:
    llm_provider: str
    chat_model: str
    embedding_provider: str
    embedding_model: str
    gemini_api_key: str = field(repr=False)
    chroma_persist_directory: Path
    chroma_collection_name: str
    chunk_size: int
    chunk_overlap: int
    retrieval_k: int
    retrieval_max_distance: float
    chat_timeout_seconds: int


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigurationError(f"{name} is required.")
    return value


def _integer_env(name: str, default: str) -> int:
    value = os.getenv(name, default).strip()
    try:
        return int(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a valid integer.") from error


def _float_env(name: str, default: str) -> float:
    value = os.getenv(name, default).strip()
    try:
        return float(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a valid number.") from error


def load_config(*, require_chat_model: bool = False) -> AppConfig:
    llm_provider = _required_env("LLM_PROVIDER").lower()
    embedding_provider = _required_env("EMBEDDING_PROVIDER").lower()
    gemini_api_key = _required_env("GEMINI_API_KEY")
    chroma_persist_directory = _required_env("CHROMA_PERSIST_DIRECTORY")
    chroma_collection_name = _required_env("CHROMA_COLLECTION_NAME")
    chat_model = os.getenv("CHAT_MODEL", "").strip()
    chunk_size = _integer_env("CHUNK_SIZE", "1000")
    chunk_overlap = _integer_env("CHUNK_OVERLAP", "150")
    retrieval_k = _integer_env("RETRIEVAL_K", "4")
    retrieval_max_distance = _float_env("RETRIEVAL_MAX_DISTANCE", "0.78")
    chat_timeout_seconds = _integer_env("CHAT_TIMEOUT_SECONDS", "60")

    if chunk_size < 100:
        raise ConfigurationError("CHUNK_SIZE must be at least 100 characters.")
    if chunk_overlap < 0:
        raise ConfigurationError("CHUNK_OVERLAP cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ConfigurationError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
    if retrieval_k < 1:
        raise ConfigurationError("RETRIEVAL_K must be at least 1.")
    if not isfinite(retrieval_max_distance) or retrieval_max_distance < 0:
        raise ConfigurationError("RETRIEVAL_MAX_DISTANCE must be a non-negative number.")
    if chat_timeout_seconds < 1:
        raise ConfigurationError("CHAT_TIMEOUT_SECONDS must be at least 1.")

    if llm_provider != "gemini":
        raise ConfigurationError(
            "LLM_PROVIDER must be 'gemini'; other providers are not supported."
        )
    if embedding_provider != "gemini":
        raise ConfigurationError(
            "EMBEDDING_PROVIDER must be 'gemini'; other providers are not supported."
        )
    if require_chat_model and not chat_model:
        raise ConfigurationError("CHAT_MODEL is required for provider initialization.")

    persistence_path = Path(chroma_persist_directory)
    if not persistence_path.is_absolute():
        persistence_path = PROJECT_ROOT / persistence_path

    return AppConfig(
        llm_provider=llm_provider,
        chat_model=chat_model,
        embedding_provider=embedding_provider,
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
        gemini_api_key=gemini_api_key,
        chroma_persist_directory=persistence_path,
        chroma_collection_name=chroma_collection_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,
        retrieval_max_distance=retrieval_max_distance,
        chat_timeout_seconds=chat_timeout_seconds,
    )


def get_safe_config_summary(config: AppConfig) -> dict:
    return {
        "llm_provider": config.llm_provider,
        "chat_model_configured": bool(config.chat_model),
        "embedding_provider": config.embedding_provider,
        "embedding_model_configured": bool(config.embedding_model),
        "gemini_api_key_loaded": bool(config.gemini_api_key),
        "chroma_persist_directory": str(config.chroma_persist_directory),
        "chroma_collection_name": config.chroma_collection_name,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "retrieval_k": config.retrieval_k,
        "retrieval_max_distance": config.retrieval_max_distance,
        "chat_timeout_seconds": config.chat_timeout_seconds,
    }
