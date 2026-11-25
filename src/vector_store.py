from math import isfinite
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma

from src.config import AppConfig
from src.providers import initialize_embedding_model


class VectorStoreError(RuntimeError):
    """Safe, user-facing local vector-store initialization error."""


def _embedding_dimension(vector: list[float]) -> int:
    if not vector:
        raise VectorStoreError("Gemini embedding returned an empty vector.")
    if not all(isinstance(value, (int, float)) and isfinite(value) for value in vector):
        raise VectorStoreError("Gemini embedding returned invalid values.")
    return len(vector)


def initialize_vector_store(
    config: AppConfig,
    *,
    validate_embedding_dimension: bool = True,
) -> tuple[Chroma, int, int | None]:
    if config.embedding_provider != "gemini":
        raise VectorStoreError("Only Gemini embeddings are supported.")
    if not config.embedding_model:
        raise VectorStoreError("EMBEDDING_MODEL is missing.")

    try:
        persistence_directory = Path(config.chroma_persist_directory)
        persistence_directory.mkdir(parents=True, exist_ok=True)

        client = chromadb.PersistentClient(
            path=str(persistence_directory),
        )
        embedding_model = initialize_embedding_model(config)
        vector_store = Chroma(
            client=client,
            collection_name=config.chroma_collection_name,
            embedding_function=embedding_model,
        )

        record_count = vector_store._collection.count()
        dimension = None
        if validate_embedding_dimension:
            probe_vector = embedding_model.embed_query("HR policy")
            dimension = _embedding_dimension(probe_vector)

            if record_count > 0:
                existing = vector_store._collection.get(
                    limit=1,
                    include=["embeddings"],
                )
                embeddings = existing.get("embeddings")
                if embeddings is not None and len(embeddings) > 0:
                    collection_dimension = len(embeddings[0])
                    if collection_dimension != dimension:
                        raise VectorStoreError(
                            "Existing Chroma collection dimension is incompatible "
                            "with the configured Gemini embedding model."
                        )

        return vector_store, record_count, dimension
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError(
            "Local ChromaDB could not be initialized."
        ) from error


def get_collection_status(config: AppConfig) -> dict[str, Any]:
    vector_store, record_count, dimension = initialize_vector_store(config)
    return {
        "collection_name": config.chroma_collection_name,
        "persist_directory": str(config.chroma_persist_directory),
        "record_count": record_count,
        "embedding_dimensions": dimension,
        "is_empty": record_count == 0,
    }
