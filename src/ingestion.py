import hashlib
from dataclasses import dataclass
from pathlib import Path
from langchain_core.documents import Document

from src.config import AppConfig
from src.document_processor import (
    PDFProcessingError,
    load_hr_policy_pdf,
    split_documents,
)
from src.vector_store import VectorStoreError, initialize_vector_store


class IngestionError(RuntimeError):
    """Safe, user-facing ingestion error."""


@dataclass(frozen=True)
class IngestionResult:
    source_filename: str
    document_id: str
    pages: int
    chunks: int
    indexed_records: int
    before_count: int
    after_count: int
    replaced_records: int
    added_records: int
    errors: list[str]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_document_id(path: Path) -> tuple[str, str]:
    content_hash = _file_sha256(path)
    raw_id = path.name
    document_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()
    return document_id, content_hash


def _stable_chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    raw_id = f"{document_id}:{chunk_index}:{text}"
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()


def ingest_pdf(pdf_path: str | Path, config: AppConfig) -> IngestionResult:
    path = Path(pdf_path)
    if not path.is_absolute():
        path = Path.cwd() / path

    try:
        source = load_hr_policy_pdf(path)
        document_id, content_hash = _stable_document_id(path)
        chunks = split_documents(
            source.documents,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

        vector_store, before_count, _ = initialize_vector_store(config)

        existing_record = vector_store.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        existing_ids = existing_record.get("ids", [])
        existing_metadatas = existing_record.get("metadatas", [])

        indexed_chunks: list[Document] = []
        ids: list[str] = []
        for chunk_index, chunk in enumerate(chunks):
            chunk_id = _stable_chunk_id(
                document_id,
                chunk_index,
                chunk.page_content,
            )
            metadata = dict(chunk.metadata)
            metadata.update({
                "document_id": document_id,
                "document_sha256": content_hash,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
            })
            indexed_chunks.append(
                Document(
                    page_content=chunk.page_content,
                    metadata=metadata,
                )
            )
            ids.append(chunk_id)

        source_is_unchanged = (
            set(existing_ids) == set(ids)
            and len(existing_ids) == len(ids)
            and bool(existing_metadatas)
            and all(
                metadata.get("document_sha256") == content_hash
                for metadata in existing_metadatas
                if metadata
            )
        )

        if source_is_unchanged:
            after_count = vector_store._collection.count()
            return IngestionResult(
                source_filename=source.source_filename,
                document_id=document_id,
                pages=source.total_pages,
                chunks=len(chunks),
                indexed_records=after_count,
                before_count=before_count,
                after_count=after_count,
                replaced_records=0,
                added_records=0,
                errors=[],
            )

        added_records = 0
        if indexed_chunks:
            try:
                vector_store.add_documents(indexed_chunks, ids=ids)
                added_records = len(ids)
            except Exception as error:
                raise IngestionError(
                    "Gemini embedding or ChromaDB indexing failed."
                ) from error

        stale_ids = [record_id for record_id in existing_ids if record_id not in ids]
        replaced_records = len(existing_ids)
        if stale_ids:
            vector_store.delete(ids=stale_ids)

        after_count = vector_store._collection.count()
        if after_count < 0:
            raise IngestionError("ChromaDB returned an invalid record count.")

        return IngestionResult(
            source_filename=source.source_filename,
            document_id=document_id,
            pages=source.total_pages,
            chunks=len(chunks),
            indexed_records=after_count,
            before_count=before_count,
            after_count=after_count,
            replaced_records=replaced_records,
            added_records=added_records,
            errors=[],
        )
    except (PDFProcessingError, VectorStoreError, IngestionError) as error:
        raise
    except Exception as error:
        raise IngestionError("Document ingestion failed.") from error
