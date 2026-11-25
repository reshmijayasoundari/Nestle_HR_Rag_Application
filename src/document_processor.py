from dataclasses import dataclass, field
from pathlib import Path
import re

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError


class PDFProcessingError(RuntimeError):
    """Safe, user-facing PDF processing error."""


def preprocess_page_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = normalized.replace("\x0c", "")
    normalized = normalized.replace(" -\n", "-\n")
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = re.sub(r"\n[ \t]+", "\n", normalized)
    normalized = re.sub(r"^[ \t]+|[ \t]+$", "", normalized)
    return normalized.strip()


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    if chunk_size < 100:
        raise PDFProcessingError("Chunk size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise PDFProcessingError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    usable_documents = []
    for document in documents:
        cleaned_text = preprocess_page_text(document.page_content)
        if cleaned_text:
            usable_documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata=dict(document.metadata),
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        keep_separator=True,
    )
    chunks = splitter.split_documents(usable_documents)

    for chunk_index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = chunk_index

    return chunks


@dataclass(frozen=True)
class PDFProcessingResult:
    source_path: Path
    source_filename: str
    total_pages: int
    processed_pages: int
    empty_pages: list[int] = field(default_factory=list)
    failed_pages: list[int] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)


def _safe_pdf_path(pdf_path: str | Path) -> Path:
    path = Path(pdf_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise PDFProcessingError(f"PDF file not found: {path.name}")
    if not path.is_file():
        raise PDFProcessingError(f"PDF path is not a file: {path.name}")
    if path.suffix.lower() != ".pdf":
        raise PDFProcessingError("The selected source is not a PDF file.")
    return path


def _reader_page_count(path: Path) -> int:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise PDFProcessingError("The PDF is encrypted and cannot be extracted.")
        return len(reader.pages)
    except PDFProcessingError:
        raise
    except (PdfReadError, FileNotDecryptedError) as error:
        raise PDFProcessingError("The PDF is unreadable or invalid.") from error
    except (OSError, ValueError) as error:
        raise PDFProcessingError("The PDF could not be opened.") from error


def load_hr_policy_pdf(pdf_path: str | Path) -> PDFProcessingResult:
    path = _safe_pdf_path(pdf_path)
    total_pages = _reader_page_count(path)

    try:
        loader = PyPDFLoader(
            str(path),
            mode="page",
            extraction_mode="plain",
        )
        loaded_documents = list(loader.lazy_load())
    except (PdfReadError, FileNotDecryptedError) as error:
        raise PDFProcessingError("The PDF is unreadable or invalid.") from error
    except (OSError, ValueError) as error:
        raise PDFProcessingError("The PDF could not be opened.") from error
    except Exception as error:
        raise PDFProcessingError("PDF text extraction failed.") from error

    documents: list[Document] = []
    empty_pages: list[int] = []
    failed_pages: list[int] = []

    for index in range(total_pages):
        page_number = index + 1
        document = loaded_documents[index] if index < len(loaded_documents) else None

        if document is None:
            failed_pages.append(page_number)
            continue

        text = document.page_content or ""
        if not text.strip():
            empty_pages.append(page_number)

        normalized = Document(
            page_content=text,
            metadata={
                "source": path.name,
                "source_path": str(path),
                "page": page_number - 1,
                "page_number": page_number,
                "total_pages": total_pages,
            },
        )
        documents.append(normalized)

    processed_pages = sum(
        1
        for document in documents
        if document.page_content.strip()
    )

    return PDFProcessingResult(
        source_path=path,
        source_filename=path.name,
        total_pages=total_pages,
        processed_pages=processed_pages,
        empty_pages=empty_pages,
        failed_pages=failed_pages,
        documents=documents,
    )