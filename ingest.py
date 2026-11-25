from pathlib import Path

from src.config import ConfigurationError, load_config
from src.ingestion import IngestionError, ingest_pdf


DEFAULT_PDF_PATH = Path("data/the_nestle_hr_policy_pdf_2012.pdf")


def main() -> int:
    try:
        config = load_config()
        result = ingest_pdf(DEFAULT_PDF_PATH, config)

        print("HR policy ingestion completed.")
        print({
            "source": result.source_filename,
            "pages": result.pages,
            "chunks": result.chunks,
            "indexed_records": result.indexed_records,
            "replaced_records": result.replaced_records,
            "added_records": result.added_records,
            "errors": result.errors,
        })
        return 0
    except (ConfigurationError, IngestionError) as error:
        print(f"Ingestion failed safely: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())