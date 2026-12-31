from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_fifa_document(
    pdf_path: str | Path,
    start_page: int = 8,
    end_page: int = 72,
) -> list[Document]:
   
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file is not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError(
            f"The provided path is not a file: {pdf_path}"
        )

    if start_page < 1 or end_page < start_page:
        raise ValueError("Invalid page range.")

    loader = PyPDFLoader(str(pdf_path))
    all_pages = loader.load()

    selected_pages = []

    for document in all_pages:

        page_index = document.metadata.get("page")

        if page_index is None:
            continue

        page_number = page_index + 1

        if start_page <= page_number <= end_page:
            document.metadata["page_number"] = page_number
            selected_pages.append(document)

    if not selected_pages:
        raise ValueError(
            f"No pages found between {start_page} and {end_page}."
        )

    return selected_pages

# ----------------test-------------- 
