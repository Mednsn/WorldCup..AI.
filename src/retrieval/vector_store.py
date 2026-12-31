from pathlib import Path

from langchain_chroma import Chroma
from embeddings.embedding_model import FIFAEmbeddingModel


def get_vector_store(
    persist_directory: str = "storage/chroma_db",
    collection_name: str = "worldcup_regulations",
) -> Chroma:

    storage_path = Path(persist_directory)
    storage_path.mkdir(parents=True, exist_ok=True)

    embedding_model = FIFAEmbeddingModel()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=str(storage_path),
        collection_metadata={"hnsw:space": "cosine"},
    )

    return vector_store
