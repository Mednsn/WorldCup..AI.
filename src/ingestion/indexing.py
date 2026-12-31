from langchain_core.documents import Document
from langchain_chroma import Chroma


def index_documents(
    chunks: list[Document],
    vector_store: Chroma,
) -> int:

    if not chunks:
        raise ValueError("No chunks provided for indexing")

    document_ids = []

    for index, chunk in enumerate(chunks):
        page_number = chunk.metadata.get("page_number", "unknown")
        start_index = chunk.metadata.get("start_index", index)

        document_id = f"page_{page_number}_chunk_{start_index}"

        document_ids.append(document_id)

    vector_store.add_documents(
        documents=chunks,
        ids=document_ids,
    )

    return len(chunks)


# -----------test---------------

# from ingestion.document_loader import load_fifa_document; 
# from ingestion.preprocessing import preprocess_documents;
# from ingestion.chunking import chunk_documents; 
# from retrieval.vector_store import get_vector_store; 

# docs = load_fifa_document('data/raw/FWC26_regulations_EN.pdf'); 
# cleaned = preprocess_documents(docs); 
# chunks = chunk_documents(cleaned); 
# store = get_vector_store(); 
# total = index_documents(chunks, store); 

# print('Chunks indexed:', total); 
# print('Chunks stored:', len(store.get()['ids'])); 
# print('Collection:', store._collection.name)