from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ----------------test-------------- 

# from ingestion.document_loader import load_fifa_document;
# from ingestion.preprocessing import preprocess_documents; 

# docs = load_fifa_document('data/raw/FWC26_regulations_EN.pdf');
# cleaned = preprocess_documents(docs);
# chunks = chunk_documents(cleaned);
# print('Total pages:', len(cleaned));
# print('Total chunks:', len(chunks));
# print('First chunk metadata:', chunks[0].metadata);
# print('First chunk length:', len(chunks[0].page_content));