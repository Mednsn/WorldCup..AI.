import re

from langchain_core.documents import Document


def clean_text(text: str) -> str:

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the beginning and end of each line
    lines = [line.strip() for line in text.split("\n")]

    text = "\n".join(lines)

    # Replace three or more consecutive newlines with two
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def preprocess_documents(
    documents: list[Document],
) -> list[Document]:

    cleaned_documents = []

    for document in documents:
        cleaned_content = clean_text(document.page_content)

        if not cleaned_content:
            continue

        cleaned_document = Document(
            page_content=cleaned_content,
            metadata=document.metadata.copy(),
        )

        cleaned_documents.append(cleaned_document)

    return cleaned_documents


# ----------------test-------------- 
#
# from ingestion.document_loader import load_fifa_document;
# from ingestion.preprocessing import preprocess_documents;
# docs = load_fifa_document('data/raw/FWC26_regulations_EN.pdf');
# cleaned = preprocess_documents(docs);
# print('Original pages:', len(docs));
# print('Cleaned pages:', len(cleaned)); 
# print('Metadata:', cleaned[0].metadata);
# print('Cleaned text:', cleaned[0].page_content[:500])