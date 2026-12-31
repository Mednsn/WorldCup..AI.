
from langchain_core.documents import Document
from langchain_chroma import Chroma


class FIFARetriever:
 
    def __init__(
        self,
        vector_store: Chroma,
        top_k: int = 3,
        distance_threshold: float = 0.30,
    ):
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        if not 0 <= distance_threshold <= 2:
            raise ValueError(
                "Cosine distance threshold must be between 0 and 2."
            )

        self.vector_store = vector_store
        self.top_k = top_k
        self.distance_threshold = distance_threshold

    def retrieve(self, query: str) -> list[Document]:
       
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=self.top_k,
        )

        relevant_documents = []

        for document, distance in results:
            if distance <= self.distance_threshold:
                relevant_documents.append(document)

        return relevant_documents


# ----------test------------------


# from retrieval.vector_store import get_vector_store; 
# store = get_vector_store(); 
# retriever = FIFARetriever(store, top_k=3, distance_threshold=0.50); 
# query = 'What are the eligibility requirements for players?'; 
# results = retriever.retrieve(query); 
# print('Retrieved chunks:', len(results)); 
# [print('\nPage:', d.metadata.get('page_number'), '\nContent:', d.page_content[:300]) for d in results]
