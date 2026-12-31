from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings


class FIFAEmbeddingModel(Embeddings):

    def __init__( self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
      
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return embedding.tolist()

# ----------------test-------------- 

model = FIFAEmbeddingModel(); 

text = 'What are the eligibility requirements for players?';

vector = model.embed_query(text); 

print('Embedding dimension:', len(vector));
print('First 10 values:', vector[:10]); 
print('Maximum sequence length:', model.model.max_seq_length);
print('Model loaded successfully!')
