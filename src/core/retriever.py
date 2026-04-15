from .vector_store import VectorStore
from .embeddings import EmbeddingModel
from rank_bm25 import BM25Okapi

class Retriever:
    def __init__(self, vector_store: VectorStore, embedding_model: EmbeddingModel, chunks):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.chunks = chunks
        self.tokenized_chunks = [chunk['text'].split(" ") for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_chunks)

    def retrieve(self, query, k=5, use_hybrid=True):
        query_embedding = self.embedding_model.get_embedding(query)
        semantic_results = self.vector_store.search(query_embedding, k)

        if not use_hybrid:
            return semantic_results

        tokenized_query = query.split(" ")
        lexical_scores = self.bm25.get_scores(tokenized_query)
        
        # Combine scores (simple example)
        # In a real scenario, you'd want a more sophisticated combination strategy
        combined_results = []
        for i, chunk in enumerate(self.chunks):
            semantic_score = 0
            for res in semantic_results:
                if res['chunk_id'] == chunk['chunk_id']:
                    semantic_score = 1 # Presence in top-k semantic results
                    break
            
            combined_score = 0.7 * semantic_score + 0.3 * lexical_scores[i]
            combined_results.append((chunk, combined_score))

        combined_results.sort(key=lambda x: x[1], reverse=True)
        return [item[0] for item in combined_results[:k]]