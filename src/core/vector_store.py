import faiss
import numpy as np

class VectorStore:
    def __init__(self, dimension):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.chunks = []

    def add(self, chunks, embeddings):
        self.index.add(np.array(embeddings))
        self.chunks.extend(chunks)

    def search(self, query_embedding, k=5):
        distances, indices = self.index.search(np.array([query_embedding]), k)
        return [self.chunks[i] for i in indices[0]]

    def save(self, index_path, chunks_path):
        faiss.write_index(self.index, index_path)
        with open(chunks_path, 'w') as f:
            import json
            json.dump(self.chunks, f)

    def load(self, index_path, chunks_path):
        self.index = faiss.read_index(index_path)
        with open(chunks_path, 'r') as f:
            import json
            self.chunks = json.load(f)