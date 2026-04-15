import json
import logging
import os

from ..loaders import CsvLoader, DocxLoader, JsonLoader, PdfLoader, TxtLoader
from .chunker import chunk_document
from .embeddings import EmbeddingModel
from .generator import Generator
from .retriever import Retriever
from .vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self, data_dir='Data', index_dir='index'):
        self.data_dir = data_dir
        self.index_dir = index_dir
        os.makedirs(self.index_dir, exist_ok=True)

        self.loaders = {
            '.pdf': PdfLoader(),
            '.docx': DocxLoader(),
            '.csv': CsvLoader(),
            '.json': JsonLoader(),
            '.txt': TxtLoader(),
        }

        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore(dimension=self.embedding_model.model.get_sentence_embedding_dimension())
        self.generator = Generator()
        self.retriever = None
        self.chunks = []

    def index_documents(self):
        logger.info("Starting document indexing.")
        all_chunks = []
        manifest = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                file_path = os.path.join(root, file)
                ext = os.path.splitext(file)[1]
                if ext in self.loaders:
                    logger.info(f"Loading file: {file_path}")
                    loader = self.loaders[ext]
                    for doc in loader.load(file_path):
                        manifest.append(doc)
                        chunks = chunk_document(doc)
                        all_chunks.extend(chunks)
        
        logger.info(f"Generated {len(all_chunks)} chunks.")
        self.chunks = all_chunks
        embeddings = [self.embedding_model.get_embedding(chunk['text']) for chunk in self.chunks]
        logger.info("Generated embeddings.")
        self.vector_store.add(self.chunks, embeddings)
        self.vector_store.save(os.path.join(self.index_dir, 'faiss.index'), os.path.join(self.index_dir, 'chunks.json'))
        logger.info("Saved vector store and chunks.")
        with open(os.path.join(self.index_dir, 'manifest.json'), 'w') as f:
            json.dump(manifest, f, indent=4)
        logger.info("Saved manifest.")

        self.retriever = Retriever(self.vector_store, self.embedding_model, self.chunks)
        logger.info("Document indexing complete.")

    def load_index(self):
        self.vector_store.load(os.path.join(self.index_dir, 'faiss.index'), os.path.join(self.index_dir, 'chunks.json'))
        with open(os.path.join(self.index_dir, 'chunks.json'), 'r') as f:
            self.chunks = json.load(f)
        self.retriever = Retriever(self.vector_store, self.embedding_model, self.chunks)

    def query(self, query_text, k=5, use_hybrid=True):
        if not self.retriever:
            self.load_index()
        
        retrieved_chunks = self.retriever.retrieve(query_text, k, use_hybrid)
        
        context = "\n".join([chunk['text'] for chunk in retrieved_chunks])
        answer = self.generator.generate(query_text, context)
        
        sources = []
        for chunk in retrieved_chunks:
            sources.append({
                "doc_id": chunk['doc_id'],
                "path": chunk['source_path'],
                "page": chunk.get('page'),
                "snippet": chunk['text'],
                "score": 0.9 # Placeholder for now
            })

        return {
            "answer": answer,
            "sources": sources,
            "confidence": 0.85 # Placeholder for now
        }