from src.core.pipeline import RAGPipeline

if __name__ == "__main__":
    pipeline = RAGPipeline()
    pipeline.index_documents()