# 🏥 MedQuest: Medical Document Question Answering System

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![Docker Support](https://img.shields.io/badge/Docker-Supported-blue.svg)](Dockerfile)

A production-ready **Retrieval-Augmented Generation (RAG)** system that leverages advanced NLP and machine learning to index, retrieve, and answer questions about medical documents in real-time. MedQuest combines semantic search with BM25 lexical search for hybrid retrieval capabilities, powered by a Streamlit web interface.

## 🌟 Key Features

- **📚 Multi-Format Document Support**: Process PDFs, DOCX, CSV, JSON, and TXT files seamlessly
- **🔍 Hybrid Search**: Combines semantic similarity (FAISS) with BM25 lexical search for optimal retrieval
- **⚡ Fast Embeddings**: Uses `all-MiniLM-L6-v2` (22M parameters) for efficient semantic representations
- **🤖 Intelligent Question Answering**: Leverages DistilBERT-based QA model for context-aware answers
- **💬 Interactive Chat Interface**: Clean Streamlit UI with chat history and source tracking
- **📊 Source Attribution**: View retrieved document snippets with confidence scores and metadata
- **🐳 Docker Ready**: Production-grade containerization for easy deployment
- **⚙️ Configurable**: Adjust search parameters, top-k retrieval, and search mode on-the-fly
- **📈 Scalable**: FAISS vector store supports large document collections

## 🏗️ Architecture

```
User Input (Streamlit UI)
    ↓
Query Embedding (Sentence-Transformers)
    ↓
├─→ Semantic Search (FAISS Vector DB)
├─→ Lexical Search (BM25)
    ↓
Hybrid Ranking & Retrieval
    ↓
Context Generation + RAG
    ↓
QA Model (DistilBERT)
    ↓
Answer with Sources
```

### Core Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Document Loaders** | Custom Python loaders | Load multi-format documents |
| **Text Chunking** | LangChain | Split documents into overlapping chunks |
| **Embeddings** | Sentence-Transformers | Generate semantic vector representations |
| **Vector Store** | FAISS | Efficient similarity search |
| **Lexical Search** | BM25Okapi | Traditional keyword-based ranking |
| **QA Model** | Hugging Face Transformers | Extract answers from context |
| **Frontend** | Streamlit | Interactive web interface |

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip or conda
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Nitintomar0/AlgoArena.git
cd AlgoArena
```

2. **Create and activate virtual environment**
```bash
# Using venv
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n medquest python=3.9
conda activate medquest
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Prepare your data**
```bash
# Place your documents in the Data/ directory
# Supported formats: PDF, DOCX, CSV, JSON, TXT

# Example structure:
# Data/
# ├── PDF/
# │   └── medical_papers.pdf
# ├── TXT/
# │   └── clinical_notes.txt
# ├── CSV/
# │   └── patient_data.csv
# └── JSON/
#     └── trial_logs.json
```

5. **Index your documents**
```bash
python run_indexing.py
# This will:
# - Load all documents from Data/
# - Generate embeddings
# - Create FAISS index
# - Save index artifacts (faiss.index, chunks.json, manifest.json)
```

6. **Launch the application**
```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`

## 📖 Detailed Usage

### Starting the Application

```bash
# Simple startup
streamlit run app.py

# With specific configuration
STREAMLIT_SERVER_PORT=8502 streamlit run app.py
```

### Re-indexing Documents

When you add new documents to the `Data/` directory:

**Via CLI:**
```bash
python run_indexing.py
```

**Via Web Interface:**
- Click the "Re-index Documents" button in the sidebar
- The system will reprocess all documents and refresh the index

### Configuration Options

**In the sidebar:**
- **Use Hybrid Search**: Toggle between hybrid/semantic-only search
- **Top K Documents**: Select how many documents to retrieve (1-10)
- **Re-index Documents**: Manually trigger re-indexing

**In code (`src/core/pipeline.py`):**
- `chunk_size=800`: Text chunk size (characters)
- `chunk_overlap=100`: Overlap between chunks (characters)
- `embedding_model`: Change from `all-MiniLM-L6-v2` to other sentence-transformers models

## 📁 Project Structure

```
AlgoArena/
├── app.py                          # Streamlit main application
├── run_indexing.py                 # Document indexing script
├── run_demo.sh                     # Demo startup script
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Docker configuration
├── README.md                       # This file
│
├── Data/                           # Document storage
│   ├── PDF/                        # PDF documents
│   ├── TXT/                        # Text files
│   ├── CSV/                        # CSV data
│   ├── JSON/                       # JSON files
│   ├── DOCX/                       # Word documents
│   └── documents/                  # Other documents
│
├── index/                          # Generated index artifacts
│   ├── faiss.index                 # FAISS vector index
│   ├── chunks.json                 # Chunk metadata
│   └── manifest.json               # Document manifest
│
├── src/                            # Source code
│   ├── __init__.py
│   ├── core/                       # Core RAG pipeline
│   │   ├── __init__.py
│   │   ├── pipeline.py             # Main RAG pipeline orchestrator
│   │   ├── chunker.py              # Document chunking logic
│   │   ├── embeddings.py           # Embedding model wrapper
│   │   ├── generator.py            # QA answer generation
│   │   ├── retriever.py            # Hybrid retrieval logic
│   │   └── vector_store.py         # FAISS wrapper
│   │
│   └── loaders/                    # Document loaders
│       ├── __init__.py
│       ├── base_loader.py          # Abstract base loader
│       ├── pdf_loader.py           # PDF loading
│       ├── docx_loader.py          # Word document loading
│       ├── csv_loader.py           # CSV file loading
│       ├── json_loader.py          # JSON file loading
│       └── txt_loader.py           # Text file loading
│
├── tests/                          # Unit tests (expandable)
├── notebooks/                      # Jupyter notebooks for analysis
└── slides/                         # Presentation materials
```

## 🔧 Core Modules

### Pipeline (`src/core/pipeline.py`)

Main orchestrator that coordinates the entire RAG workflow:

```python
from src.core.pipeline import RAGPipeline

# Initialize
pipeline = RAGPipeline(data_dir='Data', index_dir='index')

# Index documents
pipeline.index_documents()

# Query
result = pipeline.query(
    query_text="What is the treatment for disease X?",
    k=5,                    # Number of documents to retrieve
    use_hybrid=True         # Use hybrid search
)

# Result structure
{
    'answer': 'The treatment involves...',
    'sources': [
        {
            'path': 'Data/PDF/medical_paper.pdf',
            'score': 0.89,
            'snippet': 'Relevant text snippet...',
            'page': 3
        },
        # ... more sources
    ]
}
```

### Document Loaders (`src/loaders/`)

Extensible loader system:

```python
from src.loaders import PdfLoader, CsvLoader, TxtLoader

# PDF loading
pdf_loader = PdfLoader()
docs = pdf_loader.load('path/to/file.pdf')

# CSV loading
csv_loader = CsvLoader()
docs = csv_loader.load('path/to/data.csv')

# Text loading
txt_loader = TxtLoader()
docs = txt_loader.load('path/to/notes.txt')
```

### Embeddings (`src/core/embeddings.py`)

Semantic representation generation:

```python
from src.core.embeddings import EmbeddingModel

model = EmbeddingModel(model_name='all-MiniLM-L6-v2')
embedding = model.get_embedding("Sample text")
# Returns: numpy array of shape (384,)
```

### Vector Store (`src/core/vector_store.py`)

FAISS-powered semantic search:

```python
from src.core.vector_store import VectorStore

vs = VectorStore(dimension=384)
vs.add(chunks, embeddings)
vs.save('index/faiss.index', 'index/chunks.json')

results = vs.search(query_embedding, k=5)
```

### Retriever (`src/core/retriever.py`)

Hybrid retrieval combining semantic and lexical search:

- **Semantic Search**: FAISS vector similarity
- **Lexical Search**: BM25Okapi scoring
- **Hybrid Ranking**: Weighted combination (70% semantic, 30% lexical)

## 📊 Performance Notes

- **Embedding Model**: `all-MiniLM-L6-v2` (22M parameters)
  - Fast inference (~1ms per text)
  - 384-dimensional embeddings
  - Optimized for semantic search
  
- **QA Model**: `distilbert-base-cased-distilled-squad`
  - Efficient question answering
  - Good accuracy for medical domain (with context)
  - Fast inference

- **Indexing Speed**:
  - ~100-200 documents per minute (depends on document size)
  - Scale tested up to 100,000+ chunks

- **Query Latency**:
  - Retrieval: ~10-50ms
  - QA Generation: ~100-300ms
  - Total response time: ~200-400ms

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t medquest:latest .
```

### Run Container

```bash
# Basic run
docker run -p 8501:8501 medquest:latest

# With volume mount for data
docker run -p 8501:8501 \
  -v $(pwd)/Data:/app/Data \
  -v $(pwd)/index:/app/index \
  medquest:latest

# With environment variables
docker run -p 8501:8501 \
  -e STREAMLIT_SERVER_HEADLESS=true \
  medquest:latest
```

### Docker Compose (Optional)

Create `docker-compose.yml`:

```yaml
version: '3.8'
services:
  medquest:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./Data:/app/Data
      - ./index:/app/index
    environment:
      - STREAMLIT_SERVER_HEADLESS=true
      - STREAMLIT_SERVER_PORT=8501
```

Run with:
```bash
docker-compose up
```

## 📋 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | Latest | Web framework |
| pandas | Latest | Data manipulation |
| python-docx | Latest | DOCX reading |
| pypdf | Latest | PDF reading |
| sentence-transformers | Latest | Semantic embeddings |
| faiss-cpu | Latest | Vector similarity search |
| torch | Latest | Deep learning backend |
| transformers | Latest | Pre-trained models |
| langchain | Latest | LLM utilities |
| rank_bm25 | Latest | BM25 ranking |
| scikit-learn | Latest | ML utilities |
| numpy | Latest | Numerical computing |

## 🔍 Indexing Details

### Document Processing Pipeline

1. **Loading**: Documents loaded based on file extension
2. **Chunking**: Text split into overlapping chunks (800 chars, 100 char overlap)
3. **Metadata**: Each chunk tracks source, page, position
4. **Embedding**: Dense vector representation generated
5. **Storage**: Vectors stored in FAISS, metadata in JSON
6. **Manifest**: Document manifest created for tracking

### Supported File Formats

| Format | Extension | Loader | Notes |
|--------|-----------|--------|-------|
| PDF | .pdf | PdfLoader | Text extraction from all pages |
| Word | .docx | DocxLoader | Paragraph-based processing |
| CSV | .csv | CsvLoader | Row-level document creation |
| JSON | .json | JsonLoader | Field-level processing |
| Text | .txt | TxtLoader | Full file as single document |

## 🎯 Usage Examples

### Example 1: Medical Research Query

**User Query**: "What are the side effects of drug X?"

**Backend Process**:
1. Embed query
2. Search FAISS + BM25
3. Retrieve top 5 chunks
4. Build context from chunks
5. Generate answer using DistilBERT QA

**Output**:
```
Answer: The side effects of drug X include nausea, headache...
Sources:
1. clinical_trial_logs.json (confidence: 0.92)
2. medical_papers.pdf, page 15 (confidence: 0.88)
```

### Example 2: Clinical Note Query

**User Query**: "Patient symptoms and diagnosis from record P10321"

**Backend Process**:
1. Retrieve relevant clinical observation entries
2. Combine contextual information
3. Generate synthesized answer
4. Return source documents

### Example 3: Batch Indexing

```bash
# Add 500 PDFs to Data/PDF/
python run_indexing.py

# Monitor:
# - Processing files...
# - Generating embeddings...
# - Building index...
# - Indexing complete!
```

## 🐛 Troubleshooting

### Issue: "No index found" on startup

**Solution**:
```bash
python run_indexing.py  # Create initial index
streamlit run app.py    # Then start app
```

### Issue: Out of memory during indexing

**Solutions**:
1. Reduce `chunk_size` in `pipeline.py`
2. Process documents in batches
3. Use GPU support: Install `faiss-gpu`

### Issue: Slow query responses

**Solutions**:
1. Reduce `top_k` in sidebar (default 5)
2. Disable hybrid search (use semantic only)
3. Check system resources
4. Reduce embedding model size

### Issue: Low answer quality

**Solutions**:
1. Ensure documents are properly extracted
2. Verify context is relevant (check sources)
3. Add more similar training documents
4. Fine-tune models on domain data

## 🔐 Security Considerations

- **For Production**:
  - Implement user authentication
  - Add rate limiting
  - Sanitize user inputs
  - Use HTTPS/SSL
  - Implement access logging
  - Run in isolated containers

## 📈 Performance Optimization

### For Large-Scale Deployments

1. **Use GPU Support**:
```bash
pip install faiss-gpu
```

2. **Model Quantization**:
- Use smaller embedding models: `all-MiniLM-L6-v2` (current)
- Alternative: `all-MiniLM-L12-v2` (better quality)

3. **Distributed Indexing**:
- Process documents in parallel
- Shard FAISS index
- Use distributed embedding generation

4. **Caching**:
- Cache embeddings
- Cache frequently accessed documents
- Use Redis for session persistence

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
git clone https://github.com/Nitintomar0/AlgoArena.git
cd AlgoArena
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 📝 Future Enhancements

- [ ] Multi-language support
- [ ] Citation-aware answer generation
- [ ] Advanced caching mechanisms
- [ ] User authentication
- [ ] Session persistence
- [ ] Analytics dashboard
- [ ] Fine-tuned models for medical domain
- [ ] Streaming responses
- [ ] Database backend for production
- [ ] REST API wrapper
- [ ] Batch query processing
- [ ] Document versioning

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💼 Author

**Nitin Tomar
- GitHub: [@Nitintomar0](https://github.com/Nitintomar0)
- Email: tomarnitin291@gmail.com
