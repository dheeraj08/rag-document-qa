# Document Q&A RAG Application

A fully local Retrieval-Augmented Generation (RAG) system that answers natural language questions from PDF documents — with zero external API dependencies.

## Tech Stack
- **FastAPI** — REST API framework
- **LangChain** — RAG pipeline orchestration
- **ChromaDB** — Local vector store
- **Ollama** — Local LLM inference (llama3.2 + nomic-embed-text)

## Architecture
```
PDF Documents → Chunking → Embedding → ChromaDB
                                            ↓
User Question → Embedding → Similarity Search → Retrieved Chunks → LLM → Answer
```

## Setup & Installation

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/rag-document-qa.git
cd rag-document-qa
```

### 2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Pull Ollama models
```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 4. Start Ollama
```bash
ollama serve
```

## Usage

### Start the API server
```bash
uvicorn main:app --reload
```

### Ingest PDF documents
Drop PDF files into the `docs/` folder, then:
```bash
curl -X POST http://127.0.0.1:8000/ingest
```

### Query your documents
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Your question here?"}'
```

### Health check
```bash
curl http://127.0.0.1:8000/health
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/ingest` | Load and embed PDFs from docs/ folder |
| POST | `/query` | Ask a natural language question |
| GET | `/health` | Check API status |

## Key Design Decisions
- **Chunk size of 500 with 50 token overlap** — balances context preservation with retrieval precision
- **Top-3 chunk retrieval (k=3)** — retrieves most relevant context without overwhelming the LLM
- **nomic-embed-text** — lightweight embedding model optimised for semantic similarity
- **llama3.2 (3B)** — fast, efficient local LLM suitable for Q&A tasks

## Limitations & Future Improvements
- [ ] Add support for multiple file formats (DOCX, TXT, HTML)
- [ ] Implement streaming responses for faster perceived latency
- [ ] Add re-ranking layer for improved retrieval accuracy
- [ ] Dockerize for portable deployment
- [ ] Add conversation memory for multi-turn Q&A