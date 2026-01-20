# RAG Technical Knowledge Assistant

A Retrieval-Augmented Generation (RAG) system for automating internal technical support. Query technical documentation (PDFs, Markdown) and receive accurate, cited answers.

## Features

- **Data Ingestion**: Parse and chunk PDF and Markdown documents
- **Vector Store**: ChromaDB with sentence-transformers embeddings
- **RAG Chain**: Retrieve relevant context and generate answers via Ollama (local LLM)
- **REST API**: FastAPI endpoints for upload and query
- **Evaluation**: Basic evaluation loop for answer quality

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running with a model (e.g., `ollama pull llama2`)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Start Ollama (if not running):
   ```bash
   ollama serve
   ollama pull llama2
   ```

2. Run the API:
   ```bash
   python run.py
   ```

3. Upload documents:
   ```bash
   curl -X POST "http://localhost:8000/documents/upload" \
     -F "file=@docs/technical-guide.pdf"
   ```

4. Query:
   ```bash
   curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "How do I configure the API?", "top_k": 5}'
   ```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Health check |
| GET | /ready | Readiness check |
| POST | /documents/upload | Upload PDF or Markdown |
| POST | /query | Query with question |
| GET | /documents | List indexed documents |
| DELETE | /documents/{id} | Remove document |

## Evaluation

```bash
python run_eval.py
```

## Docker

```bash
docker build -t rag-assistant .
docker run -p 8000:8000 --add-host=host.docker.internal:host-gateway rag-assistant
```

Note: For Ollama inside Docker, run Ollama as a separate container and set `OLLAMA_BASE_URL` to its address.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| OLLAMA_MODEL | llama2 | Ollama model name |
| OLLAMA_BASE_URL | http://localhost:11434 | Ollama API URL |
| EMBEDDING_MODEL | all-MiniLM-L6-v2 | Sentence transformer model |

## License

Proprietary - Private. All rights reserved.
