# RAG Technical Knowledge Assistant

A Retrieval-Augmented Generation (RAG) system for automating internal technical support. Query technical documentation (PDFs, Markdown, Confluence pages) and receive accurate, cited answers.

## Features

- **Data Ingestion**: Parse and chunk PDF, Markdown, and Confluence pages
- **Vector Store**: ChromaDB with sentence-transformers or OpenAI embeddings
- **RAG Chain**: Retrieve relevant context and generate answers via Ollama (local LLM)
- **SerpAPI Fallback**: Agentic behavior—when docs lack info, search the web
- **Streaming**: Stream answers via `/query/stream`
- **REST API**: FastAPI endpoints for upload, Confluence ingest, and query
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
| POST | /documents/ingest-confluence | Ingest Confluence page by URL |
| POST | /query | Query with question |
| POST | /query/stream | Stream answer (SSE) |
| GET | /documents | List indexed documents |
| DELETE | /documents/{id} | Remove document |

## Evaluation

```bash
python run_eval.py
```

## Docker

```bash
docker-compose up -d
```

Or build and run manually:
```bash
docker build -t rag-assistant .
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 rag-assistant
```

## Configuration

Copy `.env.example` to `.env` and adjust:

| Variable | Default | Description |
|----------|---------|-------------|
| OLLAMA_MODEL | llama3:8b | Ollama model name |
| OLLAMA_BASE_URL | http://localhost:11434 | Ollama API URL |
| EMBEDDING_PROVIDER | sentence_transformers | `sentence_transformers` or `openai` |
| EMBEDDING_MODEL | all-MiniLM-L6-v2 | Sentence transformer model |
| OPENAI_API_KEY | | For OpenAI embeddings |
| OPENAI_EMBEDDING_MODEL | text-embedding-3-small | OpenAI embedding model |
| CONFLUENCE_BASE_URL | | Confluence instance URL |
| CONFLUENCE_USERNAME | | Confluence username |
| CONFLUENCE_API_TOKEN | | Confluence API token |
| SERPAPI_API_KEY | | SerpAPI key for web fallback |
| SERPAPI_FALLBACK_ENABLED | false | Enable web search when docs lack info |
| CHUNK_SIZE | 1000 | Text chunk size |
| CHUNK_OVERLAP | 200 | Chunk overlap |
| TOP_K_CHUNKS | 5 | Retrieval count |
| SIMILARITY_THRESHOLD | 0.7 | Min similarity for results |

## License

Proprietary - Private. All rights reserved.
