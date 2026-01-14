from typing import List
from dataclasses import dataclass
import json

import ollama
from ollama import Client

import config
from vector_store.store import VectorStore, SearchResult


@dataclass
class RAGResponse:
    answer: str
    sources: List[dict]
    context_chunks: List[str]


RAG_PROMPT = """You are a technical support assistant. Answer the question based ONLY on the following context. Do not make up information. If the context does not contain the answer, say "I could not find this information in the provided documentation."

Context:
{context}

Question: {question}

Answer (cite sources when possible):"""


class RAGChain:
    """Retrieval-Augmented Generation chain using local LLM (Ollama)."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.client = Client(host=config.OLLAMA_BASE_URL)

    def _build_context(self, results: List[SearchResult]) -> str:
        """Assemble retrieved chunks into context string."""
        parts = []
        for i, r in enumerate(results, 1):
            source = r.metadata.get("source", "unknown")
            page = r.metadata.get("page", "")
            page_str = f" (page {page})" if page else ""
            parts.append(f"[Source {i}: {source}{page_str}]\n{r.content}")
        return "\n\n---\n\n".join(parts)

    def query(self, question: str, top_k: int = config.TOP_K_CHUNKS) -> RAGResponse:
        """Retrieve relevant context and generate answer."""
        results = self.vector_store.search(query=question, top_k=top_k)
        if not results:
            return RAGResponse(
                answer="I could not find any relevant documentation for your question.",
                sources=[],
                context_chunks=[],
            )

        context = self._build_context(results)
        prompt = RAG_PROMPT.format(context=context, question=question)

        response = self.client.generate(
            model=config.OLLAMA_MODEL,
            prompt=prompt,
            options={"temperature": 0.1, "num_predict": 1024},
        )
        answer = response["response"].strip()

        sources = [
            {"source": r.metadata.get("source"), "page": r.metadata.get("page")}
            for r in results
        ]
        context_chunks = [r.content for r in results]

        return RAGResponse(
            answer=answer,
            sources=sources,
            context_chunks=context_chunks,
        )
