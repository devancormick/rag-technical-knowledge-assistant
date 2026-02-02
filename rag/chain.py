import json
import logging
from typing import List, Optional, Iterator
from dataclasses import dataclass

from ollama import Client

import config
from vector_store.store import VectorStore, SearchResult

logger = logging.getLogger(__name__)

RAG_PROMPT = """You are a technical support assistant. Answer the question based ONLY on the following context. Do not make up information. If the context does not contain the answer, say "I could not find this information in the provided documentation." Be concise and cite sources when possible.

Context:
{context}

Question: {question}

Answer:"""


@dataclass
class RAGResponse:
    answer: str
    sources: List[dict]
    context_chunks: List[str]


def _serpapi_search(query: str) -> Optional[str]:
    if not config.SERPAPI_FALLBACK_ENABLED or not config.SERPAPI_API_KEY:
        return None
    try:
        from serpapi import GoogleSearch
        search = GoogleSearch({"q": query, "api_key": config.SERPAPI_API_KEY})
        results = search.get_dict()
        organic = results.get("organic_results", [])[:3]
        snippets = [r.get("snippet", "") for r in organic if r.get("snippet")]
        return "\n".join(snippets) if snippets else None
    except Exception as e:
        logger.warning("SerpAPI fallback failed: %s", e)
        return None


class RAGChain:
    """Retrieval-Augmented Generation chain using local LLM (Ollama)."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.client = Client(host=config.OLLAMA_BASE_URL)

    def _build_context(self, results: List[SearchResult]) -> str:
        parts = []
        for i, r in enumerate(results, 1):
            source = r.metadata.get("source", "unknown")
            page = r.metadata.get("page", "")
            page_str = f" (page {page})" if page else ""
            parts.append(f"[Source {i}: {source}{page_str}]\n{r.content}")
        return "\n\n---\n\n".join(parts)

    def query(
        self,
        question: str,
        top_k: int = config.TOP_K_CHUNKS,
        use_serpapi_fallback: bool = True,
    ) -> RAGResponse:
        results = self.vector_store.search(query=question, top_k=top_k)
        context = self._build_context(results) if results else ""
        used_web_fallback = False

        if not results and use_serpapi_fallback:
            web_context = _serpapi_search(question)
            if web_context:
                context = f"[Web Search Results]\n{web_context}"
                used_web_fallback = True

        if not context:
            return RAGResponse(
                answer="I could not find any relevant documentation for your question.",
                sources=[],
                context_chunks=[],
            )

        prompt = RAG_PROMPT.format(context=context, question=question)
        try:
            response = self.client.generate(
                model=config.OLLAMA_MODEL,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": 1024},
            )
            answer = response["response"].strip()
        except Exception as e:
            logger.error("LLM generation failed: %s", e)
            answer = "Sorry, I encountered an error generating the response. Please ensure Ollama is running."

        sources = (
            [{"source": r.metadata.get("source"), "page": r.metadata.get("page")} for r in results]
            if not used_web_fallback
            else [{"source": "Web Search", "page": None}]
        )
        context_chunks = [r.content for r in results] if results else []

        return RAGResponse(
            answer=answer,
            sources=list(sources),
            context_chunks=context_chunks,
        )

    def query_stream(
        self,
        question: str,
        top_k: int = config.TOP_K_CHUNKS,
    ) -> Iterator[str]:
        results = self.vector_store.search(query=question, top_k=top_k)
        context = self._build_context(results) if results else ""

        if not context:
            yield "I could not find any relevant documentation for your question."
            return

        prompt = RAG_PROMPT.format(context=context, question=question)
        try:
            stream = self.client.generate(
                model=config.OLLAMA_MODEL,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": 1024},
                stream=True,
            )
            for chunk in stream:
                if "response" in chunk:
                    yield chunk["response"]
        except Exception as e:
            logger.error("LLM stream failed: %s", e)
            yield "Sorry, I encountered an error generating the response."
