from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import config
from ingestion.chunker import TextChunk


@dataclass
class SearchResult:
    content: str
    metadata: dict
    distance: float


class VectorStore:
    """Vector store for document embeddings using ChromaDB."""

    COLLECTION_NAME = "technical_docs"

    def __init__(self, persist_directory: Optional[Path] = None):
        self.persist_dir = persist_directory or config.CHROMA_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.embedding_model.encode(texts)
        return embeddings.tolist()

    def add_chunks(
        self,
        chunks: List[TextChunk],
        document_id: Optional[str] = None,
    ) -> int:
        """Index chunks into the vector store."""
        if not chunks:
            return 0

        contents = [c.content for c in chunks]
        metadatas = [
            {**c.metadata, "document_id": document_id or "unknown"}
            for c in chunks
        ]
        embeddings = self._embed(contents)
        ids = [f"chunk_{i}_{hash(c.content) % 10**8}" for i, c in enumerate(chunks)]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K_CHUNKS,
        filter_metadata: Optional[dict] = None,
    ) -> List[SearchResult]:
        """Search for similar chunks by query."""
        query_embedding = self._embed([query])[0]
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if filter_metadata:
            kwargs["where"] = filter_metadata

        results = self.collection.query(**kwargs)

        search_results = []
        if results["documents"] and results["documents"][0]:
            for i, (doc, meta, dist) in enumerate(
                zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0] if results.get("distances") else [0] * len(results["documents"][0]),
                )
            ):
                search_results.append(
                    SearchResult(
                        content=doc,
                        metadata=meta,
                        distance=dist,
                    )
                )
        return search_results

    def delete_by_document_id(self, document_id: str) -> None:
        """Remove all chunks belonging to a document."""
        results = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        if results["ids"]:
            self.collection.delete(ids=results["ids"])

    def list_documents(self) -> List[str]:
        """List unique document IDs in the store."""
        results = self.collection.get(include=["metadatas"])
        doc_ids = set()
        for meta in results.get("metadatas", []):
            if meta and "document_id" in meta:
                doc_ids.add(meta["document_id"])
        return sorted(doc_ids)
