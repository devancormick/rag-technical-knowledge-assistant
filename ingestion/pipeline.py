from pathlib import Path
from typing import List

from .parsers import DocumentParser, PDFParser, MarkdownParser
from .chunker import TextChunker, TextChunk


class IngestionPipeline:
    """Orchestrates document parsing and chunking."""

    def __init__(self):
        self.parsers: List[DocumentParser] = [
            PDFParser(),
            MarkdownParser(),
        ]
        self.chunker = TextChunker()

    def _get_parser(self, path: Path) -> DocumentParser | None:
        for parser in self.parsers:
            if parser.supports(path):
                return parser
        return None

    def process_file(self, path: Path) -> List[TextChunk]:
        """Process a single file: parse and chunk."""
        parser = self._get_parser(path)
        if not parser:
            raise ValueError(f"Unsupported file format: {path.suffix}")

        documents = parser.parse(path)
        return self.chunker.chunk_documents(documents)

    def process_directory(self, directory: Path) -> List[TextChunk]:
        """Process all supported files in a directory."""
        all_chunks = []
        for path in directory.rglob("*"):
            if path.is_file():
                try:
                    chunks = self.process_file(path)
                    all_chunks.extend(chunks)
                except ValueError:
                    pass
        return all_chunks
