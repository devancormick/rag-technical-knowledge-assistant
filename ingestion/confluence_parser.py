import os
import re
from typing import List, Optional
from urllib.parse import urlparse
from dataclasses import dataclass

import httpx

from .parsers import DocumentChunk


class ConfluenceParser:
    """Fetches and parses Confluence pages via REST API."""

    def __init__(
        self,
        base_url: str = None,
        username: str = None,
        api_token: str = None,
    ):
        self.base_url = (base_url or os.getenv("CONFLUENCE_BASE_URL", "")).rstrip("/")
        self.username = username or os.getenv("CONFLUENCE_USERNAME", "")
        self.api_token = api_token or os.getenv("CONFLUENCE_API_TOKEN", "")

    def _extract_page_id_from_url(self, url: str) -> str:
        """Extract Confluence page ID from URL."""
        match = re.search(r"/pages/(\d+)|pageId=(\d+)|/display/[^/]+/(\d+)", url)
        if match:
            return next(g for g in match.groups() if g)
        parsed = urlparse(url)
        path_parts = [p for p in parsed.path.split("/") if p and p.isdigit()]
        return path_parts[-1] if path_parts else ""

    def _fetch_page(self, page_id: str) -> dict:
        """Fetch a single Confluence page by ID."""
        url = f"{self.base_url}/rest/api/content/{page_id}"
        params = {"expand": "body.storage,title"}
        auth = (self.username, self.api_token) if self.username and self.api_token else None

        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, params=params, auth=auth)
            resp.raise_for_status()
            return resp.json()

    def _html_to_text(self, html: str) -> str:
        """Convert Confluence storage HTML to plain text."""
        import html
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"\s+", " ", text)
        return html.unescape(text).strip()

    def fetch_from_url(self, confluence_url: str) -> List[DocumentChunk]:
        """Fetch Confluence page from URL and return document chunks."""
        if not self.base_url:
            raise ValueError("CONFLUENCE_BASE_URL is required for Confluence ingestion")

        page_id = self._extract_page_id_from_url(confluence_url)
        if not page_id:
            raise ValueError(f"Could not extract page ID from URL: {confluence_url}")

        data = self._fetch_page(page_id)
        title = data.get("title", "Untitled")
        body = data.get("body", {}).get("storage", {}).get("value", "")
        text = self._html_to_text(body)

        if not text.strip():
            return []

        return [
            DocumentChunk(
                content=text,
                metadata={"source": title, "confluence_url": confluence_url, "page_id": page_id},
                source=confluence_url,
                page=None,
            )
        ]
