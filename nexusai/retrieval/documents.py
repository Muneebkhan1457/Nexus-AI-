from __future__ import annotations

from pathlib import Path
import re
from typing import Protocol

from nexusai.core.models import RetrievedDocument, Source
from nexusai.core.utils import keyword_overlap, normalize_space, stable_id


class DocumentSearchClient(Protocol):
    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        document_names: list[str] | None = None,
    ) -> list[RetrievedDocument]:
        ...


class LocalDocumentSearchClient:
    """Lightweight local document retriever with keyword-based ranking."""

    min_keyword_overlap = 0.015

    def __init__(self, documents_path: Path):
        self.documents_path = documents_path
        self._content_cache: dict[str, str] = {}

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        document_names: list[str] | None = None,
    ) -> list[RetrievedDocument]:
        if not self.documents_path.exists():
            return []

        candidates: list[RetrievedDocument] = []
        target_names = {Path(name).name.lower() for name in document_names or []}
        
        paths = self._candidate_paths(query, target_names)
        cleaned_query = clean_document_query(query)
        
        for path in paths:
            try:
                path_key = str(path)
                if path_key in self._content_cache:
                    text = self._content_cache[path_key]
                else:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    self._content_cache[path_key] = text
                
                chunks = chunk_text(text)
                for index, chunk in enumerate(chunks):
                    score = keyword_overlap(cleaned_query, chunk)
                    if target_names:
                        score = max(score, 0.20)
                    
                    if score < self.min_keyword_overlap:
                        continue
                        
                    source = Source(
                        title=path.name,
                        url=str(path),
                        provider="uploaded_documents",
                        credibility=0.90 if target_names else 0.85,
                        metadata={"path": str(path), "chunk": index + 1},
                    )
                    candidates.append(
                        RetrievedDocument(
                            id=stable_id(cleaned_query, str(path), str(index)),
                            subquery=query,
                            title=f"{path.name} chunk {index + 1}",
                            content=chunk,
                            source=source,
                            relevance=min(1.0, 0.50 + score),
                        )
                    )
            except Exception:
                continue
                
        return sorted(candidates, key=lambda item: item.relevance, reverse=True)[:max_results]

    def _candidate_paths(self, query: str, target_names: set[str]) -> list[Path]:
        paths = [
            path
            for path in self.documents_path.rglob("*")
            if path.suffix.lower() in {".txt", ".md", ".csv", ".json"}
            and path.is_file()
            and path.name != ".gitkeep"
        ]
        
        if not paths:
            return []
            
        if target_names:
            return [path for path in paths if path.name.lower() in target_names]

        scored: list[tuple[float, Path]] = []
        for path in paths:
            filename_score = keyword_overlap(query.lower(), path.stem.replace("_", " ").lower()) * 4
            
            try:
                path_key = str(path)
                if path_key in self._content_cache:
                    preview = self._content_cache[path_key][:4000]
                else:
                    # Don't cache here to keep memory low, just a quick read
                    preview = path.read_text(encoding="utf-8", errors="ignore")[:4000]
                
                content_score = keyword_overlap(query.lower(), preview.lower())
                total_score = filename_score + content_score
                scored.append((total_score, path))
            except Exception:
                continue

        scored.sort(key=lambda item: item[0], reverse=True)
        if scored and scored[0][0] > 0:
            best_score = scored[0][0]
            return [path for score, path in scored if score >= best_score * 0.40][:3]
            
        return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:2]


def build_document_client(documents_path: Path) -> DocumentSearchClient:
    return LocalDocumentSearchClient(documents_path)


def clean_document_query(query: str) -> str:
    """Removes conversational filler but keeps semantic content."""
    lowered = query.lower()
    removable = [
        "from the document", "from my document", "from this document",
        "in the document", "in my document", "in this document",
        "according to the document", "based on the document",
        "uploaded", "please", "explain", "tell me about", "what is"
    ]
    for phrase in removable:
        lowered = lowered.replace(phrase, " ")
    return normalize_space(lowered) or query


def chunk_text(text: str, *, max_chars: int = 500, overlap: int = 40) -> list[str]:
    clean = normalize_space(text)
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        if end < len(clean):
            boundary = clean.rfind(". ", start, end)
            if boundary > start + max_chars // 2:
                end = boundary + 1
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(0, end - overlap)
    return chunks
