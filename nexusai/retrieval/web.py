from __future__ import annotations
from typing import Protocol
import httpx
from nexusai.core.config import Settings
from nexusai.core.models import RetrievedDocument, Source
from nexusai.core.utils import stable_id

class WebSearchClient(Protocol):
    async def search(self, query: str, *, max_results: int = 5) -> list[RetrievedDocument]: ...

class TavilySearchClient:
    min_result_score = 0.12

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, *, max_results: int = 5) -> list[RetrievedDocument]:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": max_results,
                    "include_answer": False,
                    "include_raw_content": False,
                },
            )
            response.raise_for_status()
            payload = response.json()

        docs: list[RetrievedDocument] = []
        for item in payload.get("results", []):
            url = item.get("url")
            title = item.get("title") or url or "Tavily result"
            content = item.get("content") or item.get("raw_content") or ""
            score = float(item.get("score") or 0.5)
            if score < self.min_result_score or len(content.strip()) < 80:
                continue
            source = Source(
                title=title,
                url=url,
                provider="tavily",
                credibility=min(0.90, 0.55 + score * 0.35),
                metadata={"raw_score": score},
            )
            docs.append(
                RetrievedDocument(
                    id=stable_id(query, title, url or ""),
                    subquery=query,
                    title=title,
                    content=content,
                    source=source,
                    relevance=max(0.0, min(1.0, score)),
                )
            )
        return docs

def build_web_client(settings: Settings) -> WebSearchClient:
    return TavilySearchClient(settings.tavily_api_key)
