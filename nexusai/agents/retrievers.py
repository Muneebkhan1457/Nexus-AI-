from __future__ import annotations

import asyncio

from nexusai.core.models import RetrievedDocument
from nexusai.retrieval.documents import DocumentSearchClient
from nexusai.retrieval.web import WebSearchClient


class ParallelRetrievalAgents:
    def __init__(self, web: WebSearchClient, documents: DocumentSearchClient):
        self.web = web
        self.documents = documents

    async def retrieve(
        self,
        subqueries: list[str],
        *,
        include_web: bool = True,
        include_documents: bool = True,
        document_names: list[str] | None = None,
    ) -> list[RetrievedDocument]:
        tasks = []
        for subquery in subqueries:
            if include_web:
                tasks.append(self.web.search(subquery, max_results=3))
            if include_documents:
                tasks.append(
                    self.documents.search(
                        subquery,
                        max_results=6 if document_names else 3,
                        document_names=document_names,
                    )
                )
        if not tasks:
            return []
        batches = await asyncio.gather(*tasks)
        documents = [document for batch in batches for document in batch]
        return sorted(documents, key=lambda item: item.relevance, reverse=True)
