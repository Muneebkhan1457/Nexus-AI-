from __future__ import annotations

import asyncio
import traceback

from rich.console import Console
from nexusai.core.llm import LLMClient
from nexusai.core.models import Claim, RetrievedDocument
from nexusai.core.utils import clamp, normalize_space, split_sentences


NOISY_CLAIM_PHRASES = (
    "[...]",
    "###",
    "our feed",
    "whether you're following",
    "never miss",
    "click here",
    "subscribe",
    "latest stories",
    "comprehensive coverage",
    "this article",
    "menu ##",
    "email print",
    "espncricinfo staff",
    "supported by rothesay",
)


class EvidenceExtractionAgent:
    def __init__(self, llm: LLMClient, max_concurrency: int = 1):
        self.llm = llm
        self.console = Console(stderr=True)
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def extract(self, documents: list[RetrievedDocument]) -> list[Claim]:
        results = []
        for doc in documents:
            claims = await self._safe_extract(doc)
            results.append(claims)
        return [claim for batch in results for claim in batch]

    async def _safe_extract(self, document: RetrievedDocument) -> list[Claim]:
        if getattr(self.llm, "provider", "demo") != "demo":
            try:
                live_claims = await self._extract_with_llm(document)
                # Ultimate-safe delay for extremely limited free tiers
                await asyncio.sleep(5.0)
                if live_claims:
                    return live_claims
            except Exception as e:
                self.console.print(f"[bold red]LLM Extraction failed for {document.title[:30]}:[/bold red] {e}")

        # Fallback to sentence splitting if LLM fails or is in demo mode
        sentences = split_sentences(document.content)
        if not sentences and document.content:
            sentences = [document.content]
        
        extracted = []
        for sentence in sentences[:2]:
            if not is_useful_claim(sentence, is_document=True):
                continue
            confidence = clamp(
                document.relevance * 0.45 + document.source.credibility * 0.45 + 0.08
            )
            extracted.append(
                Claim(
                    text=sentence,
                    source=document.source,
                    confidence=confidence,
                    tags=[document.subquery],
                )
            )
        return extracted

    async def _extract_with_llm(self, document: RetrievedDocument) -> list[Claim]:
        is_doc = document.source.provider == "uploaded_documents"
        try:
            if is_doc:
                instruction = (
                    "Extract up to 5 key points, definitions, or facts from this document chunk. "
                    "Focus on technical details. "
                    "Return JSON with key 'claims' as an array of objects: "
                    "{ \"claims\": [ { \"text\": \"...\", \"confidence\": 0.9, \"tags\": [\"...\"] } ] }"
                )
            else:
                instruction = (
                    "Extract up to 3 concise factual claims. "
                    "Return JSON with key 'claims' as an array of objects: "
                    "{ \"claims\": [ { \"text\": \"...\", \"confidence\": 0.9, \"tags\": [\"...\"] } ] }"
                )
            
            payload = await self.llm.complete_json(
                "You are an evidence extraction assistant. You always return JSON in the exact format requested.",
                (
                    f"{instruction}\n\n"
                    f"Subquery: {document.subquery}\n"
                    f"Text:\n{document.content[:5000]}"
                ),
            )
            
            # Handle both direct list and nested dict formats
            if isinstance(payload, list):
                raw_claims = payload
            else:
                raw_claims = payload.get("claims", [])
                
            extracted: list[Claim] = []
            if not isinstance(raw_claims, list):
                return []
                
            limit = 5 if is_doc else 3
            for item in raw_claims[:limit]:
                if not isinstance(item, dict) or not item.get("text"):
                    continue
                text = normalize_space(str(item["text"]))
                if not is_useful_claim(text, is_document=is_doc):
                    continue
                base_confidence = float(item.get("confidence", 0.65))
                confidence = clamp(
                    base_confidence * 0.50
                    + document.relevance * 0.25
                    + document.source.credibility * 0.25
                )
                tags = item.get("tags", [])
                extracted.append(
                    Claim(
                        text=text,
                        source=document.source,
                        confidence=confidence,
                        tags=[str(tag) for tag in tags] if isinstance(tags, list) else [document.subquery],
                    )
                )
            return extracted
        except Exception as e:
            # Propagate up to _safe_extract for fallback
            raise e


def is_useful_claim(text: str, is_document: bool = False) -> bool:
    clean = normalize_space(text)
    lowered = clean.lower()
    
    # Relax length requirements for documents
    min_len = 25 if is_document else 45
    if len(clean) < min_len:
        return False
        
    if len(clean) > 500:
        return False
    if any(phrase in lowered for phrase in NOISY_CLAIM_PHRASES):
        return False
    if " # " in clean and not is_document:
        return False
    if lowered.startswith(("#", ">", "latest ", "newsnow ")) and not is_document:
        return False
    # If it's too numeric, it's usually junk code or page numbers
    if sum(char.isdigit() for char in clean) > max(15, len(clean) * 0.15):
        return False
    return True
