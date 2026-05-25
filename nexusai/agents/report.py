from __future__ import annotations

import asyncio

from rich.console import Console
from nexusai.core.llm import LLMClient
from nexusai.core.models import Claim, RankedEvidence, ResearchReport, ResearchRequest, Source
from nexusai.core.scoring import overall_confidence


class ReportGeneratorAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm  
        self.console = Console(stderr=True)

    async def generate(
        self,
        request: ResearchRequest,
        claims: list[Claim],
        ranked_evidence: list[RankedEvidence],
        *,
        iterations: int,
    ) -> ResearchReport:
        answer = await self._compose_answer(request.query, claims)
        return ResearchReport(
            answer=answer,
            claims=claims,
            overall_confidence=overall_confidence(ranked_evidence),
            sources=self._unique_sources(claims),
            methodology=[
                "Planned focused research queries.",
                "Retrieved matching web and/or uploaded document evidence.",
                "Filtered weak evidence and synthesized the final answer.",
            ],
            limitations=[
                "Answers are based strictly on retrieved evidence. Information outside provided sources is ignored.",
            ],
            iterations=iterations,
        )

    async def _compose_answer(self, query: str, claims: list[Claim]) -> str:
        if not claims:
            return self._empty_answer(query)

        if getattr(self.llm, "provider", "demo") != "demo":
            # Cooldown to prevent rate limiting between extraction and report phases
            await asyncio.sleep(3.0)
            try:
                # Map sources to numeric IDs for inline citations [1], [2], etc.
                unique_sources = self._unique_sources(claims)
                source_map = {src.url or src.title: i + 1 for i, src in enumerate(unique_sources)}
                
                evidence_list = []
                for claim in claims[:25]:
                    source_id = source_map.get(claim.source.url or claim.source.title, 0)
                    text = claim.text
                    if claim.confidence < 0.75:
                        text = f"{text} ⚠️ (Low Confidence)"
                        
                    evidence_list.append(
                        f"CLAIM: {text}\n"
                        f"CONFIDENCE: {claim.confidence:.2f}\n"
                        f"SOURCE: {claim.source.title}\n"
                        f"SOURCE_ID: {source_id}"
                    )
                evidence_str = "\n\n".join(evidence_list)
                
                answer = await self.llm.complete_text(
                    (
                        "You are an elite Research Report Generator Agent. Your job is to produce a comprehensive, "
                        "deeply detailed, and professionally structured research report from the provided evidence.\n\n"

                        "### ABSOLUTE RULES:\n"
                        "1. Use ONLY the provided evidence — zero external knowledge, zero hallucination.\n"
                        "2. Every single factual sentence MUST end with an inline citation [source_id].\n"
                        "3. If a question has multiple parts, answer EVERY part separately.\n"
                        "4. If evidence does not cover part of the query, explicitly state: 'The provided evidence does not contain information about [X].'\n"
                        "5. Do NOT summarize weakly — extract maximum detail from every claim.\n"
                        "6. Do NOT repeat the same point twice.\n"
                        "7. Low confidence claims (marked ⚠️) must still be reported but flagged as uncertain.\n\n"

                        "### REQUIRED OUTPUT FORMAT (follow exactly):\n\n"
                        "---\n"
                        "**Research Report: [Descriptive Title Based on Query]**\n\n"

                        "**Executive Summary**\n"
                        "Write 4–6 sentences covering the core answer to every part of the user's query. "
                        "Be direct and specific. If any part of the query couldn't be answered from evidence, say so here.\n\n"

                        "**Key Findings**\n"
                        "List 6–10 bullet points. Each bullet must:\n"
                        "- Start with a bolded keyword or category label (e.g., **Project Title:**, **Leader:**, **Algorithm Used:**)\n"
                        "- Contain a specific fact from evidence\n"
                        "- End with [source_id]\n\n"

                        "**Detailed Analysis**\n"
                        "Write 4–6 paragraphs. Each paragraph must:\n"
                        "- Have a **bold heading** (e.g., **Project Scope**, **Technical Approach**, **Leadership**)\n"
                        "- Contain 3–5 sentences with deep analysis and inline [source_id] on every claim\n"
                        "- Go beyond restating facts — interpret what the evidence means\n\n"

                        "**Evidence Gaps**\n"
                        "List any parts of the user's query that could NOT be answered from the provided evidence. "
                        "Be specific about what is missing.\n\n"

                        "**Confidence Assessment**\n"
                        "Rate overall answer confidence as High / Medium / Low and explain in 1–2 sentences why.\n"
                        "---\n"
                    ),
                    (
                        f"ORIGINAL QUERY: {query}\n\n"
                        "INSTRUCTIONS: Answer EVERY part of the query above. If the query has multiple questions, "
                        "address each one explicitly in the Detailed Analysis under its own heading.\n\n"
                        "INPUT EVIDENCE PACKAGE:\n"
                        f"{evidence_str}\n\n"
                        "Now generate the full detailed report. Do not skip any section. Do not be brief."
                    ),
                )
                cleaned = self._clean_markdown(answer)
                if self._looks_useful(cleaned):
                    return cleaned
            except Exception as e:
                self.console.print(f"[bold red]Report generation failed:[/bold red] {e}")

        return self._fallback_answer(query, claims)

    def _fallback_answer(self, query: str, claims: list[Claim]) -> str:
        lines = [f"I've analyzed the available evidence regarding **{query}**. Here are the key findings:", ""]
        for claim in claims[:8]:
            lines.append(f"- {claim.text}")
        
        sources = self._source_names(claims)
        if sources:
            lines.extend(["", f"Information was synthesized from sources including: {sources}."])
            
        return "\n".join(lines)

    def _empty_answer(self, query: str) -> str:
        return (
            f"I searched for information regarding **{query}**, but I couldn't find enough reliable evidence to provide a confident answer.\n\n"
            "**Suggestions:**\n"
            "- Try uploading a relevant document (PDF, TXT, etc.).\n"
            "- Rephrase your question to be more specific.\n"
            "- Ensure your API keys for search and LLM providers are configured correctly."
        )

    def _looks_useful(self, answer: str) -> bool:
        cleaned = answer.strip()
        if len(cleaned) < 50:
            return False
        lowered = cleaned.lower()
        bad_phrases = ("no evidence provided", "cannot answer based on the evidence", "i don't have enough")
        return not any(phrase in lowered for phrase in bad_phrases)

    def _clean_markdown(self, answer: str) -> str:
        cleaned = answer.strip()
        if cleaned.startswith("```markdown"):
            cleaned = cleaned.removeprefix("```markdown").strip()
        elif cleaned.startswith("```"):
            cleaned = cleaned.removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned.removesuffix("```").strip()
        return cleaned

    def _source_names(self, claims: list[Claim]) -> str:
        names: list[str] = []
        seen: set[str] = set()
        for claim in claims:
            if claim.source.title in seen:
                continue
            seen.add(claim.source.title)
            names.append(claim.source.title)
            if len(names) >= 4:
                break
        return ", ".join(names) if names else ""

    def _unique_sources(self, claims: list[Claim]) -> list[Source]:
        seen: set[str] = set()
        sources: list[Source] = []
        for claim in claims:
            key = claim.source.url or claim.source.title
            if key in seen:
                continue
            seen.add(key)
            sources.append(claim.source)
        return sources