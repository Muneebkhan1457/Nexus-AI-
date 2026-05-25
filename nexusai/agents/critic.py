from __future__ import annotations

from nexusai.core.llm import LLMClient
from nexusai.core.models import Claim, Critique, ResearchRequest
from nexusai.core.scoring import source_diversity


class CriticAgent:
    def __init__(self, llm: LLMClient, min_confidence: float):
        self.llm = llm
        self.min_confidence = min_confidence

    async def critique(self, request: ResearchRequest, claims: list[Claim]) -> Critique:
        issues: list[str] = []
        avg_confidence = sum(claim.confidence for claim in claims) / len(claims) if claims else 0.0
        diversity = source_diversity(claims)
        
        if not claims:
            issues.append("No evidence was retrieved.")
        if avg_confidence < self.min_confidence:
            issues.append("Average claim confidence is below threshold.")
        if diversity < 0.20 and len(claims) > 3:
            issues.append("Evidence comes from very limited source variety.")

        refinement_queries = []
        
        # Determine refinement strategy if issues exist
        if issues:
            refinement_queries = [
                f"{request.query} deep technical details and specific evidence",
                f"{request.query} counterarguments, limitations, and alternative perspectives",
            ]

        if getattr(self.llm, "provider", "demo") != "demo" and claims:
            try:
                payload = await self.llm.complete_json(
                    (
                        "You are a Senior Verification Critic. Analyze if the provided evidence "
                        "is sufficient to answer the user query with 100% accuracy and depth. "
                        "Identify gaps and provide specific queries to fill those gaps. "
                        "Return only valid JSON."
                    ),
                    (
                        "Review whether these evidence claims are sufficient to answer the query. "
                        "Return JSON with 'is_sufficient' boolean, 'issues' array, and 'refinement_queries' "
                        "array.\n\n"
                        f"USER QUERY: {request.query}\n"
                        f"CLAIMS TO REVIEW:\n"
                        + "\n".join(f"- {claim.text}" for claim in claims[:15])
                    ),
                )
                
                if isinstance(payload, dict):
                    if isinstance(payload.get("issues"), list):
                        issues = [str(issue) for issue in payload["issues"]]
                    
                    if isinstance(payload.get("refinement_queries"), list):
                        refinement_queries = [
                            str(item) for item in payload["refinement_queries"] if str(item).strip()
                        ][:3]
                    
                    llm_sufficient = bool(payload.get("is_sufficient", not issues))
                else:
                    llm_sufficient = not issues
                if not llm_sufficient and not refinement_queries:
                    refinement_queries = [f"{request.query} detailed verified sources"]
            except Exception:
                pass

        return Critique(
            is_sufficient=not issues,
            confidence=max(0.0, min(1.0, avg_confidence * 0.80 + diversity * 0.20)),
            issues=issues,
            refinement_queries=refinement_queries,
        )
