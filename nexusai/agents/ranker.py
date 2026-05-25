from __future__ import annotations

from nexusai.core.models import Claim, RankedEvidence
from nexusai.core.scoring import evidence_score


class RankingAgent:
    async def rank(self, claims: list[Claim]) -> list[RankedEvidence]:
        ranked = [evidence_score(claim, claims) for claim in claims]
        return sorted(ranked, key=lambda item: item.score, reverse=True)
