from __future__ import annotations

from nexusai.core.models import Claim, RankedEvidence
from nexusai.core.utils import keyword_overlap


class SupervisorAgent:
    async def resolve(self, evidence: list[RankedEvidence], *, limit: int = 8) -> list[Claim]:
        selected: list[Claim] = []
        for item in evidence:
            if item.score < 0.45:
                continue
            if any(keyword_overlap(item.claim.text, existing.text) > 0.82 for existing in selected):
                continue
            selected.append(item.claim)
            if len(selected) >= limit:
                break
        return selected
