from __future__ import annotations
from collections import Counter
from nexusai.core.models import Claim, RankedEvidence
from nexusai.core.utils import clamp, freshness_score, keyword_overlap

def evidence_score(claim: Claim, all_claims: list[Claim]) -> RankedEvidence:
    agreement = _agreement_score(claim, all_claims)
    source_quality = claim.source.credibility
    recency = freshness_score(claim.source.published_at)
    document_bonus = 0.15 if claim.source.provider == "uploaded_documents" else 0.0
    contradiction_penalty = min(0.35, len(claim.contradictions) * 0.12)
    score = (
        claim.confidence * 0.30
        + source_quality * 0.20
        + agreement * 0.25
        + recency * 0.10
        + document_bonus
        - contradiction_penalty
    )
    rationale = (
        f"confidence={claim.confidence:.2f}, source={source_quality:.2f}, "
        f"agreement={agreement:.2f}, doc_bonus={document_bonus:.2f}"
    )
    return RankedEvidence(claim=claim, score=clamp(score), rationale=rationale)

def overall_confidence(evidence: list[RankedEvidence]) -> float:
    if not evidence:
        return 0.0
    top = sorted((item.score for item in evidence), reverse=True)[:8]
    return clamp(sum(top) / len(top))

def source_diversity(claims: list[Claim]) -> float:
    if not claims:
        return 0.0
    providers = Counter(claim.source.provider for claim in claims)
    return clamp(len(providers) / max(len(claims), 1))

def _agreement_score(claim: Claim, claims: list[Claim]) -> float:
    if len(claims) <= 1:
        return 0.5
    overlaps = [
        keyword_overlap(claim.text, other.text)
        for other in claims
        if other.text != claim.text and not other.contradictions
    ]
    if not overlaps:
        return 0.5
    return clamp(0.45 + max(overlaps) * 0.55)
