"""Ranker: total-order sort, honeypot exclusion, top-N selection, and score renormalization.

Orders candidates by ``(-total_score, candidate_id)`` (deterministic),
excludes honeypots from the top N when enough non-honeypots exist, selects
the top N, and emits a non-increasing ``score`` column. Use
:func:`compose_total_score` / :func:`to_scored_candidate` to build the input.
Reasoning is a placeholder filled by the Reasoning_Generator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ranking.models import (
    Candidate,
    CandidateFlags,
    RankedCandidate,
    ScoreBreakdown,
)

#: Default size of the ranked shortlist.
DEFAULT_TOP_N: int = 100

#: Placeholder ``reasoning`` set by the ranker; replaced by the Reasoning_Generator.
PLACEHOLDER_REASONING: str = ""


@dataclass(frozen=True)
class ScoredCandidate:
    """A candidate's final composed score plus honeypot status, ready to rank."""

    candidate_id: str
    total_score: float
    is_honeypot: bool


def compose_total_score(breakdown: ScoreBreakdown, behavioral_bonus: float) -> float:
    """Compose the final total score: add the bonus only to non-disqualified candidates.

    Args:
        breakdown: The :class:`ScoreBreakdown` from ``Fit_Scorer.score(...)``.
        behavioral_bonus: The bounded availability bonus in ``[0, MAX_BEHAVIORAL_DELTA]``.

    Returns:
        ``final_score + behavioral_bonus`` for a clean candidate, else
        ``final_score`` unchanged.
    """
    if breakdown.disqualified:
        return breakdown.final_score
    return breakdown.final_score + behavioral_bonus


def to_scored_candidate(
    candidate: Candidate,
    breakdown: ScoreBreakdown,
    flags: CandidateFlags | None,
    behavioral_bonus: float = 0.0,
) -> ScoredCandidate:
    """Build a :class:`ScoredCandidate` from per-candidate pipeline outputs.

    Args:
        candidate: The candidate (only ``candidate_id`` is used here).
        breakdown: The candidate's :class:`ScoreBreakdown`.
        flags: The candidate's :class:`CandidateFlags`; ``None`` => not-a-honeypot.
        behavioral_bonus: The bounded availability bonus (default ``0.0``).

    Returns:
        A :class:`ScoredCandidate` ready to pass to :func:`rank_candidates`.
    """
    is_honeypot = bool(flags.is_honeypot) if flags is not None else False
    return ScoredCandidate(
        candidate_id=candidate.candidate_id,
        total_score=compose_total_score(breakdown, behavioral_bonus),
        is_honeypot=is_honeypot,
    )


def _sort_key(sc: ScoredCandidate) -> tuple[float, str]:
    """Total order ``(-total_score, candidate_id)``: score desc, id asc."""
    return (-sc.total_score, sc.candidate_id)


def rank_candidates(
    scored: Sequence[ScoredCandidate],
    top_n: int = DEFAULT_TOP_N,
) -> list[RankedCandidate]:
    """Rank candidates and return the top ``top_n`` as :class:`RankedCandidate`.

    Args:
        scored: The composed per-candidate scores plus honeypot status (order
            irrelevant).
        top_n: The maximum shortlist size (default 100); ``<= 0`` yields ``[]``.

    Returns:
        At most ``top_n`` :class:`RankedCandidate` objects with ``rank``
        ``1..len(result)`` and ``score`` non-increasing as ``rank`` increases.
        ``reasoning`` is the empty :data:`PLACEHOLDER_REASONING`.
    """
    if top_n <= 0:
        return []

    # Honeypot handling: non-honeypots first,
    # fully sorted; honeypots only appended after them and only when fewer than
    # top_n non-honeypots exist.
    non_honeypots = sorted(
        (sc for sc in scored if not sc.is_honeypot), key=_sort_key
    )
    if len(non_honeypots) >= top_n:
        selected = non_honeypots[:top_n]
    else:
        honeypots = sorted(
            (sc for sc in scored if sc.is_honeypot), key=_sort_key
        )
        selected = (non_honeypots + honeypots)[:top_n]

    # Renormalize to a non-increasing sequence via a
    # running-minimum clamp that only fires on floating-point inversions.
    ranked: list[RankedCandidate] = []
    prev_score: float | None = None
    for index, sc in enumerate(selected):
        score = sc.total_score
        if prev_score is not None and score > prev_score:
            score = prev_score
        prev_score = score
        ranked.append(
            RankedCandidate(
                candidate_id=sc.candidate_id,
                rank=index + 1,
                score=score,
                reasoning=PLACEHOLDER_REASONING,
            )
        )
    return ranked


__all__ = [
    "DEFAULT_TOP_N",
    "PLACEHOLDER_REASONING",
    "ScoredCandidate",
    "compose_total_score",
    "to_scored_candidate",
    "rank_candidates",
]
