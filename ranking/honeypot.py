"""Honeypot_Detector: flag internally impossible profiles (Honeypots) and keyword-stuffers before scoring.

Performs three deterministic, data-only checks (tenure impossibility, skill-duration
impossibility, and uncorroborated must-have skills), each guarded so a candidate
is never flagged on missing data. The reference present date is
passed in, keeping the run reproducible.
"""

from __future__ import annotations

import re
from datetime import date
from functools import lru_cache

from ranking.config import CONFIG, RankingConfig
from ranking.models import (
    Candidate,
    Capability,
    CandidateFlags,
    RequirementModel,
)

#: Tolerance, in months, before an internal inconsistency is treated as
#: impossible.
MONTH_TOLERANCE: int = 1

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=200_000)
def _text_view(text: str) -> tuple[str, frozenset[str]]:
    """Cache a text's normalized (lowercased) form and its token set (pure, deterministic)."""
    norm = text.lower()
    return norm, frozenset(_TOKEN_RE.findall(norm))


@lru_cache(maxsize=4096)
def _keyword_view(keyword: str) -> tuple[str, bool]:
    """Cache a keyword's normalized form and whether it is a single token."""
    kw = keyword.lower().strip()
    return kw, (bool(kw) and kw.isalnum())


def _months_between(start: date, end: date) -> int:
    """Whole months elapsed from ``start`` to ``end`` (clamped at 0)."""
    if end <= start:
        return 0
    return (end.year - start.year) * 12 + (end.month - start.month)


def _matches(text: str, keyword: str) -> bool:
    """Whether ``keyword`` is present in ``text`` (case-insensitive).

    Multi-word/punctuated keywords match as substrings; single alphanumeric
    tokens match on a token boundary.
    """
    if not text:
        return False
    kw, is_token = _keyword_view(keyword)
    if not kw:
        return False
    norm, toks = _text_view(text)
    if is_token:
        return kw in toks
    return kw in norm


class Honeypot_Detector:
    """Flags impossible profiles (Honeypots) and Keyword_Stuffers before scoring."""

    def __init__(self, config: RankingConfig = CONFIG) -> None:
        self._config = config

    def _tenure_reasons(
        self,
        candidate: Candidate,
        reference_present_date: date | None,
    ) -> list[str]:
        """Honeypot reasons for career tenures that exceed elapsed time (skipped if no reference date)."""
        if reference_present_date is None:
            return []
        reasons: list[str] = []
        for entry in candidate.career_history:
            start = getattr(entry, "start_date", None)
            duration = getattr(entry, "duration_months", None)
            if start is None or duration is None:
                continue
            elapsed = _months_between(start, reference_present_date)
            if duration - elapsed > MONTH_TOLERANCE:
                reasons.append(
                    f"career entry at '{entry.company}' claims {duration} months "
                    f"tenure but only {elapsed} months elapsed since {start.isoformat()}"
                )
        return reasons

    def _skill_duration_reasons(self, candidate: Candidate) -> list[str]:
        """Honeypot reasons for skill durations that exceed total experience (guarded against missing data)."""
        yoe = getattr(candidate.profile, "years_of_experience", None)
        if yoe is None:
            return []
        total_experience_months = int(yoe * 12)
        reasons: list[str] = []
        for skill in candidate.skills:
            duration = getattr(skill, "duration_months", None)
            if duration is None:
                continue
            if duration - total_experience_months > MONTH_TOLERANCE:
                reasons.append(
                    f"skill '{skill.name}' claims {duration} months of use but "
                    f"total experience is only {total_experience_months} months"
                )
        return reasons

    @staticmethod
    def _aligned_capabilities(
        skill_name: str,
        must_haves: tuple[Capability, ...],
    ) -> list[Capability]:
        """Must-have capabilities whose lexicon matches ``skill_name``."""
        aligned: list[Capability] = []
        for capability in must_haves:
            if any(_matches(skill_name, kw) for kw in capability.keywords):
                aligned.append(capability)
        return aligned

    def _keyword_stuffer_reason(
        self,
        candidate: Candidate,
        rm: RequirementModel,
    ) -> str | None:
        """Return a reason when the candidate is a Keyword_Stuffer, else ``None`` (guarded against missing data)."""
        must_haves = rm.must_haves

        aligned_skill_names: list[str] = []
        related_keywords: set[str] = set()
        for skill in candidate.skills:
            capabilities = self._aligned_capabilities(skill.name, must_haves)
            if capabilities:
                aligned_skill_names.append(skill.name)
                for capability in capabilities:
                    related_keywords.update(capability.keywords)

        if not aligned_skill_names:
            return None

        corroboration_texts: list[str] = []
        current_title = getattr(candidate.profile, "current_title", "") or ""
        if current_title.strip():
            corroboration_texts.append(current_title)
        for entry in candidate.career_history:
            title = getattr(entry, "title", "") or ""
            description = getattr(entry, "description", "") or ""
            if title.strip():
                corroboration_texts.append(title)
            if description.strip():
                corroboration_texts.append(description)

        if not corroboration_texts:
            return None

        for text in corroboration_texts:
            if any(_matches(text, kw) for kw in related_keywords):
                return None

        listed = ", ".join(sorted(set(aligned_skill_names)))
        return (
            f"listed must-have-aligned skills ({listed}) are not corroborated by "
            f"any current or career-history title or description"
        )

    def evaluate(
        self,
        candidate: Candidate,
        rm: RequirementModel,
        reference_present_date: date | None = None,
    ) -> CandidateFlags:
        """Evaluate honeypot and keyword-stuffer flags for ``candidate``.

        Args:
            candidate: The candidate to inspect.
            rm: The structured job-description requirements (``must_haves``
                drives must-have-aligned skill detection).
            reference_present_date: The "present" date for the tenure check;
                ``None`` => the tenure check is skipped.

        Returns:
            A :class:`CandidateFlags` with ``is_honeypot``, ``is_keyword_stuffer``
            and the triggering ``reasons``.
        """
        reasons: list[str] = []

        honeypot_reasons = self._tenure_reasons(candidate, reference_present_date)
        honeypot_reasons += self._skill_duration_reasons(candidate)
        is_honeypot = bool(honeypot_reasons)
        reasons.extend(honeypot_reasons)

        stuffer_reason = self._keyword_stuffer_reason(candidate, rm)
        is_keyword_stuffer = stuffer_reason is not None
        if stuffer_reason is not None:
            reasons.append(stuffer_reason)

        return CandidateFlags(
            is_honeypot=is_honeypot,
            is_keyword_stuffer=is_keyword_stuffer,
            reasons=tuple(reasons),
        )


__all__ = ["Honeypot_Detector", "MONTH_TOLERANCE"]
