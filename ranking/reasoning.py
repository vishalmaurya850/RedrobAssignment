"""Reasoning_Generator: compact, fact-grounded, unique per-candidate reasoning strings.

Each string follows the fixed compact form::

    "<current title> with <yoe> yrs; <N> AI core skills; response rate <rate>."

built only from exact profile facts (no hallucination): the current title, the
years-of-experience value, the count of listed skills that match the role's AI
core (must-have) lexicon, and the recruiter-response-rate signal. Strings are
truncated on a word boundary to 1..600 chars. :meth:`generate_unique`
guarantees no two top-100 strings are byte-identical.
Deterministic: no RNG or clock.
"""

from __future__ import annotations

from collections.abc import Sequence

from ranking.honeypot import _matches  # shared case-insensitive matcher
from ranking.models import (
    Candidate,
    CandidateFlags,
    RequirementModel,
    ScoreBreakdown,
)

#: Maximum reasoning length in characters.
MAX_REASONING_LEN: int = 600

#: The schema's "no data" sentinel for numeric signals; at or below => absent.
NO_DATA_SENTINEL: float = -1.0


class Reasoning_Generator:
    """Builds compact, fact-grounded, unique reasoning strings."""

    def generate(
        self,
        candidate: Candidate,
        rm: RequirementModel,
        breakdown: ScoreBreakdown | None = None,
        flags: CandidateFlags | None = None,
    ) -> str:
        """Build a 1..600 char, fact-grounded compact reasoning string.

        Args:
            candidate: The candidate to describe (facts are read only from here).
            rm: The structured job-description requirements; its must-have
                lexicon defines what counts as an "AI core" skill.
            breakdown: Unused; accepted for call-site compatibility.
            flags: Unused; accepted for call-site compatibility.

        Returns:
            A reasoning string of length ``1..600``.
        """
        text = self._build_sentence(candidate, rm)
        text = self._truncate_on_word_boundary(text, MAX_REASONING_LEN)
        return self._ensure_nonempty(text, candidate)

    def generate_unique(
        self,
        items: Sequence[
            tuple[Candidate, RequirementModel, ScoreBreakdown, CandidateFlags | None]
        ],
    ) -> list[str]:
        """Build reasoning strings for many candidates, guaranteed all distinct.

        Each collision is broken by appending an additional distinguishing
        profile fact (and finally the unique ``candidate_id``), truncating
        earlier text to respect the 600-char bound.

        Args:
            items: ``(candidate, rm, breakdown, flags)`` tuples for the ranked
                shortlist, with distinct ``candidate_id`` values.

        Returns:
            A list of reasoning strings, one per input item, no two identical.
        """
        results: list[str] = []
        seen: set[str] = set()
        for candidate, rm, breakdown, flags in items:
            text = self.generate(candidate, rm, breakdown, flags)
            if text in seen:
                text = self._make_unique(text, candidate, seen)
            seen.add(text)
            results.append(text)
        return results

    # ------------------------------------------------------------------
    # Sentence assembly
    # ------------------------------------------------------------------

    def _build_sentence(self, candidate: Candidate, rm: RequirementModel) -> str:
        """The single compact reasoning sentence from exact profile facts."""
        title = self._current_title(candidate)
        prefix = f"{title} with " if title else ""
        yoe = self._yoe_str(candidate)
        count = self._ai_core_skill_count(candidate, rm)
        rate = self._response_rate_str(candidate)
        return f"{prefix}{yoe} yrs; {count} AI core skills; response rate {rate}."

    def _ai_core_skill_count(self, candidate: Candidate, rm: RequirementModel) -> int:
        """Count listed skills whose name matches any role AI-core (must-have) keyword."""
        keywords = [kw for cap in rm.must_haves for kw in cap.keywords]
        if not keywords:
            return 0
        count = 0
        for skill in candidate.skills:
            name = (getattr(skill, "name", "") or "").strip()
            if name and any(_matches(name, kw) for kw in keywords):
                count += 1
        return count

    # ------------------------------------------------------------------
    # Uniqueness
    # ------------------------------------------------------------------

    def _make_unique(
        self,
        text: str,
        candidate: Candidate,
        seen: set[str],
    ) -> str:
        """Append distinguishing profile facts until ``text`` is not in ``seen`` (candidate_id as last resort)."""
        for clause, value in self._distinguisher_facts(candidate):
            if value and value not in text:
                candidate_text = self._append_with_room(text, clause, MAX_REASONING_LEN)
                if candidate_text not in seen:
                    return candidate_text
                text = candidate_text
                if text not in seen:
                    return text
        text = self._append_with_room(
            text, f"Candidate ID {candidate.candidate_id}.", MAX_REASONING_LEN
        )
        return text

    def _distinguisher_facts(self, candidate: Candidate) -> list[tuple[str, str]]:
        """Ordered ``(clause, value)`` exact profile facts used to break collisions."""
        facts: list[tuple[str, str]] = []
        for skill in candidate.skills:
            name = (getattr(skill, "name", "") or "").strip()
            if name:
                facts.append((f"Key skill: {name}.", name))

        signals = getattr(candidate, "redrob_signals", None)
        if signals is not None:
            completeness = getattr(signals, "profile_completeness_score", None)
            if completeness is not None:
                facts.append(
                    (f"Profile completeness score {completeness}.", str(completeness))
                )
            notice = getattr(signals, "notice_period_days", None)
            if notice is not None:
                facts.append((f"Notice period {notice} days.", str(notice)))
            connections = getattr(signals, "connection_count", None)
            if connections is not None:
                facts.append((f"{connections} professional connections.", str(connections)))

        location = (getattr(candidate.profile, "location", "") or "").strip()
        if location:
            facts.append((f"Based in {location}.", location))
        company = (getattr(candidate.profile, "current_company", "") or "").strip()
        if company:
            facts.append((f"Currently at {company}.", company))

        facts.append((f"Candidate ID {candidate.candidate_id}.", candidate.candidate_id))
        return facts

    # ------------------------------------------------------------------
    # Value/format helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _yoe_str(candidate: Candidate) -> str:
        """One-decimal string for the candidate's years_of_experience profile value."""
        yoe = getattr(candidate.profile, "years_of_experience", None)
        if yoe is None:
            return "0.0"
        try:
            return f"{float(yoe):.1f}"
        except (TypeError, ValueError):
            return str(yoe)

    @staticmethod
    def _current_title(candidate: Candidate) -> str:
        """The candidate's current_title (stripped); ``""`` when absent."""
        return (getattr(candidate.profile, "current_title", "") or "").strip()

    def _response_rate_str(self, candidate: Candidate) -> str:
        """Two-decimal recruiter-response-rate, or ``"not recorded"`` when absent."""
        signals = getattr(candidate, "redrob_signals", None)
        if signals is not None:
            rate = getattr(signals, "recruiter_response_rate", None)
            if self._signal_present(rate):
                return f"{float(rate):.2f}"
        return "not recorded"

    @staticmethod
    def _signal_present(value: float | None) -> bool:
        """Whether a numeric signal is present (not missing, not the sentinel)."""
        if value is None:
            return False
        return float(value) > NO_DATA_SENTINEL

    # ------------------------------------------------------------------
    # Length / truncation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _truncate_on_word_boundary(text: str, limit: int) -> str:
        """Truncate ``text`` to ``<= limit`` chars on a word boundary (hard cut if no space)."""
        if len(text) <= limit:
            return text
        cut = text[:limit]
        space_idx = cut.rfind(" ")
        if space_idx > 0:
            trimmed = cut[:space_idx].rstrip()
            if trimmed:
                return trimmed
        return cut.rstrip() or text[:limit]

    def _append_with_room(self, text: str, clause: str, limit: int) -> str:
        """Append ``clause`` to ``text``, truncating ``text`` first if needed to stay ``<= limit``."""
        if not clause:
            return text
        addition = (" " if text else "") + clause
        if len(text) + len(addition) <= limit:
            return text + addition
        room = limit - len(addition)
        if room < 0:
            return self._truncate_on_word_boundary(clause, limit)
        truncated = self._truncate_on_word_boundary(text, room)
        return (truncated + addition) if truncated else clause[:limit]

    @staticmethod
    def _ensure_nonempty(text: str, candidate: Candidate) -> str:
        """Guarantee a non-empty result using a profile fact (years_of_experience fallback)."""
        if text:
            return text
        yoe = getattr(candidate.profile, "years_of_experience", None)
        fallback = f"{yoe} yrs."
        if fallback.strip():
            return fallback[:MAX_REASONING_LEN]
        return candidate.candidate_id[:MAX_REASONING_LEN] or "n/a"


__all__ = [
    "MAX_REASONING_LEN",
    "NO_DATA_SENTINEL",
    "Reasoning_Generator",
]
