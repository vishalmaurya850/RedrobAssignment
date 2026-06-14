"""Fit_Scorer: weighted multi-dimensional fit score with penalty/disqualifier/honeypot layering.

Combines five normalized component scores (title/career highest weight) into a
weighted base in ``[0, 1]``, then layers the keyword-stuffer penalty, the
disqualifier floor band, and the honeypot mark (surfaced via flags).
Missing-dimension data contributes a neutral value.
"""

from __future__ import annotations

from ranking.config import CONFIG, RankingConfig
from ranking.honeypot import _matches  # reuse honeypot's case-insensitive matcher
from ranking.models import (
    Candidate,
    CandidateFlags,
    Capability,
    RequirementModel,
    ScoreBreakdown,
)

#: Ordinal rank per proficiency level, strictly increasing.
#: An unrecognized level is treated as the lowest known rank.
_PROFICIENCY_RANK: dict[str, int] = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
    "expert": 4,
}
_MIN_PROFICIENCY_RANK: int = 1

#: Saturation constant for the skills component: ``raw / (raw + _SKILLS_SATURATION)``
#: maps ``[0, inf)`` onto ``[0, 1)`` while preserving strict monotonicity.
_SKILLS_SATURATION: float = 50.0


class Fit_Scorer:
    """Computes the weighted multi-dimensional base fit score for a candidate."""

    def __init__(self, config: RankingConfig = CONFIG) -> None:
        self._config = config
        self._weights = config.weights
        self._neutral = config.neutral_component_score

    @staticmethod
    def _career_texts(candidate: Candidate) -> list[str]:
        """Career-history titles and role descriptions (non-empty), evidence for title/career alignment."""
        texts: list[str] = []
        for entry in candidate.career_history:
            title = (getattr(entry, "title", "") or "").strip()
            description = (getattr(entry, "description", "") or "").strip()
            if title:
                texts.append(title)
            if description:
                texts.append(description)
        return texts

    @staticmethod
    def _held_title_texts(candidate: Candidate) -> list[str]:
        """Titles/descriptions used to corroborate skills (current title + career titles + descriptions)."""
        texts: list[str] = []
        current_title = (getattr(candidate.profile, "current_title", "") or "").strip()
        if current_title:
            texts.append(current_title)
        texts.extend(Fit_Scorer._career_texts(candidate))
        return texts

    @staticmethod
    def _capability_corroborated(
        capability: Capability,
        texts: list[str],
    ) -> bool:
        """Whether any of ``capability``'s keywords appears in any of ``texts``."""
        return any(_matches(text, kw) for text in texts for kw in capability.keywords)

    def _title_career_score(self, candidate: Candidate, rm: RequirementModel) -> float:
        """Fraction of must-have capabilities corroborated by career titles/descriptions (neutral if absent)."""
        must_haves = rm.must_haves
        texts = self._career_texts(candidate)
        if not must_haves or not texts:
            return self._neutral
        aligned = sum(
            1 for cap in must_haves if self._capability_corroborated(cap, texts)
        )
        return aligned / len(must_haves)

    @staticmethod
    def _aligned_capabilities(
        skill_name: str,
        must_haves: tuple[Capability, ...],
    ) -> list[Capability]:
        """Must-have capabilities whose lexicon matches ``skill_name``."""
        return [
            cap
            for cap in must_haves
            if any(_matches(skill_name, kw) for kw in cap.keywords)
        ]

    def _skills_score(self, candidate: Candidate, rm: RequirementModel) -> float:
        """Weighted, title-corroborated must-have skill match, normalized to [0, 1).

        Each corroborated must-have-aligned skill contributes
        ``proficiency_rank x (1 + endorsements) x (1 + duration)`` (strictly
        increasing in each driver). Neutral when there are no
        skills or no must-haves.
        """
        must_haves = rm.must_haves
        if not candidate.skills or not must_haves:
            return self._neutral

        held_texts = self._held_title_texts(candidate)
        raw = 0.0
        for skill in candidate.skills:
            aligned = self._aligned_capabilities(skill.name, must_haves)
            if not aligned:
                continue
            # Must be corroborated by a held title.
            if not any(self._capability_corroborated(cap, held_texts) for cap in aligned):
                continue

            prof = _PROFICIENCY_RANK.get(
                (getattr(skill, "proficiency", "") or "").strip().lower(),
                _MIN_PROFICIENCY_RANK,
            )
            endorsements = max(0, int(getattr(skill, "endorsements", 0) or 0))
            duration = getattr(skill, "duration_months", None)
            duration_months = max(0, int(duration)) if duration is not None else 0

            raw += prof * (1 + endorsements) * (1 + duration_months)

        if raw <= 0.0:
            return 0.0
        return raw / (raw + _SKILLS_SATURATION)

    def _experience_score(self, candidate: Candidate, rm: RequirementModel) -> float:
        """Closeness of years_of_experience to the [min, max] band (1.0 inside, decaying outside).

        Neutral when the JD states no band or the candidate has no YoE value.
        """
        band = rm.experience_band
        if band is None or not getattr(band, "present", False):
            return self._neutral
        yoe = getattr(candidate.profile, "years_of_experience", None)
        if yoe is None:
            return self._neutral
        yoe = float(yoe)

        min_y = band.min_years
        max_y = band.max_years
        below = min_y is not None and yoe < min_y
        above = max_y is not None and yoe > max_y
        if not below and not above:
            return 1.0  # inside the (possibly one-sided) band
        distance = (min_y - yoe) if below else (yoe - max_y)
        return 1.0 / (1.0 + float(distance))

    def _education_score(self, candidate: Candidate) -> float:
        """Best institution tier mapped through the strictly-decreasing tier scale (neutral if no records)."""
        if not candidate.education:
            return self._neutral
        return max(
            self._config.tier_score(getattr(edu, "tier", "unknown"))
            for edu in candidate.education
        )

    def _location_score(self, candidate: Candidate, rm: RequirementModel) -> float:
        """Preferred-city (1.0) / willing-to-relocate (0.5) / neither (0.0) alignment.

        Neutral when the JD states no location preference.
        """
        location_pref = rm.location
        if location_pref is None or not getattr(location_pref, "present", False):
            return self._neutral

        candidate_location = (getattr(candidate.profile, "location", "") or "").strip()
        in_preferred_city = bool(candidate_location) and any(
            _matches(candidate_location, city) for city in location_pref.preferred_cities
        )
        willing = bool(getattr(candidate.redrob_signals, "willing_to_relocate", False))

        if in_preferred_city:
            return 1.0
        if willing:
            return 0.5
        return 0.0

    @staticmethod
    def _disqualifier_texts(candidate: Candidate) -> list[str]:
        """Candidate evidence strings (titles, descriptions, companies, industries, skills) for disqualifier matching."""
        texts: list[str] = []
        profile = candidate.profile
        for attr in ("current_title", "current_company", "current_industry"):
            value = (getattr(profile, attr, "") or "").strip()
            if value:
                texts.append(value)
        for entry in candidate.career_history:
            for attr in ("title", "description", "company", "industry"):
                value = (getattr(entry, attr, "") or "").strip()
                if value:
                    texts.append(value)
        for skill in candidate.skills:
            name = (getattr(skill, "name", "") or "").strip()
            if name:
                texts.append(name)
        return texts

    def _is_disqualified(self, candidate: Candidate, rm: RequirementModel) -> bool:
        """Whether the candidate's evidence matches any keyword-based disqualifier.

        Disqualifiers with empty keywords are left undetected rather than guessed.
        Deterministic and order-independent.
        """
        if not rm.disqualifiers:
            return False
        texts = self._disqualifier_texts(candidate)
        if not texts:
            return False
        for disqualifier in rm.disqualifiers:
            keywords = getattr(disqualifier, "keywords", ()) or ()
            if not keywords:
                continue
            if any(_matches(text, kw) for text in texts for kw in keywords):
                return True
        return False

    def score(
        self,
        candidate: Candidate,
        rm: RequirementModel,
        flags: CandidateFlags | None = None,
    ) -> ScoreBreakdown:
        """Compute the layered fit score for ``candidate`` against ``rm``.

        Computes the weighted base, then layers the keyword-stuffer penalty, the
        disqualifier floor band, and the honeypot mark (via ``flags``).

        Args:
            candidate: The candidate to score.
            rm: The structured job-description requirements (``disqualifiers``
                drive the floor band).
            flags: Honeypot/keyword-stuffer flags;
                ``flags.is_keyword_stuffer`` drives the penalty. ``None`` => no
                penalty and treated as not-a-honeypot.

        Returns:
            A :class:`ScoreBreakdown` whose ``pre_behavioral`` is the clean
            weighted base and ``final_score`` is the pre-behavioral final score
            after layering.
        """
        title_career = self._title_career_score(candidate, rm)
        skills = self._skills_score(candidate, rm)
        experience = self._experience_score(candidate, rm)
        education = self._education_score(candidate)
        location = self._location_score(candidate, rm)

        w = self._weights
        base = (
            w.title_career * title_career
            + w.skills * skills
            + w.experience * experience
            + w.education * education
            + w.location * location
        )
        # Clamp defensively against floating-point drift.
        base = min(1.0, max(0.0, base))

        disqualified = self._is_disqualified(candidate, rm)

        if disqualified:
            # Disqualifier floor band: map the
            # clean base into [floor, ceiling]; overrides the stuffer penalty.
            band = self._config.disqualifier_band
            final_score = band.floor + base * (band.ceiling - band.floor)
        else:
            # Keyword-stuffer penalty.
            final_score = base
            if flags is not None and flags.is_keyword_stuffer:
                final_score -= self._config.keyword_stuffer_penalty

        # Honeypot exclusion is handled by the ranker via flags.

        return ScoreBreakdown(
            title_career=title_career,
            skills=skills,
            experience=experience,
            education=education,
            location=location,
            pre_behavioral=base,
            disqualified=disqualified,
            final_score=final_score,
        )


__all__ = ["Fit_Scorer"]
