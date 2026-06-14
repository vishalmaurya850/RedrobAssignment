"""Core immutable data models (dataclasses and enums) mirroring candidate_schema.json."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum


@dataclass(frozen=True)
class CareerEntry:
    """A single career-history entry for a candidate."""

    company: str
    title: str
    start_date: date
    end_date: date | None
    duration_months: int
    is_current: bool
    industry: str
    company_size: str  # enum of size bands (see schema "company_size")
    description: str


@dataclass(frozen=True)
class Education:
    """A single education record for a candidate."""

    institution: str
    degree: str
    field_of_study: str
    start_year: int
    end_year: int
    grade: str | None = None
    tier: str = "unknown"  # tier_1..tier_4 | unknown


@dataclass(frozen=True)
class Skill:
    """A single listed skill for a candidate."""

    name: str
    proficiency: str  # beginner|intermediate|advanced|expert
    endorsements: int
    duration_months: int | None = None


@dataclass(frozen=True)
class RedrobSignals:
    """Simulated platform activity and engagement signals (mirrors candidate_schema.json).

    Sentinel value ``-1`` for ``github_activity_score`` and
    ``offer_acceptance_rate`` means "no data".
    """

    profile_completeness_score: float
    signup_date: date
    last_active_date: date
    open_to_work_flag: bool
    profile_views_received_30d: int
    applications_submitted_30d: int
    recruiter_response_rate: float
    avg_response_time_hours: float
    skill_assessment_scores: dict[str, float]
    connection_count: int
    endorsements_received: int
    notice_period_days: int
    expected_salary_range_inr_lpa: dict[str, float]
    preferred_work_mode: str
    willing_to_relocate: bool
    github_activity_score: float  # -1 sentinel = no data
    search_appearance_30d: int
    saved_by_recruiters_30d: int
    interview_completion_rate: float
    offer_acceptance_rate: float  # -1 sentinel = no data
    verified_email: bool
    verified_phone: bool
    linkedin_connected: bool


@dataclass(frozen=True)
class Profile:
    """The top-level profile block for a candidate."""

    anonymized_name: str
    headline: str
    summary: str
    location: str
    country: str
    years_of_experience: float
    current_title: str
    current_company: str
    current_company_size: str
    current_industry: str


@dataclass(frozen=True)
class Candidate:
    """A single candidate profile conforming to ``candidate_schema.json``."""

    candidate_id: str  # ^CAND_[0-9]{7}$
    profile: Profile
    career_history: list[CareerEntry]
    education: list[Education]
    skills: list[Skill]
    redrob_signals: RedrobSignals
    certifications: list[dict] = field(default_factory=list)
    languages: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# RequirementModel and related types
# ---------------------------------------------------------------------------


class RelocationAcceptability(Enum):
    """Whether the job description accepts relocation."""

    ACCEPTED = "accepted"
    NOT_ACCEPTED = "not-accepted"
    UNSPECIFIED = "unspecified"


@dataclass(frozen=True)
class Capability:
    """A capability stated in the job description (must-have or nice-to-have).

    ``keywords`` holds the lexicon terms used to detect this capability.
    """

    name: str
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class Disqualifier:
    """A disqualifying condition stated in the job description."""

    name: str
    description: str = ""
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperienceBand:
    """Target experience band from the job description."""

    min_years: int | None  # None => unbounded below
    max_years: int | None  # None => unbounded above
    present: bool  # False => attribute absent in JD


@dataclass(frozen=True)
class LocationPreference:
    """Location preferences from the job description."""

    preferred_cities: frozenset[str]
    relocation: RelocationAcceptability
    present: bool  # False => attribute absent in JD


@dataclass(frozen=True)
class RequirementModel:
    """Structured representation of the job description."""

    must_haves: tuple[Capability, ...]
    nice_to_haves: tuple[Capability, ...]
    disqualifiers: tuple[Disqualifier, ...]  # empty tuple when JD states none
    experience_band: ExperienceBand
    location: LocationPreference
    prefers_product_over_services: bool


@dataclass(frozen=True)
class CandidateFlags:
    """Honeypot / keyword-stuffer flags produced by the Honeypot_Detector."""

    is_honeypot: bool
    is_keyword_stuffer: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ScoreBreakdown:
    """Per-dimension and final fit score for a candidate."""

    title_career: float
    skills: float
    experience: float
    education: float
    location: float
    pre_behavioral: float  # base skills-and-title match before behavioral modifier
    disqualified: bool
    final_score: float


@dataclass(frozen=True)
class RankedCandidate:
    """A single row of the final ranked submission."""

    candidate_id: str
    rank: int  # 1..100
    score: float  # non-increasing by rank
    reasoning: str  # 1..600 chars


@dataclass
class LoadResult:
    """Result of loading the candidate pool from disk."""

    candidates: list[Candidate]
    loaded_count: int
    skipped_count: int
