"""Candidate Ranking System package.

Offline, CPU-only pipeline that ranks the top-100 candidates by genuine fit.
This package exposes the core data models, components, and configuration used
by the ``rank.py`` entrypoint.
"""

from ranking.models import (
    CareerEntry,
    Education,
    Skill,
    RedrobSignals,
    Profile,
    Candidate,
    RelocationAcceptability,
    ExperienceBand,
    LocationPreference,
    Capability,
    Disqualifier,
    RequirementModel,
    CandidateFlags,
    ScoreBreakdown,
    RankedCandidate,
    LoadResult,
)
from ranking.config import (
    CONFIG,
    CONFIG_VERSION,
    RankingConfig,
    ComponentWeights,
    DisqualifierBand,
)
from ranking.submission_writer import (
    Submission_Writer,
    SubmissionError,
    InsufficientCandidatesError,
    SubmissionFormatError,
    InvalidOutputPathError,
)

__all__ = [
    "CareerEntry",
    "Education",
    "Skill",
    "RedrobSignals",
    "Profile",
    "Candidate",
    "RelocationAcceptability",
    "ExperienceBand",
    "LocationPreference",
    "Capability",
    "Disqualifier",
    "RequirementModel",
    "CandidateFlags",
    "ScoreBreakdown",
    "RankedCandidate",
    "LoadResult",
    "CONFIG",
    "CONFIG_VERSION",
    "RankingConfig",
    "ComponentWeights",
    "DisqualifierBand",
    "Submission_Writer",
    "SubmissionError",
    "InsufficientCandidatesError",
    "SubmissionFormatError",
    "InvalidOutputPathError",
]
