"""Candidate_Loader: read and validate the candidate pool (plain or gzip JSONL) from disk."""

from __future__ import annotations

import gzip
import json
from datetime import date
from typing import Any, Iterator

from ranking.models import (
    Candidate,
    CareerEntry,
    Education,
    Profile,
    RedrobSignals,
    Skill,
)

__all__ = [
    "LoaderError",
    "UnreadablePathError",
    "GzipDecompressionError",
    "EmptyPoolError",
    "Candidate_Loader",
]

# Two-byte gzip magic number (RFC 1952).
_GZIP_MAGIC = b"\x1f\x8b"


class LoaderError(Exception):
    """Base class for all Candidate_Loader error indications."""


class UnreadablePathError(LoaderError):
    """The supplied candidate-pool path does not exist or cannot be read."""

    def __init__(self, path: str, cause: Exception | None = None) -> None:
        self.path = path
        self.cause = cause
        detail = f": {cause}" if cause is not None else ""
        super().__init__(f"Candidate-pool path is missing or unreadable: {path!r}{detail}")


class GzipDecompressionError(LoaderError):
    """A file supplied as gzip-compressed could not be decompressed."""

    def __init__(self, path: str, cause: Exception | None = None) -> None:
        self.path = path
        self.cause = cause
        detail = f": {cause}" if cause is not None else ""
        super().__init__(f"Failed to decompress gzip candidate pool: {path!r}{detail}")


class EmptyPoolError(LoaderError):
    """Loading completed with zero successfully loaded Candidate objects."""

    def __init__(self, path: str, skipped_count: int) -> None:
        self.path = path
        self.skipped_count = skipped_count
        super().__init__(
            f"Loaded zero candidates from {path!r} "
            f"(skipped {skipped_count} malformed line(s))"
        )


# ---------------------------------------------------------------------------
# Required-field sets (mirror candidate_schema.json "required" arrays)
# ---------------------------------------------------------------------------

_REQUIRED_TOP = (
    "candidate_id",
    "profile",
    "career_history",
    "education",
    "skills",
    "redrob_signals",
)

_REQUIRED_PROFILE = (
    "anonymized_name",
    "headline",
    "summary",
    "location",
    "country",
    "years_of_experience",
    "current_title",
    "current_company",
    "current_company_size",
    "current_industry",
)

_REQUIRED_CAREER = (
    "company",
    "title",
    "start_date",
    "end_date",
    "duration_months",
    "is_current",
    "industry",
    "company_size",
    "description",
)

_REQUIRED_EDUCATION = (
    "institution",
    "degree",
    "field_of_study",
    "start_year",
    "end_year",
)

_REQUIRED_SKILL = ("name", "proficiency", "endorsements")

_REQUIRED_SIGNALS = (
    "profile_completeness_score",
    "signup_date",
    "last_active_date",
    "open_to_work_flag",
    "profile_views_received_30d",
    "applications_submitted_30d",
    "recruiter_response_rate",
    "avg_response_time_hours",
    "skill_assessment_scores",
    "connection_count",
    "endorsements_received",
    "notice_period_days",
    "expected_salary_range_inr_lpa",
    "preferred_work_mode",
    "willing_to_relocate",
    "github_activity_score",
    "search_appearance_30d",
    "saved_by_recruiters_30d",
    "interview_completion_rate",
    "offer_acceptance_rate",
    "verified_email",
    "verified_phone",
    "linkedin_connected",
)


class _RecordError(ValueError):
    """Internal: a single record is malformed and must be skipped+counted."""


def _require(obj: Any, fields: tuple[str, ...], where: str) -> None:
    """Raise :class:`_RecordError` if ``obj`` is not a dict or omits a field."""
    if not isinstance(obj, dict):
        raise _RecordError(f"{where} is not a JSON object")
    for name in fields:
        if name not in obj:
            raise _RecordError(f"{where} missing required field {name!r}")


def _parse_date(value: Any, where: str) -> date:
    """Parse an ISO ``YYYY-MM-DD`` date string."""
    if not isinstance(value, str):
        raise _RecordError(f"{where} is not an ISO date string")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise _RecordError(f"{where} is not a valid ISO date: {value!r}") from exc


# ---------------------------------------------------------------------------
# Record -> Candidate construction
# ---------------------------------------------------------------------------


def _build_profile(raw: Any) -> Profile:
    _require(raw, _REQUIRED_PROFILE, "profile")
    return Profile(
        anonymized_name=raw["anonymized_name"],
        headline=raw["headline"],
        summary=raw["summary"],
        location=raw["location"],
        country=raw["country"],
        years_of_experience=raw["years_of_experience"],
        current_title=raw["current_title"],
        current_company=raw["current_company"],
        current_company_size=raw["current_company_size"],
        current_industry=raw["current_industry"],
    )


def _build_career_entry(raw: Any) -> CareerEntry:
    _require(raw, _REQUIRED_CAREER, "career_history entry")
    end_raw = raw["end_date"]
    end = None if end_raw is None else _parse_date(end_raw, "career_history end_date")
    return CareerEntry(
        company=raw["company"],
        title=raw["title"],
        start_date=_parse_date(raw["start_date"], "career_history start_date"),
        end_date=end,
        duration_months=raw["duration_months"],
        is_current=raw["is_current"],
        industry=raw["industry"],
        company_size=raw["company_size"],
        description=raw["description"],
    )


def _build_education(raw: Any) -> Education:
    _require(raw, _REQUIRED_EDUCATION, "education entry")
    # ``grade`` defaults to null; ``tier`` defaults to "unknown".
    return Education(
        institution=raw["institution"],
        degree=raw["degree"],
        field_of_study=raw["field_of_study"],
        start_year=raw["start_year"],
        end_year=raw["end_year"],
        grade=raw.get("grade"),
        tier=raw.get("tier", "unknown"),
    )


def _build_skill(raw: Any) -> Skill:
    _require(raw, _REQUIRED_SKILL, "skill entry")
    # ``duration_months`` is an optional scalar (default null).
    return Skill(
        name=raw["name"],
        proficiency=raw["proficiency"],
        endorsements=raw["endorsements"],
        duration_months=raw.get("duration_months"),
    )


def _build_signals(raw: Any) -> RedrobSignals:
    _require(raw, _REQUIRED_SIGNALS, "redrob_signals")
    return RedrobSignals(
        profile_completeness_score=raw["profile_completeness_score"],
        signup_date=_parse_date(raw["signup_date"], "redrob_signals signup_date"),
        last_active_date=_parse_date(raw["last_active_date"], "redrob_signals last_active_date"),
        open_to_work_flag=raw["open_to_work_flag"],
        profile_views_received_30d=raw["profile_views_received_30d"],
        applications_submitted_30d=raw["applications_submitted_30d"],
        recruiter_response_rate=raw["recruiter_response_rate"],
        avg_response_time_hours=raw["avg_response_time_hours"],
        skill_assessment_scores=raw["skill_assessment_scores"],
        connection_count=raw["connection_count"],
        endorsements_received=raw["endorsements_received"],
        notice_period_days=raw["notice_period_days"],
        expected_salary_range_inr_lpa=raw["expected_salary_range_inr_lpa"],
        preferred_work_mode=raw["preferred_work_mode"],
        willing_to_relocate=raw["willing_to_relocate"],
        github_activity_score=raw["github_activity_score"],
        search_appearance_30d=raw["search_appearance_30d"],
        saved_by_recruiters_30d=raw["saved_by_recruiters_30d"],
        interview_completion_rate=raw["interview_completion_rate"],
        offer_acceptance_rate=raw["offer_acceptance_rate"],
        verified_email=raw["verified_email"],
        verified_phone=raw["verified_phone"],
        linkedin_connected=raw["linkedin_connected"],
    )


def _build_candidate(obj: Any) -> Candidate:
    """Construct a :class:`Candidate` from a parsed JSON object (raises _RecordError if invalid)."""
    _require(obj, _REQUIRED_TOP, "record")

    career_raw = obj["career_history"]
    education_raw = obj["education"]
    skills_raw = obj["skills"]
    if not isinstance(career_raw, list):
        raise _RecordError("career_history is not an array")
    if not isinstance(education_raw, list):
        raise _RecordError("education is not an array")
    if not isinstance(skills_raw, list):
        raise _RecordError("skills is not an array")

    # Optional top-level arrays default to an empty list when absent.
    certifications = obj.get("certifications", [])
    languages = obj.get("languages", [])
    if not isinstance(certifications, list):
        raise _RecordError("certifications is not an array")
    if not isinstance(languages, list):
        raise _RecordError("languages is not an array")

    return Candidate(
        candidate_id=obj["candidate_id"],
        profile=_build_profile(obj["profile"]),
        career_history=[_build_career_entry(e) for e in career_raw],
        education=[_build_education(e) for e in education_raw],
        skills=[_build_skill(s) for s in skills_raw],
        redrob_signals=_build_signals(obj["redrob_signals"]),
        certifications=list(certifications),
        languages=list(languages),
    )


# ---------------------------------------------------------------------------
# Candidate_Loader
# ---------------------------------------------------------------------------


class Candidate_Loader:
    """Reads and validates candidate records from a JSONL file (plain or gzip)."""

    def load(self, path: str) -> "LoadResultType":
        """Parse a plain or gzip JSONL file into a :class:`LoadResult`.

        Skips malformed/required-field-missing lines (counted), ignores blank
        lines (not counted), and raises a :class:`LoaderError` subclass for an
        unreadable path, a gzip decompression failure, or a zero-loaded pool.
        """
        from ranking.models import LoadResult

        is_gzip = self._is_gzip(path)

        candidates: list[Candidate] = []
        skipped = 0

        for line in self._iter_lines(path, is_gzip):
            stripped = line.strip()
            if not stripped:
                # Blank line: ignored, not counted as skipped.
                continue
            try:
                obj = json.loads(stripped)
            except (ValueError, json.JSONDecodeError):
                skipped += 1
                continue
            try:
                candidates.append(_build_candidate(obj))
            except _RecordError:
                skipped += 1
            except (KeyError, TypeError, ValueError):
                skipped += 1

        result = LoadResult(
            candidates=candidates,
            loaded_count=len(candidates),
            skipped_count=skipped,
        )

        if result.loaded_count == 0:
            raise EmptyPoolError(path, skipped)

        return result

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _is_gzip(path: str) -> bool:
        """Detect gzip by the first two magic bytes, not by extension."""
        try:
            with open(path, "rb") as fh:
                magic = fh.read(2)
        except OSError as exc:
            raise UnreadablePathError(path, exc) from exc
        return magic == _GZIP_MAGIC

    @staticmethod
    def _iter_lines(path: str, is_gzip: bool) -> Iterator[str]:
        """Yield decoded text lines, streaming line-by-line.

        Raises :class:`GzipDecompressionError` or :class:`UnreadablePathError`.
        """
        if is_gzip:
            try:
                fh = gzip.open(path, "rt", encoding="utf-8")
            except OSError as exc:
                raise UnreadablePathError(path, exc) from exc
            try:
                try:
                    for line in fh:
                        yield line
                except (OSError, EOFError, gzip.BadGzipFile) as exc:
                    raise GzipDecompressionError(path, exc) from exc
            finally:
                fh.close()
        else:
            try:
                fh = open(path, "rt", encoding="utf-8")
            except OSError as exc:
                raise UnreadablePathError(path, exc) from exc
            try:
                for line in fh:
                    yield line
            finally:
                fh.close()


# Forward reference alias for the return type annotation above.
from ranking.models import LoadResult as LoadResultType  # noqa: E402
