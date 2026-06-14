"""Submission_Writer: serialize the top-100 ranking to a validator-clean CSV, written atomically.

Produces the exact header, 100 rows, ``1..100`` ranks, well-formed/unique/in-pool
candidate_ids, non-increasing scores with candidate_id tie-breaks, and 1..600 char
reasoning. Writes via temp-then-``os.replace`` so a failure leaves
no partial file.
"""

from __future__ import annotations

import csv
import os
import tempfile
from collections.abc import Collection, Iterable
from pathlib import Path
from re import compile as _re_compile

from ranking.models import Candidate, RankedCandidate

__all__ = [
    "SubmissionError",
    "InsufficientCandidatesError",
    "SubmissionFormatError",
    "InvalidOutputPathError",
    "Submission_Writer",
    "SUBMISSION_HEADER",
    "REQUIRED_ROW_COUNT",
    "DEFAULT_SCORE_DECIMALS",
]

#: The exact header row required by the validator (order matters).
SUBMISSION_HEADER: tuple[str, str, str, str] = (
    "candidate_id",
    "rank",
    "score",
    "reasoning",
)

#: Exactly this many non-empty data rows must follow the header.
REQUIRED_ROW_COUNT: int = 100

#: Decimal places used to format the ``score`` column (fixed-point, no scientific notation).
DEFAULT_SCORE_DECIMALS: int = 6

#: ``^CAND_[0-9]{7}$`` -- the validator's candidate_id pattern.
_CANDIDATE_ID_PATTERN = _re_compile(r"^CAND_[0-9]{7}$")

#: ``reasoning`` is required to be 1..600 characters.
_MIN_REASONING_LEN = 1
_MAX_REASONING_LEN = 600


class SubmissionError(Exception):
    """Base class for all Submission_Writer error indications."""


class InsufficientCandidatesError(SubmissionError):
    """The loaded candidate pool contains fewer than 100 candidates."""

    def __init__(self, pool_size: int, required: int = REQUIRED_ROW_COUNT) -> None:
        self.pool_size = pool_size
        self.required = required
        super().__init__(
            f"Refusing to write submission: the loaded candidate pool has "
            f"{pool_size} candidate(s); at least {required} are required."
        )


class SubmissionFormatError(SubmissionError):
    """The ranked rows cannot produce a validator-clean submission."""


class InvalidOutputPathError(SubmissionError):
    """The resolved output path is not a ``.csv`` file with a non-empty stem."""


# ---------------------------------------------------------------------------
# Submission_Writer
# ---------------------------------------------------------------------------


class Submission_Writer:
    """Serialize a ranking to a validator-clean, atomically-written CSV."""

    def write(
        self,
        ranked: list[RankedCandidate],
        out_path: str | os.PathLike[str],
        *,
        valid_candidate_ids: Collection[str] | None = None,
        candidates: Iterable[Candidate] | None = None,
        participant_id: str | None = None,
        pool_size: int | None = None,
        score_decimals: int = DEFAULT_SCORE_DECIMALS,
    ) -> str:
        """Write the header plus exactly 100 data rows, atomically.

        Args:
            ranked: The top-100 :class:`RankedCandidate` rows (exactly
                :data:`REQUIRED_ROW_COUNT`, unique/well-formed/in-pool ids,
                1..600 char reasoning). Input order does not matter.
            out_path: The output **directory** (with ``participant_id``) or a
                full ``.csv`` file path whose stem is the participant ID.
            valid_candidate_ids: The pool's candidate_ids, for the existence
                check and, absent ``pool_size``/``candidates``, the size check.
            candidates: Alternatively, the loaded :class:`Candidate` objects.
            participant_id: The registered participant ID; when given,
                ``out_path`` is treated as a directory. Must be non-empty.
            pool_size: Explicit loaded-pool size for the insufficient-pool check.
            score_decimals: Fixed decimal places for the ``score`` column.

        Returns:
            The absolute path of the written ``.csv`` file.

        Raises:
            InsufficientCandidatesError: The pool has fewer than 100 candidates.
            InvalidOutputPathError: The resolved path is not ``*.csv`` with a
                non-empty stem.
            SubmissionFormatError: The ranked rows cannot yield a clean CSV.
        """
        valid_ids = self._resolve_valid_ids(valid_candidate_ids, candidates)
        effective_pool_size = self._resolve_pool_size(pool_size, valid_ids)

        # Refuse before touching the filesystem.
        if effective_pool_size < REQUIRED_ROW_COUNT:
            raise InsufficientCandidatesError(effective_pool_size)

        final_path = self._resolve_output_path(out_path, participant_id)

        rows = self._build_rows(ranked, valid_ids, score_decimals)
        self._atomic_write(final_path, rows)
        return str(final_path)

    # -- validation / row building -----------------------------------------

    @staticmethod
    def _resolve_valid_ids(
        valid_candidate_ids: Collection[str] | None,
        candidates: Iterable[Candidate] | None,
    ) -> set[str]:
        """Build the set of candidate_ids that exist in the loaded pool."""
        if valid_candidate_ids is not None:
            return set(valid_candidate_ids)
        if candidates is not None:
            return {c.candidate_id for c in candidates}
        raise SubmissionError(
            "Cannot validate candidate-id existence: pass either "
            "'valid_candidate_ids' or 'candidates' from the loaded pool."
        )

    @staticmethod
    def _resolve_pool_size(pool_size: int | None, valid_ids: set[str]) -> int:
        """Determine the loaded-pool size for the insufficient-pool check."""
        if pool_size is not None:
            return pool_size
        return len(valid_ids)

    @staticmethod
    def _resolve_output_path(
        out_path: str | os.PathLike[str],
        participant_id: str | None,
    ) -> Path:
        """Resolve and validate the final ``.csv`` output path."""
        if participant_id is not None:
            stem = participant_id.strip()
            if not stem:
                raise InvalidOutputPathError(
                    "participant_id must be a non-empty registered participant ID."
                )
            final_path = Path(out_path) / f"{stem}.csv"
        else:
            final_path = Path(out_path)

        if final_path.suffix.lower() != ".csv":
            raise InvalidOutputPathError(
                f"Output filename must use a .csv extension: {final_path.name!r}"
            )
        if not final_path.stem:
            raise InvalidOutputPathError(
                "Output filename stem (the registered participant ID) must be non-empty."
            )
        return final_path

    @classmethod
    def _build_rows(
        cls,
        ranked: list[RankedCandidate],
        valid_ids: set[str],
        score_decimals: int,
    ) -> list[tuple[str, int, str, str]]:
        """Validate ``ranked`` and produce rows ordered by ``(-formatted_score, candidate_id)`` with ranks 1..len."""
        if score_decimals < 0:
            raise SubmissionFormatError("score_decimals must be non-negative.")

        count = len(ranked)
        if count != REQUIRED_ROW_COUNT:
            raise SubmissionFormatError(
                f"Submission must have exactly {REQUIRED_ROW_COUNT} data rows; "
                f"got {count}."
            )

        seen_ids: set[str] = set()
        prepared: list[tuple[float, str, str]] = []  # (formatted_score_value, id, reasoning)

        for rc in ranked:
            cid = rc.candidate_id
            if not _CANDIDATE_ID_PATTERN.match(cid):
                raise SubmissionFormatError(
                    f"candidate_id {cid!r} must match ^CAND_[0-9]{{7}}$."
                )
            if cid in seen_ids:
                raise SubmissionFormatError(f"Duplicate candidate_id {cid!r}.")
            seen_ids.add(cid)
            if cid not in valid_ids:
                raise SubmissionFormatError(
                    f"candidate_id {cid!r} does not exist in the loaded pool."
                )

            reasoning = rc.reasoning
            if not (_MIN_REASONING_LEN <= len(reasoning) <= _MAX_REASONING_LEN):
                raise SubmissionFormatError(
                    f"reasoning for {cid!r} must be {_MIN_REASONING_LEN}.."
                    f"{_MAX_REASONING_LEN} characters; got {len(reasoning)}."
                )

            formatted = cls._format_score(rc.score, score_decimals)
            # Compare on the written value so the on-disk column is exact.
            prepared.append((float(formatted), cid, reasoning))

        # Order by written score descending, candidate_id ascending.
        prepared.sort(key=lambda t: (-t[0], t[1]))

        rows: list[tuple[str, int, str, str]] = []
        for index, (score_value, cid, reasoning) in enumerate(prepared):
            rank = index + 1  # plain integer 1..100, no leading zeros
            score_str = cls._format_score(score_value, score_decimals)
            rows.append((cid, rank, score_str, reasoning))
        return rows

    @staticmethod
    def _format_score(score: float, decimals: int) -> str:
        """Format a score as fixed-point decimal, normalizing negative zero."""
        formatted = format(score, f".{decimals}f")
        if float(formatted) == 0.0:
            formatted = format(0.0, f".{decimals}f")
        return formatted

    # -- atomic write -------------------------------------------------------

    @staticmethod
    def _atomic_write(
        final_path: Path,
        rows: list[tuple[str, int, str, str]],
    ) -> None:
        """Write rows to a temp file in the same dir, then ``os.replace`` (atomic)."""
        directory = final_path.parent if str(final_path.parent) else Path(".")
        directory.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(
            dir=str(directory), prefix=".tmp_submission_", suffix=".csv"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(SUBMISSION_HEADER)
                for row in rows:
                    writer.writerow(row)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, final_path)
        except BaseException:
            # Never leave a partial temp file behind on failure/timeout.
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
