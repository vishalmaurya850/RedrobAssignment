"""CLI entrypoint that runs the deterministic ranking pipeline end-to-end and writes submission.csv."""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import threading
import time
from pathlib import Path

# Memory-guard deps imported best-effort; degrade gracefully if absent.
try:  # pragma: no cover - availability is platform-dependent
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency
    import psutil as _psutil
except ImportError:  # pragma: no cover - psutil not installed
    _psutil = None  # type: ignore[assignment]

# Ensure the project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ranking import precompute as precompute_mod
from ranking.config import CONFIG, RankingConfig
from ranking.fit_scorer import Fit_Scorer
from ranking.honeypot import Honeypot_Detector
from ranking.jd_analyzer import JD_Analyzer
from ranking.loader import Candidate_Loader, LoaderError
from ranking.models import Candidate, RankedCandidate
from ranking.ranker import rank_candidates, to_scored_candidate
from ranking.reasoning import Reasoning_Generator
from ranking.signal_modifier import Signal_Modifier
from ranking.submission_writer import Submission_Writer, SubmissionError

#: Default location of the optional Pre_Computation artifacts.
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / precompute_mod.DEFAULT_ARTIFACTS_DIR

#: Size of the ranked shortlist written to the submission.
TOP_N = 100

#: Wall-clock budget for the Ranking_Step.
MAX_WALL_SECONDS: float = 300.0

#: Peak resident-memory budget for the Ranking_Step. 16 GiB.
MAX_MEMORY_BYTES: int = 16 * 1024**3

#: How often the watchdog samples elapsed time and peak memory.
_MONITOR_POLL_SECONDS: float = 0.5

#: Glob matching the temp artifacts created by Submission_Writer's atomic write.
_TEMP_ARTIFACT_GLOB: str = ".tmp_submission_*.csv"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with exactly two required parameters."""
    parser = argparse.ArgumentParser(
        prog="rank.py",
        description="Rank the top-100 candidates by genuine fit and write submission.csv.",
    )
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to the candidate pool (plain or gzip JSONL).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Path to write the submission CSV file (must end in .csv).",
    )
    return parser


def _validate_input_path(path: str) -> None:
    """Validate the candidate-pool path up front."""
    p = Path(path)
    if not p.exists():
        raise InputPathError(f"candidate pool path does not exist: {path!r}")
    if not p.is_file():
        raise InputPathError(f"candidate pool path is not a file: {path!r}")
    if not os.access(p, os.R_OK):
        raise InputPathError(f"candidate pool path is not readable: {path!r}")


def _load_artifacts(artifacts_dir: Path) -> dict | None:
    """Best-effort load of the optional Pre_Computation artifacts."""
    try:
        return precompute_mod.load_artifact(artifacts_dir)
    except precompute_mod.ArtifactError:
        return None


def _reference_present_date(candidates: list[Candidate]):
    """The pool's most-recent ``last_active_date`` (deterministic present date)."""
    return max(c.redrob_signals.last_active_date for c in candidates)


def run_pipeline(
    candidates_path: str,
    out_path: str,
    *,
    config: RankingConfig = CONFIG,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> str:
    """Run the full ranking pipeline end-to-end and write the submission CSV.

    Args:
        candidates_path: Path to the candidate pool (plain or gzip JSONL).
        out_path: Full output CSV path (``.csv``; its stem is the participant id).
        config: The committed ranking configuration.
        artifacts_dir: Directory holding the optional Pre_Computation artifacts.

    Returns:
        The absolute path of the written submission CSV.
    """
    # Load optional Pre_Computation artifacts (scorers use CONFIG directly).
    _ = _load_artifacts(artifacts_dir)

    load_result = Candidate_Loader().load(candidates_path)
    candidates = load_result.candidates

    # Curated analyzer ignores jd_text, so an empty string is sufficient.
    rm = JD_Analyzer().analyze("")

    reference_present_date = _reference_present_date(candidates)

    # Per-candidate: detect -> score -> behavioral adjustment, composed for the
    # ranker; keep dicts keyed by candidate_id for the reasoning stage.
    detector = Honeypot_Detector(config)
    scorer = Fit_Scorer(config)
    modifier = Signal_Modifier(config)

    candidate_by_id: dict[str, Candidate] = {}
    breakdown_by_id: dict[str, object] = {}
    flags_by_id: dict[str, object] = {}
    scored = []

    for candidate in candidates:
        flags = detector.evaluate(
            candidate, rm, reference_present_date=reference_present_date
        )
        breakdown = scorer.score(candidate, rm, flags)
        bonus = modifier.adjustment(
            candidate.redrob_signals, reference_last_active=reference_present_date
        )
        scored.append(to_scored_candidate(candidate, breakdown, flags, bonus))

        cid = candidate.candidate_id
        candidate_by_id[cid] = candidate
        breakdown_by_id[cid] = breakdown
        flags_by_id[cid] = flags

    ranked = rank_candidates(scored, top_n=TOP_N)

    generator = Reasoning_Generator()
    items = [
        (
            candidate_by_id[rc.candidate_id],
            rm,
            breakdown_by_id[rc.candidate_id],
            flags_by_id[rc.candidate_id],
        )
        for rc in ranked
    ]
    reasonings = generator.generate_unique(items)
    ranked_with_reasoning: list[RankedCandidate] = [
        dataclasses.replace(rc, reasoning=reasoning)
        for rc, reasoning in zip(ranked, reasonings)
    ]

    # ``--out`` is the full .csv path; the writer takes the participant-id stem from it.
    written_path = Submission_Writer().write(
        ranked_with_reasoning,
        out_path,
        valid_candidate_ids=set(candidate_by_id.keys()),
        participant_id=None,
        pool_size=load_result.loaded_count,
    )
    return written_path


# ---------------------------------------------------------------------------
# Compute-budget guards and failure cleanup
# ---------------------------------------------------------------------------


class WallClockExceeded(Exception):
    """The Ranking_Step exceeded the wall-clock budget."""


class MemoryExceeded(Exception):
    """Peak resident memory exceeded the budget."""


def _peak_memory_bytes() -> int | None:
    """Best-effort peak resident-set size of this process in bytes, or ``None``."""
    if _resource is not None:
        ru_maxrss = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux (and most other Unix) reports kilobytes.
        if sys.platform == "darwin":
            return int(ru_maxrss)
        return int(ru_maxrss) * 1024
    if _psutil is not None:
        try:
            return int(_psutil.Process().memory_info().rss)
        except Exception:  # pragma: no cover - psutil edge cases
            return None
    return None


def _list_temp_artifacts(out_dir: Path) -> set[Path]:
    """Return the Submission_Writer temp artifacts currently in ``out_dir``."""
    try:
        return set(out_dir.glob(_TEMP_ARTIFACT_GLOB))
    except OSError:  # pragma: no cover - unreadable directory
        return set()


def _cleanup_run_artifacts(
    out_path: str,
    *,
    out_existed_before: bool,
    pre_existing_temps: set[Path],
) -> None:
    """Remove partial output created by *this* run."""
    out = Path(out_path)
    out_dir = out.parent if str(out.parent) else Path(".")

    for tmp in _list_temp_artifacts(out_dir) - pre_existing_temps:
        try:
            tmp.unlink()
        except OSError:  # pragma: no cover - best-effort cleanup
            pass

    if not out_existed_before and out.exists():
        try:
            out.unlink()
        except OSError:  # pragma: no cover - best-effort cleanup
            pass


def run_pipeline_guarded(
    candidates_path: str,
    out_path: str,
    *,
    config: RankingConfig = CONFIG,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    max_wall_seconds: float = MAX_WALL_SECONDS,
    max_memory_bytes: int = MAX_MEMORY_BYTES,
) -> str:
    """Run :func:`run_pipeline` under the wall-clock and memory guards.

    The pipeline runs in a daemon worker thread while the main thread polls
    elapsed time and peak memory; either budget breach aborts with a typed
    failure and any partial output this run created is removed. The run stays
    CPU-only with no network access.

    Returns:
        The absolute path of the written submission CSV on success.

    Raises:
        WallClockExceeded: the run exceeded ``max_wall_seconds``.
        MemoryExceeded: peak resident memory exceeded ``max_memory_bytes``.
        Exception: whatever :func:`run_pipeline` raised (re-raised verbatim).
    """
    out = Path(out_path)
    out_dir = out.parent if str(out.parent) else Path(".")
    out_existed_before = out.exists()
    pre_existing_temps = _list_temp_artifacts(out_dir)

    def _cleanup() -> None:
        _cleanup_run_artifacts(
            out_path,
            out_existed_before=out_existed_before,
            pre_existing_temps=pre_existing_temps,
        )

    result: dict[str, object] = {}

    def _worker() -> None:
        try:
            result["path"] = run_pipeline(
                candidates_path, out_path, config=config, artifacts_dir=artifacts_dir
            )
        except BaseException as exc:  # noqa: BLE001 - propagated to the main thread
            result["error"] = exc
    worker = threading.Thread(target=_worker, name="Ranking_Step", daemon=True)
    start = time.monotonic()
    worker.start()

    while True:
        worker.join(timeout=_MONITOR_POLL_SECONDS)
        if not worker.is_alive():
            break
        elapsed = time.monotonic() - start
        if elapsed > max_wall_seconds:
            _cleanup()
            raise WallClockExceeded(
                f"Ranking_Step exceeded the {max_wall_seconds:.0f}s wall-clock "
                f"budget (elapsed {elapsed:.0f}s); aborting with no partial output."
            )
        peak = _peak_memory_bytes()
        if peak is not None and peak > max_memory_bytes:
            _cleanup()
            raise MemoryExceeded(
                f"Ranking_Step exceeded the {max_memory_bytes} byte memory budget "
                f"(peak {peak} bytes); aborting with no partial output."
            )

    # Worker finished. Surface any pipeline error first.
    if "error" in result:
        _cleanup()
        raise result["error"]  # type: ignore[misc]

    # Final post-run budget checks (catch a burst that completed between polls).
    elapsed = time.monotonic() - start
    if elapsed > max_wall_seconds:
        _cleanup()
        raise WallClockExceeded(
            f"Ranking_Step exceeded the {max_wall_seconds:.0f}s wall-clock budget "
            f"(elapsed {elapsed:.0f}s); aborting with no partial output."
        )
    peak = _peak_memory_bytes()
    if peak is not None and peak > max_memory_bytes:
        _cleanup()
        raise MemoryExceeded(
            f"Ranking_Step exceeded the {max_memory_bytes} byte memory budget "
            f"(peak {peak} bytes); aborting with no partial output."
        )

    return result["path"]  # type: ignore[return-value]


class InputPathError(Exception):
    """The supplied candidate-pool path is missing or unreadable."""


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code (0 success, non-zero failure)."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        # Validate the input path before producing any output.
        _validate_input_path(args.candidates)
        written = run_pipeline_guarded(args.candidates, args.out)
    except InputPathError as exc:
        print(f"rank.py: error: {exc}", file=sys.stderr)
        return 2
    except WallClockExceeded as exc:
        print(f"rank.py: error: {exc}", file=sys.stderr)
        return 1
    except MemoryExceeded as exc:
        print(f"rank.py: error: {exc}", file=sys.stderr)
        return 1
    except LoaderError as exc:
        print(f"rank.py: error: failed to load candidate pool: {exc}", file=sys.stderr)
        return 1
    except SubmissionError as exc:
        print(f"rank.py: error: failed to write submission: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - any failure must exit non-zero
        print(f"rank.py: error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote submission: {written}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
