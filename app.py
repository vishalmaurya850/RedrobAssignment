from __future__ import annotations

import csv
import gzip
import io
import json
import sys
import time
from pathlib import Path

import streamlit as st

# Make the project package importable when run from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ranking.config import CONFIG
from ranking.fit_scorer import Fit_Scorer
from ranking.honeypot import Honeypot_Detector
from ranking.jd_analyzer import JD_Analyzer
from ranking.loader import Candidate_Loader, LoaderError
from ranking.models import Candidate
from ranking.ranker import rank_candidates, to_scored_candidate
from ranking.reasoning import Reasoning_Generator
from ranking.signal_modifier import Signal_Modifier

MAX_SAMPLE = 100
SCORE_DECIMALS = 6
GZIP_MAGIC = b"\x1f\x8b"
SAMPLE_PATH = PROJECT_ROOT / "India_runs_data_and_ai_challenge" / "sample_candidates.json"
SUBMISSION_HEADER = ("candidate_id", "rank", "score", "reasoning")


# ---------------------------------------------------------------------------
# Input normalization: accept gzip / JSONL / JSON array / single JSON object
# ---------------------------------------------------------------------------


def _records_from_bytes(raw: bytes) -> list[dict]:
    """Parse uploaded bytes into a list of candidate record dicts.

    Accepts gzip-compressed or plain content, and either JSONL (one object per
    line), a JSON array, or a single JSON object.
    """
    if raw[:2] == GZIP_MAGIC:
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8")

    stripped = text.strip()
    if not stripped:
        return []

    # Try whole-document JSON first (array or single object).
    try:
        doc = json.loads(stripped)
    except json.JSONDecodeError:
        doc = None

    if isinstance(doc, list):
        return [r for r in doc if isinstance(r, dict)]
    if isinstance(doc, dict):
        return [doc]

    # Fall back to JSONL: one JSON object per non-blank line.
    records: list[dict] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def _load_candidates(records: list[dict]) -> tuple[list[Candidate], int]:
    """Validate records through the real Candidate_Loader; returns (candidates, skipped)."""
    jsonl = "\n".join(json.dumps(r) for r in records)
    tmp = PROJECT_ROOT / ".sandbox_sample.jsonl"
    try:
        tmp.write_text(jsonl, encoding="utf-8")
        result = Candidate_Loader().load(str(tmp))
        return result.candidates, result.skipped_count
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Ranking: identical stages to rank.py's run_pipeline
# ---------------------------------------------------------------------------


def _rank(candidates: list[Candidate]) -> tuple[list[tuple], int]:
    """Run the full pipeline on the sample; returns (rows, honeypots_detected).

    ``rows`` are ``(candidate_id, rank, score_str, reasoning)`` for the top
    ``min(100, N)`` candidates.
    """
    rm = JD_Analyzer().analyze("")
    reference_present_date = max(
        c.redrob_signals.last_active_date for c in candidates
    )

    detector = Honeypot_Detector(CONFIG)
    scorer = Fit_Scorer(CONFIG)
    modifier = Signal_Modifier(CONFIG)

    by_id: dict[str, Candidate] = {}
    breakdown_by_id: dict[str, object] = {}
    flags_by_id: dict[str, object] = {}
    scored = []
    honeypots = 0

    for candidate in candidates:
        flags = detector.evaluate(
            candidate, rm, reference_present_date=reference_present_date
        )
        breakdown = scorer.score(candidate, rm, flags)
        bonus = modifier.adjustment(
            candidate.redrob_signals, reference_last_active=reference_present_date
        )
        scored.append(to_scored_candidate(candidate, breakdown, flags, bonus))
        if getattr(flags, "is_honeypot", False):
            honeypots += 1

        cid = candidate.candidate_id
        by_id[cid] = candidate
        breakdown_by_id[cid] = breakdown
        flags_by_id[cid] = flags

    top_n = min(MAX_SAMPLE, len(candidates))
    ranked = rank_candidates(scored, top_n=top_n)

    generator = Reasoning_Generator()
    items = [
        (
            by_id[rc.candidate_id],
            rm,
            breakdown_by_id[rc.candidate_id],
            flags_by_id[rc.candidate_id],
        )
        for rc in ranked
    ]
    reasonings = generator.generate_unique(items)

    rows = [
        (rc.candidate_id, rc.rank, _format_score(rc.score), reasoning)
        for rc, reasoning in zip(ranked, reasonings)
    ]
    return rows, honeypots


def _format_score(score: float) -> str:
    """Fixed-point score string, normalizing negative zero (matches Submission_Writer)."""
    formatted = format(score, f".{SCORE_DECIMALS}f")
    if float(formatted) == 0.0:
        formatted = format(0.0, f".{SCORE_DECIMALS}f")
    return formatted


def _rows_to_csv(rows: list[tuple]) -> str:
    """Serialize rows to the validator's CSV layout."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(SUBMISSION_HEADER)
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Candidate Ranking Sandbox", page_icon="🧭", layout="wide")
    st.title("🧭 Candidate Ranking Sandbox")
    st.caption(
        "Upload a small candidate sample (≤ 100) or use the bundled sample, "
        "then run the ranking system end-to-end to produce a ranked CSV. "
        "CPU-only and deterministic — the same input always yields the same ranking."
    )

    with st.sidebar:
        st.header("Input")
        source = st.radio(
            "Candidate sample source",
            ("Upload a file", "Use bundled sample"),
        )
        st.markdown(
            "**Accepted formats:** JSONL (`.jsonl`), JSON array (`.json`), "
            "or gzip (`.jsonl.gz`). Records must match `candidate_schema.json`."
        )
        st.markdown(f"**Limit:** first **{MAX_SAMPLE}** candidates are ranked.")

    records: list[dict] = []
    origin = ""

    if source == "Upload a file":
        uploaded = st.file_uploader(
            "Candidate sample",
            type=["jsonl", "json", "gz"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            try:
                records = _records_from_bytes(uploaded.getvalue())
                origin = uploaded.name
            except Exception as exc:  # noqa: BLE001 - surface any parse error
                st.error(f"Could not read the uploaded file: {exc}")
                return
    else:
        if SAMPLE_PATH.exists():
            try:
                records = _records_from_bytes(SAMPLE_PATH.read_bytes())
                origin = SAMPLE_PATH.name
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the bundled sample: {exc}")
                return
        else:
            st.warning(f"Bundled sample not found at {SAMPLE_PATH}.")

    if not records:
        st.info("Choose an input source to begin.")
        return

    truncated = len(records) > MAX_SAMPLE
    if truncated:
        st.warning(
            f"Sample has {len(records)} records; ranking the first {MAX_SAMPLE} "
            "to respect the sandbox limit. If you want you can run on your local to compute on full data."
        )
        records = records[:MAX_SAMPLE]

    st.write(f"Loaded **{len(records)}** record(s) from `{origin}`.")

    if not st.button("Run ranking", type="primary"):
        return

    # Validate through the real loader (skips malformed records, counts them).
    try:
        candidates, skipped = _load_candidates(records)
    except LoaderError as exc:
        st.error(f"No valid candidates could be loaded: {exc}")
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load candidates: {exc}")
        return

    if skipped:
        st.warning(f"Skipped {skipped} malformed record(s) that did not match the schema.")

    start = time.monotonic()
    with st.spinner("Ranking candidates…"):
        rows, honeypots = _rank(candidates)
    elapsed = time.monotonic() - start

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Valid candidates", len(candidates))
    col2.metric("Ranked rows", len(rows))
    col3.metric("Honeypots detected", honeypots)
    col4.metric("Compute time", f"{elapsed:.2f}s")

    if elapsed <= 300:
        st.success(f"Completed in {elapsed:.2f}s — within the 5-minute CPU budget.")
    else:  # pragma: no cover - won't happen for <=100 candidates
        st.error(f"Took {elapsed:.2f}s — exceeded the 5-minute budget.")

    st.subheader("Ranked shortlist")
    table = [
        {"candidate_id": cid, "rank": rank, "score": score, "reasoning": reasoning}
        for (cid, rank, score, reasoning) in rows
    ]
    st.dataframe(table, use_container_width=True, hide_index=True)

    csv_text = _rows_to_csv(rows)
    st.download_button(
        "Download ranked CSV",
        data=csv_text,
        file_name="submission.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
