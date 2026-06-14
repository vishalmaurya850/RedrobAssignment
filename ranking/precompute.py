"""Optional, separately runnable Pre_Computation step.

This module builds cached, **offline** artifacts that the Ranking_Step later
consumes (the Fit_Scorer and Honeypot_Detector). Pre_Computation is the only
step permitted to use the network or exceed the 5-minute budget, but
this implementation deliberately works **offline** by building a TF-IDF lexicon
over the must-have capability lexicon and the local candidate corpus. No network
access is required at any point.

The artifact is:

* **Versioned** - it carries an ``artifact_version`` (and the config version when
  available) so the ranking step can verify compatibility before using it.
* **Deterministic** - the same inputs always produce a byte-identical artifact
  (sorted keys, rounded floats, no wall-clock or RNG).
* **Self-contained** - it imports ``ranking.config`` *defensively*; if the config
  module is not yet present, a built-in must-have lexicon is used instead.

Run it as a standalone step (it runs independently of ``rank.py``):

    python -m ranking.precompute --candidates ./India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl
    python precompute.py            # convenience wrapper at the workspace root

Artifacts are written to ``./artifacts`` by default
(e.g. ``artifacts/tfidf_lexicon.v1.json``).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

# ---------------------------------------------------------------------------
# Artifact versioning
# ---------------------------------------------------------------------------
# Bump ARTIFACT_VERSION whenever the artifact structure changes in a way that is
# not backward compatible. The ranking step verifies this value on load.
ARTIFACT_VERSION = 1
ARTIFACT_TYPE = "tfidf_lexicon"
DEFAULT_ARTIFACTS_DIR = "artifacts"

# Number of decimal places IDF values are rounded to. Rounding keeps the written
# artifact byte-identical across platforms (determinism).
_FLOAT_PRECISION = 10

# Tokenizer: lowercase alphanumeric runs, keeping intra-token ``+ # .`` so tokens
# like ``c++``, ``c#`` and ``scikit.learn`` survive as single units.
_TOKEN_PATTERN = r"[a-z0-9]+(?:[+#.][a-z0-9]+)*\+*#*"
_TOKEN_RE = re.compile(_TOKEN_PATTERN)


# ---------------------------------------------------------------------------
# Built-in fallback must-have lexicon (used only when ranking.config is absent)
# ---------------------------------------------------------------------------
# Derived directly from the Requirement_Model for the released
# "Senior AI Engineer - Founding Team" JD. The authoritative lexicon lives in
# ranking.config; this fallback keeps the precompute step runnable on its own.
_BUILTIN_MUST_HAVE_LEXICON: dict[str, tuple[str, ...]] = {
    "production_embeddings_retrieval": (
        "embeddings",
        "embedding",
        "retrieval",
        "semantic search",
        "rag",
        "nearest neighbor",
    ),
    "vector_db_hybrid_search": (
        "vector",
        "vector database",
        "faiss",
        "pinecone",
        "weaviate",
        "milvus",
        "hybrid search",
        "elasticsearch",
    ),
    "strong_python": (
        "python",
        "numpy",
        "pytorch",
        "tensorflow",
        "scikit-learn",
    ),
    "ranking_evaluation": (
        "ranking",
        "ndcg",
        "mrr",
        "map",
        "learning to rank",
        "a/b testing",
        "offline evaluation",
    ),
}

_BUILTIN_CONFIG_VERSION = "builtin-fallback"


# ---------------------------------------------------------------------------
# Defensive configuration access
# ---------------------------------------------------------------------------


def _load_capability_lexicon() -> tuple[dict[str, tuple[str, ...]], str]:
    """Return ``(capability -> keyword tuple, config_version)``.

    Imports ``ranking.config`` defensively. The config module may expose the
    lexicon under one of several reasonable names; we probe for the common ones
    and otherwise fall back to the built-in lexicon so this step is
    self-contained.
    """

    try:
        from ranking import config as _config  # type: ignore
    except Exception:
        return ({k: tuple(v) for k, v in _BUILTIN_MUST_HAVE_LEXICON.items()},
                _BUILTIN_CONFIG_VERSION)

    config_version = str(
        getattr(_config, "CONFIG_VERSION", None)
        or getattr(_config, "VERSION", None)
        or "unknown"
    )

    lexicon: dict[str, tuple[str, ...]] | None = None
    for attr in ("MUST_HAVE_LEXICON", "MUST_HAVE_CAPABILITY_LEXICON",
                 "CAPABILITY_LEXICON", "MUST_HAVES"):
        candidate = getattr(_config, attr, None)
        normalized = _normalize_lexicon(candidate)
        if normalized:
            lexicon = normalized
            break

    if lexicon is None:
        lexicon = {k: tuple(v) for k, v in _BUILTIN_MUST_HAVE_LEXICON.items()}

    return lexicon, config_version


def _normalize_lexicon(value: object) -> dict[str, tuple[str, ...]] | None:
    """Coerce a config lexicon into ``{capability_name: (keyword, ...)}``.

    Accepts either a mapping ``{name: [keywords]}`` or a sequence of capability
    objects exposing ``.name`` and ``.keywords`` (the shape used by
    ``ranking.config.MUST_HAVE_LEXICON``).
    """

    if isinstance(value, dict) and value:
        return {str(k): tuple(str(t) for t in v) for k, v in value.items()}

    if isinstance(value, (list, tuple)) and value:
        result: dict[str, tuple[str, ...]] = {}
        for item in value:
            name = getattr(item, "name", None)
            keywords = getattr(item, "keywords", None)
            if name is None:
                return None
            terms = tuple(str(t) for t in (keywords or ()))
            result[str(name)] = terms
        return result or None

    return None


# ---------------------------------------------------------------------------
# Tokenization and corpus extraction
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercase and split ``text`` into deterministic tokens."""

    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _candidate_documents(record: dict) -> Iterator[str]:
    """Yield the text fields of one candidate record used to build the lexicon."""

    profile = record.get("profile") or {}
    for key in ("headline", "summary", "current_title", "current_industry"):
        value = profile.get(key)
        if isinstance(value, str) and value:
            yield value

    for entry in record.get("career_history") or []:
        if not isinstance(entry, dict):
            continue
        for key in ("title", "description", "industry"):
            value = entry.get(key)
            if isinstance(value, str) and value:
                yield value

    for skill in record.get("skills") or []:
        if isinstance(skill, dict):
            name = skill.get("name")
            if isinstance(name, str) and name:
                yield name


def _open_maybe_gzip(path: Path):
    """Open a file, transparently decompressing gzip (detected by magic bytes)."""

    with open(path, "rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")


def iter_corpus_documents(candidates_path: Path | None,
                          max_docs: int | None = None) -> Iterator[str]:
    """Yield per-candidate concatenated text documents from the candidate corpus.

    Each candidate contributes a single "document" (its joined text fields) so
    document frequency is measured per candidate. If ``candidates_path`` is
    ``None`` or unreadable, nothing is yielded and the caller falls back to the
    capability lexicon alone.
    """

    if candidates_path is None or not candidates_path.exists():
        return

    emitted = 0
    with _open_maybe_gzip(candidates_path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            doc = " ".join(_candidate_documents(record))
            if doc:
                yield doc
                emitted += 1
                if max_docs is not None and emitted >= max_docs:
                    return


# ---------------------------------------------------------------------------
# Artifact construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrecomputeResult:
    """Outcome of a precompute run."""

    artifact_path: Path
    document_count: int
    vocabulary_size: int


def _round(value: float) -> float:
    return round(value, _FLOAT_PRECISION)


def _compute_idf(documents: Iterable[str],
                 lexicon: dict[str, tuple[str, ...]]) -> tuple[dict[str, float], int]:
    """Compute smoothed inverse document frequencies over the documents.

    The capability-keyword terms are always included in the vocabulary (each
    seeded as one synthetic document) so the lexicon is well defined even with an
    empty corpus. Returns ``(idf_by_term, document_count)``.
    """

    doc_freq: Counter[str] = Counter()
    doc_count = 0

    for doc in documents:
        doc_count += 1
        for term in set(tokenize(doc)):
            doc_freq[term] += 1

    # Seed every capability keyword token as one synthetic document so the lexicon
    # always covers the must-have vocabulary, even offline with no corpus.
    for terms in lexicon.values():
        for raw in terms:
            doc_count_increment = set(tokenize(raw))
            for term in doc_count_increment:
                doc_freq[term] += 1
            if doc_count_increment:
                doc_count += 1

    # Smoothed idf: ln((1 + N) / (1 + df)) + 1  -- always positive, deterministic.
    idf = {
        term: _round(math.log((1 + doc_count) / (1 + df)) + 1.0)
        for term, df in doc_freq.items()
    }
    return idf, doc_count


def _capability_keyword_index(
        lexicon: dict[str, tuple[str, ...]]) -> dict[str, list[str]]:
    """Map each capability to the sorted set of tokens that detect it."""

    index: dict[str, list[str]] = {}
    for capability, terms in lexicon.items():
        tokens: set[str] = set()
        for raw in terms:
            tokens.update(tokenize(raw))
        index[capability] = sorted(tokens)
    return index


def build_artifact(candidates_path: Path | None,
                   max_docs: int | None = None) -> dict:
    """Build the in-memory artifact dictionary (deterministic, sorted)."""

    lexicon, config_version = _load_capability_lexicon()

    documents = list(iter_corpus_documents(candidates_path, max_docs=max_docs))
    idf, doc_count = _compute_idf(documents, lexicon)
    capability_keywords = _capability_keyword_index(lexicon)

    # Canonical payload whose hash pins the lexicon content for compatibility
    # verification by the ranking step.
    canonical = json.dumps(
        {"idf": idf, "capability_keywords": capability_keywords},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    checksum = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "config_version": config_version,
        "generated_by": "ranking.precompute",
        "tokenizer": {
            "lowercase": True,
            "pattern": _TOKEN_PATTERN,
        },
        "source": {
            "candidates_path": (str(candidates_path) if candidates_path else None),
            "corpus_documents_used": len(documents),
            "max_docs": max_docs,
        },
        "document_count": doc_count,
        "vocabulary_size": len(idf),
        "capability_keywords": capability_keywords,
        "idf": idf,
        "checksum": checksum,
    }
    return artifact


def _artifact_filename() -> str:
    return f"{ARTIFACT_TYPE}.v{ARTIFACT_VERSION}.json"


def write_artifact(artifact: dict, out_dir: Path) -> Path:
    """Write ``artifact`` deterministically and atomically into ``out_dir``."""

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / _artifact_filename()
    payload = json.dumps(artifact, sort_keys=True, ensure_ascii=True, indent=2)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.write("\n")
    os.replace(tmp_path, out_path)
    return out_path


def precompute(candidates_path: Path | None,
               out_dir: Path,
               max_docs: int | None = None) -> PrecomputeResult:
    """Build and persist the precompute artifact; return a summary."""

    artifact = build_artifact(candidates_path, max_docs=max_docs)
    artifact_path = write_artifact(artifact, out_dir)
    return PrecomputeResult(
        artifact_path=artifact_path,
        document_count=artifact["document_count"],
        vocabulary_size=artifact["vocabulary_size"],
    )


# ---------------------------------------------------------------------------
# Loading / compatibility verification (used by the Ranking_Step)
# ---------------------------------------------------------------------------


class ArtifactError(RuntimeError):
    """Raised when a precompute artifact is missing or incompatible."""


def artifact_path(out_dir: Path | str = DEFAULT_ARTIFACTS_DIR) -> Path:
    """Return the canonical path to the current-version artifact in ``out_dir``."""

    return Path(out_dir) / _artifact_filename()


def load_artifact(out_dir: Path | str = DEFAULT_ARTIFACTS_DIR) -> dict:
    """Load and version-verify the precompute artifact for the ranking step.

    Raises :class:`ArtifactError` if the artifact is missing or its
    ``artifact_version`` does not match the version this code understands.
    """

    path = artifact_path(out_dir)
    if not path.exists():
        raise ArtifactError(
            f"Precompute artifact not found at {path}. "
            f"Run `python -m ranking.precompute` first."
        )
    with open(path, "rt", encoding="utf-8") as handle:
        artifact = json.load(handle)

    version = artifact.get("artifact_version")
    if version != ARTIFACT_VERSION:
        raise ArtifactError(
            f"Incompatible precompute artifact version {version!r}; "
            f"expected {ARTIFACT_VERSION!r}. Re-run the Pre_Computation step."
        )
    return artifact


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_candidates_path() -> Path | None:
    """Best-effort default path to the released candidate corpus."""

    root = Path(__file__).resolve().parents[1]
    # The released dataset folder is named after the challenge and contains the
    # corpus directly. Probe both the flat and (defensively) the nested layout.
    for relative in (
        Path("India_runs_data_and_ai_challenge") / "candidates.jsonl",
        Path("India_runs_data_and_ai_challenge")
        / "India_runs_data_and_ai_challenge" / "candidates.jsonl",
    ):
        candidate = root / relative
        if candidate.exists():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ranking.precompute",
        description=(
            "Offline Pre_Computation step: build a versioned TF-IDF lexicon "
            "artifact consumed by the Ranking_Step. Runs independently of rank.py."
        ),
    )
    parser.add_argument(
        "--candidates",
        type=str,
        default=None,
        help=("Path to the candidate corpus (plain or gzip JSONL). If omitted, "
              "the released dataset is used when present, otherwise the artifact "
              "is built from the capability lexicon alone."),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_ARTIFACTS_DIR,
        help=f"Directory to write artifacts into (default: {DEFAULT_ARTIFACTS_DIR}).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional cap on the number of corpus documents processed.",
    )
    args = parser.parse_args(argv)

    if args.candidates is not None:
        candidates_path: Path | None = Path(args.candidates)
        if not candidates_path.exists():
            print(f"error: candidate corpus not found: {candidates_path}",
                  file=sys.stderr)
            return 2
    else:
        candidates_path = _default_candidates_path()

    result = precompute(
        candidates_path=candidates_path,
        out_dir=Path(args.out_dir),
        max_docs=args.max_docs,
    )

    print(
        "Pre_Computation complete:\n"
        f"  artifact      : {result.artifact_path}\n"
        f"  artifact_ver  : {ARTIFACT_VERSION}\n"
        f"  corpus source : {candidates_path if candidates_path else '(lexicon only)'}\n"
        f"  documents     : {result.document_count}\n"
        f"  vocabulary    : {result.vocabulary_size} terms"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via the CLI
    raise SystemExit(main())
