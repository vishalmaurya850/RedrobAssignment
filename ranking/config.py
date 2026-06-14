"""Versioned, committed configuration: weights, thresholds, bands, tier order, and lexicon.

Everything here is fixed and versioned (no RNG, no wall-clock read) so runs are
reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ranking.models import Capability

#: Identifies this exact set of constants. Bump on any value change.
CONFIG_VERSION = "ranking-config-v1.0.0"


@dataclass(frozen=True)
class ComponentWeights:
    """Weights for the weighted-sum base score (``title_career`` is highest, sum 1.0)."""

    title_career: float
    skills: float
    experience: float
    education: float
    location: float

    def __post_init__(self) -> None:
        weights = (
            self.title_career,
            self.skills,
            self.experience,
            self.education,
            self.location,
        )
        if any(w < 0.0 for w in weights):
            raise ValueError("Component weights must be non-negative")
        total = sum(weights)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Component weights must sum to 1.0 (got {total})")
        if self.title_career <= max(
            self.skills, self.experience, self.education, self.location
        ):
            raise ValueError(
                "title_career must be the single highest weight (Requirement 3.2)"
            )


# ---------------------------------------------------------------------------
# Disqualifier reserved score band
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DisqualifierBand:
    """A reserved score band sitting strictly below every clean candidate."""

    ceiling: float
    floor: float

    def __post_init__(self) -> None:
        if not self.floor < self.ceiling:
            raise ValueError("Disqualifier band floor must be below its ceiling")


# ---------------------------------------------------------------------------
# Must-have capability lexicon
# ---------------------------------------------------------------------------

# Derived from the released "Senior AI Engineer -- Founding Team" JD. Keywords
# are lowercase; matching is case-insensitive and substring/token based.
MUST_HAVE_LEXICON: tuple[Capability, ...] = (
    Capability(
        name="Production embeddings-based retrieval",
        keywords=(
            "embedding",
            "embeddings",
            "retrieval",
            "rag",
            "semantic search",
            "dense retrieval",
            "sentence-transformers",
            "sentence transformers",
            "nearest neighbor",
            "approximate nearest neighbor",
            "ann",
        ),
    ),
    Capability(
        name="Vector database / hybrid search",
        keywords=(
            "vector database",
            "vector db",
            "vector search",
            "faiss",
            "pinecone",
            "weaviate",
            "milvus",
            "qdrant",
            "elasticsearch",
            "opensearch",
            "hybrid search",
            "bm25",
            "knn",
        ),
    ),
    Capability(
        name="Strong Python engineering",
        keywords=(
            "python",
            "pytorch",
            "tensorflow",
            "numpy",
            "pandas",
            "scikit-learn",
            "fastapi",
        ),
    ),
    Capability(
        name="Ranking & evaluation frameworks",
        keywords=(
            "ranking",
            "learning to rank",
            "learning-to-rank",
            "ltr",
            "ndcg",
            "mrr",
            "map",
            "recommendation",
            "recommender",
            "recsys",
            "a/b testing",
            "ab testing",
            "offline evaluation",
            "online evaluation",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Institution tier ordering (tier_1 > tier_2 > ... > unknown)
# ---------------------------------------------------------------------------

#: Institution tiers from highest to lowest (``unknown`` is the lowest known rank).
INSTITUTION_TIER_ORDER: tuple[str, ...] = (
    "tier_1",
    "tier_2",
    "tier_3",
    "tier_4",
    "unknown",
)

#: Normalized education score per tier, strictly decreasing along
#: INSTITUTION_TIER_ORDER.
INSTITUTION_TIER_SCORES: tuple[tuple[str, float], ...] = (
    ("tier_1", 1.0),
    ("tier_2", 0.75),
    ("tier_3", 0.5),
    ("tier_4", 0.25),
    ("unknown", 0.0),
)


# ---------------------------------------------------------------------------
# Aggregate configuration object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RankingConfig:
    """The single committed, versioned configuration for the whole pipeline."""

    version: str
    weights: ComponentWeights
    max_behavioral_delta: float
    keyword_stuffer_penalty: float
    disqualifier_band: DisqualifierBand
    neutral_component_score: float
    institution_tier_order: tuple[str, ...]
    institution_tier_scores: tuple[tuple[str, float], ...]
    must_have_lexicon: tuple[Capability, ...] = field(default=MUST_HAVE_LEXICON)

    def __post_init__(self) -> None:
        if self.max_behavioral_delta <= 0.0:
            raise ValueError("max_behavioral_delta must be positive")
        if self.keyword_stuffer_penalty <= 0.0:
            raise ValueError("keyword_stuffer_penalty must be positive")
        if not 0.0 <= self.neutral_component_score <= 1.0:
            raise ValueError("neutral_component_score must lie in [0.0, 1.0]")

        # The disqualifier band must sit strictly below the lowest clean score.
        clean_minimum = -self.keyword_stuffer_penalty
        if not self.disqualifier_band.ceiling < clean_minimum:
            raise ValueError(
                "Disqualifier band ceiling must be strictly below the clean "
                f"minimum ({clean_minimum})"
            )

        # Tier order and tier scores must match in the same strictly-decreasing order.
        scored_tiers = tuple(name for name, _ in self.institution_tier_scores)
        if scored_tiers != self.institution_tier_order:
            raise ValueError(
                "institution_tier_scores must cover institution_tier_order in order"
            )
        scores = [score for _, score in self.institution_tier_scores]
        if any(a <= b for a, b in zip(scores, scores[1:])):
            raise ValueError(
                "institution_tier_scores must be strictly decreasing "
                "(tier_1 > tier_2 > ... > unknown)"
            )

    def tier_score(self, tier: str | None) -> float:
        """Return the normalized education score for ``tier`` (unknown/None => lowest)."""
        for name, score in self.institution_tier_scores:
            if name == tier:
                return score
        return dict(self.institution_tier_scores)["unknown"]


# ---------------------------------------------------------------------------
# The committed configuration instance
# ---------------------------------------------------------------------------

#: The single, committed configuration consumed across the pipeline.
CONFIG = RankingConfig(
    version=CONFIG_VERSION,
    weights=ComponentWeights(
        title_career=0.40,  # highest: genuine career evidence dominates
        skills=0.25,
        experience=0.15,
        education=0.10,
        location=0.10,
    ),
    # Max behavioral availability shift.
    max_behavioral_delta=0.10,
    # Keyword-stuffer reduction.
    keyword_stuffer_penalty=0.50,
    # Reserved band below every clean candidate.
    disqualifier_band=DisqualifierBand(ceiling=-1.0, floor=-2.0),
    # Neutral contribution for a scored dimension with no data.
    neutral_component_score=0.5,
    institution_tier_order=INSTITUTION_TIER_ORDER,
    institution_tier_scores=INSTITUTION_TIER_SCORES,
    must_have_lexicon=MUST_HAVE_LEXICON,
)


# ---------------------------------------------------------------------------
# Convenience module-level constants (mirror CONFIG fields for direct import)
# ---------------------------------------------------------------------------

COMPONENT_WEIGHTS = CONFIG.weights
MAX_BEHAVIORAL_DELTA = CONFIG.max_behavioral_delta
KEYWORD_STUFFER_PENALTY = CONFIG.keyword_stuffer_penalty
DISQUALIFIER_BAND = CONFIG.disqualifier_band
NEUTRAL_COMPONENT_SCORE = CONFIG.neutral_component_score


__all__ = [
    "CONFIG_VERSION",
    "ComponentWeights",
    "DisqualifierBand",
    "RankingConfig",
    "MUST_HAVE_LEXICON",
    "INSTITUTION_TIER_ORDER",
    "INSTITUTION_TIER_SCORES",
    "CONFIG",
    "COMPONENT_WEIGHTS",
    "MAX_BEHAVIORAL_DELTA",
    "KEYWORD_STUFFER_PENALTY",
    "DISQUALIFIER_BAND",
    "NEUTRAL_COMPONENT_SCORE",
]
