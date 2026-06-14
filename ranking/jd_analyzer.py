"""JD_Analyzer: turn the fixed job description into a structured RequirementModel.

Rule-based and curated for the released "Senior AI Engineer -- Founding Team"
role, so extraction is deterministic.
"""

from __future__ import annotations

from ranking.config import MUST_HAVE_LEXICON
from ranking.models import (
    Capability,
    Disqualifier,
    ExperienceBand,
    LocationPreference,
    RelocationAcceptability,
    RequirementModel,
)

# Curated "Things we'd like you to have" nice-to-have capabilities. Names are
# disjoint from the must-have lexicon; keywords
# are lowercase.
NICE_TO_HAVE_LEXICON: tuple[Capability, ...] = (
    Capability(
        name="LLM fine-tuning (LoRA/QLoRA/PEFT)",
        keywords=(
            "fine-tuning",
            "fine tuning",
            "finetuning",
            "lora",
            "qlora",
            "peft",
            "instruction tuning",
            "rlhf",
        ),
    ),
    Capability(
        name="Learning-to-rank",
        keywords=(
            "learning to rank",
            "learning-to-rank",
            "ltr",
            "lambdamart",
            "xgboost ranker",
            "ranknet",
        ),
    ),
    Capability(
        name="HR-tech / marketplace domain",
        keywords=(
            "hr-tech",
            "hr tech",
            "hrtech",
            "recruitment",
            "talent",
            "marketplace",
            "two-sided marketplace",
            "ats",
        ),
    ),
    Capability(
        name="Distributed systems / inference optimization",
        keywords=(
            "distributed systems",
            "distributed",
            "inference optimization",
            "model serving",
            "quantization",
            "onnx",
            "tensorrt",
            "triton",
            "latency optimization",
            "throughput",
        ),
    ),
    Capability(
        name="Open-source contributions",
        keywords=(
            "open source",
            "open-source",
            "oss",
            "maintainer",
            "github contributions",
            "pull request",
            "contributor",
        ),
    ),
)


# Curated "Things we explicitly do NOT want" disqualifying conditions.
DISQUALIFIERS: tuple[Disqualifier, ...] = (
    Disqualifier(
        name="Pure-research-only without production",
        description=(
            "Career is research/academia only with no production engineering "
            "experience shipping systems used by real users."
        ),
        keywords=(
            "research scientist",
            "research only",
            "phd researcher",
            "postdoc",
            "publications only",
            "academia",
        ),
    ),
    Disqualifier(
        name="<12-month LangChain-only AI experience without pre-LLM ML production",
        description=(
            "AI experience is limited to less than 12 months of LangChain/"
            "prompt-glue work with no prior production machine-learning history."
        ),
        keywords=(
            "langchain",
            "prompt engineering",
            "llm wrapper",
            "gpt wrapper",
        ),
    ),
    Disqualifier(
        name="No production code in 18 months",
        description=(
            "No evidence of shipping production code in the most recent 18 "
            "months."
        ),
        keywords=(),
    ),
    Disqualifier(
        name="Career-long services-only",
        description=(
            "Entire career spent at services/consulting companies with no "
            "product-company experience."
        ),
        keywords=(
            "tcs",
            "tata consultancy",
            "infosys",
            "wipro",
            "accenture",
            "cognizant",
            "capgemini",
        ),
    ),
    Disqualifier(
        name="CV/speech/robotics without NLP/IR",
        description=(
            "Primary expertise is computer vision, speech, or robotics with no "
            "natural-language-processing or information-retrieval background."
        ),
        keywords=(
            "computer vision",
            "image classification",
            "object detection",
            "speech recognition",
            "robotics",
            "slam",
            "autonomous",
        ),
    ),
    Disqualifier(
        name="Title-chasing (frequent short tenures)",
        description=(
            "Pattern of switching companies roughly every 1.5 years, suggesting "
            "title-chasing rather than depth."
        ),
        keywords=(),
    ),
)


# ---------------------------------------------------------------------------
# Experience-band construction
# ---------------------------------------------------------------------------
def build_experience_band(
    min_years: int | None,
    max_years: int | None,
) -> ExperienceBand:
    """Build an :class:`ExperienceBand` from parsed min/max year signals.

    A stated bound is recorded exactly; an unstated side stays ``None``
    (unbounded). The band is ``present`` when at least one
    bound is stated, else absent (``present=False``).

    Args:
        min_years: Stated lower bound in years, or ``None`` if unbounded below.
        max_years: Stated upper bound in years, or ``None`` if unbounded above.

    Returns:
        The corresponding :class:`ExperienceBand`.
    """
    present = min_years is not None or max_years is not None
    return ExperienceBand(min_years=min_years, max_years=max_years, present=present)


# ---------------------------------------------------------------------------
# Curated experience band and location preferences (released JD)
# ---------------------------------------------------------------------------
#: "What we mean by 5-9 years": a two-sided band, treated as soft/preferred.
EXPERIENCE_BAND: ExperienceBand = build_experience_band(min_years=5, max_years=9)

#: "On location": preferred Tier-1 Indian cities; relocation accepted.
LOCATION_PREFERENCE: LocationPreference = LocationPreference(
    preferred_cities=frozenset(
        {"Pune", "Noida", "Hyderabad", "Mumbai", "Delhi NCR"}
    ),
    relocation=RelocationAcceptability.ACCEPTED,
    present=True,
)


class JD_Analyzer:
    """Convert the fixed job description into a structured ``RequirementModel`` (curated, deterministic)."""

    def analyze(self, jd_text: str) -> RequirementModel:
        """Produce the curated ``RequirementModel`` for the fixed role.

        Args:
            jd_text: Accepted for interface completeness; the curated model is
                returned deterministically.

        Returns:
            The structured :class:`RequirementModel` for the released JD.
        """
        return RequirementModel(
            must_haves=MUST_HAVE_LEXICON,
            nice_to_haves=NICE_TO_HAVE_LEXICON,
            disqualifiers=DISQUALIFIERS,
            experience_band=EXPERIENCE_BAND,
            location=LOCATION_PREFERENCE,
            prefers_product_over_services=True,
        )


__all__ = [
    "JD_Analyzer",
    "build_experience_band",
    "NICE_TO_HAVE_LEXICON",
    "DISQUALIFIERS",
    "EXPERIENCE_BAND",
    "LOCATION_PREFERENCE",
]
