"""Signal_Modifier: bounded, monotonic behavioral availability bonus on top of the base fit score.

Adds a non-negative bonus in ``[0, MAX_BEHAVIORAL_DELTA]`` derived from
``recruiter_response_rate`` and ``last_active_date`` recency (relative to the
pool's most-recent active date, passed in to stay deterministic).
Absent/sentinel signals contribute zero and the
total is clamped so larger pre-behavioral gaps are preserved.
"""

from __future__ import annotations

from datetime import date

from ranking.config import CONFIG, RankingConfig
from ranking.models import RedrobSignals

#: The schema's "no data" sentinel; any signal equal to this is absent.
NO_DATA_SENTINEL: float = -1.0


def _is_present(value: float | None) -> bool:
    """Whether a numeric signal is present (not missing, not sentinel, non-negative)."""
    if value is None:
        return False
    if value <= NO_DATA_SENTINEL:
        return False
    return value >= 0.0


class Signal_Modifier:
    """Applies a bounded, monotonic availability bonus to a base fit score."""

    #: Fixed share of ``MAX_BEHAVIORAL_DELTA`` per signal (non-negative, sum 1.0).
    RESPONSE_WEIGHT: float = 0.5
    RECENCY_WEIGHT: float = 0.5

    def __init__(
        self,
        config: RankingConfig = CONFIG,
        recency_horizon_days: int = 365,
    ) -> None:
        if recency_horizon_days <= 0:
            raise ValueError("recency_horizon_days must be positive")
        if self.RESPONSE_WEIGHT < 0.0 or self.RECENCY_WEIGHT < 0.0:
            raise ValueError("signal weights must be non-negative")
        if abs((self.RESPONSE_WEIGHT + self.RECENCY_WEIGHT) - 1.0) > 1e-9:
            raise ValueError("signal weights must sum to 1.0")
        self._config = config
        self._max_delta = config.max_behavioral_delta
        self._recency_horizon_days = recency_horizon_days

    def _response_score(self, signals: RedrobSignals | None) -> float:
        """Normalized recruiter-response-rate score in ``[0.0, 1.0]`` (0.0 if absent)."""
        if signals is None:
            return 0.0
        rate = getattr(signals, "recruiter_response_rate", None)
        if not _is_present(rate):
            return 0.0
        return min(1.0, max(0.0, float(rate)))

    def _recency_score(
        self,
        signals: RedrobSignals | None,
        reference_last_active: date | None,
    ) -> float:
        """Normalized last-active recency score in ``[0.0, 1.0]``, decaying over the horizon (0.0 if absent)."""
        if signals is None or reference_last_active is None:
            return 0.0
        last_active = getattr(signals, "last_active_date", None)
        if last_active is None:
            return 0.0
        days_since = (reference_last_active - last_active).days
        if days_since <= 0:
            return 1.0
        if days_since >= self._recency_horizon_days:
            return 0.0
        return 1.0 - (days_since / self._recency_horizon_days)

    def adjustment(
        self,
        signals: RedrobSignals | None,
        reference_last_active: date | None,
    ) -> float:
        """Compute the bounded, non-negative availability bonus in ``[0.0, MAX_BEHAVIORAL_DELTA]``."""
        response = self._response_score(signals)
        recency = self._recency_score(signals, reference_last_active)
        bonus = self._max_delta * (
            self.RESPONSE_WEIGHT * response + self.RECENCY_WEIGHT * recency
        )
        # Clamp defensively against floating-point drift.
        return min(self._max_delta, max(0.0, bonus))

    def modify(
        self,
        base: float,
        signals: RedrobSignals | None,
        reference_last_active: date | None,
    ) -> float:
        """Apply the bounded availability bonus to a ``base`` fit score.

        Args:
            base: The pre-behavioral (skills-and-title) match score.
            signals: The candidate's ``redrob_signals``; ``None`` => zero adjustment.
            reference_last_active: The pool's most-recent ``last_active_date``;
                ``None`` => recency contributes zero.

        Returns:
            ``base + adjustment`` where ``adjustment`` lies in
            ``[0.0, MAX_BEHAVIORAL_DELTA]``.
        """
        return base + self.adjustment(signals, reference_last_active)


__all__ = ["Signal_Modifier", "NO_DATA_SENTINEL"]
