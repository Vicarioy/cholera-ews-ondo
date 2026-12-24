"""Bounded, explainable alert memory for the cholera dashboard.

This layer never changes the RF-LSTM prediction or its risk category.  It
records what the dashboard showed and returns evidence/uncertainty metadata
that can help a public-health user prioritize review.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from math import sqrt
from pathlib import Path


@dataclass(frozen=True)
class AlertExperience:
    event_id: str
    lga: str
    period: str
    predicted_cases: float
    risk_level: str
    actual_cases: float | None = None
    source: str = "model"
    recorded_at: str = ""


class AdaptiveAlertMemory:
    """Keep recent per-LGA alert history with deterministic summaries."""

    def __init__(self, limit_per_lga: int = 12):
        if type(limit_per_lga) is not int or limit_per_lga < 1:
            raise ValueError("limit_per_lga must be a positive integer")
        self.limit_per_lga = limit_per_lga
        self._events: dict[str, deque[AlertExperience]] = defaultdict(
            lambda: deque(maxlen=limit_per_lga)
        )
        self._event_ids: set[str] = set()

    def observe(
        self,
        *,
        event_id: str,
        lga: str,
        period: str,
        predicted_cases: float,
        risk_level: str,
        actual_cases: float | None = None,
        source: str = "model",
    ) -> dict:
        """Record one prediction and return a non-authoritative explanation."""
        if not event_id or not lga or not period:
            raise ValueError("event_id, lga and period are required")
        if risk_level not in {"Low", "Medium", "High"}:
            raise ValueError("risk_level must be Low, Medium or High")
        if predicted_cases < 0 or (actual_cases is not None and actual_cases < 0):
            raise ValueError("case counts cannot be negative")
        if event_id not in self._event_ids:
            event = AlertExperience(
                event_id=event_id,
                lga=lga,
                period=period,
                predicted_cases=float(predicted_cases),
                risk_level=risk_level,
                actual_cases=None if actual_cases is None else float(actual_cases),
                source=source,
                recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            self._events[lga].append(event)
            self._event_ids.add(event_id)
        return self.assess(lga)

    def assess(self, lga: str) -> dict:
        """Return evidence and uncertainty without modifying risk output."""
        history = list(self._events.get(lga, ()))
        if not history:
            return {
                "evidence_count": 0,
                "uncertainty": 1.0,
                "stability": 0.0,
                "recommendation": "no-history",
            }
        levels = [event.risk_level for event in history]
        current = levels[-1]
        run = 0
        for level in reversed(levels):
            if level != current:
                break
            run += 1
        changes = sum(a != b for a, b in zip(levels, levels[1:]))
        uncertainty = 1 / sqrt(len(history))
        stability = 1 - changes / max(1, len(history) - 1)
        recommendation = "monitor"
        if current == "High" or (current == "Medium" and run >= 2):
            recommendation = "prioritize-review"
        elif changes >= 2:
            recommendation = "review-uncertain"
        return {
            "evidence_count": len(history),
            "uncertainty": round(uncertainty, 4),
            "stability": round(stability, 4),
            "consecutive_periods": run,
            "recommendation": recommendation,
        }

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "limit_per_lga": self.limit_per_lga,
            "events": [asdict(event) for events in self._events.values() for event in events],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "AdaptiveAlertMemory":
        if payload.get("version") != 1 or not isinstance(payload.get("events"), list):
            raise ValueError("Unsupported alert-memory snapshot")
        memory = cls(payload.get("limit_per_lga", 12))
        for raw in payload["events"]:
            event = AlertExperience(**raw)
            memory._events[event.lga].append(event)
            memory._event_ids.add(event.event_id)
        return memory

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AdaptiveAlertMemory":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
