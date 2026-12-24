import tempfile
import unittest
from pathlib import Path

from dashboard.adaptive_alerts import AdaptiveAlertMemory


class AdaptiveAlertMemoryTests(unittest.TestCase):
    def test_duplicate_dashboard_reruns_do_not_inflate_evidence(self):
        memory = AdaptiveAlertMemory()
        first = memory.observe(
            event_id="2026-W34-ilaje",
            lga="Ilaje",
            period="2026-W34",
            predicted_cases=4,
            risk_level="Medium",
        )
        second = memory.observe(
            event_id="2026-W34-ilaje",
            lga="Ilaje",
            period="2026-W34",
            predicted_cases=4,
            risk_level="Medium",
        )
        self.assertEqual(first["evidence_count"], 1)
        self.assertEqual(second["evidence_count"], 1)

    def test_high_risk_is_prioritized_without_changing_prediction(self):
        memory = AdaptiveAlertMemory()
        summary = memory.observe(
            event_id="2026-W35-ilaje",
            lga="Ilaje",
            period="2026-W35",
            predicted_cases=9,
            risk_level="High",
        )
        self.assertEqual(summary["recommendation"], "prioritize-review")
        self.assertEqual(memory.assess("Ilaje")["uncertainty"], 1.0)

    def test_unstable_series_is_marked_for_review(self):
        memory = AdaptiveAlertMemory()
        for week, level in enumerate(("Low", "High", "Low"), 1):
            memory.observe(
                event_id=f"2026-W{week:02d}-ondo",
                lga="Ondo",
                period=f"2026-W{week:02d}",
                predicted_cases=1 if level == "Low" else 9,
                risk_level=level,
            )
        self.assertEqual(memory.assess("Ondo")["recommendation"], "review-uncertain")

    def test_snapshot_round_trip(self):
        memory = AdaptiveAlertMemory(limit_per_lga=3)
        memory.observe(
            event_id="2026-W34-akure",
            lga="Akure South",
            period="2026-W34",
            predicted_cases=2,
            risk_level="Low",
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "alerts.json"
            memory.save(path)
            restored = AdaptiveAlertMemory.load(path)
        self.assertEqual(restored.assess("Akure South"), memory.assess("Akure South"))
