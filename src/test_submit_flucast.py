"""Regression checks for the production export, independent of CDC snapshots."""

import unittest
from datetime import date
from unittest.mock import patch

import submit_flucast as model


class SubmissionTests(unittest.TestCase):
    def test_upper_scale_and_cap(self):
        # The distance from 0 to log(2**20) scales to log(2**27).
        self.assertEqual(model.widen_upper(2**20 - 1, 0, 10**12), 2**27 - 1)
        self.assertEqual(model.widen_upper(200, 100, 40000), 200)
        self.assertEqual(model.widen_upper(50, 50, 40000), 50)

    @patch.object(model, "forecast_spec", return_value=({"US": 1000000}, None))
    @patch.object(model, "forecast")
    def test_mixed_round_uses_target_month(self, forecast, spec):
        issue = date(2026, 12, 22)
        ref = date(2026, 12, 26)

        def fake(issue, locations, options):
            base = 100 if options.correct_reporting_delay else 50
            return [
                [ref, "US", h, "test", ref + h * model.WEEK, "quantile", q, base + delta]
                for h in range(3) for q, delta in [(0.9, 100), (0.1, -10), (0.5, 0)]
            ]

        forecast.side_effect = fake
        values = [row[-1] for row in model.submission(issue)]
        self.assertEqual(forecast.call_count, 2)
        self.assertEqual(values[:3], [90, 100, model.widen_upper(200, 100, 1000000)])
        self.assertEqual(values[3:], [40, 50, 150] * 2)


if __name__ == "__main__":
    unittest.main()
