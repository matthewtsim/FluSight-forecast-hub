"""Export MTsim-FluCast v0.3 using the local CDC data and Git history."""

import argparse
import csv
import sys
from datetime import date
from math import expm1, log1p

from forecast_flucast_pooled import (
    LEADS, MAX_POPULATION_FRACTION, ModelOptions, WEEK, forecast, forecast_spec,
    reference_date,
)

DECEMBER_MULTIPLIER = 1.35
HEADER = (
    "reference_date", "location", "horizon", "target", "target_end_date",
    "output_type", "output_type_id", "value",
)


def widen_upper(value, median, population):
    """Scale the upper distance on the log1p scale and enforce the hub cap."""
    center = log1p(median)
    upper = center + DECEMBER_MULTIPLIER * (log1p(value) - center)
    return min(int(population * MAX_POPULATION_FRACTION), round(expm1(upper)))


def submission(issue):
    reference = reference_date(issue)
    populations, _ = forecast_spec(reference)
    targets = {reference + (lead - LEADS[0]) * WEEK for lead in LEADS}
    result = []

    # A mixed round needs both fits, each with its own historical streak errors.
    for december in sorted({target.month == 12 for target in targets}):
        options = ModelOptions(
            negative_binomial=True,
            holiday_indicators=True,
            pre_christmas_week=True,
            two_weeks_before_christmas=True,
            surge_flags=True,
            volatility_dispersion=True,
            shrinking_streak_correction=True,
            correct_reporting_delay=december,
        )
        rows = forecast(issue, None, options)
        medians = {(loc, end): value for _, loc, _, _, end, _, q, value in rows if q == 0.5}
        for ref, loc, horizon, target, end, kind, q, value in rows:
            if (end.month == 12) != december:
                continue
            if december and q > 0.5:
                value = widen_upper(value, medians[loc, end], populations[loc])
            result.append((ref, loc, horizon, target, end, kind, q, value))
    return sorted(result, key=lambda row: (row[1] != "US", row[1], row[2], row[6]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issue", type=date.fromisoformat)
    rows = submission(parser.parse_args().issue)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)
