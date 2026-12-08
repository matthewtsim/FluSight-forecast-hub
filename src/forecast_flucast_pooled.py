"""Fit and evaluate an experimental pooled FluCast admissions model."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product
from math import cos, expm1, log, log1p, pi, sin, sqrt
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

import numpy as np

from flucast_clinical_labs import lab_reading
from forecast_flucast import (
    ADMISSIONS_PATH, CALIBRATION_ED_DATE, CALIBRATION_ED_REVISION, CALIBRATION_END,
    CALIBRATION_START, ED_PATH, LEADS, MAX_POPULATION_FRACTION, MIN_ERRORS, ROOT, TARGET,
    WEEK, hospital_task, quantile, read_series, snapshot, snapshot_as_of, task_values,
)


MATURITY_LAG = 4 * WEEK
RIDGE_PENALTY = 40
MIN_TRAINING_ROWS = 100
RESIDUAL_REPLAY_START = date(2024, 1, 6)
REPLAY_CALIBRATION_DATE = date(2025, 9, 30)


@dataclass(frozen=True)
class ModelOptions:
    peer_trend: bool = False
    use_ed: bool = True
    acceleration: bool = False
    month_indicators: bool = False
    holiday_indicators: bool = False
    interval_calibration: str = "empirical"
    pre_christmas_week: bool = False
    two_weeks_before_christmas: bool = False
    surge_flags: bool = False
    volatility_dispersion: bool = False
    shrinking_streak_correction: bool = False
    clinical_lab_releases: Path = None
    admissions_norm: str = "none"
    ed_level: bool = False
    ed_interaction: str = "none"
    negative_binomial: bool = False
    correct_reporting_delay: bool = False


@dataclass(frozen=True)
class CalibrationError:
    origin: date
    target: date
    value: float


def calendar_features(target, options):
    features = ()
    if options.month_indicators:
        # January is the reference month.
        features += tuple(float(target.month == month) for month in range(2, 13))
    if options.holiday_indicators:
        week_start = target - timedelta(days=6)
        nov_first = date(target.year, 11, 1)
        thanksgiving = nov_first + timedelta(days=(3 - nov_first.weekday()) % 7 + 21)
        christmas = date(week_start.year, 12, 25)
        new_year = date(target.year, 1, 1)
        if not options.negative_binomial:
            features += (float(week_start <= thanksgiving <= target),)
        features += (float(week_start <= christmas <= target or week_start <= new_year <= target),)
    if options.pre_christmas_week:
        # Christmas falls in the following Sunday–Saturday week.
        christmas = date(target.year, 12, 25)
        features += (float(target < christmas <= target + WEEK),)
    if options.two_weeks_before_christmas:
        christmas = date(target.year, 12, 25)
        features += (float(target + WEEK < christmas <= target + 2 * WEEK),)
    return features


def four_week_cv(counts, end):
    values = [counts.get(end - i * WEEK) for i in range(4)]
    if None in values or sum(values) == 0:
        return None
    average = sum(values) / 4
    return sqrt(sum((value - average) ** 2 for value in values) / 4) / average


def four_week_growth_variability(counts, end, mode):
    values = [counts.get(end - i * WEEK) for i in range(5)]
    if None in values:
        return None
    levels = [log1p(value) for value in values]
    growth = [current - previous for current, previous in zip(levels, levels[1:])]
    average = (levels[0] - levels[-1]) / 4
    sd = sqrt(sum((value - average) ** 2 for value in growth) / 4)
    if mode == "growth-sd":
        return sd
    return sd / abs(average) if average else None


def historical_rank(value, historical):
    sample = [x for x in historical if x is not None]
    if value is None or len(sample) < 7:
        return (0.0, 0.0)
    # Center the percentile at zero, giving ties their midrank.
    rank = sum((x < value) + 0.5 * (x == value) for x in sample) / len(sample)
    return (2 * rank - 1, 1.0)


def admissions_norms(counts, origin, mode):
    comparison_weeks = [origin - (52 * year + shift) * WEEK
                        for year in (1, 2, 3) for shift in range(-3, 4)]
    features = ()
    if mode in ("level", "both"):
        features += historical_rank(counts[origin], (counts.get(t) for t in comparison_weeks))
    if mode in ("cv", "both"):
        features += historical_rank(four_week_cv(counts, origin),
                                    (four_week_cv(counts, t) for t in comparison_weeks))
    if mode in ("growth-cv", "growth-sd"):
        features += historical_rank(
            four_week_growth_variability(counts, origin, mode),
            (four_week_growth_variability(counts, t, mode) for t in comparison_weeks),
        )
    return features


def four_week_growth(counts, end):
    start = end - 4 * WEEK
    if start in counts and end in counts:
        return log1p(counts[end]) - log1p(counts[start])
    return None


def historical_surge_blocks(series, origin, populations):
    blocks = []
    for year in (1, 2, 3):
        weeks = [origin - (52 * year + shift) * WEEK for shift in range(-3, 4)]
        block = [growth for loc in populations if loc != "US" for week in weeks
                 if (growth := four_week_growth(series.get(loc, {}), week)) is not None]
        if block:
            blocks.append(block)
    return blocks


def surge_flag(growth, blocks):
    if growth is None or growth <= 0 or len(blocks) < 2:
        return False
    ranks = [mean((value < growth) + 0.5 * (value == growth) for value in block)
             for block in blocks]
    if mean(ranks) < 0.9:
        return False
    return mean(mean(draw) >= 0.9 for draw in product(ranks, repeat=len(ranks))) >= 0.8


def predictors(series, origin, populations, options, ed, issue=None):
    local = {}
    growth_by_location = {}
    needs_two_weeks = not options.negative_binomial or options.acceleration or options.peer_trend
    for location, population in populations.items():
        counts = series.get(location, {})
        if not all(origin - lag * WEEK in counts for lag in range(3 if needs_two_weeks else 2)):
            continue
        latest, previous = counts[origin], counts[origin - WEEK]
        earlier = counts.get(origin - 2 * WEEK, previous)
        level = log1p(latest)
        rate = 100_000 / population
        local[location] = (
            level,
            log1p(latest * rate),
            level - log1p(previous),
            (level - log1p(earlier)) / 2,
        )
        if options.peer_trend and location != "US":
            growth_by_location[location] = (log1p(latest * rate) - log1p(earlier * rate)) / 2

    surge_blocks = historical_surge_blocks(series, origin, populations) if options.surge_flags else ()
    angle = 2 * pi * origin.toordinal() / 365.2425
    for location, (level, rate, growth_one, growth_two) in local.items():
        trend = 2 * (growth_one - growth_two) if options.acceleration else growth_two
        features = (rate, growth_one)
        if not options.negative_binomial or options.acceleration:
            features += (trend,)
        if not options.month_indicators:
            features += (sin(angle), cos(angle))
        if ed is not None:
            shares = ed.get(location, {})
            latest = shares.get(origin, 0)
            previous = shares.get(origin - WEEK, 0)
            available = latest > 0 and previous > 0
            ed_growth = log(latest / previous) if available else 0.0
            features += (ed_growth, float(available))
            if options.ed_level or options.ed_interaction == "level":
                ed_level = log1p(100 * latest)
                features += (ed_level, float(origin in shares))
            if options.ed_interaction == "growth":
                features += (ed_growth * growth_one,)
            elif options.ed_interaction == "level":
                features += (ed_level * growth_one,)
        if options.peer_trend:
            peers = [growth for peer, growth in growth_by_location.items() if peer != location]
            if not peers:
                raise ValueError(f"No peer admissions data for {location} on {origin}.")
            features += (median(peers),)
        if options.clinical_lab_releases:
            positivity, change, region = lab_reading(
                location, issue, options.clinical_lab_releases, ROOT / "auxiliary-data/locations.csv")
            features += (positivity, change, float(region is not None))
        if options.admissions_norm != "none":
            features += admissions_norms(series[location], origin, options.admissions_norm)
        if options.surge_flags:
            surge = surge_flag(four_week_growth(series[location], origin), surge_blocks)
            features += (float(surge and growth_one > 0), float(surge and growth_one < 0))
        if options.volatility_dispersion:
            volatility = four_week_growth_variability(series[location], origin, "growth-sd")
            features += (0.0 if volatility is None else volatility,)
        yield location, level, features


def corrected_recent_counts(series, origin, archives, populations):
    """Estimate the three admissions inputs using revisions known at this origin."""
    revisions = defaultdict(list)
    pooled = defaultdict(list)
    for past_origin, vintage, _ in archives:
        for lag in range(3):
            week = past_origin - lag * WEEK
            if week > origin - MATURITY_LAG:
                continue
            for loc in populations:
                reported = vintage.get(loc, {}).get(week)
                mature = series.get(loc, {}).get(week)
                if reported is None or mature is None:
                    continue
                change = log1p(mature) - log1p(reported)
                revisions[loc, lag].append(change)
                if loc != "US":
                    pooled[lag].append(change)

    corrected = {loc: dict(series.get(loc, {})) for loc in populations}
    for lag in range(3):
        week = origin - lag * WEEK
        typical = median(pooled[lag]) if pooled[lag] else 0.0
        for loc in populations:
            count = series.get(loc, {}).get(week)
            if count is None:
                continue
            local = revisions[loc, lag]
            weight = len(local) / (len(local) + 20)
            change = typical + weight * (median(local) - typical) if local else typical
            corrected[loc][week] = max(0, expm1(log1p(count) + change))
    return corrected


def archived_inputs(populations, latest_origin, options):
    paths = {}
    for path in (ROOT / "auxiliary-data/target-data-archive").glob("target-hospital-admissions_*.csv"):
        paths[date.fromisoformat(path.stem.rsplit("_", 1)[1])] = (path, "date")
    for path in (ROOT / "weekly-summaries").glob("*/*_flu_target_hospital_admissions_data.csv"):
        paths[date.fromisoformat(path.parent.name)] = (path, "week_ending_date")

    revised_ed = (
        read_series(snapshot(ED_PATH, CALIBRATION_ED_REVISION), value_type=float)
        if options.use_ed else None
    )
    archives = []
    for archive_date, (path, date_column) in sorted(paths.items()):
        origin = archive_date - WEEK
        if origin > latest_origin:
            break
        with path.open(newline="") as file:
            series = read_series(file, date_column=date_column)
        # Match the Monday ED release available in the held-out replay. Before
        # the hub kept ED vintages, use the pre-test revision at the same cutoff.
        issue = origin + timedelta(days=9)
        ed = revised_ed
        if options.use_ed and issue >= CALIBRATION_ED_DATE:
            ed = read_series(snapshot_as_of(ED_PATH, issue), value_type=float)
        counts = corrected_recent_counts(series, origin, archives, populations) if options.correct_reporting_delay else series
        inputs = list(predictors(counts, origin, populations, options, ed, issue))
        archives.append((origin, series, inputs))
    return archives


class InsufficientTrainingData(ValueError):
    pass


class PooledModel:
    def __init__(self, locations, examples, outcomes, origin, options):
        self.locations = {loc: index for index, loc in enumerate(locations)}
        self.options = options
        training = []
        response = []
        offsets = []
        for past_origin, _, inputs in examples:
            if past_origin + LEADS[0] * WEEK > origin - MATURITY_LAG:
                break
            targets = {lead: past_origin + lead * WEEK for lead in LEADS}
            calendar = {lead: calendar_features(target, options) for lead, target in targets.items()}
            for location, level, features in inputs:
                observed = outcomes.get(location, {})
                for lead, target in targets.items():
                    if target <= origin - MATURITY_LAG and target in observed:
                        training.append((lead, location, features + calendar[lead]))
                        response.append(observed[target])
                        offsets.append(level)
        if len(training) < MIN_TRAINING_ROWS:
            raise InsufficientTrainingData(f"Insufficient pooled training data on {origin}.")
        features = np.array([row[2] for row in training])
        self.center = features.mean(axis=0)
        self.scale = features.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.volatility_index = None
        volatility = None
        if options.volatility_dispersion:
            calendar_width = len(calendar_features(origin, options))
            self.volatility_index = len(self.center) - calendar_width - 1
            index = self.volatility_index
            volatility = (features[:, index] - self.center[index]) / self.scale[index]
        design = self.design(training)
        penalty = RIDGE_PENALTY * np.eye(design.shape[1])
        # Leave the shared horizon intercepts unpenalized.
        for index in range(len(LEADS)):
            column = index * (len(self.center) + 1)
            penalty[column, column] = 0
        if options.negative_binomial:
            from flucast_negative_binomial import fit_counts
            fitted = fit_counts(
                design, response, offsets, [lead - LEADS[0] for lead, _, _ in training],
                penalty.diagonal(), volatility,
            )
            self.coefficients, self.sizes = fitted[:2]
            self.volatility_slopes = fitted[2] if options.volatility_dispersion else None
        else:
            changes = [log1p(count) - level for count, level in zip(response, offsets)]
            self.coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ changes)

    def design(self, rows):
        record_count = len(rows)
        width = len(self.center) + 1
        location_start = len(LEADS) * width
        design = np.zeros((record_count, location_start + len(self.locations)))
        common = (np.array([row[2] for row in rows]) - self.center) / self.scale
        # Volatility enters the dispersion fit separately from the count mean.
        if self.volatility_index is not None:
            common[:, self.volatility_index] = 0
        for index, (lead, location, _) in enumerate(rows):
            start = (lead - LEADS[0]) * width
            design[index, start] = 1
            design[index, start + 1:start + width] = common[index]
            design[index, location_start + self.locations[location]] = 1
        return design

    def linear_predictions(self, inputs, origin):
        calendar = {lead: calendar_features(origin + lead * WEEK, self.options) for lead in LEADS}
        rows = [(lead, location, features + calendar[lead])
                for location, _, features in inputs for lead in LEADS]
        changes = self.design(rows) @ self.coefficients
        levels = np.repeat([level for _, level, _ in inputs], len(LEADS))
        return {(location, lead): level
                for (lead, location, _), level in zip(rows, levels + changes)}

    def predict(self, inputs, origin):
        return {key: max(0, round(expm1(level)))
                for key, level in self.linear_predictions(inputs, origin).items()}

    def count_quantiles(self, inputs, origin, quantiles, populations):
        from scipy.stats import nbinom

        volatility = {}
        if self.volatility_slopes is not None:
            index = self.volatility_index
            volatility = {loc: (features[index] - self.center[index]) / self.scale[index]
                          for loc, _, features in inputs}
        predicted = {}
        for (loc, lead), log_mean in self.linear_predictions(inputs, origin).items():
            horizon = lead - LEADS[0]
            size = self.sizes[horizon]
            if self.volatility_slopes is not None:
                log_size = log(size) + self.volatility_slopes[horizon] * volatility[loc]
                size = np.exp(np.clip(log_size, -7, 9))
            probability = size / (size + np.exp(log_mean))
            values = nbinom.ppf(quantiles, size, probability)
            limit = int(populations[loc] * MAX_POPULATION_FRACTION)
            predicted[loc, lead] = np.minimum(values, limit).astype(int).tolist()
        return predicted


def calibrate(archives, populations, truth, options):
    residuals = defaultdict(list)
    for origin, series, inputs in archives:
        if not CALIBRATION_START <= origin <= CALIBRATION_END or not inputs:
            continue
        model = PooledModel(populations, archives, series, origin, options)
        for (location, lead), point in model.predict(inputs, origin).items():
            target = origin + lead * WEEK
            if target in truth.get(location, {}):
                error = log1p(truth[location][target]) - log1p(point)
                residuals[location, lead].append(CalibrationError(origin, target, error))
    errors = {key: sorted(row.value for row in rows) for key, rows in residuals.items()}
    return errors, interval_scales(residuals, options.interval_calibration)


def interval_scales(residuals, method):
    if method == "empirical":
        return dict.fromkeys(LEADS, (1.0, 1.0))
    blocked = method in ("blocked-scale", "shrunk-blocked-scale")
    by_lead = defaultdict(list)
    for (_, lead), rows in residuals.items():
        for row in rows:
            if blocked:
                month = (row.target.year, row.target.month)
                reference = sorted(other.value for other in rows
                                   if (other.target.year, other.target.month) != month)
            else:
                # Replay widths using only earlier, mature target weeks.
                reference = sorted(other.value for other in rows
                                   if other.target <= row.origin - MATURITY_LAG)
            if len(reference) < MIN_ERRORS:
                continue
            center = quantile(reference, 0.5)
            lower = center - quantile(reference, 0.1)
            upper = quantile(reference, 0.9) - center
            if lower > 0 and upper > 0:
                by_lead[lead].append((max(0, -row.value / lower), max(0, row.value / upper)))

    if any(len(by_lead[lead]) < MIN_ERRORS for lead in LEADS):
        raise ValueError("Insufficient historical errors to estimate interval scales.")

    if blocked or method == "pooled-scale":
        ratios = sorted(max(pair) for pairs in by_lead.values() for pair in pairs)
        scale = quantile(ratios, 0.8)
        if method == "shrunk-blocked-scale":
            scale = sqrt(scale)
        return dict.fromkeys(LEADS, (scale, scale))
    if method == "horizon-scale":
        scales = {}
        for lead, pairs in by_lead.items():
            scale = quantile(sorted(max(pair) for pair in pairs), 0.8)
            scales[lead] = (scale, scale)
        return scales
    return {
        lead: (quantile(sorted(lower for lower, _ in pairs), 0.9),
               quantile(sorted(upper for _, upper in pairs), 0.9))
        for lead, pairs in by_lead.items()
    }


def quantile_forecast(point, ordered, quantiles, population, scales):
    center = quantile(ordered, 0.5)
    limit = int(population * MAX_POPULATION_FRACTION)
    point_log = log1p(point)
    if scales == (1.0, 1.0):
        return [min(limit, max(0, round(expm1(point_log + quantile(ordered, q) - center))))
                for q in quantiles]
    values = []
    for q in quantiles:
        offset = quantile(ordered, q) - center
        scale = scales[0] if q < 0.5 else scales[1]
        values.append(min(limit, max(0, round(expm1(point_log + scale * offset)))))
    return values


def forecast_spec(reference):
    task = hospital_task(reference)
    for horizon in range(len(LEADS)):
        if (horizon not in task_values(task, "horizon")
                or str(reference + horizon * WEEK) not in task_values(task, "target_end_date")):
            raise ValueError(f"The hub does not accept all FluCast horizons for {reference}.")
    with (ROOT / "auxiliary-data/locations.csv").open(newline="") as file:
        populations = {row["location"]: int(row["population"]) for row in csv.DictReader(file)}
    allowed = task_values(task, "location")
    quantiles = sorted(task["output_type"]["quantile"]["output_type_id"]["required"])
    return {location: populations[location] for location in allowed}, quantiles


def fit_interval_calibration(archives, populations, options):
    if options.negative_binomial:
        return None
    truth = read_series(snapshot_as_of(ADMISSIONS_PATH, REPLAY_CALIBRATION_DATE))
    return calibrate(archives, populations, truth, options)


def predict_quantiles(model, inputs, origin, quantiles, populations, calibration):
    if calibration is None:
        return model.count_quantiles(inputs, origin, quantiles, populations)
    errors, scales = calibration
    return {
        (loc, lead): quantile_forecast(point, errors[loc, lead], quantiles, populations[loc], scales[lead])
        for (loc, lead), point in model.predict(inputs, origin).items()
        if len(errors.get((loc, lead), ())) >= MIN_ERRORS
    }


class ShrinkingStreakCorrection:
    """Learn a horizon-specific adjustment from earlier base-model forecast errors."""

    def __init__(self, quantiles, populations):
        self.median_index = quantiles.index(0.5)
        self.populations = populations
        self.nowcasts = {}
        self.examples = []

    def advance(self, forecasts, origin, series):
        signals = {}
        for location in {loc for loc, _ in forecasts}:
            counts = series.get(location, {})
            weeks = [origin - lag * WEEK for lag in range(3)]
            if not all(week in counts and (location, week) in self.nowcasts for week in weeks):
                continue
            recent, middle, old = [
                log1p(counts[week]) - log1p(self.nowcasts[location, week]) for week in weeks
            ]
            if recent * middle > 0 and middle * old > 0 and abs(recent) < abs(middle) < abs(old):
                signals[location] = recent + middle + old

        products = defaultdict(list)
        for target, location, lead, signal, base_count in self.examples:
            counts = series.get(location, {})
            if target <= origin - MATURITY_LAG and target in counts:
                residual = log1p(counts[target]) - log1p(base_count)
                products[lead].append((signal * residual, signal * signal))
        weights = {lead: sum(xy for xy, _ in rows) / (RIDGE_PENALTY + sum(xx for _, xx in rows))
                   for lead, rows in products.items()}

        corrected = dict(forecasts)
        for (location, lead), values in forecasts.items():
            target = origin + lead * WEEK
            base_count = values[self.median_index]
            if lead == LEADS[0]:
                self.nowcasts[location, target] = base_count
            if location in signals:
                signal = signals[location]
                self.examples.append((target, location, lead, signal, base_count))
                adjustment = weights.get(lead, 0.0) * signal
                limit = int(self.populations[location] * MAX_POPULATION_FRACTION)
                corrected[location, lead] = [
                    min(limit, max(0, round((count + 1) * np.exp(adjustment) - 1)))
                    for count in values
                ]
        return corrected


def reference_date(issue):
    return issue + timedelta(days=(5 - issue.weekday()) % 7)


def forecast(issue, requested_locations, options):
    reference = reference_date(issue)
    origin = reference - LEADS[0] * WEEK
    if issue < REPLAY_CALIBRATION_DATE:
        raise ValueError(f"Forecasts require an issue date on or after {REPLAY_CALIBRATION_DATE}.")
    populations, quantiles = forecast_spec(reference)
    locations = requested_locations or list(populations)
    if unknown := sorted(set(locations) - populations.keys()):
        raise ValueError(f"Unsupported location codes: {', '.join(unknown)}.")
    series = read_series(snapshot_as_of(ADMISSIONS_PATH, issue))
    archives = archived_inputs(populations, origin - WEEK, options)
    calibration = fit_interval_calibration(archives, populations, options)
    ed = read_series(snapshot_as_of(ED_PATH, issue), value_type=float) if options.use_ed else None
    counts = corrected_recent_counts(series, origin, archives, populations) if options.correct_reporting_delay else series
    inputs = list(predictors(counts, origin, populations, options, ed, issue))
    if missing := sorted(set(locations) - {location for location, _, _ in inputs}):
        raise ValueError(f"Incomplete admissions data for {origin}: {', '.join(missing)}.")
    model = PooledModel(populations, archives, series, origin, options)
    forecasts = predict_quantiles(model, inputs, origin, quantiles, populations, calibration)
    if options.shrinking_streak_correction:
        correction = ShrinkingStreakCorrection(quantiles, populations)
        for past_origin, vintage, past_inputs in archives:
            if past_origin < RESIDUAL_REPLAY_START or not past_inputs:
                continue
            try:
                past_model = PooledModel(populations, archives, vintage, past_origin, options)
            except InsufficientTrainingData:
                continue
            correction.advance(past_model.count_quantiles(past_inputs, past_origin, quantiles, populations),
                               past_origin, vintage)
        forecasts = correction.advance(forecasts, origin, series)
    rows = []
    for location in dict.fromkeys(locations):
        for horizon, lead in enumerate(LEADS):
            key = location, lead
            if key not in forecasts:
                raise ValueError(f"Insufficient calibration errors for {location}, lead {lead}.")
            values = forecasts[key]
            for probability, value in zip(quantiles, values):
                rows.append([reference, location, horizon, TARGET, origin + lead * WEEK,
                             "quantile", probability, value])
    return rows


def backtest(options):
    first_reference, last_reference = date(2025, 11, 29), date(2026, 5, 30)
    populations, quantiles = forecast_spec(first_reference)
    archives = archived_inputs(populations, last_reference - LEADS[0] * WEEK, options)
    calibration = fit_interval_calibration(archives, populations, options)
    truth = read_series((ROOT / ADMISSIONS_PATH).read_text().splitlines())
    lower, center, upper = (quantiles.index(probability) for probability in (0.1, 0.5, 0.9))
    correction = (ShrinkingStreakCorrection(quantiles, populations)
                  if options.shrinking_streak_correction else None)
    for origin, series, inputs in archives:
        reference = origin + LEADS[0] * WEEK
        score_round = first_reference <= reference <= last_reference
        if not score_round and (correction is None or origin < RESIDUAL_REPLAY_START or not inputs):
            continue
        try:
            model = PooledModel(populations, archives, series, origin, options)
        except InsufficientTrainingData:
            if score_round:
                raise
            continue
        forecasts = predict_quantiles(model, inputs, origin, quantiles, populations, calibration)
        if correction is not None:
            forecasts = correction.advance(forecasts, origin, series)
        if not score_round:
            continue
        for (location, lead), values in forecasts.items():
            target = origin + lead * WEEK
            if target not in truth[location]:
                continue
            observed = truth[location][target]
            wis = mean(2 * max(q * (observed - v), (1 - q) * (v - observed))
                       for q, v in zip(quantiles, values))
            yield [reference, location, lead - LEADS[0], target, observed, values[center], wis,
                   int(values[lower] <= observed <= values[upper])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    export = modes.add_parser("forecast", help="Export quantiles for an issue date.")
    export.add_argument("as_of", type=date.fromisoformat)
    export.add_argument("--location", action="append", help="Limit output to specified hub codes.")
    replay = modes.add_parser("backtest", help="Score the 2025–26 archived replay.")
    for mode in (export, replay):
        mode.add_argument("--peer-trend", action="store_true",
                          help="Include recent admissions rate growth in other jurisdictions.")
        mode.add_argument("--without-ed", action="store_true",
                          help="Run the admissions-only comparison.")
        mode.add_argument("--admissions-norm", choices=("none", "level", "cv", "both", "growth-cv", "growth-sd"), default="none",
                          help="Rank admissions level, count CV, or variability in weekly growth against prior seasons.")
        mode.add_argument("--two-weeks-before-christmas", action="store_true",
                          help="Flag the target week two weeks before Christmas week.")
        mode.add_argument("--surge-flags", action="store_true",
                          help="Split unusually high four-week growth by the latest weekly direction.")
        mode.add_argument("--shrinking-streak-correction", action="store_true",
                          help="Adjust count quantiles after three shrinking, same-sign nowcast errors.")
        mode.add_argument("--volatility-dispersion", action="store_true",
                          help="Fit count dispersion by horizon and recent admissions growth volatility.")
        mode.add_argument("--pre-christmas-week", action="store_true",
                          help="Flag the target week immediately before the Christmas week.")
        mode.add_argument("--clinical-lab-releases", type=Path,
                          help="CSV of dated FluView clinical positivity releases.")
        mode.add_argument("--ed-level", action="store_true",
                          help="Include the latest ED flu share and its availability.")
        mode.add_argument("--ed-interaction", choices=("none", "growth", "level"), default="none",
                          help="Interact one-week admissions growth with ED growth or ED level.")
        mode.add_argument("--acceleration", action="store_true",
                          help="Use acceleration in place of two-week average admissions growth.")
        mode.add_argument("--month-indicators", action="store_true",
                          help="Use target-month indicators in place of sine and cosine.")
        mode.add_argument("--holiday-indicators", action="store_true",
                          help="Flag Christmas and New Year target weeks, plus Thanksgiving for ridge.")
        mode.add_argument("--negative-binomial", action="store_true",
                          help="Fit an NB2 count likelihood and export its predictive quantiles.")
        mode.add_argument("--correct-reporting-delay", action="store_true",
                          help="Estimate revisions to the three most recent admissions inputs.")
        mode.add_argument("--interval-calibration",
                          choices=("empirical", "blocked-scale", "shrunk-blocked-scale", "pooled-scale",
                                   "horizon-scale", "horizon-tails"),
                          default="empirical", help="Choose how to scale the log-error quantiles.")
    args = parser.parse_args()
    if args.negative_binomial and args.interval_calibration != "empirical":
        parser.error("Negative binomial forecasts use the fitted count distribution for intervals.")
    if args.without_ed and (args.ed_level or args.ed_interaction != "none"):
        parser.error("ED features require ED inputs.")
    if args.volatility_dispersion and not args.negative_binomial:
        parser.error("Volatility-dependent dispersion requires --negative-binomial.")
    if args.shrinking_streak_correction and not args.negative_binomial:
        parser.error("The shrinking-streak correction requires --negative-binomial.")
    options = ModelOptions(
        shrinking_streak_correction=args.shrinking_streak_correction,
        volatility_dispersion=args.volatility_dispersion,
        surge_flags=args.surge_flags,
        two_weeks_before_christmas=args.two_weeks_before_christmas,
        admissions_norm=args.admissions_norm,
        clinical_lab_releases=args.clinical_lab_releases,
        pre_christmas_week=args.pre_christmas_week,
        ed_level=args.ed_level, ed_interaction=args.ed_interaction,
        negative_binomial=args.negative_binomial,
        peer_trend=args.peer_trend, use_ed=not args.without_ed, acceleration=args.acceleration,
        month_indicators=args.month_indicators, holiday_indicators=args.holiday_indicators,
        interval_calibration=args.interval_calibration,
        correct_reporting_delay=args.correct_reporting_delay,
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    try:
        if args.mode == "forecast":
            rows = forecast(args.as_of, args.location, options)
            writer.writerow(["reference_date", "location", "horizon", "target", "target_end_date",
                             "output_type", "output_type_id", "value"])
        else:
            rows = list(backtest(options))
            writer.writerow(["reference_date", "location", "horizon", "target_end_date",
                             "observed", "forecast", "wis", "covered_80"])
        writer.writerows(rows)
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
