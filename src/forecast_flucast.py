"""Write MTsim-FluCast hospital admissions quantiles as a FluSight CSV."""

import argparse
from collections import defaultdict
import csv
from datetime import date, datetime, time, timedelta
import json
import logging
from math import expm1, log, log1p
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ADMISSIONS_PATH = "target-data/target-hospital-admissions.csv"
ED_PATH = "target-data/target-ed-visits-prop.csv"
WEEK = timedelta(weeks=1)
LEADS = (2, 3, 4)
TRAINING_START = date(2022, 8, 1)
CALIBRATION_START = date(2024, 10, 1)
CALIBRATION_END = date(2025, 5, 31)
CALIBRATION_ED_REVISION = "5ed1c873"
CALIBRATION_ED_DATE = date(2025, 9, 24)
MIN_ERRORS = 8
TARGET = "wk inc flu hosp"
EASTERN = ZoneInfo("America/New_York")
# The hub's max_hosp_popn_frac validation limits admission quantiles.
MAX_POPULATION_FRACTION = 0.005


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def snapshot(path, revision):
    return git("show", f"{revision}:{path}").splitlines()


def snapshot_as_of(path, issue):
    cutoff = datetime.combine(issue, time.max, tzinfo=EASTERN).isoformat(timespec="seconds")
    revision = git("log", "-1", f"--before={cutoff}", "--format=%H", "--", path).strip()
    if not revision:
        raise ValueError(f"No committed {path} available on {issue}.")
    return snapshot(path, revision)


def read_series(lines, *, date_column="date", value_type=int):
    series = defaultdict(dict)
    for row in csv.DictReader(lines):
        if row["value"] not in ("", "NA"):
            series[row["location"]][date.fromisoformat(row[date_column])] = value_type(row["value"])
    return series


def task_values(task, name):
    spec = task["task_ids"][name]
    return (spec["required"] or []) + (spec["optional"] or [])


def hospital_task(reference):
    config = json.loads((ROOT / "hub-config/tasks.json").read_text())
    for round_config in config["rounds"]:
        for task in round_config["model_tasks"]:
            if (TARGET in task_values(task, "target")
                    and str(reference) in task_values(task, "reference_date")
                    and "quantile" in task["output_type"]):
                return task
    raise ValueError(f"No hospital admissions quantile task for {reference}.")


def ed_growth(ed, origin, cutoff):
    latest = max((week for week in ed if origin <= week <= cutoff), default=None)
    if latest is None:
        return 0.0
    previous = ed.get(latest - WEEK, 0)
    if previous <= 0 or ed[latest] <= 0:
        return 0.0
    return log(ed[latest] / previous)


def forecast_points(counts, origin, targets, growth):
    from prophet import Prophet

    training = pd.DataFrame(
        [(week, log1p(count)) for week, count in sorted(counts.items())
         if TRAINING_START <= week <= origin],
        columns=["ds", "y"],
    )
    training["ds"] = pd.to_datetime(training["ds"])
    model = Prophet(
        yearly_seasonality=3, weekly_seasonality=False, daily_seasonality=False,
        uncertainty_samples=0,
    )
    model.fit(training, seed=42)
    seasonal = model.predict(pd.DataFrame({"ds": pd.to_datetime(targets)}))["yhat"]

    latest = log1p(counts[origin])
    admissions_growth = (latest - log1p(counts[origin - 2 * WEEK])) / 2
    points = []
    for lead, prediction in zip(LEADS, seasonal):
        weight = 2 ** (-lead / 2)
        seasonal_count = max(0, round(expm1(prediction)))
        trend = max(0, latest + lead * admissions_growth)
        point = round(expm1((1 - weight) * log1p(seasonal_count) + weight * trend))
        points.append(max(0, round(expm1(log1p(point) + growth))))
    return points


def calibration_errors(locations, truth):
    ed = read_series(snapshot(ED_PATH, CALIBRATION_ED_REVISION), value_type=float)
    errors = defaultdict(list)
    origin = CALIBRATION_START + timedelta(days=(5 - CALIBRATION_START.weekday()) % 7)
    while origin <= CALIBRATION_END:
        archive_date = origin + WEEK
        path = ROOT / "weekly-summaries" / str(archive_date) / (
            f"{archive_date}_flu_target_hospital_admissions_data.csv"
        )
        if path.is_file():
            with path.open(newline="") as file:
                archive = read_series(file, date_column="week_ending_date")
            targets = [origin + lead * WEEK for lead in LEADS]
            for location in locations:
                counts = archive[location]
                observed = truth[location]
                if (all(origin - offset * WEEK in counts for offset in range(4))
                        and all(target in observed for target in targets)):
                    growth = ed_growth(ed[location], origin, origin)
                    points = forecast_points(counts, origin, targets, growth)
                    for lead, target, point in zip(LEADS, targets, points):
                        errors[location, lead].append(log1p(observed[target]) - log1p(point))
        origin += WEEK
    return errors


def quantile(ordered, probability):
    position = (len(ordered) - 1) * probability
    index = int(position)
    following = min(index + 1, len(ordered) - 1)
    return ordered[index] + (position - index) * (ordered[following] - ordered[index])


def submission_rows(issue, requested_locations):
    if issue < CALIBRATION_ED_DATE:
        raise ValueError(f"Issue date must be on or after {CALIBRATION_ED_DATE}.")
    reference = issue + timedelta(days=(5 - issue.weekday()) % 7)
    task = hospital_task(reference)
    locations = task_values(task, "location")
    if requested_locations:
        unknown_locations = set(requested_locations) - set(locations)
        if unknown_locations:
            raise ValueError(f"Unsupported location codes: {', '.join(sorted(unknown_locations))}.")
        locations = [location for location in locations if location in requested_locations]
    quantiles = sorted(task["output_type"]["quantile"]["output_type_id"]["required"])
    origin = reference - LEADS[0] * WEEK
    targets = [origin + lead * WEEK for lead in LEADS]
    if not all(horizon in task_values(task, "horizon") and str(target) in task_values(task, "target_end_date")
               for horizon, target in enumerate(targets)):
        raise ValueError(f"The hub does not accept all FluCast horizons for {reference}.")

    with (ROOT / "auxiliary-data/locations.csv").open(newline="") as file:
        populations = {row["location"]: int(row["population"]) for row in csv.DictReader(file)}
    missing_populations = set(locations) - populations.keys()
    if missing_populations:
        raise ValueError(f"Missing populations for: {', '.join(sorted(missing_populations))}.")

    admissions = read_series(snapshot_as_of(ADMISSIONS_PATH, issue))
    missing = [location for location in locations
               if origin not in admissions[location] or origin - 2 * WEEK not in admissions[location]]
    if missing:
        raise ValueError(f"Incomplete admissions data for the cutoff {origin}: {', '.join(missing)}.")
    ed = read_series(snapshot_as_of(ED_PATH, issue), value_type=float)
    errors = calibration_errors(locations, admissions)

    for location in locations:
        max_count = int(populations[location] * MAX_POPULATION_FRACTION)
        growth = ed_growth(ed[location], origin, issue)
        points = forecast_points(admissions[location], origin, targets, growth)
        for horizon, (lead, target, point) in enumerate(zip(LEADS, targets, points)):
            ordered = sorted(errors[location, lead])
            if len(ordered) < MIN_ERRORS:
                raise ValueError(f"Insufficient calibration errors for location {location}, lead {lead}.")
            center = quantile(ordered, 0.5)
            for probability in quantiles:
                offset = quantile(ordered, probability) - center
                value = min(max_count, max(0, round(expm1(log1p(point) + offset))))
                yield [reference, location, horizon, TARGET, target, "quantile", probability, value]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("as_of", type=date.fromisoformat, help="Issue date in YYYY-MM-DD format.")
    parser.add_argument("--location", action="append", help="Limit to specified hub codes (repeatable).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        rows = list(submission_rows(args.as_of, args.location))
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["reference_date", "location", "horizon", "target", "target_end_date",
                     "output_type", "output_type_id", "value"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
