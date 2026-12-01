"""Issue-date-aware features from archived FluView clinical laboratory releases."""

import csv
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache

HHS_STATES = (
    "ct me ma nh ri vt", "nj ny pr", "de dc md pa va wv", "al fl ga ky ms nc sc tn",
    "il in mi mn oh wi", "ar la nm ok tx", "ia ks mo ne", "co mt nd sd ut wy",
    "az ca hi nv", "ak id or wa",
)


def epiweek(saturday):
    year = (saturday - timedelta(days=3)).year
    jan4 = date(year, 1, 4)
    first_sunday = jan4 - timedelta(days=(jan4.weekday() + 1) % 7)
    return year * 100 + 1 + (saturday - first_sunday).days // 7


@lru_cache(maxsize=2)
def load_releases(path, locations_path):
    with locations_path.open(newline="") as stream:
        places = {r["location"]: r["abbreviation"].lower() for r in csv.DictReader(stream)}
    regions = {state: f"hhs{i}" for i, states in enumerate(HHS_STATES, 1) for state in states.split()}
    geography = {loc: ([state, regions[state], "nat"] if loc != "US" else ["nat"])
                 for loc, state in places.items()}
    records = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["total_specimens"]) > 0 and row["percent_positive"] not in ("", "NA"):
                records[row["region"], int(row["epiweek"])].append(
                    (date.fromisoformat(row["release_date"]), float(row["percent_positive"])))
    return geography, records


def lab_reading(location, issue, path, locations_path):
    geography, records = load_releases(path, locations_path)
    latest_saturday = issue - timedelta(days=(issue.weekday() - 5) % 7)
    for lag in range(3):
        week = latest_saturday - timedelta(weeks=lag)
        for region in geography[location]:
            levels = []
            for endpoint in (week, week - timedelta(weeks=1)):
                available = [r for r in records.get((region, epiweek(endpoint)), ()) if r[0] <= issue]
                if available:
                    levels.append(max(available)[1])
            if len(levels) == 2:
                return levels[0], levels[0] - levels[1], region
    return 0.0, 0.0, None
