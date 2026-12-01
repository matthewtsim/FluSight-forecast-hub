# MTsim-FluCast

## Independent Prophet forecasts

MTsim-FluCast produces 23 quantiles for weekly influenza hospital admissions at FluSight horizons 0–2 across the United States, all 50 states, DC, and Puerto Rico. The script gets the eligible location codes from the hub’s task configuration and fits each series independently, including the national series.

Use Python 3.9 or newer and a Git clone with the hub’s target-data history available.

```sh
python -m pip install 'prophet==1.3.0'
python src/forecast_flucast.py 2026-11-30 > /tmp/2026-12-05-MTsim-FluCast.csv
```

The date argument is the issue date in Eastern time. The forecast uses target data committed by the end of that day and the Saturday ending the forecast week as the reference date. Add `--location 36` to run just New York, or repeat `--location` to run a subset of hub codes.

The admissions cutoff is two weeks before the reference date, matching the pilot’s calibrated leads. For each location, the model blends Prophet’s annual seasonality with two-week admissions growth. It applies the ED adjustment when the latest ED week is at or after the admissions cutoff and both that week and the preceding week have positive shares. Puerto Rico uses the admissions-only forecast where ED data is unavailable.

Quantiles use median-centered log forecast errors from the 2024–25 rolling backtest, calculated separately for each location and lead. The calibration uses archived admissions inputs, revised admissions outcomes, and the same revised ED snapshot as the pilot. Counts are rounded and bounded between zero and the hub’s limit of 0.5% of the location’s population. The script exits with an error if any requested location lacks the admissions observations or calibration errors needed to produce all three horizons.

See the [hub’s local validation instructions](../model-output/README.md#local-forecast-validation) to check a draft CSV.

## Pooled model experiment

The pooled candidate uses one ridge regression across all 53 series and three horizons. It predicts changes in log admissions from local incidence, one- and two-week admissions growth, annual seasonality, and the weekly change in the ED influenza share. The fit learns a separate ED coefficient for each horizon, shares predictor coefficients across locations, and shrinks each location’s intercept toward the shared intercepts. The national forecast uses the national admissions series.

The ED predictor uses the log ratio of the shares from the admissions cutoff week and the preceding week. If either share is missing or zero, the model uses zero ED growth and marks the signal as unavailable. This keeps locations with incomplete ED data, including Puerto Rico, in the forecast. Each replay applies a four-week maturity lag to training outcomes. The 2024–25 interval calibration uses the pre-test ED revision because real-time ED vintages were unavailable for that season. The held-out 2025–26 replay uses archived ED snapshots available by each Monday and scores the same 27 rounds used to evaluate the independent forecasts. An export subset still uses the whole pool for fitting.

```sh
python src/forecast_flucast_pooled.py backtest > /tmp/flucast-pooled-holdout.csv
python src/forecast_flucast_pooled.py backtest --without-ed > /tmp/flucast-pooled-without-ed-holdout.csv
python src/forecast_flucast_pooled.py forecast 2026-11-30 > /tmp/2026-12-05-MTsim-FluCast-pooled.csv
```

Add `--peer-trend` to either command to include the median recent rate growth across other jurisdictions as a predictor. The national row uses the median across all jurisdictions for this predictor.

You can also combine these options on either command:

- `--acceleration` replaces two-week average admissions growth with the difference between the latest and previous weekly log growth rates.
- `--month-indicators` replaces annual sine and cosine with indicators for the target week’s ending month. January is the reference month.
- `--holiday-indicators` adds one indicator for the target week containing U.S. Thanksgiving and a second for the target week containing Christmas or New Year’s Day. Weeks run Sunday through Saturday.
- `--correct-reporting-delay` estimates revisions for each of the three recent admissions inputs separately. It compares past reports with the values available at the forecast origin for weeks at least four weeks old. Each location’s median log revision gets weight `n / (n + 20)`, where `n` is its number of historical comparisons at that lag. The remaining weight goes to the median revision across jurisdictions.

### Interval calibration experiment

The default intervals use the median-centered 2024–25 log errors for each location and horizon. The alternatives divide each absolute log error by the corresponding side of an 80% interval estimated from other 2024–25 target weeks. They learn a width multiplier from those ratios and apply it to the log offset at every quantile. The median forecast stays anchored to the point forecast.

- `--interval-calibration blocked-scale` estimates each reference interval from the other calendar months of the calibration season, then uses the 80th percentile of the resulting error ratios across locations and horizons.
- `--interval-calibration shrunk-blocked-scale` takes the square root of the blocked multiplier, halfway between the original width and the blocked width on the log-multiplier scale.
- `--interval-calibration pooled-scale` uses the same percentile across locations and horizons, with each reference interval estimated from earlier mature target weeks.
- `--interval-calibration horizon-scale` calculates that percentile separately for each horizon.
- `--interval-calibration horizon-tails` uses separate lower and upper multipliers at each horizon, targeting 10% misses on each side of the interval.

```sh
python src/forecast_flucast_pooled.py backtest --holiday-indicators --interval-calibration shrunk-blocked-scale
```

### Pooled negative binomial regression

Use `--negative-binomial --holiday-indicators` with either the forecast or backtest command. This experiment requires SciPy (tested with 1.13.1). It fits observed admission counts with a penalized NB2 likelihood, using log(1 + latest admissions) as an offset. The predictor weights and location adjustments have the same ridge penalty coefficient as the pooled model. The fit estimates one dispersion parameter per horizon. The export uses integer quantiles of the fitted count distribution and the hub population bound. These intervals condition on the fitted parameters.

From a clone with the target-data Git history, run the holiday count model and its ridge comparator with:

```sh
python -m pip install 'prophet==1.3.0' 'scipy==1.13.1'
python src/forecast_flucast_pooled.py backtest --holiday-indicators --negative-binomial > /tmp/flucast-nb-replay.csv
python src/forecast_flucast_pooled.py forecast 2026-11-30 --holiday-indicators --negative-binomial > /tmp/flucast-nb-forecast.csv
python src/forecast_flucast_pooled.py backtest --holiday-indicators --interval-calibration shrunk-blocked-scale > /tmp/flucast-ridge-replay.csv
```

### November 2026 research checkpoint

The rolling replay covers 27 reference dates from November 29, 2025 through May 30, 2026. Each of the 53 locations contributes forecasts at three horizons. Scores below average the 4,293 matched cases. MAE measures the absolute error of the median forecast in admissions. WIS scores all 23 quantiles. Lower is better for both.

| Model | Mean WIS | MAE | 80% interval coverage |
|---|---:|---:|---:|
| Pooled negative binomial with ED and holiday indicators | 96.92 | 150.42 | 75.2% |
| Pooled ridge with ED, holidays, and modest interval adjustment | 100.97 | 152.13 | 79.9% |
| Published FluSight ensemble | 101.62 | 154.00 | 78.9% |

The count model improved WIS over ridge in 47 of 53 locations. December coverage was 55.9%, making coverage during surges the main open issue. Model choices were explored repeatedly on this season. The ensemble comparison matches dates, locations, and horizons, and the ensemble may have used later inputs than the Monday replay. The hub metadata describes the independent Prophet submission model.
