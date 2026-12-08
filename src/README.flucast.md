# MTsim-FluCast

## Submission model v0.3

Use Python 3.9+ with NumPy, pandas and SciPy. Prophet is only needed for the independent comparator. The issue date is Eastern time. The model reads Git history as well as files on disk. A research branch with stale CDC data can silently use older inputs.

To reproduce the December 12 draft from the fork, run these commands from the repository root. The temporary clone keeps the research checkout unchanged. For future rounds, fetch the latest CDC history, use its current commit instead of the pinned one and update the dates.

```sh
run=$(mktemp -d)
git clone --local . "$run"
git -C "$run" fetch https://github.com/cdcepi/FluSight-forecast-hub.git main
git -C "$run" checkout --detach 058fdc9b85cf9adfaf50d34054abfef7d709da6c
mkdir -p "$run/src"
cp src/*.py "$run/src/"
python3 "$run/src/submit_flucast.py" 2026-12-08 > "$run/2026-12-12-MTsim-FluCast.csv"
```

Run `python3 -m unittest discover -s src -p 'test_submit_flucast.py'` for local regression checks. Before submitting, compare the generated file with the intended draft and run the [hub validation](../model-output/README.md#local-forecast-validation) on a branch based on current CDC main. Include only the forecast and applicable metadata changes in the CDC pull request.

### December calibration

December target weeks use the reporting-delay fit described below, including its own archived streak history. After streak correction, multiply each upper quantile’s distance from the median on the log(1 + count) scale by 1.35, transform back, round and cap. Other target months use the original fit, including in mixed rounds. The multiplier minimized December 2025 WIS on the tested grid and improved December 2024 WIS over 1.20. Both seasons informed selection. The earlier replay used revised ED data.

Across 477 December 2024 cases, WIS fell from 120.87 at 1.20 to 116.29 at 1.35. Across 583 December 2025 cases it fell from 132.63 to 131.73. Lower is better. The [calibration scores](../reports/calibration/sweep.csv) include national, jurisdiction, horizon and week breakdowns. C80 and C95 are percent coverage. The grid covered 1.00 through 2.00 in steps of 0.05. December 2024 favored the upper boundary, which performed poorly in 2025. The selected value is a compromise. It leaves medians and lower quantiles unchanged relative to the same reporting-delay fit.

## Research models

The underlying model is a standalone pooled negative binomial regression. It uses admissions, emergency department (ED) influenza activity, calendar effects, historical surge flags, and a correction based on three shrinking nowcast errors. The independent Prophet forecast and pooled ridge forecast are earlier comparators.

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

The pooled ridge comparator uses one ridge regression across all 53 series and three horizons. It predicts changes in log admissions from local incidence, one- and two-week admissions growth, annual seasonality, and the weekly change in the ED influenza share. The fit learns a separate ED coefficient for each horizon, shares predictor coefficients across locations, and shrinks each location’s intercept toward the shared intercepts. The national forecast uses the national admissions series.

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
- `--holiday-indicators` adds a Christmas/New Year indicator. The ridge specification also includes U.S. Thanksgiving. Weeks run Sunday through Saturday.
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

The basic count specification uses one-week admissions growth and a Christmas/New Year indicator. Optional predictors include:

- `--ed-level` uses the latest available cutoff-week flu share in ED visits, transformed as log(1 + percentage), plus an availability indicator.
- `--ed-interaction growth` adds the product of ED growth and one-week admissions growth. `--ed-interaction level` includes ED level and its product with one-week admissions growth.
- `--pre-christmas-week` flags the target week immediately preceding the week containing Christmas.
- `--admissions-norm level|cv|both` adds location-specific historical ranks to the mean forecast. Level ranks the latest weekly admissions count. CV ranks the standard deviation of the last four weekly counts divided by their mean (population standard deviation). Each rank compares the current value with the same location around 52, 104, and 156 weeks earlier, including three weeks on either side, using the admissions archive available at forecast time. Ties get their midpoint. Each input includes an availability flag. At least seven historical values are required, and a missing week or zero mean makes a four-week CV unavailable.

The `growth-cv` and `growth-sd` modes use the same historical ranking for the last four weekly changes in log(1 + admissions). Growth SD is their population standard deviation. Growth CV divides that SD by the absolute mean change and is unavailable when mean growth is zero. Both require five consecutive weekly counts.

In the 2025–26 rolling replay, adding both ranks to the negative binomial model with holiday indicators moved mean WIS from 96.86 to 104.17 overall and from 180.90 to 176.19 for December targets. With the pre-Christmas indicator also included, the corresponding December scores were 149.48 and 150.40. The historical ranks remain optional.

### Current standalone model

```sh
python src/forecast_flucast_pooled.py backtest --negative-binomial --holiday-indicators \
  --pre-christmas-week --two-weeks-before-christmas --surge-flags --volatility-dispersion \
  --shrinking-streak-correction \
  > /tmp/flucast-standalone-backtest.csv
python src/forecast_flucast_pooled.py forecast 2026-11-16 --negative-binomial --holiday-indicators \
  --pre-christmas-week --two-weeks-before-christmas --surge-flags --volatility-dispersion \
  --shrinking-streak-correction \
  > /tmp/flucast-standalone-draft.csv
```

The surge flags compare positive four-week admissions growth with pooled jurisdiction history within three weeks of the same time of year. The flag requires a rank of at least 90% and a rank of at least 90% in 80% of resamples of whole historical seasons. Two inputs distinguish whether admissions rose or fell in the latest week.

Volatility is the population standard deviation of four consecutive weekly changes in log(1 + admissions). An incomplete five-week window uses zero. The model standardizes volatility from training data and fits a regularized slope for each horizon. With NB2 variance equal to `mean + mean² / size`, the fitted log size is a horizon intercept plus its volatility slope times standardized volatility. The model fits the mean and dispersion jointly, so refitting can change point forecasts too.

Across the 4,293 matched 2025–26 forecasts, volatility-dependent dispersion reduced WIS from 86.22 to 83.72 and median forecast MAE from 133.06 to 130.18. December 2025 WIS was 141.75 without the change and 141.84 with it. In the December 2024 check it rose from 114.47 to 118.41.

#### Shrinking-streak correction

For each location, compare the three latest available admissions counts ending at the model cutoff with the corresponding archived base-model horizon-0 medians. Each error is `log(1 + observed) - log(1 + base median)`. The correction applies when all three errors have the same sign and strictly decrease in absolute size from oldest to newest. Missing weeks prevent the rule from firing.

For each horizon, fit a ridge regression without an intercept from the signed sum of the three errors to the later base-model log error. The penalty is 40. The fit uses outcomes at least four weeks old as of the forecast origin. Historical forecasts are reconstructed from January 2024 using archived inputs. For a triggered forecast, multiply each base quantile plus one by `exp(horizon weight × sum of errors)`, subtract one, then round and apply the population bound.

The rule triggered on 321 of 4,293 forecast cases and reduced overall WIS from 83.72 to 83.24. WIS changed from 141.84 to 138.93 in December and from 198.86 to 198.89 in January. Excluding the U.S. total, WIS changed from 51.04 to 51.07. These estimates come from the replay used to choose the rule.

### Clinical laboratory positivity replay

Pass `--clinical-lab-releases PATH` to add the latest positivity percentage, its weekly percentage-point change, and an availability indicator. Supply an archived FluView Clinical CSV containing `region`, `epiweek`, `release_date`, `total_specimens`, and `percent_positive`. The experiment used initial releases and one-week revisions. Each forecast uses a pair of consecutive observations from the same geography, published by its issue date. The search prioritizes the freshest complete pair, then state, HHS region, and national data. It checks the three most recent completed weeks. Use a release file covering both training and forecast dates.

```sh
python src/forecast_flucast_pooled.py backtest --negative-binomial --holiday-indicators --clinical-lab-releases /tmp/flucast-clinical-releases.csv
```

### Backtest benchmark

The rolling replay covers 27 reference dates from November 29, 2025 through May 30, 2026. Each of the 53 locations contributes forecasts at three horizons. Scores below average the 4,293 matched cases. MAE measures the absolute error of the median forecast in admissions. WIS scores all 23 quantiles. Lower is better for both.

| Model | Mean WIS | MAE | 80% interval coverage |
|---|---:|---:|---:|
| Standalone pooled negative binomial with shrinking-streak correction | 83.24 | 129.41 | 74.9% |
| Standalone pooled negative binomial with surge flags and volatility-dependent dispersion | 83.72 | 130.18 | 75.0% |
| Earlier pooled negative binomial with ED and holiday indicators | 96.92 | 150.42 | 75.2% |
| Pooled ridge with ED, holidays, and modest interval adjustment | 100.97 | 152.13 | 79.9% |
| Published FluSight ensemble | 101.62 | 154.00 | 78.9% |

The standalone model before residual correction covered 66.2% of December outcomes with its 80% interval. Model choices were explored repeatedly on this season. The ensemble comparison matches dates, locations, and horizons. The published ensemble may have used later inputs than the Monday replay.

A research experiment used the previous FluSight ensemble’s forecast growth as an input and scored 80.16 WIS. It depended on other submissions through the published ensemble. The standalone candidate contributes an independent forecast.
