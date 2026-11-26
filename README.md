# Spanish Electricity Load and Price Forecasting

Load and price forecasting with CatBoost and LightGBM, using historical load profiles, calendar features and residual learning. The November 2026 research extension benchmarks the models against published methods on the same Spanish dataset and aligned evaluation protocols.

## Results

| Task | Published-method implementation | Proposed model | Baseline MAE | Proposed MAE | Reduction |
|---|---|---|---:|---:|---:|
| Load, 24-hour output | Native clustered LSTM retrained from author constructors | Weekly-profile residual CatBoost | 1,801.38 MW | 1,510.89 MW | **16.1%** |
| Price, rolling one-hour ahead | Reconstructed CatBoost level model | Relative-change CatBoost | 1.4693 EUR/MWh | 1.2413 EUR/MWh | **15.5%** |

The two rows use separate task-specific protocols and baselines. All figures can be recomputed from the [saved predictions](results/) with `python research/verify_results.py`.

## What changed

- **Load:** learn corrections to a historical weekly load profile instead of predicting each absolute load from scratch. CatBoost and LightGBM candidates use the same author-provided input arrays; validation MAPE selects the final CatBoost model.
- **Price:** predict the change from the latest observed price, expressing historical and published forecast values relative to known anchors. The level baseline and proposed model receive the same 27-input information set and tuning budget.
- **Evaluation:** chronological train/validation/test partitions, checkpoint replay, published-method reconstruction, and paired seven-day block-bootstrap comparisons.

## Run

```bash
pip install -r requirements-research.txt
python research/verify_results.py
```

To retrain the load models:

```bash
python research/download_author_assets.py
python research/load_benchmark.py
# Optional: retrain the authors' three clustered LSTMs (requires TensorFlow)
python research/clustered_lstm.py
```

To retrain price models, obtain the original `energy_dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather), place it in `data/`, then run:

```bash
python research/price_benchmark.py
```

Outputs and caches default to `artifacts/`. Set `FORECAST_WORKDIR` to use another drive; `SPAIN_ENERGY_CSV` overrides the raw CSV location. Full training can take substantially longer than verifying saved predictions.

## Benchmark protocols and references

**Load:** [Short-term Load Forecasting With Clustered Hybrid Models Based On Hour Granularity, SETN 2022](https://doi.org/10.1145/3549737.3549783). Uses the [author assets](https://anonymous.4open.science/r/Short-term-Load-Forecasting-with-LSTM-7870/): 701 training days, 365 validation days, 365 test days, 24 outputs/day. The author inputs use a 48-hour calendar-day shift; the first forecast target is 25 hours after the latest observed load. The released global checkpoint reproduces its notebook MAPE of 6.35741%; the 16.1% comparison instead uses the locally retrained clustered implementation, with MAE 1,801.38 MW. The paper's reported clustered MAPE 5.88% is distinct from this reconstruction's 6.0964%.

**Price:** [Benchmark-aware short-term electricity price forecasting and estimation in Spain, 2026](https://doi.org/10.1515/ijeeps-2026-0275), strict ex-ante Experiment C: 23,664 training / 4,176 validation / 6,960 test samples. The published MAE is 1.461 EUR/MWh; the uniformly tuned local level reconstruction obtains 1.4693. The improvement compares local predictions under the same explicit search budget. Published forecast-field availability follows the paper; the raw dataset has no archival issue timestamps.

The 2018 period was previously explored during development; these are repeated research evaluations under author-aligned protocols. They establish these specific comparisons, not a universal forecasting leaderboard. Full protocols, selection records, exact metrics and confidence intervals are in [results](results/).

## Earlier coursework

`main.py`, `predicted_day.csv`, `data_cleaned.csv` and `question3/` preserve the earlier Gradient Boosting and experimental LSTM coursework. The root `main.py` remains the historical rolling one-hour pipeline; the new research entry points are in `research/`. The older persistence-baseline figures are a separate task and are not the baseline for the results above.

Original coursework: May–June 2025. Research extension and benchmark development: November 2026.

## Structure

```text
research/     Portable training, source-asset download and result verification
results/      Protocols, selection records, metrics and per-sample predictions
docs/         Approved project description
artifacts/    Local downloads, trained models and caches (ignored)
main.py       Earlier rolling one-hour Gradient Boosting implementation
question3/    Earlier experimental LSTM
```

Third-party author code and pretrained weights are downloaded from their source rather than republished here. Source attribution and applicable upstream terms remain with the original authors.
