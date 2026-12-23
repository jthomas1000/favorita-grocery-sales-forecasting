# Favorita Grocery Sales Forecasting

Forecasting daily store/product-family sales for the Kaggle [Store Sales -
Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
(Favorita) competition. Compares a sliding-window LSTM against XGBoost,
tuned with Optuna, checked with walk-forward backtesting, and pooled
across series. Every claimed improvement gets re-tested before it's
trusted.

A lot of the "improvements" here looked good on a single 80/20 split and
then shrank or reversed once checked with a proper walk-forward backtest.
Those results are included below rather than left out.

## Output screenshots

Captured from a full run of `notebook.ipynb` on September 27, 2026, with the
data loaded from a local copy of the competition files. The result tables below
are from the same run. LSTM training isn't bit-for-bit deterministic on CPU, so
the LSTM numbers move a little from run to run.

**Exploratory view of the top-volume series**

![Store 44 GROCERY I: daily sales, day-of-week, promotion and holiday effects](screenshots/eda_store44_grocery.png)

**Forecast error by model**

![WAPE by model, naive baselines through pooled XGBoost](screenshots/wape_by_model.png)

**Single-series results (store 44, GROCERY I)**

![Notebook output: baselines, tuned LSTM, covariates, XGBoost](screenshots/single_series_results.png)

**Pooling, walk-forward backtest, and ensembling**

![Notebook output: pooled vs independent XGBoost, backtest folds, ensemble comparison](screenshots/pooled_backtest_ensemble_results.png)

**Is the ensemble ranking stable? (Section 17b)**

![Ensemble comparison repeated across 10 LSTM seeds](screenshots/ensemble_seed_check.png)

## Results

**Single series (store 44, product family GROCERY I)**

| Model | WAPE | Note |
|---|---|---|
| Naive: predict yesterday's sales | 26.32% | baseline reference |
| Naive: predict same weekday last week | 17.40% | baseline reference |
| Untuned sliding-window LSTM | 16.42% | hand-set hyperparameters |
| + Optuna tuning (15 trials, seeded) | 15.37% | search: seq length, hidden size, depth, dropout, LR |
| + transactions/promo covariates | 16.06% | worse than without them |
| + corrected holiday flag + earthquake dummy | 15.34% | includes the covariates above; see the correction below |
| + second Fourier harmonic | 14.88% | best LSTM |
| XGBoost, Optuna-tuned, same features | **13.22%** | also much cheaper to train |

**Pooled across 6 top-volume series (one XGBoost model, store/family as categorical features)**

| Setup | Mean WAPE (per-series) | Overall WAPE |
|---|---|---|
| Independent per-series XGBoost, plain features | 13.45% | n/a |
| Pooled XGBoost, plain features | **12.40%** | 12.49% |
| Independent per-series XGBoost, extended features | 13.20% | n/a |
| Pooled XGBoost, extended features | 12.71% | 12.82% |
| Pooled, extended, walk-forward backtest (5 expanding folds) | 12.55% (std 1.30) | n/a |
| Pooled, extended, Optuna-tuned (30 trials, seeded) | n/a | 12.40% |

"Extended" adds the corrected holiday flag, earthquake dummy, transactions
and promo features to the plain set.

**Ensembling (LSTM + XGBoost, single series), fit on the first half of the test period and scored on the second half**

| Method | This run | Mean over 10 LSTM seeds | Std | Times best |
|---|---|---|---|---|
| Naive 50/50 average | 11.41% | 11.50% | 0.20 | 1 of 10 |
| Grid-searched blend weight | 11.33% | 11.38% | 0.08 | 3 of 10 |
| Linear stacker | 11.21% | 11.38% | 0.27 | 6 of 10 |

## Correction: the covariate ablation

Until December 2026 the ablation in notebook Section 10 compared a feature set
with itself. Its "holiday fix only" variant already contained the transactions
and promo features, so the other variants only added duplicate columns. The
notebook now starts from the base features, and the training functions reject
duplicate columns. **Sections 9 to 12, 17 and 17b need a rerun:** the
holiday-fix, harmonic, tuned XGBoost and ensemble numbers above come from the old
feature set. The pooled results don't use the ablation and are unaffected.

## Key findings

**Pooling is the biggest gain that held up.** One XGBoost model trained
across all 6 series beat 6 separate models with the same settings by about one
point of WAPE (12.40% vs 13.45%), with no extra feature engineering.

**The extended feature set didn't transfer to pooling.** It slightly helped
the separate models (13.20% vs 13.45%) but made the pooled model slightly worse
(12.71% vs 12.40%).

**The holiday fix is unproven.** The LSTM with the corrected holiday flag and
earthquake dummy scored 15.34%, against 15.37% for the tuned LSTM without them.
Across 10 seeds the best LSTM setup ranged from 14.69% to 15.95%, so a gap that
small means nothing.

**Walk-forward backtesting mostly held up the single-split numbers.** The
pooled model's 12.71% per-series average compares with 12.55% (std 1.30) across
5 expanding-window folds, so the headline number wasn't just a lucky split.

**No ensembling method reliably wins; the ranking depends on the LSTM run.**
An earlier single run favored the plain 50/50 average. Re-training the LSTM with
10 seeds showed it was best only once. All three methods sit within a few tenths
of a point, so the choice barely matters here.

## Limitations

- **Scores are somewhat optimistic.** Early stopping and Optuna tuning both used
  the same test period the models are scored on, including inside the backtest
  folds. A separate validation period would fix this.
- **Forecasts are one day ahead.** Features include yesterday's actual sales, so
  this is not yet a 16-day forecast like the Kaggle competition asks for.

## What I'd try next

- Rerun the corrected ablation, and add a validation period separate from the
  test period.
- Feature-select per pooled model instead of assuming the single-series
  winning set transfers. Ablate `is_holiday_v2`/`earthquake_shock`
  specifically in the pooled setting rather than carrying them over
  unchanged.
- Extend pooling beyond the top 6 series and check whether the pooling
  gain holds, shrinks, or grows with more (and lower-volume, noisier)
  series in the mix.
- Try quantile/pinball loss for the pooled XGBoost model, since retail
  demand is right-skewed and WAPE alone doesn't say anything about
  calibration.
- Give the linear stacker L2 regularization or more fit data. It won
  most often across seeds but also had the widest spread, which is what
  an unregularized fit on a small window would be expected to do.

## Repo structure

```
favorita-forecasting/
├── README.md
├── requirements.txt
├── notebook.ipynb        # reference run: narrates the analysis, calls into src/
└── src/
    ├── data.py            # data loading, per-series assembly, holiday feature fixes
    ├── features.py        # lag/rolling/Fourier feature engineering, LSTM sequence windows
    ├── models.py           # TunableLSTM, train_eval_lstm, train_eval_xgb
    ├── tuning.py            # Optuna objectives for the LSTM and both XGBoost models
    ├── backtest.py           # walk-forward backtesting, single-series and pooled
    ├── pooling.py             # build a pooled dataframe across series, fit a pooled XGBoost model
    ├── ensemble.py             # naive average, weight grid-search, linear stacker
    └── metrics.py              # WAPE
```

The notebook is a thin narrative layer over `src/`. The actual logic
lives in the package so it's reusable and (in principle) unit-testable
outside the notebook, instead of sitting locked inside one long cell
dump.

## Data

Loaded from a public Hugging Face mirror of the competition data
(`t4tiana/store-sales-time-series-forecasting`), so the notebook runs
without Kaggle credentials. The mirror serves the same `train.csv`,
`stores.csv`, `oil.csv`, `holidays_events.csv`, and `transactions.csv`
as the original competition. Data isn't committed to this repo;
`notebook.ipynb` downloads it directly (see `src/data.py`).

## Setup

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The notebook runs top to bottom in order. Each section builds on
dataframes/results defined in the section before it, matching the
narrative above. LSTM sections use a GPU if one's available and fall
back to CPU otherwise. CPU is noticeably slower but still finishes in a
reasonable time given the short training loops used here.

A note on reproducibility: the XGBoost-based results (pooling,
backtesting, Optuna tuning of XGBoost) use fixed random seeds throughout
and should reproduce closely. The LSTM results can shift by a few tenths
of a percentage point run-to-run despite the fixed seeds, since PyTorch
doesn't guarantee bit-for-bit determinism for every op on every device.
Noting that here rather than presenting single-run LSTM numbers as more
precise than they are.

## License

Code in this repo is available under the MIT License. The dataset
belongs to the original Kaggle competition and its listed sources
(Corporación Favorita); see the competition page for its terms.
