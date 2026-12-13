# Nifty-50 move predictor

**Will a Nifty-50 stock trade more than 2% away from yesterday's close today? Predicted before the market opens.**

For every trading day and every Nifty-50 stock, the model flags the stocks likely to leave the band
`(prev_close × 0.98, prev_close × 1.02)` at any point in the session. It uses only information available
before 09:15: option-implied volatility, realised ranges, turnover and calendar effects.

Results are scored by a precision-weighted metric, `score = sqrt(1 / (0.75/precision + 0.25/recall))`, with a pass bar of precision > 0.60.

| | |
|---|---|
| Model | L2-regularised logistic regression on 18 engineered features, scored in pure Python |
| Validation | Date-grouped 5-fold CV × 5 repeats, walk-forward check, calm-regime stress test for the threshold |
| Held-out result | 41 unseen dates: **precision 0.681, recall 0.203, score 0.654 (pass)** |
| Study | Logistic vs gradient boosting vs random forest vs ensemble; calibration; feature-group ablation; regime tracking |

Built by Prerna Khobragade, November–December 2026. Originally a take-home assignment; extended into the model study below.

## What makes it hard

- **Day-level regimes dominate.** The share of stocks that move ranges from 8% to 94% across days, so the model must read the market's mood, not just each stock's.
- **Only 97 training days.** There are 4,850 rows, but they are highly correlated within a day. Every validation split keeps a whole day together.
- **The test period is calmer.** Moves fall from 43% of rows in training to 34% in test, so a threshold tuned to just clear 60% precision in training would fail. The threshold is therefore chosen under a *stressed precision*: non-moves are re-weighted to the calmer move rate, and the stressed precision must stay ≥ 0.65.

## Features (all known before the open)

| Group | Features |
|---|---|
| Implied volatility | implied daily SD `log(vix/√252)`, `vix` vs its 1-month average, z-score vs the whole F&O universe |
| Realised history | yesterday's range, 5- and 20-day mean range, yesterday's max move, share of the last 20 days with a > 2% move, volume surge |
| Market regime | cross-sectional means/medians of the above, the share of stocks that moved yesterday, interaction terms |
| Calendar | gap since the last session, Monday, monthly F&O expiry week |

Each stock's past realised moves are rebuilt by chaining consecutive pre-open files, without using any labels. Details are in [docs/METHOD.md](docs/METHOD.md).

## Model study

`python study/run_study.py` evaluates every model with the same features, the same date-grouped CV and the same threshold rule. Each model is then scored once on the 41 held-out dates.

| Model | CV AUC | Test AUC | Test precision | Test recall | Test score |
|---|---|---|---|---|---|
| **Logistic regression (submitted)** | **0.714** | **0.707** | 0.681 | **0.203** | **0.654** |
| Random forest | 0.707 | 0.688 | 0.701 | 0.133 | 0.583 |
| Ensemble (mean of three) | 0.708 | 0.694 | 0.750 | 0.098 | 0.530 |
| Gradient boosting | 0.688 | 0.677 | 0.804 | 0.064 | 0.454 |

![Model comparison](study/figures/model_comparison.png)

**The simplest model wins.** With 97 correlated days, the tree models fit day-specific patterns: their probabilities are less reliable at the top end, so meeting the precision floor forces a very high threshold and recall collapses. Strong L2 shrinkage (C = 0.03) on standardised, winsorised features generalises best.

![Precision-recall and calibration](study/figures/pr_calibration.png)

**Calibration shows the regime shift.** On the calmer test dates, every model's observed move rate sits below its predicted probability. This is exactly the shift the stressed-precision threshold was designed to absorb, and it is why the submitted model still clears 0.60 precision.

![Feature ablation](study/figures/ablation.png)

**The feature groups overlap.** Removing any one group costs at most 0.007 AUC because implied and realised volatility carry much of the same information. Removing the calendar group slightly *improves* CV AUC, so it would be the first to drop in a next version.

![Regime tracking](study/figures/regime.png)

**The model reads the day.** On held-out dates, the mean predicted probability tracks the share of stocks that actually moved (r = 0.64), even though no day's own session data is used.

## Run it

```bash
pip install -r requirements.txt
python prepare_user_historical_info.py --out user_historical_info.csv   # calendar features
python train_model.py            # date-grouped CV, threshold selection, writes model.json
python study/run_study.py        # model comparison, ablation, figures
python predict.py --date 20260304 --historical-info data/historical_info \
                  --user-historical-info user_historical_info.csv --out-dir out/
```

`predict.py`, `features.py` and `model.py` need only the Python standard library. `model.json` holds every learned parameter: imputation, clipping, scaling, coefficients and threshold.

**Data:** the pre-open info files and labels were provided with the assignment and are not redistributed here. Place them in `data/` (`historical_info/*.csv`, `train_labels.csv`) and `evaluator/data/` to reproduce the results.

## Next steps

- External pre-open signals: GIFT Nifty, overnight US markets, India VIX, earnings calendar.
- A cross-sectional ranking head that caps the number of flags on calm days.
- Per-regime recalibration (isotonic, fitted on recent days only).
