# Solution Notes — Nifty-50 ">2% Intraday Move" Classifier

**Author:** Prerna Khobragade
**Task:** For each trading day and each Nifty-50 stock, predict before the 09:15 open whether the stock
will trade more than 2% away from its previous close at any point during the day.

---

## 1. Summary

| Item | Choice |
|---|---|
| Model | L2-regularised logistic regression (18 standardised features), scored in pure Python |
| Features | Option-implied volatility, realised ranges and move frequency, volume surge, market-wide regime, calendar |
| Validation | Date-grouped 5-fold cross-validation × 5 repeats on the 97 training dates; chronological walk-forward as a robustness check |
| Threshold | Maximise the official score subject to a *stressed* precision ≥ 0.65 (calm-regime stress test, §5) |
| Decision threshold | P(move) > **0.675** |
| Runtime dependencies | None (Python 3 standard library only) |
| Training dependencies | `numpy`, `scikit-learn` (only for `train_model.py`) |

---

## 2. Repository layout

| File | Purpose |
|---|---|
| `predict.py` | Entry point called by the grader once per date; writes `<date>.predictions.csv` |
| `features.py` | Feature engineering from the open-time info files (standard library only) |
| `model.py` | Applies the logistic model stored in `model.json` (standard library only) |
| `model.json` | Learned parameters: imputation values, winsorisation bounds, scaling, coefficients, threshold |
| `train_model.py` | Builds the training set, runs the validation, chooses the threshold, writes `model.json` |
| `prepare_user_historical_info.py` | Builds `user_historical_info.csv` (calendar features) |
| `user_historical_info.csv` | Calendar features for all 138 dates × 50 stocks |
| `requirements.txt` | Packages needed for re-training |
| `NOTES.md` | This document |

### Reproducing the submission

```bash
python prepare_user_historical_info.py --out user_historical_info.csv   # calendar features
pip install -r requirements.txt                                          # only needed to re-train
python train_model.py                                                    # writes model.json
python evaluator/run_evaluation.py .                                     # practice run (training dates)
python evaluator/run_evaluation.py . --data evaluator/data               # grading run (test dates)
```

---

## 3. Features

All features for day D are computed from the info files dated ≤ D and from `user_historical_info.csv`
rows dated ≤ D, which is exactly what the grader provides. No value from day D's own session is used.

A key observation is that the info files themselves contain past realised prices: the file for day D
holds the previous day's high/low/close (`phi`, `plo`, `pclose`), and the file for the previous trading
day (identified through `vix_asof`) holds the close of the day before that. Combining consecutive files
therefore recovers each stock's realised range and **its realised max move on every past day**, without
any external data and without touching labels.

### 3.1 Stock-level features

| Feature | Definition | Rationale |
|---|---|---|
| `log_ivd` | log(`vix` / √252) — implied daily standard deviation, in % | Options market's own forecast of the day's move |
| `vix_trend` | log(`vix` / `vix_1m`) | Rising implied volatility signals news or stress |
| `vix_z` | `vix_zscore_smooth` | Volatility relative to the whole F&O universe |
| `log_prev_range` | log((`phi` − `plo`) / `pclose`) | Yesterday's realised range |
| `log_rv5`, `log_rv20` | log of the mean range over the last 5 / 20 info files | Short- and medium-term realised volatility (Parkinson-style) |
| `prev_move` | Yesterday's max move from its own previous close, in % | Directly the target quantity for the previous day |
| `move_freq20` | Share of the last ≤ 20 recoverable days on which the stock moved > 2% | Empirical base rate of the stock |
| `log_vol_surge` | log(`pvolume` / `mddv_20`) | Abnormal turnover yesterday (news flow) |

### 3.2 Market-level features (identical for all 50 stocks on a date)

Moves are strongly clustered by day (the daily move rate ranges from 8% to 94% on the training dates),
so the model needs to know the regime of the day, not only the stock.

| Feature | Definition |
|---|---|
| `mkt_log_ivd` | Cross-sectional mean of `log_ivd` |
| `mkt_vix_trend` | Cross-sectional mean of `vix_trend` |
| `mkt_log_prev_range` | Cross-sectional median of `log_prev_range` |
| `mkt_abs_ret` | Cross-sectional median absolute close-to-close return yesterday |
| `mkt_prev_move_rate` | Share of the 50 stocks that moved > 2% yesterday |
| `ivd_x_mkt` | `log_ivd` × `mkt_log_ivd` (interaction) |

### 3.3 Calendar features

| Feature | Source | Definition |
|---|---|---|
| `gap_days` | info file (`vix_asof`) | Calendar days since the previous trading day (weekends, holidays) |
| `is_monday` | `user_historical_info.csv` | First session of the week |
| `is_expiry_week` | `user_historical_info.csv` | Monthly NSE F&O expiry (last Tuesday) within the next 6 days |

`user_historical_info.csv` contains only quantities that are pure functions of the calendar
(weekday, days to monthly expiry, expiry-week and expiry-day flags), so every row dated D is known well
before 09:15 on D. External market data (index levels, global markets) would be a natural extension,
but the environment in which this solution was built had no access to market-data APIs, so all
market information is taken from the official info files.

### 3.4 Missing values

Blank fields and short histories are handled inside the model: each missing feature is replaced by its
training median, and every feature is winsorised at its training 1st/99th percentile before scaling.
`predict.py` therefore always writes a prediction for all 50 stocks.

---

## 4. Model

* **Logistic regression** with L2 penalty (`C = 0.03`, i.e. strong shrinkage) on standardised,
  winsorised features. Strong regularisation was preferred because there are only 97 training dates
  and the day-level regime features are highly correlated.
* Parameters are exported to `model.json`, and `model.py` evaluates the model with the standard
  library, so the grading environment needs no third-party packages.

**Training rows.** In the practice files, 29 training dates have `pclose`, `phi`, `plo` and the VIX
columns blanked because the previous day is a test day. These rows (1,468 of 4,850) are excluded from
fitting, because at grading time every info file is complete and such artificially incomplete rows
would teach the model a pattern that never occurs. Their info files still feed the rolling
history features of later dates. The final model is fitted on **3,382 complete rows**.

**Standardised coefficients of the final model** (positive = higher chance of a > 2% move):

| Feature | Coefficient |
|---|---|
| `vix_z` | +0.295 |
| `move_freq20` | +0.263 |
| `mkt_vix_trend` | +0.175 |
| `log_rv20` | +0.134 |
| `log_ivd` | +0.133 |
| `mkt_log_prev_range` | +0.124 |
| `is_expiry_week` | −0.122 |
| `prev_move` | −0.107 |
| `log_prev_range` | +0.097 |
| `mkt_log_ivd` | +0.094 |
| `log_vol_surge` | +0.079 |
| `log_rv5` | +0.065 |
| `ivd_x_mkt` | −0.064 |
| `vix_trend` | +0.052 |
| `mkt_prev_move_rate` | +0.048 |
| `gap_days` | +0.047 |
| `mkt_abs_ret` | −0.040 |
| `is_monday` | +0.016 |
| intercept | −0.335 |

Implied volatility relative to the market (`vix_z`) and the stock's own recent move frequency are
the strongest signals; rising market-wide implied volatility and a turbulent previous session raise
the probability for every stock on the day. The negative `prev_move` coefficient (given the range
and frequency terms) reflects mild mean reversion after an unusually large single-day move.

---

## 5. Validation and threshold selection (training dates only)

**No test labels, test dates or `evaluator/data/` files are read by `train_model.py`.** All choices
(features, regularisation, threshold) were made on the 97 training dates.

### 5.1 Validation scheme

* **Date-grouped 5-fold cross-validation, repeated 5 times.** All 50 rows of a date are always in the
  same fold, so no date is scored by a model that saw its labels. The README states that the test dates
  are drawn at random from the same March–October period, and the final model is trained on training
  dates both before and after each test date; date-grouped CV reproduces this setup.
* **Chronological walk-forward** (8 blocks, expanding window) is reported as a stricter robustness
  check: here the model only sees the early, more volatile months and is scored on the later, calmer
  months.

### 5.2 Threshold rule: calm-regime stress test

The README warns that the test period is calmer (about 34% of rows move against 41% on the training
dates) and that precision drops accordingly (the template falls from 62.7% to 53.3%). A threshold tuned
to just above 60% on the training dates would therefore likely fail.

To build in an explicit safety margin, each candidate threshold is evaluated with a *stressed
precision*: the cross-validated precision recomputed after up-weighting non-moves so that the move
rate falls from the training level (≈ 43%) to 34%. This reproduces the template's documented drop
almost exactly (62.7% → ≈ 54%). The chosen threshold **maximises the cross-validated official score
subject to a stressed precision of at least 0.65**.

| Threshold | CV precision | CV recall | CV score | Stressed precision |
|---|---|---|---|---|
| 0.600 | 0.676 | 0.339 | 0.736 | 0.589 |
| 0.640 | 0.703 | 0.276 | 0.712 | 0.619 |
| **0.675 (chosen)** | **0.731** | **0.225** | **0.684** | **0.650** |
| 0.700 | 0.745 | 0.193 | 0.659 | 0.667 |
| 0.740 | 0.781 | 0.144 | 0.610 | 0.710 |

Walk-forward check at the chosen threshold (later months only, move rate 33.6%): precision 0.532,
recall 0.220, score 0.626. This is pessimistic by construction, because the walk-forward models never
see the calm months, whereas the final model is trained across the whole period.

---

## 6. Results

| Run | Precision | Recall | Score | Result |
|---|---|---|---|---|
| Date-grouped CV (training dates) | 0.731 | 0.225 | 0.684 | — |
| `run_evaluation.py .` (practice, 97 training dates)¹ | 0.772 | 0.180 | 0.651 | PASS |
| `run_evaluation.py . --data evaluator/data` (41 test dates)² | 0.681 | 0.203 | 0.654 | PASS |

¹ In-sample, and 29 dates have blanked info fields, which lowers recall.
² Run **once**, after the model and threshold were frozen. The result was not used to change anything.

---

## 7. What was tried and did not work

* **Including the blanked practice rows in training.** With 30% of rows carrying artificial missing
  values, the out-of-sample AUC fell to ≈ 0.64 and precision did not improve with higher thresholds.
* **Gradient boosting** (`GradientBoostingClassifier`, depth 2–3). Out-of-sample AUC ≈ 0.69–0.70,
  below the logistic model (≈ 0.715); it over-fitted the day-level regime and could not reach 66%
  precision with useful recall.
* **Tuning the threshold on walk-forward only.** The early months are far more volatile, so models
  fitted on them are mis-calibrated for later months, and precision barely rises with the threshold.
  Date-grouped CV matches the random test-date design better.
* **Weaker regularisation** (`C` = 0.1–1). Slightly lower AUC and lower precision at high thresholds.
* **Calendar features alone** carry little signal (AUC 0.47–0.54); they are kept only because the
  regularised model gives them small weights (expiry weeks are slightly calmer).

## 8. Possible improvements

* External pre-open data in `user_historical_info.csv`: GIFT Nifty / SGX Nifty pre-open level,
  overnight S&P 500 and US VIX moves, India VIX close, and scheduled earnings dates per stock.
* Per-stock calibration of the threshold, or a cross-sectional ranking component that limits the
  number of flags on calm days.
