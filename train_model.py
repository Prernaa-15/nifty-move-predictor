#!/usr/bin/env python3
"""Fit the logistic-regression model and choose its decision threshold, using TRAINING dates only.

  python train_model.py                      # writes model.json and prints the walk-forward report

Data used
---------
  data/historical_info/*.csv      the 97 training-date info files (the practice files)
  data/train_labels.csv           the training labels
  user_historical_info.csv        calendar features (see prepare_user_historical_info.py)
Nothing in evaluator/data/ (test dates, test labels, info_all.csv) is read by this script.

Procedure
---------
1. For every training date D, features are computed with features.compute_features() from the
   info files dated <= D only, i.e. exactly as predict.py sees them at grading time.
2. Validation: date-grouped 5-fold cross-validation repeated 5 times (all 50 rows of a date
   stay in one fold). A chronological walk-forward is also reported as a robustness check.
3. The threshold is chosen on out-of-sample probabilities from date-grouped cross-validation:
   the threshold that maximises the official score subject to a "stressed" precision of at
   least STRESS_PRECISION (see the constants below for the calm-regime stress test).
4. The final model is refitted on all 97 training dates and saved with that threshold.

Requires numpy and scikit-learn (training only; predict.py uses the standard library).
"""
import csv
import json
import math
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import FEATURE_NAMES, compute_features, load_info_dir, load_user_info, num  # noqa: E402

HIST = os.path.join(HERE, 'data', 'historical_info')
LABELS = os.path.join(HERE, 'data', 'train_labels.csv')
USER = os.path.join(HERE, 'user_historical_info.csv')
# Threshold rule: maximise the CV score subject to the precision staying >= STRESS_PRECISION
# after a "calm-regime stress test", in which non-moves are up-weighted so that the move rate
# falls from the training level (~43%) to STRESS_MOVE_RATE. The README warns that the evaluation
# period is calmer (about 34% moves vs 41%) and that precision drops accordingly; this rule turns
# that published warning into an explicit safety margin. No test labels or test-date data are used.
STRESS_MOVE_RATE = 0.34
STRESS_PRECISION = 0.65
C_REG = 0.03           # inverse L2 regularisation strength
N_BLOCKS = 8


def official_score(p, r):
    return math.sqrt(1.0 / (0.75 / p + 0.25 / r)) if p > 0 and r > 0 else 0.0


def build_dataset():
    labels = {}
    with open(LABELS, newline='') as f:
        for r in csv.DictReader(f):
            labels[(r['date'], r['name'])] = r['moved'] == 'True'
    dates = sorted({d for d, _ in labels})
    info_all = load_info_dir(HIST, '99999999')
    user_all = load_user_info(USER, '99999999')
    X, y, D = [], [], []
    for d in dates:
        info = {x: v for x, v in info_all.items() if x <= d}
        feats = compute_features(info, user_all, d)
        for name, f in sorted(feats.items()):
            # Rows whose open-time values were blanked in the practice files (the previous day is
            # a test day) are excluded: at grading time every info file is complete, so these
            # artificially incomplete rows would only teach the model a pattern that never occurs.
            if num(info[d][name].get('vix')) is None:
                continue
            X.append([f[k] if f[k] is not None else np.nan for k in FEATURE_NAMES])
            y.append(labels[(d, name)])
            D.append(d)
    return np.array(X, float), np.array(y, int), np.array(D), dates


def fit(X, y):
    """Impute, winsorise, standardise and fit; returns the JSON-serialisable parameter dict."""
    fill = np.nanmedian(X, axis=0)
    fill = np.where(np.isnan(fill), 0.0, fill)
    Xf = np.where(np.isnan(X), fill, X)
    lo, hi = np.percentile(Xf, 1, axis=0), np.percentile(Xf, 99, axis=0)
    Xc = np.clip(Xf, lo, hi)
    mu, sd = Xc.mean(axis=0), Xc.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Xs = (Xc - mu) / sd
    clf = LogisticRegression(C=C_REG, max_iter=5000)
    clf.fit(Xs, y)
    return dict(features=list(FEATURE_NAMES), fill=fill.tolist(), clip=np.c_[lo, hi].tolist(),
                mean=mu.tolist(), std=sd.tolist(), coef=clf.coef_[0].tolist(),
                intercept=float(clf.intercept_[0]))


def predict_proba(m, X):
    fill, (lo, hi) = np.array(m['fill']), np.array(m['clip']).T
    Xc = np.clip(np.where(np.isnan(X), fill, X), lo, hi)
    z = m['intercept'] + ((Xc - np.array(m['mean'])) / np.array(m['std'])) @ np.array(m['coef'])
    return 1 / (1 + np.exp(-z))


def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, official_score(p, r), int(pred.sum())


def grouped_cv(X, y, D, dates, k=5, repeats=5):
    """Out-of-sample probabilities from date-grouped K-fold CV, repeated with different shuffles.

    All 50 rows of a date always fall in the same fold, so a date is never scored by a model that
    saw its labels. Because the test dates are drawn at random from the same period as the
    training dates, and the final model is trained on training dates both before and after each
    test date, this is the validation scheme that mirrors the grading setup most closely.
    Returns the stacked (probabilities, labels) over all repeats.
    """
    P, Y = [], []
    for rep in range(repeats):
        perm = np.random.RandomState(rep).permutation(np.array(dates))
        oos = np.zeros(len(y))
        for fold in np.array_split(perm, k):
            te = np.isin(D, fold)
            oos[te] = predict_proba(fit(X[~te], y[~te]), X[te])
        P.append(oos)
        Y.append(y)
    return np.concatenate(P), np.concatenate(Y)


def walk_forward(X, y, D, dates):
    """Expanding-window walk-forward probabilities (robustness check only)."""
    blocks = np.array_split(np.array(dates), N_BLOCKS)
    oos = np.full(len(y), np.nan)
    for k in range(2, N_BLOCKS):
        tr = np.isin(D, np.concatenate(blocks[:k]))
        te = np.isin(D, blocks[k])
        oos[te] = predict_proba(fit(X[tr], y[tr]), X[te])
    m = ~np.isnan(oos)
    return oos[m], y[m]


def main():
    X, y, D, dates = build_dataset()
    print('training rows used %d (complete rows), dates %d, move rate %.3f' % (len(y), len(dates), y.mean()))

    po, yo = grouped_cv(X, y, D, dates)
    grid = np.round(np.arange(0.40, 0.85, 0.005), 3)
    rows = [(t,) + metrics(yo, (po > t).astype(int)) for t in grid]
    base = yo.mean()
    w_neg = (base / (1 - base)) * ((1 - STRESS_MOVE_RATE) / STRESS_MOVE_RATE)

    def stressed(p):  # precision after re-weighting non-moves to the calmer move rate
        return 1.0 / (1.0 + w_neg * (1.0 / p - 1.0)) if p > 0 else 0.0
    rows = [r + (stressed(r[1]),) for r in rows]
    ok = [r for r in rows if r[5] >= STRESS_PRECISION and r[4] >= 0.05 * len(yo)]
    best = max(ok, key=lambda r: r[3])
    print('\n threshold  precision  recall  score  stressed-precision   (date-grouped 5-fold CV x 5, training dates only)')
    for r in rows[::4]:
        print('   %.3f     %.3f     %.3f   %.3f    %.3f' % (r[0], r[1], r[2], r[3], r[5]))
    print('chosen threshold %.3f -> CV precision %.3f recall %.3f score %.3f | stressed precision %.3f'
          % (best[0], best[1], best[2], best[3], best[5]))

    pw, yw = walk_forward(X, y, D, dates)
    wp, wr, ws, _ = metrics(yw, (pw > best[0]).astype(int))
    print('walk-forward check at that threshold (later, calmer months; move rate %.3f): '
          'precision %.3f recall %.3f score %.3f' % (yw.mean(), wp, wr, ws))

    final = fit(X, y)
    final['threshold'] = float(best[0])
    final['training'] = dict(
        rows=int(len(y)), dates=len(dates), C=C_REG, stress_move_rate=STRESS_MOVE_RATE,
        stress_precision_floor=STRESS_PRECISION, stressed_precision=round(best[5], 4),
        grouped_cv=dict(folds=5, repeats=5, precision=round(best[1], 4), recall=round(best[2], 4),
                        score=round(best[3], 4)),
        walk_forward=dict(blocks=N_BLOCKS, precision=round(wp, 4), recall=round(wr, 4), score=round(ws, 4)))
    with open(os.path.join(HERE, 'model.json'), 'w') as f:
        json.dump(final, f, indent=1)
    print('\ncoefficients (standardised features):')
    for n, c in sorted(zip(FEATURE_NAMES, final['coef']), key=lambda t: -abs(t[1])):
        print('  %-20s %+.3f' % (n, c))
    print('wrote model.json')


if __name__ == '__main__':
    main()
