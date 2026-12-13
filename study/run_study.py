#!/usr/bin/env python3
"""Model study for the >2% intraday-move classifier.

    python study/run_study.py          # writes study/results.json and study/figures/*.png

Compares the submitted regularised logistic regression with tree ensembles and a simple
ensemble, using the same open-time features and the same date-grouped cross-validation as
train_model.py. Also reports calibration, feature-group ablations, regime tracking and the
held-out test dates (scored once per model, after every choice was made on training dates).

Needs the assignment data in data/ and evaluator/data/ (not redistributed; see README).
"""
import csv
import json
import math
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import train_model as TM  # noqa: E402
from features import FEATURE_NAMES, compute_features, load_user_info, num  # noqa: E402

OUT = os.path.join(ROOT, 'study')
FIG = os.path.join(OUT, 'figures')
EVAL = os.path.join(ROOT, 'evaluator', 'data')

GROUPS = {
    'implied volatility': ['log_ivd', 'vix_trend', 'vix_z'],
    'realised history': ['log_prev_range', 'log_rv5', 'log_rv20', 'prev_move', 'move_freq20', 'log_vol_surge'],
    'market regime': ['mkt_log_ivd', 'mkt_vix_trend', 'mkt_log_prev_range', 'mkt_abs_ret', 'mkt_prev_move_rate', 'ivd_x_mkt'],
    'calendar': ['gap_days', 'is_monday', 'is_expiry_week'],
}


# ---------------------------------------------------------------- preprocessing shared by all models
class Prep:
    """Median imputation, 1/99 % winsorisation and standardisation, fitted on training rows only."""

    def fit(self, X):
        self.fill = np.nan_to_num(np.nanmedian(X, 0))
        Xf = np.where(np.isnan(X), self.fill, X)
        self.lo, self.hi = np.percentile(Xf, 1, 0), np.percentile(Xf, 99, 0)
        Xc = np.clip(Xf, self.lo, self.hi)
        self.mu, self.sd = Xc.mean(0), np.where(Xc.std(0) < 1e-9, 1, Xc.std(0))
        return self

    def __call__(self, X):
        return (np.clip(np.where(np.isnan(X), self.fill, X), self.lo, self.hi) - self.mu) / self.sd


def make(name):
    if name == 'logistic (submitted)':
        return LogisticRegression(C=0.03, max_iter=5000)
    if name == 'gradient boosting':
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=250,
                                              min_samples_leaf=60, l2_regularization=1.0, random_state=0)
    if name == 'random forest':
        return RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=40,
                                      max_features=0.4, n_jobs=-1, random_state=0)
    raise KeyError(name)


MODELS = ['logistic (submitted)', 'gradient boosting', 'random forest']


def fit_predict(name, Xtr, ytr, Xte):
    if name == 'ensemble (mean)':
        return np.mean([fit_predict(m, Xtr, ytr, Xte) for m in MODELS], 0)
    prep = Prep().fit(Xtr)
    clf = make(name).fit(prep(Xtr), ytr)
    return clf.predict_proba(prep(Xte))[:, 1]


def grouped_cv(name, X, y, D, dates, k=5, repeats=3):
    P = []
    for rep in range(repeats):
        perm = np.random.RandomState(rep).permutation(np.array(dates))
        oos = np.zeros(len(y))
        for fold in np.array_split(perm, k):
            te = np.isin(D, fold)
            oos[te] = fit_predict(name, X[~te], y[~te], X[te])
        P.append(oos)
    return np.concatenate(P), np.tile(y, repeats), np.tile(D, repeats)


# ---------------------------------------------------------------- the official metric and threshold rule
def official(p, r):
    return math.sqrt(1 / (0.75 / p + 0.25 / r)) if p > 0 and r > 0 else 0.0


def prf(y, pred):
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, official(p, r)


def choose_threshold(po, yo):
    """Same rule as train_model.py: best CV score with stressed precision >= 0.65."""
    base = yo.mean()
    w = (base / (1 - base)) * ((1 - TM.STRESS_MOVE_RATE) / TM.STRESS_MOVE_RATE)
    rows = []
    for t in np.round(np.arange(0.40, 0.90, 0.005), 3):
        pred = po > t
        if pred.sum() < 0.05 * len(yo):
            continue
        p, r, s = prf(yo, pred)
        sp = 1 / (1 + w * (1 / p - 1)) if p > 0 else 0
        rows.append(dict(threshold=float(t), precision=p, recall=r, score=s, stressed_precision=sp))
    ok = [r for r in rows if r['stressed_precision'] >= TM.STRESS_PRECISION]
    if ok:
        return dict(max(ok, key=lambda r: r['score']), meets_floor=True)
    # the model never reaches the precision floor: take its most precise usable threshold
    return dict(max(rows, key=lambda r: r['stressed_precision']), meets_floor=False)


# ---------------------------------------------------------------- held-out test dates
def test_set():
    info = defaultdict(dict)
    with open(os.path.join(EVAL, 'info_all.csv'), newline='') as f:
        for r in csv.DictReader(f):
            info[r['date']][r['name']] = r
    labels = {}
    with open(os.path.join(EVAL, 'test_labels.csv'), newline='') as f:
        for r in csv.DictReader(f):
            labels[(r['date'], r['name'])] = r['moved'] == 'True'
    user = load_user_info(os.path.join(ROOT, 'user_historical_info.csv'), '99999999')
    X, y, D = [], [], []
    for d in sorted({d for d, _ in labels}):
        past = {x: v for x, v in info.items() if x <= d}
        feats = compute_features(past, user, d)
        for name in info[d]:
            f = feats.get(name, {})
            X.append([f.get(k) if f.get(k) is not None else np.nan for k in FEATURE_NAMES])
            y.append(labels[(d, name)]); D.append(d)
    return np.array(X, float), np.array(y, int), np.array(D)


def reliability(p, y, bins=8):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, bins - 1)
    return [(float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum())) for b in range(bins)]


def main():
    t0 = time.time()
    X, y, D, dates = TM.build_dataset()
    Xt, yt, Dt = test_set()
    print(f'train rows {len(y)} ({len(dates)} dates, move rate {y.mean():.3f}); '
          f'test rows {len(yt)} ({len(set(Dt))} dates, move rate {yt.mean():.3f})')
    res = dict(data=dict(train_rows=int(len(y)), train_dates=len(dates), train_move_rate=float(y.mean()),
                         test_rows=int(len(yt)), test_dates=len(set(Dt)), test_move_rate=float(yt.mean())),
               models={})
    oof = {}
    for name in MODELS + ['ensemble (mean)']:
        po, yo, do = grouped_cv(name, X, y, D, dates)
        oof[name] = (po, yo, do)
        thr = choose_threshold(po, yo)
        pt = fit_predict(name, X, y, Xt)                       # final model on all training dates
        tp, tr, ts = prf(yt, pt > thr['threshold'])
        res['models'][name] = dict(
            cv=dict(auc=roc_auc_score(yo, po), pr_auc=average_precision_score(yo, po), brier=brier_score_loss(yo, po),
                    **{k: v for k, v in thr.items()}),
            test=dict(auc=roc_auc_score(yt, pt), pr_auc=average_precision_score(yt, pt), brier=brier_score_loss(yt, pt),
                      precision=tp, recall=tr, score=ts, passed=tp > 0.60),
            reliability=reliability(pt, yt))
        m = res['models'][name]
        print(f"{name:22s} CV AUC {m['cv']['auc']:.3f} score {m['cv']['score']:.3f} | test AUC {m['test']['auc']:.3f} "
              f"P {tp:.3f} R {tr:.3f} score {ts:.3f}  [{time.time() - t0:.0f}s]")

    # feature-group ablation (logistic, CV AUC)
    base = res['models']['logistic (submitted)']['cv']['auc']
    abl = {}
    for g, cols in GROUPS.items():
        keep = [i for i, n in enumerate(FEATURE_NAMES) if n not in cols]
        po, yo, _ = grouped_cv('logistic (submitted)', X[:, keep], y, D, dates)
        abl[g] = dict(auc_without=roc_auc_score(yo, po), drop=base - roc_auc_score(yo, po))
        print(f'  without {g:20s} AUC {abl[g]["auc_without"]:.3f} (drop {abl[g]["drop"]:+.3f})')
    res['ablation_logistic_cv_auc'] = dict(full=base, groups=abl)

    # regime tracking on test dates: daily move rate vs mean predicted probability (logistic)
    pt = fit_predict('logistic (submitted)', X, y, Xt)
    days = sorted(set(Dt))
    res['regime_test'] = [dict(date=d, move_rate=float(yt[Dt == d].mean()), mean_prob=float(pt[Dt == d].mean())) for d in days]
    res['regime_corr'] = float(np.corrcoef([r['move_rate'] for r in res['regime_test']],
                                           [r['mean_prob'] for r in res['regime_test']])[0, 1])
    print(f'daily regime correlation on test dates: {res["regime_corr"]:.3f}')

    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    figures(res, oof)
    print(f'done in {time.time() - t0:.0f}s')


def figures(res, oof):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 11, 'axes.titlelocation': 'left', 'legend.frameon': False})
    C = ['#1f6f5c', '#c8553d', '#3a5a98', '#8a8a8a']
    names = list(res['models'])

    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, [res['models'][n]['cv']['score'] for n in names], w, color='#cfd8d3', label='date-grouped CV')
    ax.bar(x + w / 2, [res['models'][n]['test']['score'] for n in names], w, color=C[0], label='held-out test dates')
    for i, n in enumerate(names):
        ax.text(i + w / 2, res['models'][n]['test']['score'] + 0.01, f"P={res['models'][n]['test']['precision']:.2f}",
                ha='center', fontsize=8)
    ax.set_xticks(x, [n.replace(' (', '\n(') for n in names], fontsize=9)
    ax.set_ylim(0, 0.9); ax.set_ylabel('official score'); ax.legend(loc='upper right', ncol=2, fontsize=8)
    ax.set_title('Model comparison (threshold chosen on CV, stressed precision ≥ 0.65)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'model_comparison.png'), dpi=160); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for i, n in enumerate(names[:3]):
        po, yo, _ = oof[n]
        pr, rc, _ = precision_recall_curve(yo, po)
        axs[0].plot(rc, pr, color=C[i], lw=1.6, label=n)
        rel = res['models'][n]['reliability']
        axs[1].plot([r[0] for r in rel], [r[1] for r in rel], 'o-', color=C[i], ms=4, lw=1.4, label=n)
    axs[0].axhline(0.60, color='k', ls=':', lw=1); axs[0].text(0.62, 0.61, 'pass bar 0.60', fontsize=8)
    axs[0].set_xlabel('recall'); axs[0].set_ylabel('precision'); axs[0].set_title('Precision-recall (CV)'); axs[0].legend(fontsize=7)
    axs[1].plot([0, 1], [0, 1], color='#bbb', lw=1)
    axs[1].set_xlabel('predicted probability'); axs[1].set_ylabel('observed move rate'); axs[1].set_title('Calibration (test dates)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'pr_calibration.png'), dpi=160); plt.close(fig)

    ab = res['ablation_logistic_cv_auc']
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    g = list(ab['groups']); v = [ab['groups'][k]['drop'] for k in g]
    ax.barh(g, v, color=C[0]); ax.invert_yaxis()
    ax.set_xlabel('AUC lost when the group is removed'); ax.set_title(f"Feature-group ablation (logistic, full CV AUC {ab['full']:.3f})")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'ablation.png'), dpi=160); plt.close(fig)

    rg = res['regime_test']
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.plot(range(len(rg)), [r['move_rate'] for r in rg], 'o-', color='#999', ms=3, lw=1, label='share of stocks that moved > 2%')
    ax.plot(range(len(rg)), [r['mean_prob'] for r in rg], color=C[1], lw=2, label='mean predicted probability')
    ax.set_xticks(range(0, len(rg), 5), [rg[i]['date'][4:6] + '/' + rg[i]['date'][6:] for i in range(0, len(rg), 5)], fontsize=8)
    ax.set_ylim(0, 1); ax.legend(fontsize=8, loc='upper right')
    ax.set_title(f"Tracking the day's volatility regime (41 held-out dates, r = {res['regime_corr']:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'regime.png'), dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
