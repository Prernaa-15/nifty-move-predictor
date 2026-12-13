"""Feature engineering for the Nifty-50 ">2% intraday move" classifier.

Everything in this module uses only the Python standard library, so that ``predict.py`` runs
in any Python 3 environment without third-party packages.

All features for a trading day D are computed exclusively from
  * the open-time info files ``<YYYYMMDD>_n50.info.csv`` for dates <= D, and
  * the rows of ``user_historical_info.csv`` dated <= D,
which is exactly the information the evaluator makes available when predicting D.
No feature uses any value from day D's own trading session.
"""
import csv
import math
import os
import statistics

SQRT252 = math.sqrt(252.0)

# Order matters: model.json stores one coefficient per name in this list.
FEATURE_NAMES = [
    # --- stock level: option-implied volatility -------------------------------------------
    'log_ivd',            # log of implied daily sd (vix / sqrt(252)), in %
    'vix_trend',          # log(vix / vix_1m): is implied volatility rising or falling?
    'vix_z',              # vix_zscore_smooth: implied vol relative to the whole F&O universe
    # --- stock level: realised behaviour --------------------------------------------------
    'log_prev_range',     # log of yesterday's (high - low) / previous close, in %
    'log_rv5',            # log of mean (high-low)/close over the last 5 available info files
    'log_rv20',           # same over the last 20 available info files
    'prev_move',          # yesterday's own max move from its previous close, in % (if known)
    'move_freq20',        # share of the last 20 known days on which the stock moved > 2%
    'log_vol_surge',      # log(yesterday's traded value / 20-day median traded value)
    # --- market level (identical for all 50 stocks on a date) ------------------------------
    'mkt_log_ivd',        # cross-sectional mean of log_ivd
    'mkt_vix_trend',      # cross-sectional mean of vix_trend
    'mkt_log_prev_range', # cross-sectional median of log_prev_range
    'mkt_abs_ret',        # cross-sectional median |close-to-close return| yesterday, in %
    'mkt_prev_move_rate', # share of stocks that moved > 2% yesterday (if known)
    # --- calendar (known in advance) --------------------------------------------------------
    'gap_days',           # calendar days since the previous trading day (from vix_asof)
    'is_monday',
    'is_expiry_week',     # within the week of the monthly F&O expiry
    # --- interaction ----------------------------------------------------------------------
    'ivd_x_mkt',          # log_ivd * mkt_log_ivd (stock vol matters more in a volatile market)
]


def num(x):
    """Parse a CSV field to float; blank / invalid / non-finite values become None."""
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def safe_log(x):
    return math.log(x) if x is not None and x > 0 else None


def load_info_dir(hist_dir, upto):
    """Return {date: {name: row}} for every info file dated <= ``upto`` in ``hist_dir``."""
    out = {}
    for fn in sorted(os.listdir(hist_dir)):
        if not fn.endswith('_n50.info.csv'):
            continue
        d = fn[:8]
        if d > upto:
            continue
        with open(os.path.join(hist_dir, fn), newline='') as f:
            out[d] = {r['name']: r for r in csv.DictReader(f)}
    return out


def load_user_info(path, upto):
    """Return {(date, name): row} from user_historical_info.csv, rows dated <= ``upto``."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r['date'] <= upto:
                out[(r['date'], r['name'])] = r
    return out


def _gap_days(d, asof):
    """Calendar days between d and the previous trading day (vix_asof), e.g. 3 after a weekend."""
    import datetime
    try:
        a = datetime.datetime.strptime((asof or '').strip(), '%Y%m%d')
        b = datetime.datetime.strptime(d, '%Y%m%d')
        return float((b - a).days)
    except ValueError:
        return None


def _prev_range(r):
    pc, hi, lo = num(r.get('pclose')), num(r.get('phi')), num(r.get('plo'))
    if pc and hi is not None and lo is not None and hi >= lo:
        return 100.0 * (hi - lo) / pc
    return None


def _prev_day_move(info, dates_idx, d, name):
    """Max move (in %) of the trading day before d, measured from that day's own previous close.

    The info file of d gives yesterday's high/low (phi/plo); the info file of yesterday
    (= d's ``vix_asof``) gives yesterday's reference close. Both are known before d's open.
    Returns (move_pct, close_to_close_return_pct) or (None, None) when yesterday's file is absent.
    """
    r = info[d].get(name)
    if r is None:
        return None, None
    asof = (r.get('vix_asof') or '').strip()
    if not asof or asof not in info:
        return None, None
    ry = info[asof].get(name)
    if ry is None:
        return None, None
    pc_y = num(ry.get('pclose'))          # close of the day before yesterday
    pc = num(r.get('pclose'))             # yesterday's close
    hi, lo = num(r.get('phi')), num(r.get('plo'))
    ret = 100.0 * (pc / pc_y - 1.0) if pc and pc_y else None
    if pc_y and hi is not None and lo is not None:
        return 100.0 * max(hi - pc_y, pc_y - lo) / pc_y, ret
    return None, ret


def compute_features(info, user, d):
    """Compute the feature dict for every stock in the info file of date ``d``.

    ``info`` must contain only dates <= d. Missing values are returned as None and are
    imputed by the model (see ``model.py``).
    Returns {name: {feature: value}}.
    """
    dates = sorted(x for x in info if x <= d)
    idx = {x: i for i, x in enumerate(dates)}
    past = dates[-21:]                      # d and up to 20 earlier info files
    today = info[d]

    # Pre-compute, for each earlier date in the window, every stock's prev-day move.
    move_hist = {}
    for x in past:
        for name in info[x]:
            m, _ = _prev_day_move(info, idx, x, name)
            if m is not None:
                move_hist.setdefault(name, []).append(m)

    feats = {}
    for name, r in today.items():
        vix, vix1m = num(r.get('vix')), num(r.get('vix_1m'))
        ivd = vix / SQRT252 if vix else None
        f = {}
        f['log_ivd'] = safe_log(ivd)
        f['vix_trend'] = math.log(vix / vix1m) if vix and vix1m else None
        f['vix_z'] = num(r.get('vix_zscore_smooth'))
        pr = _prev_range(r)
        f['log_prev_range'] = safe_log(pr)
        ranges = [_prev_range(info[x][name]) for x in past if name in info[x]]
        ranges = [v for v in ranges if v is not None]
        f['log_rv5'] = safe_log(sum(ranges[-5:]) / len(ranges[-5:])) if ranges else None
        f['log_rv20'] = safe_log(sum(ranges) / len(ranges)) if ranges else None
        pm, ret = _prev_day_move(info, idx, d, name)
        f['prev_move'] = pm
        f['_abs_ret'] = abs(ret) if ret is not None else None
        hist = move_hist.get(name, [])
        f['move_freq20'] = (sum(1 for v in hist if v > 2.0) / len(hist)) if len(hist) >= 3 else None
        pv, md = num(r.get('pvolume')), num(r.get('mddv_20'))
        f['log_vol_surge'] = math.log(pv / md) if pv and md else None
        feats[name] = f

    def agg(key, fn):
        vals = [f[key] for f in feats.values() if f[key] is not None]
        return fn(vals) if len(vals) >= 10 else None

    mkt = {
        'mkt_log_ivd': agg('log_ivd', statistics.mean),
        'mkt_vix_trend': agg('vix_trend', statistics.mean),
        'mkt_log_prev_range': agg('log_prev_range', statistics.median),
        'mkt_abs_ret': agg('_abs_ret', statistics.median),
        'mkt_prev_move_rate': agg('prev_move', lambda v: sum(1 for x in v if x > 2.0) / len(v)),
    }

    for name, f in feats.items():
        f.update(mkt)
        u = user.get((d, name), {})
        f['gap_days'] = _gap_days(d, today[name].get('vix_asof'))
        f['is_monday'] = num(u.get('is_monday'))
        f['is_expiry_week'] = num(u.get('is_expiry_week'))
        f['ivd_x_mkt'] = (f['log_ivd'] * f['mkt_log_ivd']
                          if f['log_ivd'] is not None and f['mkt_log_ivd'] is not None else None)
        f.pop('_abs_ret', None)
    return feats
