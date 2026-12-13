#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from the previous close.

Interface (called by the evaluator once per date):

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Writes <out-dir>/<YYYYMMDD>.predictions.csv with columns name,prediction (one row per stock in that
day's info file; prediction = True if a move of more than 2% is expected).

Method (details in NOTES.md)
  1. features.py builds 18 features per stock from the info files dated <= --date (option-implied
     volatility, realised ranges and move frequency, volume surge, market-wide regime measures,
     calendar effects) and from user_historical_info.csv.
  2. model.py applies a regularised logistic regression whose parameters are stored in model.json
     (fitted by train_model.py on the training dates only).
  3. A stock is flagged when its probability exceeds the threshold stored in model.json.

Only the Python standard library is used. Missing values (blank fields, short history) are imputed
inside the model, so the script always writes a prediction for every stock.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import compute_features, load_info_dir, load_user_info  # noqa: E402
from model import load_model, probability  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    info = load_info_dir(a.historical_info, a.date)        # never reads a file dated after --date
    if a.date not in info:
        sys.exit('no info file for %s in %s' % (a.date, a.historical_info))
    user = load_user_info(a.user_historical_info, a.date)
    model = load_model()

    feats = compute_features(info, user, a.date)
    rows = []
    for name in info[a.date]:                             # keep the info file's row order
        p = probability(model, feats.get(name, {}))
        rows.append(dict(name=name, prediction=p > model['threshold']))

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
