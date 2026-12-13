"""Scoring side of the model (standard library only).

The model is a regularised logistic regression whose parameters live in ``model.json``:
  features    list of feature names (must match features.FEATURE_NAMES order)
  fill        per-feature value used when a feature is missing (training median)
  mean, std   per-feature standardisation constants (from the training data)
  clip        per-feature [low, high] winsorisation bounds (training 1st / 99th percentiles)
  coef        one coefficient per standardised feature
  intercept   bias term
  threshold   probability above which a move is predicted
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load_model(path=None):
    with open(path or os.path.join(HERE, 'model.json')) as f:
        return json.load(f)


def probability(model, feat):
    """P(move > 2%) for one stock's feature dict."""
    z = model['intercept']
    for i, name in enumerate(model['features']):
        v = feat.get(name)
        if v is None:
            v = model['fill'][i]
        lo, hi = model['clip'][i]
        v = min(max(v, lo), hi)
        z += model['coef'][i] * (v - model['mean'][i]) / model['std'][i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)
