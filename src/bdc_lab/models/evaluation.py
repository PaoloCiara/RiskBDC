"""
evaluation.py
─────────────
Shared, leakage-aware model evaluation for the BDC models.

- Folds are split on *dates* (all tickers for a period land in the same fold),
  in time order, with a gap of `gap` periods between train and validation so
  overlapping forward-looking targets cannot leak.
- Metrics are computed on pooled out-of-fold predictions (more stable than
  averaging folds when samples or positives are scarce), plus fold spread.
- Every model is compared with a simple baseline; candidate models compete
  and the best one (by the task's primary metric) is refit on all data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RANDOM_STATE = 42

# ── Candidate models ───────────────────────────────────────────────────────
# Small samples (hundreds of rows) → shallow, heavily regularised trees and a
# regularised linear model. Factories take y_train (for class balance).


def _clip(z):
    return np.clip(z, -4, 4)


def _linear_prep():
    # keep_empty_features: a feature can be all-NaN in early folds (spreads).
    # Clipping standardised values stops a few outliers (e.g. coverage when the
    # dividend is tiny, crisis-era discounts) from dominating a linear fit.
    return [
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        FunctionTransformer(_clip),
    ]


REGRESSORS: dict[str, Callable] = {
    "xgb": lambda y: xgb.XGBRegressor(
        n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=10, reg_lambda=5.0,
        random_state=RANDOM_STATE, verbosity=0,
    ),
    "ridge": lambda y: make_pipeline(*_linear_prep(), Ridge(alpha=10.0)),
}

CLASSIFIERS: dict[str, Callable] = {
    "xgb": lambda y: xgb.XGBClassifier(
        n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=0.5, reg_lambda=5.0,
        # min_child_weight is a hessian sum (~p(1-p) per row); with ~4% positives
        # anything larger stops the trees from splitting at all
        random_state=RANDOM_STATE, verbosity=0, eval_metric="logloss",
    ),
    "logit": lambda y: make_pipeline(
        *_linear_prep(), LogisticRegression(C=0.1, max_iter=2000)
    ),
}


# ── Folds ──────────────────────────────────────────────────────────────────

def date_folds(keys: pd.Series, n_splits: int, gap: int):
    """Yield (train_idx, val_idx) row positions, splitting on unique period keys."""
    uniq = np.sort(keys.unique())
    pos = keys.map({k: i for i, k in enumerate(uniq)}).to_numpy()
    for tr_k, va_k in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(uniq):
        yield np.where(np.isin(pos, tr_k))[0], np.where(np.isin(pos, va_k))[0]


# ── Metrics ────────────────────────────────────────────────────────────────

def _spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 10 or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan
    return float(spearmanr(a[m], b[m]).statistic)


def _per_period_ic(keys, pred, y, min_names: int = 5) -> float:
    df = pd.DataFrame({"k": keys, "p": pred, "y": y}).dropna()
    ics = [
        spearmanr(g["p"], g["y"]).statistic
        for _, g in df.groupby("k")
        if len(g) >= min_names and g["p"].std() > 0 and g["y"].std() > 0
    ]
    return float(np.mean(ics)) if ics else np.nan


def regression_metrics(y, pred, keys) -> dict:
    m = ~(np.isnan(y) | np.isnan(pred))  # baseline columns can have gaps
    y, pred, keys = y[m], pred[m], np.asarray(keys)[m]
    if len(y) == 0:
        return {"mae": np.nan, "spearman": np.nan, "ic": np.nan, "hit_rate": np.nan}
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "spearman": _spearman(pred, y),
        "ic": _per_period_ic(keys, pred, y),
        "hit_rate": float(np.mean(np.sign(pred) == np.sign(y))),
    }


def classification_metrics(y, score) -> dict:
    m = ~np.isnan(score)
    y, score = y[m], score[m]
    if len(np.unique(y)) < 2:
        return {"auc": np.nan, "ap": np.nan, "n": int(m.sum()), "positives": int(y.sum())}
    return {
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
        "n": int(len(y)),
        "positives": int(y.sum()),
    }


# ── Cross-validation driver ────────────────────────────────────────────────

@dataclass
class CVResult:
    task: str
    best: str
    primary: str = ""
    models: dict = field(default_factory=dict)     # name → pooled OOF metrics
    baselines: dict = field(default_factory=dict)  # name → pooled OOF metrics
    fold_scores: dict = field(default_factory=dict)
    n_samples: int = 0
    n_oof: int = 0
    span: tuple = ("", "")
    beats_baseline: bool = False

    def summary(self) -> dict:
        return {
            "task": self.task, "best_model": self.best, "primary_metric": self.primary,
            "beats_baseline": self.beats_baseline,
            "n_samples": self.n_samples, "n_out_of_fold": self.n_oof,
            "span": list(self.span),
            "models": self.models, "baselines": self.baselines,
        }


def cross_validate(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    key_col: str,
    task: str,                       # "regression" | "classification"
    baseline_scores: dict[str, str | float],
    n_splits: int = 5,
    gap: int = 1,
    primary: str | None = None,
    rank_only: frozenset[str] = frozenset(),
) -> CVResult:
    """
    baseline_scores: name → column whose values are the baseline prediction /
    score (or a constant, e.g. 0.0 for "no change").
    rank_only: baselines that are ranking scores, not forecasts (no MAE/hit).
    primary: metric used to pick the model and judge it against baselines —
      "spearman" (pooled rank corr.), "ic" (mean per-period cross-sectional
      rank corr., right for long/short signals) or "auc". Defaults to
      spearman for regression, auc for classification.
    """
    primary = primary or ("spearman" if task == "regression" else "auc")
    candidates = REGRESSORS if task == "regression" else CLASSIFIERS
    X, y, keys = df[features], df[target].to_numpy(dtype=float), df[key_col]

    oof = {name: np.full(len(df), np.nan) for name in candidates}
    fold_scores = {name: [] for name in candidates}
    for tr, va in date_folds(keys, n_splits, gap):
        if task == "classification" and len(np.unique(y[tr])) < 2:
            continue
        for name, make in candidates.items():
            model = make(y[tr])
            model.fit(X.iloc[tr], y[tr])
            if task == "regression":
                p = model.predict(X.iloc[va])
                fold_scores[name].append(_spearman(p, y[va]))
            else:
                p = model.predict_proba(X.iloc[va])[:, 1]
                fold_scores[name].append(classification_metrics(y[va], p)["auc"])
            oof[name][va] = p

    covered = ~np.isnan(next(iter(oof.values())))
    yv, kv = y[covered], keys.to_numpy()[covered]

    def _metrics(pred):
        if task == "regression":
            return regression_metrics(yv, pred, kv)
        return classification_metrics(yv, pred)

    models = {n: _metrics(p[covered]) for n, p in oof.items()}
    for n in models:
        s = np.array(fold_scores[n], dtype=float)
        models[n]["fold_mean"] = float(np.nanmean(s)) if len(s) else np.nan
        models[n]["fold_std"] = float(np.nanstd(s)) if len(s) else np.nan

    baselines = {}
    for name, src in baseline_scores.items():
        b = np.full(covered.sum(), float(src)) if not isinstance(src, str) else \
            df[src].to_numpy(dtype=float)[covered]
        baselines[name] = _metrics(b)
        if name in rank_only:
            baselines[name]["mae"] = np.nan
            baselines[name]["hit_rate"] = np.nan

    best = max(models, key=lambda n: np.nan_to_num(models[n][primary], nan=-1))
    best_base = max(
        (np.nan_to_num(m.get(primary), nan=-1) for m in baselines.values()), default=-1
    )
    beats = bool(np.nan_to_num(models[best][primary], nan=-1) > best_base)

    return CVResult(
        task=task, best=best, primary=primary, models=models, baselines=baselines,
        fold_scores=fold_scores, n_samples=len(df), n_oof=int(covered.sum()),
        span=(str(keys.min()), str(keys.max())), beats_baseline=beats,
    )


def fit_final(df: pd.DataFrame, features: list[str], target: str, task: str, name: str):
    candidates = REGRESSORS if task == "regression" else CLASSIFIERS
    y = df[target].to_numpy(dtype=float)
    model = candidates[name](y)
    model.fit(df[features], y)
    return model


def print_report(res: CVResult, primary_label: str) -> None:
    print(f"  Samples: {res.n_samples:,}  |  out-of-fold: {res.n_oof:,}  |  "
          f"periods {res.span[0]} → {res.span[1]}")
    cols = ["mae", "spearman", "ic", "hit_rate"] if res.task == "regression" \
        else ["auc", "ap", "positives", "n"]
    rows = {**{f"model: {k}": v for k, v in res.models.items()},
            **{f"baseline: {k}": v for k, v in res.baselines.items()}}
    table = pd.DataFrame(rows).T.reindex(columns=cols + ["fold_mean", "fold_std"])
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(table.to_string())
    verdict = "beats" if res.beats_baseline else "does NOT beat"
    print(f"\n  Selected: {res.best}  →  {verdict} the best baseline on {primary_label}")
