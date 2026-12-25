"""Backtest metrics. Compute review capacity within each calendar month."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def wilson(k, n):
    z = 1.95996398454
    f = k / n
    half = z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n))
    return (
        (f + z * z / (2 * n) - half) / (1 + z * z / n),
        (f + z * z / (2 * n) + half) / (1 + z * z / n),
    )


def review_weights(scores, months, budget=0.10):
    """At the boundary take the same fraction of every tie, including a constant forecast."""
    if not 0 < budget <= 1:
        raise ValueError("capacity must be in (0,1]")
    group = scores.groupby(months, sort=False)
    lo = group.rank(method="min", ascending=False) - 1
    hi = group.rank(method="max", ascending=False)
    return ((budget * group.transform("size") - lo) / (hi - lo)).clip(0, 1)


def metric(d, key, budget=0.10):
    p = d[key]
    y = d.y
    month = d.funded.dt.to_period("M")
    weights = review_weights(p, month, budget)
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    hits = float(weights @ y)
    return dict(
        n=len(y),
        events=int(y.sum()),
        rate=float(y.mean()),
        mean_p=float(p.mean()),
        oe=float(y.sum() / p.sum()),
        auc=float(auc),
        gini=float(2 * auc - 1),
        ks=float((tpr - fpr).max()),
        ap=float(average_precision_score(y, p)),
        brier=float(np.mean((p - y) ** 2)),
        brier_skill=float(1 - np.sum((p - y) ** 2) / np.sum((d.base - y) ** 2)),
        review_hits=hits,
        capture=float(hits / y.sum()),
        precision=float(hits / weights.sum()),
        lift=float(hits / y.sum() / budget),
        gross_capture=float((weights @ d.charge_amount) / d.charge_amount.sum()),
    )


def buckets(d, key):
    # Pool comparable model probabilities into ten groups for reliability diagnostics.
    b = pd.qcut(d[key], q=10, duplicates="drop", labels=False)
    h = (
        d.groupby(b, observed=True)
        .agg(
            n=("y", "size"),
            events=("y", "sum"),
            rate=("y", "mean"),
            mean_p=(key, "mean"),
            p_lo=(key, "min"),
            p_hi=(key, "max"),
        )
        .reset_index(drop=True)
    )
    h["lo"], h["hi"] = wilson(h.events, h.n)
    return h.round(8).to_dict("records")


def paired(a, x, b, y, seed=733):
    """Paired moving-block percentile intervals on equal-weight monthly AUC differences."""
    if (
        not a.index.equals(b.index)
        or not a.y.equals(b.y)
        or not a.funded.equals(b.funded)
    ):
        raise ValueError("Pairs must refer to the same loans in the same order")
    deltas = []
    for _, g in a.groupby(a.funded.dt.to_period("M")):
        if g.y.nunique() == 2:
            deltas.append(
                roc_auc_score(g.y, g[x]) - roc_auc_score(g.y, b.loc[g.index, y])
            )
    delta = np.asarray(deltas)
    n = len(delta)
    if n < 6:
        raise ValueError("Too few informative months for bootstrap")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - 2, size=(3000, (n + 2) // 3))
    idx = (starts[:, :, None] + np.arange(3)).reshape(3000, -1)[:, :n]
    lo, hi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
    return dict(
        months_used=n,
        total_months=int(a.funded.dt.to_period("M").nunique()),
        mean_monthly_delta=float(delta.mean()),
        low=float(lo),
        high=float(hi),
    )


def psi(reference, test):
    """Training deciles for numeric values, original levels for categories."""
    if pd.api.types.is_numeric_dtype(reference):
        cut = np.unique(reference.dropna().quantile(np.arange(0.1, 1, 0.1)))
        cuts = np.r_[-np.inf, cut, np.inf]
        reference = pd.cut(reference, cuts)
        test = pd.cut(test, cuts)

    def counts(z):
        return z.astype("string").fillna("MISSING").value_counts()

    c = (
        pd.concat([counts(reference), counts(test)], axis=1).fillna(0).astype(float)
        + 0.5
    )
    p, q = (c / c.sum()).to_numpy().T
    return float(((p - q) * np.log(p / q)).sum())
