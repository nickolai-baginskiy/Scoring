"""Produce only disclosure-safe aggregates for the public repository."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .cohort import FEATURES
from .design import rolling, holdout, split
from .models import PRIMARY, PROBS, FISCAL_YEARS
from .metrics import metric, paired, wilson, buckets, psi, review_weights
from .source import WORK, save_json

SEGMENTS = ["region", "age", "size_band", "sector", "state"]


def summarize(d):
    return {k: metric(d, k) for k in PROBS}


def segments(d):
    """Apply portfolio selection first. Segment capture uses the national queue."""
    x = d.copy()
    x["size_band"] = pd.cut(
        x.amount,
        [0, 50_000, 150_000, 500_000, np.inf],
        labels=["<=50k", "50k-150k", "150k-500k", ">500k"],
    )
    for key in PRIMARY:
        x[key + "_review"] = review_weights(x[key], x.funded.dt.to_period("M"))
    out = {}
    for col in SEGMENTS:
        rows = []
        for val, g in x.groupby(col, observed=True):
            n = len(g)
            if n < 500:
                continue
            k = int(g.y.sum())
            lo, hi = wilson(k, n)
            row = dict(group=str(val), n=n, events=k, rate=k / n, lo=lo, hi=hi)
            for key in PRIMARY:
                row[key + "_expected"] = float(g[key].mean())
                row[key + "_review_rate"] = float(g[key + "_review"].mean())
                if k >= 20 and n - k >= 20:
                    from sklearn.metrics import roc_auc_score

                    row[key + "_auc"] = float(roc_auc_score(g.y, g[key]))
                    row[key + "_capture"] = float((g[key + "_review"] * g.y).sum() / k)
            rows.append(row)
        out[col] = sorted(rows, key=lambda r: -r["rate"])
    return out


def region_results(d):
    watch = d[d.region == "high"]
    normal = d[d.region == "other"]
    return {
        "n_other": len(normal),
        "rate_other": float(normal.y.mean()),
        "relative_risk": float(watch.y.mean() / normal.y.mean()),
        "experts": {k: metric(watch, k) for k in ["logit", "boost", "local_logit"]},
        "local_minus_general": paired(watch, "local_logit", watch, "logit"),
    }


def report():
    model = pd.read_parquet(
        WORK / "cohort.parquet", filters=[("model", "=", True)]
    ).reset_index(drop=True)
    fixed, walk = [
        pd.read_parquet(WORK / f"{tag}.parquet") for tag in ["fixed", "walk"]
    ]
    common = walk.loc[fixed.index]
    if not (common.funded.equals(fixed.funded) and common.y.equals(fixed.y)):
        raise AssertionError("Fixed and rolling predictions do not align")
    summary = {}
    intervals = {}
    by_fold = []
    regional = []
    for label, d in [("fixed", fixed), ("walk", walk), ("walk_common", common)]:
        summary[label] = summarize(d)
        intervals[label + "_boost_minus_logit"] = paired(d, "boost", d, "logit")
        if label == "walk_common":
            continue
        reg = region_results(d)
        save_json("regions_" + label + ".json", reg)
        save_json("bins_" + label + ".json", {k: buckets(d, k) for k in PRIMARY})
        for col, rows in segments(d).items():
            save_json(f"{label}_{col}.json", rows)
        for name, g in d.groupby("fold", sort=True):
            by_fold.append({"id": name, **{k: metric(g, k) for k in PRIMARY}})
            hh = g[g.region == "high"]
            nn = g[g.region == "other"]
            regional.append(
                dict(
                    id=name,
                    n_high=len(hh),
                    events_high=int(hh.y.sum()),
                    rate_high=float(hh.y.mean()),
                    rate_other=float(nn.y.mean()),
                    local_auc=metric(hh, "local_logit")["auc"],
                    global_auc=metric(hh, "logit")["auc"],
                )
            )
        print(
            label,
            [
                (v, round(m["auc"], 4), round(m["capture"], 4))
                for v, m in summary[label].items()
            ],
            flush=True,
        )
    for k in PRIMARY:
        intervals["walk_minus_fixed_" + k] = paired(common, k, fixed, k)
    summary["calendar_2018_on"] = {
        k: metric(walk[walk.year >= 2018], k) for k in PRIMARY
    }
    save_json("performance.json", summary)
    save_json("by_fold.json", by_fold)
    save_json("regional_folds.json", regional)
    save_json("intervals.json", intervals)
    diagnostics(model)


def diagnostics(model):
    drift = {}
    for w in [holdout(model.funded)] + [rolling(y) for y in FISCAL_YEARS]:
        tr, te = split(model, w)
        drift[w.name] = {k: round(psi(tr[k], te[k]), 6) for k in FEATURES + ["rate"]}
    save_json("drift.json", drift)
    h = model.groupby("term_audit").y.agg(["size", "sum", "mean"]).reset_index()
    h = h[h["size"] >= 500].sort_values("term_audit")
    standard = model.term_audit.isin([60, 84, 120, 300])
    save_json(
        "term_audit.json",
        dict(
            terms=h.round(7).to_dict("records"),
            common_terms={
                "n": int(standard.sum()),
                "events": int(model.y[standard].sum()),
            },
            other_or_missing={
                "n": int((~standard).sum()),
                "events": int(model.y[~standard].sum()),
            },
        ),
    )
    quality = {}
    for col in FEATURES + ["rate", "term_audit"]:
        q = model[col]
        quality[col] = dict(
            missing=int((q.isna() | q.eq("Unknown")).sum()), distinct=int(q.nunique())
        )
    save_json("quality.json", quality)


def evaluate():
    with threadpool_limits(1, user_api="blas"):
        report()
