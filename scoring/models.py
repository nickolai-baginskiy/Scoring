"""Fixed holdout and rolling 4:1 scoring at first disbursement."""

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from .cohort import CAT, NUM, FEATURES
from .design import rolling, holdout, split, watchlist, map_region
from .source import WORK, save_json

FISCAL_YEARS = range(2018, 2025)
PRIMARY = ("logit", "boost")
AUDIT = "term_probe"
PROBS = ["base", "logit", "boost", "logit_cal", "boost_cal", "nominal", AUDIT]


def encoder(numbers):
    return ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numbers,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200),
                CAT,
            ),
        ],
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )


def classifier(kind):
    if kind in ("logit", "nominal"):
        return LogisticRegression(C=0.3, solver="lbfgs", max_iter=400, tol=1e-8)
    return LGBMClassifier(
        n_estimators=130,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=5,
        min_child_samples=350,
        reg_lambda=3.0,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        random_state=41,
        verbosity=-1,
    )


def logits(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7)).reshape(-1, 1)


def predict(est, x):
    if isinstance(est, LGBMClassifier):
        return est.booster_.predict(x, num_threads=4)
    return est.predict_proba(x)[:, 1]


def calibrate(p, y):
    # Affine transformation of raw log odds. Preserve ranking within a vintage.
    fit = LogisticRegression(C=1e5, max_iter=200, tol=1e-10).fit(logits(p), y)
    if fit.coef_[0, 0] <= 0:
        raise ValueError("Nonpositive calibration slope")
    return float(fit.intercept_[0]), float(fit.coef_[0, 0])


def adjust(p, intercept, slope):
    return expit(intercept + slope * logits(p).ravel())


def fit_fold(d, w):
    train, test = split(d, w)
    # Last 12 months of TRAIN are a calibration exercise. Primary models refit on all four years.
    cut = w.embargo - pd.DateOffset(years=1)
    inner, cal = train[train.funded < cut], train[train.funded >= cut]
    h = watchlist(train)
    pred = test[
        ["funded", "year", "amount", "charge_amount", "age", "sector", "state", "y"]
    ].copy()
    pred["fold"] = w.name
    pred["region"] = map_region(test.state, h)
    pred["base"] = train.y.mean()
    meta = {
        "id": w.name,
        "protocol": w.protocol,
        "bounds": [str(t.date()) for t in (w.begin, w.embargo, w.start, w.stop)],
        "embargo_n": int(((d.funded >= w.embargo) & (d.funded < w.start)).sum()),
        "high_states": h.loc[h.high, "state"].tolist(),
        "eligible_states": len(h),
    }
    for label, frame in zip(["train", "cal_subset", "test"], (train, cal, test)):
        meta[label] = {
            "n": len(frame),
            "events": int(frame.y.sum()),
            "from": str(frame.funded.min().date()),
            "to": str(frame.funded.max().date()),
        }
    for keys, numbers in [
        (PRIMARY, NUM),
        (("nominal",), [*NUM[:-1], "rate"]),
        ((AUDIT,), [*NUM, "term_audit"]),
    ]:
        cols = numbers + CAT
        prep = encoder(numbers)
        x = prep.fit_transform(train[cols])
        t = prep.transform(test[cols])
        if keys == PRIMARY:
            sub = encoder(numbers)
            u = sub.fit_transform(inner[cols])
            v = sub.transform(cal[cols])
        for key in keys:
            model = classifier(key).fit(x, train.y)
            pt = predict(model, t)
            pred[key] = pt
            if key in PRIMARY:
                provisional = classifier(key).fit(u, inner.y)
                a, s = calibrate(predict(provisional, v), cal.y)
                pred[key + "_cal"] = adjust(pt, a, s)
                meta[key + "_cal"] = {"offset": round(a, 8), "slope": round(s, 8)}
                if w.name == "FY2024":
                    joblib.dump(
                        (prep, model, 0.0, 1.0), WORK / f"{key}.joblib", compress=3
                    )
            if w.name == "FY2024" and key == "logit":
                terms = [
                    {"feature": name, "weight": round(float(vv), 7)}
                    for name, vv in zip(prep.get_feature_names_out(), model.coef_[0])
                ]
                normal = prep.named_transformers_["num"]
                save_json(
                    "coefficients.json",
                    {
                        "fold": w.name,
                        "intercept": float(model.intercept_[0]),
                        "terms": terms,
                        "scaling": {
                            k: {"mean": float(m), "std": float(sd), "impute": float(md)}
                            for k, m, sd, md in zip(
                                NUM,
                                normal[-1].mean_,
                                normal[-1].scale_,
                                normal[0].statistics_,
                            )
                        },
                    },
                )
    # Local expert compared with the national logit on precisely the same watchlist loans.
    local = train[map_region(train.state, h).eq("high")]
    mask = pred.region.eq("high")
    prep = encoder(NUM)
    m = classifier("logit").fit(prep.fit_transform(local[FEATURES]), local.y)
    pred["local_logit"] = np.nan
    pred.loc[mask, "local_logit"] = predict(m, prep.transform(test.loc[mask, FEATURES]))
    meta["local_train"] = {"n": len(local), "events": int(local.y.sum())}
    if not np.isfinite(pred[PROBS]).all().all() or not pred.local_logit.notna().equals(
        mask
    ):
        raise ValueError("Incomplete predictions")
    return pred, meta


def train_models():
    d = pd.read_parquet(
        WORK / "cohort.parquet", filters=[("model", "=", True)]
    ).reset_index(drop=True)
    windows = [holdout(d.funded)] + [rolling(fy) for fy in FISCAL_YEARS]
    history = []
    frames = []
    with threadpool_limits(1, user_api="blas"):
        for w in windows:
            frame, meta = fit_fold(d, w)
            print(w.name, meta["train"], meta["test"], meta["high_states"], flush=True)
            frames.append(frame)
            history.append(meta)
    fixed = frames[0]
    walk = pd.concat(frames[1:], verify_integrity=True)
    assert len(walk) == (d.funded >= windows[1].start).sum()
    assert fixed.index.isin(walk.index).all()
    for name, frame in [("fixed", fixed), ("walk", walk)]:
        frame.to_parquet(WORK / f"{name}.parquet", index=True)
    save_json("folds.json", history)


def score_examples(examples):
    """Reproduce the last historical logit score. Examples have no outcome fields."""
    prep, model, a, s = joblib.load(WORK / "logit.joblib")
    df = pd.DataFrame(examples)
    if set(df.columns) != set(FEATURES):
        raise ValueError(
            "Supply exactly the engineered fields in the feature allowlist"
        )
    x = prep.transform(df[FEATURES])
    p = adjust(predict(model, x), a, s)
    factor = 20 / np.log(2)
    score = 600 + factor * (-logits(p).ravel() - np.log(50))
    contributions = x.toarray() * (-factor * s * model.coef_[0])
    base = 600 + factor * (-a - s * model.intercept_[0] - np.log(50))
    assert np.allclose(score, base + contributions.sum(axis=1))
    results = []
    for prob, points, terms in zip(p, score, contributions):
        detail = {
            k: round(float(v), 3)
            for k, v in zip(prep.get_feature_names_out(), terms)
            if v != 0
        }
        results.append(
            dict(
                p24=float(prob),
                score=float(points),
                base_points=float(base),
                contributions=detail,
            )
        )
    return results
