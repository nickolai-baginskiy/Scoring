"""Lock the outcome clock, sampling design and geographic rule before scoring."""

from dataclasses import dataclass
import math
import pandas as pd
from .cohort import AS_OF, HORIZON, START

DELAY = 3
GAP = HORIZON + DELAY
LAST = AS_OF - pd.DateOffset(months=HORIZON) + pd.Timedelta(days=1)
STATES = set(
    """AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS
MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC""".split()
)
MIN_N = 1000
PRIOR_N = 1000


@dataclass(frozen=True)
class Window:
    protocol: str
    name: str
    begin: pd.Timestamp
    embargo: pd.Timestamp
    start: pd.Timestamp
    stop: pd.Timestamp


def rolling(fy):
    """Four complete funding years, 27 months for labels plus reporting, one FY of testing."""
    start = pd.Timestamp(f"{fy - 1}-10-01")
    embargo = start - pd.DateOffset(months=GAP)
    return Window(
        "walk",
        f"FY{fy}",
        embargo - pd.DateOffset(years=4),
        embargo,
        start,
        start + pd.DateOffset(years=1),
    )


def holdout(dates):
    """Choose the nearest whole-month 80/20 cut using dates and counts only."""
    t = dates.sort_values()
    grid = pd.date_range(
        START + pd.DateOffset(years=4, months=GAP),
        LAST - pd.DateOffset(years=1),
        freq="MS",
    )

    def imbalance(date):
        n = t.searchsorted(date - pd.DateOffset(months=GAP))
        m = len(t) - t.searchsorted(date)
        return abs(n / (n + m) - 0.80) if n and m else float("inf")

    start = min(grid, key=imbalance)
    return Window(
        "fixed", "holdout", START, start - pd.DateOffset(months=GAP), start, LAST
    )


def split(d, w):
    if not (w.begin < w.embargo < w.start < w.stop <= LAST):
        raise ValueError("Invalid train/test window")
    train = d[(d.funded >= w.begin) & (d.funded < w.embargo)]
    test = d[(d.funded >= w.start) & (d.funded < w.stop)]
    if train.empty or test.empty or train.y.nunique() < 2:
        raise ValueError("Insufficient training or testing records")
    if train.funded.max() + pd.DateOffset(months=GAP) >= w.start:
        raise ValueError("Training outcomes would overlap the test origin")
    return train, test


def watchlist(train):
    """Highest smoothed training rates, 50 states and DC only."""
    h = (
        train[train.state.isin(STATES)]
        .groupby("state", observed=True)
        .y.agg(["size", "sum"])
    )
    h = h[h["size"] >= MIN_N].copy()
    h["rate"] = (h["sum"] + PRIOR_N * train.y.mean()) / (h["size"] + PRIOR_N)
    h = h.reset_index().sort_values(["rate", "state"], ascending=[False, True])
    h["high"] = range(len(h))
    h["high"] = h.high < math.ceil(len(h) * 0.2)
    return h


def map_region(state, h):
    known = h.state.to_list()
    high = h.loc[h.high, "state"].to_list()
    return (
        pd.Series("thin", index=state.index)
        .mask(state.isin(known), "other")
        .mask(state.isin(high), "high")
    )
