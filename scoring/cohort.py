"""Eligibility and feature engineering. All status fields stay outside the feature list."""

from collections import Counter
import numpy as np
import pandas as pd
from .source import SNAPSHOT, RAW, WORK, save_json, download

AS_OF = pd.Timestamp(SNAPSHOT["as_of"])
HORIZON = 24
START = pd.Timestamp("2010-01-01")
COLS = """AsOfDate Program ApprovalFY ApprovalDate FirstDisbursementDate LoanStatus
ChargeOffDate GrossApproval SBAGuaranteedApproval InitialInterestRate TermInMonths
FixedorVariableInterestInd ProcessingMethod BusinessAge BusinessType RevolverStatus
NaicsCode ProjectState GrossChargeOffAmount""".split()
NUM = ["log_amount", "guarantee_pct", "relative_rate"]
CAT = ["rate_type", "method", "age", "legal_form", "revolver", "sector"]
FEATURES = NUM + CAT


def clean_category(series):
    return series.astype("string").str.strip().replace("", pd.NA).fillna("Unknown")


def age_group(age):
    s = clean_category(age)
    # SBA changed the age buckets. Categories overlapping the two-year
    # boundary cannot be reconstructed more finely.
    return np.select(
        [
            s.str.startswith("Startup").to_numpy(bool),
            s.str.startswith("New").to_numpy(bool),
            s.eq("Change of Ownership").to_numpy(bool),
            s.str.startswith(("Existing", "Less than")).to_numpy(bool),
        ],
        ["Startup", "New", "Ownership change", "Established"],
        default="Unknown",
    )


def label(d, as_of=AS_OF):
    """Mutually exclusive first failure. Retain exempt, seasoned, funded loans."""
    funded = pd.to_datetime(d.FirstDisbursementDate, format="%Y-%m-%d", errors="raise")
    approved = pd.to_datetime(d.ApprovalDate, format="%Y-%m-%d", errors="raise")
    event = pd.to_datetime(d.ChargeOffDate, format="%Y-%m-%d", errors="raise")
    status = d.LoanStatus.str.replace(r"\s+", "", regex=True).fillna("Unknown")
    end = funded + pd.DateOffset(months=HORIZON)
    conditions = [
        ("cancelled_or_commitment", status.isin(["CANCLD", "COMMIT"])),
        ("no_disbursement", funded.isna()),
        (
            "invalid_funding_dates",
            approved.isna() | (funded < approved) | (funded > as_of),
        ),
        ("incomplete_24m", end > as_of),
        ("unrecognized_status", ~status.isin(["CHGOFF", "PIF", "EXEMPT"])),
        ("inconsistent_event", status.eq("CHGOFF") != event.notna()),
        ("invalid_chargeoff_dates", (event < funded) | (event > as_of)),
        ("invalid_approval_amount", ~(d.GrossApproval > 0)),
    ]
    reasons = np.select(
        [x.to_numpy(bool) for _, x in conditions],
        [key for key, _ in conditions],
        default="eligible",
    )
    y = ((event >= funded) & (event <= end)).astype("int8")
    return funded, y, reasons


def reduce_chunk(d):
    funded, y, reasons = label(d)
    take = reasons == "eligible"
    x = d.loc[take]
    z = pd.DataFrame(index=x.index)
    z["funded"] = funded[take]
    z["year"] = z.funded.dt.year.astype("int16")
    z["y"] = y[take]
    z["amount"] = x.GrossApproval
    z["charge_amount"] = x.GrossChargeOffAmount.where(z.y.eq(1), 0)
    z["approval_fy"] = x.ApprovalFY.astype("int16")
    z["log_amount"] = np.log(x.GrossApproval)
    pct = 100 * x.SBAGuaranteedApproval / x.GrossApproval
    z["guarantee_pct"] = pct.where(pct.between(0, 100))
    z["term_audit"] = x.TermInMonths.where(x.TermInMonths.between(1, 360))
    z["rate"] = x.InitialInterestRate.where(x.InitialInterestRate.between(0.01, 40))
    z["rate_type"] = clean_category(x.FixedorVariableInterestInd)
    z["revolver"] = clean_category(x.RevolverStatus).replace({"0": "N", "1": "Y"})
    z["legal_form"] = clean_category(x.BusinessType)
    z["method"] = clean_category(x.ProcessingMethod)
    z["age"] = age_group(x.BusinessAge)
    z["state"] = clean_category(x.ProjectState)
    z["sector"] = (
        x.NaicsCode.astype("string")
        .str.extract(r"^(\d\d)\d{4}$", expand=False)
        .fillna("Unknown")
    )
    return z, Counter(reasons.tolist())


def lagged_reference(tape, dates):
    """Reference from [t-90 days, t). No outcome screen, no same-day loans."""
    rates = tape.set_index("funded").rate
    days = pd.DatetimeIndex(dates.unique()).sort_values()
    # Insert a sentinel before the first loan on each requested day.
    timeline = pd.concat([pd.Series(np.nan, index=days), rates]).sort_index(
        kind="stable"
    )
    prior = timeline.rolling("90D", min_periods=100, closed="left").median()
    return dates.map(prior[~prior.index.duplicated(keep="first")])


def prepare():
    download(offline=True)
    WORK.mkdir(exist_ok=True, parents=True)
    parts, flows, fy_counts, tape = [], {}, Counter(), []
    for spec in SNAPSHOT["sources"]:
        file = spec["file"]
        counts = Counter()
        for d in pd.read_csv(
            RAW / file,
            usecols=COLS,
            chunksize=100_000,
            dtype={
                "NaicsCode": "string",
                "FixedorVariableInterestInd": "string",
                "ChargeOffDate": "string",
                "InitialInterestRate": float,
            },
            encoding="latin1",
        ):
            if not (
                d.AsOfDate.eq(SNAPSHOT["as_of"]).all()
                and d.Program.str.strip().eq("7A").all()
                and d.ApprovalFY.between(spec["fy_min"], spec["fy_max"]).all()
            ):
                raise ValueError("Wrong snapshot, program or fiscal year")
            fy_counts.update(d.ApprovalFY.tolist())
            # Build the rate history BEFORE any outcome or seasoning filters.
            f = pd.to_datetime(d.FirstDisbursementDate, format="%Y-%m-%d")
            a = pd.to_datetime(d.ApprovalDate, format="%Y-%m-%d")
            ok = (a <= f) & (f <= AS_OF) & d.InitialInterestRate.between(0.01, 40)
            tape.append(
                pd.DataFrame({"funded": f[ok], "rate": d.InitialInterestRate[ok]})
            )
            z, reasons = reduce_chunk(d)
            counts.update(reasons)
            for name in CAT + ["state"]:
                z[name] = z[name].astype("category")
            parts.append(z)
        flows[file] = dict(sorted(counts.items()))
        print(file, sum(counts.values()), counts["eligible"], flush=True)
    z = pd.concat(parts, ignore_index=True)
    del parts
    for name in CAT + ["state"]:
        z[name] = z[name].astype("category")
    z = z.sort_values("funded", kind="stable", ignore_index=True)
    rates = pd.concat(tape, ignore_index=True).sort_values("funded", kind="stable")
    ref = lagged_reference(rates, z.funded)
    z["relative_rate"] = z.rate - ref
    z["model"] = (z.funded >= START) & (z.approval_fy >= 2010)
    z.to_parquet(WORK / "cohort.parquet", index=False)
    flow = sum((Counter(v) for v in flows.values()), Counter())
    assert sum(flow.values()) == sum(fy_counts.values()) and len(z) == flow["eligible"]
    audit = dict(
        as_of=SNAPSHOT["as_of"],
        raw=sum(flow.values()),
        waterfall=dict(flow),
        sources=flows,
        approvals_by_fy=dict(sorted(fy_counts.items())),
        model_rows=int(z.model.sum()),
        events=int(z.y.sum()),
        model_events=int(z.loc[z.model, "y"].sum()),
    )
    save_json("audit.json", audit)
    v = z.groupby("year").agg(
        loans=("y", "size"),
        events=("y", "sum"),
        approvals_usd=("amount", "sum"),
        gross_charged_usd=("charge_amount", "sum"),
        valid_rate=("rate", "count"),
        model_rows=("model", "sum"),
    )
    v["event_rate"] = v.events / v.loans
    save_json("vintages.json", v.reset_index().round(8).to_dict("records"))
    print(audit["waterfall"], audit["model_rows"], audit["events"])
