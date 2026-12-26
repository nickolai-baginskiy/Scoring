"""No network, row-level files or private fixtures required."""

import hashlib
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scoring.cohort import label, lagged_reference, FEATURES, age_group
from scoring.design import split, rolling, holdout, watchlist, map_region
from scoring.metrics import review_weights, paired, psi, wilson
from scoring.models import encoder, NUM, CAT, adjust
from scoring.source import verify


class TestCohort(unittest.TestCase):
    def one(self, funded="2022-01-01", event=None, status=None):
        df = pd.DataFrame(
            {
                "ApprovalDate": ["2019-02-01"],
                "FirstDisbursementDate": [funded],
                "LoanStatus": [status or ("CHGOFF" if event else "P I F")],
                "ChargeOffDate": [event],
                "GrossApproval": [10000.0],
            }
        )
        _, y, why = label(df)
        return why[0], y.iat[0]

    def test_calendar_endpoint(self):
        self.assertEqual(self.one(event="2024-01-01"), ("eligible", 1))
        self.assertEqual(self.one(event="2024-01-02"), ("eligible", 0))
        self.assertEqual(self.one("2020-02-29", "2022-02-28"), ("eligible", 1))
        self.assertEqual(self.one("2024-09-30"), ("eligible", 0))

    def test_unseasoned_early_events_are_not_selected(self):
        self.assertEqual(self.one("2024-10-01", "2024-12-01")[0], "incomplete_24m")
        self.assertEqual(self.one("2024-10-01")[0], "incomplete_24m")

    def test_status_mismatch(self):
        self.assertEqual(self.one(status="EXEMPT"), ("eligible", 0))
        self.assertEqual(self.one(status="CHGOFF")[0], "inconsistent_event")
        self.assertEqual(self.one(status="CANCLD")[0], "cancelled_or_commitment")
        self.assertEqual(self.one(event="2026-10-11")[0], "invalid_chargeoff_dates")
        self.assertEqual(self.one(event="2021-11-01")[0], "invalid_chargeoff_dates")
        self.assertEqual(self.one(funded=None)[0], "no_disbursement")

    def test_tape_no_same_day(self):
        dates = pd.Series(pd.to_datetime(["2020-05-12", "2020-05-12", "2020-05-13"]))
        d = pd.DataFrame(
            {
                "funded": pd.to_datetime(["2020-05-11"] * 101 + ["2020-05-12"] * 300),
                "rate": [4] * 101 + [15] * 300,
            }
        )
        self.assertEqual(lagged_reference(d, dates).tolist(), [4, 4, 15])

    def test_forbidden_fields(self):
        self.assertEqual(
            set(FEATURES),
            {
                "log_amount",
                "relative_rate",
                "guarantee_pct",
                "sector",
                "legal_form",
                "age",
                "method",
                "rate_type",
                "revolver",
            },
        )

    def test_unknown_category(self):
        df = pd.DataFrame(
            {**{k: [1.0, 3.0] * 150 for k in NUM}, **{k: ["old"] * 300 for k in CAT}}
        )
        tr = encoder(NUM).fit(df)
        self.assertEqual(
            tr.transform(df[:1].assign(method="NEW")).shape[1],
            len(tr.get_feature_names_out()),
        )
        self.assertEqual(
            age_group(
                pd.Series(["Less than 4 years old but at least 3", None])
            ).tolist(),
            ["Established", "Unknown"],
        )


class TestDesign(unittest.TestCase):
    def test_exact_4_to_1(self):
        w = rolling(2024)
        self.assertEqual(w.begin + pd.DateOffset(months=48), w.embargo)
        self.assertEqual(w.embargo + pd.DateOffset(months=27), w.start)
        self.assertEqual(w.start + pd.DateOffset(months=12), w.stop)
        self.assertEqual(rolling(2023).stop, w.start)
        d = pd.DataFrame(
            dict(
                funded=[
                    w.begin,
                    w.embargo - pd.Timedelta(days=1),
                    w.embargo,
                    w.start,
                    w.stop,
                ],
                y=[0, 1, 1, 0, 1],
            )
        )
        a, b = split(d, w)
        self.assertEqual(a.index.tolist(), [0, 1])
        self.assertEqual(b.index.tolist(), [3])

    def test_holdout_dates_only(self):
        dates = pd.Series(pd.date_range("2010-01-01", "2024-09-30"))
        w = holdout(dates)
        n = (dates < w.embargo).sum()
        m = (dates >= w.start).sum()
        self.assertLess(abs(n / (n + m) - 0.80), 0.005)
        self.assertEqual(w, holdout(dates.sample(frac=1, random_state=1)))

    def test_geography_small_cells(self):
        d = pd.DataFrame(
            dict(
                state=["TX"] * 2000 + ["NY"] * 2300 + ["GU"] * 55,
                y=[1] * 100 + [0] * 1900 + [0] * 2300 + [1] * 55,
            )
        )
        h = watchlist(d)
        self.assertEqual(
            map_region(pd.Series(["TX", "NY", "GU", "WA"]), h).tolist(),
            ["high", "other", "thin", "thin"],
        )


class TestMetrics(unittest.TestCase):
    def test_budget_fractional_tie(self):
        r = review_weights(
            pd.Series([0.9, 0.5, 0.5, 0, 0.4, 0.4]), pd.Series([1, 1, 1, 1, 2, 2]), 0.5
        )
        np.testing.assert_allclose(r, [1, 0.5, 0.5, 0, 0.5, 0.5])
        with self.assertRaises(ValueError):
            review_weights(pd.Series([0.1]), pd.Series([1]), 0)

    def test_paired_and_calibration(self):
        d = pd.DataFrame(
            {
                "funded": pd.date_range("2020-01-01", periods=12, freq="MS").repeat(2),
                "y": [0, 1] * 12,
                "p": [0.2, 0.9] * 12,
            }
        )
        self.assertEqual(paired(d, "p", d, "p")["low"], 0)
        with self.assertRaises(ValueError):
            paired(d, "p", d.iloc[::-1], "p")
        np.testing.assert_allclose(adjust(d.p, 0, 1), d.p)
        self.assertAlmostEqual(psi(d.p, d.p), 0.0)
        lo, hi = wilson(5, 100)
        self.assertLess(lo, 0.05)
        self.assertGreater(hi, 0.05)

    def test_pin_digest(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.csv"
            p.write_bytes(b"loan")
            spec = {"bytes": 4, "sha256": hashlib.sha256(b"loan").hexdigest()}
            verify(p, spec)
            p.write_bytes(b"lost")
            with self.assertRaises(ValueError):
                verify(p, spec)


if __name__ == "__main__":
    unittest.main()
