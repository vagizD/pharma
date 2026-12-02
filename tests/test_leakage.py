import unittest
from datetime import date

import pandas as pd

from trial_outcomes.data import choose_snapshot, date_bounds
from trial_outcomes.features import SponsorHistory, make_features


def protocol(start, posted=None, enrollment_type="ESTIMATED"):
    return {
        "statusModule": {
            "startDateStruct": {"date": start},
            "lastUpdatePostDateStruct": {"date": posted},
        },
        "designModule": {"enrollmentInfo": {"type": enrollment_type, "count": 25}},
    }


class LeakageTests(unittest.TestCase):
    def test_snapshot_must_precede_both_start_bounds(self):
        current = protocol("2014-02", "2016-04-01")
        early = protocol("2014-03-01")
        late = protocol("2014-03-01")
        self.assertEqual(
            choose_snapshot(current, [("2014-01-31", early), ("2014-02-01", late)]),
            ("2014-01-31", early),
        )
        self.assertEqual(choose_snapshot(current, [("2014-02", early)]), ("", {}))
        self.assertEqual(date_bounds("2024-02"), (date(2024, 2, 1), date(2024, 2, 29)))

    def test_actual_enrollment_and_unverified_fields_never_enter_strict_mode(self):
        top = pd.DataFrame([{
            "nctid": "NCT00000001", "phase": "I", "split": "train", "status": "terminated",
            "why_stop": "endpoint missed", "label": 0, "criteria": "unversioned",
            "diseases": "['cancer']", "icdcodes": "['C71.9']", "drugs": "['a drug']",
        }])
        current = {"NCT00000001": protocol("2014-02-01", "2014-01-01", "ACTUAL")}
        features, provenance = make_features(top, current, {}, strict=True)
        self.assertTrue(provenance.prestart_snapshot.iloc[0])
        self.assertTrue(pd.isna(features.planned_enrollment.iloc[0]))
        self.assertTrue(pd.isna(features.eligibility_text.iloc[0]))
        self.assertTrue(pd.isna(features.num_drugs.iloc[0]))
        self.assertEqual(features.therapeutic_area.iloc[0], "Unknown")
        self.assertTrue({"status", "why_stop", "label", "nctid"}.isdisjoint(features.columns))

    def test_sponsor_history_excludes_same_day_future_and_unfitted_trials(self):
        top = pd.DataFrame([{
            "nctid": f"NCT0000000{index}", "phase": "I", "split": "train",
            "criteria": "", "diseases": "[]", "icdcodes": "[]", "drugs": "[]",
        } for index in range(1, 5)])
        registry = {}
        for nctid, start in zip(top.nctid, ["2014-01", "2014-02-01", "2014-02-01", "2014-03-01"]):
            row = protocol(start, "2013-01-01")
            row["sponsorCollaboratorsModule"] = {"leadSponsor": {"name": "Sponsor"}}
            registry[nctid] = row
        features, _ = make_features(top, registry, {}, strict=False)
        transform = SponsorHistory().fit(features.iloc[[0, 1, 3]])
        self.assertEqual(transform.transform(features).sponsor_prior_trials.tolist(), [0, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
