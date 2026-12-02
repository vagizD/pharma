import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.metrics import average_precision_score

from trial_outcomes.uncertainty import analyze_run, bootstrap_tables, validate_predictions


def predictions():
    return pd.DataFrame({
        "nctid": [f"NCT{i:08d}" for i in range(8)],
        "label": [0, 1, 0, 1, 0, 1, 0, 1],
        "final_platt": [0.1, 0.8, 0.5, 0.4, 0.2, 0.7, 0.6, 0.9],
        "area_heuristic": [0.5] * 8,
        "logistic_l2": [0.2, 0.7, 0.6, 0.5, 0.3, 0.6, 0.7, 0.8],
        "hint_recomputed": [0.3, 0.7, 0.2, 0.6, 0.8, 0.5, 0.4, 0.9],
    })


class BootstrapTests(unittest.TestCase):
    def test_paired_difference_matches_manual_resampling(self):
        frame = predictions()
        models = ["final_platt", "hint_recomputed"]
        _, comparisons = bootstrap_tables(
            frame, models, [(models[0], models[1])], n_resamples=40, seed=17,
        )
        rng = np.random.default_rng(17)
        y = frame.label.to_numpy()
        differences = []
        for _ in range(40):
            indices = np.concatenate([
                rng.choice(np.flatnonzero(y == outcome), 4, replace=True) for outcome in (0, 1)
            ])
            differences.append(
                average_precision_score(y[indices], frame.final_platt.to_numpy()[indices])
                - average_precision_score(y[indices], frame.hint_recomputed.to_numpy()[indices])
            )
        result = comparisons.set_index("metric").loc["average_precision"]
        np.testing.assert_allclose([result.ci_lower, result.ci_upper], np.quantile(differences, [0.025, 0.975]))

    def test_identical_models_have_exactly_zero_paired_intervals(self):
        frame = predictions().assign(copy=lambda x: x.final_platt)
        _, comparisons = bootstrap_tables(
            frame, ["final_platt", "copy"], [("final_platt", "copy")], n_resamples=25,
        )
        np.testing.assert_array_equal(comparisons[["estimate", "ci_lower", "ci_upper"]], 0)
        self.assertTrue(comparisons.includes_zero.all())

    def test_reproducible_under_row_and_model_reordering(self):
        frame = predictions()
        models = ["final_platt", "hint_recomputed"]
        pairs = [(models[0], models[1])]
        first = bootstrap_tables(frame, models, pairs, n_resamples=30, seed=7)
        second = bootstrap_tables(frame.iloc[::-1], models[::-1], pairs, n_resamples=30, seed=7)
        assert_frame_equal(
            first[0].sort_values(["model", "metric"]).reset_index(drop=True),
            second[0].sort_values(["model", "metric"]).reset_index(drop=True),
        )
        assert_frame_equal(first[1], second[1])
        third = bootstrap_tables(frame, models, pairs, n_resamples=30, seed=8)
        self.assertFalse(first[0].equals(third[0]))

    def test_constant_scores_and_tiny_imbalanced_cohort(self):
        frame = predictions().iloc[:3]
        metrics, _ = bootstrap_tables(frame, ["area_heuristic"], [], n_resamples=20)
        expected = {"average_precision": 1 / 3, "roc_auc": 0.5, "brier": 0.25}
        for row in metrics.itertuples():
            np.testing.assert_allclose([row.estimate, row.ci_lower, row.ci_upper], expected[row.metric])

    def test_comparison_signs_for_perfect_against_wrong_predictions(self):
        frame = predictions().assign(perfect=lambda x: x.label, wrong=lambda x: 1 - x.label)
        _, comparisons = bootstrap_tables(frame, ["perfect", "wrong"], [("perfect", "wrong")], n_resamples=20)
        result = comparisons.set_index("metric")
        self.assertEqual(result.loc["brier", "estimate"], -1)
        self.assertEqual(result.loc["roc_auc", "estimate"], 1)
        self.assertFalse(result.loc["brier", "higher_is_better"])

    def test_invalid_predictions_are_rejected_without_dropping_trials(self):
        frame = predictions()
        cases = {
            "missing column": frame.drop(columns="final_platt"),
            "duplicate ID": frame.assign(nctid="NCT00000001"),
            "blank ID": frame.assign(nctid=" "),
            "missing ID": frame.assign(nctid=None),
            "single class": frame.assign(label=1),
            "invalid label": frame.assign(label=2),
            "missing label": frame.assign(label=np.nan),
            "empty": frame.iloc[:0],
        }
        for value in (np.nan, np.inf, -0.1, 1.1, "invalid"):
            cases[str(value)] = frame.assign(final_platt=value)
        for name, invalid in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                validate_predictions(invalid, ["final_platt"])
        for options in ({"n_resamples": 1}, {"n_resamples": 2.5}, {"confidence": 0}, {"confidence": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                bootstrap_tables(frame, ["final_platt"], [], **options)
        with self.assertRaisesRegex(ValueError, "comparison"):
            bootstrap_tables(frame, ["final_platt"], [("final_platt", "missing")])


class AnalysisCommandTests(unittest.TestCase):
    def write_phase(self, root, phase="I", hint=True):
        directory = root / f"phase_{phase}"
        directory.mkdir(parents=True)
        frame = predictions()
        if not hint:
            frame = frame.drop(columns="hint_recomputed")
        frame.to_csv(directory / "test_predictions.csv", index=False)
        (directory / "selection.json").write_text(json.dumps({"phase": phase, "model": "logistic_l2"}))

    def test_saved_artifacts_use_selected_raw_model_and_preserve_inputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_phase(root)
            before = {path: path.read_bytes() for path in (root / "phase_I").iterdir()}
            output = root / "analysis"
            metrics, comparisons = analyze_run(root, output, ["I"], n_resamples=12)
            self.assertEqual(len(metrics), 12)
            self.assertEqual(len(comparisons), 9)
            self.assertIn("logistic_l2", comparisons.reference.to_list())
            self.assertEqual({path.name for path in output.iterdir()}, {
                "metrics_ci.csv", "comparisons_ci.csv", "analysis_metadata.json", "paired_comparisons.png",
            })
            metadata = json.loads((output / "analysis_metadata.json").read_text())
            self.assertEqual(metadata["phases"]["I"]["raw_model"], "logistic_l2")
            self.assertEqual(len(metadata["phases"]["I"]["predictions_sha256"]), 64)
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)
            with self.assertRaisesRegex(ValueError, "new or empty"):
                analyze_run(root, output, ["I"], n_resamples=12)

    def test_missing_hint_is_explicit_and_partial_hint_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_phase(root, hint=False)
            with self.assertLogs("trial_outcomes.uncertainty", level="WARNING"):
                _, comparisons = analyze_run(root, root / "analysis", ["I"], n_resamples=12)
            self.assertNotIn("hint_recomputed", comparisons.reference.to_list())
            path = root / "phase_I" / "test_predictions.csv"
            frame = predictions()
            frame.loc[0, "hint_recomputed"] = np.nan
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "hint_recomputed"):
                analyze_run(root, root / "invalid", ["I"], n_resamples=12)
            self.assertFalse((root / "invalid").exists())

    def test_invalid_selection_is_rejected_before_creating_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_phase(root)
            path = root / "phase_I" / "selection.json"
            for selection in (
                {"model": None}, {"model": ""}, {"model": "final_platt"},
                {"model": "logistic_l2", "phase": "II"},
            ):
                path.write_text(json.dumps(selection))
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "selection.json"):
                    analyze_run(root, root / "invalid", ["I"], n_resamples=12)
                self.assertFalse((root / "invalid").exists())

    def test_phase_seed_is_independent_of_other_phases(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_phase(root, "I")
            self.write_phase(root, "II")
            all_metrics, all_comparisons = analyze_run(root, root / "both", ["II", "I"], n_resamples=12)
            metrics, comparisons = analyze_run(root, root / "one", ["I"], n_resamples=12)
            assert_frame_equal(metrics, all_metrics.loc[all_metrics.phase.eq("I")].reset_index(drop=True))
            assert_frame_equal(comparisons, all_comparisons.loc[all_comparisons.phase.eq("I")].reset_index(drop=True))
            for phases in ([], ["I", "I"], ["IV"]):
                with self.subTest(phases=phases), self.assertRaises(ValueError):
                    analyze_run(root, root / "invalid", phases, n_resamples=12)


if __name__ == "__main__":
    unittest.main()
