"""Bootstrap fixed test predictions: python -m trial_outcomes.uncertainty --help."""

from __future__ import annotations

import argparse
from io import BytesIO
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .evaluation import MODEL_LABELS, plt, save_figure

LOGGER = logging.getLogger(__name__)
PHASES = ("I", "II", "III")
METRICS = {
    "average_precision": average_precision_score,
    "roc_auc": roc_auc_score,
    "brier": brier_score_loss,
}


def validate_predictions(frame, models):
    """Reject partial cohorts or invalid probabilities rather than silently dropping rows."""
    required = ["nctid", "label", *models]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(missing)}")
    if not models or len(models) != len(set(models)):
        raise ValueError("Model columns must be nonempty and unique.")
    frame = frame.loc[:, required].copy()
    if frame.nctid.isna().any():
        raise ValueError("NCT IDs must be nonempty and unique within a phase.")
    frame["nctid"] = frame.nctid.astype(str).str.strip()
    if frame.nctid.eq("").any() or frame.nctid.duplicated().any():
        raise ValueError("NCT IDs must be nonempty and unique within a phase.")
    if not frame.label.isin([0, 1]).all() or frame.label.nunique() != 2:
        raise ValueError("Labels must contain both binary outcome classes (0 and 1).")
    for model in models:
        try:
            values = pd.to_numeric(frame[model], errors="raise").to_numpy(dtype=float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{model}: probabilities must be numeric.") from error
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{model}: probabilities must be finite and in [0, 1].")
        frame[model] = values
    # A row permutation must not change seeded results or pairing across model columns.
    return frame.sort_values("nctid").reset_index(drop=True)


def bootstrap_tables(frame, models, comparisons, *, n_resamples=2000, confidence=0.95, seed=42):
    """Paired percentile intervals, conditional on the observed class counts.

    Each replicate samples trials with replacement separately within each label.
    The same sampled indices are used for every model and metric. Comparisons
    are (model, reference) pairs; all differences are model minus reference.
    """
    if not isinstance(n_resamples, int) or isinstance(n_resamples, bool) or n_resamples < 2:
        raise ValueError("n_resamples must be an integer of at least 2.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    if any(model not in models or reference not in models for model, reference in comparisons):
        raise ValueError("Every comparison must refer to evaluated model columns.")
    frame = validate_predictions(frame, models)
    y = frame.label.to_numpy(dtype=int)
    probabilities = frame[models].to_numpy(dtype=float)
    strata = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(seed)

    def measure(indices):
        return np.array([
            [metric(y[indices], probabilities[indices, column]) for metric in METRICS.values()]
            for column in range(len(models))
        ])

    point = measure(np.arange(len(y)))
    samples = np.empty((n_resamples, len(models), len(METRICS)))
    for replicate in range(n_resamples):
        indices = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in strata])
        samples[replicate] = measure(indices)
    quantiles = [(1 - confidence) / 2, (1 + confidence) / 2]
    bounds = np.quantile(samples, quantiles, axis=0)
    common = {
        "n": len(y), "success_rate": float(y.mean()), "confidence": confidence,
        "n_resamples": n_resamples, "method": "paired_stratified_percentile",
    }
    metric_rows = []
    for column, model in enumerate(models):
        for index, metric in enumerate(METRICS):
            metric_rows.append({
                **common, "model": model, "metric": metric,
                "estimate": point[column, index],
                "ci_lower": bounds[0, column, index], "ci_upper": bounds[1, column, index],
            })
    comparison_rows = []
    for model, reference in comparisons:
        column, reference_column = models.index(model), models.index(reference)
        differences = samples[:, column] - samples[:, reference_column]
        bounds = np.quantile(differences, quantiles, axis=0)
        for index, metric in enumerate(METRICS):
            lower, upper = bounds[:, index]
            comparison_rows.append({
                **common, "model": model, "reference": reference, "metric": metric,
                "difference": "model_minus_reference", "higher_is_better": metric != "brier",
                "estimate": point[column, index] - point[reference_column, index],
                "ci_lower": lower, "ci_upper": upper,
                "includes_zero": bool(lower <= 0 <= upper),
            })
    return pd.DataFrame(metric_rows), pd.DataFrame(comparison_rows)


def comparison_figure(comparisons, destination):
    """Show paired AP differences and the probability-quality change after calibration."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    benchmark = comparisons.loc[
        comparisons.metric.eq("average_precision")
        & comparisons.reference.isin(["hint_recomputed", "area_heuristic"])
    ]
    calibration = comparisons.loc[
        comparisons.metric.eq("brier")
        & ~comparisons.reference.isin(["hint_recomputed", "area_heuristic"])
    ]
    for ax, table, calibration_panel in zip(axes, (benchmark, calibration), (False, True)):
        labels = []
        for position, row in enumerate(table.itertuples(index=False)):
            # Brier is a loss: flip its model-minus-reference difference for an improvement axis.
            value, lower, upper = row.estimate, row.ci_lower, row.ci_upper
            if calibration_panel:
                value, lower, upper = -value, -upper, -lower
            ax.hlines(position, lower, upper, color="#147d92", linewidth=2)
            ax.plot(value, position, "o", color="#147d92")
            reference = MODEL_LABELS.get(row.reference, row.reference)
            labels.append(f"Phase {row.phase}" if calibration_panel else f"{row.phase}: vs {reference}")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("Brier improvement (raw - Platt)" if calibration_panel else "AP difference (Platt - reference)")
        ax.set_title("Effect of Platt calibration" if calibration_panel else "Comparison with benchmarks")
    confidence = comparisons.confidence.iloc[0]
    figure.suptitle(
        f"Fixed-model test uncertainty: {100 * confidence:g}% paired bootstrap intervals\n"
        "Right of zero favors Platt; intervals condition on observed class counts",
        fontsize=12,
    )
    save_figure(figure, destination)


def analyze_run(input_dir, output_dir, phases=PHASES, *, n_resamples=2000, confidence=0.95, seed=42):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    phases = list(phases)
    if not phases or len(set(phases)) != len(phases) or any(phase not in PHASES for phase in phases):
        raise ValueError("Choose distinct phases from I, II, III.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Use a new or empty output directory: {output_dir}")

    inputs, metadata = [], {
        "seed": seed, "n_resamples": n_resamples, "confidence": confidence,
        "method": "paired_stratified_percentile", "resampling_unit": "trial within phase and outcome class",
        "difference": "model_minus_reference; negative favors model for Brier, positive for AP and ROC-AUC",
        "limitations": [
            "Conditional on fixed fitted models, calibration mappings and observed class counts.",
            "Does not include training variability, prevalence shift, label error or feature-timing uncertainty.",
            "Assumes independent trials within each phase; phases are not pooled because IDs can overlap.",
            "Pointwise intervals, not adjusted for multiple comparisons; inclusion of zero is not equivalence.",
            "Post-hoc uncertainty analysis only; do not use the test results to retune or reselect models.",
        ],
        "versions": {package: version(package) for package in ("numpy", "pandas", "scikit-learn", "matplotlib")},
        "phases": {},
    }
    # Validate every phase before spending time resampling or creating output files.
    for phase in phases:
        directory = input_dir / f"phase_{phase}"
        prediction_bytes = (directory / "test_predictions.csv").read_bytes()
        selection_bytes = (directory / "selection.json").read_bytes()
        selection = json.loads(selection_bytes)
        raw_model = selection["model"]
        if not isinstance(raw_model, str) or not raw_model.strip():
            raise ValueError(f"Phase {phase}: selection.json must name the selected model.")
        if selection.get("phase", phase) != phase:
            raise ValueError(f"Phase {phase}: selection.json names a different phase.")
        if raw_model in {"final_platt", "final_isotonic", "hint_recomputed", "area_heuristic", "zero_rule"}:
            raise ValueError(f"Phase {phase}: selection.json must name the uncalibrated selected model.")
        frame = pd.read_csv(BytesIO(prediction_bytes))
        models = ["final_platt", "area_heuristic", raw_model]
        comparators = ["area_heuristic", raw_model]
        if "hint_recomputed" in frame.columns:
            models.append("hint_recomputed")
            comparators.insert(0, "hint_recomputed")
        else:
            LOGGER.warning("Phase %s: no released HINT predictions; skipping the paired HINT comparison.", phase)
        frame = validate_predictions(frame, models)
        inputs.append((phase, frame, models, [("final_platt", reference) for reference in comparators]))
        metadata["phases"][phase] = {
            "prediction_file": f"phase_{phase}/test_predictions.csv",
            "predictions_sha256": sha256(prediction_bytes).hexdigest(),
            "selection_sha256": sha256(selection_bytes).hexdigest(),
            "raw_model": raw_model, "hint_available": "hint_recomputed" in models,
            "n": len(frame), "successes": int(frame.label.sum()),
            "seed_sequence_entropy": [seed, PHASES.index(phase)],
        }

    metric_tables, comparison_tables = [], []
    for phase, frame, models, pairs in inputs:
        LOGGER.info("Phase %s: %d paired bootstrap resamples of %d trials", phase, n_resamples, len(frame))
        metrics, comparisons = bootstrap_tables(
            frame, models, pairs, n_resamples=n_resamples, confidence=confidence,
            seed=np.random.SeedSequence([seed, PHASES.index(phase)]),
        )
        metric_tables.append(metrics.assign(phase=phase))
        comparison_tables.append(comparisons.assign(phase=phase))
    metrics, comparisons = pd.concat(metric_tables, ignore_index=True), pd.concat(comparison_tables, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics_ci.csv", index=False)
    comparisons.to_csv(output_dir / "comparisons_ci.csv", index=False)
    comparison_figure(comparisons, output_dir / "paired_comparisons.png")
    (output_dir / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    LOGGER.info("Uncertainty analysis written to %s", output_dir.resolve())
    return metrics, comparisons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/final"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/uncertainty"), help="New or empty directory.")
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        analyze_run(**vars(args))
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
