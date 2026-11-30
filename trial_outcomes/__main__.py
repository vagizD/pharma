"""Run the three independent phase experiments."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from .data import (
    HINT_REVISION, PHASES, TOP_CUTOFF, TOP_REVISION, date_bounds, hint_predictions, load_registry,
    load_snapshots, load_top,
)
from .evaluation import evaluation_figures, individual_results, metric_table, validation_curve
from .features import make_features
from .interpretation import explain, model_importance
from .models import SEED, Baselines, CalibratedModel, fit_candidates, selected_features

LOGGER = logging.getLogger(__name__)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-dir", type=Path, default=Path("data/top"))
    parser.add_argument("--hint-dir", type=Path, default=Path("data/hint"))
    parser.add_argument("--registry-cache", type=Path, default=Path("data/registry"))
    parser.add_argument("--registry", choices=("auto", "off", "required"), default="auto",
                        help="Use live or cached ClinicalTrials.gov records, or disable the join.")
    parser.add_argument("--offline", action="store_true", help="Use cached datasets and make no network calls.")
    parser.add_argument("--snapshots", type=Path, help="Optional archived registry versions as JSONL.")
    parser.add_argument("--strict-prestart", action="store_true",
                        help="Use trials with dated pre-start snapshots and exclude unverified TOP features.")
    parser.add_argument("--verified-time", action="store_true",
                        help="Keep only rows with registry dates consistent with the published 2014 cutoff.")
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    parser.add_argument("--output-dir", type=Path, help="A new or empty output directory.")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--boosting", choices=("auto", "sklearn"), default="auto")
    parser.add_argument("--explanations", choices=("auto", "permutation"), default="auto")
    parser.add_argument("--funding-threshold", type=float, default=0.5)
    parser.add_argument("--trial-cost", type=float, default=10_000_000)
    parser.add_argument("--missed-success-cost", type=float, default=10_000_000)
    args = parser.parse_args()
    if not 0 < args.funding_threshold < 1:
        parser.error("--funding-threshold must be between 0 and 1.")
    if any(not 0 <= value < float("inf") for value in (args.trial_cost, args.missed_success_cost)):
        parser.error("Scenario costs must be finite and nonnegative.")
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    if args.verified_time and args.registry == "off":
        parser.error("--verified-time requires current registry dates.")
    args.phases = list(dict.fromkeys(args.phases))
    return args


def temporal_relation(row) -> str:
    if row.split == "test":
        lower, upper = date_bounds(row.registry_start)
        consistent = lower and lower >= TOP_CUTOFF
        inconsistent = upper and upper < TOP_CUTOFF
    elif row.registry_completion_type == "ACTUAL":
        lower, upper = date_bounds(row.registry_completion)
        consistent = upper and upper < TOP_CUTOFF
        inconsistent = lower and lower >= TOP_CUTOFF
    else:
        consistent = inconsistent = False
    if consistent:
        return "consistent_with_cutoff"
    if inconsistent:
        return "inconsistent_with_cutoff"
    return "missing_or_ambiguous"


def data_audit(top, provenance, destination):
    counts = top.groupby(["phase", "split"], sort=False).label.agg(n="size", successes="sum", success_rate="mean")
    coverage = provenance.groupby(["phase", "split"], sort=False)[
        ["registry_matched", "prestart_snapshot", "included_in_run"]
    ].sum()
    counts.join(coverage).to_csv(destination / "data_summary.csv")
    top.groupby(["phase", "split", "status", "label"]).size().rename("n").to_csv(destination / "status_leakage_audit.csv")
    top.assign(why_stop_present=top.why_stop.str.strip().ne("")).groupby(
        ["phase", "split", "why_stop_present", "label"]
    ).size().rename("n").to_csv(destination / "stop_reason_leakage_audit.csv")
    cross_phase = top.groupby("nctid").phase.nunique()
    cross_phase[cross_phase > 1].rename("phase_count").to_csv(destination / "cross_phase_ids.csv")

    temporal_rows = []
    for (phase, split), group in provenance.groupby(["phase", "split"], sort=False):
        relation = group.temporal_relation.value_counts()
        temporal_rows.append({
            "phase": phase, "split": split, "published_cutoff": TOP_CUTOFF,
            "date_field": "registry_start" if split == "test" else "registry_actual_completion",
            **{key: int(relation.get(key, 0)) for key in (
                "consistent_with_cutoff", "inconsistent_with_cutoff", "missing_or_ambiguous",
            )},
        })
    pd.DataFrame(temporal_rows).to_csv(destination / "temporal_audit.csv", index=False)
    provenance.to_csv(destination / "feature_provenance.csv", index=False)


def run_phase(phase, top, features, args, destination, cache):
    directory = destination / f"phase_{phase}"
    directory.mkdir()
    train = top.loc[top.split.eq("train")]
    valid = top.loc[top.split.eq("valid")]
    test = top.loc[top.split.eq("test")]
    X_train, X_valid, X_test = (features.loc[frame.index] for frame in (train, valid, test))
    LOGGER.info("Phase %s: %d train, %d validation, %d test", phase, len(train), len(valid), len(test))
    searches = fit_candidates(X_train, train.label, args.jobs, cache / f"phase_{phase}", args.boosting)
    for name, search in searches.items():
        pd.DataFrame(search.cv_results_).to_csv(directory / f"{name}_cv.csv", index=False)
    validation_curve(searches["random_forest"], directory)

    name = max(searches, key=lambda candidate: searches[candidate].best_score_)
    search = searches[name]
    LOGGER.info("Phase %s: selected %s (mean CV AP %.3f)", phase, name, search.best_score_)
    best = search.best_estimator_
    final = CalibratedModel.fit(best, X_valid, valid.label)
    probability = Baselines.fit(X_train, train.label).predict(X_test)
    probability.update({
        candidate: fit.best_estimator_.predict_proba(X_test)[:, 1] for candidate, fit in searches.items()
    })
    calibrated = final.probabilities(X_test)
    probability["final_platt"] = calibrated["platt"]
    probability["final_isotonic"] = calibrated["isotonic"]
    hint = hint_predictions(phase, args.hint_dir, test.nctid, args.offline)
    if hint is not None:
        probability["hint_recomputed"] = hint
    cohort = "TOP test subset" if args.strict_prestart or args.verified_time else "TOP pinned test"
    metrics = metric_table(phase, test.label, probability, cohort)
    metrics.to_csv(directory / "metrics.csv", index=False)
    predictions, business = individual_results(
        test, X_test, probability, directory, args.funding_threshold, args.trial_cost, args.missed_success_cost,
    )
    evaluation_figures(phase, test.label, probability, calibrated, directory)
    model_importance(searches, directory)
    method = explain(best, X_train, X_test, predictions, directory, args.explanations)
    missing = best.named_steps["missingness"]
    pd.DataFrame({
        "training_missing_fraction": missing.missing_fraction_,
        "retained_before_encoding": missing.missing_fraction_.index.isin(missing.columns_),
    }).rename_axis("raw_feature").to_csv(directory / "feature_availability.csv")
    pd.Series(selected_features(best), name="feature").to_csv(directory / "selected_features.csv", index=False)
    joblib.dump(final, directory / "model.joblib", compress=3)
    selection = {
        "phase": phase, "model": name, "mean_cv_average_precision": search.best_score_,
        "explanation_method": method,
        "candidate_cv_average_precision": {candidate: fit.best_score_ for candidate, fit in searches.items()},
        "best_parameters": {key: value if value is None or isinstance(value, (str, int, float)) else str(value)
                            for key, value in search.best_params_.items()},
    }
    (directory / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return metrics, {"phase": phase, **business}, selection


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = arguments()
    run_id = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S-%f")
    destination = args.output_dir or Path("outputs") / run_id
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise SystemExit(f"Use a new or empty output directory: {destination}")
    top, hashes = load_top(args.top_dir, args.phases, args.offline)
    snapshots = load_snapshots(args.snapshots)
    registry, registry_errors = load_registry(top.nctid, args.registry_cache, args.registry, args.offline)
    features, provenance = make_features(top, registry, snapshots, args.strict_prestart)
    provenance["temporal_relation"] = [temporal_relation(row) for row in provenance.itertuples(index=False)]
    included = pd.Series(True, index=top.index)
    if args.strict_prestart:
        included &= provenance.prestart_snapshot
    if args.verified_time:
        included &= provenance.temporal_relation.eq("consistent_with_cutoff")
    provenance["included_in_run"] = included
    destination.mkdir(parents=True, exist_ok=True)
    data_audit(top, provenance, destination)
    top = top.loc[included]
    for phase in args.phases:
        for split in ("train", "valid", "test"):
            labels = top.loc[top.phase.eq(phase) & top.split.eq(split), "label"]
            minimum = 5 if split == "train" else 1
            if labels.value_counts().reindex([0, 1], fill_value=0).min() < minimum:
                raise SystemExit(
                    f"Phase {phase} {split} has fewer than {minimum} trials in an outcome class after filtering. "
                    f"See {destination / 'data_summary.csv'}."
                )
    metrics, business, selections = [], [], []
    with TemporaryDirectory(prefix="top-preprocessing-") as temporary:
        for phase in args.phases:
            result, scenario, selection = run_phase(
                phase, top.loc[top.phase.eq(phase)], features, args, destination, Path(temporary),
            )
            metrics.append(result)
            business.append(scenario)
            selections.append(selection)
    pd.concat(metrics, ignore_index=True).to_csv(destination / "metrics.csv", index=False)
    pd.DataFrame(business).to_csv(destination / "funding_scenarios.csv", index=False)
    summary = {
        "top_revision": TOP_REVISION, "top_csv_sha256": hashes, "random_seed": SEED,
        "hint_prediction_revision": HINT_REVISION,
        "registry_mode": args.registry, "registry_matches": len(registry), "registry_errors": registry_errors,
        "registry_sha256": sha256(json.dumps(registry, sort_keys=True).encode()).hexdigest(),
        "archived_snapshots_sha256": sha256(args.snapshots.read_bytes()).hexdigest() if args.snapshots else None,
        "prestart_snapshot_phase_rows": int(provenance.prestart_snapshot.sum()),
        "strict_prestart": args.strict_prestart, "verified_time": args.verified_time, "phase_models": selections,
    }
    (destination / "run_metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    LOGGER.info("Results written to %s", destination.resolve())


if __name__ == "__main__":
    main()
