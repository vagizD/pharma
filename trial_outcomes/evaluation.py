"""Generate held-out metrics, diagnostic figures and decision scenarios."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay, auc, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, roc_auc_score, roc_curve,
)

from .data import HINT_URL

HINT_SOURCE = "https://doi.org/10.1016/j.patter.2022.100445"
# HINT paper, Table 2: published sample size, PR-AUC, F1 and ROC-AUC.
HINT = {
    "I": (627, 0.567, 0.665, 0.576),
    "II": (1653, 0.629, 0.620, 0.645),
    "III": (1140, 0.811, 0.847, 0.723),
}
MODEL_LABELS = {
    "zero_rule": "Zero rule", "area_heuristic": "Area heuristic", "logistic_l1": "Logistic (L1)",
    "logistic_l2": "Logistic (L2)", "random_forest": "Random forest", "lightgbm": "LightGBM",
    "gradient_boosting": "Gradient boosting", "final_platt": "Final (Platt)",
    "final_isotonic": "Final (isotonic)", "hint_recomputed": "HINT (released scores)",
}


def scores(y, probability, threshold=0.5):
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(y, probability) if tp + fn else ([], [], [])
    both_classes = bool((tp + fn) and (tn + fp))
    # For constant scores the straight line to (recall=0, precision=1) inflates trapezoidal area.
    ranked = both_classes and bool(np.ptp(probability))
    return {
        "n": len(y), "success_rate": float(np.mean(y)), "threshold": threshold,
        "average_precision": average_precision_score(y, probability) if both_classes else np.nan,
        "pr_auc": auc(recall, precision) if ranked else np.nan,
        "roc_auc": roc_auc_score(y, probability) if both_classes else np.nan,
        "f1": f1_score(y, predicted, zero_division=0),
        "brier": brier_score_loss(y, probability),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def metric_table(phase, y, probabilities, cohort):
    rows = [
        {"phase": phase, "model": name, "cohort": cohort,
         "source": f"{HINT_URL}/phase_{phase}_test.csv" if name == "hint_recomputed" else "This run",
         **scores(y, values)}
        for name, values in probabilities.items()
    ]
    size, pr_auc, f1, roc_auc = HINT[phase]
    rows.append({
        "phase": phase, "model": "HINT (published)", "source": HINT_SOURCE, "n": size,
        "cohort": "Paper Table 2",
        "pr_auc": pr_auc, "f1": f1, "roc_auc": roc_auc,
    })
    return pd.DataFrame(rows)


def save_figure(figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def validation_curve(search, destination):
    table = pd.DataFrame(search.cv_results_)
    grid = table.loc[table.param_embedded.map(lambda val: isinstance(val, str))].copy()
    grid["max_depth"] = grid.param_model__max_depth.map(lambda val: "Unlimited" if pd.isna(val) else str(val))
    grid[["max_depth", "mean_train_ap", "std_train_ap", "mean_test_ap", "std_test_ap"]].to_csv(
        destination / "validation_curve.csv", index=False,
    )
    figure, ax = plt.subplots(figsize=(6.5, 4))
    for split, label in (("train", "CV train folds"), ("test", "CV held-out folds")):
        ax.errorbar(grid.max_depth, grid[f"mean_{split}_ap"], yerr=grid[f"std_{split}_ap"], marker="o", label=label)
    ax.set(xlabel="Random forest maximum depth", ylabel="Average precision")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save_figure(figure, destination / "validation_curve.png")


def evaluation_figures(phase, y, probabilities, calibration, destination):
    figure, (roc, pr) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    roc.plot([0, 1], [0, 1], ":", color="gray", label="Random ranking")
    pr.axhline(np.mean(y), linestyle=":", color="gray", label="Test prevalence / zero rule")
    for name, probability in probabilities.items():
        if name in {"zero_rule", "final_isotonic"}:
            continue
        label = MODEL_LABELS[name]
        fpr, tpr, _ = roc_curve(y, probability)
        roc.plot(fpr, tpr, label=f"{label} ({roc_auc_score(y, probability):.3f})")
        if np.ptp(probability):
            precision, recall, _ = precision_recall_curve(y, probability)
            pr.step(recall, precision, where="post", label=f"{label} ({average_precision_score(y, probability):.3f})")
    roc.set(xlabel="False-positive rate", ylabel="True-positive rate", title=f"Phase {phase} ROC (AUC)")
    pr.set(xlabel="Recall", ylabel="Precision", title=f"Phase {phase} precision–recall (AP)")
    roc.legend(fontsize=8)
    pr.legend(fontsize=8, loc="lower left")
    save_figure(figure, destination / "roc_pr.png")

    figure, ax = plt.subplots(figsize=(5.2, 4.6))
    ConfusionMatrixDisplay.from_predictions(
        y, calibration["platt"] >= 0.5, labels=[0, 1], display_labels=["Failure", "Success"],
        ax=ax, cmap="Blues", colorbar=False,
    )
    ax.set_title(f"Phase {phase}  |  Platt model at 0.50")
    save_figure(figure, destination / "confusion_matrix.png")

    figure, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], ":", color="gray", label="Perfect calibration")
    for name, probability in calibration.items():
        observed, predicted = calibration_curve(y, probability, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=f"{name.title()} ({brier_score_loss(y, probability):.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
           ylabel="Observed success rate", title=f"Phase {phase} reliability (Brier score)")
    ax.legend()
    ax.grid(alpha=0.2)
    save_figure(figure, destination / "reliability.png")


def individual_results(test, X, probabilities, destination, funding_threshold, trial_cost, missed_success_cost):
    predictions = test[["nctid", "label"]].assign(therapeutic_area=X.therapeutic_area)
    predictions = predictions.assign(**probabilities)
    predictions["predicted_label"] = (predictions.final_platt >= 0.5).astype(int)
    predictions["error"] = np.select(
        [predictions.label.eq(0) & predictions.predicted_label.eq(1),
         predictions.label.eq(1) & predictions.predicted_label.eq(0)],
        ["false_positive", "false_negative"], default="correct",
    )
    predictions["absolute_error"] = (predictions.label - predictions.final_platt).abs()
    predictions.to_csv(destination / "test_predictions.csv", index=False)

    areas = [
        {"therapeutic_area": area, **scores(group.label, group.final_platt.to_numpy())}
        for area, group in predictions.groupby("therapeutic_area")
    ]
    pd.DataFrame(areas).sort_values("n", ascending=False).to_csv(
        destination / "metrics_by_area.csv", index=False,
    )
    predictions.groupby(["therapeutic_area", "error"]).size().rename("n").reset_index().to_csv(
        destination / "errors_by_area.csv", index=False,
    )
    predictions.loc[predictions.error.ne("correct")].sort_values("absolute_error", ascending=False).to_csv(
        destination / "test_errors.csv", index=False,
    )

    deferred = predictions.loc[predictions.final_platt.lt(funding_threshold)]
    failed_deferred = int(deferred.label.eq(0).sum())
    successful_deferred = int(deferred.label.eq(1).sum())
    return predictions, {
        "funding_threshold": funding_threshold, "assumed_avoidable_cost_per_failed_trial_usd": trial_cost,
        "assumed_opportunity_cost_per_missed_success_usd": missed_success_cost, "n_test": len(predictions),
        "trials_deferred": len(deferred), "failed_trials_deferred": failed_deferred,
        "successful_trials_deferred": successful_deferred,
        "gross_failure_cost_avoided_usd": failed_deferred * trial_cost,
        "net_scenario_value_usd": failed_deferred * trial_cost - successful_deferred * missed_success_cost,
    }
