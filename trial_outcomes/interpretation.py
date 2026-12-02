"""Export model-level importance and three held-out trial explanations per phase."""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .evaluation import save_figure
from .models import SEED, selected_features

LOGGER = logging.getLogger(__name__)


def model_importance(searches, destination):
    for name in ("logistic_l1", "logistic_l2", "random_forest"):
        pipeline = searches[name].best_estimator_
        model = pipeline.named_steps["model"]
        names = selected_features(pipeline)
        if name.startswith("logistic"):
            table = pd.DataFrame({"feature": names, "coefficient": model.coef_[0]})
            table["abs_coefficient"] = table.coefficient.abs()
            table = table.sort_values("abs_coefficient", ascending=False)
        else:
            table = pd.DataFrame({"feature": names, "gini_importance": model.feature_importances_})
            table = table.sort_values("gini_importance", ascending=False)
        table.to_csv(destination / f"{name}_importance.csv", index=False)


def example_positions(predictions):
    rows = predictions.reset_index(drop=True).assign(position=np.arange(len(predictions)))
    ranked = rows.sort_values("absolute_error", ascending=False, kind="stable")
    # Prefer the strongest error of each kind, plus a correctly classified comparison trial.
    examples = ranked.groupby("error", sort=False).head(1).position.tolist()
    examples.extend(position for position in ranked.position if position not in examples)
    return examples[:3]


def shap_contributions(estimator, background, sample):
    import shap

    if isinstance(estimator, LogisticRegression):
        explanation = shap.LinearExplainer(estimator, background)(sample)
        unit = "raw_log_odds"
    else:
        explanation = shap.TreeExplainer(estimator)(sample)
        unit = "raw_probability" if isinstance(estimator, RandomForestClassifier) else "raw_log_odds"
    values, base = np.asarray(explanation.values), np.asarray(explanation.base_values)
    if values.ndim == 3:
        values, base = values[:, :, 1], base[:, 1]
    if values.shape != sample.shape:
        raise ValueError(f"Unexpected SHAP matrix shape {values.shape}.")
    return values, np.broadcast_to(base, (len(sample),)), unit


def permutation_fallback(estimator, train, test, y_test, sample, labels, names):
    rng = np.random.default_rng(SEED)
    original_ap = average_precision_score(y_test, estimator.predict_proba(test)[:, 1])
    original_sample = estimator.predict_proba(sample)[:, 1]
    importance = []
    changes = np.zeros_like(sample)
    for column in range(test.shape[1]):
        shuffled = test.copy()
        decreases = []
        for _ in range(5):
            shuffled[:, column] = rng.permutation(test[:, column])
            decreases.append(original_ap - average_precision_score(y_test, estimator.predict_proba(shuffled)[:, 1]))
        importance.append((np.mean(decreases), np.std(decreases)))
        altered = sample.copy()
        altered[:, column] = np.median(train[:, column])
        changes[:, column] = original_sample - estimator.predict_proba(altered)[:, 1]
    global_result = pd.DataFrame(importance, columns=["mean_ap_decrease", "std_ap_decrease"]).assign(feature=names)
    local_result = pd.DataFrame(changes, columns=names, index=labels)
    return global_result, local_result


def explain(pipeline, X_train, X_test, predictions, destination, method):
    model_importance_unit = "mean_abs_shap"
    model = pipeline.named_steps["model"]
    names = selected_features(pipeline)
    train = pipeline[:-1].transform(X_train)
    test = pipeline[:-1].transform(X_test)
    examples = example_positions(predictions)
    metadata = predictions.iloc[examples][["nctid", "label", "final_platt", "error"]].copy()
    rng = np.random.default_rng(SEED)
    background = train[rng.choice(len(train), size=min(100, len(train)), replace=False)]
    global_rows = rng.choice(len(test), size=min(200, len(test)), replace=False)
    sample = test[np.r_[global_rows, examples]]
    with threadpool_limits(limits=1):
        if method == "auto":
            try:
                values, base, unit = shap_contributions(model, background, sample)
            except Exception as error:
                LOGGER.warning("SHAP unavailable (%s). Using permutation importance.", error)
                method = "permutation"
        if method == "permutation":
            global_result, changes = permutation_fallback(
                model, train, test, predictions.label, test[examples], metadata.nctid, names,
            )
            model_importance_unit = "mean_ap_decrease"
            local_result = changes.rename_axis("nctid").reset_index().melt(
                id_vars="nctid", var_name="feature", value_name="probability_change_vs_training_median",
            )
        else:
            method = "shap"
            global_result = pd.DataFrame({
                "feature": names, "mean_abs_shap": np.abs(values[:len(global_rows)]).mean(axis=0),
                "mean_signed_shap": values[:len(global_rows)].mean(axis=0), "unit": unit,
            })
            metadata["shap_base_value"] = base[-len(examples):]
            local_result = pd.DataFrame(values[-len(examples):], columns=names)
            local_result.insert(0, "nctid", metadata.nctid.to_numpy())
            local_result = local_result.melt(id_vars="nctid", var_name="feature", value_name="shap_value")
            local_result["unit"] = unit
    global_result = global_result.sort_values(model_importance_unit, ascending=False)
    global_result.to_csv(destination / f"{method}_global.csv", index=False)
    local_result.to_csv(destination / f"{method}_local.csv", index=False)
    metadata.to_csv(destination / "explanation_trials.csv", index=False)

    display = global_result.head(15).iloc[::-1]
    figure, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(display))))
    ax.barh(display.feature, display[model_importance_unit], color="#236c86")
    ax.set_xlabel("Mean absolute SHAP value" if method == "shap" else "Mean decrease in average precision")
    save_figure(figure, destination / f"{method}_global.png")
    return method
