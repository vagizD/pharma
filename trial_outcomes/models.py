"""Phase baselines, model search and validation-only probability calibration."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Memory, parallel_config
from scipy.special import logit
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectPercentile, mutual_info_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from .features import MissingnessFilter, SponsorHistory, preprocessor

SEED = 42
LOGGER = logging.getLogger(__name__)


def mutual_information(X, y):
    binary = np.all((X == 0) | (X == 1), axis=0)
    return mutual_info_classif(X, y, discrete_features=binary, random_state=SEED)


class MutualInformationFilter(SelectPercentile):
    def _get_support_mask(self):
        selected = super()._get_support_mask()
        if not selected.any():
            selected[np.argmax(self.scores_)] = True
        return selected


class BalancedGradientBoosting(GradientBoostingClassifier):
    def fit(self, X, y, sample_weight=None, monitor=None):
        weights = compute_sample_weight("balanced", y)
        if sample_weight is not None:
            weights *= sample_weight
        return super().fit(X, y, sample_weight=weights, monitor=monitor)


@dataclass
class Baselines:
    prevalence: float
    by_area: dict[str, float]

    @classmethod
    def fit(cls, X, y):
        history = pd.DataFrame({"area": X.therapeutic_area.to_numpy(), "success": np.asarray(y)})
        return cls(float(np.mean(y)), history.groupby("area").success.mean().to_dict())

    def predict(self, X):
        return {
            "zero_rule": np.full(len(X), self.prevalence),
            "area_heuristic": X.therapeutic_area.map(self.by_area).fillna(self.prevalence).to_numpy(),
        }


@dataclass
class CalibratedModel:
    pipeline: Pipeline
    platt: LogisticRegression
    isotonic: IsotonicRegression

    @classmethod
    def fit(cls, pipeline, X, y):
        raw = pipeline.predict_proba(X)[:, 1]
        logits = logit(np.clip(raw, 1e-6, 1 - 1e-6))
        platt = LogisticRegression(C=1e6, solver="lbfgs").fit(logits[:, None], y)
        isotonic = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
        return cls(pipeline, platt, isotonic)

    def probabilities(self, X):
        raw = self.pipeline.predict_proba(X)[:, 1]
        logits = logit(np.clip(raw, 1e-6, 1 - 1e-6))
        return {
            "raw": raw,
            "platt": self.platt.predict_proba(logits[:, None])[:, 1],
            "isotonic": self.isotonic.predict(raw),
        }

    def predict_proba(self, X):
        positive = self.probabilities(X)["platt"]
        return np.column_stack((1 - positive, positive))


def classifier_specs():
    specs = {}
    for penalty in ("l1", "l2"):
        specs[f"logistic_{penalty}"] = (
            LogisticRegression(penalty=penalty, solver="liblinear", class_weight="balanced", random_state=SEED),
            {"model__C": [0.03, 0.3, 3.0]},
        )
    forest = RandomForestClassifier(
        n_estimators=160, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1,
    )
    forest_selector = RandomForestClassifier(
        n_estimators=80, max_depth=8, class_weight="balanced", random_state=SEED, n_jobs=1,
    )
    specs["random_forest"] = (
        forest,
        {
            "model__max_depth": [4, 8, 16, None],
            "embedded": ["passthrough", SelectFromModel(forest_selector, threshold="mean")],
        },
    )
    return specs


def gradient_fallback():
    return (
        BalancedGradientBoosting(random_state=SEED, n_estimators=100, min_samples_leaf=5),
        {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.1]},
    )


def search_model(estimator, grid, X, y, cv, jobs, memory):
    pipeline = Pipeline([
        ("sponsor_history", SponsorHistory()),
        ("missingness", MissingnessFilter()),
        ("preprocess", preprocessor()),
        ("mutual_info", MutualInformationFilter(mutual_information, percentile=75)),
        ("embedded", "passthrough"),
        ("model", estimator),
    ], memory=memory)
    search = GridSearchCV(
        pipeline, grid, cv=cv, n_jobs=jobs, scoring={"ap": "average_precision", "roc_auc": "roc_auc"},
        refit="ap", return_train_score=True, error_score="raise",
    )
    with parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        search.fit(X, y)
    # Prediction and portability do not require the temporary preprocessing cache.
    search.best_estimator_.memory = None
    return search


def fit_candidates(X, y, jobs: int, cache_directory, boosting: str):
    if pd.Series(y).value_counts().min() < 5:
        raise ValueError("Five-fold stratification requires at least five training trials in each class.")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    memory = Memory(cache_directory, verbose=0)
    searches = {}
    for name, (estimator, grid) in classifier_specs().items():
        LOGGER.info("Tuning %s with 5-fold CV", name)
        searches[name] = search_model(estimator, grid, X, y, cv, jobs, memory)

    if boosting == "auto":
        try:
            from lightgbm import LGBMClassifier
            from lightgbm.basic import LightGBMError

            estimator = LGBMClassifier(
                n_estimators=120, class_weight="balanced", random_state=SEED, n_jobs=1,
                verbosity=-1, deterministic=True, force_col_wise=True,
            )
            grid = {"model__num_leaves": [7, 15], "model__learning_rate": [0.03, 0.1]}
            LOGGER.info("Tuning LightGBM with 5-fold CV")
            try:
                searches["lightgbm"] = search_model(estimator, grid, X, y, cv, jobs, memory)
            except LightGBMError as error:
                LOGGER.warning("LightGBM failed (%s). Using sklearn gradient boosting.", error)
        except (ImportError, OSError) as error:
            LOGGER.warning("LightGBM unavailable (%s). Using sklearn gradient boosting.", error)

    if "lightgbm" not in searches:
        estimator, grid = gradient_fallback()
        LOGGER.info("Tuning sklearn gradient boosting with 5-fold CV")
        searches["gradient_boosting"] = search_model(estimator, grid, X, y, cv, jobs, memory)
    return searches


def selected_features(pipeline):
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    names = names[pipeline.named_steps["mutual_info"].get_support()]
    embedded = pipeline.named_steps["embedded"]
    if embedded != "passthrough":
        names = names[embedded.get_support()]
    return names
