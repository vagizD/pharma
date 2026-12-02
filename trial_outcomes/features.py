"""Build model inputs and define fold-local preprocessing."""

from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import choose_snapshot, date_bounds

ICD_CHAPTERS = {
    "A": "Infectious and parasitic", "B": "Infectious and parasitic", "C": "Neoplasms",
    "E": "Endocrine and metabolic", "F": "Mental and behavioral", "G": "Nervous system",
    "I": "Circulatory", "J": "Respiratory", "K": "Digestive", "L": "Skin",
    "M": "Musculoskeletal", "N": "Genitourinary", "O": "Pregnancy and childbirth",
    "P": "Perinatal", "Q": "Congenital", "R": "Signs and symptoms",
    "S": "Injury and poisoning", "T": "Injury and poisoning", "U": "Special-purpose codes",
    "V": "External causes", "W": "External causes", "X": "External causes", "Y": "External causes",
    "Z": "Health status and encounters",
}
CRITERIA_HEADING = re.compile(
    r"(?im)^\s*[*#_\- ]*(inclusion|exclusion)\s+criteria\b[*_ ]*[:\-]?[*_ ]*"
)
LIST_ITEM = re.compile(r"(?m)^\s*(?:[-*•▪]|\d+[.)]) +\S")
NUMERIC = [
    "planned_enrollment", "num_arms", "num_sites", "num_countries", "planned_start_year",
    "num_drugs", "combination_proxy", "criteria_word_count", "inclusion_count", "exclusion_count",
]
CATEGORICAL = ["allocation", "masking", "purpose", "sponsor_type", "therapeutic_area"]


def list_field(value: str) -> list[str]:
    if not value.strip():
        return []
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, (list, tuple)):
        return []
    return [item.strip() for item in items if isinstance(item, str) and item.strip()]


def therapeutic_area(icd_codes: str) -> str:
    # TOP stores a stringified list of strings containing further lists of ICD-10 codes.
    match = re.search(r"\b([A-Z])(\d{2})(?:\.[A-Z0-9]+)?\b", icd_codes.upper())
    if match is None:
        return "Unknown"
    letter, number = match.groups()
    if letter == "D":
        return "Neoplasms" if int(number) < 50 else "Blood and immune"
    if letter == "H":
        return "Eye" if int(number) < 60 else "Ear"
    return ICD_CHAPTERS.get(letter, "Unknown")


def count_drugs(names: list[str]) -> float:
    normalized = {name.casefold().strip() for name in names if name.strip()}
    non_placebo = {
        name for name in normalized
        if not re.fullmatch(r"(?:matching\s+)?(?:placebo(?:\b[^/+]*?)?|sham|vehicle control)", name)
    }
    return float(len(non_placebo)) if normalized else np.nan


def criteria_features(criteria: str) -> dict:
    headings = list(CRITERIA_HEADING.finditer(criteria))
    counts = {"inclusion_count": np.nan, "exclusion_count": np.nan}
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(criteria)
        section = criteria[heading.end():end]
        field = f"{heading[1].lower()}_count"
        bullets = len(LIST_ITEM.findall(section))
        if bullets:
            counts[field] = bullets
    return {
        "eligibility_text": criteria or np.nan,
        "criteria_word_count": float(len(criteria.split())) if criteria else np.nan,
        **counts,
    }


def make_features(top: pd.DataFrame, registry: dict, snapshots: dict, strict: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, provenance = [], []
    for trial in top.itertuples(index=False):
        current = registry.get(trial.nctid, {})
        posted, protocol = choose_snapshot(current, snapshots.get(trial.nctid, []))
        snapshot_start = protocol.get("statusModule", {}).get("startDateStruct", {}).get("date")
        planned_start, planned_start_latest = date_bounds(snapshot_start)
        record_status = current.get("statusModule", {})
        design = protocol.get("designModule", {})
        settings = design.get("designInfo", {})
        enrollment = design.get("enrollmentInfo", {})
        arms = protocol.get("armsInterventionsModule", {})
        locations = protocol.get("contactsLocationsModule", {}).get("locations", [])
        sponsor = protocol.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
        sponsor_class = sponsor.get("class")
        locations_with_names = {
            tuple(item.get(key, "").strip().casefold() for key in ("facility", "city", "state", "zip", "country"))
            for item in locations if item.get("facility")
        }
        countries = {item["country"].strip().casefold() for item in locations if item.get("country")}
        registry_drugs = [
            item["name"] for item in arms.get("interventions", [])
            if item.get("type") in {"DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT"} and item.get("name")
        ]
        top_diseases = {name.casefold() for name in list_field(trial.diseases)}
        registry_diseases = {
            name.strip().casefold() for name in protocol.get("conditionsModule", {}).get("conditions", [])
        }
        area_verified = bool(top_diseases and top_diseases == registry_diseases)
        area = therapeutic_area(trial.icdcodes) if not strict or area_verified else "Unknown"
        drugs = registry_drugs if registry_drugs or strict else list_field(trial.drugs)
        num_drugs = count_drugs(drugs)
        criteria = protocol.get("eligibilityModule", {}).get("eligibilityCriteria", "").strip()
        criteria_source = "registry_prestart" if criteria else "missing"
        if not criteria and not strict and trial.criteria.strip():
            criteria = trial.criteria.strip()
            criteria_source = "TOP_unversioned"
        rows.append({
            "planned_enrollment": enrollment.get("count", np.nan) if enrollment.get("type") == "ESTIMATED" else np.nan,
            "num_arms": len(arms.get("armGroups", [])) or np.nan,
            "num_sites": len(locations_with_names) or np.nan,
            "num_countries": len(countries) or np.nan,
            "planned_start_year": planned_start.year if planned_start else np.nan,
            "allocation": settings.get("allocation", np.nan),
            "masking": settings.get("maskingInfo", {}).get("masking", np.nan),
            "purpose": settings.get("primaryPurpose", np.nan),
            "sponsor_type": (
                sponsor_class if sponsor_class in {"INDUSTRY", "NIH"} else "OTHER"
            ) if sponsor_class else np.nan,
            "sponsor_key": " ".join(sponsor.get("name", "").casefold().split()),
            "planned_start": planned_start,
            "planned_start_latest": planned_start_latest,
            "therapeutic_area": area,
            "num_drugs": num_drugs,
            "combination_proxy": float(num_drugs > 1) if not np.isnan(num_drugs) else np.nan,
            **criteria_features(criteria),
        })
        provenance.append({
            "nctid": trial.nctid, "phase": trial.phase, "split": trial.split,
            "registry_matched": bool(current), "prestart_snapshot": bool(protocol),
            "snapshot_posted": posted, "criteria_source": criteria_source,
            "drug_source": ("registry_prestart" if registry_drugs else "TOP_unversioned") if drugs else "missing",
            "area_condition_match": area_verified,
            "registry_start": record_status.get("startDateStruct", {}).get("date"),
            "registry_completion": record_status.get("completionDateStruct", {}).get("date"),
            "registry_completion_type": record_status.get("completionDateStruct", {}).get("type"),
        })
    return pd.DataFrame(rows, index=top.index), pd.DataFrame(provenance, index=top.index)


class SponsorHistory(BaseEstimator, TransformerMixin):
    """Count earlier starts from the current fit partition without using labels."""

    def fit(self, X, y=None):
        earlier = X.loc[X.sponsor_key.ne("") & X.planned_start_latest.notna()]
        self.starts_ = {
            sponsor: np.sort(group.planned_start_latest.to_numpy(dtype="datetime64[D]"))
            for sponsor, group in earlier.groupby("sponsor_key")
        }
        return self

    def transform(self, X):
        counts = np.full(len(X), np.nan)
        for index, (sponsor, start) in enumerate(zip(X.sponsor_key, X.planned_start)):
            if sponsor and pd.notna(start):
                dates = self.starts_.get(sponsor, np.array([], dtype="datetime64[D]"))
                counts[index] = dates.searchsorted(np.datetime64(start, "D"), side="left")
        output = X[[*NUMERIC, *CATEGORICAL, "eligibility_text"]].copy()
        output["sponsor_prior_trials"] = counts
        return output


class MissingnessFilter(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.missing_fraction_ = X.isna().mean()
        self.columns_ = self.missing_fraction_.index[self.missing_fraction_ <= 0.5].tolist()
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class EligibilitySVD(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        text = X.iloc[:, 0].fillna("")
        self.vectorizer_ = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=6000)
        analyzer = self.vectorizer_.build_analyzer()
        self.svd_ = None
        self.no_terms_ = text.nunique() <= 1 or not any(analyzer(document) for document in text)
        self.width_ = 1
        if not self.no_terms_:
            matrix = self.vectorizer_.fit_transform(text)
            self.width_ = min(32, matrix.shape[0], matrix.shape[1])
            if matrix.shape[1] > 1:
                self.svd_ = TruncatedSVD(n_components=self.width_, n_iter=4, random_state=42)
                self.svd_.fit(matrix)
        return self

    def transform(self, X):
        if self.no_terms_:
            return np.zeros((len(X), 1))
        matrix = self.vectorizer_.transform(X.iloc[:, 0].fillna(""))
        return self.svd_.transform(matrix) if self.svd_ is not None else matrix.toarray()

    def get_feature_names_out(self, input_features=None):
        return np.array([f"eligibility_svd_{index + 1}" for index in range(self.width_)])


def preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(pattern=r"^(?!eligibility_text$)", dtype_exclude=np.number)),
        ("text", EligibilitySVD(), make_column_selector(pattern=r"^eligibility_text$")),
    ], verbose_feature_names_out=False)
