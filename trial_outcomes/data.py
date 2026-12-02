"""Load the pinned TOP split files and date-check registry enrichment."""

from __future__ import annotations

import calendar
import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

PHASES = ("I", "II", "III")
SPLITS = ("train", "valid", "test")
TOP_REVISION = "d1f5c4af4fe3fc1d967f226811fafbf46a51e2bc"
TOP_URL = f"https://raw.githubusercontent.com/futianfan/clinical-trial-outcome-prediction/{TOP_REVISION}/data"
HINT_REVISION = "81e1861c03acb3e01d2d99b932c7d8b55d57e149"
HINT_URL = f"https://raw.githubusercontent.com/futianfan/clinical-trial-outcome-prediction/{HINT_REVISION}/results"
TOP_CUTOFF = date(2014, 1, 1)
REGISTRY_URL = "https://clinicaltrials.gov/api/v2/studies"
REGISTRY_FIELDS = (
    "NCTId", "StartDate", "StartDateType", "CompletionDate", "CompletionDateType",
    "LastUpdatePostDate", "StudyFirstPostDate", "EnrollmentCount", "EnrollmentType",
    "ArmGroupLabel", "DesignAllocation", "DesignMasking", "DesignPrimaryPurpose", "LocationFacility",
    "LocationCity", "LocationState", "LocationZip", "LocationCountry", "LeadSponsorName",
    "LeadSponsorClass", "EligibilityCriteria", "Condition", "InterventionName", "InterventionType",
)
LOGGER = logging.getLogger(__name__)


def fetch(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "TOP-outcomes-class-project/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def cache_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        temp.write(content)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_top(directory: Path, phases: list[str], offline: bool) -> tuple[pd.DataFrame, dict]:
    frames = []
    hashes = {}
    required = {"nctid", "label", "icdcodes", "diseases", "drugs", "criteria"}
    for phase in phases:
        phase_ids = {}
        for split in SPLITS:
            filename = f"phase_{phase}_{split}.csv"
            path = directory / filename
            if not path.exists():
                if offline:
                    raise FileNotFoundError(f"Missing {path}. Cache the TOP CSVs before running offline.")
                LOGGER.info("Downloading %s", filename)
                cache_bytes(path, fetch(f"{TOP_URL}/{filename}"))
            hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
            frame = pd.read_csv(path, dtype={"nctid": str}, keep_default_na=False)
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"{path} is missing columns {sorted(missing)}")
            frame["nctid"] = frame.nctid.str.strip().str.upper()
            if not frame.nctid.str.fullmatch(r"NCT\d{8}").all():
                raise ValueError(f"{path} contains an invalid NCT ID.")
            if frame.nctid.duplicated().any():
                raise ValueError(f"{path} contains duplicate NCT IDs.")
            if not frame.label.isin([0, 1]).all() or frame.label.nunique() != 2:
                raise ValueError(f"{path} must contain both binary outcome classes.")
            frame["label"] = frame.label.astype(int)
            for field in ("status", "why_stop"):
                if field not in frame:
                    frame[field] = ""
            phase_ids[split] = set(frame.nctid)
            frame["phase"], frame["split"] = phase, split
            frames.append(frame)
        for first, second in combinations(SPLITS, 2):
            overlap = phase_ids[first] & phase_ids[second]
            if overlap:
                raise ValueError(f"Phase {phase} shares {len(overlap)} NCT IDs between {first} and {second}.")
    return pd.concat(frames, ignore_index=True), hashes


def hint_predictions(phase: str, directory: Path, nctids, offline: bool):
    filename = f"phase_{phase}_test.csv"
    path = directory / filename
    if not path.exists():
        try:
            if offline:
                raise FileNotFoundError(path)
            cache_bytes(path, fetch(f"{HINT_URL}/{filename}"))
        except OSError as error:
            LOGGER.warning("Phase %s: HINT predictions unavailable (%s). Using the paper comparison.", phase, error)
            return None
    predictions = pd.read_csv(path, usecols=["nctid", "prediction"]).set_index("nctid", verify_integrity=True)
    aligned = nctids.map(predictions.prediction)
    if not aligned.between(0, 1).all():
        raise ValueError(f"{path} lacks valid probabilities for one or more test NCT IDs.")
    return aligned.to_numpy()


def registry_batch(ids: list[str], cache: Path, offline: bool) -> list[dict]:
    key = hashlib.sha256(",".join((*REGISTRY_FIELDS, *ids)).encode()).hexdigest()[:24]
    path = cache / f"{key}.json"
    if path.exists():
        return json.loads(path.read_bytes())
    if offline:
        raise FileNotFoundError(f"Registry batch missing from cache: {path}")
    params = {
        "filter.ids": ",".join(ids), "fields": ",".join(REGISTRY_FIELDS),
        "pageSize": len(ids), "format": "json", "markupFormat": "markdown",
    }
    studies = []
    while True:
        response = json.loads(fetch(f"{REGISTRY_URL}?{urlencode(params)}"))
        studies.extend(response["studies"])
        if not response.get("nextPageToken"):
            break
        params["pageToken"] = response["nextPageToken"]
    cache_bytes(path, json.dumps(studies).encode())
    return studies


def load_registry(nctids, cache: Path, mode: str, offline: bool) -> tuple[dict, list[str]]:
    if mode == "off":
        return {}, []
    requested = set(nctids)
    results, errors = {}, []
    # Reuse records across runs with different phase selections and batch boundaries.
    for path in sorted(cache.glob("*.json")):
        try:
            for study in json.loads(path.read_bytes()):
                protocol = study["protocolSection"]
                nctid = protocol["identificationModule"]["nctId"]
                if nctid in requested:
                    results[nctid] = protocol
        except (OSError, ValueError, KeyError) as error:
            LOGGER.warning("Could not read registry cache %s (%s)", path, error)
    ids = sorted(requested - results.keys())
    batches = [ids[index:index + 100] for index in range(0, len(ids), 100)]
    LOGGER.info("Registry cache: %d of %d trials", len(results), len(requested))
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Keep a small group in flight so a site-wide outage does not cause retries for every ID.
        for index in range(0, len(batches), 4):
            group = batches[index:index + 4]
            pending = [pool.submit(registry_batch, batch_ids, cache, offline) for batch_ids in group]
            for batch, future in enumerate(pending, start=index + 1):
                try:
                    studies = future.result()
                except (OSError, ValueError, KeyError) as error:
                    errors.append(f"Batch {batch}: {error}")
                    continue
                for study in studies:
                    nctid = study["protocolSection"]["identificationModule"]["nctId"]
                    results[nctid] = study["protocolSection"]
            if index == 0 and len(errors) == len(group) and not offline:
                errors.append("Stopped after the first group of registry batches all failed.")
                break
    if errors:
        message = f"ClinicalTrials.gov coverage is incomplete ({errors[0]})."
        if mode == "required":
            raise RuntimeError(message)
        LOGGER.warning("%s Continuing with available data.", message)
    LOGGER.info("Loaded %d registry records", len(results))
    return results, errors


def load_snapshots(path: Path | None) -> dict[str, list[tuple[str, dict]]]:
    snapshots = {}
    if path is None:
        return snapshots
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            protocol = record["protocolSection"]
            nctid = protocol["identificationModule"]["nctId"]
            posted = record["posted_date"]
            if not re.fullmatch(r"NCT\d{8}", nctid) or not date_bounds(posted)[0]:
                raise ValueError(f"Invalid archived NCT ID or posting date on line {number} of {path}.")
            snapshots.setdefault(nctid, []).append((posted, protocol))
    return snapshots


def date_bounds(value: str | None) -> tuple[date | None, date | None]:
    """Represent partial registry dates as inclusive lower and upper bounds."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}(?:-\d{2}(?:-\d{2})?)?", value):
        return None, None
    try:
        parts = [int(piece) for piece in value.split("-")]
        if len(parts) == 1:
            return date(parts[0], 1, 1), date(parts[0], 12, 31)
        if len(parts) == 2:
            year, month = parts
            return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
        day = date(*parts)
        return day, day
    except ValueError:
        return None, None


def choose_snapshot(current: dict, archive: list[tuple[str, dict]]) -> tuple[str, dict]:
    status = current.get("statusModule", {})
    start = status.get("startDateStruct", {}).get("date")
    current_start, _ = date_bounds(start)
    candidates = list(archive)
    posted = status.get("lastUpdatePostDateStruct", {}).get("date")
    if posted:
        candidates.append((posted, current))
    eligible = []
    for posted, protocol in candidates:
        _, latest_posted = date_bounds(posted)
        snapshot_start = protocol.get("statusModule", {}).get("startDateStruct", {}).get("date")
        planned_start, _ = date_bounds(snapshot_start)
        bounds = [bound for bound in (current_start, planned_start) if bound is not None]
        if latest_posted and bounds and latest_posted < min(bounds):
            eligible.append((latest_posted, posted, protocol))
    if not eligible:
        return "", {}
    _, posted, protocol = max(eligible, key=lambda item: item[0])
    return posted, protocol
