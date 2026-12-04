"""Manifest loading and validation for FiveK conditioning records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import EXPERT_TO_ID, PREFERENCE_COLUMNS


REQUIRED_COLUMNS = {
    "sample_id", "source_basename", "expert", "split",
    "input_rgb_path", "target_rgb_path",
    *PREFERENCE_COLUMNS,
}


def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    validate_manifest(frame)
    return frame


def validate_manifest(frame: pd.DataFrame, require_eligible: bool = False) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    if frame["sample_id"].isna().any() or frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("sample_id values must be present and unique")
    bad_experts = sorted(set(frame["expert"].dropna().astype(str).str.upper()) - set(EXPERT_TO_ID))
    if bad_experts:
        raise ValueError(f"Invalid expert labels: {bad_experts}")

    values = frame[list(PREFERENCE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    frame = frame.copy()
    frame[list(PREFERENCE_COLUMNS)] = values
    frame["expert"] = frame["expert"].astype(str).str.upper()

    if require_eligible:
        eligibility = frame[list(PREFERENCE_COLUMNS)].notna().all(axis=1)
        eligibility &= frame[list(PREFERENCE_COLUMNS)].map(np.isfinite).all(axis=1)
        frame = frame.loc[eligibility].copy()
        if frame.empty:
            raise ValueError("No conditioned-training records remain eligible")
    return frame


def merge_source_metadata(frame: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    if "source_basename" not in source:
        raise ValueError("Source metadata requires source_basename")
    overlap = set(frame.columns).intersection(set(source.columns)) - {"source_basename"}
    if overlap:
        raise ValueError(f"Manifest/source metadata has ambiguous columns: {sorted(overlap)}")
    return frame.merge(source, on="source_basename", how="left", validate="many_to_one")


