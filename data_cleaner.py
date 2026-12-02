"""
data_cleaner.py
===============
Automated air-quality data validation, cleaning, and audit pipeline.

* Validates station IDs (STN-XXX-001) and ISO timestamps via regular expressions
* Removes duplicate station-timestamp pairs
* Repairs missing values via time interpolation and smooths IQR sensor spikes
* Returns both the cleaned DataFrame and a transparent audit summary dictionary
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

STATION_REGEX = re.compile(r"^STN-[A-Z]{3}-\d{3}$")
REQUIRED_COLS = ["station_id", "timestamp", "pm2_5"]
NUMERIC_COLS = ["pm2_5", "pm10", "dust", "wind_speed", "temperature"]


def clean_air_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validate, clean, and repair a raw air-quality DataFrame.

    Returns:
        (cleaned_df, summary_dict)
    """
    if raw_df is None or not isinstance(raw_df, pd.DataFrame):
        raise ValueError("Input data must be a valid table.")

    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing_req = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_req:
        raise ValueError(f"Missing required columns: {', '.join(missing_req)}")

    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = np.nan

    total_raw = int(len(df))
    audit_log: list[str] = [f"Loaded {total_raw:,} raw records."]

    # 1. Regex validation on station_id
    stn_str = df["station_id"].astype(str).str.strip().str.upper()
    valid_stn = stn_str.str.match(STATION_REGEX, na=False)
    df["station_id"] = stn_str

    # 2. Timestamp parsing & validation
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    valid_ts = parsed_ts.notna()
    df["timestamp"] = parsed_ts

    valid_mask = valid_stn & valid_ts
    invalid_regex_rows = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    if invalid_regex_rows > 0:
        audit_log.append(
            f"Removed {invalid_regex_rows:,} rows with invalid station ID format or unreadable timestamps."
        )
    else:
        audit_log.append("All station IDs and timestamps passed format validation.")

    # 3. Duplicate (station_id, timestamp) removal
    before_dup = len(df)
    df = df.sort_values(["station_id", "timestamp"]).drop_duplicates(
        subset=["station_id", "timestamp"], keep="first"
    )
    dup_removed = int(before_dup - len(df))
    if dup_removed > 0:
        audit_log.append(f"Removed {dup_removed:,} duplicate station-timestamp entries.")
    else:
        audit_log.append("No duplicate timestamps detected.")

    # 4. Coerce numeric sensor columns and handle physically impossible negatives
    fixed_count = 0
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col != "temperature":
            neg_mask = df[col] < 0
            if neg_mask.any():
                fixed_count += int(neg_mask.sum())
                df.loc[neg_mask, col] = np.nan

    # 5. Per-station IQR spike suppression & gap interpolation
    cleaned_parts = []
    for stn, grp in df.groupby("station_id", sort=True):
        g = grp.sort_values("timestamp").copy()
        for col in NUMERIC_COLS:
            s = g[col]
            valid_vals = s.dropna()
            if len(valid_vals) >= 6:
                q1 = float(valid_vals.quantile(0.25))
                q3 = float(valid_vals.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    upper_fence = q3 + 4.5 * iqr
                    spikes = s > upper_fence
                    if spikes.any():
                        fixed_count += int(spikes.sum())
                        g.loc[spikes, col] = np.nan

            missing_before = int(g[col].isna().sum())
            if missing_before > 0 and g[col].notna().sum() >= 2:
                g[col] = g[col].interpolate(method="linear", limit=6, limit_direction="both")
                missing_after = int(g[col].isna().sum())
                fixed_count += max(0, missing_before - missing_after)

        cleaned_parts.append(g)

    if cleaned_parts:
        df = pd.concat(cleaned_parts, ignore_index=True)

    if fixed_count > 0:
        audit_log.append(
            f"Repaired {fixed_count:,} missing gaps, negative glitches, or extreme sensor spikes."
        )

    # 6. Drop rows where primary PM2.5 reading is still missing
    before_drop = len(df)
    df = df.dropna(subset=["pm2_5"]).reset_index(drop=True)
    unrecoverable = int(before_drop - len(df))
    if unrecoverable > 0:
        audit_log.append(f"Dropped {unrecoverable:,} rows where PM2.5 remained completely missing.")

    clean_valid = int(len(df))
    audit_log.append(f"Final dataset ready: {clean_valid:,} verified hourly records.")

    summary = {
        "total_raw_rows": total_raw,
        "invalid_regex_rows": invalid_regex_rows,
        "duplicate_rows_removed": dup_removed,
        "missing_or_spike_rows_fixed": fixed_count,
        "unrecoverable_rows_dropped": unrecoverable,
        "clean_valid_rows": clean_valid,
        "audit_log": audit_log,
    }
    return df, summary