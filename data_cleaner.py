"""
data_cleaner.py
===============
Regex validation + Pandas/NumPy cleaning pipeline for air-quality logs.

Pipeline (each step is counted so the dashboard's "Data Health Box" is exact):

1. Normalise column names (accepts common aliases such as ``pm25``/``station``).
2. Regex ``re`` validation of station IDs  (^STN-[A-Z]{3}-\\d{3}$)  and ISO
   timestamps.  Rows failing either check are rejected.
3. Remove duplicate (station, timestamp) rows.
4. Coerce numeric columns; blank / text cells become NaN.
5. Flag corrupt readings -> NaN:
      * outside physical sensor bounds (e.g. 0 <= PM2.5 <= 1000),
      * stuck sensor (>= N identical consecutive PM readings),
      * statistical spikes (Tukey/IQR fence, per station).
6. Repair short gaps by time interpolation; rows whose PM2.5 cannot be
   recovered are dropped.

Row accounting always satisfies
    total_raw_rows = invalid_regex_rows + duplicate_rows_removed
                     + unrecoverable_rows_dropped + clean_valid_rows
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Regex validators
# --------------------------------------------------------------------------- #
STATION_RE = re.compile(r"^STN-[A-Z]{3}-\d{3}$")

# ISO-8601 date-time: YYYY-MM-DD[T or space]HH:MM[:SS[.fff]][Z or +HH:MM]
ISO_TS_RE = re.compile(
    r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"
    r"[T ]([01]\d|2[0-3]):[0-5]\d(:[0-5]\d(\.\d+)?)?"
    r"(Z|[+-](0\d|1[0-4]):?[0-5]\d)?$"
)
_TZ_SUFFIX_RE = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")

# --------------------------------------------------------------------------- #
# Column handling
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS = ["station_id", "timestamp", "pm2_5"]
NUMERIC_COLUMNS = ["pm2_5", "pm10", "dust", "wind_speed", "temperature"]
PM_COLUMNS = ["pm2_5", "pm10"]  # columns checked for stuck/spike behaviour

COLUMN_ALIASES = {
    "station_id": ["station_id", "station", "stationid", "station_code", "device_id",
                   "sensor_id", "meter_id", "id", "site_id"],
    "timestamp": ["timestamp", "time", "datetime", "date_time", "date", "ts", "recorded_at"],
    "pm2_5": ["pm2_5", "pm25", "pm2.5", "pm_2_5", "pm2_5_ugm3", "pm2.5_ugm3"],
    "pm10": ["pm10", "pm_10", "pm10_ugm3"],
    "dust": ["dust", "dust_ugm3"],
    "wind_speed": ["wind_speed", "windspeed", "wind", "wind_speed_10m", "wind_kmh"],
    "temperature": ["temperature", "temp", "temperature_2m", "temp_c", "temperature_c"],
}

# Physical plausibility limits (inclusive)
PHYSICAL_BOUNDS = {
    "pm2_5": (0.0, 1000.0),
    "pm10": (0.0, 2000.0),
    "dust": (0.0, 2000.0),
    "wind_speed": (0.0, 150.0),      # km/h
    "temperature": (-30.0, 55.0),    # deg C
}


class DataFormatError(ValueError):
    """Raised when an input file cannot be interpreted as air-quality data."""


def _canon(name: object) -> str:
    return re.sub(r"[^a-z0-9.]+", "_", str(name).lower().strip()).strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename aliased columns to the canonical names; raise if required ones are absent."""
    if df is None or df.shape[1] == 0:
        raise DataFormatError("The file has no columns.")
    lookup = {alias: canon for canon, aliases in COLUMN_ALIASES.items() for alias in aliases}
    rename, seen = {}, set()
    for col in df.columns:
        canon = lookup.get(_canon(col))
        if canon and canon not in seen:
            rename[col] = canon
            seen.add(canon)
    out = df.rename(columns=rename)
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise DataFormatError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Found columns: {', '.join(map(str, df.columns[:12]))}. "
            "Expected at least: station_id, timestamp, pm2_5 "
            "(optional: pm10, dust, wind_speed, temperature)."
        )
    for col in NUMERIC_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out[["station_id", "timestamp"] + NUMERIC_COLUMNS].copy()


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def validate_station_ids(series: pd.Series) -> np.ndarray:
    """Boolean mask: True where the station ID matches ^STN-[A-Z]{3}-\\d{3}$."""
    return np.array([bool(STATION_RE.match(v.strip())) if isinstance(v, str) else False
                     for v in series], dtype=bool)


def validate_timestamps(series: pd.Series) -> np.ndarray:
    """Boolean mask: True where the text is a valid ISO date-time."""
    if pd.api.types.is_datetime64_any_dtype(series):
        series = series.dt.strftime("%Y-%m-%dT%H:%M:%S")
    return np.array([bool(ISO_TS_RE.match(v.strip())) if isinstance(v, str) else False
                     for v in series], dtype=bool)


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse validated ISO strings to naive local (Asia/Karachi) datetimes."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    text = series.astype(str).str.strip()
    has_tz = np.array([bool(_TZ_SUFFIX_RE.search(t)) for t in text], dtype=bool)
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if (~has_tz).any():
        out[~has_tz] = pd.to_datetime(text[~has_tz], errors="coerce").astype("datetime64[ns]")
    if has_tz.any():
        aware = pd.to_datetime(text[has_tz], errors="coerce", utc=True)
        out[has_tz] = aware.dt.tz_convert("Asia/Karachi").dt.tz_localize(None).astype("datetime64[ns]")
    return out


# --------------------------------------------------------------------------- #
# Per-station cleaning
# --------------------------------------------------------------------------- #
def _stuck_mask(values: np.ndarray, min_run: int) -> np.ndarray:
    """True for readings that belong to a run of >= min_run identical values."""
    n = values.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    finite = np.isfinite(values)
    same_as_prev = np.zeros(n, dtype=bool)
    same_as_prev[1:] = finite[1:] & finite[:-1] & (values[1:] == values[:-1])
    run_id = np.cumsum(~same_as_prev)
    run_len = np.bincount(run_id)[run_id]
    return finite & (run_len >= min_run)


def _clean_station(g: pd.DataFrame, spike_k: float, stuck_run: int,
                   max_gap: int, counters: dict) -> tuple[pd.DataFrame, int]:
    """Clean one station's rows. Returns (cleaned frame, rows dropped)."""
    g = g.sort_values("timestamp").reset_index(drop=True)
    flagged = g[NUMERIC_COLUMNS].isna().to_numpy().copy()      # missing cells so far
    counters["missing_cells"] += int(flagged.sum())

    # 1) physical bounds
    for j, col in enumerate(NUMERIC_COLUMNS):
        lo, hi = PHYSICAL_BOUNDS[col]
        v = g[col].to_numpy(float)
        bad = np.isfinite(v) & ((v < lo) | (v > hi))
        counters["out_of_bounds_cells"] += int(bad.sum())
        g.loc[bad, col] = np.nan
        flagged[:, j] |= bad
        g.loc[~np.isfinite(g[col].to_numpy(float)), col] = np.nan  # +/-inf -> NaN

    # 2) stuck sensor + 3) IQR spikes (PM columns)
    for col in PM_COLUMNS:
        j = NUMERIC_COLUMNS.index(col)
        v = g[col].to_numpy(float)
        stuck = _stuck_mask(v, stuck_run)
        counters["stuck_cells"] += int(stuck.sum())
        g.loc[stuck, col] = np.nan
        flagged[:, j] |= stuck

        v = g[col].to_numpy(float)
        finite = v[np.isfinite(v)]
        spike = np.zeros(v.size, dtype=bool)
        if finite.size >= 8:
            # (a) global Tukey/IQR fence for the station
            q1, q3 = np.percentile(finite, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                spike |= np.isfinite(v) & (v > q3 + spike_k * iqr)
            # (b) local spike: far above the centred rolling median of its neighbours
            med = pd.Series(v).rolling(7, center=True, min_periods=3).median().to_numpy()
            resid = v - med
            ok = np.isfinite(resid)
            if ok.sum() >= 8:
                sigma = 1.4826 * np.median(np.abs(resid[ok] - np.median(resid[ok])))
                spike |= ok & (resid > 5 * sigma) & (resid > 0.75 * med)
        counters["spike_cells"] += int(spike.sum())
        g.loc[spike, col] = np.nan
        flagged[:, j] |= spike

    # 4) repair short gaps (time interpolation, then edge fill)
    idx = g.set_index("timestamp")
    num = idx[NUMERIC_COLUMNS].astype(float)
    num = num.interpolate(method="time", limit=max_gap, limit_area="inside")
    num = num.ffill(limit=max_gap).bfill(limit=max_gap)
    g[NUMERIC_COLUMNS] = num.to_numpy()

    keep = g["pm2_5"].notna().to_numpy()
    dropped = int((~keep).sum())
    g["_fixed"] = flagged.any(axis=1)
    return g[keep].copy(), dropped


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def clean_dataframe(raw: pd.DataFrame, spike_k: float = 3.0, stuck_run: int = 6,
                    max_gap: int = 3) -> tuple[pd.DataFrame, dict]:
    """
    Run the full cleaning pipeline.

    Returns ``(clean_df, summary)``. ``summary`` contains the five mandatory
    keys (total_raw_rows, invalid_regex_rows, duplicate_rows_removed,
    missing_or_spike_rows_fixed, clean_valid_rows) plus extra audit details.
    Raises DataFormatError for unusable files.
    """
    df = normalize_columns(raw)
    total_raw = int(len(df))
    if total_raw == 0:
        raise DataFormatError("The file contains headers but no data rows.")

    log: list[str] = [f"Loaded {total_raw} raw rows."]
    counters = dict(missing_cells=0, out_of_bounds_cells=0, stuck_cells=0, spike_cells=0)

    # --- regex validation ------------------------------------------------- #
    ok_station = validate_station_ids(df["station_id"])
    ok_time = validate_timestamps(df["timestamp"])
    bad_station, bad_time = int((~ok_station).sum()), int((~ok_time).sum())
    valid = ok_station & ok_time
    df = df[valid].copy()
    if df.empty:
        raise DataFormatError("No row passed the station-ID / timestamp regex validation "
                              "(expected IDs like STN-LHR-001 and ISO timestamps like 2026-11-26T14:00).")
    df["station_id"] = df["station_id"].astype(str).str.strip()
    df["timestamp"] = parse_timestamps(df["timestamp"])

    unparsable = df["timestamp"].isna()          # e.g. 2026-02-30 passes the regex
    if unparsable.any():
        df = df[~unparsable].copy()
    invalid_regex = total_raw - int(len(df))
    log.append(f"Regex check rejected {invalid_regex} rows "
               f"({bad_station} bad station IDs, {bad_time} bad timestamps, "
               f"{int(unparsable.sum())} impossible dates).")
    if df.empty:
        raise DataFormatError("No row passed the station-ID / timestamp regex validation.")

    # --- duplicates ------------------------------------------------------- #
    dup = df.duplicated(subset=["station_id", "timestamp"], keep="first")
    dup_removed = int(dup.sum())
    df = df[~dup].copy()
    log.append(f"Removed {dup_removed} duplicate station+timestamp rows.")

    # --- numeric coercion ------------------------------------------------- #
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    # --- per-station cleaning -------------------------------------------- #
    parts, unrecoverable = [], 0
    for _, g in df.groupby("station_id", sort=True):
        cleaned, dropped = _clean_station(g, spike_k, stuck_run, max_gap, counters)
        parts.append(cleaned)
        unrecoverable += dropped
    clean = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()
    fixed_rows = int(clean["_fixed"].sum()) if len(clean) else 0
    clean = clean.drop(columns=["_fixed"], errors="ignore")
    clean = clean.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    log.append(f"Found {counters['missing_cells']} blank/non-numeric cells, "
               f"{counters['out_of_bounds_cells']} out-of-bounds cells, "
               f"{counters['stuck_cells']} stuck-sensor cells, "
               f"{counters['spike_cells']} IQR spike cells.")
    log.append(f"Repaired {fixed_rows} rows by interpolation; "
               f"dropped {unrecoverable} rows whose PM2.5 could not be recovered.")
    log.append(f"Clean valid rows: {len(clean)}.")

    summary = {
        "total_raw_rows": total_raw,
        "invalid_regex_rows": invalid_regex,
        "duplicate_rows_removed": dup_removed,
        "missing_or_spike_rows_fixed": fixed_rows,
        "clean_valid_rows": int(len(clean)),
        # extra audit detail
        "unrecoverable_rows_dropped": unrecoverable,
        "invalid_station_ids": bad_station,
        "invalid_timestamps": bad_time + int(unparsable.sum()),
        "missing_cells": counters["missing_cells"],
        "out_of_bounds_cells": counters["out_of_bounds_cells"],
        "stuck_cells": counters["stuck_cells"],
        "spike_cells": counters["spike_cells"],
        "stations": sorted(clean["station_id"].unique().tolist()) if len(clean) else [],
        "audit_log": log,
    }
    return clean, summary


def empty_summary() -> dict:
    """Zeroed summary used when no dataset is loaded."""
    return {"total_raw_rows": 0, "invalid_regex_rows": 0, "duplicate_rows_removed": 0,
            "missing_or_spike_rows_fixed": 0, "clean_valid_rows": 0,
            "unrecoverable_rows_dropped": 0, "stations": [], "audit_log": []}
