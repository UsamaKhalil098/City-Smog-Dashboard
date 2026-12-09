from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# EnviroCast — Data Validation, Cleaning & Audit Pipeline
PKT_TZ = ZoneInfo("Asia/Karachi")
UTC_TZ = ZoneInfo("UTC")

STATION_ID_PATTERN = re.compile(r"^STN-[A-Z]{3}-\d{3}$")

ALLOWED_ORIGINS: dict[str, str] = {
    "sensor": "Physical Sensor / Station Reading",
    "uploaded": "Uploaded Monitoring-Station Measurement",
    "live": "Open-Meteo API Estimate",
    "api": "Open-Meteo API Estimate",
    "model": "Open-Meteo API Estimate",
    "forecast": "Forecast Estimate",
    "cached": "Cached Record",
    "cache": "Cached Record",
    "synthetic": "Synthetic Sample Dataset",
}


@dataclass
class CleanAudit:
    """Cleaning pipeline ka audit summary (accepted, rejected, repairs, aur data origins)."""

    total_rows: int = 0
    accepted_rows: int = 0
    rejected_rows: int = 0
    duplicates_removed: int = 0
    out_of_range_repaired: int = 0
    stuck_sensor_flagged: int = 0
    iqr_outliers_flagged: int = 0
    interpolated_points: int = 0
    data_origins_present: list[str] = field(default_factory=list)
    rejection_reasons: dict[str, int] = field(default_factory=dict)


def normalize_data_origin(raw_origin: Any, fallback: str = "Open-Meteo API Estimate") -> str:
    """
    Data origin ko clear category mn standardize krta hai:
    sensor/uploaded readings, API estimates, forecasts, cached records, ya synthetic data.
    """
    if raw_origin is None or (isinstance(raw_origin, float) and pd.isna(raw_origin)):
        return fallback
    txt = str(raw_origin).strip()
    if not txt:
        return fallback
    low = txt.lower()
    for key, label in ALLOWED_ORIGINS.items():
        if key in low:
            return label
    return txt


def to_pkt_naive(series_or_val: Any, assume_tz: ZoneInfo = PKT_TZ) -> Any:
    """
    Timestamps ko Asia/Karachi (PKT) timezone mn normalize krta hai.
    Agar timezone-aware timestamp ho to Asia/Karachi mn convert kr k naive PKT timestamp banata hai;
    agar naive timestamp ho to assume_tz (default Asia/Karachi) maan kr handle krta hai.
    """
    if isinstance(series_or_val, pd.Series):
        cleaned = series_or_val.astype(str).str.replace(r"\s+PKT$", "", regex=True).str.strip()
        cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaT": np.nan})
        s = pd.to_datetime(cleaned, errors="coerce")
        try:
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_convert(PKT_TZ).dt.tz_localize(None)
            else:
                if assume_tz != PKT_TZ:
                    s = s.dt.tz_localize(assume_tz).dt.tz_convert(PKT_TZ).dt.tz_localize(None)
        except Exception:
            s = pd.to_datetime(cleaned, errors="coerce")
        return s

    if series_or_val is None or (isinstance(series_or_val, float) and pd.isna(series_or_val)):
        return pd.NaT
    val_str = re.sub(r"\s+PKT$", "", str(series_or_val).strip())
    dt = pd.to_datetime(val_str, errors="coerce")
    if pd.isna(dt):
        return pd.NaT
    if getattr(dt, "tzinfo", None) is not None:
        return dt.tz_convert(PKT_TZ).tz_localize(None)
    if assume_tz != PKT_TZ:
        return dt.tz_localize(assume_tz).tz_convert(PKT_TZ).tz_localize(None)
    return dt


def _clean_city_name(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    if len(s) < 2 or len(s) > 80:
        return None
    if not any(ch.isalpha() for ch in s):
        return None
    if not re.match(r"^[\w\s\-\.\',]+$", s, flags=re.UNICODE):
        return None
    return s.title()


def _clean_station_id(val: Any, city_name: str | None) -> str | None:
    if val is not None and not (isinstance(val, float) and pd.isna(val)):
        s = str(val).strip().upper()
        if STATION_ID_PATTERN.match(s):
            return s
    if city_name:
        letters = re.sub(r"[^A-Za-z]", "", city_name).upper()
        code = letters[:3] if len(letters) >= 3 else letters.ljust(3, "X")
        return f"STN-{code}-001"
    return None


def _numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def _record_reject(reasons: dict[str, int], mask: pd.Series, label: str) -> pd.Series:
    cnt = int(mask.sum())
    if cnt > 0:
        reasons[label] = reasons.get(label, 0) + cnt
    return mask


def clean_air_data(
    df: pd.DataFrame,
    default_city: str = "Bahawalpur",
    default_origin: str = "Open-Meteo API Estimate",
    source_label: str | None = None,
    assume_tz: ZoneInfo = PKT_TZ,
) -> tuple[pd.DataFrame, pd.DataFrame, CleanAudit]:
    """
    Existing main cleaner: air quality + weather observations validate aur clean krta hai.
    Missing values ko arbitrary zero nahi banata; rejected rows ko rejection_reason k sath alag rakhta hai.
    Return: (clean_df, rejected_df, audit)
    """
    audit = CleanAudit()
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["rejection_reason"]), audit

    work = df.copy().reset_index(drop=True)
    audit.total_rows = int(len(work))
    reasons: dict[str, int] = {}

    # Source timestamp aur data source/origin columns preserve krein
    if "source_timestamp" not in work.columns:
        if "timestamp" in work.columns:
            work["source_timestamp"] = work["timestamp"].astype(str)
        else:
            work["source_timestamp"] = ""

    origin_src = work["data_origin"] if "data_origin" in work.columns else pd.Series([default_origin] * len(work), index=work.index)
    work["data_origin"] = [normalize_data_origin(v, fallback=default_origin) for v in origin_src]

    if "data_source" not in work.columns:
        work["data_source"] = source_label if source_label else work["data_origin"]
    else:
        work["data_source"] = work["data_source"].fillna(source_label if source_label else work["data_origin"]).astype(str)

    # City validate krein
    if "city" not in work.columns and "city_name" in work.columns:
        work["city"] = work["city_name"]
    if "city" not in work.columns:
        work["city"] = default_city

    cleaned_cities = []
    for v in work["city"]:
        c = _clean_city_name(v)
        if c is None and default_city:
            c = _clean_city_name(default_city)
        cleaned_cities.append(c)
    work["city"] = cleaned_cities

    # Station ID validate ya derive krein
    raw_stns = work["station_id"] if "station_id" in work.columns else pd.Series([None] * len(work), index=work.index)
    work["station_id"] = [_clean_station_id(s, c) for s, c in zip(raw_stns, work["city"])]

    # Timestamps standardize to Asia/Karachi (PKT)
    ts_col = "timestamp" if "timestamp" in work.columns else ("timestamp_pkt" if "timestamp_pkt" in work.columns else None)
    if ts_col is None:
        rejected_all = work.copy()
        rejected_all["rejection_reason"] = "Missing timestamp column"
        audit.rejected_rows = int(len(rejected_all))
        audit.rejection_reasons["Missing timestamp column"] = int(len(rejected_all))
        return pd.DataFrame(), rejected_all, audit

    work["timestamp"] = to_pkt_naive(work[ts_col], assume_tz=assume_tz)
    work["timestamp_pkt"] = work["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S PKT")

    bad_ts_mask = _record_reject(reasons, work["timestamp"].isna(), "Invalid or missing timestamp")
    bad_city_mask = _record_reject(reasons, work["city"].isna(), "Invalid or missing city")
    bad_stn_mask = _record_reject(reasons, work["station_id"].isna(), "Invalid station_id")

    # Numeric columns parse krein (invalid strings -> NaN, zero nahi)
    num_cols = [
        "pm2_5", "pm10", "dust", "us_aqi", "european_aqi",
        "wind_speed", "wind_direction", "wind_gusts",
        "temperature", "apparent_temperature", "humidity",
        "surface_pressure", "cloud_cover", "precipitation",
        "rain", "snowfall", "visibility", "uv_index", "weather_code",
    ]
    for col in num_cols:
        if col in work.columns:
            work[col] = _numeric_col(work, col)

    # Core pollutant check: kam az kam PM2.5, PM10, ya AQI valid hona chahiye
    has_pm25 = work["pm2_5"].notna() if "pm2_5" in work.columns else pd.Series(False, index=work.index)
    has_pm10 = work["pm10"].notna() if "pm10" in work.columns else pd.Series(False, index=work.index)
    has_aqi = work["us_aqi"].notna() if "us_aqi" in work.columns else pd.Series(False, index=work.index)
    no_core_pollutant = _record_reject(
        reasons,
        ~(bad_ts_mask | bad_city_mask | bad_stn_mask) & ~(has_pm25 | has_pm10 | has_aqi),
        "Missing all core pollutant readings (PM2.5, PM10, AQI)",
    )

    drop_mask = bad_ts_mask | bad_city_mask | bad_stn_mask | no_core_pollutant
    rejected_df = work[drop_mask].copy()
    if not rejected_df.empty:
        def _reason_for_idx(i: int) -> str:
            r_list = []
            if bool(bad_ts_mask.iloc[i]):
                r_list.append("Invalid or missing timestamp")
            if bool(bad_city_mask.iloc[i]):
                r_list.append("Invalid or missing city")
            if bool(bad_stn_mask.iloc[i]):
                r_list.append("Invalid station_id")
            if bool(no_core_pollutant.iloc[i]):
                r_list.append("Missing all core pollutant readings (PM2.5, PM10, AQI)")
            return "; ".join(r_list) if r_list else "Rejected"

        rejected_df["rejection_reason"] = [_reason_for_idx(int(i)) for i in rejected_df.index]

    kept = work[~drop_mask].copy().sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    # Duplicate records remove krein (same station_id + city + timestamp)
    if not kept.empty:
        before_dup = len(kept)
        kept = kept.drop_duplicates(subset=["station_id", "city", "timestamp"], keep="last").reset_index(drop=True)
        dup_removed = before_dup - len(kept)
        audit.duplicates_removed = int(dup_removed)
        if dup_removed > 0:
            reasons["Duplicate station timestamp removed"] = int(dup_removed)

    # Physical bounds check aur repair (NaN ya clamp, arbitrary zero nahi)
    bounds: dict[str, tuple[float, float]] = {
        "pm2_5": (0.0, 999.0),
        "pm10": (0.0, 1500.0),
        "dust": (0.0, 2000.0),
        "us_aqi": (0.0, 500.0),
        "european_aqi": (0.0, 500.0),
        "temperature": (-35.0, 56.0),
        "apparent_temperature": (-40.0, 62.0),
        "humidity": (0.0, 100.0),
        "surface_pressure": (800.0, 1100.0),
        "wind_speed": (0.0, 180.0),
        "wind_direction": (0.0, 360.0),
        "wind_gusts": (0.0, 220.0),
        "precipitation": (0.0, 500.0),
        "rain": (0.0, 500.0),
        "snowfall": (0.0, 300.0),
        "cloud_cover": (0.0, 100.0),
        "visibility": (0.0, 60000.0),
        "uv_index": (0.0, 18.0),
    }
    repaired_total = 0
    for col, (lo, hi) in bounds.items():
        if col in kept.columns:
            s = kept[col]
            bad_b = s.notna() & ((s < lo) | (s > hi))
            cnt_b = int(bad_b.sum())
            if cnt_b > 0:
                repaired_total += cnt_b
                if col in {"pm2_5", "pm10", "us_aqi", "temperature", "humidity", "wind_speed", "precipitation"}:
                    # Out-of-bounds reading ko NaN mark krein (fake zero nahi)
                    kept.loc[bad_b, col] = np.nan
                else:
                    kept.loc[bad_b, col] = s.clip(lo, hi)
    audit.out_of_range_repaired = int(repaired_total)

    # Stuck sensor detection (6+ consecutive identical non-zero PM2.5 values)
    kept["stuck_sensor_flag"] = False
    if "pm2_5" in kept.columns and len(kept) >= 6:
        for _, grp in kept.groupby("station_id"):
            idxs = grp.index.tolist()
            vals = grp["pm2_5"].tolist()
            run_len = 1
            for k in range(1, len(vals)):
                if pd.notna(vals[k]) and pd.notna(vals[k - 1]) and vals[k] == vals[k - 1] and float(vals[k]) > 0.0:
                    run_len += 1
                    if run_len >= 6:
                        for j in range(k - run_len + 1, k + 1):
                            kept.loc[idxs[j], "stuck_sensor_flag"] = True
                else:
                    run_len = 1
    audit.stuck_sensor_flagged = int(kept["stuck_sensor_flag"].sum())

    # IQR outlier flag on PM2.5 per station (data delete nahi krta, sirf flag krta hai)
    kept["iqr_outlier_flag"] = False
    if "pm2_5" in kept.columns and not kept.empty:
        for _, grp in kept.groupby("station_id"):
            p_vals = grp["pm2_5"].dropna()
            if len(p_vals) < 8:
                continue
            q1 = float(p_vals.quantile(0.25))
            q3 = float(p_vals.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                upper = q3 + 2.5 * iqr
                lower = max(0.0, q1 - 2.5 * iqr)
                out_m = grp["pm2_5"].notna() & ((grp["pm2_5"] > upper) | (grp["pm2_5"] < lower))
                kept.loc[grp.index[out_m], "iqr_outlier_flag"] = True
        audit.iqr_outliers_flagged = int(kept["iqr_outlier_flag"].sum())

    # Short gaps (1-2 missing steps) linear interpolation per station (cross-station leakage sy bachao)
    interp_count = 0
    for col in ["pm2_5", "pm10", "temperature", "humidity", "wind_speed", "precipitation"]:
        if col in kept.columns and len(kept) >= 3:
            before_na = int(kept[col].isna().sum())
            kept[col] = kept.groupby("station_id", sort=False)[col].transform(
                lambda s: s.interpolate(method="linear", limit=2, limit_area="inside") if len(s) >= 3 else s
            )
            after_na = int(kept[col].isna().sum())
            if before_na > after_na:
                interp_count += (before_na - after_na)
    audit.interpolated_points = int(interp_count)

    audit.accepted_rows = int(len(kept))
    audit.rejected_rows = int(len(rejected_df))
    audit.rejection_reasons = reasons
    if "data_origin" in kept.columns:
        audit.data_origins_present = sorted(kept["data_origin"].dropna().astype(str).unique().tolist())

    return kept, rejected_df, audit


def clean_weather_dataset(
    df: pd.DataFrame,
    city: str = "Bahawalpur",
    default_origin: str = "Open-Meteo API Estimate",
    source_label: str = "Open-Meteo Weather API",
    assume_tz: ZoneInfo = PKT_TZ,
) -> tuple[pd.DataFrame, CleanAudit]:
    """
    Alag Weather dataset cleaner:
    Temperature, feels-like, humidity, wind speed/direction/gusts, precipitation,
    cloud cover, visibility, UV index, aur timestamps ko PKT mn validate/clean krta hai.
    Missing values ko zero nahi banata.
    """
    audit = CleanAudit()
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(), audit

    work = df.copy().reset_index(drop=True)
    audit.total_rows = int(len(work))
    reasons: dict[str, int] = {}

    ts_col = next((c for c in ["time_pkt", "timestamp", "time", "timestamp_pkt"] if c in work.columns), None)
    if ts_col is None:
        audit.rejected_rows = int(len(work))
        audit.rejection_reasons["Missing weather timestamp"] = int(len(work))
        return pd.DataFrame(), audit

    work["timestamp_pkt"] = to_pkt_naive(work[ts_col], assume_tz=assume_tz)
    work["time_str_pkt"] = work["timestamp_pkt"].dt.strftime("%Y-%m-%d %H:%M PKT")
    work["city"] = city

    origin_col = work["data_origin"] if "data_origin" in work.columns else pd.Series([default_origin] * len(work), index=work.index)
    work["data_origin"] = [normalize_data_origin(v, fallback=default_origin) for v in origin_col]
    work["data_source"] = source_label

    col_aliases = {
        "temperature": ["temperature", "temperature_2m", "temperature_c", "temperature_2m_max", "temperature_2m_min"],
        "apparent_temperature": ["apparent_temperature", "feels_like_c"],
        "humidity": ["humidity", "relative_humidity_2m", "humidity_pct", "humidity_mean"],
        "wind_speed": ["wind_speed", "wind_speed_10m", "wind_speed_kmh", "wind_speed_10m_max"],
        "wind_direction": ["wind_direction", "wind_direction_10m", "wind_direction_deg"],
        "wind_gusts": ["wind_gusts", "wind_gusts_10m", "wind_gusts_kmh"],
        "precipitation": ["precipitation", "precipitation_mm", "precipitation_sum", "rain"],
        "precipitation_probability": ["precipitation_probability", "precipitation_probability_max"],
        "cloud_cover": ["cloud_cover", "cloud_cover_pct"],
        "visibility": ["visibility", "visibility_m"],
        "uv_index": ["uv_index", "uv_index_max"],
        "weather_code": ["weather_code"],
    }
    for target, candidates in col_aliases.items():
        if target not in work.columns:
            found = next((c for c in candidates if c in work.columns), None)
            if found:
                work[target] = _numeric_col(work, found)
            else:
                work[target] = np.nan
        else:
            work[target] = _numeric_col(work, target)

    bad_ts = _record_reject(reasons, work["timestamp_pkt"].isna(), "Invalid weather timestamp")
    kept = work[~bad_ts].copy().sort_values("timestamp_pkt").reset_index(drop=True)

    if not kept.empty:
        before_dup = len(kept)
        kept = kept.drop_duplicates(subset=["timestamp_pkt"], keep="last").reset_index(drop=True)
        dup_cnt = before_dup - len(kept)
        audit.duplicates_removed = int(dup_cnt)
        if dup_cnt > 0:
            reasons["Duplicate weather timestamp removed"] = int(dup_cnt)

    w_bounds: dict[str, tuple[float, float]] = {
        "temperature": (-35.0, 56.0),
        "apparent_temperature": (-40.0, 62.0),
        "humidity": (0.0, 100.0),
        "wind_speed": (0.0, 180.0),
        "wind_direction": (0.0, 360.0),
        "wind_gusts": (0.0, 220.0),
        "precipitation": (0.0, 500.0),
        "precipitation_probability": (0.0, 100.0),
        "cloud_cover": (0.0, 100.0),
        "visibility": (0.0, 60000.0),
        "uv_index": (0.0, 18.0),
    }
    repaired = 0
    for col, (lo, hi) in w_bounds.items():
        if col not in kept.columns:
            continue
        s = kept[col]
        bad = s.notna() & ((s < lo) | (s > hi))
        cnt = int(bad.sum())
        if cnt > 0:
            repaired += cnt
            kept.loc[bad, col] = np.nan
    audit.out_of_range_repaired = int(repaired)
    audit.accepted_rows = int(len(kept))
    audit.rejected_rows = int(bad_ts.sum())
    audit.rejection_reasons = reasons
    audit.data_origins_present = sorted(kept["data_origin"].dropna().astype(str).unique().tolist()) if not kept.empty else []
    return kept, audit


def clean_smog_dataset(
    df: pd.DataFrame,
    city: str = "Bahawalpur",
    default_origin: str = "Open-Meteo API Estimate",
    source_label: str = "Open-Meteo Air Quality API",
    assume_tz: ZoneInfo = PKT_TZ,
) -> tuple[pd.DataFrame, CleanAudit]:
    """
    Alag Air Quality / Smog dataset cleaner:
    US AQI, European AQI, PM2.5, PM10, dust, aur timestamps ko PKT mn validate/clean krta hai.
    Weather variables mix nahi krta aur missing values ko zero nahi banata.
    """
    audit = CleanAudit()
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(), audit

    work = df.copy().reset_index(drop=True)
    audit.total_rows = int(len(work))
    reasons: dict[str, int] = {}

    ts_col = next((c for c in ["time_pkt", "timestamp", "time", "timestamp_pkt"] if c in work.columns), None)
    if ts_col is None:
        audit.rejected_rows = int(len(work))
        audit.rejection_reasons["Missing air-quality timestamp"] = int(len(work))
        return pd.DataFrame(), audit

    work["timestamp_pkt"] = to_pkt_naive(work[ts_col], assume_tz=assume_tz)
    work["time_str_pkt"] = work["timestamp_pkt"].dt.strftime("%Y-%m-%d %H:%M PKT")
    work["city"] = city

    origin_col = work["data_origin"] if "data_origin" in work.columns else pd.Series([default_origin] * len(work), index=work.index)
    work["data_origin"] = [normalize_data_origin(v, fallback=default_origin) for v in origin_col]
    work["data_source"] = source_label

    aq_aliases = {
        "us_aqi": ["us_aqi", "aqi"],
        "european_aqi": ["european_aqi"],
        "pm2_5": ["pm2_5", "pm25"],
        "pm10": ["pm10"],
        "dust": ["dust"],
    }
    for target, candidates in aq_aliases.items():
        if target not in work.columns:
            found = next((c for c in candidates if c in work.columns), None)
            work[target] = _numeric_col(work, found) if found else np.nan
        else:
            work[target] = _numeric_col(work, target)

    bad_ts = _record_reject(reasons, work["timestamp_pkt"].isna(), "Invalid air-quality timestamp")
    kept = work[~bad_ts].copy().sort_values("timestamp_pkt").reset_index(drop=True)

    if not kept.empty:
        before_dup = len(kept)
        kept = kept.drop_duplicates(subset=["timestamp_pkt"], keep="last").reset_index(drop=True)
        dup_cnt = before_dup - len(kept)
        audit.duplicates_removed = int(dup_cnt)
        if dup_cnt > 0:
            reasons["Duplicate air-quality timestamp removed"] = int(dup_cnt)

    aq_bounds: dict[str, tuple[float, float]] = {
        "us_aqi": (0.0, 500.0),
        "european_aqi": (0.0, 500.0),
        "pm2_5": (0.0, 999.0),
        "pm10": (0.0, 1500.0),
        "dust": (0.0, 2000.0),
    }
    repaired = 0
    for col, (lo, hi) in aq_bounds.items():
        s = kept[col]
        bad = s.notna() & ((s < lo) | (s > hi))
        cnt = int(bad.sum())
        if cnt > 0:
            repaired += cnt
            kept.loc[bad, col] = np.nan
    audit.out_of_range_repaired = int(repaired)
    audit.accepted_rows = int(len(kept))
    audit.rejected_rows = int(bad_ts.sum())
    audit.rejection_reasons = reasons
    audit.data_origins_present = sorted(kept["data_origin"].dropna().astype(str).unique().tolist()) if not kept.empty else []
    return kept, audit


def prepare_uploaded_csv(
    df: pd.DataFrame,
    batch_name: str = "uploaded_batch",
    default_city: str = "Bahawalpur",
) -> tuple[pd.DataFrame, pd.DataFrame, CleanAudit]:
    """Uploaded station CSV ko standardize kr k clean_air_data() sy guzarta hai."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["rejection_reason"]), CleanAudit()

    work = df.copy()
    work.columns = [str(c).strip().lower().replace(" ", "_") for c in work.columns]

    rename_map = {
        "pm25": "pm2_5",
        "pm2.5": "pm2_5",
        "pm2.5_(µg/m³)": "pm2_5",
        "pm10_(µg/m³)": "pm10",
        "aqi": "us_aqi",
        "city_name": "city",
        "station": "station_id",
        "temp": "temperature",
        "temp_c": "temperature",
        "temp_(°c)": "temperature",
        "rh": "humidity",
        "wind": "wind_speed",
        "wind_(km/h)": "wind_speed",
        "ts": "timestamp",
        "time": "timestamp",
        "datetime": "timestamp",
        "date_time": "timestamp",
    }
    work = work.rename(columns={k: v for k, v in rename_map.items() if k in work.columns and v not in work.columns})
    work["data_origin"] = "Uploaded Monitoring-Station Measurement"
    work["data_source"] = f"Uploaded CSV ({batch_name})"
    return clean_air_data(
        work,
        default_city=default_city,
        default_origin="Uploaded Monitoring-Station Measurement",
        source_label=f"Uploaded CSV ({batch_name})",
    )