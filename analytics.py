from __future__ import annotations

from datetime import datetime
from io import BytesIO
import math
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# EnviroCast — Environmental Analytics, AQI, Correlations & Reports
PKT_TZ = ZoneInfo("Asia/Karachi")
AQI_METHODOLOGY_LABEL = "US-EPA AQI Scale (0-500) with PM2.5 Breakpoint Fallback"

WHO_24H_PM25_UGM3: float = 15.0
WHO_24H_PM10_UGM3: float = 45.0
NEQS_24H_PM25_UGM3: float = 35.0
NEQS_24H_PM10_UGM3: float = 150.0


def _clean_num(val: Any) -> float | None:
    """Invalid, NaN, ya infinite value ko None return krta hai (zero nahi banata)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype="float64")
    s = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return s[np.isfinite(s)]


def _to_pkt_series(df: pd.DataFrame, cols: tuple[str, ...] = ("timestamp", "timestamp_pkt", "time_pkt", "time")) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype="datetime64[ns]")
    for c in cols:
        if c in df.columns:
            raw_s = df[c].astype(str).str.replace(" PKT", "", regex=False)
            dt_s = pd.to_datetime(raw_s, errors="coerce")
            if dt_s.notna().any():
                try:
                    if getattr(dt_s.dt, "tz", None) is not None:
                        dt_s = dt_s.dt.tz_convert(PKT_TZ).dt.tz_localize(None)
                except Exception:
                    pass
                return dt_s
    return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")


def _latest_valid_value(df: pd.DataFrame, col_candidates: tuple[str, ...]) -> float | None:
    """
    Hourly series (jis mn past + future forecast rows ho sakte hain) sy
    current PKT time (<= now_pkt) tak ki sab sy taaza valid numeric value nikalta hai.
    Agar sirf future timestamps hon to earliest valid row, aur timestamps na hon to last valid row deta hai.
    """
    if df is None or df.empty:
        return None
    col = next((c for c in col_candidates if c in df.columns), None)
    if col is None:
        return None
    vals = pd.to_numeric(df[col], errors="coerce")
    valid_mask = np.isfinite(vals)
    if not valid_mask.any():
        return None

    ts = _to_pkt_series(df)
    ts_valid = ts[valid_mask]
    vals_valid = vals[valid_mask]
    if ts_valid.notna().any():
        now_naive = datetime.now(PKT_TZ).replace(tzinfo=None)
        sub_df = pd.DataFrame({"ts": ts_valid, "val": vals_valid}).dropna(subset=["ts"]).sort_values("ts")
        if not sub_df.empty:
            past_or_now = sub_df[sub_df["ts"] <= now_naive]
            chosen = past_or_now.iloc[-1] if not past_or_now.empty else sub_df.iloc[0]
            return float(chosen["val"])
    return float(vals_valid.iloc[-1])


def pm25_to_us_aqi(pm25: Any) -> float | None:
    """US-EPA 24-hour PM2.5 breakpoint formula sy AQI nikalta hai (0-500)."""
    c = _clean_num(pm25)
    if c is None or c < 0.0:
        return None
    c_val = round(c, 1)
    breakpoints: list[tuple[float, float, int, int]] = [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ]
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= c_val <= c_hi:
            aqi = ((i_hi - i_lo) / (c_hi - c_lo)) * (c_val - c_lo) + i_lo
            return round(float(aqi), 1)
    if c_val > 500.4:
        return 500.0
    # 12.0 aur 12.1 k darmiyan decimal gap ko smoothly handle krein
    if 12.0 < c_val < 12.1:
        return 50.5
    return None


def compute_effective_aqi(us_aqi: Any, pm25: Any) -> tuple[float | None, str]:
    """
    Reported US-EPA AQI ko priority deta hai; agar na ho to PM2.5 breakpoint sy calculate krta hai.
    Return: (aqi_value_or_none, basis_label)
    """
    u = _clean_num(us_aqi)
    if u is not None and 0.0 <= u <= 500.0:
        return round(u, 1), AQI_METHODOLOGY_LABEL
    derived = pm25_to_us_aqi(pm25)
    if derived is not None:
        return derived, f"{AQI_METHODOLOGY_LABEL} (Derived from PM2.5)"
    return None, AQI_METHODOLOGY_LABEL


def classify_aqi(aqi: Any, pm25: Any = None) -> dict[str, Any]:
    """
    US-EPA AQI scale aur smog intensity category classify krta hai.
    Kabhi fake category ya random color nahi deta; missing pr 'Data Unavailable' return krta hai.
    """
    val, basis = compute_effective_aqi(aqi, pm25)
    if val is None:
        return {
            "aqi": None,
            "scale": AQI_METHODOLOGY_LABEL,
            "category": "Data Unavailable",
            "smog_intensity": "Data Unavailable",
            "status_color": "#64748B",
            "badge_bg": "#F1F5F9",
            "icon": "🌫️",
            "advice": "AQI and PM2.5 measurements are currently unavailable; no zero or estimated value is substituted.",
        }

    if val <= 50:
        return {
            "aqi": val,
            "scale": basis,
            "category": "Good",
            "smog_intensity": "Clear Air",
            "status_color": "#16A34A",
            "badge_bg": "#DCFCE7",
            "icon": "☀️",
            "advice": "Air quality is satisfactory; normal outdoor activities are suitable.",
        }
    if val <= 100:
        return {
            "aqi": val,
            "scale": basis,
            "category": "Moderate",
            "smog_intensity": "Light Haze",
            "status_color": "#EAB308",
            "badge_bg": "#FEF9C3",
            "icon": "🌤️",
            "advice": "Air quality is acceptable; unusually sensitive individuals should consider limiting prolonged outdoor exertion.",
        }
    if val <= 150:
        return {
            "aqi": val,
            "scale": basis,
            "category": "Unhealthy for Sensitive Groups",
            "smog_intensity": "Moderate Smog",
            "status_color": "#F97316",
            "badge_bg": "#FFEDD5",
            "icon": "⛅",
            "advice": "Children, older adults, and people with respiratory or heart conditions should reduce prolonged outdoor exertion.",
        }
    if val <= 200:
        return {
            "aqi": val,
            "scale": basis,
            "category": "Unhealthy",
            "smog_intensity": "Heavy Smog",
            "status_color": "#DC2626",
            "badge_bg": "#FEE2E2",
            "icon": "☁️",
            "advice": "Everyone may begin to experience health effects; reduce strenuous outdoor activities.",
        }
    if val <= 300:
        return {
            "aqi": val,
            "scale": basis,
            "category": "Very Unhealthy",
            "smog_intensity": "Very Heavy Smog",
            "status_color": "#7E22CE",
            "badge_bg": "#F3E8FF",
            "icon": "🌫️",
            "advice": "Health alert: limit outdoor exposure and wear a well-fitted mask when going outside.",
        }
    return {
        "aqi": val,
        "scale": basis,
        "category": "Hazardous",
        "smog_intensity": "Hazardous",
        "status_color": "#7F1D1D",
        "badge_bg": "#FEE2E2",
        "icon": "⛔",
        "advice": "Emergency air-quality conditions: avoid going outdoors and keep indoor air filtered.",
    }


def smog_visual_icon(aqi: Any, pm25: Any = None) -> tuple[str, str, str]:
    """
    Sirf pollution/smog intensity k mutabiq visual indicator, label, aur color return krta hai.
    Weather condition ya barish/dhoop sy isay mix nahi kiya jata.
    """
    info = classify_aqi(aqi, pm25)
    val = info["aqi"]
    if val is None:
        return ("❔", "Forecast Unavailable", "#64748B")
    if val <= 50:
        return ("🟢☀️", "Clear Air", "#16A34A")
    if val <= 100:
        return ("🟡🌫️", "Light Haze", "#CA8A04")
    if val <= 125:
        return ("🟠🌫️", "Moderate Haze", "#EA580C")
    if val <= 150:
        return ("🟠🏭", "Light Smog", "#F97316")
    if val <= 200:
        return ("🔴🏭", "Moderate Smog", "#DC2626")
    if val <= 250:
        return ("🟣🏭", "Heavy Smog", "#7E22CE")
    if val <= 300:
        return ("🟣💨", "Very Heavy Smog", "#6B21A8")
    return ("🟤⛔", "Hazardous", "#7F1D1D")


def summarize_smog_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """
    Smog/pollution dataset ki statistics nikalta hai:
    average, minimum, maximum AQI; PM2.5 aur PM10 stats; aur historical trend.
    """
    if df is None or df.empty:
        return {
            "scale": AQI_METHODOLOGY_LABEL,
            "observations": 0,
            "avg_aqi": None,
            "min_aqi": None,
            "max_aqi": None,
            "latest_aqi": None,
            "current_category": "Data Unavailable",
            "current_smog_intensity": "Data Unavailable",
            "status_color": "#64748B",
            "pm25_avg": None,
            "pm25_min": None,
            "pm25_max": None,
            "pm25_latest": None,
            "pm10_avg": None,
            "pm10_min": None,
            "pm10_max": None,
            "pm10_latest": None,
            "dust_avg": None,
            "dust_max": None,
            "trend_label": "Insufficient Data",
            "trend_delta_aqi": None,
            "who_pm25_exceedance_pct": None,
            "neqs_pm25_exceedance_pct": None,
        }

    # Har row k liye effective AQI series tayyar krein
    aqi_list: list[float] = []
    pm25_s = pd.to_numeric(df["pm2_5"], errors="coerce") if "pm2_5" in df.columns else pd.Series(np.nan, index=df.index)
    us_s = pd.to_numeric(df["us_aqi"], errors="coerce") if "us_aqi" in df.columns else pd.Series(np.nan, index=df.index)

    for u_val, p_val in zip(us_s.tolist(), pm25_s.tolist()):
        eff, _ = compute_effective_aqi(u_val, p_val)
        if eff is not None:
            aqi_list.append(float(eff))

    pm25_clean = _numeric_series(df, "pm2_5")
    pm10_clean = _numeric_series(df, "pm10")
    dust_clean = _numeric_series(df, "dust")

    avg_aqi = round(float(np.mean(aqi_list)), 1) if aqi_list else None
    min_aqi = round(float(np.min(aqi_list)), 1) if aqi_list else None
    max_aqi = round(float(np.max(aqi_list)), 1) if aqi_list else None

    pm25_avg = round(float(pm25_clean.mean()), 1) if not pm25_clean.empty else None
    pm25_min = round(float(pm25_clean.min()), 1) if not pm25_clean.empty else None
    pm25_max = round(float(pm25_clean.max()), 1) if not pm25_clean.empty else None
    pm25_latest_raw = _latest_valid_value(df, ("pm2_5", "pm25"))
    pm25_latest = round(pm25_latest_raw, 1) if pm25_latest_raw is not None else None

    pm10_avg = round(float(pm10_clean.mean()), 1) if not pm10_clean.empty else None
    pm10_min = round(float(pm10_clean.min()), 1) if not pm10_clean.empty else None
    pm10_max = round(float(pm10_clean.max()), 1) if not pm10_clean.empty else None
    pm10_latest_raw = _latest_valid_value(df, ("pm10",))
    pm10_latest = round(pm10_latest_raw, 1) if pm10_latest_raw is not None else None

    us_aqi_latest_raw = _latest_valid_value(df, ("us_aqi", "aqi"))
    latest_aqi, _ = compute_effective_aqi(us_aqi_latest_raw, pm25_latest)

    dust_avg = round(float(dust_clean.mean()), 1) if not dust_clean.empty else None
    dust_max = round(float(dust_clean.max()), 1) if not dust_clean.empty else None

    # Historical pollution trend (second half vs first half average AQI)
    trend_label = "Insufficient Data"
    trend_delta: float | None = None
    if len(aqi_list) >= 6:
        mid = len(aqi_list) // 2
        first_mean = float(np.mean(aqi_list[:mid]))
        second_mean = float(np.mean(aqi_list[mid:]))
        diff = round(second_mean - first_mean, 1)
        trend_delta = diff
        if diff >= 8.0:
            trend_label = f"Rising (+{diff} AQI vs earlier period)"
        elif diff <= -8.0:
            trend_label = f"Improving ({diff} AQI vs earlier period)"
        else:
            trend_label = f"Steady ({diff:+.1f} AQI vs earlier period)"

    who_pct = round(float((pm25_clean > WHO_24H_PM25_UGM3).mean() * 100.0), 1) if not pm25_clean.empty else None
    neqs_pct = round(float((pm25_clean > NEQS_24H_PM25_UGM3).mean() * 100.0), 1) if not pm25_clean.empty else None

    latest_cls = classify_aqi(latest_aqi, pm25_latest)

    return {
        "scale": AQI_METHODOLOGY_LABEL,
        "observations": int(max(len(aqi_list), len(pm25_clean), len(pm10_clean))),
        "avg_aqi": avg_aqi,
        "min_aqi": min_aqi,
        "max_aqi": max_aqi,
        "latest_aqi": latest_aqi,
        "current_category": latest_cls["category"],
        "current_smog_intensity": latest_cls["smog_intensity"],
        "status_color": latest_cls["status_color"],
        "pm25_avg": pm25_avg,
        "pm25_min": pm25_min,
        "pm25_max": pm25_max,
        "pm25_latest": pm25_latest,
        "pm10_avg": pm10_avg,
        "pm10_min": pm10_min,
        "pm10_max": pm10_max,
        "pm10_latest": pm10_latest,
        "dust_avg": dust_avg,
        "dust_max": dust_max,
        "trend_label": trend_label,
        "trend_delta_aqi": trend_delta,
        "who_pm25_exceedance_pct": who_pct,
        "neqs_pm25_exceedance_pct": neqs_pct,
    }


def summarize_weather_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """
    Alag Weather analytics: sirf temperature (°C), humidity (%), wind speed (km/h),
    aur precipitation (mm) ki statistics nikalta hai (AQI/PM2.5 mix nahi krta).
    """
    if df is None or df.empty:
        return {
            "observations": 0,
            "temp_avg_c": None,
            "temp_min_c": None,
            "temp_max_c": None,
            "temp_latest_c": None,
            "humidity_avg_pct": None,
            "humidity_min_pct": None,
            "humidity_max_pct": None,
            "humidity_latest_pct": None,
            "wind_avg_kmh": None,
            "wind_min_kmh": None,
            "wind_max_kmh": None,
            "wind_latest_kmh": None,
            "precip_total_mm": None,
            "precip_max_mm": None,
        }

    t_s = _numeric_series(df, "temperature")
    if t_s.empty:
        t_s = _numeric_series(df, "temperature_2m")

    h_s = _numeric_series(df, "humidity")
    if h_s.empty:
        h_s = _numeric_series(df, "relative_humidity_2m")

    w_s = _numeric_series(df, "wind_speed")
    if w_s.empty:
        w_s = _numeric_series(df, "wind_speed_10m")

    p_s = _numeric_series(df, "precipitation")

    t_latest_raw = _latest_valid_value(df, ("temperature", "temperature_2m"))
    h_latest_raw = _latest_valid_value(df, ("humidity", "relative_humidity_2m"))
    w_latest_raw = _latest_valid_value(df, ("wind_speed", "wind_speed_10m"))

    return {
        "observations": int(max(len(t_s), len(h_s), len(w_s), len(p_s))),
        "temp_avg_c": round(float(t_s.mean()), 1) if not t_s.empty else None,
        "temp_min_c": round(float(t_s.min()), 1) if not t_s.empty else None,
        "temp_max_c": round(float(t_s.max()), 1) if not t_s.empty else None,
        "temp_latest_c": round(t_latest_raw, 1) if t_latest_raw is not None else None,
        "humidity_avg_pct": round(float(h_s.mean()), 1) if not h_s.empty else None,
        "humidity_min_pct": round(float(h_s.min()), 1) if not h_s.empty else None,
        "humidity_max_pct": round(float(h_s.max()), 1) if not h_s.empty else None,
        "humidity_latest_pct": round(h_latest_raw, 1) if h_latest_raw is not None else None,
        "wind_avg_kmh": round(float(w_s.mean()), 1) if not w_s.empty else None,
        "wind_min_kmh": round(float(w_s.min()), 1) if not w_s.empty else None,
        "wind_max_kmh": round(float(w_s.max()), 1) if not w_s.empty else None,
        "wind_latest_kmh": round(w_latest_raw, 1) if w_latest_raw is not None else None,
        "precip_total_mm": round(float(p_s.sum()), 1) if not p_s.empty else None,
        "precip_max_mm": round(float(p_s.max()), 1) if not p_s.empty else None,
    }


def aggregate_temporal(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """
    Hourly ('H'), Daily ('D'), Weekly ('W'), ya Monthly ('ME'/'M') aggregation PKT timestamps pr.
    Sirf available numeric columns ka mean/min/max/count nikalta hai.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    ts = _to_pkt_series(df)
    work = df.copy()
    work["_ts_pkt"] = ts
    work = work.dropna(subset=["_ts_pkt"])
    if work.empty:
        return pd.DataFrame()

    freq_norm = "ME" if str(freq).upper() in {"M", "ME"} else str(freq).upper()
    if freq_norm == "H":
        freq_norm = "h"
    elif freq_norm == "D":
        freq_norm = "D"
    elif freq_norm == "W":
        freq_norm = "W"

    # Effective AQI column add krein agar PM2.5 ya US AQI mojood ho
    eff_vals: list[float] = []
    u_col = pd.to_numeric(work["us_aqi"], errors="coerce") if "us_aqi" in work.columns else pd.Series(np.nan, index=work.index)
    p_col = pd.to_numeric(work["pm2_5"], errors="coerce") if "pm2_5" in work.columns else pd.Series(np.nan, index=work.index)
    for u_v, p_v in zip(u_col.tolist(), p_col.tolist()):
        eff, _ = compute_effective_aqi(u_v, p_v)
        eff_vals.append(eff if eff is not None else np.nan)
    work["aqi_effective"] = eff_vals

    candidate_cols = [
        "aqi_effective", "pm2_5", "pm10", "dust",
        "temperature", "humidity", "wind_speed", "precipitation",
    ]
    agg_dict: dict[str, list[str]] = {}
    for c in candidate_cols:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
            if work[c].notna().any():
                agg_dict[c] = ["mean", "min", "max"]

    if not agg_dict:
        return pd.DataFrame()

    grouped = work.set_index("_ts_pkt").resample(freq_norm).agg(agg_dict)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    grouped = grouped.dropna(how="all").reset_index()

    period_dt = pd.to_datetime(grouped["_ts_pkt"], errors="coerce")
    period_fmt = "%Y-%m-%d %I:%M %p PKT" if freq_norm == "h" else "%Y-%m-%d PKT"
    grouped.insert(0, "Period (PKT)", period_dt.dt.strftime(period_fmt))
    grouped = grouped.drop(columns=["_ts_pkt"])

    col_labels: dict[str, tuple[str, str]] = {
        "aqi_effective": ("US-EPA AQI", ""),
        "pm2_5": ("PM2.5", " (µg/m³)"),
        "pm10": ("PM10", " (µg/m³)"),
        "dust": ("Dust", " (µg/m³)"),
        "temperature": ("Temp", " (°C)"),
        "humidity": ("Humidity", " (%)"),
        "wind_speed": ("Wind", " (km/h)"),
        "precipitation": ("Precip", " (mm)"),
    }
    stat_labels = {"mean": "Mean", "min": "Min", "max": "Max"}
    rename_map: dict[str, str] = {}
    for raw_c in list(grouped.columns):
        if raw_c == "Period (PKT)":
            continue
        grouped[raw_c] = pd.to_numeric(grouped[raw_c], errors="coerce").round(1)
        for base_k, (pretty_name, unit_sfx) in col_labels.items():
            for st_k, st_lbl in stat_labels.items():
                if raw_c == f"{base_k}_{st_k}":
                    rename_map[raw_c] = f"{st_lbl} {pretty_name}{unit_sfx}"
    grouped = grouped.rename(columns=rename_map)
    return grouped


def compare_cities_analytics(df_or_rows: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    """City-wise comparison table with clean headers, 1-decimal rounding, no duplicate categories, and AQI basis."""
    if isinstance(df_or_rows, list):
        raw_df = pd.DataFrame(df_or_rows)
    else:
        raw_df = df_or_rows.copy() if isinstance(df_or_rows, pd.DataFrame) else pd.DataFrame()

    if raw_df.empty:
        return pd.DataFrame()

    # Snapshot DataFrame already shaped by city
    if "City" in raw_df.columns and "US AQI" in raw_df.columns and "city" not in raw_df.columns:
        out = raw_df.copy()
        out["AQI Category"] = [
            classify_aqi(r.get("US AQI"), r.get("PM2.5 (µg/m³)"))["category"]
            for _, r in out.iterrows()
        ]
        if "Category" in out.columns:
            out = out.drop(columns=["Category"])

        basis_vals: list[str] = []
        for _, r in out.iterrows():
            src_txt = str(r.get("Data Source") or "")
            if "Sensor.Community" in src_txt or "WAQI" in src_txt:
                basis_vals.append("Physical Ground Station (Verified)")
            elif "Logged" in src_txt:
                basis_vals.append("Logged Observation + Model")
            else:
                basis_vals.append("Forecast / Model Estimate (PM2.5 US-EPA)")
        out["AQI Basis"] = basis_vals

        for num_c in ("US AQI", "PM2.5 (µg/m³)", "PM10 (µg/m³)", "Temp (°C)", "Wind (km/h)", "Model US AQI"):
            if num_c in out.columns:
                out[num_c] = pd.to_numeric(out[num_c], errors="coerce").round(1)

        ordered_cols = [
            c for c in [
                "City", "Province", "US AQI", "AQI Category",
                "PM2.5 (µg/m³)", "PM10 (µg/m³)", "Temp (°C)", "Wind (km/h)",
                "AQI Basis", "Data Source", "Updated (PKT)",
            ]
            if c in out.columns
        ]
        return out[ordered_cols].reset_index(drop=True)

    city_col = "city" if "city" in raw_df.columns else ("city_name" if "city_name" in raw_df.columns else None)
    if city_col is None:
        return pd.DataFrame()

    pm25_col = "pm2_5" if "pm2_5" in raw_df.columns else ("pm25" if "pm25" in raw_df.columns else None)
    pm10_col = "pm10" if "pm10" in raw_df.columns else None
    aqi_col = "us_aqi" if "us_aqi" in raw_df.columns else ("aqi" if "aqi" in raw_df.columns else None)
    temp_col = "temperature" if "temperature" in raw_df.columns else None
    hum_col = "humidity" if "humidity" in raw_df.columns else None
    wind_col = "wind_speed" if "wind_speed" in raw_df.columns else None
    src_col = "data_origin" if "data_origin" in raw_df.columns else ("data_source" if "data_source" in raw_df.columns else None)

    rows: list[dict[str, Any]] = []
    for cname, grp in raw_df.groupby(city_col):
        p25 = pd.to_numeric(grp[pm25_col], errors="coerce").dropna() if pm25_col else pd.Series(dtype=float)
        p10 = pd.to_numeric(grp[pm10_col], errors="coerce").dropna() if pm10_col else pd.Series(dtype=float)
        u_s = pd.to_numeric(grp[aqi_col], errors="coerce") if aqi_col else pd.Series(np.nan, index=grp.index)
        p_s = pd.to_numeric(grp[pm25_col], errors="coerce") if pm25_col else pd.Series(np.nan, index=grp.index)

        eff_list: list[float] = []
        for u_v, p_v in zip(u_s.tolist(), p_s.tolist()):
            eff, _ = compute_effective_aqi(u_v, p_v)
            if eff is not None:
                eff_list.append(float(eff))

        t_s = pd.to_numeric(grp[temp_col], errors="coerce").dropna() if temp_col else pd.Series(dtype=float)
        h_s = pd.to_numeric(grp[hum_col], errors="coerce").dropna() if hum_col else pd.Series(dtype=float)
        w_s = pd.to_numeric(grp[wind_col], errors="coerce").dropna() if wind_col else pd.Series(dtype=float)

        avg_aqi = round(float(np.mean(eff_list)), 1) if eff_list else None
        max_aqi = round(float(np.max(eff_list)), 1) if eff_list else None
        cls = classify_aqi(avg_aqi, float(p25.mean()) if not p25.empty else None)
        origin_val = str(grp[src_col].dropna().iloc[-1]) if (src_col and grp[src_col].notna().any()) else "Model / Station Record"

        rows.append({
            "City": str(cname),
            "Observations": int(len(grp)),
            "Avg AQI": avg_aqi,
            "Max AQI": max_aqi,
            "AQI Category": cls["category"],
            "Avg PM2.5 (µg/m³)": round(float(p25.mean()), 1) if not p25.empty else None,
            "Avg PM10 (µg/m³)": round(float(p10.mean()), 1) if not p10.empty else None,
            "Avg Temp (°C)": round(float(t_s.mean()), 1) if not t_s.empty else None,
            "Avg Humidity (%)": round(float(h_s.mean()), 1) if not h_s.empty else None,
            "Avg Wind (km/h)": round(float(w_s.mean()), 1) if not w_s.empty else None,
            "Data Source": origin_val,
        })

    out_df = pd.DataFrame(rows)
    if not out_df.empty and "Avg AQI" in out_df.columns:
        out_df = out_df.sort_values("Avg AQI", ascending=False, na_position="last").reset_index(drop=True)
    return out_df


def build_city_rankings(
    snap_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Builds Top-N Most Polluted and Cleanest city ranking tables strictly from valid available AQI rows
    (never fabricating readings or treating missing values as zero).
    Returns: (most_polluted_df, cleanest_df, summary_dict)
    """
    empty_cols = ["Rank", "City", "Province", "US AQI", "AQI Category", "Color", "PM2.5 (µg/m³)", "Data Source", "Updated (PKT)"]
    empty_df = pd.DataFrame(columns=empty_cols)
    empty_meta = {
        "total_ranked": 0,
        "highest_city": "N/A",
        "highest_aqi": None,
        "highest_color": "#64748B",
        "lowest_city": "N/A",
        "lowest_aqi": None,
        "lowest_color": "#64748B",
        "updated_pkt": "N/A",
        "data_basis": "No valid city AQI observations available",
    }
    if snap_df is None or snap_df.empty or "City" not in snap_df.columns or "US AQI" not in snap_df.columns:
        return empty_df, empty_df, empty_meta

    work = snap_df.copy()
    work["_aqi_num"] = pd.to_numeric(work["US AQI"], errors="coerce")
    work = work[np.isfinite(work["_aqi_num"])].copy()
    if work.empty:
        return empty_df, empty_df, empty_meta

    n_lim = max(1, int(top_n))
    records: list[dict[str, Any]] = []
    for _, r in work.iterrows():
        aqi_v = round(float(r["_aqi_num"]), 1)
        pm25_v = _clean_num(r.get("PM2.5 (µg/m³)"))
        cls = classify_aqi(aqi_v, pm25_v)
        src_txt = str(r.get("Data Source") or "Open-Meteo Model Estimate")
        records.append({
            "City": str(r.get("City")),
            "Province": str(r.get("Province") or "Pakistan"),
            "US AQI": int(round(aqi_v)),
            "_sort_aqi": aqi_v,
            "AQI Category": cls["category"],
            "Color": cls["status_color"],
            "PM2.5 (µg/m³)": round(pm25_v, 1) if pm25_v is not None else None,
            "Data Source": src_txt,
            "Updated (PKT)": str(r.get("Updated (PKT)") or "N/A"),
        })

    base_df = pd.DataFrame(records)
    polluted_df = base_df.sort_values(by=["_sort_aqi", "City"], ascending=[False, True]).head(n_lim).reset_index(drop=True)
    polluted_df.insert(0, "Rank", [f"#{i + 1}" for i in range(len(polluted_df))])

    cleanest_df = base_df.sort_values(by=["_sort_aqi", "City"], ascending=[True, True]).head(n_lim).reset_index(drop=True)
    cleanest_df.insert(0, "Rank", [f"#{i + 1}" for i in range(len(cleanest_df))])

    hi = polluted_df.iloc[0]
    lo = cleanest_df.iloc[0]
    upd_vals = [v for v in base_df["Updated (PKT)"].dropna().astype(str).tolist() if v and v != "N/A"]
    src_vals = base_df["Data Source"].dropna().astype(str).unique().tolist()
    basis_lbl = (
        "Mixed Ground Sensor + Open-Meteo Model (PM2.5 US-EPA)"
        if any("Sensor" in s or "WAQI" in s for s in src_vals)
        else "Open-Meteo CAMS Atmospheric Estimate (PM2.5 US-EPA)"
    )

    meta = {
        "total_ranked": int(len(base_df)),
        "highest_city": str(hi["City"]),
        "highest_aqi": int(hi["US AQI"]),
        "highest_color": str(hi["Color"]),
        "highest_category": str(hi["AQI Category"]),
        "lowest_city": str(lo["City"]),
        "lowest_aqi": int(lo["US AQI"]),
        "lowest_color": str(lo["Color"]),
        "lowest_category": str(lo["AQI Category"]),
        "updated_pkt": upd_vals[0] if upd_vals else "N/A",
        "data_basis": basis_lbl,
    }
    return polluted_df.drop(columns=["_sort_aqi"]), cleanest_df.drop(columns=["_sort_aqi"]), meta


def _pearson_pair(x_s: pd.Series, y_s: pd.Series) -> dict[str, Any]:
    paired = pd.DataFrame({"x": pd.to_numeric(x_s, errors="coerce"), "y": pd.to_numeric(y_s, errors="coerce")}).dropna()
    paired = paired[np.isfinite(paired["x"]) & np.isfinite(paired["y"])]
    n = int(len(paired))
    if n < 3:
        return {
            "n": n,
            "r": None,
            "strength": "Insufficient Data (n < 3)",
            "note": "At least 3 valid paired observations are required to compute correlation. Correlation does not imply causation.",
        }
    if float(paired["x"].std()) == 0.0 or float(paired["y"].std()) == 0.0:
        return {
            "n": n,
            "r": None,
            "strength": "Zero Variance",
            "note": "One variable has zero variation; correlation is undefined. Correlation does not imply causation.",
        }
    r_val = round(float(paired["x"].corr(paired["y"], method="pearson")), 3)
    abs_r = abs(r_val)
    if abs_r >= 0.7:
        strength = "Strong"
    elif abs_r >= 0.4:
        strength = "Moderate"
    elif abs_r >= 0.2:
        strength = "Weak"
    else:
        strength = "Very Weak / Negligible"

    direction = "positive" if r_val > 0.05 else ("negative" if r_val < -0.05 else "near-zero")
    return {
        "n": n,
        "r": r_val,
        "strength": f"{strength} ({direction})",
        "note": "Statistical correlation only; does not confirm causation or vertical atmospheric inversion.",
    }


def weather_pollution_correlations(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """
    Weather (wind speed, temperature, humidity) aur pollution (PM2.5, PM10, AQI) k darmiyan
    Pearson correlation nikalta hai — bina causation ya confirmed inversion claim kiye.
    """
    if df is None or df.empty:
        empty_res = _pearson_pair(pd.Series(dtype=float), pd.Series(dtype=float))
        return {
            "wind_vs_pm25": dict(empty_res),
            "wind_vs_aqi": dict(empty_res),
            "temp_vs_pm25": dict(empty_res),
            "temp_vs_aqi": dict(empty_res),
            "humidity_vs_pm25": dict(empty_res),
        }

    pm25_s = df["pm2_5"] if "pm2_5" in df.columns else pd.Series(dtype=float)
    if "us_aqi" in df.columns:
        aqi_s = df["us_aqi"]
    elif not pm25_s.empty:
        aqi_s = pd.Series([pm25_to_us_aqi(v) for v in pm25_s.tolist()], index=df.index, dtype="float64")
    else:
        aqi_s = pd.Series(dtype=float)
    wind_s = df["wind_speed"] if "wind_speed" in df.columns else pd.Series(dtype=float)
    temp_s = df["temperature"] if "temperature" in df.columns else pd.Series(dtype=float)
    hum_s = df["humidity"] if "humidity" in df.columns else pd.Series(dtype=float)

    return {
        "wind_vs_pm25": _pearson_pair(wind_s, pm25_s),
        "wind_vs_aqi": _pearson_pair(wind_s, aqi_s),
        "temp_vs_pm25": _pearson_pair(temp_s, pm25_s),
        "temp_vs_aqi": _pearson_pair(temp_s, aqi_s),
        "humidity_vs_pm25": _pearson_pair(hum_s, pm25_s),
    }


def outdoor_activity_advisory(
    aqi: Any,
    pm25: Any = None,
    wind_kmh: Any = None,
    temp_c: Any = None,
) -> dict[str, Any]:
    """
    Actual AQI/PM2.5 values k mutabiq outdoor activities (Walking, Running, Cycling,
    Sports, Outdoor work, School activities) ki advisory deta hai.
    Kabhi 100% safe hours ki guarantee nahi deta.
    """
    cls = classify_aqi(aqi, pm25)
    eff_aqi = cls["aqi"]
    p25 = _clean_num(pm25)
    w_val = _clean_num(wind_kmh)
    t_val = _clean_num(temp_c)

    if eff_aqi is None and p25 is None:
        activities = {
            act: ("Status Unavailable", "Current AQI/PM2.5 data is unavailable; exercise general caution.")
            for act in ["Walking", "Running", "Cycling", "Sports", "Outdoor work", "School activities"]
        }
        return {
            "risk_level": "Unavailable",
            "status_color": "#64748B",
            "summary": "Live pollution data is unavailable; outdoor safety cannot be guaranteed.",
            "activities": activities,
            "disclaimer": "No outdoor hour can be guaranteed 100% safe as conditions can change rapidly.",
        }

    score_aqi = eff_aqi if eff_aqi is not None else (pm25_to_us_aqi(p25) or 0.0)

    if score_aqi <= 50:
        risk_level = "Low"
        activities = {
            "Walking": ("Favorable", "Air quality is good; suitable for normal walking."),
            "Running": ("Favorable", "Suitable conditions for running; stop if you feel shortness of breath."),
            "Cycling": ("Favorable", "Suitable for cycling; stay mindful of traffic and wind."),
            "Sports": ("Favorable", "Outdoor sports are generally suitable."),
            "Outdoor work": ("Favorable", "Outdoor work can proceed with standard precautions."),
            "School activities": ("Favorable", "Outdoor school activities are suitable; keep routine supervision."),
        }
    elif score_aqi <= 100:
        risk_level = "Moderate"
        activities = {
            "Walking": ("Generally Acceptable", "Suitable for most people; sensitive individuals should keep walks brief."),
            "Running": ("Use Caution", "Reduce distance or intensity; sensitive individuals should consider indoor options."),
            "Cycling": ("Use Caution", "Avoid heavy-traffic roads; people with asthma should take extra care."),
            "Sports": ("Use Caution", "Reduce heavy exertion and take frequent rest breaks."),
            "Outdoor work": ("Standard Precautions", "Stay hydrated and monitor sensitive workers."),
            "School activities": ("Monitor Students", "Pay closer attention to students with asthma or allergies."),
        }
    elif score_aqi <= 150:
        risk_level = "Elevated (Sensitive Groups)"
        activities = {
            "Walking": ("Limit for Sensitive", "Sensitive groups should shorten walks; general public should use caution."),
            "Running": ("Reduce Intensity", "Shorten runs and lower pace, or move workouts indoors."),
            "Cycling": ("Reduce / Avoid Heavy Routes", "Avoid congested corridors and reduce cycling duration."),
            "Sports": ("Shorten Sessions", "Reduce duration and intensity of outdoor sports."),
            "Outdoor work": ("Breaks & Mask Guidance", "Schedule frequent breaks and wear an appropriate mask if needed."),
            "School activities": ("Modify Outdoor Play", "Shorten vigorous outdoor drills; keep sensitive students indoors."),
        }
    elif score_aqi <= 200:
        risk_level = "High"
        activities = {
            "Walking": ("Limit Outdoor Time", "Keep essential outdoor walks brief."),
            "Running": ("Avoid Outdoor Running", "Avoid running outdoors; prefer indoor exercise."),
            "Cycling": ("Avoid Outdoor Cycling", "Postpone or move cycling indoors."),
            "Sports": ("Move Indoors", "Shift matches and training sessions indoors."),
            "Outdoor work": ("Protective Measures", "Limit exposure, rotate crews, and use respiratory protection."),
            "School activities": ("Indoor Activities Recommended", "Move recess and PE classes indoors."),
        }
    else:
        risk_level = "Severe / Hazardous"
        activities = {
            "Walking": ("Avoid Unnecessary Walks", "Avoid going outdoors unless essential."),
            "Running": ("Do Not Run Outdoors", "Outdoor running is strongly discouraged."),
            "Cycling": ("Do Not Cycle Outdoors", "Avoid outdoor cycling."),
            "Sports": ("Cancel Outdoor Sports", "Cancel or move all outdoor sports indoors."),
            "Outdoor work": ("Strict Risk Controls", "Minimize exposure, enforce breaks, and use certified PPE/respirators."),
            "School activities": ("Keep Indoors", "Keep all school activities indoors and follow official health advisories."),
        }

    notes: list[str] = []
    if w_val is not None and w_val < 5.0 and score_aqi > 100:
        notes.append(f"Low wind speed ({w_val:.1f} km/h) can reduce pollutant dispersion.")
    if t_val is not None and t_val >= 38.0:
        notes.append(f"High temperature ({t_val:.1f} °C) detected; take heat-stress precautions as well.")

    summary = f"Current pollution risk: {risk_level} ({cls['category']}, AQI {eff_aqi if eff_aqi is not None else 'N/A'})."
    if notes:
        summary = summary + " " + " ".join(notes)

    return {
        "risk_level": risk_level,
        "status_color": cls["status_color"],
        "summary": summary,
        "activities": activities,
        "disclaimer": "This advisory is based solely on available pollutant readings; no hour can be guaranteed 100% safe.",
    }


def _safety_weather_flags(
    temp_v: float | None,
    wind_v: float | None,
    precip_v: float | None,
    vis_v: float | None,
    uv_v: float | None,
    w_code: int | None,
) -> tuple[list[str], list[str]]:
    """Extracts severe and moderate weather hazard flags strictly from real non-missing metrics."""
    severe: list[str] = []
    moderate: list[str] = []

    if w_code in {95, 96, 99}:
        severe.append("thunderstorm activity")
    if (precip_v is not None and precip_v >= 10.0) or w_code in {65, 67, 75, 82, 86}:
        p_txt = f" ({precip_v:.1f} mm)" if precip_v is not None else ""
        severe.append(f"heavy rain or wet storm{p_txt}")
    elif (precip_v is not None and precip_v > 0.0) or w_code in {51, 53, 55, 56, 57, 61, 63, 66, 71, 73, 77, 80, 81, 85}:
        p_txt = f" ({precip_v:.1f} mm)" if precip_v is not None else ""
        moderate.append(f"rain or wet conditions{p_txt}")

    if wind_v is not None and wind_v >= 40.0:
        severe.append(f"strong winds ({wind_v:.1f} km/h)")
    elif wind_v is not None and wind_v >= 25.0:
        moderate.append(f"gusty wind ({wind_v:.1f} km/h)")

    if vis_v is not None and vis_v <= 500.0:
        severe.append(f"very low visibility ({int(round(vis_v))} m)")
    elif (vis_v is not None and vis_v <= 2000.0) or w_code in {45, 48}:
        v_txt = f" ({int(round(vis_v))} m)" if vis_v is not None else ""
        moderate.append(f"fog or reduced visibility{v_txt}")

    if temp_v is not None:
        if temp_v >= 42.0:
            severe.append(f"extreme heat ({temp_v:.1f} °C)")
        elif temp_v >= 35.0:
            moderate.append(f"hot temperature ({temp_v:.1f} °C)")
        elif temp_v <= 2.0:
            severe.append(f"freezing cold ({temp_v:.1f} °C)")
        elif temp_v <= 10.0:
            moderate.append(f"cold temperature ({temp_v:.1f} °C)")

    if uv_v is not None and uv_v >= 6.0:
        moderate.append(f"high UV exposure (UV {uv_v:.1f})")

    return severe, moderate


def _consistent_weather_desc(weather_desc: str, precip_v: float | None, w_code: int | None) -> str:
    """Ensures weather summary text never says Sunny/Clear when live precipitation/storm codes indicate rain or snow."""
    desc = (weather_desc or "").strip()
    low = desc.lower()
    if w_code in {95, 96, 99} and "thunder" not in low and "storm" not in low:
        return "⛈️ Thunderstorm"
    if precip_v is not None and precip_v > 0.0:
        if w_code in {71, 73, 75, 77, 85, 86} or "snow" in low:
            return desc if "snow" in low else "🌨️ Light Snow"
        if not any(k in low for k in ("rain", "drizzle", "shower", "storm", "thunder", "snow", "sleet")):
            if precip_v >= 10.0:
                return "🌧️ Heavy Rain"
            if precip_v >= 2.0:
                return "🌧️ Rain"
            return "🌦️ Light Rain"
    return desc


def city_outdoor_safety_assessment(
    city: str,
    aqi: Any = None,
    pm25: Any = None,
    pm10: Any = None,
    temp_c: Any = None,
    wind_kmh: Any = None,
    precip_mm: Any = None,
    visibility_m: Any = None,
    uv_index: Any = None,
    weather_code: Any = None,
    humidity_pct: Any = None,
    weather_desc: str = "",
) -> dict[str, Any]:
    """
    Combines actual current Weather and Air Quality / Smog measurements for a city into 5 proportional
    safety tiers, consistent weather summaries, and actionable precautions without fabricating missing values.
    """
    cls = classify_aqi(aqi, pm25)
    eff_aqi = cls["aqi"]
    pm25_v = _clean_num(pm25)
    pm10_v = _clean_num(pm10)
    temp_v = _clean_num(temp_c)
    wind_v = _clean_num(wind_kmh)
    precip_v = _clean_num(precip_mm)
    vis_v = _clean_num(visibility_m)
    uv_v = _clean_num(uv_index)
    hum_v = _clean_num(humidity_pct)
    wc_num = _clean_num(weather_code)
    w_code = int(round(wc_num)) if wc_num is not None else None

    consistent_wx = _consistent_weather_desc(weather_desc, precip_v, w_code)
    severe_wx, mod_wx = _safety_weather_flags(temp_v, wind_v, precip_v, vis_v, uv_v, w_code)

    has_air = eff_aqi is not None or pm25_v is not None or pm10_v is not None
    has_wx = any(v is not None for v in (temp_v, wind_v, precip_v, vis_v, uv_v, hum_v)) or bool(consistent_wx)

    if not has_air and not has_wx:
        return {
            "city": city,
            "verdict": "Check Local Conditions (Data Unavailable)",
            "verdict_icon": "ℹ️",
            "verdict_color": "#64748B",
            "verdict_bg": "#F8FAFC",
            "why_verdict": f"Current live air-quality and weather measurements for {city} are unavailable.",
            "precautions": [
                ("Outdoor Movement", "Verify local visibility and outdoor haze before extended activity."),
                ("Mask & Respiratory", "Keep an N95/KN95 mask handy if visible smoke or traffic dust is present."),
                ("Weather, Gear & Visibility", "Check local temperature and rain conditions prior to stepping out."),
                ("Children, Elderly & Sensitive", "Children, older adults, and people with asthma should stay cautious."),
            ],
            "metrics_snapshot": {
                "aqi": "N/A", "category": "Data Unavailable", "pm25": "N/A", "pm10": "N/A",
                "temp": "N/A", "wind": "N/A", "precip": "N/A", "visibility": "N/A", "weather": consistent_wx or "N/A",
            },
            "disclaimer": "Informational guidance only based on available weather and air-quality readings; not medical advice.",
        }

    # Determine proportional 5-tier verdict from live US-EPA AQI/PM10 + weather severity
    aqi_num = float(eff_aqi) if eff_aqi is not None else None
    is_tier5_air = (aqi_num is not None and aqi_num >= 201.0) or (pm10_v is not None and pm10_v >= 355.0)
    is_tier4_air = (aqi_num is not None and 151.0 <= aqi_num <= 200.0) or (pm10_v is not None and 250.0 <= pm10_v < 355.0)
    is_tier3_air = (aqi_num is not None and 101.0 <= aqi_num <= 150.0) or (pm10_v is not None and 150.0 <= pm10_v < 250.0)
    is_tier2_air = (aqi_num is not None and 51.0 <= aqi_num <= 100.0) or (pm10_v is not None and 100.0 <= pm10_v < 150.0)

    if is_tier5_air or severe_wx:
        tier = 5
        verdict = "Avoid Non-Essential Outdoor Activity"
        verdict_icon = "🚫"
        verdict_color = "#7F1D1D"
        verdict_bg = "#FEE2E2"
    elif is_tier4_air:
        tier = 4
        verdict = "Limit Outdoor Activity — Unhealthy Air"
        verdict_icon = "🔴"
        verdict_color = "#DC2626"
        verdict_bg = "#FEF2F2"
    elif is_tier3_air:
        tier = 3
        verdict = "Go Out with Caution (Sensitive Groups Limit Exposure)"
        verdict_icon = "🟠"
        verdict_color = "#EA580C"
        verdict_bg = "#FFF7ED"
    elif is_tier2_air or mod_wx or aqi_num is None:
        tier = 2
        verdict = "Safe for Most — Mild Caution"
        verdict_icon = "🟡"
        verdict_color = "#CA8A04"
        verdict_bg = "#FEF9C3"
    else:
        tier = 1
        verdict = "Safe to Go Out"
        verdict_icon = "✅"
        verdict_color = "#12A861"
        verdict_bg = "#ECFDF5"

    # Plain-language "Why This Verdict?" citing real non-missing AQI, PM2.5, PM10, Temp, Wind, Rain
    reasons: list[str] = []
    if aqi_num is not None:
        p25_txt = f"PM2.5 {pm25_v:.1f} µg/m³" if pm25_v is not None else "PM2.5 N/A"
        p10_txt = f"PM10 {pm10_v:.1f} µg/m³" if pm10_v is not None else "PM10 N/A"
        if tier == 1:
            air_why = f"clean air ({cls['category']}, US-EPA AQI {int(round(aqi_num))}; {p25_txt}, {p10_txt})"
        elif tier == 2 and is_tier2_air:
            air_why = f"moderate particulate levels ({cls['category']}, US-EPA AQI {int(round(aqi_num))}; {p25_txt}, {p10_txt})"
        elif tier == 2:
            air_why = f"good air quality ({cls['category']}, US-EPA AQI {int(round(aqi_num))}; {p25_txt}, {p10_txt}) with mild weather advisory"
        elif tier == 3:
            air_why = f"elevated fine particles affecting sensitive groups ({cls['category']}, US-EPA AQI {int(round(aqi_num))}; {p25_txt}, {p10_txt})"
        elif tier == 4:
            air_why = f"unhealthy pollution levels ({cls['category']}, US-EPA AQI {int(round(aqi_num))}; {p25_txt}, {p10_txt})"
        else:
            air_why = f"severe/hazardous air pollution ({cls['category']}, US-EPA AQI {int(round(aqi_num))}; {p25_txt}, {p10_txt})"
        reasons.append(f"{city} currently shows {air_why}")
    else:
        reasons.append(f"Live US-EPA AQI / PM2.5 reading for {city} is currently unavailable")

    wx_parts: list[str] = []
    if consistent_wx:
        wx_parts.append(consistent_wx)
    if temp_v is not None:
        wx_parts.append(f"temp {temp_v:.1f} °C")
    if wind_v is not None:
        wx_parts.append(f"wind {wind_v:.1f} km/h")
    if precip_v is not None and precip_v > 0.0:
        wx_parts.append(f"rain {precip_v:.1f} mm")
    if vis_v is not None and vis_v <= 3000.0:
        wx_parts.append(f"visibility {int(round(vis_v))} m")

    if severe_wx or mod_wx:
        hazards = ", ".join(severe_wx + mod_wx)
        wx_ctx = f" ({'; '.join(wx_parts)})" if wx_parts else ""
        reasons.append(f"weather conditions show {hazards}{wx_ctx}")
    elif wx_parts:
        reasons.append(f"weather conditions are mild/steady ({', '.join(wx_parts)})")
    else:
        reasons.append("live weather measurements are partial or unavailable")

    why_verdict = "; ".join(reasons) + "."

    # Proportional, dynamic precautions
    # 1. General outdoor movement
    if tier == 5:
        move_tip = f"Stay indoors in {city} for non-essential plans, use indoor air purification if available, and keep doors/windows closed."
    elif tier == 4:
        move_tip = f"Everyone in {city} should reduce prolonged outdoor exertion, keep windows closed, and move vigorous workouts indoors."
    elif tier == 3:
        move_tip = f"General public in {city} can go out with normal caution; shorten intense roadside exercise and avoid congested traffic."
    elif tier == 2:
        move_tip = f"Safe for most people in {city} to go outside for daily activities; monitor comfort during prolonged outdoor exertion."
    else:
        move_tip = f"Normal outdoor activity, walking, and exercise in {city} are safe."

    # 2. Mask & respiratory guidance
    if tier >= 4:
        mask_tip = "Wear a well-fitting N95/KN95 mask whenever stepping outdoors; keep indoor air filtered if possible."
    elif tier == 3:
        mask_tip = "Sensitive individuals and commuters near heavy traffic or smoke should wear a well-fitting N95/KN95 mask."
    elif is_tier2_air:
        mask_tip = "Most people do not need a mask; unusually sensitive individuals can keep a mask handy near dusty or busy roads."
    elif aqi_num is not None:
        mask_tip = "Air quality is Good; no pollution mask is needed outdoors."
    else:
        mask_tip = "Air-quality telemetry is missing; carry a mask if local haze or traffic smoke is visible."

    # 3. Weather, gear & visibility guidance (proportional & consistent with live readings)
    wx_tips: list[str] = []
    if w_code in {95, 96, 99} or (precip_v is not None and precip_v > 0.0) or any("rain" in x for x in severe_wx + mod_wx):
        wx_tips.append("Carry an umbrella or waterproof layer, allow extra braking distance on wet roads, and shelter indoors if thunder occurs.")
    if (vis_v is not None and vis_v <= 2000.0) or w_code in {45, 48}:
        wx_tips.append("Reduced visibility/fog detected: use low-beam/fog lights while driving and wear bright/reflective outer layers.")
    if temp_v is not None and temp_v >= 35.0:
        wx_tips.append("Warm/hot temperature: drink water frequently, wear light breathable clothing, and limit direct midday sun.")
    elif temp_v is not None and temp_v <= 10.0:
        wx_tips.append("Cool/cold conditions: wear warm layered clothing or a light-to-heavy jacket depending on wind.")
    elif temp_v is not None and 10.0 < temp_v <= 18.0:
        wx_tips.append("Mild-cool weather: a light jacket or sweater is comfortable for morning and evening hours.")
    if uv_v is not None and uv_v >= 6.0:
        wx_tips.append(f"High UV ({uv_v:.1f}): apply SPF 30+ sunscreen and wear sunglasses or a hat.")
    if wind_v is not None and wind_v >= 25.0:
        wx_tips.append("Gusty winds: watch for loose debris and wind-blown dust.")
    if not wx_tips:
        if temp_v is not None:
            wx_tips.append(f"Comfortable temperature ({temp_v:.1f} °C); stay hydrated and consider sun protection if outdoors at midday.")
        else:
            wx_tips.append("Dress for local conditions before stepping out.")

    # 4. Children, elderly & sensitive groups
    if tier == 5:
        sens_tip = "Children, elderly adults, pregnant individuals, and people with asthma or heart disease should avoid outdoor activity strictly."
    elif tier == 4:
        sens_tip = "Children, elderly adults, and people with asthma/heart conditions should avoid outdoor exertion and remain in cleaner indoor air."
    elif tier == 3:
        sens_tip = "Children, older adults, pregnant individuals, and asthma/heart patients should reduce prolonged or heavy outdoor exertion."
    elif tier == 2:
        sens_tip = "Unusually sensitive individuals (asthma/respiratory) should monitor symptoms during prolonged outdoor exertion."
    else:
        sens_tip = "Children and older adults can enjoy normal outdoor time; stop activity if unusual breathing discomfort occurs."

    return {
        "city": city,
        "verdict": verdict,
        "verdict_icon": verdict_icon,
        "verdict_color": verdict_color,
        "verdict_bg": verdict_bg,
        "why_verdict": why_verdict,
        "precautions": [
            ("Outdoor Movement", move_tip),
            ("Mask & Respiratory", mask_tip),
            ("Weather, Gear & Visibility", " ".join(wx_tips)),
            ("Children, Elderly & Sensitive", sens_tip),
        ],
        "metrics_snapshot": {
            "aqi": str(int(round(aqi_num))) if aqi_num is not None else "N/A",
            "category": cls["category"],
            "pm25": f"{pm25_v:.1f} µg/m³" if pm25_v is not None else "N/A",
            "pm10": f"{pm10_v:.1f} µg/m³" if pm10_v is not None else "N/A",
            "temp": f"{temp_v:.1f} °C" if temp_v is not None else "N/A",
            "wind": f"{wind_v:.1f} km/h" if wind_v is not None else "N/A",
            "precip": f"{precip_v:.1f} mm" if precip_v is not None else "N/A",
            "visibility": f"{int(round(vis_v))} m" if vis_v is not None else "N/A",
            "weather": consistent_wx or "N/A",
        },
        "disclaimer": "Informational guidance only based on available weather and air-quality readings; not medical advice.",
    }


def purifier_calculator(
    length_m: float,
    width_m: float,
    height_m: float,
    desired_ach: float,
    existing_cadr_m3h: float = 0.0,
    unit_price_pkr: float = 45.0,
    daily_hours: float = 12.0,
    days_per_month: int = 30,
    appliance_type: str = "HEPA Air Purifier",
    custom_power_watts: float | None = None,
) -> dict[str, Any]:
    """
    Calculates room area/volume, required CADR, effective ACH, appliance power (W & kW),
    daily/monthly energy consumption (kWh), monthly electricity units, and monthly bill.
    """
    l_v = max(0.1, float(length_m))
    w_v = max(0.1, float(width_m))
    h_v = max(0.1, float(height_m))
    ach_v = max(0.5, float(desired_ach))
    ex_cadr = max(0.0, float(existing_cadr_m3h))
    price_v = max(0.0, float(unit_price_pkr))
    hrs_v = min(24.0, max(0.5, float(daily_hours)))
    days_v = max(1, min(31, int(days_per_month)))

    area_m2 = round(l_v * w_v, 2)
    area_sqft = round(area_m2 * 10.7639, 1)
    volume_m3 = round(l_v * w_v * h_v, 2)
    required_cadr = round(volume_m3 * ach_v, 1)
    effective_ach = round(ex_cadr / volume_m3, 2) if volume_m3 > 0 else 0.0
    shortfall = round(max(0.0, required_cadr - ex_cadr), 1)

    active_cadr = ex_cadr if ex_cadr > 0.0 else required_cadr
    if custom_power_watts is not None and float(custom_power_watts) > 0.0:
        power_watts = round(float(custom_power_watts), 1)
    elif appliance_type == "Inverter AC + HEPA Purifier":
        ac_watts = max(700.0, volume_m3 * 16.5)
        pur_watts = max(18.0, active_cadr * 0.15)
        power_watts = round(ac_watts + pur_watts, 1)
    elif appliance_type == "Heavy-Duty Smog Purifier":
        power_watts = round(max(30.0, active_cadr * 0.22), 1)
    else:
        power_watts = round(max(18.0, active_cadr * 0.15), 1)

    power_kw = round(power_watts / 1000.0, 4)
    daily_kwh = round(power_kw * hrs_v, 2)
    monthly_kwh = round(daily_kwh * days_v, 2)
    monthly_units = monthly_kwh  # 1 Electricity Unit = 1 kWh
    daily_bill = round(daily_kwh * price_v, 2)
    monthly_bill = round(monthly_units * price_v, 2)

    if ex_cadr <= 0.0:
        suitability = f"Select an air purifier rated at least {required_cadr:.0f} m³/h CADR for this {volume_m3:.1f} m³ room."
    elif ex_cadr >= required_cadr:
        suitability = f"Suitable — existing CADR ({ex_cadr:.0f} m³/h) achieves ~{effective_ach:.1f} ACH (target {ach_v:.1f} ACH)."
    else:
        suitability = f"Undersized — shortfall of {shortfall:.0f} m³/h to reach {ach_v:.1f} ACH (currently ~{effective_ach:.1f} ACH)."

    return {
        "length_m": l_v,
        "width_m": w_v,
        "height_m": h_v,
        "area_m2": area_m2,
        "area_sqft": area_sqft,
        "desired_ach": ach_v,
        "existing_cadr_m3h": ex_cadr,
        "room_volume_m3": volume_m3,
        "required_cadr_m3h": required_cadr,
        "effective_ach": effective_ach,
        "shortfall_cadr_m3h": shortfall,
        "appliance_type": appliance_type,
        "power_watts": power_watts,
        "power_kw": power_kw,
        "daily_hours": hrs_v,
        "days_per_month": days_v,
        "unit_price_pkr": price_v,
        "daily_kwh": daily_kwh,
        "monthly_kwh": monthly_kwh,
        "monthly_units": monthly_units,
        "daily_bill_pkr": daily_bill,
        "monthly_bill_pkr": monthly_bill,
        "suitability": suitability,
    }


def build_summary_report_txt(
    city: str,
    smog_summary: dict[str, Any],
    weather_summary: dict[str, Any] | None = None,
    fetched_pkt: str = "",
) -> str:
    """Clean plain-text summary report banata hai (sirf real available values, koi fake data nahi)."""
    now_str = fetched_pkt or datetime.now(PKT_TZ).strftime("%Y-%m-%d %H:%M:%S PKT")
    lines = [
        "ENVIROCAST — ENVIRONMENTAL SUMMARY REPORT",
        "Tagline: Check the Air Before You Step Out",
        f"City: {city}",
        f"Generated / Fetched (PKT): {now_str}",
        f"AQI Methodology: {smog_summary.get('scale', AQI_METHODOLOGY_LABEL)}",
        "------------------------------------------------------------",
        "[AIR QUALITY / SMOG SUMMARY]",
        f"Observations: {smog_summary.get('observations', 0)}",
        f"Average AQI: {smog_summary.get('avg_aqi', 'N/A')}",
        f"Minimum AQI: {smog_summary.get('min_aqi', 'N/A')}",
        f"Maximum AQI: {smog_summary.get('max_aqi', 'N/A')}",
        f"Latest Category: {smog_summary.get('current_category', 'Data Unavailable')} ({smog_summary.get('current_smog_intensity', 'N/A')})",
        f"PM2.5 Avg / Min / Max (µg/m³): {smog_summary.get('pm25_avg', 'N/A')} / {smog_summary.get('pm25_min', 'N/A')} / {smog_summary.get('pm25_max', 'N/A')}",
        f"PM10 Avg / Min / Max (µg/m³): {smog_summary.get('pm10_avg', 'N/A')} / {smog_summary.get('pm10_min', 'N/A')} / {smog_summary.get('pm10_max', 'N/A')}",
        f"Historical Trend: {smog_summary.get('trend_label', 'Insufficient Data')}",
    ]
    if weather_summary:
        lines.extend([
            "------------------------------------------------------------",
            "[WEATHER SUMMARY]",
            f"Temperature Avg / Min / Max (°C): {weather_summary.get('temp_avg_c', 'N/A')} / {weather_summary.get('temp_min_c', 'N/A')} / {weather_summary.get('temp_max_c', 'N/A')}",
            f"Humidity Avg / Min / Max (%): {weather_summary.get('humidity_avg_pct', 'N/A')} / {weather_summary.get('humidity_min_pct', 'N/A')} / {weather_summary.get('humidity_max_pct', 'N/A')}",
            f"Wind Speed Avg / Min / Max (km/h): {weather_summary.get('wind_avg_kmh', 'N/A')} / {weather_summary.get('wind_min_kmh', 'N/A')} / {weather_summary.get('wind_max_kmh', 'N/A')}",
            f"Precipitation Total / Max (mm): {weather_summary.get('precip_total_mm', 'N/A')} / {weather_summary.get('precip_max_mm', 'N/A')}",
        ])
    lines.append("------------------------------------------------------------")
    lines.append("Note: Correlation does not imply causation. Missing values are shown as N/A, never zero.")
    return "\n".join(lines)


def _nocturnal_stagnation_summary(df: pd.DataFrame | None) -> str:
    """Compares cool/calm night surface PM2.5 against daytime/windy hours without claiming vertical inversion proof."""
    if df is None or df.empty:
        return "Insufficient observations to compare nocturnal calm-wind periods against daytime conditions."
    ts = _to_pkt_series(df)
    pm25 = pd.to_numeric(df["pm2_5"] if "pm2_5" in df.columns else df.get("pm25", pd.Series(dtype=float)), errors="coerce")
    wind = pd.to_numeric(df["wind_speed"] if "wind_speed" in df.columns else df.get("wind_speed_10m", pd.Series(dtype=float)), errors="coerce")
    work = pd.DataFrame({"ts": ts, "pm25": pm25, "wind": wind}).dropna(subset=["ts", "pm25"])
    if len(work) < 4:
        return "Insufficient paired PKT timestamp and PM2.5 records for nocturnal vs. daytime comparison."

    hrs = work["ts"].dt.hour
    night_mask = (hrs >= 20) | (hrs < 6)
    calm_night = work[night_mask & (work["wind"].isna() | (work["wind"] < 6.0))]
    day_breezy = work[(~night_mask) & (work["wind"].isna() | (work["wind"] >= 6.0))]
    if calm_night.empty or day_breezy.empty:
        night_all = work[night_mask]
        day_all = work[~night_mask]
        if night_all.empty or day_all.empty:
            return "Insufficient daytime and nighttime spread in current time window for stagnation comparison."
        return (
            f"Nighttime (8:00 PM–6:00 AM PKT) mean PM2.5 is {night_all['pm25'].mean():.1f} µg/m³ (n={len(night_all)}) "
            f"vs. daytime mean {day_all['pm25'].mean():.1f} µg/m³ (n={len(day_all)})."
        )
    return (
        f"Cool/calm nighttime hours (<6 km/h wind, 8:00 PM–6:00 AM PKT) averaged {calm_night['pm25'].mean():.1f} µg/m³ "
        f"(n={len(calm_night)}) vs. {day_breezy['pm25'].mean():.1f} µg/m³ during breezier daytime hours (n={len(day_breezy)})."
    )


def _audience_safety_rows(eff_aqi: float | None, pm25_val: float | None) -> list[tuple[str, str, str]]:
    """Builds tailored recommendations for all 6 required public/institutional groups based on current risk."""
    cls = classify_aqi(eff_aqi, pm25_val)
    score = cls["aqi"]
    if score is None:
        return [
            ("General Public", "Monitor Locally", "Live pollutant telemetry unavailable; avoid visible smoke plumes and verify current readings."),
            ("Children", "Standard Precaution", "Keep inhalers/medications accessible if outdoor haze is visible."),
            ("Elderly", "Standard Precaution", "Prefer well-ventilated indoor spaces if local haze appears."),
            ("Outdoor Workers", "Standard Precaution", "Keep masks on hand near heavy traffic or construction dust."),
            ("Schools", "Monitor Conditions", "Adjust strenuous outdoor athletics if local visibility drops."),
            ("Hospitals & Clinics", "Routine Readiness", "Maintain baseline respiratory triage readiness."),
        ]
    if score <= 50:
        return [
            ("General Public", "Low Risk", "Air quality is Good; normal outdoor exercise and commuting are suitable."),
            ("Children", "Low Risk", "Unrestricted outdoor play and sports are appropriate."),
            ("Elderly", "Low Risk", "Normal morning and evening walks are suitable."),
            ("Outdoor Workers", "Low Risk", "Standard site safety and hydration practices apply."),
            ("Schools", "Low Risk", "Outdoor recess, PT, and sports can proceed normally."),
            ("Hospitals & Clinics", "Baseline", "Maintain routine air hygiene and ventilation protocols."),
        ]
    if score <= 100:
        return [
            ("General Public", "Moderate", "Acceptable for most people; sensitive individuals should avoid roadside workouts."),
            ("Children", "Mild Caution", "Take rest breaks during vigorous outdoor play near busy roads."),
            ("Elderly", "Mild Caution", "Keep outdoor walks short during peak evening traffic hours."),
            ("Outdoor Workers", "Mild Caution", "Consider dust masks in high-traffic or industrial dust zones."),
            ("Schools", "Monitor", "Observe students with asthma during intense PE sessions."),
            ("Hospitals & Clinics", "Prepared", "Monitor outpatient asthma/allergy trends during stagnant evenings."),
        ]
    if score <= 150:
        return [
            ("General Public", "Elevated Risk", "Shorten vigorous outdoor exertion; keep windows closed during rush hours."),
            ("Children", "Sensitive Caution", "Shift extended sports indoors and limit exposure near congested roads."),
            ("Elderly", "Elevated Caution", "Avoid strenuous outdoor exertion; use filtered indoor air where possible."),
            ("Outdoor Workers", "Use Mask", "Wear well-fitting KN95/N95 masks and schedule regular indoor breaks."),
            ("Schools", "Modify Outdoor Play", "Shorten outdoor drills; move sensitive students to indoor rooms."),
            ("Hospitals & Clinics", "Elevated Alert", "Expect modest increases in pediatric/geriatric respiratory exacerbations."),
        ]
    if score <= 200:
        return [
            ("General Public", "Unhealthy", "Limit non-essential outdoor exposure; wear KN95/N95 outdoors and run indoor HEPA filtration."),
            ("Children", "Keep Indoors", "Cancel vigorous outdoor play; keep children in filtered indoor classrooms/rooms."),
            ("Elderly", "High Risk", "Stay indoors, avoid morning cold-smog hours, and monitor cardiac/respiratory symptoms."),
            ("Outdoor Workers", "Mandatory PPE", "Enforce N95/KN95 respirator use, rotate outdoor shifts, and minimize heavy labor."),
            ("Schools", "Move PE Indoors", "Cancel outdoor assemblies/sports and keep classroom doors/windows sealed."),
            ("Hospitals & Clinics", "High Readiness", "Increase nebulizer/bronchodilator stock and activate asthma acute-care pathways."),
        ]
    return [
        ("General Public", "Severe / Hazardous", "Avoid outdoor travel unless essential; wear certified N95/KN95 and run continuous HEPA filtration."),
        ("Children", "Stay Strictly Indoors", "Suspend all outdoor activity and seal indoor sleeping/study rooms."),
        ("Elderly", "Severe Risk", "Remain indoors continuously; seek prompt medical care for shortness of breath or chest discomfort."),
        ("Outdoor Workers", "Restrict Shifts", "Halt non-essential outdoor tasks or require tight-fitting respirators with frequent indoor relief."),
        ("Schools", "Suspend Outdoor Events", "Move all operations indoors or follow public emergency closure directives."),
        ("Hospitals & Clinics", "Emergency Surge Plan", "Activate respiratory triage surge capacity, ICU backup, and clean-air ward filtration."),
    ]


def build_summary_report_pdf(
    city: str,
    smog_summary: dict[str, Any],
    weather_summary: dict[str, Any] | None = None,
    fetched_pkt: str = "",
    province: str = "",
    source_label: str = "",
    df: pd.DataFrame | None = None,
    audit: Any = None,
    correlations: dict[str, dict[str, Any]] | None = None,
    chart_png_bytes: bytes | None = None,
) -> bytes:
    """
    Generates a branded, multi-section executive PDF report using ReportLab Platypus
    flowables (zero overlapping coordinates), embedded 220-DPI 3-panel trend chart,
    audit table, non-causal meteorological findings, and targeted health guidance.
    """
    txt = build_summary_report_txt(city, smog_summary, weather_summary, fetched_pkt)
    try:
        from html import escape as _esc
        from io import BytesIO as _BytesIO
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import (
            Image as RLImage,
            KeepTogether,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )

        pkt_now = fetched_pkt or datetime.now(PKT_TZ).strftime("%d %b %Y, %I:%M %p PKT")
        wx_s = weather_summary or {}
        pm25_lat = _clean_num(smog_summary.get("pm25_latest"))
        pm10_lat = _clean_num(smog_summary.get("pm10_latest"))
        aqi_lat = pm25_to_us_aqi(pm25_lat) if pm25_lat is not None else _clean_num(smog_summary.get("latest_aqi"))
        if aqi_lat is None:
            aqi_lat = _clean_num(smog_summary.get("avg_aqi"))
        cls = classify_aqi(aqi_lat, pm25_lat)

        if pm25_lat is not None and pm10_lat is not None:
            dom_pol = "PM2.5 (Fine Combustion/Smoke)" if (pm25_lat / 35.0) >= (pm10_lat / 150.0) else "PM10 (Coarse Dust)"
        elif pm25_lat is not None:
            dom_pol = "PM2.5 (Fine Combustion/Smoke)"
        elif pm10_lat is not None:
            dom_pol = "PM10 (Coarse Dust)"
        else:
            dom_pol = "Data Unavailable"

        src_txt = source_label.strip() if source_label else "Open-Meteo CAMS Model / Cached App Series"
        prov_txt = f"{city}, {province}" if province else city

        def _f(v: Any, sfx: str = "", dec: int = 1) -> str:
            c = _clean_num(v)
            if c is None:
                return "N/A"
            return f"{int(round(c))}{sfx}" if dec == 0 else f"{c:.{dec}f}{sfx}"

        buf = _BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            leftMargin=0.55 * inch,
            rightMargin=0.55 * inch,
            topMargin=0.50 * inch,
            bottomMargin=0.55 * inch,
            title=f"EnviroCast — {city} Environmental Report",
        )
        usable_w = letter[0] - 1.1 * inch  # 7.4 inches

        styles = getSampleStyleSheet()
        st_banner_title = ParagraphStyle(
            "ECBannerTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.white
        )
        st_banner_tag = ParagraphStyle(
            "ECBannerTag", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.5, leading=13, textColor=colors.HexColor("#BBF7D0")
        )
        st_banner_sub = ParagraphStyle(
            "ECBannerSub", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.5, textColor=colors.HexColor("#E0F2FE")
        )
        st_sec_hdr = ParagraphStyle(
            "ECSecHdr", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15,
            textColor=colors.HexColor("#0E5A7A"), spaceBefore=8, spaceAfter=4, keepWithNext=True,
        )
        st_body = ParagraphStyle(
            "ECBody", parent=styles["Normal"], fontName="Helvetica", fontSize=9, leading=13, textColor=colors.HexColor("#0F1E2E")
        )
        st_note = ParagraphStyle(
            "ECNote", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.2, leading=11.5, textColor=colors.HexColor("#475569")
        )
        st_lbl = ParagraphStyle(
            "ECMetaLbl", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8, leading=10.5, textColor=colors.HexColor("#0F8F6E")
        )
        st_val = ParagraphStyle(
            "ECMetaVal", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, leading=12, textColor=colors.HexColor("#0F1E2E")
        )
        st_th = ParagraphStyle(
            "ECTh", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white
        )
        st_td = ParagraphStyle(
            "ECTd", parent=styles["Normal"], fontName="Helvetica", fontSize=8.3, leading=11.5, textColor=colors.HexColor("#0F1E2E")
        )

        story: list[Any] = []

        # Branded Top Header Banner with EnviroCast Logo
        from visualizer import get_envirocast_logo_png_bytes

        logo_png = get_envirocast_logo_png_bytes(size=180, trim_padding=True)
        banner_text_flow = [
            Paragraph("EnviroCast", st_banner_title),
            Paragraph("Check the Air Before You Step Out", st_banner_tag),
            Paragraph(f"Executive Air-Quality &amp; Meteorological Assessment — {_esc(prov_txt)}", st_banner_sub),
        ]
        if logo_png:
            logo_cell = RLImage(_BytesIO(logo_png), width=0.62 * inch, height=0.62 * inch)
            banner_tbl = Table(
                [[logo_cell, banner_text_flow]],
                colWidths=[0.78 * inch, usable_w - 0.78 * inch],
            )
            banner_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (0, 0), colors.white),
                ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#0E5A7A")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("LEFTPADDING", (0, 0), (0, 0), 6),
                ("RIGHTPADDING", (0, 0), (0, 0), 6),
                ("LEFTPADDING", (1, 0), (1, 0), 14),
                ("RIGHTPADDING", (1, 0), (1, 0), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#0F8F6E")),
                ("LINEAFTER", (0, 0), (0, 0), 1.0, colors.HexColor("#12A861")),
            ]))
        else:
            banner_tbl = Table([[banner_text_flow]], colWidths=[usable_w])
            banner_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0E5A7A")),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#0F8F6E")),
            ]))
        story.append(banner_tbl)
        story.append(Spacer(1, 8))

        # 3-Column Metadata Summary Grid (zero overlap, wrapped Paragraphs)
        def _meta_cell(title_s: str, value_s: str) -> list[Any]:
            return [Paragraph(_esc(title_s), st_lbl), Spacer(1, 2), Paragraph(_esc(value_s), st_val)]

        wx_snap = (
            f"PM2.5: {_f(pm25_lat, ' µg/m³')} | PM10: {_f(pm10_lat, ' µg/m³')}\n"
            f"Temp: {_f(wx_s.get('temp_latest_c'), ' °C')} | RH: {_f(wx_s.get('humidity_latest_pct'), '%', 0)} | Wind: {_f(wx_s.get('wind_latest_kmh'), ' km/h')}"
        )
        meta_rows = [
            [
                _meta_cell("Selected City & Region", prov_txt),
                _meta_cell("Generated At (Asia/Karachi PKT)", pkt_now),
                _meta_cell("Data Source & Basis", src_txt),
            ],
            [
                _meta_cell("Dominant Pollutant", dom_pol),
                _meta_cell("Current US-EPA AQI & Category", f"{_f(aqi_lat, '', 0)} — {cls['category']} ({cls['smog_intensity']})"),
                _meta_cell("Latest Particulate & Weather Snapshot", wx_snap.replace("\n", " • ")),
            ],
        ]
        meta_tbl = Table(meta_rows, colWidths=[usable_w / 3.0] * 3)
        meta_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F2FAF8")),
            ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#A7DAD1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(meta_tbl)
        story.append(Spacer(1, 10))

        # Section 1: Pollution & Weather Trend Overview (High-DPI 3-Panel Chart)
        sec1_items: list[Any] = [
            Paragraph("1. Pollution &amp; Weather Trend Overview", st_sec_hdr),
            Paragraph(
                "Aligned multi-panel Asia/Karachi (PKT) time-series chart tracking fine PM2.5 against WHO (15 µg/m³) &amp; "
                "Pakistan NEQS (35 µg/m³) benchmarks, coarse PM10/dust, and surface meteorology.",
                st_body,
            ),
            Spacer(1, 4),
        ]
        png_bytes = chart_png_bytes
        if png_bytes is None and df is not None and not df.empty:
            from visualizer import matplotlib_pdf_trend_chart_png
            png_bytes = matplotlib_pdf_trend_chart_png(df, city=city)
        if png_bytes:
            ir = ImageReader(_BytesIO(png_bytes))
            iw, ih = ir.getSize()
            img_w = usable_w - 0.1 * inch
            img_h = img_w * (ih / iw) if iw > 0 else 4.9 * inch
            if img_h > 5.2 * inch:
                img_h = 5.2 * inch
                img_w = img_h * (iw / ih) if ih > 0 else usable_w
            sec1_items.append(RLImage(_BytesIO(png_bytes), width=img_w, height=img_h))
        else:
            sec1_items.append(Paragraph("Time-series chart unavailable: no timestamped observations supplied for this export.", st_note))
        story.append(KeepTogether(sec1_items))
        story.append(Spacer(1, 8))

        # Section 2: Data Quality & Audit Summary Table
        def _audit_attr(name: str, default: Any = "N/A") -> Any:
            if audit is None:
                return default
            if isinstance(audit, dict):
                return audit.get(name, default)
            return getattr(audit, name, default)

        obs_fallback = int(len(df)) if (df is not None and not df.empty) else smog_summary.get("observations", "N/A")
        raw_total = _audit_attr("total_rows", obs_fallback)
        clean_total = _audit_attr("accepted_rows", obs_fallback)
        rej_total = _audit_attr("rejected_rows", 0 if audit is not None else "N/A")
        dup_total = _audit_attr("duplicates_removed", 0 if audit is not None else "N/A")
        rep_total = _audit_attr("out_of_range_repaired", 0 if audit is not None else "N/A")
        stuck_total = _audit_attr("stuck_sensor_flagged", 0 if audit is not None else "N/A")
        iqr_total = _audit_attr("iqr_outliers_flagged", 0 if audit is not None else "N/A")
        origins_list = _audit_attr("data_origins_present", [])
        origins_str = ", ".join(str(x) for x in origins_list) if origins_list else src_txt

        audit_rows = [
            [Paragraph("Audit Metric", st_th), Paragraph("Value", st_th), Paragraph("Quality &amp; Integrity Note", st_th)],
            [Paragraph("Total Raw Rows", st_td), Paragraph(_esc(str(raw_total)), st_td), Paragraph("All input records inspected prior to validation", st_td)],
            [Paragraph("Clean Valid Rows", st_td), Paragraph(_esc(str(clean_total)), st_td), Paragraph("Records passing timestamp and range checks (PKT)", st_td)],
            [Paragraph("Rejected Rows", st_td), Paragraph(_esc(str(rej_total)), st_td), Paragraph("Unrecoverable timestamps or structurally invalid rows excluded", st_td)],
            [Paragraph("Duplicates Removed", st_td), Paragraph(_esc(str(dup_total)), st_td), Paragraph("Exact timestamp/station duplicate records deduplicated", st_td)],
            [Paragraph("Outliers / Gaps Handled", st_td), Paragraph(_esc(f"Repaired: {rep_total} | Stuck: {stuck_total} | IQR: {iqr_total}"), st_td), Paragraph("Flagged anomalies preserved transparently; missing gaps remain N/A", st_td)],
            [Paragraph("Verified Data Origins", st_td), Paragraph(_esc(origins_str), st_td), Paragraph("Station vs. API/model attribution retained per row", st_td)],
        ]
        audit_tbl = Table(audit_rows, colWidths=[1.8 * inch, 1.8 * inch, usable_w - 3.6 * inch], repeatRows=1)
        audit_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0E5A7A")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F2FAF8")]),
            ("GRID", (0, 0), (-1, -1), 0.55, colors.HexColor("#B5DFD7")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(KeepTogether([
            Paragraph("2. Data Quality &amp; Audit Summary", st_sec_hdr),
            audit_tbl,
            Spacer(1, 4),
            Paragraph(
                "Missing-Value Integrity Policy: Missing or unavailable measurements remain N/A and are never converted to zero or fabricated.",
                st_note,
            ),
        ]))
        story.append(Spacer(1, 8))

        # Section 3: Key Meteorological Findings (Non-Causal)
        corrs = correlations or (weather_pollution_correlations(df) if (df is not None and not df.empty) else {})

        def _corr_bullet(label: str, c_key: str) -> str:
            entry = corrs.get(c_key, {}) if isinstance(corrs, dict) else {}
            r_v = entry.get("r")
            n_v = entry.get("n", 0)
            st_v = entry.get("strength", "Insufficient Data")
            r_str = f"{float(r_v):.3f}" if _clean_num(r_v) is not None else "N/A"
            return f"&bull; <b>{_esc(label)}:</b> Pearson r = {_esc(r_str)} (n={_esc(str(n_v))}) — {_esc(str(st_v))}."

        stag_txt = _nocturnal_stagnation_summary(df)
        sec3_items = [
            Paragraph("3. Key Meteorological Findings (Non-Causal)", st_sec_hdr),
            Paragraph(_corr_bullet("Wind Speed vs. PM2.5", "wind_vs_pm25"), st_body),
            Paragraph(_corr_bullet("Air Temperature vs. PM2.5", "temp_vs_pm25"), st_body),
            Paragraph(_corr_bullet("Relative Humidity vs. PM2.5", "humidity_vs_pm25"), st_body),
            Paragraph(f"&bull; <b>Cool / Calm Night Stagnation Comparison:</b> {_esc(stag_txt)}", st_body),
            Spacer(1, 3),
            Paragraph(
                "Statistical Disclaimer: Pearson correlation measures linear co-variation only and does not prove causation. "
                "Surface calm-night stagnation patterns indicate surface dispersion constraints and are not direct vertical radiosonde inversion proof.",
                st_note,
            ),
        ]
        story.append(KeepTogether(sec3_items))
        story.append(Spacer(1, 8))

        # Section 4: Actionable Outdoor Health & Safety Recommendations
        health_rows = [[
            Paragraph("Target Group", st_th),
            Paragraph("Risk Tier", st_th),
            Paragraph("Actionable Health &amp; Safety Guidance", st_th),
        ]]
        for grp_name, tier_lbl, guide_txt in _audience_safety_rows(aqi_lat, pm25_lat):
            health_rows.append([
                Paragraph(f"<b>{_esc(grp_name)}</b>", st_td),
                Paragraph(_esc(tier_lbl), st_td),
                Paragraph(_esc(guide_txt), st_td),
            ])
        health_tbl = Table(health_rows, colWidths=[1.45 * inch, 1.35 * inch, usable_w - 2.8 * inch], repeatRows=1)
        health_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0E5A7A")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F2FAF8")]),
            ("GRID", (0, 0), (-1, -1), 0.55, colors.HexColor("#B5DFD7")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(KeepTogether([
            Paragraph(f"4. Actionable Outdoor Health &amp; Safety Recommendations (Current AQI: {_f(aqi_lat, '', 0)} — {cls['category']})", st_sec_hdr),
            health_tbl,
            Spacer(1, 8),
            Paragraph(
                "Informational Disclaimer: Atmospheric model forecasts and third-party API readings are provided solely for situational awareness "
                "and environmental planning; they do not constitute a medical diagnosis or official regulatory enforcement determination.",
                st_note,
            ),
        ]))

        doc.build(story)
        return buf.getvalue()
    except Exception:
        return txt.encode("utf-8")