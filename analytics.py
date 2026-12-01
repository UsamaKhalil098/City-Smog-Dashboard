"""
analytics.py
============
NumPy-based engineering calculations for the Smog Advisor:

* rolling moving averages and peak ratios
* wind-speed / temperature-inversion vs. smog correlation
* safest outdoor time windows
* "What-If" indoor air-purifier sizing (CADR / ACH / infiltration model)
* plain-text engineering report builder
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Reference limits (editable). Verify against the current official notification.
# --------------------------------------------------------------------------- #
WHO_24H_PM25 = 15.0     # WHO 2021 air-quality guideline, 24-h mean (ug/m3)
NEQS_24H_PM25 = 35.0    # Pakistan NEQS-based 24-h PM2.5 reference (ug/m3)
WHO_24H_PM10 = 45.0
NEQS_24H_PM10 = 150.0

# Colour bands for the status pills
GREEN_MAX = 35.0        # <= 35  : Safe
AMBER_MAX = 150.0       # 35-150 : Moderate / sensitive groups at risk
                        # > 150  : Hazardous smog

# Temperature-inversion proxy (surface data only):
INVERSION_TEMP_MAX_C = 15.0   # cold air at the surface
INVERSION_WIND_MAX_KMH = 8.0  # weak mixing
INVERSION_HOURS = (18, 9)     # evening to mid-morning (wraps midnight)

K_DEPOSITION = 0.2      # indoor PM2.5 deposition rate (1/h)
CADR_SAFETY_MARGIN = 1.2


# --------------------------------------------------------------------------- #
# Basic statistics
# --------------------------------------------------------------------------- #
def moving_average(values, window: int = 3) -> np.ndarray:
    """Trailing moving average (vectorised, NaN-aware, expanding at the start)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return v
    window = max(1, int(window))
    ok = np.isfinite(v)
    csum = np.concatenate(([0.0], np.cumsum(np.where(ok, v, 0.0))))
    ccnt = np.concatenate(([0.0], np.cumsum(ok.astype(float))))
    hi = np.arange(1, v.size + 1)
    lo = np.maximum(hi - window, 0)
    s, c = csum[hi] - csum[lo], ccnt[hi] - ccnt[lo]
    return np.divide(s, c, out=np.full(v.size, np.nan), where=c > 0)


def peak_ratio(values) -> float:
    """Peak-to-mean ratio (max / mean). 1.0 = flat; high values = sharp smog spikes."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0 or v.mean() == 0:
        return float("nan")
    return float(v.max() / v.mean())


def pm25_status(pm25: float) -> tuple[str, str]:
    """Return (label, tone) with tone in {'green','amber','red','grey'}."""
    if pm25 is None or not np.isfinite(pm25):
        return "No data", "grey"
    if pm25 <= WHO_24H_PM25:
        return "Safe - within WHO guideline", "green"
    if pm25 <= GREEN_MAX:
        return "Safe - within NEQS limit", "green"
    if pm25 <= AMBER_MAX:
        return "Moderate - sensitive groups at risk", "amber"
    return "Hazardous smog", "red"


def station_stats(df: pd.DataFrame, alarm_limit: float) -> pd.DataFrame:
    """Per-station summary table of PM2.5."""
    rows = []
    for stn, g in df.groupby("station_id", sort=True):
        v = g["pm2_5"].to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        rows.append({
            "station_id": stn,
            "rows": int(v.size),
            "mean": round(float(v.mean()), 1),
            "median": round(float(np.median(v)), 1),
            "p95": round(float(np.percentile(v, 95)), 1),
            "max": round(float(v.max()), 1),
            "peak_ratio": round(peak_ratio(v), 2),
            "% > WHO": round(100 * float((v > WHO_24H_PM25).mean()), 1),
            "% > NEQS": round(100 * float((v > NEQS_24H_PM25).mean()), 1),
            "% > alarm": round(100 * float((v > alarm_limit).mean()), 1),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Wind / temperature-inversion correlation
# --------------------------------------------------------------------------- #
def inversion_flag(df: pd.DataFrame) -> np.ndarray:
    """Boolean array: likely temperature-inversion hours (cold, calm, night/morning)."""
    hours = df["timestamp"].dt.hour.to_numpy()
    start, end = INVERSION_HOURS
    night = (hours >= start) | (hours <= end)
    temp = df["temperature"].to_numpy(float)
    wind = df["wind_speed"].to_numpy(float)
    return night & (temp <= INVERSION_TEMP_MAX_C) & (wind <= INVERSION_WIND_MAX_KMH)


def smog_correlation(df: pd.DataFrame) -> dict:
    """Link PM2.5 with wind speed, temperature and inversion-like conditions."""
    out = {"n": 0, "corr_wind": np.nan, "corr_temp": np.nan, "inversion_hours": 0,
           "mean_inversion": np.nan, "mean_other": np.nan, "uplift_ratio": np.nan,
           "mean_low_wind": np.nan, "mean_high_wind": np.nan, "notes": []}
    need = ["pm2_5", "wind_speed", "temperature", "timestamp"]
    if df is None or any(c not in df.columns for c in need):
        out["notes"].append("Wind/temperature columns missing - correlation skipped.")
        return out
    d = df.dropna(subset=need)
    out["n"] = int(len(d))
    if len(d) < 8:
        out["notes"].append("Not enough rows with wind and temperature for correlation.")
        return out

    pm, wind, temp = (d[c].to_numpy(float) for c in ("pm2_5", "wind_speed", "temperature"))
    if np.std(wind) > 0:
        out["corr_wind"] = float(np.corrcoef(pm, wind)[0, 1])
    if np.std(temp) > 0:
        out["corr_temp"] = float(np.corrcoef(pm, temp)[0, 1])

    flag = inversion_flag(d)
    out["inversion_hours"] = int(flag.sum())
    if flag.any() and (~flag).any():
        out["mean_inversion"] = float(pm[flag].mean())
        out["mean_other"] = float(pm[~flag].mean())
        out["uplift_ratio"] = out["mean_inversion"] / out["mean_other"]

    med = np.median(wind)
    lo, hi = wind <= med, wind > med
    if lo.any() and hi.any():
        out["mean_low_wind"], out["mean_high_wind"] = float(pm[lo].mean()), float(pm[hi].mean())

    if np.isfinite(out["corr_wind"]):
        strength = "strong" if abs(out["corr_wind"]) >= 0.5 else "weak-to-moderate"
        direction = "falls" if out["corr_wind"] < 0 else "rises"
        out["notes"].append(f"PM2.5 {direction} with wind speed (r = {out['corr_wind']:.2f}, {strength}).")
    if np.isfinite(out["corr_temp"]):
        direction = "colder" if out["corr_temp"] < 0 else "warmer"
        out["notes"].append(f"Smog is higher in {direction} conditions (r = {out['corr_temp']:.2f}).")
    if np.isfinite(out["uplift_ratio"]):
        out["notes"].append(f"Inversion-like hours average {out['mean_inversion']:.0f} ug/m3 vs "
                            f"{out['mean_other']:.0f} otherwise ({out['uplift_ratio']:.2f}x).")
    elif out["inversion_hours"] == 0:
        out["notes"].append("No inversion-like hours (cold + calm + night) in this dataset.")
    return out


# --------------------------------------------------------------------------- #
# Safest outdoor windows
# --------------------------------------------------------------------------- #
def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end_exclusive) index pairs of consecutive True values."""
    pad = np.concatenate(([0], mask.astype(int), [0]))
    d = np.diff(pad)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def hourly_profile(df: pd.DataFrame, col: str = "pm2_5") -> tuple[np.ndarray, np.ndarray]:
    """Mean value for each hour of day 0..23 (NaN where no data) and sample counts."""
    d = df.dropna(subset=[col, "timestamp"])
    hours = d["timestamp"].dt.hour.to_numpy()
    vals = d[col].to_numpy(float)
    counts = np.bincount(hours, minlength=24)
    sums = np.bincount(hours, weights=vals, minlength=24)
    prof = np.divide(sums, counts, out=np.full(24, np.nan), where=counts > 0)
    return prof, counts


def safe_hour_windows(profile: np.ndarray, limit: float, min_len: int = 2) -> list[dict]:
    """Contiguous hour-of-day blocks whose mean PM2.5 <= limit, best (lowest) first."""
    mask = np.isfinite(profile) & (profile <= limit)
    wins = [{"start_hour": s, "end_hour": e, "length": e - s,
             "mean_pm25": float(np.nanmean(profile[s:e]))}
            for s, e in _true_runs(mask) if e - s >= min_len]
    return sorted(wins, key=lambda w: w["mean_pm25"])


def least_polluted_window(profile: np.ndarray, length: int = 3) -> dict | None:
    """Fallback when nothing is under the limit: the cleanest `length`-hour block."""
    if np.isfinite(profile).sum() < length:
        return None
    best, best_mean = None, np.inf
    for s in range(0, 24 - length + 1):
        seg = profile[s:s + length]
        if np.isfinite(seg).all() and seg.mean() < best_mean:
            best, best_mean = s, float(seg.mean())
    if best is None:
        return None
    return {"start_hour": best, "end_hour": best + length, "length": length, "mean_pm25": best_mean}


def safe_forecast_windows(df: pd.DataFrame, now: pd.Timestamp, limit: float,
                          min_len: int = 2) -> list[dict]:
    """Upcoming consecutive hourly runs (from `now`) with PM2.5 <= limit."""
    f = df[df["timestamp"] >= now.floor("h")].sort_values("timestamp")
    if f.empty:
        return []
    ts = f["timestamp"].to_numpy()
    pm = f["pm2_5"].to_numpy(float)
    ok = np.isfinite(pm) & (pm <= limit)
    gaps = np.where(np.diff(ts) != np.timedelta64(1, "h"))[0] + 1  # indices that start a new block
    wins = []
    for s, e in _true_runs(ok):
        cuts = [s] + [g for g in gaps if s < g < e] + [e]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a >= min_len:
                wins.append({"start": pd.Timestamp(ts[a]), "end": pd.Timestamp(ts[b - 1]) + pd.Timedelta(hours=1),
                             "length": b - a, "mean_pm25": float(pm[a:b].mean())})
    return sorted(wins, key=lambda w: w["start"])


def least_polluted_forecast(df: pd.DataFrame, now: pd.Timestamp, length: int = 3) -> dict | None:
    """Cleanest `length`-hour block in the upcoming forecast (fallback)."""
    f = df[df["timestamp"] >= now.floor("h")].sort_values("timestamp")
    pm = f["pm2_5"].to_numpy(float)
    if pm.size < length:
        return None
    ma = np.convolve(pm, np.ones(length) / length, mode="valid")
    i = int(np.nanargmin(ma))
    ts = f["timestamp"].to_numpy()
    return {"start": pd.Timestamp(ts[i]), "end": pd.Timestamp(ts[i + length - 1]) + pd.Timedelta(hours=1),
            "length": length, "mean_pm25": float(ma[i])}


def fmt_hour(h: int) -> str:
    return f"{int(h) % 24:02d}:00"


# --------------------------------------------------------------------------- #
# What-If purifier sizing
# --------------------------------------------------------------------------- #
SEALING = {   # infiltration rate a (1/h), outdoor-particle penetration factor P
    "Leaky": {"ach": 1.0, "penetration": 0.80},
    "Standard": {"ach": 0.5, "penetration": 0.60},
    "Well-Sealed": {"ach": 0.2, "penetration": 0.40},
}


@dataclass
class PurifierResult:
    volume_m3: float
    floor_area_m2: float
    sealing: str
    infiltration_ach: float
    penetration: float
    outdoor_pm25: float
    alarm_limit: float
    ach_target: float
    cadr_for_ach: float          # m3/h needed to reach the target ACH
    cadr_for_limit: float        # m3/h needed to hold indoor PM2.5 <= alarm limit
    cadr_required: float         # max of the two
    cadr_recommended: float      # + safety margin for filter ageing
    cadr_cfm: float
    steady_no_purifier: float    # indoor PM2.5 with no purifier (ug/m3)
    steady_with_purifier: float
    minutes_to_clean: float | None   # None => cannot reach limit
    tier: str
    notes: list[str]


def purifier_tier(cadr_m3h: float) -> str:
    if cadr_m3h <= 0:
        return "No purifier needed"
    if cadr_m3h <= 150:
        return "Tier 1 - Compact / desk unit (small room)"
    if cadr_m3h <= 300:
        return "Tier 2 - Standard bedroom / classroom HEPA unit"
    if cadr_m3h <= 500:
        return "Tier 3 - Large-room HEPA unit"
    if cadr_m3h <= 800:
        return "Tier 4 - Heavy-duty / clinic-grade unit"
    return "Tier 5 - Multiple units or central HEPA filtration"


def purifier_sizing(length_m: float, width_m: float, height_m: float, ach_target: float,
                    sealing: str, outdoor_pm25: float, alarm_limit: float) -> PurifierResult:
    """
    Steady-state mass balance for indoor PM2.5:

        C_in = P * a * C_out / (a + k + CADR / V)

    a = infiltration (1/h), k = deposition (1/h), V = room volume (m3).
    Required CADR is the larger of
        * ACH target:      CADR = ACH * V
        * alarm limit:     CADR = V * (P*a*C_out / C_limit - a - k)
    A safety margin covers filter ageing.
    """
    if min(length_m, width_m, height_m) <= 0:
        raise ValueError("Room dimensions must be positive.")
    if alarm_limit <= 0:
        raise ValueError("Alarm limit must be positive.")
    seal = SEALING.get(sealing, SEALING["Standard"])
    a, p = seal["ach"], seal["penetration"]
    vol = float(length_m * width_m * height_m)
    c_out = float(max(outdoor_pm25, 0.0))

    cadr_ach = ach_target * vol
    cadr_lim = max(0.0, vol * (p * a * c_out / alarm_limit - a - K_DEPOSITION))
    required = max(cadr_ach, cadr_lim)
    recommended = required * CADR_SAFETY_MARGIN

    lam0 = a + K_DEPOSITION
    ss0 = p * a * c_out / lam0
    lam = a + K_DEPOSITION + recommended / vol
    ss1 = p * a * c_out / lam

    minutes: float | None
    if c_out <= alarm_limit:
        minutes = 0.0
    elif ss1 >= alarm_limit:
        minutes = None
    else:
        minutes = float(np.log((c_out - ss1) / (alarm_limit - ss1)) / lam * 60.0)

    notes = []
    if c_out <= alarm_limit:
        notes.append("Outdoor PM2.5 is already below your alarm limit - the purifier is a precaution.")
    if cadr_lim > cadr_ach:
        notes.append("The alarm limit (not the ACH target) is the controlling requirement.")
    if sealing == "Leaky" and c_out > alarm_limit:
        notes.append("A leaky room lets smog in: seal gaps around doors/windows before buying a bigger unit.")
    if vol > 150:
        notes.append("Large volume: consider two smaller units placed on opposite sides of the room.")

    return PurifierResult(
        volume_m3=vol, floor_area_m2=float(length_m * width_m), sealing=sealing,
        infiltration_ach=a, penetration=p, outdoor_pm25=c_out, alarm_limit=float(alarm_limit),
        ach_target=float(ach_target), cadr_for_ach=cadr_ach, cadr_for_limit=cadr_lim,
        cadr_required=required, cadr_recommended=recommended, cadr_cfm=recommended * 0.5886,
        steady_no_purifier=float(ss0), steady_with_purifier=float(ss1),
        minutes_to_clean=minutes, tier=purifier_tier(recommended), notes=notes,
    )


def indoor_curve(res: PurifierResult, hours: np.ndarray, with_purifier: bool = True) -> np.ndarray:
    """Indoor PM2.5 (ug/m3) over time, starting at the outdoor level."""
    cadr = res.cadr_recommended if with_purifier else 0.0
    lam = res.infiltration_ach + K_DEPOSITION + cadr / res.volume_m3
    css = res.penetration * res.infiltration_ach * res.outdoor_pm25 / lam
    return css + (res.outdoor_pm25 - css) * np.exp(-lam * np.asarray(hours, dtype=float))


def activity_guidance(pm25: float, alarm_limit: float) -> dict[str, str]:
    """Practical guidance for schools, clinics and families at a given PM2.5."""
    label, tone = pm25_status(pm25)
    if tone == "green":
        return {
            "Schools": "Normal outdoor assembly, PE and sports are fine.",
            "Clinics": "No restrictions. Keep ventilation running as usual.",
            "Families": "Outdoor play, walks and exercise are fine for everyone.",
        }
    if tone == "amber":
        return {
            "Schools": "Keep PE and sports light and short; move strenuous activity indoors; "
                       "let students with asthma stay inside.",
            "Clinics": "Advise asthma/COPD/heart patients to limit outdoor time; keep waiting rooms "
                       "closed to outdoor air and run HEPA purifiers.",
            "Families": "Short outdoor trips are OK; children, elders and pregnant women should avoid "
                       "heavy exertion outdoors. Prefer the cleanest hours of the day.",
        }
    if tone == "red":
        return {
            "Schools": "Cancel outdoor assembly and sports; keep windows closed; run purifiers; "
                       "consider shortened or online classes during the worst hours.",
            "Clinics": "Expect more respiratory cases; keep indoor air filtered, give N95/KN95 masks to "
                       "outdoor staff and patients, and advise high-risk patients to stay indoors.",
            "Families": "Stay indoors with windows closed and a purifier running; wear a fitted "
                        "N95/KN95 mask for essential trips; avoid outdoor exercise completely.",
        }
    return {k: "No data available for guidance." for k in ("Schools", "Clinics", "Families")}


# --------------------------------------------------------------------------- #
# Plain-text report
# --------------------------------------------------------------------------- #
def build_text_report(meta: dict, summary: dict, stats: pd.DataFrame, corr: dict,
                      windows: list[dict], fallback: dict | None, alarm_limit: float,
                      purifier: PurifierResult | None = None) -> str:
    """Formatted .txt engineering summary report."""
    line = "=" * 72
    out = [line, "CITY SMOG, AIR QUALITY & OUTDOOR SAFETY ADVISOR - SUMMARY REPORT", line,
           f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
           f"Source    : {meta.get('source', 'n/a')}",
           f"Period    : {meta.get('start', 'n/a')}  ->  {meta.get('end', 'n/a')}",
           f"Alarm lim.: {alarm_limit:.0f} ug/m3 PM2.5   (WHO 24h {WHO_24H_PM25:.0f}, NEQS-based {NEQS_24H_PM25:.0f})",
           "", "1. DATA HEALTH", "-" * 72,
           f"Total raw rows            : {summary['total_raw_rows']}",
           f"Rejected by regex         : {summary['invalid_regex_rows']}",
           f"Duplicates removed        : {summary['duplicate_rows_removed']}",
           f"Rows repaired (gap/spike) : {summary['missing_or_spike_rows_fixed']}",
           f"Unrecoverable rows dropped: {summary.get('unrecoverable_rows_dropped', 0)}",
           f"Clean valid rows          : {summary['clean_valid_rows']}",
           "", "Cleaning audit log:"]
    out += [f"  - {m}" for m in summary.get("audit_log", [])]

    out += ["", "2. STATION STATISTICS (PM2.5, ug/m3)", "-" * 72]
    out.append(stats.to_string(index=False) if stats is not None and len(stats) else "No station data.")

    out += ["", "3. SMOG vs WIND / TEMPERATURE", "-" * 72]
    out += [f"  - {n}" for n in corr.get("notes", [])] or ["  - n/a"]

    out += ["", "4. SAFEST OUTDOOR WINDOWS (hour-of-day, PM2.5 <= alarm limit)", "-" * 72]
    if windows:
        out += [f"  - {fmt_hour(w['start_hour'])}-{fmt_hour(w['end_hour'])}  "
                f"mean {w['mean_pm25']:.0f} ug/m3" for w in windows]
    elif fallback:
        out.append(f"  - No block under the limit. Least-polluted: {fmt_hour(fallback['start_hour'])}-"
                   f"{fmt_hour(fallback['end_hour'])} (mean {fallback['mean_pm25']:.0f} ug/m3).")
    else:
        out.append("  - Not enough data.")

    if purifier is not None:
        out += ["", "5. PURIFIER SIZING (current What-If settings)", "-" * 72,
                f"  Room volume        : {purifier.volume_m3:.1f} m3 ({purifier.sealing})",
                f"  Outdoor PM2.5      : {purifier.outdoor_pm25:.0f} ug/m3",
                f"  Recommended CADR   : {purifier.cadr_recommended:.0f} m3/h ({purifier.cadr_cfm:.0f} CFM)",
                f"  Tier               : {purifier.tier}"]
    out += ["", "Note: indicative engineering estimate, not medical advice.", line]
    return "\n".join(out)
