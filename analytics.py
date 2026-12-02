"""
analytics.py
============
Core environmental & engineering calculations for the City Smog Advisor:

* Official US-EPA Air Quality Index (AQI 0-500) conversion from PM2.5
* Rolling moving averages, spike ratios, and per-station statistics
* Wind-speed & cold-night temperature-inversion correlation
* Safest outdoor time windows (upcoming forecast and 24-hour profile)
* Indoor air-purifier sizing (CADR / ACH mass-balance model)
* Outdoor commute & mask protection calculator
* Plain-English chart takeaways and downloadable engineering summary report
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Air-Quality Reference Thresholds (PM2.5 & PM10 in ug/m3)
# --------------------------------------------------------------------------- #
WHO_24H_PM25 = 15.0     # World Health Organization 24-hour guideline (ug/m3)
NEQS_24H_PM25 = 35.0    # Pakistan National Environmental Quality Standard (ug/m3)
WHO_24H_PM10 = 45.0
NEQS_24H_PM10 = 150.0

# Status pill bands (ug/m3)
GREEN_MAX = 35.0        # <= 35   : Safe air
AMBER_MAX = 150.0       # 35-150  : Moderate / Sensitive groups at risk
                        # > 150   : Unhealthy / Hazardous smog

# Surface temperature-inversion proxy thresholds
INVERSION_TEMP_MAX_C = 15.0   # Cool surface air
INVERSION_WIND_MAX_KMH = 8.0  # Calm wind (poor dispersion)
INVERSION_HOURS = (18, 9)     # Evening (6 PM) through morning (9 AM)

K_DEPOSITION = 0.2      # Natural indoor particle settling rate (1/hour)
CADR_SAFETY_MARGIN = 1.2


# --------------------------------------------------------------------------- #
# Official US-EPA AQI (0 - 500) Converter
# --------------------------------------------------------------------------- #
_EPA_BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "Good", "green"),
    (9.1, 35.4, 51, 100, "Moderate", "green"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups", "amber"),
    (55.5, 125.4, 151, 200, "Unhealthy", "amber"),
    (125.5, 225.4, 201, 300, "Very Unhealthy", "red"),
    (225.5, 500.4, 301, 500, "Hazardous", "red"),
]


def pm25_to_aqi(pm25: float) -> tuple[int | None, str, str]:
    """
    Convert PM2.5 concentration (ug/m3) to official US-EPA AQI (0-500).
    Returns (aqi_score, category_label, color_tone).
    """
    if pm25 is None or not np.isfinite(pm25) or pm25 < 0:
        return None, "No Data", "grey"
    c = round(float(pm25), 1)
    for c_lo, c_hi, i_lo, i_hi, label, tone in _EPA_BREAKPOINTS:
        if c <= c_hi:
            aqi = round(((i_hi - i_lo) / (c_hi - c_lo)) * (c - c_lo) + i_lo)
            return int(aqi), label, tone
    return 500, "Hazardous (Beyond Index)", "red"


def pm25_status(pm25: float) -> tuple[str, str]:
    """Return user-friendly status label and color tone for a PM2.5 reading."""
    if pm25 is None or not np.isfinite(pm25):
        return "No Data Available", "grey"
    if pm25 <= WHO_24H_PM25:
        return "Clean Air (Within WHO Safe Limit)", "green"
    if pm25 <= GREEN_MAX:
        return "Safe Air (Within Pakistan NEQS Limit)", "green"
    if pm25 <= AMBER_MAX:
        return "Moderate Smog (Sensitive Groups at Risk)", "amber"
    return "Hazardous Smog (Health Alert)", "red"


# --------------------------------------------------------------------------- #
# Basic Statistics & Station Summary
# --------------------------------------------------------------------------- #
def moving_average(values, window: int = 3) -> np.ndarray:
    """Trailing moving average (NaN-aware, smooths hourly sensor noise)."""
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
    """Spike score (max / mean). Values near 1.0 are steady; higher values mean sharp spikes."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0 or v.mean() == 0:
        return float("nan")
    return float(v.max() / v.mean())


def station_stats(df: pd.DataFrame, alarm_limit: float) -> pd.DataFrame:
    """Build a clear per-station summary table for PM2.5."""
    rows = []
    for stn, g in df.groupby("station_id", sort=True):
        v = g["pm2_5"].to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        mean_val = float(v.mean())
        aqi_val, aqi_cat, _ = pm25_to_aqi(mean_val)
        rows.append({
            "Station ID": stn,
            "Valid Hours": int(v.size),
            "Average PM2.5 (µg/m³)": round(mean_val, 1),
            "Average AQI": aqi_val if aqi_val is not None else 0,
            "Air Quality Level": aqi_cat,
            "Peak PM2.5 (µg/m³)": round(float(v.max()), 1),
            "Spike Score": round(peak_ratio(v), 2),
            "% Hours Over WHO (15)": round(100 * float((v > WHO_24H_PM25).mean()), 1),
            "% Hours Over NEQS (35)": round(100 * float((v > NEQS_24H_PM25).mean()), 1),
            "% Hours Over Your Limit": round(100 * float((v > alarm_limit).mean()), 1),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Wind & Cold-Night Temperature Inversion Analysis
# --------------------------------------------------------------------------- #
def inversion_flag(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask identifying cool, calm night/morning hours that trap smog near ground."""
    hours = df["timestamp"].dt.hour.to_numpy()
    start, end = INVERSION_HOURS
    night = (hours >= start) | (hours <= end)
    temp = df["temperature"].to_numpy(float)
    wind = df["wind_speed"].to_numpy(float)
    return night & (temp <= INVERSION_TEMP_MAX_C) & (wind <= INVERSION_WIND_MAX_KMH)


def smog_correlation(df: pd.DataFrame) -> dict:
    """Quantify how wind speed, temperature, and stagnant night air affect PM2.5."""
    out = {
        "n": 0, "corr_wind": np.nan, "corr_temp": np.nan, "inversion_hours": 0,
        "mean_inversion": np.nan, "mean_other": np.nan, "uplift_ratio": np.nan,
        "mean_low_wind": np.nan, "mean_high_wind": np.nan, "notes": []
    }
    need = ["pm2_5", "wind_speed", "temperature", "timestamp"]
    if df is None or any(c not in df.columns for c in need):
        out["notes"].append("Wind and temperature columns are missing, so weather impact was skipped.")
        return out
    d = df.dropna(subset=need)
    out["n"] = int(len(d))
    if len(d) < 8:
        out["notes"].append("Not enough hourly records with wind and temperature to measure weather impact.")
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
        strength = "strongly" if abs(out["corr_wind"]) >= 0.5 else "moderately"
        direction = "drops" if out["corr_wind"] < 0 else "increases"
        out["notes"].append(
            f"Wind Effect: Smog {strength} {direction} when wind speed rises (correlation r = {out['corr_wind']:.2f})."
        )
    if np.isfinite(out["corr_temp"]):
        direction = "cooler" if out["corr_temp"] < 0 else "warmer"
        out["notes"].append(
            f"Temperature Effect: Pollution levels are higher during {direction} weather (correlation r = {out['corr_temp']:.2f})."
        )
    if np.isfinite(out["uplift_ratio"]):
        out["notes"].append(
            f"Cold & Calm Trap: During cool, low-wind night/morning hours, PM2.5 averages "
            f"{out['mean_inversion']:.0f} µg/m³ compared to {out['mean_other']:.0f} µg/m³ at other times "
            f"({out['uplift_ratio']:.2f}x higher)."
        )
    elif out["inversion_hours"] == 0:
        out["notes"].append("No cold-and-calm night trap hours were detected in this dataset.")
    return out


# --------------------------------------------------------------------------- #
# Safest Outdoor Time Windows
# --------------------------------------------------------------------------- #
def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    pad = np.concatenate(([0], mask.astype(int), [0]))
    d = np.diff(pad)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def hourly_profile(df: pd.DataFrame, col: str = "pm2_5") -> tuple[np.ndarray, np.ndarray]:
    """Average reading for each hour of the day (0..23) and sample counts."""
    d = df.dropna(subset=[col, "timestamp"])
    hours = d["timestamp"].dt.hour.to_numpy()
    vals = d[col].to_numpy(float)
    counts = np.bincount(hours, minlength=24)
    sums = np.bincount(hours, weights=vals, minlength=24)
    prof = np.divide(sums, counts, out=np.full(24, np.nan), where=counts > 0)
    return prof, counts


def safe_hour_windows(profile: np.ndarray, limit: float, min_len: int = 2) -> list[dict]:
    """Contiguous hour-of-day blocks with mean PM2.5 <= limit, sorted cleanest first."""
    mask = np.isfinite(profile) & (profile <= limit)
    wins = [
        {
            "start_hour": s,
            "end_hour": e,
            "length": e - s,
            "mean_pm25": float(np.nanmean(profile[s:e])),
        }
        for s, e in _true_runs(mask)
        if e - s >= min_len
    ]
    return sorted(wins, key=lambda w: w["mean_pm25"])


def least_polluted_window(profile: np.ndarray, length: int = 3) -> dict | None:
    """Cleanest contiguous `length`-hour block when all hours exceed the limit."""
    if np.isfinite(profile).sum() < length:
        return None
    best, best_mean = None, np.inf
    for s in range(0, 24 - length + 1):
        seg = profile[s : s + length]
        if np.isfinite(seg).all() and seg.mean() < best_mean:
            best, best_mean = s, float(seg.mean())
    if best is None:
        return None
    return {"start_hour": best, "end_hour": best + length, "length": length, "mean_pm25": best_mean}


def safe_forecast_windows(df: pd.DataFrame, now: pd.Timestamp, limit: float,
                          min_len: int = 2) -> list[dict]:
    """Upcoming consecutive forecast hours (starting from `now`) with PM2.5 <= limit."""
    f = df[df["timestamp"] >= now.floor("h")].sort_values("timestamp")
    if f.empty:
        return []
    ts = f["timestamp"].to_numpy()
    pm = f["pm2_5"].to_numpy(float)
    ok = np.isfinite(pm) & (pm <= limit)
    gaps = np.where(np.diff(ts) != np.timedelta64(1, "h"))[0] + 1
    wins = []
    for s, e in _true_runs(ok):
        cuts = [s] + [g for g in gaps if s < g < e] + [e]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a >= min_len:
                wins.append({
                    "start": pd.Timestamp(ts[a]),
                    "end": pd.Timestamp(ts[b - 1]) + pd.Timedelta(hours=1),
                    "length": b - a,
                    "mean_pm25": float(pm[a:b].mean()),
                })
    return sorted(wins, key=lambda w: w["start"])


def least_polluted_forecast(df: pd.DataFrame, now: pd.Timestamp, length: int = 3) -> dict | None:
    """Cleanest `length`-hour block in the upcoming forecast."""
    f = df[df["timestamp"] >= now.floor("h")].sort_values("timestamp")
    pm = f["pm2_5"].to_numpy(float)
    if pm.size < length:
        return None
    ma = np.convolve(pm, np.ones(length) / length, mode="valid")
    i = int(np.nanargmin(ma))
    ts = f["timestamp"].to_numpy()
    return {
        "start": pd.Timestamp(ts[i]),
        "end": pd.Timestamp(ts[i + length - 1]) + pd.Timedelta(hours=1),
        "length": length,
        "mean_pm25": float(ma[i]),
    }


def fmt_hour(h: int) -> str:
    return f"{int(h) % 24:02d}:00"


# --------------------------------------------------------------------------- #
# Indoor Air-Purifier Sizing Calculator
# --------------------------------------------------------------------------- #
SEALING = {
    "Leaky (Old Windows / Gaps)": {"ach": 1.0, "penetration": 0.80},
    "Standard (Normal Closed Room)": {"ach": 0.5, "penetration": 0.60},
    "Well-Sealed (Weather-Stripped)": {"ach": 0.2, "penetration": 0.40},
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
    cadr_for_ach: float
    cadr_for_limit: float
    cadr_required: float
    cadr_recommended: float
    cadr_cfm: float
    steady_no_purifier: float
    steady_with_purifier: float
    minutes_to_clean: float | None
    tier: str
    notes: list[str]


def purifier_tier(cadr_m3h: float) -> str:
    if cadr_m3h <= 0:
        return "No air purifier needed at this pollution level"
    if cadr_m3h <= 150:
        return "Tier 1 — Compact Desk / Small Study Room Purifier"
    if cadr_m3h <= 300:
        return "Tier 2 — Standard Bedroom / Classroom HEPA Purifier"
    if cadr_m3h <= 500:
        return "Tier 3 — Large Living Room / Office HEPA Purifier"
    if cadr_m3h <= 800:
        return "Tier 4 — Heavy-Duty Hall / Clinic HEPA Purifier"
    return "Tier 5 — Multiple High-Capacity HEPA Units Needed"


def purifier_sizing(length_m: float, width_m: float, height_m: float, ach_target: float,
                    sealing: str, outdoor_pm25: float, alarm_limit: float) -> PurifierResult:
    """Compute required purifier CADR (m3/h & CFM) and clean-up time for a closed room."""
    if min(length_m, width_m, height_m) <= 0:
        raise ValueError("Room length, width, and height must all be greater than zero.")
    if alarm_limit <= 0:
        raise ValueError("Safety alarm limit must be greater than zero.")

    seal = SEALING.get(sealing, SEALING["Standard (Normal Closed Room)"])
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

    if c_out <= alarm_limit:
        minutes = 0.0
    elif ss1 >= alarm_limit:
        minutes = None
    else:
        minutes = float(np.log((c_out - ss1) / (alarm_limit - ss1)) / lam * 60.0)

    notes = []
    if c_out <= alarm_limit:
        notes.append("Outdoor PM2.5 is already within your safety limit; running a purifier is optional.")
    if cadr_lim > cadr_ach:
        notes.append("High outdoor smog is the main factor driving the required purifier power.")
    if "Leaky" in sealing and c_out > alarm_limit:
        notes.append("Tip: Sealing door and window gaps will cut indoor smog dramatically before buying a larger purifier.")
    if vol > 150:
        notes.append("Tip: For very large rooms, two medium purifiers on opposite sides work better than one large unit.")

    return PurifierResult(
        volume_m3=vol,
        floor_area_m2=float(length_m * width_m),
        sealing=sealing,
        infiltration_ach=a,
        penetration=p,
        outdoor_pm25=c_out,
        alarm_limit=float(alarm_limit),
        ach_target=float(ach_target),
        cadr_for_ach=cadr_ach,
        cadr_for_limit=cadr_lim,
        cadr_required=required,
        cadr_recommended=recommended,
        cadr_cfm=recommended * 0.5886,
        steady_no_purifier=float(ss0),
        steady_with_purifier=float(ss1),
        minutes_to_clean=minutes,
        tier=purifier_tier(recommended),
        notes=notes,
    )


def indoor_curve(res: PurifierResult, hours: np.ndarray, with_purifier: bool = True) -> np.ndarray:
    """Simulate indoor PM2.5 decay over time after closing doors and windows."""
    cadr = res.cadr_recommended if with_purifier else 0.0
    lam = res.infiltration_ach + K_DEPOSITION + cadr / res.volume_m3
    css = res.penetration * res.infiltration_ach * res.outdoor_pm25 / lam
    return css + (res.outdoor_pm25 - css) * np.exp(-lam * np.asarray(hours, dtype=float))


# --------------------------------------------------------------------------- #
# Outdoor Commute & Mask Protection Calculator
# --------------------------------------------------------------------------- #
TRAVEL_MODES = {
    "Motorbike / Walking (Direct Outdoor Air)": {"exposure_factor": 1.0, "breathing_rate_m3h": 1.1},
    "Outdoor Sports / Running (Heavy Breathing)": {"exposure_factor": 1.0, "breathing_rate_m3h": 2.4},
    "Car / Van with Windows Closed & AC": {"exposure_factor": 0.45, "breathing_rate_m3h": 0.7},
}

MASK_EFFICIENCY = {
    "No Mask": 0.00,
    "Cloth / Scarf Mask": 0.25,
    "Standard Blue Surgical Mask": 0.55,
    "Fitted N95 / KN95 Respirator": 0.94,
}


def commute_exposure(outdoor_pm25: float, mode: str, minutes: int, mask: str) -> dict:
    """Estimate inhaled PM2.5 dose and percentage protection from wearing a mask."""
    t_info = TRAVEL_MODES.get(mode, TRAVEL_MODES["Motorbike / Walking (Direct Outdoor Air)"])
    eff = MASK_EFFICIENCY.get(mask, 0.0)
    hours = max(1, int(minutes)) / 60.0
    ambient = float(max(0.0, outdoor_pm25)) * t_info["exposure_factor"]
    effective_pm25 = ambient * (1.0 - eff)
    inhaled_ug = effective_pm25 * t_info["breathing_rate_m3h"] * hours
    unmasked_ug = ambient * t_info["breathing_rate_m3h"] * hours

    if effective_pm25 <= 35:
        verdict = "Low Exposure — Safe for your planned trip."
        tone = "green"
    elif effective_pm25 <= 90:
        verdict = "Moderate Exposure — Acceptable for short trips; sensitive individuals should upgrade to N95."
        tone = "amber"
    else:
        verdict = "High Exposure — Wear a properly fitted N95/KN95 mask or postpone non-essential travel."
        tone = "red"

    return {
        "effective_pm25": round(effective_pm25, 1),
        "reduction_pct": int(round(eff * 100)),
        "inhaled_ug": round(inhaled_ug, 1),
        "saved_ug": round(max(0.0, unmasked_ug - inhaled_ug), 1),
        "verdict": verdict,
        "tone": tone,
    }


def activity_guidance(pm25: float, alarm_limit: float) -> dict[str, str]:
    """Practical daily-life guidance for schools, clinics, and families."""
    _, tone = pm25_status(pm25)
    if tone == "green":
        return {
            "Schools": "Normal morning assembly, outdoor sports, and recess are completely safe.",
            "Clinics": "Normal air quality. Standard ventilation is sufficient.",
            "Families": "Great time for outdoor walks, jogging, and children's outdoor play.",
        }
    if tone == "amber":
        return {
            "Schools": "Keep sports light and short; move intense exercise indoors; allow students with asthma to stay inside.",
            "Clinics": "Advise asthma, COPD, and heart patients to limit outdoor exertion; keep waiting rooms closed and filtered.",
            "Families": "Short outdoor errands are fine, but children and elderly members should avoid heavy outdoor activity.",
        }
    if tone == "red":
        return {
            "Schools": "Cancel outdoor assembly and sports; keep classroom windows closed and run air purifiers if available.",
            "Clinics": "Prepare for increased respiratory visits; keep indoor air filtered and provide N95/KN95 masks to staff and patients.",
            "Families": "Stay indoors with windows closed; wear a fitted N95/KN95 mask whenever stepping outside.",
        }
    return {k: "No live reading available to generate guidance." for k in ("Schools", "Clinics", "Families")}


# --------------------------------------------------------------------------- #
# Plain-English Chart Summary Generators
# --------------------------------------------------------------------------- #
def summarize_live_chart(df: pd.DataFrame, now_ts: pd.Timestamp, alarm_limit: float,
                         windows: list[dict]) -> str:
    """Return a 1-2 sentence plain-English takeaway for the live forecast chart."""
    future = df[df["timestamp"] >= now_ts.floor("h")]
    if future.empty:
        return "This chart displays recent hourly PM2.5, dust, wind speed, and temperature trends."
    min_pm = float(future["pm2_5"].min())
    max_pm = float(future["pm2_5"].max())
    if windows:
        best = min(windows, key=lambda w: w["mean_pm25"])
        win_txt = (
            f"The safest upcoming outdoor window is **{best['start']:%a %I:%M %p} to {best['end']:%I:%M %p}** "
            f"(average {best['mean_pm25']:.0f} µg/m³)."
        )
    else:
        win_txt = f"No upcoming period drops below your {alarm_limit:.0f} µg/m³ safety limit, so wear an N95 mask outdoors."
    return (
        f"Over the next 48 hours, PM2.5 is expected to range between **{min_pm:.0f} and {max_pm:.0f} µg/m³**. "
        f"{win_txt}"
    )


def summarize_hourly_chart(profile: np.ndarray, alarm_limit: float,
                           windows: list[dict], fallback: dict | None) -> str:
    """Return a plain-English takeaway for the 24-hour daily cycle chart."""
    if not np.isfinite(profile).any():
        return "Not enough hourly readings to summarize the daily cycle."
    cleanest_h = int(np.nanargmin(profile))
    worst_h = int(np.nanargmax(profile))
    msg = (
        f"Across the day, air is cleanest around **{fmt_hour(cleanest_h)}** ({profile[cleanest_h]:.0f} µg/m³) "
        f"and most polluted around **{fmt_hour(worst_h)}** ({profile[worst_h]:.0f} µg/m³). "
    )
    if windows:
        w = windows[0]
        msg += f"Best daily outdoor block: **{fmt_hour(w['start_hour'])} to {fmt_hour(w['end_hour'])}**."
    elif fallback:
        msg += (
            f"All hours exceed {alarm_limit:.0f} µg/m³; the least-polluted block is "
            f"**{fmt_hour(fallback['start_hour'])} to {fmt_hour(fallback['end_hour'])}**."
        )
    return msg


def summarize_purifier_chart(res: PurifierResult) -> str:
    """Return a plain-English takeaway for the indoor purifier decay chart."""
    if res.minutes_to_clean == 0:
        return "Outdoor air is already cleaner than your alarm limit, so indoor air stays safe immediately."
    if res.minutes_to_clean is None:
        return (
            f"Even with a {res.cadr_recommended:.0f} m³/h purifier, high room leakage keeps indoor PM2.5 near "
            f"**{res.steady_with_purifier:.0f} µg/m³**. Seal door and window gaps to reach {res.alarm_limit:.0f} µg/m³."
        )
    return (
        f"With doors and windows closed, a **{res.cadr_recommended:.0f} m³/h ({res.cadr_cfm:.0f} CFM)** purifier "
        f"brings indoor PM2.5 down to your **{res.alarm_limit:.0f} µg/m³** safety target in roughly "
        f"**{res.minutes_to_clean:.0f} minutes** (versus {res.steady_no_purifier:.0f} µg/m³ without a purifier)."
    )


# --------------------------------------------------------------------------- #
# Plain-Text Engineering Summary Report Builder
# --------------------------------------------------------------------------- #
def build_text_report(meta: dict, summary: dict, stats: pd.DataFrame, corr: dict,
                      windows: list[dict], fallback: dict | None, alarm_limit: float,
                      purifier: PurifierResult | None = None) -> str:
    """Generate a clean, readable .txt engineering report for download."""
    line = "=" * 76
    out = [
        line,
        "CITY SMOG, AIR QUALITY & OUTDOOR SAFETY ADVISOR — SUMMARY REPORT",
        line,
        f"Generated On : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Data Source  : {meta.get('source', 'n/a')}",
        f"Time Period  : {meta.get('start', 'n/a')}  to  {meta.get('end', 'n/a')}",
        f"Safety Limit : {alarm_limit:.0f} ug/m3 PM2.5  (WHO Guideline: {WHO_24H_PM25:.0f}, Pakistan NEQS: {NEQS_24H_PM25:.0f})",
        "",
        "1. DATA CLEANING SUMMARY",
        "-" * 76,
        f"Total raw rows loaded           : {summary['total_raw_rows']}",
        f"Invalid rows removed (ID/date)  : {summary['invalid_regex_rows']}",
        f"Duplicate rows removed          : {summary['duplicate_rows_removed']}",
        f"Rows repaired (gaps/spikes)     : {summary['missing_or_spike_rows_fixed']}",
        f"Unrecoverable rows dropped      : {summary.get('unrecoverable_rows_dropped', 0)}",
        f"Good valid rows used            : {summary['clean_valid_rows']}",
        "",
        "Step-by-step cleaning log:",
    ]
    out += [f"  - {m}" for m in summary.get("audit_log", [])]

    out += ["", "2. STATION AIR QUALITY SUMMARY (PM2.5 & AQI)", "-" * 76]
    out.append(stats.to_string(index=False) if stats is not None and len(stats) else "No station records available.")

    out += ["", "3. WEATHER & TEMPERATURE-INVERSION IMPACT", "-" * 76]
    out += [f"  - {n}" for n in corr.get("notes", [])] or ["  - Not available"]

    out += ["", "4. SAFEST OUTDOOR TIME WINDOWS (PM2.5 <= Your Limit)", "-" * 76]
    if windows:
        out += [
            f"  - {fmt_hour(w['start_hour'])} to {fmt_hour(w['end_hour'])}  "
            f"(Average: {w['mean_pm25']:.0f} ug/m3)"
            for w in windows
        ]
    elif fallback:
        out.append(
            f"  - No window stayed below the limit. Least-polluted block: "
            f"{fmt_hour(fallback['start_hour'])} to {fmt_hour(fallback['end_hour'])} "
            f"(Average: {fallback['mean_pm25']:.0f} ug/m3)."
        )
    else:
        out.append("  - Insufficient hourly data to compute safe windows.")

    if purifier is not None:
        out += [
            "",
            "5. INDOOR AIR-PURIFIER SIZING ESTIMATE",
            "-" * 76,
            f"  Room Volume          : {purifier.volume_m3:.1f} m3 ({purifier.sealing})",
            f"  Outdoor PM2.5        : {purifier.outdoor_pm25:.0f} ug/m3",
            f"  Recommended Power    : {purifier.cadr_recommended:.0f} m3/h ({purifier.cadr_cfm:.0f} CFM)",
            f"  Recommended Category : {purifier.tier}",
        ]
    out += ["", "Disclaimer: Engineering estimate for daily planning; not a substitute for medical advice.", line]
    return "\n".join(out)