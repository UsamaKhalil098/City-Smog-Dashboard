"""
api_client.py
=============
Live data access for the City Smog, Air Quality & Outdoor Safety Advisor.

* Pulls hourly air-quality (PM2.5, PM10, dust) and weather (temperature, wind)
  from the free Open-Meteo APIs (no API key required).
* Every successful fetch is written to ``cache/live_api_cache.json`` and
  ``cache/live_api_cache.csv``.
* Every network / file step is wrapped in try/except.  If Wi-Fi is off, the API
  times out, or the response is malformed, the module silently falls back to the
  last cached copy, and - if there is no cache yet - to a clearly labelled
  synthetic demo series.  The caller never sees a traceback.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
CACHE_JSON = os.path.join(CACHE_DIR, "live_api_cache.json")
CACHE_CSV = os.path.join(CACHE_DIR, "live_api_cache.csv")

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "Asia/Karachi"

# city -> latitude, longitude, 3-letter code used in station IDs (STN-XXX-001)
CITIES: dict[str, dict] = {
    "Bahawalpur": {"lat": 29.3956, "lon": 71.6836, "code": "BWP"},
    "Lahore": {"lat": 31.5204, "lon": 74.3587, "code": "LHR"},
    "Multan": {"lat": 30.1575, "lon": 71.5249, "code": "MUL"},
    "Faisalabad": {"lat": 31.4504, "lon": 73.1350, "code": "FSD"},
    "Islamabad": {"lat": 33.6844, "lon": 73.0479, "code": "ISB"},
    "Karachi": {"lat": 24.8607, "lon": 67.0011, "code": "KHI"},
}

# Typical winter PM2.5 level per city, used only by the offline demo generator.
_DEMO_BASE_PM25 = {
    "Bahawalpur": 120, "Lahore": 190, "Multan": 150,
    "Faisalabad": 150, "Islamabad": 70, "Karachi": 85,
}

FRAME_COLUMNS = ["station_id", "timestamp", "pm2_5", "pm10", "dust",
                 "wind_speed", "temperature"]


@dataclass
class LiveResult:
    """Container returned to the UI."""
    city: str
    frame: pd.DataFrame                 # hourly rows in FRAME_COLUMNS layout
    mode: str                           # "live" | "cache" | "demo"
    message: str                        # human friendly status line
    now: str                            # ISO timestamp ("local now" of the data)
    fetched_at: str = ""                # when the data was fetched
    current: dict = field(default_factory=dict)  # raw "current" block (may be {})

    @property
    def is_live(self) -> bool:
        return self.mode == "live"

    @property
    def status_label(self) -> str:
        return "🟢 LIVE API CONNECTED" if self.is_live else "🟠 OFFLINE CACHE MODE"


def station_id_for(city: str) -> str:
    """Return the canonical station ID used for the city's live feed."""
    return f"STN-{CITIES[city]['code']}-001"


# --------------------------------------------------------------------------- #
# Network layer
# --------------------------------------------------------------------------- #
def _get_json(url: str, params: dict, timeout: float) -> dict:
    """GET + JSON decode. Raises on any failure (caller handles it)."""
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_live(city: str, timeout: float = 10.0,
               past_days: int = 3, forecast_days: int = 2) -> tuple[pd.DataFrame, dict, str]:
    """
    Download hourly + current data for ``city`` from Open-Meteo.

    Returns (frame, current_dict, now_iso).  Raises on any network/format
    problem - ``get_live_data`` turns that into the offline fallback.
    """
    info = CITIES[city]
    common = {
        "latitude": info["lat"], "longitude": info["lon"],
        "timezone": TIMEZONE, "past_days": past_days, "forecast_days": forecast_days,
    }
    aq = _get_json(AIR_QUALITY_URL, {
        **common,
        "hourly": "pm2_5,pm10,dust",
        "current": "pm2_5,pm10,dust",
    }, timeout)
    wx = _get_json(WEATHER_URL, {
        **common,
        "hourly": "temperature_2m,wind_speed_10m",
        "current": "temperature_2m,wind_speed_10m",
    }, timeout)

    if "hourly" not in aq or "hourly" not in wx:
        raise ValueError("Unexpected Open-Meteo response (no 'hourly' block).")

    aq_df = pd.DataFrame(aq["hourly"])
    wx_df = pd.DataFrame(wx["hourly"])
    merged = aq_df.merge(wx_df, on="time", how="inner")
    if merged.empty:
        raise ValueError("Open-Meteo returned no overlapping hourly rows.")

    merged = merged.rename(columns={
        "time": "timestamp",
        "temperature_2m": "temperature",
        "wind_speed_10m": "wind_speed",
    })
    merged.insert(0, "station_id", station_id_for(city))
    for col in FRAME_COLUMNS:
        if col not in merged.columns:
            merged[col] = np.nan
    frame = merged[FRAME_COLUMNS].copy()

    current = {}
    current.update(aq.get("current", {}) or {})
    current.update(wx.get("current", {}) or {})
    now_iso = str(current.get("time") or datetime.now(ZoneInfo(TIMEZONE))
                  .strftime("%Y-%m-%dT%H:%M"))
    return frame, current, now_iso


# --------------------------------------------------------------------------- #
# Cache layer
# --------------------------------------------------------------------------- #
def _read_cache_file() -> dict:
    """Read the JSON cache; return an empty structure on any problem."""
    try:
        with open(CACHE_JSON, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("cities"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"cities": {}}


def save_cache(city: str, frame: pd.DataFrame, current: dict,
               now_iso: str) -> str | None:
    """
    Persist a successful fetch to cache/live_api_cache.json and .csv.
    Returns None on success, or an error string (never raises).
    """
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        store = _read_cache_file()
        store["cities"][city] = {
            "fetched_at": datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%dT%H:%M:%S"),
            "now": now_iso,
            "current": current,
            "hourly": frame.where(frame.notna(), None).to_dict(orient="records"),
        }
        tmp = CACHE_JSON + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(store, fh)
        os.replace(tmp, CACHE_JSON)

        # Flat CSV copy of every cached city (handy for Excel / the report)
        parts = []
        for name, entry in store["cities"].items():
            part = pd.DataFrame(entry.get("hourly", []))
            if not part.empty:
                part.insert(0, "city", name)
                parts.append(part)
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(CACHE_CSV, index=False)
        return None
    except Exception as exc:  # noqa: BLE001 - cache problems must never crash the app
        return f"Could not write cache ({exc.__class__.__name__}: {exc})"


def load_cache(city: str) -> tuple[pd.DataFrame, dict, str, str] | None:
    """Return (frame, current, now_iso, fetched_at) for ``city`` or None."""
    try:
        entry = _read_cache_file()["cities"].get(city)
        if not entry or not entry.get("hourly"):
            return None
        frame = pd.DataFrame(entry["hourly"])
        for col in FRAME_COLUMNS:
            if col not in frame.columns:
                frame[col] = np.nan
        return (frame[FRAME_COLUMNS].copy(), entry.get("current", {}) or {},
                str(entry.get("now", "")), str(entry.get("fetched_at", "")))
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# Last-resort demo data (first run, offline, nothing cached yet)
# --------------------------------------------------------------------------- #
def demo_series(city: str, past_hours: int = 72, future_hours: int = 48) -> tuple[pd.DataFrame, str]:
    """
    Deterministic synthetic winter series so the dashboard still renders when
    there is neither internet nor a cache. Clearly labelled as demo in the UI.
    """
    rng = np.random.default_rng(sum(map(ord, city)))  # stable seed per city
    now = datetime.now(ZoneInfo(TIMEZONE)).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    idx = pd.date_range(end=now, periods=past_hours + 1, freq="h").append(
        pd.date_range(start=now + pd.Timedelta(hours=1), periods=future_hours, freq="h"))
    hours = idx.hour.to_numpy()
    base = _DEMO_BASE_PM25.get(city, 100)

    wind = np.clip(5 + 4 * np.sin(2 * np.pi * (hours - 9) / 24) + rng.normal(0, 1.5, idx.size), 0.5, None)
    temp = 15 + 7 * np.sin(2 * np.pi * (hours - 9) / 24) + rng.normal(0, 0.8, idx.size)
    diurnal = 1 + 0.45 * np.cos(2 * np.pi * (hours - 5) / 24)
    pm25 = base * diurnal * np.exp(-0.06 * (wind - 5)) * rng.lognormal(0, 0.12, idx.size)
    pm10 = pm25 * rng.uniform(1.6, 2.1, idx.size)
    dust = np.clip(rng.normal(12, 5, idx.size) + 0.05 * wind * 10, 0, None)

    frame = pd.DataFrame({
        "station_id": station_id_for(city),
        "timestamp": idx.strftime("%Y-%m-%dT%H:%M"),
        "pm2_5": pm25.round(1), "pm10": pm10.round(1), "dust": dust.round(1),
        "wind_speed": wind.round(1), "temperature": temp.round(1),
    })[FRAME_COLUMNS]
    return frame, now.strftime("%Y-%m-%dT%H:%M")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def get_live_data(city: str, use_live: bool = True, timeout: float = 10.0) -> LiveResult:
    """
    Main function used by the UI.

    1. If ``use_live`` is True, try the Open-Meteo APIs and refresh the cache.
    2. Otherwise (or on any failure) load ``cache/``.
    3. If the cache is empty, fall back to a labelled synthetic demo series.
    """
    if city not in CITIES:
        city = next(iter(CITIES))

    reason = "Live mode switched off by user."
    if use_live:
        try:
            frame, current, now_iso = fetch_live(city, timeout=timeout)
            cache_err = save_cache(city, frame, current, now_iso)
            msg = f"Live data fetched for {city}."
            if cache_err:
                msg += f" (Warning: {cache_err})"
            return LiveResult(city, frame, "live", msg, now_iso,
                              datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d %H:%M"),
                              current)
        except requests.exceptions.Timeout:
            reason = "The API timed out."
        except requests.exceptions.ConnectionError:
            reason = "No internet connection."
        except requests.exceptions.RequestException as exc:
            reason = f"API request failed ({exc.__class__.__name__})."
        except Exception as exc:  # noqa: BLE001 - JSON/format problems etc.
            reason = f"Unexpected API response ({exc.__class__.__name__})."

    cached = load_cache(city)
    if cached is not None:
        frame, current, now_iso, fetched_at = cached
        return LiveResult(city, frame, "cache",
                          f"{reason} Showing the last saved data from cache/ "
                          f"(fetched {fetched_at or 'earlier'}).",
                          now_iso or str(frame['timestamp'].iloc[-1]), fetched_at, current)

    frame, now_iso = demo_series(city)
    return LiveResult(city, frame, "demo",
                      f"{reason} No cache exists yet, so a synthetic demo series is shown. "
                      "Connect to the internet once to create a real cache.",
                      now_iso, "", {})
