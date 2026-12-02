"""
api_client.py
=============
Live air-quality, weather, and city-geocoding client for the City Smog Advisor.

* Fetches hourly air quality (PM2.5, PM10, dust) and weather (temperature, wind)
  from the official Open-Meteo APIs (free, high-accuracy, no API key required).
* Supports 26 pre-configured Pakistani cities plus live search for any town or city
  worldwide via the Open-Meteo Geocoding API.
* Saves every successful fetch to ``cache/live_api_cache.json`` and
  ``cache/live_api_cache.csv`` so the app works seamlessly offline without tracebacks.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# Configuration & Endpoints
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
CACHE_JSON = os.path.join(CACHE_DIR, "live_api_cache.json")
CACHE_CSV = os.path.join(CACHE_DIR, "live_api_cache.csv")

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
TIMEZONE = "Asia/Karachi"

# 26 major Pakistani cities with coordinates and 3-letter station codes
CITIES: dict[str, dict] = {
    "Bahawalpur": {"lat": 29.3956, "lon": 71.6836, "code": "BWP"},
    "Lahore": {"lat": 31.5204, "lon": 74.3587, "code": "LHR"},
    "Multan": {"lat": 30.1575, "lon": 71.5249, "code": "MUL"},
    "Faisalabad": {"lat": 31.4504, "lon": 73.1350, "code": "FSD"},
    "Islamabad": {"lat": 33.6844, "lon": 73.0479, "code": "ISB"},
    "Rawalpindi": {"lat": 33.5651, "lon": 73.0169, "code": "RWP"},
    "Karachi": {"lat": 24.8607, "lon": 67.0011, "code": "KHI"},
    "Peshawar": {"lat": 34.0151, "lon": 71.5249, "code": "PEW"},
    "Quetta": {"lat": 30.1798, "lon": 66.9750, "code": "UET"},
    "Sialkot": {"lat": 32.4945, "lon": 74.5229, "code": "SKT"},
    "Gujranwala": {"lat": 32.1877, "lon": 74.1945, "code": "GUJ"},
    "Sargodha": {"lat": 32.0740, "lon": 72.6861, "code": "SGD"},
    "Rahim Yar Khan": {"lat": 28.4212, "lon": 70.2989, "code": "RYK"},
    "Sukkur": {"lat": 27.7052, "lon": 68.8574, "code": "SKZ"},
    "Hyderabad": {"lat": 25.3960, "lon": 68.3578, "code": "HDD"},
    "Abbottabad": {"lat": 34.1688, "lon": 73.2215, "code": "ABT"},
    "Mardan": {"lat": 34.1986, "lon": 72.0404, "code": "MDN"},
    "Dera Ghazi Khan": {"lat": 30.0489, "lon": 70.6455, "code": "DGK"},
    "Kasur": {"lat": 31.1179, "lon": 74.4408, "code": "KSR"},
    "Sheikhupura": {"lat": 31.7167, "lon": 73.9850, "code": "SKP"},
    "Sahiwal": {"lat": 30.6682, "lon": 73.1114, "code": "SWL"},
    "Okara": {"lat": 30.8090, "lon": 73.4508, "code": "OKR"},
    "Jhelum": {"lat": 32.9425, "lon": 73.7257, "code": "JLM"},
    "Gujrat": {"lat": 32.5731, "lon": 74.0789, "code": "GJT"},
    "Bahawalnagar": {"lat": 29.9987, "lon": 73.2536, "code": "BWN"},
    "Vehari": {"lat": 30.0442, "lon": 72.3441, "code": "VHR"},
}

LEADERBOARD_CITIES = [
    "Lahore", "Multan", "Bahawalpur", "Faisalabad",
    "Rawalpindi", "Islamabad", "Peshawar", "Karachi", "Quetta",
]

# Typical winter PM2.5 baseline used only when offline with no saved cache
_DEMO_BASE_PM25 = {
    "Bahawalpur": 125, "Lahore": 195, "Multan": 155, "Faisalabad": 150,
    "Islamabad": 68, "Rawalpindi": 85, "Karachi": 80, "Peshawar": 135,
    "Quetta": 75, "Sialkot": 140, "Gujranwala": 165, "Sargodha": 130,
    "Rahim Yar Khan": 120, "Sukkur": 95, "Hyderabad": 85, "Abbottabad": 45,
    "Mardan": 120, "Dera Ghazi Khan": 115, "Kasur": 185, "Sheikhupura": 175,
    "Sahiwal": 145, "Okara": 150, "Jhelum": 90, "Gujrat": 125,
    "Bahawalnagar": 120, "Vehari": 130,
}

FRAME_COLUMNS = [
    "station_id", "timestamp", "pm2_5", "pm10", "dust", "wind_speed", "temperature"
]


@dataclass
class LiveResult:
    """Structured container returned to the dashboard UI."""
    city: str
    frame: pd.DataFrame
    mode: str                           # "live" | "cache" | "demo"
    message: str                        # Clear user-facing status message
    now: str                            # Local ISO timestamp
    lat: float = 29.3956
    lon: float = 71.6836
    fetched_at: str = ""
    current: dict = field(default_factory=dict)

    @property
    def is_live(self) -> bool:
        return self.mode == "live"

    @property
    def status_label(self) -> str:
        return "🟢 LIVE DATA ACTIVE" if self.is_live else "🟠 OFFLINE SAVED DATA"


def _make_code(city_name: str) -> str:
    """Generate a valid 3-uppercase-letter code for regex station IDs."""
    letters = re.sub(r"[^A-Za-z]", "", city_name).upper()
    return (letters + "XXX")[:3]


def station_id_for(city: str, custom_info: dict | None = None) -> str:
    """Return canonical station ID (STN-XXX-001) matching data_cleaner regex."""
    if city in CITIES:
        code = CITIES[city]["code"]
    elif custom_info and "code" in custom_info:
        code = custom_info["code"]
    else:
        code = _make_code(city)
    return f"STN-{code}-001"


# --------------------------------------------------------------------------- #
# Network & Geocoding Layer
# --------------------------------------------------------------------------- #
def _get_json(url: str, params: dict, timeout: float) -> dict:
    """Perform HTTP GET and decode JSON."""
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def search_city_live(query: str, timeout: float = 8.0) -> dict | None:
    """
    Look up coordinates for any town or city via Open-Meteo Geocoding API.
    Prioritizes matches in Pakistan if multiple results exist.
    Returns dict with keys {name, lat, lon, code, admin} or None if not found.
    """
    clean_q = query.strip()
    if len(clean_q) < 2:
        return None
    try:
        data = _get_json(GEOCODING_URL, {
            "name": clean_q, "count": 5, "language": "en", "format": "json"
        }, timeout)
        results = data.get("results") or []
        if not results:
            return None
        pk_matches = [r for r in results if r.get("country_code") == "PK"]
        best = pk_matches[0] if pk_matches else results[0]
        label = best.get("name", clean_q.title())
        region = best.get("admin1") or best.get("country") or ""
        display = f"{label}, {region}" if region else label
        return {
            "name": display,
            "lat": float(best["latitude"]),
            "lon": float(best["longitude"]),
            "code": _make_code(label),
        }
    except Exception:  # noqa: BLE001
        return None


def fetch_live(city: str, coords: dict, timeout: float = 10.0,
               past_days: int = 3, forecast_days: int = 2) -> tuple[pd.DataFrame, dict, str]:
    """Download hourly and current air-quality + weather data from Open-Meteo."""
    common = {
        "latitude": coords["lat"],
        "longitude": coords["lon"],
        "timezone": TIMEZONE,
        "past_days": past_days,
        "forecast_days": forecast_days,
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
        raise ValueError("Incomplete response received from Open-Meteo.")

    aq_df = pd.DataFrame(aq["hourly"])
    wx_df = pd.DataFrame(wx["hourly"])
    merged = aq_df.merge(wx_df, on="time", how="inner")
    if merged.empty:
        raise ValueError("No overlapping hourly records found.")

    merged = merged.rename(columns={
        "time": "timestamp",
        "temperature_2m": "temperature",
        "wind_speed_10m": "wind_speed",
    })
    merged.insert(0, "station_id", station_id_for(city, coords))
    for col in FRAME_COLUMNS:
        if col not in merged.columns:
            merged[col] = np.nan
    frame = merged[FRAME_COLUMNS].copy()

    current = {}
    current.update(aq.get("current", {}) or {})
    current.update(wx.get("current", {}) or {})
    now_iso = str(
        current.get("time") or datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%dT%H:%M")
    )
    return frame, current, now_iso


def fetch_leaderboard(timeout: float = 8.0) -> list[dict]:
    """
    Fetch current PM2.5 for major Pakistani cities in a single batch API call.
    Returns list of dicts sorted from highest PM2.5 (worst) to lowest (cleanest).
    """
    lats = ",".join(str(CITIES[c]["lat"]) for c in LEADERBOARD_CITIES)
    lons = ",".join(str(CITIES[c]["lon"]) for c in LEADERBOARD_CITIES)
    try:
        resp = requests.get(AIR_QUALITY_URL, params={
            "latitude": lats,
            "longitude": lons,
            "current": "pm2_5,pm10",
            "timezone": TIMEZONE,
        }, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        items = payload if isinstance(payload, list) else [payload]
        rows = []
        for city_name, item in zip(LEADERBOARD_CITIES, items):
            cur = item.get("current") or {}
            pm25 = cur.get("pm2_5")
            pm10 = cur.get("pm10")
            if pm25 is not None and np.isfinite(float(pm25)):
                rows.append({
                    "City": city_name,
                    "PM2.5 (µg/m³)": round(float(pm25), 1),
                    "PM10 (µg/m³)": round(float(pm10), 1) if pm10 is not None else np.nan,
                })
        return sorted(rows, key=lambda r: r["PM2.5 (µg/m³)"], reverse=True)
    except Exception:  # noqa: BLE001
        return []


# --------------------------------------------------------------------------- #
# Offline Cache Layer
# --------------------------------------------------------------------------- #
def _read_cache_file() -> dict:
    try:
        with open(CACHE_JSON, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("cities"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"cities": {}}


def save_cache(city: str, frame: pd.DataFrame, current: dict,
               now_iso: str, coords: dict) -> str | None:
    """Persist fetched data locally so the dashboard works offline."""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        store = _read_cache_file()
        store["cities"][city] = {
            "fetched_at": datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d %H:%M"),
            "now": now_iso,
            "lat": coords["lat"],
            "lon": coords["lon"],
            "current": current,
            "hourly": frame.where(frame.notna(), None).to_dict(orient="records"),
        }
        tmp = CACHE_JSON + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(store, fh)
        os.replace(tmp, CACHE_JSON)

        parts = []
        for name, entry in store["cities"].items():
            part = pd.DataFrame(entry.get("hourly", []))
            if not part.empty:
                part.insert(0, "city", name)
                parts.append(part)
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(CACHE_CSV, index=False)
        return None
    except Exception as exc:  # noqa: BLE001
        return f"Cache save skipped ({exc.__class__.__name__})."


def load_cache(city: str) -> tuple[pd.DataFrame, dict, str, str, dict] | None:
    """Load saved city data from disk if available."""
    try:
        entry = _read_cache_file()["cities"].get(city)
        if not entry or not entry.get("hourly"):
            return None
        frame = pd.DataFrame(entry["hourly"])
        for col in FRAME_COLUMNS:
            if col not in frame.columns:
                frame[col] = np.nan
        coords = {
            "lat": float(entry.get("lat", CITIES.get(city, {}).get("lat", 29.3956))),
            "lon": float(entry.get("lon", CITIES.get(city, {}).get("lon", 71.6836))),
        }
        return (
            frame[FRAME_COLUMNS].copy(),
            entry.get("current", {}) or {},
            str(entry.get("now", "")),
            str(entry.get("fetched_at", "")),
            coords,
        )
    except Exception:  # noqa: BLE001
        return None


def demo_series(city: str, custom_info: dict | None = None,
                past_hours: int = 72, future_hours: int = 48) -> tuple[pd.DataFrame, str]:
    """Generate realistic offline sample data when neither Wi-Fi nor cache exists."""
    rng = np.random.default_rng(sum(map(ord, city)))
    now = datetime.now(ZoneInfo(TIMEZONE)).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    idx = pd.date_range(end=now, periods=past_hours + 1, freq="h").append(
        pd.date_range(start=now + pd.Timedelta(hours=1), periods=future_hours, freq="h")
    )
    hours = idx.hour.to_numpy()
    base = _DEMO_BASE_PM25.get(city, 110)

    wind = np.clip(5 + 4 * np.sin(2 * np.pi * (hours - 9) / 24) + rng.normal(0, 1.5, idx.size), 0.5, None)
    temp = 15 + 7 * np.sin(2 * np.pi * (hours - 9) / 24) + rng.normal(0, 0.8, idx.size)
    diurnal = 1 + 0.45 * np.cos(2 * np.pi * (hours - 5) / 24)
    pm25 = base * diurnal * np.exp(-0.06 * (wind - 5)) * rng.lognormal(0, 0.12, idx.size)
    pm10 = pm25 * rng.uniform(1.6, 2.1, idx.size)
    dust = np.clip(rng.normal(12, 5, idx.size) + 0.05 * wind * 10, 0, None)

    frame = pd.DataFrame({
        "station_id": station_id_for(city, custom_info),
        "timestamp": idx.strftime("%Y-%m-%dT%H:%M"),
        "pm2_5": pm25.round(1),
        "pm10": pm10.round(1),
        "dust": dust.round(1),
        "wind_speed": wind.round(1),
        "temperature": temp.round(1),
    })[FRAME_COLUMNS]
    return frame, now.strftime("%Y-%m-%dT%H:%M")


# --------------------------------------------------------------------------- #
# Main Public Entry Point
# --------------------------------------------------------------------------- #
def get_live_data(city: str, use_live: bool = True, custom_coords: dict | None = None,
                  timeout: float = 10.0) -> LiveResult:
    """
    Fetch live air-quality and weather data for any supported or searched city,
    with automatic fallback to local cache or sample mode.
    """
    coords = custom_coords or CITIES.get(city) or CITIES["Bahawalpur"]
    reason = "Live internet updates are switched off in the sidebar."

    if use_live:
        try:
            frame, current, now_iso = fetch_live(city, coords, timeout=timeout)
            cache_err = save_cache(city, frame, current, now_iso, coords)
            msg = f"Showing real-time air quality and weather updates for {city}."
            if cache_err:
                msg += f" ({cache_err})"
            return LiveResult(
                city=city,
                frame=frame,
                mode="live",
                message=msg,
                now=now_iso,
                lat=coords["lat"],
                lon=coords["lon"],
                fetched_at=datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d %H:%M"),
                current=current,
            )
        except requests.exceptions.Timeout:
            reason = "The weather server took too long to respond."
        except requests.exceptions.ConnectionError:
            reason = "No active internet connection detected."
        except requests.exceptions.RequestException:
            reason = "Unable to reach the live air-quality server."
        except Exception:  # noqa: BLE001
            reason = "Received incomplete data from the server."

    cached = load_cache(city)
    if cached is not None:
        frame, current, now_iso, fetched_at, saved_coords = cached
        return LiveResult(
            city=city,
            frame=frame,
            mode="cache",
            message=f"{reason} Displaying saved offline data from {fetched_at or 'earlier'}.",
            now=now_iso or str(frame["timestamp"].iloc[-1]),
            lat=saved_coords["lat"],
            lon=saved_coords["lon"],
            fetched_at=fetched_at,
            current=current,
        )

    frame, now_iso = demo_series(city, coords)
    return LiveResult(
        city=city,
        frame=frame,
        mode="demo",
        message=f"{reason} No saved data found yet, so sample readings are shown. Connect online once to save live data.",
        now=now_iso,
        lat=coords["lat"],
        lon=coords["lon"],
        fetched_at="",
        current={},
    )