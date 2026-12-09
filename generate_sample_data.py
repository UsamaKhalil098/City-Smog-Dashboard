from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# EnviroCast — Synthetic TEST/SAMPLE Dataset Generator
# NOTE: Yeh sirf TEST/SAMPLE data banata hai; isay kabhi real API ya physical sensor reading na samjhein.

PKT_TZ = ZoneInfo("Asia/Karachi")
BASE_DIR = Path(__file__).resolve().parent

DEFAULT_COMBINED_SAMPLE_CSV = BASE_DIR / "sample_smog_logs.csv"
DEFAULT_WEATHER_SAMPLE_CSV = BASE_DIR / "sample_weather_test.csv"
DEFAULT_SMOG_SAMPLE_CSV = BASE_DIR / "sample_smog_test.csv"

PROTECTED_LIVE_FILES: set[str] = {
    "airguard_5min_history.csv",
    "live_api_cache.csv",
    "smog_advisor.db",
}

STATION_PROFILES: list[dict[str, Any]] = [
    {"station_id": "STN-BWP-001", "city": "Bahawalpur", "province": "Punjab", "lat": 29.3956, "lon": 71.6836, "base_pm25": 68.0},
    {"station_id": "STN-LHR-001", "city": "Lahore", "province": "Punjab", "lat": 31.5204, "lon": 74.3587, "base_pm25": 165.0},
    {"station_id": "STN-MUL-001", "city": "Multan", "province": "Punjab", "lat": 30.1575, "lon": 71.5249, "base_pm25": 122.0},
    {"station_id": "STN-ISB-001", "city": "Islamabad", "province": "Islamabad Capital Territory", "lat": 33.6844, "lon": 73.0479, "base_pm25": 34.0},
    {"station_id": "STN-KHI-001", "city": "Karachi", "province": "Sindh", "lat": 24.8607, "lon": 67.0011, "base_pm25": 54.0},
]


def _pm25_to_test_aqi(pm25: float) -> float:
    """US-EPA PM2.5 breakpoint formula sy TEST/SAMPLE AQI value nikalta hai."""
    c = round(max(0.0, float(pm25)), 1)
    bands = [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ]
    for c_lo, c_hi, i_lo, i_hi in bands:
        if c_lo <= c <= c_hi:
            return round(((i_hi - i_lo) / (c_hi - c_lo)) * (c - c_lo) + i_lo, 1)
    if 12.0 < c < 12.1:
        return 50.5
    return 500.0


def _test_aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def _assert_safe_output_path(out_path: Path, overwrite_confirmed: bool = False) -> Path:
    """
    Existing historical/live CSV files ko overwrite hone sy bachata hai,
    aur existing file pr explicit confirmation mangta hai.
    """
    resolved = out_path.resolve()
    if resolved.name.lower() in PROTECTED_LIVE_FILES:
        raise ValueError(
            f"Safety block: '{resolved.name}' ek protected historical/live file hai. Isay sample data sy overwrite nahi kiya ja sakta."
        )
    if resolved.exists() and not overwrite_confirmed:
        raise FileExistsError(
            f"File '{resolved}' pehle sy mojood hai. Overwrite krne k liye explicit confirmation (--confirm-overwrite / overwrite_confirmed=True) zaroori hai."
        )
    return resolved


def generate_weather_test_dataset(
    rows_per_city: int = 48,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    Alag Weather TEST/SAMPLE dataset banata hai (sirf weather metrics, koi AQI/PM2.5 nahi).
    """
    rng = np.random.default_rng(seed)
    end_pkt = datetime.now(PKT_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    records: list[dict[str, Any]] = []

    weather_scenarios = [
        (0, "Clear Sky", 0.0),
        (2, "Partly Cloudy", 0.0),
        (3, "Overcast", 0.0),
        (45, "Fog", 0.0),
        (61, "Slight Rain", 2.4),
        (95, "Thunderstorm", 8.5),
    ]

    for prof in STATION_PROFILES:
        idx = pd.date_range(end=end_pkt, periods=max(12, int(rows_per_city)), freq="h")
        for step, ts in enumerate(idx):
            hr = ts.hour
            temp_c = round(float(np.clip(21.0 - 6.0 * np.cos((hr - 14.0) * 2.0 * np.pi / 24.0) + rng.normal(0.0, 1.3), 4.0, 42.0)), 1)
            feels_c = round(temp_c - 1.1, 1)
            hum_pct = round(float(np.clip(58.0 + 18.0 * np.cos((hr - 5.0) * 2.0 * np.pi / 24.0) + rng.normal(0.0, 4.5), 18.0, 96.0)), 0)
            wind_kmh = round(float(np.clip(10.5 - 3.5 * np.cos((hr - 14.0) * 2.0 * np.pi / 24.0) + rng.normal(0.0, 2.0), 1.5, 42.0)), 1)
            wind_dir = round(float(rng.uniform(0.0, 360.0)), 0)
            gusts_kmh = round(wind_kmh * 1.35, 1)

            scen_code, scen_desc, base_rain = weather_scenarios[(step + len(prof["city"])) % len(weather_scenarios)]
            precip_mm = round(float(base_rain + (rng.uniform(0.0, 1.5) if base_rain > 0 else 0.0)), 1)
            cloud_pct = 90.0 if scen_code in {3, 45, 61, 95} else (45.0 if scen_code == 2 else 10.0)

            records.append({
                "dataset_label": "TEST/SAMPLE - SYNTHETIC WEATHER",
                "data_origin": "TEST/SAMPLE Synthetic Dataset",
                "data_source": "TEST/SAMPLE Generator (Not Real API)",
                "station_id": prof["station_id"],
                "city": prof["city"],
                "province": prof["province"],
                "latitude": prof["lat"],
                "longitude": prof["lon"],
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_pkt": ts.strftime("%Y-%m-%d %H:%M:%S PKT"),
                "temperature": temp_c,
                "temperature_unit": "°C",
                "apparent_temperature": feels_c,
                "humidity": hum_pct,
                "humidity_unit": "%",
                "wind_speed": wind_kmh,
                "wind_speed_unit": "km/h",
                "wind_direction": wind_dir,
                "wind_gusts": gusts_kmh,
                "precipitation": precip_mm,
                "precipitation_unit": "mm",
                "cloud_cover": cloud_pct,
                "weather_code": scen_code,
                "weather_condition": scen_desc,
            })

    return pd.DataFrame(records)


def generate_smog_test_dataset(
    rows_per_city: int = 48,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    Alag Air Quality / Smog TEST/SAMPLE dataset banata hai (Good sy Hazardous tak categories k sath).
    Weather metrics mix nahi krta.
    """
    rng = np.random.default_rng(seed + 99)
    end_pkt = datetime.now(PKT_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    records: list[dict[str, Any]] = []

    # Har city mn different AQI/PM2.5 bands cover krne k liye controlled multipliers
    band_targets_pm25 = [9.5, 24.0, 46.0, 95.0, 185.0, 285.0]

    for c_idx, prof in enumerate(STATION_PROFILES):
        idx = pd.date_range(end=end_pkt, periods=max(12, int(rows_per_city)), freq="h")
        for step, ts in enumerate(idx):
            hr = ts.hour
            diurnal = 0.78 + 0.35 * np.cos((hr - 6.0) * 2.0 * np.pi / 24.0)
            if step < len(band_targets_pm25):
                pm25 = round(float(band_targets_pm25[(step + c_idx) % len(band_targets_pm25)] + rng.uniform(-1.5, 1.5)), 1)
            else:
                pm25 = round(float(np.clip(prof["base_pm25"] * diurnal + rng.normal(0.0, 12.0), 6.0, 340.0)), 1)

            pm10 = round(float(np.clip(pm25 * 1.62 + rng.uniform(4.0, 18.0), 10.0, 560.0)), 1)
            dust = round(float(np.clip(pm10 * 0.42 + rng.uniform(1.0, 10.0), 2.0, 260.0)), 1)
            us_aqi = _pm25_to_test_aqi(pm25)
            eu_aqi = round(float(np.clip(pm25 * 1.32, 10.0, 350.0)), 1)
            cat = _test_aqi_category(us_aqi)

            records.append({
                "dataset_label": "TEST/SAMPLE - SYNTHETIC AIR QUALITY",
                "data_origin": "TEST/SAMPLE Synthetic Dataset",
                "data_source": "TEST/SAMPLE Generator (Not Real API)",
                "station_id": prof["station_id"],
                "city": prof["city"],
                "province": prof["province"],
                "latitude": prof["lat"],
                "longitude": prof["lon"],
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_pkt": ts.strftime("%Y-%m-%d %H:%M:%S PKT"),
                "us_aqi": us_aqi,
                "aqi_scale": "US-EPA AQI (0-500)",
                "aqi_category": cat,
                "european_aqi": eu_aqi,
                "pm2_5": pm25,
                "pm2_5_unit": "µg/m³",
                "pm10": pm10,
                "pm10_unit": "µg/m³",
                "dust": dust,
                "dust_unit": "µg/m³",
            })

    return pd.DataFrame(records)


def generate_messy_sample_logs(
    n_rows: int = 350,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Existing compatibility helper: data_cleaner.clean_air_data() ko test krne k liye
    intentionally messy TEST/SAMPLE rows (duplicates, stuck sensor, spikes, invalid rows) banata hai.
    """
    wx_df = generate_weather_test_dataset(rows_per_city=max(24, n_rows // len(STATION_PROFILES)), seed=seed)
    aq_df = generate_smog_test_dataset(rows_per_city=max(24, n_rows // len(STATION_PROFILES)), seed=seed)

    merged = pd.merge(
        aq_df[["station_id", "city", "province", "latitude", "longitude", "timestamp", "timestamp_pkt", "us_aqi", "pm2_5", "pm10", "dust"]],
        wx_df[["station_id", "timestamp", "temperature", "humidity", "wind_speed", "precipitation"]],
        on=["station_id", "timestamp"],
        how="inner",
    ).head(max(30, int(n_rows))).copy()

    merged["dataset_label"] = "TEST/SAMPLE - MESSY CLEANER BENCHMARK"
    merged["data_origin"] = "TEST/SAMPLE Synthetic Dataset"
    merged["data_source"] = "TEST/SAMPLE Messy Benchmark (Not Real API)"

    # Intentional data-quality anomalies for data_cleaner testing
    if len(merged) >= 25:
        # 1. Stuck sensor run (8 identical consecutive PM2.5 rows)
        merged.loc[5:12, "pm2_5"] = 88.8
        # 2. Duplicate rows
        dups = merged.iloc[15:18].copy()
        merged = pd.concat([merged, dups], ignore_index=True)
        # 3. Invalid station_id and invalid timestamp rows
        bad_row_1 = merged.iloc[0].copy()
        bad_row_1["station_id"] = "INVALID-STN"
        bad_row_2 = merged.iloc[1].copy()
        bad_row_2["timestamp"] = "not-a-timestamp"
        merged = pd.concat([merged, pd.DataFrame([bad_row_1, bad_row_2])], ignore_index=True)

    return merged


def write_sample_datasets(
    combined_path: Path = DEFAULT_COMBINED_SAMPLE_CSV,
    weather_path: Path = DEFAULT_WEATHER_SAMPLE_CSV,
    smog_path: Path = DEFAULT_SMOG_SAMPLE_CSV,
    overwrite_confirmed: bool = False,
) -> dict[str, str]:
    """
    Separate Weather TEST/SAMPLE CSV, separate Smog TEST/SAMPLE CSV, aur messy cleaner CSV likhta hai.
    Bina explicit confirmation k existing files overwrite nahi krta.
    """
    c_target = _assert_safe_output_path(Path(combined_path), overwrite_confirmed=overwrite_confirmed)
    w_target = _assert_safe_output_path(Path(weather_path), overwrite_confirmed=overwrite_confirmed)
    s_target = _assert_safe_output_path(Path(smog_path), overwrite_confirmed=overwrite_confirmed)

    wx_df = generate_weather_test_dataset()
    smog_df = generate_smog_test_dataset()
    messy_df = generate_messy_sample_logs()

    w_target.parent.mkdir(parents=True, exist_ok=True)
    wx_df.to_csv(w_target, index=False)
    smog_df.to_csv(s_target, index=False)
    messy_df.to_csv(c_target, index=False)

    return {
        "weather_test_csv": str(w_target),
        "smog_test_csv": str(s_target),
        "messy_sample_csv": str(c_target),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EnviroCast — Generate clearly labelled TEST/SAMPLE Weather & Smog CSV files."
    )
    parser.add_argument(
        "--confirm-overwrite",
        action="store_true",
        help="Explicit confirmation to overwrite existing sample CSV files (protected live files remain blocked).",
    )
    parser.add_argument("--weather-out", type=Path, default=DEFAULT_WEATHER_SAMPLE_CSV)
    parser.add_argument("--smog-out", type=Path, default=DEFAULT_SMOG_SAMPLE_CSV)
    parser.add_argument("--sample-out", type=Path, default=DEFAULT_COMBINED_SAMPLE_CSV)
    args = parser.parse_args()

    written = write_sample_datasets(
        combined_path=args.sample_out,
        weather_path=args.weather_out,
        smog_path=args.smog_out,
        overwrite_confirmed=bool(args.confirm_overwrite),
    )
    for key, path_str in written.items():
        print(f"[TEST/SAMPLE READY] {key}: {path_str}")


if __name__ == "__main__":
    main()