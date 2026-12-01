"""
generate_sample_data.py
=======================
Creates ``sample_smog_logs.csv``: 350 rows of realistic, deliberately MESSY
multi-station Pakistani air-quality logs, used to test the cleaning pipeline.

Intentional flaws
-----------------
* blank / missing cells           * duplicate station+timestamp rows
* malformed station IDs           * malformed / impossible timestamps
* abnormal sensor spikes (and negative / impossible values)
* one stuck sensor (identical PM2.5 for 8 hours)

Run:  python generate_sample_data.py [--rows 350] [--seed 42] [--out sample_smog_logs.csv]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "sample_smog_logs.csv")

# station id, typical winter PM2.5 baseline (ug/m3)
STATIONS = [
    ("STN-BWP-001", 125), ("STN-LHR-001", 195), ("STN-LHR-004", 215),
    ("STN-MUL-001", 160), ("STN-FSD-001", 150),
]


def _base_frame(n_base: int, rng: np.random.Generator) -> pd.DataFrame:
    """Clean physical series for each station (hourly, winter conditions)."""
    per = [n_base // len(STATIONS) + (1 if i < n_base % len(STATIONS) else 0)
           for i in range(len(STATIONS))]
    start = pd.Timestamp("2026-11-26 00:00")
    frames = []
    for (stn, base), n in zip(STATIONS, per):
        idx = pd.date_range(start, periods=n, freq="h")
        h = idx.hour.to_numpy()
        # calm, cold nights/mornings trap smog; afternoon wind and warmth clear it
        wind = np.clip(4.5 + 4.0 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 1.4, n), 0.4, None)
        temp = 13.5 + 7.5 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 0.9, n)
        diurnal = 1 + 0.45 * np.cos(2 * np.pi * (h - 5) / 24)
        ar = np.zeros(n)
        for i in range(1, n):
            ar[i] = 0.85 * ar[i - 1] + rng.normal(0, 0.07)
        pm25 = base * diurnal * np.exp(-0.07 * (wind - 4.5)) * np.exp(ar)
        pm10 = pm25 * rng.uniform(1.6, 2.1, n)
        dust = np.clip(rng.normal(14, 5, n) + 1.2 * wind, 0, None)
        frames.append(pd.DataFrame({
            "station_id": stn, "timestamp": idx.strftime("%Y-%m-%dT%H:%M"),
            "pm2_5": pm25.round(1), "pm10": pm10.round(1), "dust": dust.round(1),
            "wind_speed": wind.round(1), "temperature": temp.round(1),
        }))
    return pd.concat(frames, ignore_index=True)


def generate(path: str = DEFAULT_PATH, n_rows: int = 350, seed: int = 42,
             n_dups: int = 8) -> pd.DataFrame:
    """Build the messy dataset, save it to ``path`` and return it."""
    rng = np.random.default_rng(seed)
    df = _base_frame(n_rows - n_dups, rng).astype({"pm2_5": object, "pm10": object,
                                                  "dust": object, "wind_speed": object,
                                                  "temperature": object})
    pool = list(rng.permutation(len(df)))

    def take(k: int) -> list[int]:
        return [pool.pop() for _ in range(k)]

    # 1) stuck sensor: 8 consecutive identical PM2.5 values on one station
    stuck_start = int(np.where(df["station_id"] == "STN-MUL-001")[0][30])
    stuck_idx = list(range(stuck_start, stuck_start + 8))
    df.loc[stuck_idx, "pm2_5"] = 123.4
    pool = [i for i in pool if i not in stuck_idx]

    # 2) blank cells (PM2.5 mostly, plus other columns)
    for i in take(14):
        df.loc[i, "pm2_5"] = np.nan
    for col in ("pm10", "dust", "wind_speed", "temperature"):
        for i in take(3):
            df.loc[i, col] = np.nan
    for i in take(2):
        df.loc[i, "wind_speed"] = "N/A"          # text in a numeric column

    # 3) malformed station IDs
    bad_ids = ["stn-lhr-001", "LHR-004", "STN-LHR-4", "STN_BWP_001", "STN-MU-001",
               "STN-FSD-0011", "", "Station 5", "STN-BWP-00A", " STN-XXX"]
    for i, bad in zip(take(len(bad_ids)), bad_ids):
        df.loc[i, "station_id"] = bad

    # 4) malformed timestamps
    bad_ts = ["2026-13-45 99:00", "yesterday", "05/12/2026 14:00", "2026-11-28T25:70", "", "NaT"]
    for i, bad in zip(take(len(bad_ts)), bad_ts):
        df.loc[i, "timestamp"] = bad

    # 5) abnormal spikes / impossible values
    spikes = [9999, -999, 2500, 1450, 820, 780, 1200, 9999]
    for i, s in zip(take(len(spikes)), spikes):
        df.loc[i, "pm2_5"] = s

    # 6) exact duplicate rows (inserted right after the original)
    dup_sources = sorted(take(n_dups))
    rows = []
    for i in range(len(df)):
        rows.append(df.iloc[i])
        if i in dup_sources:
            rows.append(df.iloc[i].copy())
    out = pd.DataFrame(rows).reset_index(drop=True)

    out.to_csv(path, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the messy sample smog dataset.")
    ap.add_argument("--rows", type=int, default=350)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=DEFAULT_PATH)
    args = ap.parse_args()
    df = generate(args.out, args.rows, args.seed)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
