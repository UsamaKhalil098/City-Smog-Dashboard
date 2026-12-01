# 🌫️ City Smog, Air Quality & Outdoor Safety Advisor

CE-303 Computer Programming in Python – Complex Engineering Problem (Project 5)

An interactive Streamlit dashboard that tracks smog (PM2.5, PM10, dust) in Pakistani cities,
shows the safest outdoor hours, links smog spikes with low wind and cold-night temperature
inversions, and sizes indoor air purifiers with a "What-If" room calculator.

## Features

| Requirement | Where |
|---|---|
| Live API (Open-Meteo Air Quality + Weather, no key) | `api_client.py` |
| Offline cache `cache/live_api_cache.json` + `.csv`, automatic fallback, no tracebacks | `api_client.py` |
| Regex validation (`^STN-[A-Z]{3}-\d{3}$`, ISO timestamps) | `data_cleaner.py` |
| Pandas/NumPy cleaning: blanks, duplicates, bounds, stuck sensors, IQR/local spikes | `data_cleaner.py` |
| NumPy maths: moving average, peak ratio, wind/inversion correlation, safe windows, CADR/ACH | `analytics.py` |
| Matplotlib charts with WHO / NEQS limit lines and shaded safe windows | `visualizer.py` |
| **Data Health Box** (rows loaded / rejected / cleaned + 🟢 LIVE / 🟠 OFFLINE badge) | top of `app.py` |
| **What-If calculator** (room size, sealing, ACH, alarm limit → CADR, clean-up time, tier, guidance) | tab 3 |
| **CSV upload + download** of cleaned `.csv` and `.txt` report | tab 2 |
| 350-row messy sample dataset + generator | `sample_smog_logs.csv`, `generate_sample_data.py` |

## Project layout

```
smog_advisor/
├── app.py                  # Streamlit UI, CSS, tabs, session state
├── api_client.py           # Open-Meteo fetch + JSON/CSV cache + offline fallback
├── data_cleaner.py         # Regex validation + Pandas/NumPy cleaning + audit metrics
├── analytics.py            # NumPy engineering calculations, purifier model, report text
├── visualizer.py           # Matplotlib figures
├── generate_sample_data.py # Builds sample_smog_logs.csv (350 messy rows)
├── sample_smog_logs.csv
├── requirements.txt
├── .streamlit/config.toml  # light theme + 20 MB upload limit
└── cache/                  # created automatically on the first successful live fetch
```

## Run locally

```bash
# 1. (optional) virtual environment, Python 3.11+
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install
pip install -r requirements.txt

# 3. (optional) regenerate the messy sample data
python generate_sample_data.py

# 4. launch
streamlit run app.py
```

The app opens at http://localhost:8501.
Turn the Wi-Fi off (or switch off *Use live API* in the sidebar) to test the offline mode.

## Deploy free on Streamlit Community Cloud

```bash
git init
git add .
git commit -m "Smog advisor CEP"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **New app** → pick the repository, branch `main`, main file `app.py`.
3. **Deploy**. You get a public link for the demo.

Notes: the Cloud file system is temporary, so `cache/` is rebuilt after each restart. If the app
starts with no internet and no cache, it shows a clearly labelled synthetic demo series instead
of crashing.

## How the cleaning pipeline counts rows

```
total_raw_rows = invalid_regex_rows + duplicate_rows_removed
               + unrecoverable_rows_dropped + clean_valid_rows
```

`missing_or_spike_rows_fixed` is the number of *kept* rows in which at least one cell was blank,
out of physical bounds, part of a stuck-sensor run (≥ 6 identical readings) or a spike, and was
repaired by time interpolation (max 3-hour gaps).

## Engineering models (summary)

* **Status bands (PM2.5, µg/m³):** ≤ 35 safe (green) · 35–150 moderate/sensitive (amber) · > 150 hazardous smog (red).
  WHO 24 h guideline = 15; the Pakistan NEQS-based reference line = 35. Both are constants in
  `analytics.py` – verify them against the current official notification before citing them.
* **Inversion proxy:** surface-only: evening/night/morning hours with temperature ≤ 15 °C and wind ≤ 8 km/h.
* **Purifier sizing:** steady-state mass balance `C_in = P·a·C_out / (a + k + CADR/V)`.
  Required CADR = max(ACH × V, CADR needed to keep indoor PM2.5 ≤ alarm limit), plus a 20 % margin for
  filter ageing. Sealing quality sets infiltration `a` (0.2 / 0.5 / 1.0 per hour) and particle penetration `P`.
* Results are indicative engineering estimates, not medical advice.

## CSV format for uploads

Required columns (aliases such as `station`, `time`, `pm25` are accepted):
`station_id, timestamp, pm2_5` — optional: `pm10, dust, wind_speed, temperature`.
Station IDs must look like `STN-LHR-001`; timestamps must be ISO-8601 (`2026-11-26T14:00`).
A template can be downloaded from the CSV tab.

## Library comparison (for the report)

Streamlit was chosen over Gradio and Dash because it renders Matplotlib figures natively, has built-in
sliders, tabs, file upload/download widgets and session state with very little code, and deploys to
Streamlit Community Cloud straight from GitHub. Gradio is best for single-function ML demos; Dash gives
more layout control but needs callbacks and more boilerplate. Try a small test script in each library
for Phase 1 of the CEP so that you can describe your own comparison.
