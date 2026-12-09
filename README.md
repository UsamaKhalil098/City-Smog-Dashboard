# EnviroCast — Check the Air Before You Step Out

An interactive **Streamlit** environmental monitoring, air-quality intelligence, and weather forecasting platform for Pakistan.

## Brand & Custom Logo

- **Brand Name**: `EnviroCast`
- **Tagline**: `Check the Air Before You Step Out`
- **Logo Location**: Place your custom logo at `assets/envirocast_logo.png` (or `assets/logo.png`). If no file is placed in `assets/`, the built-in shield + wind waves + leaf emblem renders automatically.

## Architecture & Modules

| Module | Responsibility |
|---|---|
| `app.py` | 6-page Streamlit dashboard (`Overview`, `Weather Forecast`, `Smog Forecast`, `Pakistan Map`, `Analytics`, `Outdoor Safety & Data Management`), sidebar smart search, geolocation, and session state |
| `api_client.py` | Independent Open-Meteo Weather, Air Quality, and Geocoding clients, IP location detection, JSON/CSV cache with offline fallback, 5-minute background logger, and SQLite (`smog_advisor.db`) persistence |
| `data_cleaner.py` | PKT timestamp standardization, regex station ID validation, deduplication, physical bounds enforcement (never turns missing values into `0`), per-station stuck-sensor/IQR outlier flagging, and per-station short-gap interpolation |
| `analytics.py` | US-EPA AQI (0–500) with PM2.5 breakpoint fallback, current-hour PKT summary metrics, temporal resampling (`H`/`D`/`W`/`ME`), non-causal Pearson correlations, outdoor activity advisories, purifier CADR calculator, and `.txt`/`.pdf` reports |
| `visualizer.py` | Independent Plotly time-series charts, weather/smog forecast HTML cards, interactive Pakistan map (`go.Scattermap` + `go.Scattergeo` fallback), and Matplotlib scatter/decay figures |
| `generate_sample_data.py` | Protected synthetic `TEST/SAMPLE` CSV generator with overwrite guards |
| `test_suite.py` | Automated `unittest` + Streamlit `AppTest` verification suite |

## Key Features

- **Separate Weather & Smog APIs**: Independent Open-Meteo Weather and Air Quality forecasts (`7`/`15`-day weather, `7`-day smog, and 24-hour hourly views) with dedicated weather and pollution visual indicators.
- **Data Integrity**: Missing values are preserved as `None`/`NaN` (`N/A` in UI), current KPI cards select the latest observation at or before current PKT time (`<= now_pkt`), and correlations explicitly remain non-causal.
- **Interactive Pakistan Map**: 22 Pakistani cities with province filtering, `All Pakistan` / `My City` / `Select City` modes, a 10 km geographical radius boundary, and an offline-friendly `Scattergeo` fallback.
- **Logging & Safe Data Management**: 5-minute background snapshots logged to `airguard_5min_history.csv` and `smog_advisor.db`, station CSV upload/validation with SQLite persistence (`historical_uploads`), and safe time-window deletion with automatic backups in `cache/backups/`.

## Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated tests
python -m unittest test_suite.py -v

# 3. Launch dashboard
streamlit run app.py
```

The app opens at `http://localhost:8501`. Toggle **Live API Polling** off in the sidebar to test offline cache and labeled synthetic fallback modes.
