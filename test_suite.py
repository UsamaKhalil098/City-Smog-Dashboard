from __future__ import annotations

from datetime import datetime, timedelta
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import analytics
import api_client
import data_cleaner
import visualizer


class SmartCityTests(unittest.TestCase):
    def test_pm25_to_aqi_and_missing_safety(self) -> None:
        self.assertEqual(analytics.pm25_to_us_aqi(0.0), 0.0)
        self.assertEqual(analytics.pm25_to_us_aqi(12.0), 50.0)
        self.assertIsNone(analytics.pm25_to_us_aqi(None))
        self.assertIsNone(analytics.pm25_to_us_aqi(float("nan")))
        cls_na = analytics.classify_aqi(None, None)
        self.assertEqual(cls_na["category"], "Data Unavailable")
        self.assertIsNone(cls_na["aqi"])

    def test_current_hour_selection_in_analytics_and_api_client(self) -> None:
        now_naive = datetime.now(api_client.PKT_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        ts_list = [now_naive - timedelta(hours=2), now_naive, now_naive + timedelta(hours=48)]
        df = pd.DataFrame({
            "timestamp": ts_list,
            "pm2_5": [20.0, 80.0, 250.0],
            "pm10": [30.0, 110.0, 320.0],
            "us_aqi": [68.0, 164.0, 300.0],
            "temperature": [15.0, 22.5, 35.0],
            "humidity": [70.0, 55.0, 25.0],
            "wind_speed": [8.0, 12.0, 3.0],
        })
        row = api_client._pick_current_row(df)
        self.assertEqual(float(row["pm2_5"]), 80.0)

        smog_s = analytics.summarize_smog_metrics(df)
        wx_s = analytics.summarize_weather_metrics(df)
        self.assertEqual(smog_s["pm25_latest"], 80.0)
        self.assertEqual(smog_s["latest_aqi"], 164.0)
        self.assertEqual(wx_s["temp_latest_c"], 22.5)
        self.assertEqual(wx_s["wind_latest_kmh"], 12.0)

    def test_fetch_smog_and_weather_forecast_mocked(self) -> None:
        now_naive = datetime.now(api_client.PKT_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        hours = [(now_naive + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(48)]
        days = [(now_naive + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(7)]

        smog_payload = {
            "current": {"time": hours[0], "pm2_5": 65.0, "pm10": 95.0, "dust": 12.0, "us_aqi": 156, "european_aqi": 90},
            "hourly": {
                "time": hours,
                "pm2_5": [65.0] * 48,
                "pm10": [95.0] * 48,
                "dust": [12.0] * 48,
                "us_aqi": [156] * 48,
                "european_aqi": [90] * 48,
            },
        }
        wx_payload = {
            "current": {
                "time": hours[0], "temperature_2m": 21.0, "apparent_temperature": 20.0,
                "relative_humidity_2m": 55, "wind_speed_10m": 8.0, "wind_direction_10m": 120,
                "wind_gusts_10m": 12.0, "precipitation": 0.0, "cloud_cover": 15,
                "visibility": 6000, "uv_index": 3.2, "weather_code": 1,
            },
            "hourly": {
                "time": hours, "temperature_2m": [21.0] * 48, "apparent_temperature": [20.0] * 48,
                "relative_humidity_2m": [55] * 48, "wind_speed_10m": [8.0] * 48,
                "wind_direction_10m": [120] * 48, "wind_gusts_10m": [12.0] * 48,
                "precipitation_probability": [10] * 48, "precipitation": [0.0] * 48,
                "cloud_cover": [15] * 48, "visibility": [6000] * 48, "uv_index": [3.2] * 48,
                "weather_code": [1] * 48,
            },
            "daily": {
                "time": days, "weather_code": [1] * 7, "temperature_2m_max": [24.0] * 7,
                "temperature_2m_min": [12.0] * 7, "precipitation_probability_max": [10] * 7,
                "precipitation_sum": [0.0] * 7, "wind_speed_10m_max": [14.0] * 7,
                "sunrise": [f"{d}T06:45" for d in days], "sunset": [f"{d}T17:15" for d in days],
            },
        }

        def _fake_get(url: str, params: dict, timeout: float):
            resp = MagicMock()
            resp.status_code = 200
            resp.raise_for_status = MagicMock()
            resp.json.return_value = smog_payload if "air-quality" in url else wx_payload
            return resp

        with tempfile.TemporaryDirectory() as td:
            orig_cache_dir, orig_cache_json = api_client.CACHE_DIR, api_client.CACHE_JSON
            api_client.CACHE_DIR = Path(td)
            api_client.CACHE_JSON = Path(td) / "cache.json"
            try:
                with patch("api_client.requests.get", side_effect=_fake_get):
                    s_res = api_client.fetch_smog_forecast("Lahore", 31.5204, 74.3587, forecast_days=7, use_live=True)
                    w_res = api_client.fetch_weather_forecast("Lahore", 31.5204, 74.3587, forecast_days=7, use_live=True)
                self.assertEqual(s_res.mode, "live")
                self.assertEqual(s_res.current["us_aqi"], 156.0)
                self.assertGreaterEqual(len(s_res.hourly_24h), 1)
                self.assertEqual(w_res.mode, "live")
                self.assertEqual(w_res.current["visibility_m"], 6000.0)
                self.assertEqual(w_res.current["uv_index"], 3.2)

                # Offline load from cache
                s_cached = api_client.fetch_smog_forecast("Lahore", 31.5204, 74.3587, forecast_days=7, use_live=False)
                self.assertEqual(s_cached.mode, "cached")
            finally:
                api_client.CACHE_DIR, api_client.CACHE_JSON = orig_cache_dir, orig_cache_json

    def test_db_schema_uploads_and_safe_delete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_db, orig_csv, orig_cache = api_client.DB_PATH, api_client.AUTO_LOG_CSV, api_client.CACHE_DIR
            api_client.CACHE_DIR = Path(td) / "cache"
            api_client.DB_PATH = Path(td) / "test.db"
            api_client.AUTO_LOG_CSV = Path(td) / "hist.csv"
            try:
                api_client.init_db()
                conn = sqlite3.connect(api_client.DB_PATH)
                try:
                    cols = [r[1] for r in conn.execute("PRAGMA table_info(logged_observations)").fetchall()]
                    self.assertEqual(len(cols), 25)
                finally:
                    conn.close()

                up_df = pd.DataFrame([{
                    "station_id": "STN-BWP-001", "city": "Bahawalpur",
                    "timestamp_pkt": "2026-12-04 09:00:00 PKT",
                    "pm2_5": 110.0, "pm10": 140.0, "dust": 8.0,
                    "wind_speed": 6.0, "temperature": 17.0, "humidity": 65.0,
                    "stuck_sensor_flag": False, "iqr_outlier_flag": False,
                }])
                self.assertEqual(api_client.save_uploaded_records("batch.csv", up_df), 1)
                self.assertEqual(len(api_client.load_uploaded_records()), 1)

                # Seed 3 logged rows across cities/provinces/AQI tiers and test window + selective record_id delete
                pd.DataFrame([
                    {"record_id": "R1", "timestamp_pkt": "2026-12-04 08:00:00 PKT", "city_name": "Lahore", "province": "Punjab", "aqi": 185},
                    {"record_id": "R2", "timestamp_pkt": "2026-12-04 09:00:00 PKT", "city_name": "Lahore", "province": "Punjab", "aqi": 170},
                    {"record_id": "R3", "timestamp_pkt": "2026-12-04 09:00:00 PKT", "city_name": "Islamabad", "province": "Islamabad Capital Territory", "aqi": 40},
                ]).to_csv(api_client.AUTO_LOG_CSV, index=False)
                self.assertEqual(api_client.LOG_RETENTION_DAYS, 30)
                deleted, total_before, bpath = api_client.delete_logged_records(
                    start_pkt=datetime(2026, 12, 4, 8, 30),
                    end_pkt=datetime(2026, 12, 4, 9, 30),
                    delete_all=False,
                )
                self.assertEqual((deleted, total_before), (2, 3))
                self.assertTrue(Path(bpath).exists())
                self.assertEqual(len(pd.read_csv(api_client.AUTO_LOG_CSV)), 1)

                # Surgical deletion by record_ids keeps rows outside selection untouched
                pd.DataFrame([
                    {"record_id": "KEEP-1", "timestamp_pkt": "2026-12-04 08:00:00 PKT", "city_name": "Islamabad", "province": "Islamabad Capital Territory", "aqi": 35},
                    {"record_id": "DEL-2", "timestamp_pkt": "2026-12-04 09:00:00 PKT", "city_name": "Lahore", "province": "Punjab", "aqi": 190},
                ]).to_csv(api_client.AUTO_LOG_CSV, index=False)
                d_sel, tot_sel, b_sel = api_client.delete_logged_records(record_ids=["DEL-2"])
                self.assertEqual((d_sel, tot_sel), (1, 2))
                self.assertTrue(Path(b_sel).exists())
                rem_df = pd.read_csv(api_client.AUTO_LOG_CSV)
                self.assertEqual(rem_df["record_id"].tolist(), ["KEEP-1"])

                # Deleted rows move to persistent Bin/Trash and can be restored cleanly without duplicates
                trash_now = api_client.load_trash_records()
                self.assertIn("DEL-2", trash_now["record_id"].tolist())
                self.assertIn("deleted_at_pkt", trash_now.columns)

                rest_cnt, rem_bin = api_client.restore_trash_records(record_ids=["DEL-2"])
                self.assertEqual(rest_cnt, 1)
                self.assertIn("DEL-2", pd.read_csv(api_client.AUTO_LOG_CSV)["record_id"].tolist())
                self.assertNotIn("DEL-2", api_client.load_trash_records().get("record_id", pd.Series(dtype=str)).tolist())

                # Empty Bin removes remaining trash permanently
                rm_cnt, left_cnt = api_client.empty_trash_records(delete_all=True)
                self.assertEqual(rm_cnt, rem_bin)
                self.assertEqual(left_cnt, 0)
                self.assertTrue(api_client.load_trash_records().empty)
            finally:
                api_client.DB_PATH, api_client.AUTO_LOG_CSV, api_client.CACHE_DIR = orig_db, orig_csv, orig_cache

    def test_cleaner_and_visualizer_outputs(self) -> None:
        sample = pd.read_csv("sample_smog_logs.csv")
        clean_df, rej_df, aud = data_cleaner.prepare_uploaded_csv(sample, batch_name="sample_smog_logs.csv")
        self.assertGreater(aud.accepted_rows, 300)
        self.assertGreaterEqual(aud.rejected_rows, 1)
        self.assertGreaterEqual(aud.stuck_sensor_flagged, 6)

        fig_aqi = visualizer.smog_aqi_chart(clean_df.head(24))
        fig_wx = visualizer.weather_temperature_chart(clean_df.head(24))
        self.assertGreaterEqual(len(fig_aqi.data), 1)
        self.assertGreaterEqual(len(fig_wx.data), 1)

        snap = pd.DataFrame([{
            "City": "Lahore", "Province": "Punjab", "lat": 31.5204, "lon": 74.3587,
            "US AQI": 210, "PM2.5 (µg/m³)": 160.0, "PM10 (µg/m³)": 190.0,
            "Temp (°C)": 15.0, "Wind (km/h)": 4.0, "Data Source": "Test", "Updated (PKT)": "2026-12-04 09:00 PKT",
        }])
        self.assertGreaterEqual(len(visualizer.plotly_pakistan_map(snap, use_fallback_geo=False).data), 2)
        self.assertGreaterEqual(len(visualizer.plotly_pakistan_map(snap, use_fallback_geo=True).data), 2)
        self.assertGreater(len(visualizer.matplotlib_correlation_png(clean_df)), 100)
        self.assertGreater(len(visualizer.matplotlib_purifier_decay_png(60.0, 240.0)), 100)
        pdf_chart = visualizer.matplotlib_pdf_trend_chart_png(clean_df.head(48), city="Lahore")
        self.assertTrue(pdf_chart.startswith(b"\x89PNG"))
        self.assertGreater(len(pdf_chart), 10000)

        # Verify executive Platypus multi-section PDF with embedded chart + backward-compatible 4-arg call
        s_stats = analytics.summarize_smog_metrics(clean_df.head(48))
        w_stats = analytics.summarize_weather_metrics(clean_df.head(48))
        corrs = analytics.weather_pollution_correlations(clean_df.head(48))
        pdf_full = analytics.build_summary_report_pdf(
            "Lahore",
            s_stats,
            w_stats,
            fetched_pkt="05 Dec 2026, 12:30 PM PKT",
            province="Punjab",
            source_label="Open-Meteo Model Estimate",
            df=clean_df.head(48),
            audit=aud,
            correlations=corrs,
            chart_png_bytes=pdf_chart,
        )
        self.assertTrue(pdf_full.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_full), 25000)

        pdf_compat = analytics.build_summary_report_pdf("Islamabad", s_stats, w_stats, "2026-12-05 12:30 PKT")
        self.assertTrue(pdf_compat.startswith(b"%PDF-"))

        # Verify HTML forecast cards have no leading indentation that Markdown turns into code blocks
        wx_daily_html = visualizer.build_seven_day_weather_cards_html(pd.DataFrame([
            {"day_name": "Fri", "date_label": "2026-12-04", "weather_code": 1, "temperature_2m_max": 24.0, "temperature_2m_min": 11.0}
        ]))
        smog_daily_html = visualizer.build_seven_day_smog_cards_html(pd.DataFrame([
            {"day_name": "Fri", "date_label": "2026-12-04", "us_aqi": 180.0, "pm2_5": 115.0, "pm10": 140.0}
        ]))
        self.assertNotIn("\n    ", wx_daily_html)
        self.assertNotIn("\n    ", smog_daily_html)
        self.assertIn("PM2.5 (Smoke)", smog_daily_html)

        # Verify Google-Weather-style condition icons across distinct states & day/night
        self.assertEqual(visualizer.weather_condition_icon(0, hour=13)[0], "☀️")
        self.assertEqual(visualizer.weather_condition_icon(0, hour=22)[0], "🌙")
        self.assertEqual(visualizer.weather_condition_icon(1, hour=13)[0], "🌤️")
        self.assertEqual(visualizer.weather_condition_icon(2)[0], "⛅")
        self.assertEqual(visualizer.weather_condition_icon(3)[0], "☁️")
        self.assertEqual(visualizer.weather_condition_icon(61)[0], "🌦️")
        self.assertEqual(visualizer.weather_condition_icon(65)[0], "🌧️")
        self.assertEqual(visualizer.weather_condition_icon(73)[0], "❄️")
        self.assertEqual(visualizer.weather_condition_icon(95)[0], "⛈️")

    def test_streamlit_apptest_offline_pages(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("app.py", default_timeout=15)
        at.session_state["use_live"] = False
        at.run()
        self.assertFalse(at.exception, f"Overview raised exception: {at.exception}")
        self.assertEqual(at.session_state["selected_city"], "Islamabad")

        for page_name in [
            "Weather Forecast",
            "Smog Forecast",
            "Pakistan Map",
            "Analytics",
            "Outdoor Safety & Data Management",
        ]:
            at.button(key=f"nav_{page_name}").click().run()
            self.assertFalse(at.exception, f"Page '{page_name}' raised exception: {at.exception}")

        # Verify custom searched city works on Pakistan Map without error
        at_custom = AppTest.from_file("app.py", default_timeout=15)
        at_custom.session_state["use_live"] = False
        at_custom.session_state["custom_cities"] = {
            "Jhang": {"name": "Jhang", "lat": 31.2681, "lon": 72.3181, "id": "PK-JHA-GEO", "province": "Punjab"}
        }
        at_custom.session_state["selected_city"] = "Jhang"
        at_custom.session_state["selection_mode"] = "Searched: Jhang"
        at_custom.session_state["active_page"] = "Pakistan Map"
        at_custom.run()
        self.assertFalse(at_custom.exception, f"Custom city map raised exception: {at_custom.exception}")

    def test_islamabad_no_default_word_and_google_search_clear(self) -> None:
        from streamlit.testing.v1 import AppTest

        # 1. App starts at Islamabad with no location prompt banner and no 'default' wording in UI
        at = AppTest.from_file("app.py", default_timeout=15)
        at.session_state["use_live"] = False
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["selected_city"], "Islamabad")
        self.assertEqual(len(at.info), 0, f"Unexpected top info banner: {[x.value for x in at.info]}")

        ui_texts = [x.value for x in at.caption] + [x.value for x in at.markdown] + [b.label for b in at.button]
        for txt in ui_texts:
            self.assertNotIn("default", str(txt).lower(), f"Found forbidden 'default' wording in UI: {txt}")

        # Verify cohesive EnviroCast sidebar & hero branding, logo integration, no duplicate PKT time, zero filled dots
        sidebar_md = " ".join(str(m.value) for m in at.sidebar.markdown)
        self.assertIn("EnviroCast", sidebar_md)
        self.assertIn("Check the Air Before You Step Out", sidebar_md)
        self.assertNotIn("SMART CITY INTELLIGENCE", sidebar_md)
        main_md = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("EnviroCast", main_md)
        self.assertIn("Check the Air Before You Step Out", main_md)
        self.assertIn("data:image/", main_md)
        sidebar_caps = " ".join(str(c.value) for c in at.sidebar.caption)
        self.assertNotIn("PKT Time", sidebar_caps)

        # 2. Select Lahore via autocomplete search selectbox
        at.selectbox(key="city_search_box").select("Lahore").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["selected_city"], "Lahore")
        self.assertTrue(at.session_state["search_active"])

        # Clear Search clears input without resetting selected_city ("Lahore")
        clr_btn = at.button(key="btn_clear_search")
        self.assertEqual(clr_btn.label, "✕ Clear Search")
        clr_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["selected_city"], "Lahore")
        self.assertIsNone(at.session_state["city_search_box"])
        self.assertFalse(at.session_state["search_active"])

        # 3. Search Karachi, then click Reset to My Location -> resets cleanly back to detected city
        at.selectbox(key="city_search_box").select("Karachi").run()
        self.assertEqual(at.session_state["selected_city"], "Karachi")
        at.button(key="topbar_reset").click().run()
        self.assertFalse(at.exception, f"Topbar Reset raised exception: {at.exception}")
        self.assertEqual(at.session_state["selected_city"], at.session_state["detected_city"])
        self.assertFalse(at.session_state["search_active"])

    def test_clean_tables_rounding_and_independent_smog_icons(self) -> None:
        now_h = datetime(2026, 12, 5, 10, 0)
        df = pd.DataFrame({
            "city": ["Lahore", "Lahore", "Islamabad"],
            "timestamp": [now_h, now_h + timedelta(hours=1), now_h],
            "pm2_5": [110.234, 120.567, 15.444],
            "pm10": [140.11, 155.89, 28.33],
            "temperature": [18.123, 19.678, 21.345],
            "humidity": [65.4, 62.7, 50.2],
            "wind_speed": [4.56, 5.12, 9.88],
            "data_origin": ["Open-Meteo CAMS", "Open-Meteo CAMS", "Sensor.Community"],
        })
        agg = analytics.aggregate_temporal(df, freq="D")
        self.assertIn("Period (PKT)", agg.columns)
        self.assertIn("Mean PM2.5 (µg/m³)", agg.columns)
        self.assertIn("Mean Temp (°C)", agg.columns)
        self.assertNotIn("aqi_effective_mean", agg.columns)
        self.assertNotIn("pm2_5_mean", agg.columns)
        self.assertNotIn("temperature_mean", agg.columns)

        snap = pd.DataFrame([{
            "City": "Islamabad", "Province": "Islamabad Capital Territory", "Tier": "major",
            "lat": 33.68, "lon": 73.04, "US AQI": 68, "Category": "Moderate",
            "PM2.5 (µg/m³)": 20.123, "PM10 (µg/m³)": 35.678, "Temp (°C)": 21.456, "Wind (km/h)": 8.14,
            "Data Source": "Open-Meteo CAMS (PM2.5 US-EPA)", "Updated (PKT)": "2026-12-05 10:00 PKT",
        }])
        cmp_df = analytics.compare_cities_analytics(snap)
        self.assertIn("AQI Category", cmp_df.columns)
        self.assertNotIn("Category", cmp_df.columns)
        self.assertIn("AQI Basis", cmp_df.columns)
        self.assertEqual(float(cmp_df.iloc[0]["PM2.5 (µg/m³)"]), 20.1)

        # Good air quality icon must not use weather sun emoji
        self.assertNotEqual(visualizer.smog_intensity_icon(20.0)["icon"], "☀️")

        # City rankings exclude None rows without turning them into zero
        rank_snap = pd.DataFrame([
            {"City": "Skardu", "Province": "Gilgit-Baltistan", "US AQI": 28, "PM2.5 (µg/m³)": 6.7, "Data Source": "Open-Meteo", "Updated (PKT)": "2026-12-06 10:00 PKT"},
            {"City": "Lahore", "Province": "Punjab", "US AQI": 212, "PM2.5 (µg/m³)": 162.0, "Data Source": "Open-Meteo", "Updated (PKT)": "2026-12-06 10:00 PKT"},
            {"City": "MissingCity", "Province": "Sindh", "US AQI": None, "PM2.5 (µg/m³)": None, "Data Source": "Unavailable", "Updated (PKT)": "N/A"},
        ])
        pol_df, cln_df, meta = analytics.build_city_rankings(rank_snap, top_n=10)
        self.assertEqual(meta["total_ranked"], 2)
        self.assertEqual(pol_df.iloc[0]["City"], "Lahore")
        self.assertEqual(cln_df.iloc[0]["City"], "Skardu")
        rank_html = visualizer.build_aqi_ranking_list_html(pol_df, "Most Polluted")
        self.assertNotIn("\n    ", rank_html)
        self.assertIn("Lahore", rank_html)

        # Hourly smog cards remove redundant intensity label and Weather daily cards include range bar
        smog_h_html = visualizer.build_hourly_smog_cards_html(pd.DataFrame([
            {"time": "2026-12-06 10:00", "pm25_us_aqi": 120.0, "pm2_5": 43.0, "pm10": 65.0}
        ]))
        self.assertNotIn("Medium Grey Smoke", smog_h_html)
        wx_d_html = visualizer.build_seven_day_weather_cards_html(pd.DataFrame([
            {"day_name": "Sun", "date_label": "2026-12-06", "weather_code": 0, "temperature_2m_max": 25.0, "temperature_2m_min": 10.0},
            {"day_name": "Mon", "date_label": "2026-12-07", "weather_code": 2, "temperature_2m_max": 22.0, "temperature_2m_min": 12.0},
        ]))
        self.assertIn("linear-gradient(90deg, #0284C7", wx_d_html)

        # Complete "All Provinces" / "All Pakistan" map centers on Pakistan (~30.37, 69.34) with real markers
        pak_fig = visualizer.plotly_pakistan_map(
            pd.DataFrame([
                {"City": "Islamabad", "Province": "Islamabad Capital Territory", "latitude": 33.6844, "longitude": 73.0479, "US AQI": 68, "PM2.5 (µg/m³)": 20.0},
                {"City": "Karachi", "Province": "Sindh", "lat": 24.8607, "lon": 67.0011, "US AQI": 95, "PM2.5 (µg/m³)": 33.0},
            ]),
            selected_city="Islamabad",
            selected_province="All Provinces",
            focus_city_only=False,
        )
        self.assertGreaterEqual(len(pak_fig.data), 8)
        self.assertNotIn("No Matching Coordinates", str(pak_fig.layout.title.text))
        self.assertAlmostEqual(float(pak_fig.layout.map.center.lat), 30.3753, places=2)

        # Verify 50+ rankings support
        bulk_rows = pd.DataFrame([
            {
                "City": f"City_{i}",
                "Province": "Punjab",
                "US AQI": 20 + i * 3,
                "PM2.5 (µg/m³)": 5.0 + i,
                "Data Source": "Open-Meteo",
                "Updated (PKT)": "2026-12-06 10:00 PKT",
            }
            for i in range(60)
        ])
        # Verify default Top 10 rankings & clean non-scrolling Top 10 HTML
        pol_def, cln_def, meta_def = analytics.build_city_rankings(bulk_rows)
        self.assertEqual(len(pol_def), 10)
        self.assertEqual(len(cln_def), 10)
        self.assertEqual(meta_def["total_ranked"], 60)
        top10_html = visualizer.build_aqi_ranking_list_html(pol_def, "Most Polluted Cities Ranking")
        self.assertIn("(Top 10 shown)", top10_html)
        self.assertNotIn("overflow-y:auto", top10_html)

        # Verify explicit 50+ rankings support still works if requested
        pol_50, cln_50, meta_50 = analytics.build_city_rankings(bulk_rows, top_n=50)
        self.assertEqual(len(pol_50), 50)
        self.assertEqual(len(cln_50), 50)
        self.assertEqual(meta_50["total_ranked"], 60)

    def test_pakistan_map_areas_and_safety_filter(self) -> None:
        from streamlit.testing.v1 import AppTest
        import streamlit as st

        self.assertGreaterEqual(len(api_client.CITIES), 60)
        provinces_in_catalog = {str(meta.get("province")) for meta in api_client.CITIES.values()}
        for req_prov in [
            "Punjab",
            "Sindh",
            "Khyber Pakhtunkhwa",
            "Balochistan",
            "Islamabad Capital Territory",
            "Azad Jammu & Kashmir",
            "Gilgit-Baltistan",
        ]:
            self.assertIn(req_prov, provinces_in_catalog)
        self.assertIn("Sargodha", api_client.CITY_AREAS)
        self.assertIn("Karachi", api_client.CITY_AREAS)
        self.assertIn("Lahore", api_client.CITY_AREAS)
        self.assertIn("Islamabad", api_client.CITY_AREAS)

        fake_cities = pd.DataFrame([
            {"City": "Islamabad", "Province": "Islamabad Capital Territory", "Tier": "major", "lat": 33.6844, "lon": 73.0479, "US AQI": 68, "Category": "Moderate", "PM2.5 (µg/m³)": 20.0, "PM10 (µg/m³)": 40.0, "Temp (°C)": 21.0, "Wind (km/h)": 8.0, "Data Source": "Test", "Updated (PKT)": "2026-12-05 10:00 PKT"},
            {"City": "Skardu", "Province": "Gilgit-Baltistan", "Tier": "major", "lat": 35.2971, "lon": 75.6333, "US AQI": 32, "Category": "Good", "PM2.5 (µg/m³)": 7.6, "PM10 (µg/m³)": 14.0, "Temp (°C)": 9.0, "Wind (km/h)": 12.0, "Data Source": "Test", "Updated (PKT)": "2026-12-05 10:00 PKT"},
            {"City": "Lahore", "Province": "Punjab", "Tier": "major", "lat": 31.5204, "lon": 74.3587, "US AQI": 215, "Category": "Very Unhealthy", "PM2.5 (µg/m³)": 165.0, "PM10 (µg/m³)": 210.0, "Temp (°C)": 18.0, "Wind (km/h)": 3.0, "Data Source": "Test", "Updated (PKT)": "2026-12-05 10:00 PKT"},
            {"City": "Quetta", "Province": "Balochistan", "Tier": "major", "lat": 30.1798, "lon": 66.9750, "US AQI": 42, "Category": "Good", "PM2.5 (µg/m³)": 10.0, "PM10 (µg/m³)": 22.0, "Temp (°C)": 12.0, "Wind (km/h)": 11.0, "Data Source": "Test", "Updated (PKT)": "2026-12-05 10:00 PKT"},
        ])
        fake_sargodha_areas = pd.DataFrame([
            {"City": "Satellite Town", "ParentCity": "Sargodha", "Province": "Punjab", "lat": 32.0748, "lon": 72.6901, "US AQI": 182, "Category": "Unhealthy", "PM2.5 (µg/m³)": 115.0, "PM10 (µg/m³)": 140.0, "Temp (°C)": 19.0, "Wind (km/h)": 5.0, "Data Source": "Test", "Updated (PKT)": "2026-12-05 10:00 PKT"},
            {"City": "Cantt Park Zone", "ParentCity": "Sargodha", "Province": "Punjab", "lat": 32.0544, "lon": 72.6712, "US AQI": 88, "Category": "Moderate", "PM2.5 (µg/m³)": 29.8, "PM10 (µg/m³)": 45.0, "Temp (°C)": 19.0, "Wind (km/h)": 6.0, "Data Source": "Test", "Updated (PKT)": "2026-12-05 10:00 PKT"},
        ])

        area_fig = visualizer.plotly_pakistan_map(fake_sargodha_areas, selected_city="Sargodha", focus_city_only=True, use_fallback_geo=False)
        self.assertGreaterEqual(len(area_fig.data), 8)

        st.cache_data.clear()
        with patch("api_client.fetch_multi_city_snapshot", return_value=fake_cities), patch(
            "api_client.fetch_city_areas_snapshot", return_value=fake_sargodha_areas
        ):
            at = AppTest.from_file("app.py", default_timeout=15)
            at.session_state["use_live"] = False
            at.session_state["active_page"] = "Pakistan Map"
            at.run()
            self.assertFalse(at.exception)

            # Verify View Mode & clean Map Filter Labels
            self.assertEqual(at.selectbox(key="map_view_mode").options, ["Complete", "Single City"])
            self.assertEqual(at.selectbox(key="map_province_filter").label, "Select Province")
            self.assertEqual(at.selectbox(key="map_focus_city").label, "Select City")
            self.assertEqual(at.selectbox(key="map_safety_filter").label, "Air Quality Level")
            self.assertTrue(at.selectbox(key="map_safe_area_explorer").label.startswith("Matching Locations ("))
            self.assertIn("Azad Jammu & Kashmir", at.selectbox(key="map_province_filter").options)
            self.assertIn("Gilgit-Baltistan", at.selectbox(key="map_province_filter").options)

            # Province Filter filters City Selector dynamically
            at.selectbox(key="map_province_filter").select("Balochistan").run()
            self.assertFalse(at.exception)
            bal_cities = at.selectbox(key="map_focus_city").options
            self.assertIn("Quetta", bal_cities)
            self.assertNotIn("Lahore", bal_cities)

            # Switch back to All Provinces & filter Safe Only
            at.selectbox(key="map_province_filter").select("All Provinces").run()
            at.selectbox(key="map_safety_filter").select("Safe Only (AQI <= 100)").run()
            self.assertFalse(at.exception)
            safe_opts = at.selectbox(key="map_safe_area_explorer").options
            self.assertIn("Skardu", safe_opts)
            self.assertIn("Islamabad", safe_opts)
            self.assertNotIn("Lahore", safe_opts)

            # Switch to Single City for Sargodha -> shows areas of Sargodha
            at.selectbox(key="map_province_filter").select("Punjab").run()
            at.selectbox(key="map_view_mode").select("Single City").run()
            at.selectbox(key="map_focus_city").select("Sargodha").run()
            self.assertFalse(at.exception)
            sargodha_safe_opts = at.selectbox(key="map_safe_area_explorer").options
            self.assertIn("Cantt Park Zone", sargodha_safe_opts)
            self.assertNotIn("Satellite Town", sargodha_safe_opts)

    def test_room_purifier_energy_and_bill_calculator(self) -> None:
        from streamlit.testing.v1 import AppTest

        res = analytics.purifier_calculator(
            5.0,
            4.0,
            3.0,
            desired_ach=5.0,
            existing_cadr_m3h=200.0,
            unit_price_pkr=50.0,
            daily_hours=10.0,
            days_per_month=30,
            appliance_type="HEPA Air Purifier",
        )
        # 200 m3/h * 0.15 = 30.0 W -> 0.03 kW * 10h = 0.3 kWh/day * 30 = 9.0 kWh (9.0 units) * 50 = 450.0 PKR
        self.assertEqual(res["room_volume_m3"], 60.0)
        self.assertEqual(res["power_watts"], 30.0)
        self.assertEqual(res["daily_kwh"], 0.3)
        self.assertEqual(res["monthly_kwh"], 9.0)
        self.assertEqual(res["monthly_units"], 9.0)
        self.assertEqual(res["monthly_bill_pkr"], 450.0)

        res_ac = analytics.purifier_calculator(
            5.0,
            4.0,
            3.0,
            desired_ach=5.0,
            existing_cadr_m3h=300.0,
            unit_price_pkr=60.0,
            daily_hours=8.0,
            days_per_month=30,
            appliance_type="Inverter AC + HEPA Purifier",
        )
        self.assertGreater(res_ac["power_watts"], 900.0)
        self.assertGreater(res_ac["monthly_bill_pkr"], 10000.0)

        at = AppTest.from_file("app.py", default_timeout=15)
        at.session_state["use_live"] = False
        at.session_state["active_page"] = "Outdoor Safety & Data Management"
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("imgs")), 0, "Decay graph image should be removed from last frame.")

        at.number_input(key="pur_unit_price").set_value(55.0).run()
        self.assertFalse(at.exception)
        md_joined = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Monthly Energy & Units", md_joined)
        self.assertIn("Estimated Monthly Bill", md_joined)

    def test_overview_timeframe_and_weather_has_no_graphs(self) -> None:
        from streamlit.testing.v1 import AppTest
        import app as app_mod

        self.assertIn("PM PKT", app_mod._fmt_pkt_ampm("2026-12-04 20:00"))
        self.assertIn("AM PKT", app_mod._fmt_pkt_ampm("2026-12-04 08:30"))

        at = AppTest.from_file("app.py", default_timeout=15)
        at.session_state["use_live"] = False
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["selected_city"], "Islamabad")

        for tf in ["Last 5m", "Last 10m", "Last 1 Hour", "12 Hours", "1 Day", "3 Days", "5 Days", "1 Week", "1 Month"]:
            at.segmented_control(key="overview_timeframe_bar").set_value(tf).run()
            self.assertFalse(at.exception, f"Overview timeframe '{tf}' raised exception: {at.exception}")

        # Verify Weather Forecast uses horizon selector, renders forecast cards, and renders ZERO duplicate charts
        at.button(key="nav_Weather Forecast").click().run()
        self.assertFalse(at.exception)
        at.segmented_control(key="wx_horizon_select").set_value("10 Days").run()
        self.assertFalse(at.exception)
        self.assertGreater(len(at.markdown), 3)
        self.assertEqual(len(at.get("plotly_chart")), 0, "Weather Forecast should not contain graphs.")

        now_h = datetime.now(api_client.PKT_TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        smog_h = pd.DataFrame({
            "timestamp": [now_h - timedelta(hours=2 - i) for i in range(6)],
            "pm2_5": [70.0, 75.0, 82.0, 88.0, 85.0, 80.0],
            "pm10": [100.0, 108.0, 115.0, 120.0, 118.0, 110.0],
            "dust": [12.0] * 6,
            "us_aqi": [158.0, 161.0, 165.0, 168.0, 166.0, 164.0],
            "european_aqi": [85.0] * 6,
            "data_origin": ["Test Estimate"] * 6,
        })
        smog_d = pd.DataFrame([{
            "day_name": "Fri",
            "date_label": now_h.strftime("%Y-%m-%d"),
            "us_aqi": 164.0,
            "pm2_5": 80.0,
            "pm10": 110.0,
            "data_origin": "Test Estimate",
        }])
        fake_smog = api_client.SmogForecastResult(
            city="Islamabad",
            lat=33.6844,
            lon=73.0479,
            requested_days=7,
            supported_days=1,
            fetched_pkt=api_client.now_pkt_str(),
            mode="cached",
            source_label="Test Cache",
            message="Test smog forecast",
            current={"us_aqi": 164.0, "pm2_5": 80.0, "pm10": 110.0, "dust": 12.0, "source_timestamp": now_h.strftime("%Y-%m-%d %H:%M")},
            hourly_24h=smog_h,
            hourly_all=smog_h,
            daily=smog_d,
        )
        import streamlit as st

        st.cache_data.clear()
        at.session_state["refresh_nonce"] = 777
        with patch("api_client.fetch_smog_forecast", return_value=fake_smog):
            at.button(key="nav_Smog Forecast").click().run()
            self.assertFalse(at.exception)
            # Calibration expander removed for clean UI
            exp_labels = [e.label for e in at.expander]
            self.assertFalse(any("Calibration" in lbl for lbl in exp_labels))
            smog_md = " ".join(str(m.value) for m in at.markdown)
            self.assertIn("Chart Guide", smog_md)
            at.segmented_control(key="smog_timeframe_bar").set_value("Last 1 Hour").run()
            self.assertFalse(at.exception)

        at.button(key="nav_Analytics").click().run()
        at.segmented_control(key="analytics_timeframe_bar").set_value("1 Day").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("imgs")), 0, "Analytics bottom large scatter images should be removed.")
        an_md = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Live Pakistan City Air-Quality Rankings (Top 10)", an_md)
        self.assertIn("Most Polluted Cities Ranking", an_md)
        self.assertIn("Cleanest Cities Ranking", an_md)
        self.assertEqual(at.selectbox(key="analytics_pick_polluted").label, "Inspect City from Most Polluted List")
        self.assertEqual(at.selectbox(key="analytics_pick_cleanest").label, "Inspect City from Cleanest List")

        # Click Highest-AQI Inspect button -> opens Inspector Box -> Set as Active City
        if any(b.key == "btn_inspect_highest" for b in at.button):
            at.button(key="btn_inspect_highest").click().run()
            self.assertFalse(at.exception)
            insp_md = " ".join(str(m.value) for m in at.markdown)
            self.assertIn("City Details &amp; Inspector Box", insp_md)
            target_inspected = at.session_state["inspected_analytics_city"]
            at.button(key="btn_set_inspected_active").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["selected_city"], target_inspected)

    def test_startup_location_card_and_gps_tracking(self) -> None:
        from streamlit.testing.v1 import AppTest

        # 1. Startup opens cleanly on Islamabad with Turn On Your Location card visible
        at = AppTest.from_file("app.py", default_timeout=15)
        at.session_state["use_live"] = False
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["selected_city"], "Islamabad")
        self.assertFalse(at.session_state["location_tracking_active"])
        self.assertTrue(any(b.key == "btn_turn_on_location" for b in at.button))

        # Clicking Turn On Location starts browser-first lookup (does not prematurely jump to IP Karachi)
        with patch("api_client.detect_ip_location", return_value={"city": "Karachi", "provider": "mock-ip", "lat": 24.86, "lon": 67.00}):
            at.button(key="btn_turn_on_location").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["selected_city"], "Islamabad")
        self.assertIn("Detecting your location...", at.session_state["location_notice"])
        self.assertTrue(at.session_state["location_trigger_pending"])

        # 2. Browser GPS coordinates callback activates nearest city (Bahawalpur)
        at_gps = AppTest.from_file("app.py", default_timeout=15)
        at_gps.query_params["gps_lat"] = "29.3956"
        at_gps.query_params["gps_lon"] = "71.6836"
        at_gps.session_state["use_live"] = False
        at_gps.run()
        self.assertFalse(at_gps.exception)
        self.assertEqual(at_gps.session_state["selected_city"], "Bahawalpur")
        self.assertTrue(at_gps.session_state["location_tracking_active"])
        self.assertIn("GPS location found", at_gps.session_state["location_notice"])

        # 3. Manual search locks Bahawalpur cleanly and Weather Forecast + Sidebar reset buttons stay synced
        at_wx = AppTest.from_file("app.py", default_timeout=15)
        at_wx.session_state["use_live"] = False
        at_wx.session_state["active_page"] = "Weather Forecast"
        at_wx.run()
        self.assertFalse(at_wx.exception)
        self.assertTrue(any(b.key == "wx_reset_location" for b in at_wx.button))
        self.assertTrue(any(b.key == "sidebar_reset_location" for b in at_wx.sidebar.button))

        at_wx.selectbox(key="city_search_box").select("Bahawalpur").run()
        self.assertEqual(at_wx.session_state["selected_city"], "Bahawalpur")
        self.assertTrue(at_wx.session_state["manual_city_locked"])

        # Clicking Weather Forecast Reset triggers fresh lookup and stays on Weather Forecast page
        at_wx.button(key="wx_reset_location").click().run()
        self.assertFalse(at_wx.exception)
        self.assertEqual(at_wx.session_state["active_page"], "Weather Forecast")
        self.assertFalse(at_wx.session_state["manual_city_locked"])
        self.assertIn("Detecting your location...", at_wx.session_state["location_notice"])

        # 4. Unit verification of browser-first trigger, IP fallback only on deny/timeout, and manual lock protection
        import app as app_mod

        with patch.object(app_mod, "st", at_wx):
            pass  # ensure module imported cleanly
        fake_state: dict[str, Any] = {
            "location_nonce": 2,
            "location_handled_nonce": -1,
            "location_trigger_pending": True,
            "manual_city_locked": False,
            "use_live": True,
            "custom_cities": {},
        }
        with patch.object(app_mod.st, "session_state", fake_state), patch.object(app_mod.st, "query_params", {}):
            ok_gps = app_mod._process_geolocation_trigger({"status": "ok", "lat": 29.3956, "lon": 71.6836, "accuracy_m": 25.0, "nonce": 2})
            self.assertTrue(ok_gps)
            self.assertEqual(fake_state["selected_city"], "Bahawalpur")
            self.assertEqual(fake_state["location_status"], "gps")
            self.assertIn("GPS location found", fake_state["location_notice"])

            # Manual selection locks city and rejects delayed stale triggers
            app_mod._select_city("Bahawalpur", mode_label="Searched: Bahawalpur")
            fake_state["location_nonce"] = 3
            stale_ignored = app_mod._process_geolocation_trigger({"status": "ok", "lat": 24.8607, "lon": 67.0011, "nonce": 3})
            self.assertFalse(stale_ignored)
            self.assertEqual(fake_state["selected_city"], "Bahawalpur")

            # Clicking Reset unlocks and only falls back to IP/Islamabad when GPS is denied/timed out
            app_mod._reset_to_my_location()
            self.assertEqual(fake_state["location_status"], "detecting")
            cur_n = fake_state["location_nonce"]
            with patch.object(app_mod, "detect_ip_location", return_value={"city": "Karachi", "provider": "ipwho", "lat": 24.86, "lon": 67.0}):
                ok_fb = app_mod._process_geolocation_trigger({"status": "denied", "reason": "permission denied", "nonce": cur_n})
                self.assertTrue(ok_fb)
                self.assertEqual(fake_state["location_status"], "ip_fallback")
                self.assertIn("Using fallback location", fake_state["location_notice"])

            # Fresh Reset again when both GPS & IP fail -> cleanly keeps Islamabad active
            app_mod._reset_to_my_location()
            cur_n2 = fake_state["location_nonce"]
            with patch.object(app_mod, "detect_ip_location", return_value=None):
                ok_isb = app_mod._process_geolocation_trigger({"status": "timeout", "reason": "timed out", "nonce": cur_n2})
                self.assertTrue(ok_isb)
                self.assertEqual(fake_state["selected_city"], "Islamabad")
                self.assertEqual(fake_state["location_status"], "default_fallback")
                self.assertIn("Using fallback location: Islamabad", fake_state["location_notice"])

    def test_envirocast_branding_logo_fallback_and_pdf_report(self) -> None:
        # 1. Custom logo detection in assets/envirocast_logo.png
        logo_p = visualizer.get_envirocast_logo_path()
        self.assertIsNotNone(logo_p)
        self.assertEqual(logo_p.name, "envirocast_logo.png")

        # 2. Built-in fallback SVG & PNG emblem render cleanly with zero external files
        svg_txt = visualizer.envirocast_fallback_svg()
        self.assertIn("<svg", svg_txt)
        fb_png = visualizer.envirocast_fallback_png_bytes(size=128)
        self.assertTrue(fb_png.startswith(b"\x89PNG"))

        # 3. Data URI, PIL favicon, and HTML image helper
        uri = visualizer.get_envirocast_logo_data_uri()
        self.assertTrue(uri.startswith("data:image/"))
        pil_icon = visualizer.get_envirocast_logo_pil(64)
        self.assertTrue(hasattr(pil_icon, "size"))
        html_img = visualizer.envirocast_logo_html(height_px=40, badge=True)
        self.assertIn("EnviroCast Logo", html_img)

        # 4. Rebranded map title and TXT/PDF reports
        pak_fig = visualizer.plotly_pakistan_map(
            pd.DataFrame([{"City": "Islamabad", "Province": "Islamabad", "lat": 33.6844, "lon": 73.0479, "US AQI": 65, "PM2.5 (µg/m³)": 19.0}]),
            selected_city="Islamabad",
            selected_province="All Provinces",
        )
        self.assertIn("EnviroCast", str(pak_fig.layout.title.text))

        smog_s = {"observations": 2, "avg_aqi": 72.0, "min_aqi": 60.0, "max_aqi": 84.0, "pm25_latest": 22.0, "pm10_latest": 45.0, "current_category": "Moderate", "current_smog_intensity": "Light"}
        wx_s = {"temp_latest_c": 24.0, "humidity_latest_pct": 52.0, "wind_latest_kmh": 8.0}
        txt_rep = analytics.build_summary_report_txt("Islamabad", smog_s, wx_s, fetched_pkt="2026-12-07 12:00:00 PKT")
        self.assertIn("ENVIROCAST", txt_rep)
        self.assertIn("Check the Air Before You Step Out", txt_rep)
        pdf_bytes = analytics.build_summary_report_pdf("Islamabad", smog_s, wx_s, fetched_pkt="2026-12-07 12:00:00 PKT", province="Islamabad Capital Territory")
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_dynamic_outdoor_safety_precautions_analytics(self) -> None:
        from streamlit.testing.v1 import AppTest
        import streamlit as st

        # 1. Good (AQI 0-50) & mild weather -> Safe to Go Out
        safe_res = analytics.city_outdoor_safety_assessment(
            city="Skardu", aqi=32, pm25=7.5, pm10=14.0, temp_c=19.0, wind_kmh=8.0, precip_mm=0.0, visibility_m=10000, uv_index=3.0, weather_code=0, weather_desc="☀️ Clear Sky"
        )
        self.assertEqual(safe_res["verdict"], "Safe to Go Out")
        self.assertIn("Skardu", safe_res["why_verdict"])
        self.assertIn("not medical advice", safe_res["disclaimer"].lower())
        safe_html = visualizer.build_city_safety_precautions_html(safe_res)
        self.assertNotIn("\n    ", safe_html)
        self.assertIn("Safe to Go Out", safe_html)
        self.assertIn("Why This Verdict?", safe_html)

        # 2. Moderate (AQI 51-100) -> Safe for Most — Mild Caution
        mod_res = analytics.city_outdoor_safety_assessment(
            city="Islamabad", aqi=76, pm25=24.0, pm10=48.0, temp_c=23.0, wind_kmh=9.0, precip_mm=0.0, weather_code=1, weather_desc="🌤️ Mostly Sunny"
        )
        self.assertEqual(mod_res["verdict"], "Safe for Most — Mild Caution")

        # 3. Unhealthy for Sensitive Groups (AQI 101-150) -> Go Out with Caution (NEVER Avoid Non-Essential!)
        usg_res = analytics.city_outdoor_safety_assessment(
            city="Multan", aqi=128, pm25=46.5, pm10=92.0, temp_c=22.0, wind_kmh=6.0, precip_mm=0.0, weather_code=2, weather_desc="⛅ Partly Cloudy"
        )
        self.assertEqual(usg_res["verdict"], "Go Out with Caution (Sensitive Groups Limit Exposure)")
        self.assertNotEqual(usg_res["verdict"], "Avoid Non-Essential Outdoor Activity")

        # 4. Unhealthy (AQI 151-200) -> Limit Outdoor Activity — Unhealthy Air
        unhealthy_res = analytics.city_outdoor_safety_assessment(
            city="Lahore", aqi=190, pm25=130.0, pm10=185.0, temp_c=17.0, wind_kmh=3.0, weather_code=45, visibility_m=800, weather_desc="🌫️ Foggy"
        )
        self.assertEqual(unhealthy_res["verdict"], "Limit Outdoor Activity — Unhealthy Air")
        self.assertIn("N95/KN95", " ".join(desc for _, desc in unhealthy_res["precautions"]))

        # 5. Very Unhealthy / Hazardous (AQI 201+) or Severe Weather -> Avoid Non-Essential Outdoor Activity
        haz_res = analytics.city_outdoor_safety_assessment(
            city="Lahore", aqi=245, pm25=195.0, pm10=260.0, temp_c=16.0, wind_kmh=2.0, weather_code=45, weather_desc="🌫️ Foggy"
        )
        self.assertEqual(haz_res["verdict"], "Avoid Non-Essential Outdoor Activity")
        storm_res = analytics.city_outdoor_safety_assessment(
            city="Islamabad", aqi=35, pm25=8.2, temp_c=24.0, wind_kmh=42.0, precip_mm=14.0, weather_code=95, weather_desc="☀️ Sunny"
        )
        self.assertEqual(storm_res["verdict"], "Avoid Non-Essential Outdoor Activity")
        self.assertIn("umbrella", " ".join(desc for _, desc in storm_res["precautions"]).lower())
        # Weather label consistency: active rain/storm never contradicts by saying Sunny
        rain_res = analytics.city_outdoor_safety_assessment(
            city="Rawalpindi", aqi=42, pm25=10.0, temp_c=21.0, wind_kmh=10.0, precip_mm=3.5, weather_code=0, weather_desc="☀️ Sunny"
        )
        self.assertEqual(rain_res["metrics_snapshot"]["weather"], "🌧️ Rain")
        self.assertNotIn("Sunny", rain_res["why_verdict"])

        # 6. Missing data stays N/A (never turns into 0)
        miss_res = analytics.city_outdoor_safety_assessment(city="Quetta")
        self.assertEqual(miss_res["metrics_snapshot"]["aqi"], "N/A")
        self.assertEqual(miss_res["metrics_snapshot"]["temp"], "N/A")

        # 5. Analytics UI updates dynamically when switching city and inspecting Top 10 city
        st.cache_data.clear()
        at = AppTest.from_file("app.py", default_timeout=15)
        at.session_state["use_live"] = False
        at.session_state["active_page"] = "Analytics"
        at.run()
        self.assertFalse(at.exception)
        an_md = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Outdoor Safety &amp; Precautions — Islamabad", an_md)
        self.assertIn("Why This Verdict?", an_md)

        # Change active city to Lahore via sidebar search
        at.selectbox(key="city_search_box").select("Lahore").run()
        self.assertFalse(at.exception)
        an_md_lhr = " ".join(str(m.value) for m in at.markdown)
        self.assertIn("Outdoor Safety &amp; Precautions — Lahore", an_md_lhr)

        # Inspect Top 10 city if ranking controls are populated -> shows inspected city safety card too
        pol_opts = at.selectbox(key="analytics_pick_polluted").options
        if pol_opts:
            picked = pol_opts[0]
            at.selectbox(key="analytics_pick_polluted").select(picked).run()
            self.assertFalse(at.exception)
            insp_md = " ".join(str(m.value) for m in at.markdown)
            self.assertIn(f"Outdoor Safety &amp; Precautions — {picked}", insp_md)

    def test_csv_history_filter_and_selective_deletion_ui(self) -> None:
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as td:
            orig_db, orig_csv, orig_cache = api_client.DB_PATH, api_client.AUTO_LOG_CSV, api_client.CACHE_DIR
            api_client.CACHE_DIR = Path(td) / "cache"
            api_client.DB_PATH = Path(td) / "test.db"
            api_client.AUTO_LOG_CSV = Path(td) / "hist.csv"
            try:
                api_client.init_db()
                pd.DataFrame([
                    {
                        "record_id": "ISB-1", "timestamp_utc": "2026-12-08 03:00:00 UTC",
                        "timestamp_pkt": "2026-12-08 08:00:00 PKT", "city_id": "PK-ISB",
                        "city_name": "Islamabad", "province": "Islamabad Capital Territory",
                        "latitude": 33.6844, "longitude": 73.0479, "aqi": 42, "pm25": 10.0,
                        "pm10": 20.0, "temperature": 18.0, "humidity": 50.0, "wind_speed": 8.0,
                        "precipitation": 0.0,
                    },
                    {
                        "record_id": "LHR-1", "timestamp_utc": "2026-12-09 01:00:00 UTC",
                        "timestamp_pkt": "2026-12-09 06:00:00 PKT", "city_id": "PK-LHR",
                        "city_name": "Lahore", "province": "Punjab",
                        "latitude": 31.5204, "longitude": 74.3587, "aqi": 188, "pm25": 125.0,
                        "pm10": 170.0, "temperature": 15.0, "humidity": 70.0, "wind_speed": 3.0,
                        "precipitation": 0.0,
                    },
                    {
                        "record_id": "KHI-1", "timestamp_pkt": "2026-12-09 07:00:00 PKT",
                        "timestamp_utc": "2026-12-09 02:00:00 UTC", "city_id": "PK-KHI",
                        "city_name": "Karachi", "province": "Sindh",
                        "latitude": 24.8607, "longitude": 67.0011, "aqi": 82, "pm25": 26.5,
                        "pm10": 55.0, "temperature": 26.0, "humidity": 62.0, "wind_speed": 14.0,
                        "precipitation": 0.0,
                    },
                ]).to_csv(api_client.AUTO_LOG_CSV, index=False)

                at = AppTest.from_file("app.py", default_timeout=15)
                at.session_state["use_live"] = False
                at.session_state["active_page"] = "Outdoor Safety & Data Management"
                at.run()
                self.assertFalse(at.exception)

                # Test City & Air Quality Level filters + Reset Filters button
                at.multiselect(key="hist_flt_city").select("Lahore").run()
                self.assertFalse(at.exception)
                at.button(key="btn_reset_filters_bar").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["hist_flt_city"], [])

                # Filter by Air Quality Level ("Unhealthy") -> selects LHR-1 only -> Delete Selected Rows leaves ISB-1 & KHI-1 untouched
                at.multiselect(key="hist_flt_aqi").select("Unhealthy").run()
                self.assertFalse(at.exception)
                at.button(key="btn_hist_select_all").click().run()
                self.assertFalse(at.exception)
                at.button(key="btn_delete_selected_rows").click().run()
                self.assertFalse(at.exception)

                after_df = pd.read_csv(api_client.AUTO_LOG_CSV)
                self.assertEqual(set(after_df["record_id"].tolist()), {"ISB-1", "KHI-1"})

                # Verify LHR-1 moved to Bin and Bin badge reflects count (1)
                trash_ui = api_client.load_trash_records()
                self.assertEqual(trash_ui["record_id"].tolist(), ["LHR-1"])
                tab_labels = [t.label for t in at.tabs]
                self.assertTrue(any("Bin (1)" in lbl for lbl in tab_labels), f"Expected Bin (1) badge in tabs: {tab_labels}")

                # Select All in Bin -> Restore Selected brings LHR-1 back into Active CSV cleanly
                at.button(key="btn_bin_select_all").click().run()
                self.assertFalse(at.exception)
                at.button(key="btn_restore_selected_bin").click().run()
                self.assertFalse(at.exception)

                restored_df = pd.read_csv(api_client.AUTO_LOG_CSV)
                self.assertEqual(set(restored_df["record_id"].tolist()), {"ISB-1", "KHI-1", "LHR-1"})
                self.assertEqual(len(restored_df), 3)
                self.assertTrue(api_client.load_trash_records().empty)

                # Delete LHR-1 again via Bin flow & test Empty Bin permanent delete
                api_client.delete_logged_records(record_ids=["LHR-1"], move_to_trash=True)
                at.button(key="btn_log_now").run()  # refresh UI state cleanly without fetching offline
                at.checkbox(key="confirm_bin_perm_chk").check().run()
                self.assertFalse(at.exception)
                at.button(key="btn_empty_bin").click().run()
                self.assertFalse(at.exception)
                self.assertTrue(api_client.load_trash_records().empty)
            finally:
                api_client.DB_PATH, api_client.AUTO_LOG_CSV, api_client.CACHE_DIR = orig_db, orig_csv, orig_cache


if __name__ == "__main__":
    unittest.main(verbosity=2)
