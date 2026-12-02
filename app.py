"""
app.py
======
Main Streamlit web application for the City Smog, Air Quality & Outdoor Safety Advisor.

Run locally with:
    python -m streamlit run app.py
"""
from __future__ import annotations

import os
import traceback

import numpy as np
import pandas as pd
import streamlit as st

import analytics as an
import api_client as api
import data_cleaner as dc
import visualizer as viz

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_CSV = os.path.join(BASE_DIR, "sample_smog_logs.csv")

st.set_page_config(
    page_title="City Smog & Air Quality Advisor",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Custom Professional Styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1240px; }
.hero {
    background: linear-gradient(125deg, #0d2b36 0%, #164e63 55%, #0f766e 100%);
    color: #f8fafc;
    padding: 1.35rem 1.65rem;
    border-radius: 14px;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(13, 43, 54, 0.14);
}
.hero h1 { font-size: 1.62rem; margin: 0 0 .35rem; color: #fff; font-weight: 700; }
.hero p { margin: 0; color: #e2e8f0; font-size: .95rem; line-height: 1.5; }
.pill {
    display: inline-block;
    padding: .28rem .85rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: .83rem;
}
.pill-green  { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.pill-amber  { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
.pill-red    { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.pill-grey   { background: #e2e8f0; color: #334155; }
.health-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 5px solid #0f766e;
    border-radius: 10px;
    padding: .85rem 1.15rem;
    margin: .6rem 0 1rem;
}
.guide-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #0f766e;
    border-radius: 10px;
    padding: .85rem 1rem;
    height: 100%;
}
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: .75rem .9rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Helper UI Components
# --------------------------------------------------------------------------- #
def status_pill(text: str, tone: str) -> str:
    return f'<span class="pill pill-{tone}">{text}</span>'


def render_data_cleaning_box(summary: dict, title: str = "Data Cleaning Summary (How Your Data Was Verified)") -> None:
    """Display transparent before-and-after cleaning metrics in simple language."""
    st.markdown(f'<div class="health-box"><strong>🔍 {title}</strong></div>', unsafe_allow_html=True)
    cols = st.columns(6)
    items = [
        ("Total Rows Loaded", summary["total_raw_rows"], "Raw hourly records received before cleaning."),
        ("Invalid Rows Removed", summary["invalid_regex_rows"], "Rows dropped due to invalid station ID or timestamp."),
        ("Duplicates Removed", summary["duplicate_rows_removed"], "Repeated sensor timestamps removed."),
        ("Gaps & Spikes Fixed", summary["missing_or_spike_rows_fixed"], "Missing values filled and sudden sensor glitches smoothed."),
        ("Unusable Rows Dropped", summary.get("unrecoverable_rows_dropped", 0), "Rows missing all pollution readings."),
        ("Good Rows Ready", summary["clean_valid_rows"], "Verified, clean rows used in the charts below."),
    ]
    for col, (label, val, tip) in zip(cols, items):
        col.metric(label, f"{val:,}", help=tip)

    with st.expander("View Step-by-Step Cleaning Details"):
        for step in summary.get("audit_log", []):
            st.markdown(f"- {step}")


def render_terms_guide() -> None:
    """Beginner-friendly glossary explaining PM2.5, PM10, US-EPA AQI, and CADR."""
    with st.expander("📖 New to Air Quality? Click Here to Understand PM2.5, PM10, AQI & Purifier Terms"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                """
                <div class="guide-card">
                <strong>🌫️ PM2.5 (Fine Smoke)</strong><br><br>
                Microscopic smoke and exhaust particles <b>30x thinner than a human hair</b>.
                Because they are so tiny, they enter deep into your lungs and bloodstream.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="guide-card">
                <strong>🌪️ PM10 (Coarse Dust)</strong><br><br>
                Larger particles from road dust, soil, and construction sites.
                They irritate your eyes, nose, and throat, especially on windy days.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="guide-card">
                <strong>📊 US-EPA AQI (0–500 Scale)</strong><br><br>
                An easy 0–500 health score:<br>
                • <b>0–50:</b> Good (Green)<br>
                • <b>51–100:</b> Moderate<br>
                • <b>151–200:</b> Unhealthy<br>
                • <b>300+:</b> Hazardous (Red)
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                """
                <div class="guide-card">
                <strong>💨 CADR & ACH (Purifiers)</strong><br><br>
                <b>CADR</b> shows how much clean air a purifier delivers per hour (m³/h).
                <b>ACH</b> is how many times per hour the entire room's air gets filtered.
                </div>
                """,
                unsafe_allow_html=True,
            )


def safe_load_sample_csv() -> pd.DataFrame | None:
    if os.path.exists(SAMPLE_CSV):
        return pd.read_csv(SAMPLE_CSV)
    return None


@st.cache_data(ttl=600, show_spinner=False)
def cached_live_fetch(city: str, use_live: bool, refresh_token: int, custom_coords: dict | None = None):
    res = api.get_live_data(city, use_live=use_live, custom_coords=custom_coords)
    cleaned, summary = dc.clean_air_data(res.frame)
    return res, cleaned, summary


@st.cache_data(ttl=600, show_spinner=False)
def cached_leaderboard(refresh_token: int) -> list[dict]:
    return api.fetch_leaderboard()


# --------------------------------------------------------------------------- #
# Session State Defaults
# --------------------------------------------------------------------------- #
st.session_state.setdefault("refresh_token", 0)
st.session_state.setdefault("custom_city_info", None)
st.session_state.setdefault("sample_requested", False)


# --------------------------------------------------------------------------- #
# Sidebar Controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### ⚙️ Dashboard Settings")
    st.caption("Choose your city, set your personal health alert limit, and control live internet updates.")

    city_list = list(api.CITIES.keys())
    selected_dropdown = st.selectbox(
        "1. Select a Pakistani City",
        city_list,
        index=0,
        help="Pick any of the 26 pre-configured Pakistani cities to view live air quality and 48-hour forecast.",
    )

    st.markdown("**Or Search Any Town / City:**")
    search_col1, search_col2 = st.columns([3, 1.3])
    custom_query = search_col1.text_input(
        "City Search",
        placeholder="e.g. Lodhran, Murree...",
        label_visibility="collapsed",
        help="Type any smaller city or town name to look up live coordinates and air quality.",
    )
    if search_col2.button("Search", use_container_width=True):
        if custom_query.strip():
            with st.spinner("Searching..."):
                found = api.search_city_live(custom_query)
            if found:
                st.session_state["custom_city_info"] = found
                st.session_state["refresh_token"] += 1
                st.success(f"Found: {found['name']}")
            else:
                st.error("City not found. Check spelling.")

    if st.session_state["custom_city_info"] is not None:
        active_info = st.session_state["custom_city_info"]
        active_city = active_info["name"]
        active_coords = {"lat": active_info["lat"], "lon": active_info["lon"], "code": active_info["code"]}
        if st.button("Clear Custom Search (Return to List)", use_container_width=True):
            st.session_state["custom_city_info"] = None
            st.rerun()
    else:
        active_city = selected_dropdown
        active_coords = api.CITIES[selected_dropdown]

    st.divider()
    alarm_limit = float(
        st.slider(
            "2. Your Personal Safety Alert Limit (PM2.5 µg/m³)",
            min_value=15,
            max_value=250,
            value=75,
            step=5,
            help="Hours with PM2.5 below this line are highlighted in green as safe for outdoor activities. WHO safe limit is 15 µg/m³; Pakistan NEQS is 35 µg/m³.",
        )
    )

    use_live = st.toggle(
        "3. Live Internet Updates",
        value=True,
        help="Turn ON to fetch real-time data from Open-Meteo. Turn OFF to test offline saved cache mode.",
    )
    if st.button("🔄 Refresh Live Data Now", use_container_width=True):
        st.session_state["refresh_token"] += 1
        st.rerun()

    st.divider()
    st.markdown(
        "**Quick Reference Limits (PM2.5):**\n"
        "- 🟢 **0 – 15 µg/m³:** WHO Clean Air Limit\n"
        "- 🟢 **15 – 35 µg/m³:** Pakistan NEQS Safe Limit\n"
        "- 🟠 **35 – 150 µg/m³:** Moderate to Unhealthy Smog\n"
        "- 🔴 **150+ µg/m³:** Hazardous Smog Alert"
    )


# --------------------------------------------------------------------------- #
# Hero Header & Beginner Glossary
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="hero">
  <h1>🌫️ City Smog, Air Quality & Outdoor Safety Advisor</h1>
  <p>Check real-time air pollution (PM2.5, PM10 & AQI), find the safest hours of the day to step outside,
  compare Pakistani cities, analyze sensor logs, and calculate air-purifier & mask protection.</p>
</div>
""",
    unsafe_allow_html=True,
)
render_terms_guide()


# --------------------------------------------------------------------------- #
# Fetch Active City Data
# --------------------------------------------------------------------------- #
live_res, live_df, live_summary = cached_live_fetch(
    active_city, use_live, st.session_state["refresh_token"], active_coords
)


# --------------------------------------------------------------------------- #
# Main Navigation Tabs
# --------------------------------------------------------------------------- #
tab_live, tab_rank, tab_csv, tab_tools = st.tabs([
    "📡 1. Live City Air Quality & Forecast",
    "🏆 2. Pakistan City Ranking",
    "📂 3. Upload & Analyze CSV Logs",
    "🧮 4. Room Purifier & Mask Calculator",
])


# =========================================================================== #
# TAB 1: LIVE CITY AIR QUALITY & 48-HOUR FORECAST
# =========================================================================== #
with tab_live:
    c_badge, c_msg = st.columns([1.4, 3.6])
    c_badge.markdown(
        status_pill(live_res.status_label, "green" if live_res.is_live else "amber"),
        unsafe_allow_html=True,
    )
    c_msg.caption(f"{live_res.message}  |  Station ID: `{api.station_id_for(active_city, active_coords)}`")

    if live_df is None or live_df.empty:
        st.warning("No valid hourly records are available for this location.")
    else:
        now_ts = pd.to_datetime(live_res.now)
        idx_now = int((live_df["timestamp"] - now_ts).abs().idxmin())
        cur_row = live_df.loc[idx_now]
        cur_api = live_res.current or {}

        def _val(api_key: str, row_col: str) -> float:
            v = cur_api.get(api_key)
            if v is not None and np.isfinite(float(v)):
                return float(v)
            return float(cur_row[row_col]) if pd.notna(cur_row[row_col]) else float("nan")

        pm25_now = _val("pm2_5", "pm2_5")
        pm10_now = _val("pm10", "pm10")
        dust_now = _val("dust", "dust")
        wind_now = _val("wind_speed_10m", "wind_speed")
        temp_now = _val("temperature_2m", "temperature")

        aqi_score, aqi_label, _ = an.pm25_to_aqi(pm25_now)
        status_text, status_tone = an.pm25_status(pm25_now)

        st.markdown(
            f"### 📍 Current Conditions in **{active_city}** &nbsp; {status_pill(status_text, status_tone)}",
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric(
            "PM2.5 (Fine Smoke)",
            f"{pm25_now:.1f} µg/m³" if np.isfinite(pm25_now) else "—",
            delta=f"{pm25_now - alarm_limit:+.0f} vs Your Limit" if np.isfinite(pm25_now) else None,
            delta_color="inverse",
            help="Fine smoke particles that enter deep into lungs. Lower is safer.",
        )
        m2.metric(
            "US-EPA AQI Score",
            f"{aqi_score}" if aqi_score is not None else "—",
            delta=aqi_label,
            delta_color="off",
            help="Standard 0–500 Air Quality Index derived from PM2.5.",
        )
        m3.metric(
            "PM10 (Coarse Dust)",
            f"{pm10_now:.1f} µg/m³" if np.isfinite(pm10_now) else "—",
            help="Coarse dust particles from roads and construction. Pakistan safe limit is 150 µg/m³.",
        )
        m4.metric(
            "Airborne Dust",
            f"{dust_now:.1f} µg/m³" if np.isfinite(dust_now) else "—",
            help="Windblown surface mineral dust concentration.",
        )
        m5.metric(
            "Wind Speed",
            f"{wind_now:.1f} km/h" if np.isfinite(wind_now) else "—",
            help="Winds above 8 km/h help blow smog away; calm winds trap pollution.",
        )
        m6.metric(
            "Temperature",
            f"{temp_now:.1f} °C" if np.isfinite(temp_now) else "—",
            help="Cold night temperatures often trap smog close to the ground.",
        )

        # Upcoming safe outdoor windows + city map
        upcoming_wins = an.safe_forecast_windows(live_df, now_ts, alarm_limit)
        col_advice, col_map = st.columns([2.2, 1.0])

        with col_advice:
            st.markdown("#### 🕒 When Is It Safe to Go Outside Next?")
            if upcoming_wins:
                for w in upcoming_wins[:4]:
                    st.success(
                        f"**Safe Outdoor Window:** `{w['start']:%a %d %b, %I:%M %p}` to "
                        f"`{w['end']:%I:%M %p}` ({w['length']} hours) — "
                        f"Expected average PM2.5: **{w['mean_pm25']:.0f} µg/m³**"
                    )
            else:
                best_blk = an.least_polluted_forecast(live_df, now_ts, length=3)
                extra = ""
                if best_blk:
                    extra = (
                        f" The least-polluted 3-hour period is **`{best_blk['start']:%a %I:%M %p}` to "
                        f"`{best_blk['end']:%I:%M %p}`** (average **{best_blk['mean_pm25']:.0f} µg/m³**)."
                    )
                st.warning(
                    f"No upcoming 2-hour block drops below your **{alarm_limit:.0f} µg/m³** safety limit.{extra}"
                )

            st.markdown("#### 🏥 Daily Action Advice (Schools, Clinics & Families)")
            guides = an.activity_guidance(pm25_now, alarm_limit)
            g1, g2, g3 = st.columns(3)
            g1.info(f"**🏫 Schools & Students**\n\n{guides['Schools']}")
            g2.info(f"**🏥 Clinics & Patients**\n\n{guides['Clinics']}")
            g3.info(f"**👨‍👩‍👧 Families & Outdoor Walk**\n\n{guides['Families']}")

        with col_map:
            st.markdown("#### 🗺️ Monitoring Location")
            st.map(pd.DataFrame({"lat": [live_res.lat], "lon": [live_res.lon]}), zoom=10, height=265)
            st.caption(f"Coordinates: {live_res.lat:.4f}° N, {live_res.lon:.4f}° E")

        st.divider()
        st.markdown("#### 📈 Past 72 Hours & Next 48 Hours Forecast")
        st.pyplot(viz.plot_live_forecast(live_df, now_ts, alarm_limit, upcoming_wins))
        st.info(f"💡 **What This Chart Shows:** {an.summarize_live_chart(live_df, now_ts, alarm_limit, upcoming_wins)}")

        # Weather correlation & 24-hour pattern for the live city
        corr_live = an.smog_correlation(live_df)
        prof_live, _ = an.hourly_profile(live_df)
        wins_live = an.safe_hour_windows(prof_live, alarm_limit)
        fb_live = an.least_polluted_window(prof_live, 3)

        c_left, c_right = st.columns(2)
        with c_left:
            st.pyplot(viz.plot_hourly_profile(prof_live, alarm_limit, wins_live, fb_live))
            st.info(f"💡 **What This Chart Shows:** {an.summarize_hourly_chart(prof_live, alarm_limit, wins_live, fb_live)}")
        with c_right:
            st.pyplot(viz.plot_correlation(live_df, corr_live))
            if corr_live["notes"]:
                st.info("💡 **What This Chart Shows:** " + " ".join(corr_live["notes"][:2]))

        render_data_cleaning_box(live_summary, title="Live API Data Cleaning Summary")


# =========================================================================== #
# TAB 2: LIVE PAKISTAN CITY SMOG RANKING (LEADERBOARD)
# =========================================================================== #
with tab_rank:
    st.markdown("### 🏆 Live Air Quality Ranking Across Major Pakistani Cities")
    st.caption(
        "Compare real-time PM2.5 and US-EPA AQI across 9 major cities in Pakistan to see where air quality is cleanest or most severe right now."
    )

    if not use_live:
        st.warning("Live Internet Updates are turned OFF in the sidebar. Switch them ON to load the live multi-city leaderboard.")
    else:
        with st.spinner("Fetching live air quality across major Pakistani cities..."):
            lb_rows = cached_leaderboard(st.session_state["refresh_token"])

        if not lb_rows:
            st.warning("Unable to reach the live server right now. Check your internet connection and click Refresh.")
        else:
            enriched = []
            for rank_idx, row in enumerate(lb_rows, start=1):
                aqi_v, aqi_c, _ = an.pm25_to_aqi(row["PM2.5 (µg/m³)"])
                enriched.append({
                    "Rank": f"#{rank_idx}",
                    "City": row["City"],
                    "PM2.5 (µg/m³)": row["PM2.5 (µg/m³)"],
                    "PM10 (µg/m³)": row["PM10 (µg/m³)"],
                    "US-EPA AQI": aqi_v,
                    "Air Quality Level": aqi_c,
                })
            lb_df = pd.DataFrame(enriched)

            worst = enriched[0]
            cleanest = enriched[-1]
            k1, k2, k3 = st.columns(3)
            k1.metric("Most Polluted City Right Now", worst["City"], f"{worst['PM2.5 (µg/m³)']} µg/m³ (AQI {worst['US-EPA AQI']})", delta_color="inverse")
            k2.metric("Cleanest Major City Right Now", cleanest["City"], f"{cleanest['PM2.5 (µg/m³)']} µg/m³ (AQI {cleanest['US-EPA AQI']})", delta_color="off")
            k3.metric("Cities Above Your Safety Limit", f"{sum(r['PM2.5 (µg/m³)'] > alarm_limit for r in enriched)} of {len(enriched)}", f"Limit: {alarm_limit:.0f} µg/m³", delta_color="off")

            st.pyplot(viz.plot_leaderboard(lb_rows, alarm_limit))
            st.info(
                f"💡 **What This Chart Shows:** **{worst['City']}** currently has the highest smog level at "
                f"**{worst['PM2.5 (µg/m³)']} µg/m³** ({worst['Air Quality Level']}), while **{cleanest['City']}** has the cleanest air at "
                f"**{cleanest['PM2.5 (µg/m³)']} µg/m³**."
            )
            st.dataframe(lb_df, use_container_width=True, hide_index=True)


# =========================================================================== #
# TAB 3: UPLOAD & ANALYZE HISTORICAL CSV SENSOR LOGS
# =========================================================================== #
with tab_csv:
    st.markdown("### 📂 Upload & Analyze Air-Quality CSV Files")
    st.caption(
        "Upload any raw air-quality CSV file—even if it has missing values, duplicate timestamps, or sensor spikes. "
        "Our cleaning pipeline automatically repairs the file, finds the safest hours, and generates downloadable reports."
    )

    u1, u2 = st.columns([3.2, 1.3])
    uploaded = u1.file_uploader(
        "Upload your CSV file (Required columns: station_id, timestamp, pm2_5; Optional: pm10, dust, wind_speed, temperature)",
        type=["csv"],
    )
    if u2.button("Load Built-In Sample Logs (350 Rows)", use_container_width=True):
        st.session_state["sample_requested"] = True

    raw_df: pd.DataFrame | None = None
    source_name = ""
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            source_name = f"Uploaded file: {uploaded.name}"
        except Exception:  # noqa: BLE001
            st.error("Could not read this file. Please upload a valid comma-separated (.csv) file.")
    elif st.session_state["sample_requested"]:
        raw_df = safe_load_sample_csv()
        source_name = "Built-in multi-station dataset (sample_smog_logs.csv)"

    if raw_df is None:
        st.info("👆 Upload your own CSV file above, or click **Load Built-In Sample Logs** to test the automated data cleaning and analysis tools.")
    else:
        try:
            clean_df, summary = dc.clean_air_data(raw_df)
            render_data_cleaning_box(summary, title=f"CSV Cleaning Summary — {source_name}")

            if clean_df.empty:
                st.error("No valid rows remained after removing invalid station IDs and timestamps.")
            else:
                all_stations = sorted(clean_df["station_id"].unique())
                chosen_stations = st.multiselect(
                    "Filter by Monitoring Station",
                    all_stations,
                    default=all_stations,
                    help="Select one or more monitoring stations to compare their pollution trends.",
                )
                view_df = clean_df[clean_df["station_id"].isin(chosen_stations)] if chosen_stations else clean_df

                stats_df = an.station_stats(view_df, alarm_limit)
                corr_csv = an.smog_correlation(view_df)
                prof_csv, _ = an.hourly_profile(view_df)
                wins_csv = an.safe_hour_windows(prof_csv, alarm_limit)
                fb_csv = an.least_polluted_window(prof_csv, 3)

                st.markdown("#### 📊 Station-by-Station Air Quality Summary")
                st.dataframe(stats_df, use_container_width=True, hide_index=True)

                st.pyplot(viz.plot_station_overview(view_df, alarm_limit))
                st.info("💡 **What This Chart Shows:** The top panel tracks smoothed PM2.5 levels across each station over time, while the bottom box-plot compares their median and typical pollution ranges.")

                st.pyplot(viz.plot_hourly_profile(prof_csv, alarm_limit, wins_csv, fb_csv))
                st.info(f"💡 **What This Chart Shows:** {an.summarize_hourly_chart(prof_csv, alarm_limit, wins_csv, fb_csv)}")

                st.pyplot(viz.plot_correlation(view_df, corr_csv))
                if corr_csv["notes"]:
                    st.info("💡 **What This Chart Shows:** " + " ".join(corr_csv["notes"]))

                st.markdown("#### ⬇️ Download Cleaned Data & Summary Report")
                meta = {
                    "source": source_name,
                    "start": f"{view_df['timestamp'].min():%Y-%m-%d %H:%M}",
                    "end": f"{view_df['timestamp'].max():%Y-%m-%d %H:%M}",
                }
                report_txt = an.build_text_report(meta, summary, stats_df, corr_csv, wins_csv, fb_csv, alarm_limit)
                d1, d2 = st.columns(2)
                d1.download_button(
                    "Download Cleaned Dataset (cleaned_smog_data.csv)",
                    data=view_df.to_csv(index=False).encode("utf-8"),
                    file_name="cleaned_smog_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                d2.download_button(
                    "Download Summary Report (smog_summary_report.txt)",
                    data=report_txt.encode("utf-8"),
                    file_name="smog_summary_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
        except ValueError as err:
            st.error(f"Missing required CSV columns: {err}")
        except Exception:  # noqa: BLE001
            st.error("An unexpected error occurred while processing this CSV file.")
            with st.expander("Technical Error Details"):
                st.code(traceback.format_exc())


# =========================================================================== #
# TAB 4: INDOOR AIR-PURIFIER & OUTDOOR MASK PROTECTION CALCULATOR
# =========================================================================== #
with tab_tools:
    st.markdown("### 🧮 Indoor Air-Purifier & Outdoor Mask Protection Calculator")
    st.caption(
        "Plan how to protect yourself indoors and outdoors using live or custom PM2.5 smog levels."
    )

    default_out = 150.0
    if live_df is not None and not live_df.empty and pd.notna(live_df["pm2_5"].iloc[-1]):
        default_out = float(np.clip(live_df["pm2_5"].iloc[-1], 10.0, 500.0))

    outdoor_pm = float(
        st.slider(
            "Current Outdoor Smog Level (PM2.5 µg/m³)",
            min_value=10,
            max_value=500,
            value=int(round(default_out)),
            step=5,
            help="Automatically defaults to your selected city's latest reading, or slide to test severe winter smog scenarios.",
        )
    )

    st.divider()
    col_purifier, col_commute = st.columns([1.25, 1.0], gap="large")

    # ---- Left Column: Indoor Air-Purifier Sizing ----
    with col_purifier:
        st.markdown("#### 🏠 1. Room Air-Purifier Sizing Calculator")
        st.caption("Find out what purifier capacity (CADR) you need and how fast it will clean a closed room.")

        r1, r2, r3 = st.columns(3)
        length_m = r1.number_input("Room Length (m)", min_value=1.5, max_value=40.0, value=5.0, step=0.5)
        width_m = r2.number_input("Room Width (m)", min_value=1.5, max_value=40.0, value=4.0, step=0.5)
        height_m = r3.number_input("Ceiling Height (m)", min_value=2.0, max_value=8.0, value=3.0, step=0.2)

        s1, s2 = st.columns(2)
        ach_target = float(
            s1.slider(
                "Room Air Cleaning Speed (ACH)",
                min_value=2.0,
                max_value=8.0,
                value=5.0,
                step=0.5,
                help="How many times per hour the entire room air is filtered. 5 ACH is recommended during heavy smog.",
            )
        )
        sealing = s2.selectbox(
            "Room Window & Door Sealing",
            list(an.SEALING.keys()),
            index=1,
            help="Older windows with gaps let more outdoor smoke leak inside.",
        )

        pur_res = an.purifier_sizing(length_m, width_m, height_m, ach_target, sealing, outdoor_pm, alarm_limit)

        pm1, pm2, pm3 = st.columns(3)
        pm1.metric(
            "Purifier Power Needed",
            f"{pur_res.cadr_recommended:.0f} m³/h",
            f"{pur_res.cadr_cfm:.0f} CFM",
            delta_color="off",
            help="Look for a HEPA air purifier rated at or above this CADR number.",
        )
        pm2.metric(
            "Time to Reach Safe Air",
            "Already Safe" if pur_res.minutes_to_clean == 0 else ("Never (Seal Gaps)" if pur_res.minutes_to_clean is None else f"{pur_res.minutes_to_clean:.0f} mins"),
            help="Estimated minutes to clean the room after closing doors and windows.",
        )
        pm3.metric(
            "Indoor PM2.5 (Purifier ON)",
            f"{pur_res.steady_with_purifier:.0f} µg/m³",
            f"vs {pur_res.steady_no_purifier:.0f} µg/m³ OFF",
            delta_color="off",
            help="Steady indoor pollution level with purifier running versus turned off.",
        )

        st.success(f"**Recommended Category:** {pur_res.tier} (Room Volume: {pur_res.volume_m3:.0f} m³)")
        for note in pur_res.notes:
            st.caption(f"• {note}")

        st.pyplot(viz.plot_purifier(pur_res))
        st.info(f"💡 **What This Chart Shows:** {an.summarize_purifier_chart(pur_res)}")

    # ---- Right Column: Outdoor Travel & Mask Protection ----
    with col_commute:
        st.markdown("#### 😷 2. Outdoor Travel & Mask Protection Check")
        st.caption("Check how much smoke you breathe during daily travel and how much a mask protects you.")

        travel_mode = st.selectbox(
            "How Are You Traveling?",
            list(an.TRAVEL_MODES.keys()),
            help="Motorbike riders and runners breathe in much more outdoor air than passengers inside a closed AC car.",
        )
        trip_mins = st.slider(
            "Time Spent Outdoors (Minutes)",
            min_value=10,
            max_value=240,
            value=45,
            step=5,
            help="Total duration of your commute, walk, or outdoor activity.",
        )
        mask_type = st.selectbox(
            "Mask Type",
            list(an.MASK_EFFICIENCY.keys()),
            index=3,
            help="A properly fitted N95 or KN95 mask filters out ~94% of fine PM2.5 particles.",
        )

        commute_res = an.commute_exposure(outdoor_pm, travel_mode, trip_mins, mask_type)

        cm1, cm2 = st.columns(2)
        cm1.metric(
            "Filtered Air You Breathe",
            f"{commute_res['effective_pm25']} µg/m³",
            f"-{commute_res['reduction_pct']}% Blocked by Mask",
            delta_color="off",
        )
        cm2.metric(
            "Smoke Blocked by Mask",
            f"{commute_res['saved_ug']} µg",
            f"Inhaled: {commute_res['inhaled_ug']} µg",
            delta_color="off",
        )

        if commute_res["tone"] == "green":
            st.success(f"**Safety Verdict:** {commute_res['verdict']}")
        elif commute_res["tone"] == "amber":
            st.warning(f"**Safety Verdict:** {commute_res['verdict']}")
        else:
            st.error(f"**Safety Verdict:** {commute_res['verdict']}")

        st.markdown(
            """
            **Quick Mask Comparison Guide:**
            - **No Mask (0% protection):** Full exposure to toxic PM2.5 smoke.
            - **Cloth / Scarf (~25% protection):** Blocks large dust only; fine smoke passes straight through.
            - **Blue Surgical Mask (~55% protection):** Moderate filtering, but loose side gaps allow smoke inside.
            - **Fitted N95 / KN95 (~94% protection):** Best daily protection against severe city smog.
            """
        )