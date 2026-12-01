"""
app.py - City Smog, Air Quality & Outdoor Safety Advisor (Streamlit UI)
=======================================================================
Run:  streamlit run app.py

Tabs
  1. Live City Monitor                  - Open-Meteo live/cached data, safe windows
  2. Historical CSV & Smog Analytics    - bundled sample or user-uploaded CSV
  3. What-If Purifier & Safety Calc.    - room CADR / ACH sizing + activity guidance

Mandatory dashboard features
  * Data Health Box (top banner)
  * What-If calculator
  * Custom CSV upload + clean CSV / TXT report download
"""
from __future__ import annotations

import io
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

import analytics as an
import api_client
import data_cleaner as dc
import generate_sample_data
import visualizer as viz

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PATH = os.path.join(HERE, "sample_smog_logs.csv")
MAX_UPLOAD_MB = 20
LIVE_REFRESH_SECONDS = 30 * 60

st.set_page_config(page_title="Smog & Air Quality Advisor", page_icon="🌫️", layout="wide")

# --------------------------------------------------------------------------- #
# Styling - "Clinical & Environmental Telemetry"
# --------------------------------------------------------------------------- #
TONE_COLOR = {"green": "#16a34a", "amber": "#d97706", "red": "#dc2626",
              "grey": "#64748b", "teal": "#0f766e", "blue": "#2563eb"}

st.markdown("""
<style>
.stApp { background:#f3f7f8; }
.block-container { padding-top:1.2rem; max-width:1400px; }
[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #dbe5e8; }
.hero { background:linear-gradient(120deg,#0b3c49 0%,#0f766e 100%); color:#fff;
        padding:1.0rem 1.4rem; border-radius:14px; margin-bottom:.9rem; }
.hero h1 { color:#fff; font-size:1.55rem; margin:0; padding:0; letter-spacing:.01em; }
.hero p  { color:#cfe8e4; margin:.15rem 0 0 0; font-size:.88rem; }
.card { background:#fff; border:1px solid #dbe5e8; border-left:5px solid var(--accent,#0f766e);
        border-radius:10px; padding:.7rem .95rem; box-shadow:0 1px 2px rgba(16,37,45,.05); height:100%; }
.card .lbl { font-size:.68rem; letter-spacing:.07em; text-transform:uppercase; color:#5b6b73; font-weight:600; }
.card .val { font-size:1.6rem; font-weight:700; color:#10252d; line-height:1.25; }
.card .sub { font-size:.76rem; color:#5b6b73; }
.pill { display:inline-block; padding:.22rem .8rem; border-radius:999px; font-weight:700; font-size:.82rem; }
.pill.green { background:#dcfce7; color:#166534; } .pill.amber { background:#fef3c7; color:#92400e; }
.pill.red   { background:#fee2e2; color:#991b1b; } .pill.grey  { background:#e2e8f0; color:#334155; }
.hb-title { margin:.2rem 0 .4rem 0; font-size:.78rem; letter-spacing:.1em; text-transform:uppercase;
            color:#0f766e; font-weight:700; }
.winrow { background:#fff; border:1px solid #dbe5e8; border-left:5px solid #16a34a; border-radius:8px;
          padding:.45rem .8rem; margin-bottom:.4rem; font-size:.88rem; color:#10252d; }
.guide { background:#fff; border:1px solid #dbe5e8; border-radius:10px; padding:.7rem .9rem; height:100%; color:#10252d; }
.guide b { color:#0f766e; }
</style>
""", unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", tone: str = "teal") -> str:
    color = TONE_COLOR.get(tone, TONE_COLOR["teal"])
    return (f'<div class="card" style="--accent:{color}"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def pill(text: str, tone: str) -> str:
    return f'<span class="pill {tone}">{text}</span>'


def fmt(v, nd: int = 0, unit: str = "") -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:.{nd}f}{unit}"


# --------------------------------------------------------------------------- #
# Cached / session helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def run_pipeline(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Full cleaning pipeline (cached on the raw DataFrame)."""
    return dc.clean_dataframe(raw)


@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    """Load the bundled messy sample; regenerate it if the file is missing."""
    if not os.path.exists(SAMPLE_PATH):
        generate_sample_data.generate(SAMPLE_PATH)
    return pd.read_csv(SAMPLE_PATH)


def read_uploaded_csv(uploaded) -> pd.DataFrame:
    """Read an uploaded file defensively. Raises ValueError with a friendly message."""
    if uploaded.size == 0:
        raise ValueError("The uploaded file is empty.")
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_UPLOAD_MB} MB.")
    data = uploaded.getvalue()
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc, on_bad_lines="skip",
                             sep=None, engine="python")
            if df.empty and df.shape[1] == 0:
                raise ValueError("The file contains no readable columns.")
            return df
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The file is empty or has no header row.") from exc
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
            last_err = exc
    raise ValueError(f"Could not read this file as CSV ({last_err.__class__.__name__}). "
                     "Please upload a comma-separated .csv file.")


def ensure_live(city: str, use_live: bool, force: bool) -> None:
    """Fetch (or reload from cache) the live feed when needed and store it in session state."""
    key = (city, use_live)
    stale = time.time() - st.session_state.get("live_ts", 0) > LIVE_REFRESH_SECONDS
    if not (force or st.session_state.get("live_key") != key or (use_live and stale)):
        return
    with st.spinner(f"Loading {city} air-quality data…"):
        res = api_client.get_live_data(city, use_live)
    try:
        clean, summary = dc.clean_dataframe(res.frame)
    except dc.DataFormatError as exc:
        clean, summary = pd.DataFrame(columns=api_client.FRAME_COLUMNS), dc.empty_summary()
        summary["audit_log"] = [f"Live feed could not be cleaned: {exc}"]
    st.session_state.update(live=res, live_clean=clean, live_summary=summary,
                            live_key=key, live_ts=time.time())


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🌫️ Smog Advisor")
    st.caption("City Smog, Air Quality & Outdoor Safety")
    city = st.selectbox("City", list(api_client.CITIES.keys()), index=0)
    use_live = st.toggle("Use live API (Open-Meteo)", value=True,
                         help="Turn off to force the offline cache (cache/ folder).")
    force_refresh = st.button("🔄 Refresh live data")
    st.divider()
    st.markdown("**What-If safety limit**")
    alarm_limit = st.slider("Custom PM2.5 alarm limit (µg/m³)", 10, 300, 35, 5,
                            help="Used for charts, safe windows and purifier sizing.")
    st.caption(f"Reference: WHO 24 h = {an.WHO_24H_PM25:.0f}, Pakistan NEQS-based = "
               f"{an.NEQS_24H_PM25:.0f} µg/m³.")
    st.divider()
    st.caption("Estimates are for guidance only and are not medical advice.")

ensure_live(city, use_live, force_refresh)
live: api_client.LiveResult = st.session_state["live"]
live_df: pd.DataFrame = st.session_state["live_clean"]
live_summary: dict = st.session_state["live_summary"]

# --------------------------------------------------------------------------- #
# Historical dataset selection (needed early so the Data Health Box can use it)
# --------------------------------------------------------------------------- #
hist_df, hist_summary, hist_source, hist_error = None, dc.empty_summary(), "", ""
src_choice = st.session_state.get("hist_source_choice", "Bundled sample (350 messy rows)")
uploaded_file = st.session_state.get("hist_upload")

try:
    if src_choice.startswith("Upload"):
        if uploaded_file is not None:
            hist_source = f"Uploaded file: {uploaded_file.name}"
            hist_df, hist_summary = run_pipeline(read_uploaded_csv(uploaded_file))
        else:
            hist_error = "info:Upload a CSV file to analyse it."
    else:
        hist_source = "Bundled sample_smog_logs.csv"
        hist_df, hist_summary = run_pipeline(load_sample())
except (ValueError, dc.DataFormatError) as exc:
    hist_df, hist_summary = None, dc.empty_summary()
    hist_error = f"error:{exc}"
except Exception as exc:  # noqa: BLE001 - never show a traceback to the user
    hist_df, hist_summary = None, dc.empty_summary()
    hist_error = f"error:Unexpected problem while processing the file ({exc.__class__.__name__})."

# --------------------------------------------------------------------------- #
# Header + Data Health Box
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="hero"><h1>City Smog, Air Quality &amp; Outdoor Safety Advisor</h1>'
    '<p>Live PM2.5 / PM10 / dust telemetry for Pakistani cities · safest outdoor hours · '
    'indoor air-purifier sizing</p></div>', unsafe_allow_html=True)

total_raw = live_summary["total_raw_rows"] + hist_summary["total_raw_rows"]
rej_regex = live_summary["invalid_regex_rows"] + hist_summary["invalid_regex_rows"]
dups = live_summary["duplicate_rows_removed"] + hist_summary["duplicate_rows_removed"]
fixed = live_summary["missing_or_spike_rows_fixed"] + hist_summary["missing_or_spike_rows_fixed"]
dropped = live_summary["unrecoverable_rows_dropped"] + hist_summary["unrecoverable_rows_dropped"]
clean_rows = live_summary["clean_valid_rows"] + hist_summary["clean_valid_rows"]
status_tone = "green" if live.is_live else "amber"

st.markdown('<div class="hb-title">Data Health Box</div>', unsafe_allow_html=True)
hc = st.columns([1.5, 1, 1, 1, 1, 1])
hc[0].markdown(card("Data source", pill(live.status_label, status_tone),
                    live.mode.upper() + (f" · {live.fetched_at}" if live.fetched_at else ""),
                    status_tone), unsafe_allow_html=True)
hc[1].markdown(card("Total rows loaded", f"{total_raw:,}",
                    f"live {live_summary['total_raw_rows']} · CSV {hist_summary['total_raw_rows']}"),
               unsafe_allow_html=True)
hc[2].markdown(card("Rejected by Regex", f"{rej_regex:,}", "bad station IDs / timestamps",
                    "red" if rej_regex else "green"), unsafe_allow_html=True)
hc[3].markdown(card("Duplicates removed", f"{dups:,}", "same station + time",
                    "amber" if dups else "green"), unsafe_allow_html=True)
hc[4].markdown(card("Cleaned by Pandas", f"{fixed:,}", f"gaps/spikes fixed · {dropped} dropped",
                    "amber" if fixed else "green"), unsafe_allow_html=True)
hc[5].markdown(card("Clean valid rows", f"{clean_rows:,}", "used for analytics", "green"),
               unsafe_allow_html=True)
if not live.is_live:
    st.warning(live.message, icon="📡")
else:
    st.caption(live.message)

tab_live, tab_hist, tab_calc = st.tabs(
    ["📡 Live City Monitor", "📊 Historical CSV & Smog Analytics", "🧮 What-If Purifier & Safety Calculator"])

# =========================================================================== #
# TAB 1 - LIVE CITY MONITOR
# =========================================================================== #
with tab_live:
    if live_df.empty:
        st.error("No usable live data is available right now. Try again later or use the CSV tab.")
        now_ts, current_pm25 = pd.Timestamp.now(), float("nan")
    else:
        now_ts = pd.Timestamp(live.now)
        past = live_df[live_df["timestamp"] <= now_ts]
        snap = (past if not past.empty else live_df).sort_values("timestamp").iloc[-1]
        current_pm25 = float(snap["pm2_5"])
        label, tone = an.pm25_status(current_pm25)

        top = st.columns([2.2, 1, 1, 1, 1])
        top[0].markdown(card(f"{city} · PM2.5 now", f"{current_pm25:.0f} µg/m³",
                             f"{pill(label, tone)}<br>as of {snap['timestamp']:%d %b %H:%M}", tone),
                        unsafe_allow_html=True)
        top[1].markdown(card("PM10", fmt(snap["pm10"], 0), "µg/m³", "blue"), unsafe_allow_html=True)
        top[2].markdown(card("Dust", fmt(snap["dust"], 0), "µg/m³", "blue"), unsafe_allow_html=True)
        top[3].markdown(card("Wind", fmt(snap["wind_speed"], 1), "km/h", "teal"), unsafe_allow_html=True)
        top[4].markdown(card("Temperature", fmt(snap["temperature"], 1), "°C", "teal"), unsafe_allow_html=True)

        if current_pm25 > alarm_limit:
            st.error(f"🚨 PM2.5 ({current_pm25:.0f}) is above your alarm limit of {alarm_limit} µg/m³.")
        else:
            st.success(f"✅ PM2.5 ({current_pm25:.0f}) is within your alarm limit of {alarm_limit} µg/m³.")

        windows = an.safe_forecast_windows(live_df, now_ts, alarm_limit, min_len=2)
        left, right = st.columns([2.4, 1])
        with left:
            try:
                st.pyplot(viz.plot_live_forecast(live_df, now_ts, alarm_limit, windows))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Chart could not be drawn ({exc.__class__.__name__}).")
        with right:
            st.markdown("#### 🕒 Safest outdoor windows")
            st.caption(f"Upcoming hours with PM2.5 ≤ {alarm_limit} µg/m³ (≥ 2 h).")
            if windows:
                for w in windows[:6]:
                    st.markdown(
                        f'<div class="winrow"><b>{w["start"]:%a %d %b, %H:%M} – {w["end"]:%H:%M}</b><br>'
                        f'{w["length"]} h · mean {w["mean_pm25"]:.0f} µg/m³</div>', unsafe_allow_html=True)
            else:
                st.info("No upcoming window is under your alarm limit.")
                best = an.least_polluted_forecast(live_df, now_ts, 3)
                if best:
                    st.markdown(
                        f'<div class="winrow" style="border-left-color:#2563eb"><b>Least-polluted: '
                        f'{best["start"]:%a %d %b, %H:%M} – {best["end"]:%H:%M}</b><br>'
                        f'mean {best["mean_pm25"]:.0f} µg/m³ · wear an N95 if you must go out</div>',
                        unsafe_allow_html=True)
            st.markdown("#### 🧭 Right now")
            for who, text in an.activity_guidance(current_pm25, alarm_limit).items():
                st.markdown(f"**{who}:** {text}")

        with st.expander("Cleaning audit log for the live feed"):
            st.code("\n".join(live_summary.get("audit_log", [])) or "—")

# =========================================================================== #
# TAB 2 - HISTORICAL CSV & SMOG ANALYTICS
# =========================================================================== #
with tab_hist:
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.radio("Dataset", ["Bundled sample (350 messy rows)", "Upload my own CSV"],
                 key="hist_source_choice")
    with c2:
        st.file_uploader("Upload a (messy) air-quality CSV", type=["csv"], key="hist_upload",
                         help="Needs columns: station_id, timestamp, pm2_5 "
                              "(optional: pm10, dust, wind_speed, temperature).")
    template = "station_id,timestamp,pm2_5,pm10,dust,wind_speed,temperature\n" \
               "STN-LHR-001,2026-11-26T00:00,210.5,380.2,15.1,3.2,10.4\n"
    st.download_button("⬇️ Download CSV template", template, "smog_template.csv", "text/csv")

    kind, _, msg = hist_error.partition(":")
    if kind == "error":
        st.error(f"❌ {msg}")
    elif kind == "info":
        st.info(msg)

    if hist_df is not None and hist_df.empty:
        st.warning("No usable rows remained after cleaning (all rows were rejected or had no PM2.5 value). "
                   "See the audit log below.")
        st.code("\n".join(hist_summary["audit_log"]))
    if hist_df is not None and not hist_df.empty:
        st.caption(f"Source: {hist_source}")
        stations = sorted(hist_df["station_id"].unique())
        chosen = st.multiselect("Stations", stations, default=stations)
        view = hist_df[hist_df["station_id"].isin(chosen)] if chosen else hist_df

        hc2 = st.columns(4)
        stats = an.station_stats(view, alarm_limit)
        corr = an.smog_correlation(view)
        profile, _counts = an.hourly_profile(view)
        windows_h = an.safe_hour_windows(profile, alarm_limit, min_len=2)
        fallback_h = None if windows_h else an.least_polluted_window(profile, 3)
        pm_all = view["pm2_5"].to_numpy(float)
        label_h, tone_h = an.pm25_status(float(np.nanmean(pm_all)))
        hc2[0].markdown(card("Mean PM2.5", fmt(np.nanmean(pm_all), 0, " µg/m³"), pill(label_h, tone_h), tone_h),
                        unsafe_allow_html=True)
        hc2[1].markdown(card("Peak PM2.5", fmt(np.nanmax(pm_all), 0, " µg/m³"), "after cleaning", "red"),
                        unsafe_allow_html=True)
        hc2[2].markdown(card("Peak ratio", fmt(an.peak_ratio(pm_all), 2), "max ÷ mean", "amber"),
                        unsafe_allow_html=True)
        hc2[3].markdown(card("% hours over alarm",
                             fmt(100 * float(np.nanmean(pm_all > alarm_limit)), 0, "%"),
                             f"limit {alarm_limit} µg/m³", "amber"), unsafe_allow_html=True)

        try:
            st.pyplot(viz.plot_station_overview(view, alarm_limit))
            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown("#### 🕒 Safest outdoor hours")
                if windows_h:
                    for w in windows_h[:4]:
                        st.markdown(f'<div class="winrow"><b>{an.fmt_hour(w["start_hour"])} – '
                                    f'{an.fmt_hour(w["end_hour"])}</b> · {w["length"]} h · '
                                    f'mean {w["mean_pm25"]:.0f} µg/m³</div>', unsafe_allow_html=True)
                elif fallback_h:
                    st.warning(f"No hour block is below {alarm_limit} µg/m³. Least-polluted: "
                               f"{an.fmt_hour(fallback_h['start_hour'])}–{an.fmt_hour(fallback_h['end_hour'])} "
                               f"(mean {fallback_h['mean_pm25']:.0f} µg/m³).")
                else:
                    st.info("Not enough data to find safe hours.")
            with cc2:
                st.markdown("#### 🌬️ Wind & inversion link")
                for n in corr["notes"]:
                    st.markdown(f"- {n}")
            st.pyplot(viz.plot_hourly_profile(profile, alarm_limit, windows_h, fallback_h))
            st.pyplot(viz.plot_correlation(view, corr))
        except Exception as exc:  # noqa: BLE001
            st.error(f"A chart could not be drawn ({exc.__class__.__name__}).")

        st.markdown("#### Station statistics (PM2.5, µg/m³)")
        st.dataframe(stats, hide_index=True)
        with st.expander("Cleaning audit log"):
            st.code("\n".join(hist_summary["audit_log"]))
            st.json({k: v for k, v in hist_summary.items() if k != "audit_log"}, expanded=False)

        # ---- downloads --------------------------------------------------- #
        meta = {"source": hist_source,
                "start": f"{view['timestamp'].min():%Y-%m-%d %H:%M}",
                "end": f"{view['timestamp'].max():%Y-%m-%d %H:%M}"}
        report = an.build_text_report(meta, hist_summary, stats, corr, windows_h, fallback_h, alarm_limit,
                                      st.session_state.get("last_purifier"))
        out_csv = view.copy()
        out_csv["timestamp"] = out_csv["timestamp"].dt.strftime("%Y-%m-%dT%H:%M")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download cleaned CSV", out_csv.to_csv(index=False),
                           "cleaned_smog_data.csv", "text/csv")
        d2.download_button("⬇️ Download .txt summary report", report, "smog_summary_report.txt", "text/plain")

# =========================================================================== #
# TAB 3 - WHAT-IF PURIFIER & SAFETY CALCULATOR
# =========================================================================== #
with tab_calc:
    st.markdown("#### Room & purifier What-If")
    in_col, out_col = st.columns([1, 1.5])
    with in_col:
        unit = st.radio("Units", ["Meters", "Feet"], horizontal=True)
        step_max = (20.0, 12.0) if unit == "Meters" else (65.0, 40.0)
        dflt = (5.0, 4.0, 3.0) if unit == "Meters" else (16.0, 13.0, 10.0)
        L = st.number_input(f"Room length ({unit.lower()})", 1.0, step_max[0] * 2, dflt[0], 0.5)
        W = st.number_input(f"Room width ({unit.lower()})", 1.0, step_max[0] * 2, dflt[1], 0.5)
        H = st.number_input(f"Room height ({unit.lower()})", 1.0, step_max[1], dflt[2], 0.1)
        sealing = st.select_slider("Room sealing quality", ["Leaky", "Standard", "Well-Sealed"], "Standard")
        ach = st.slider("Target air changes per hour (ACH)", 1.0, 8.0, 5.0, 0.5,
                        help="Schools/clinics often target 4-6 ACH of filtered air.")
        sources = ["Live current PM2.5", "Peak (95th pct) of loaded CSV", "Manual value"]
        src = st.radio("Outdoor PM2.5 level", sources)
        manual = st.number_input("Manual outdoor PM2.5 (µg/m³)", 1.0, 1000.0, 180.0, 5.0,
                                 disabled=(src != sources[2]))
        st.caption(f"Alarm limit (sidebar): **{alarm_limit} µg/m³**")

    if src == sources[0]:
        outdoor = current_pm25 if np.isfinite(current_pm25) else manual
    elif src == sources[1] and hist_df is not None and not hist_df.empty:
        outdoor = float(np.nanpercentile(hist_df["pm2_5"].to_numpy(float), 95))
    else:
        outdoor = manual

    to_m = 1.0 if unit == "Meters" else 0.3048
    try:
        res = an.purifier_sizing(L * to_m, W * to_m, H * to_m, ach, sealing, float(outdoor), float(alarm_limit))
        st.session_state["last_purifier"] = res
    except (ValueError, ZeroDivisionError) as exc:
        res = None
        out_col.error(f"Cannot compute: {exc}")

    if res is not None:
        with out_col:
            k = st.columns(3)
            k[0].markdown(card("Required CADR", f"{res.cadr_recommended:,.0f} m³/h",
                               f"{res.cadr_cfm:,.0f} CFM · incl. 20% margin", "teal"), unsafe_allow_html=True)
            ttc = "0 min" if res.minutes_to_clean == 0 else (
                "n/a" if res.minutes_to_clean is None else f"{res.minutes_to_clean:.0f} min")
            k[1].markdown(card("Time to clean room", ttc, f"down to {alarm_limit} µg/m³", "blue"),
                          unsafe_allow_html=True)
            k[2].markdown(card("Room volume", f"{res.volume_m3:,.0f} m³",
                               f"{res.floor_area_m2:,.0f} m² floor", "grey"), unsafe_allow_html=True)
            _, otone = an.pm25_status(outdoor)
            k2 = st.columns(3)
            k2[0].markdown(card("Outdoor PM2.5", f"{outdoor:.0f}", pill(an.pm25_status(outdoor)[0], otone), otone),
                           unsafe_allow_html=True)
            k2[1].markdown(card("Indoor, no purifier", f"{res.steady_no_purifier:.0f}",
                                f"{res.sealing} room · µg/m³",
                                an.pm25_status(res.steady_no_purifier)[1]), unsafe_allow_html=True)
            k2[2].markdown(card("Indoor, with purifier", f"{res.steady_with_purifier:.0f}", "steady state · µg/m³",
                                an.pm25_status(res.steady_with_purifier)[1]), unsafe_allow_html=True)
            st.markdown(f"**Recommended purifier:** {res.tier}")
            st.caption(f"Driven by: ACH target → {res.cadr_for_ach:,.0f} m³/h · "
                       f"alarm limit → {res.cadr_for_limit:,.0f} m³/h (the larger one is used).")
            for n in res.notes:
                st.info(n)
            try:
                st.pyplot(viz.plot_purifier(res))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Chart could not be drawn ({exc.__class__.__name__}).")

        st.markdown("#### Outdoor activity guidance at this PM2.5")
        gl = an.activity_guidance(float(outdoor), alarm_limit)
        g = st.columns(3)
        for col, (who, icon) in zip(g, (("Schools", "🏫"), ("Clinics", "🏥"), ("Families", "👨‍👩‍👧"))):
            col.markdown(f'<div class="guide"><b>{icon} {who}</b><br>{gl[who]}</div>', unsafe_allow_html=True)
        st.caption("Model: steady-state mass balance C_in = P·a·C_out / (a + k + CADR/V). "
                   "Indicative estimate only; real performance depends on filter condition and room leakage.")
