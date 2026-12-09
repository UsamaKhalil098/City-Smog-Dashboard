from __future__ import annotations

from datetime import datetime, timedelta
import logging
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v2 as components_v2

_GEO_LOGGER = logging.getLogger("envirocast.geolocation")

from analytics import (
    AQI_METHODOLOGY_LABEL,
    NEQS_24H_PM25_UGM3,
    WHO_24H_PM10_UGM3,
    aggregate_temporal,
    build_city_rankings,
    build_summary_report_pdf,
    build_summary_report_txt,
    city_outdoor_safety_assessment,
    classify_aqi,
    compare_cities_analytics,
    outdoor_activity_advisory,
    pm25_to_us_aqi,
    purifier_calculator,
    summarize_smog_metrics,
    summarize_weather_metrics,
    weather_pollution_correlations,
)
from api_client import (
    AUTO_LOG_CSV,
    CITIES,
    LOG_RETENTION_DAYS,
    LiveResult,
    PKT_TZ,
    SUGGESTED_PAKISTAN_CITIES,
    SmogForecastResult,
    WeatherForecastResult,
    delete_logged_records,
    detect_ip_location,
    empty_trash_records,
    fetch_city_areas_snapshot,
    fetch_historical_window,
    fetch_multi_city_snapshot,
    fetch_smog_forecast,
    fetch_weather_forecast,
    get_live_data,
    init_db,
    load_logged_history,
    load_trash_records,
    load_uploaded_records,
    log_five_minute_snapshot,
    nearest_supported_city,
    now_pkt_str,
    restore_trash_records,
    save_uploaded_records,
    search_city_live,
    set_background_logger_enabled,
    start_background_logger,
)
from data_cleaner import (
    clean_air_data,
    clean_smog_dataset,
    clean_weather_dataset,
    prepare_uploaded_csv,
)
from visualizer import (
    BRAND_NAME,
    BRAND_TAGLINE,
    EMERALD_DEEP,
    EMERALD_PRIMARY,
    NAVY_PRIMARY,
    TEAL_BLUE,
    build_aqi_ranking_list_html,
    build_city_safety_precautions_html,
    build_hourly_smog_cards_html,
    build_hourly_weather_cards_html,
    build_seven_day_smog_cards_html,
    build_seven_day_weather_cards_html,
    envirocast_logo_html,
    get_envirocast_logo_pil,
    matplotlib_pdf_trend_chart_png,
    plotly_pakistan_map,
    smog_aqi_chart,
    smog_dust_chart,
    smog_intensity_icon,
    smog_pm10_chart,
    smog_pm25_chart,
    weather_condition_icon,
    weather_humidity_chart,
    weather_temperature_chart,
    weather_wind_chart,
)

PAGES: list[tuple[str, str]] = [
    ("Overview", "📊"),
    ("Weather Forecast", "🌤️"),
    ("Smog Forecast", "🌫️"),
    ("Pakistan Map", "🗺️"),
    ("Analytics", "📈"),
    ("Outdoor Safety & Data Management", "🛡️"),
]

PROVINCES: list[str] = [
    "All Provinces",
    "Punjab",
    "Sindh",
    "Khyber Pakhtunkhwa",
    "Balochistan",
    "Islamabad",
    "Azad Jammu & Kashmir",
    "Gilgit-Baltistan",
]


def _province_matches(prov_val: Any, selected_prov: str) -> bool:
    """Matches province filter labels (including Islamabad / ICT and AJK aliases)."""
    if not selected_prov or selected_prov in {"All Provinces", "All Pakistan"}:
        return True
    p_norm = str(prov_val or "").strip().lower()
    sel_norm = selected_prov.strip().lower()
    if sel_norm == "islamabad":
        return p_norm in {"islamabad", "islamabad capital territory"}
    if sel_norm == "azad jammu & kashmir":
        return p_norm in {"azad jammu & kashmir", "azad kashmir", "ajk"}
    return p_norm == sel_norm


def _fmt(val: Any, suffix: str = "", decimals: int = 1, na: str = "N/A") -> str:
    """Missing values ko zero nahi dikhata; sirf real numbers format krta hai."""
    if val is None or isinstance(val, bool):
        return na
    try:
        f = float(val)
    except (TypeError, ValueError):
        return na
    if not np.isfinite(f):
        return na
    if decimals == 0:
        return f"{int(round(f))}{suffix}"
    return f"{f:.{decimals}f}{suffix}"


def _fmt_pkt_ampm(ts_val: Any, include_date: bool = True) -> str:
    """PKT timestamp ko 12-hour AM/PM format mn convert krta hai."""
    if ts_val is None or (isinstance(ts_val, float) and pd.isna(ts_val)):
        return "N/A"
    raw = str(ts_val).replace(" PKT", "").strip()
    if not raw or raw == "N/A":
        return "N/A"
    dt = pd.to_datetime(raw, errors="coerce")
    if pd.isna(dt):
        return str(ts_val)
    if include_date:
        return dt.strftime("%d %b %Y, %I:%M %p PKT")
    return dt.strftime("%I:%M %p PKT")


def _compact_html(raw: str) -> str:
    """Strips leading indentation so Streamlit Markdown never renders HTML as code lines."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def _inject_styles() -> None:
    """EnviroCast cohesive theme: emerald green (#12A861/#0F8F6E), deep teal-blue (#0E5A7A), dark navy (#0F1E2E)."""
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #E7F5EF 0%, #ECF6FA 100%);
            color: #0F1E2E;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #DCF2EA 0%, #EDF8F4 100%);
            border-right: 1px solid #B5DFD1;
        }
        .sci-topbar {
            background: linear-gradient(135deg, #0F8F6E 0%, #0E5A7A 58%, #0F1E2E 100%);
            border: 1px solid #0E5A7A;
            border-radius: 12px;
            padding: 13px 20px;
            margin-bottom: 14px;
            box-shadow: 0 4px 14px rgba(14, 90, 122, 0.22);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
        }
        .sci-brand-wrap {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .sci-brand-title {
            font-size: 22px;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: 0.3px;
            line-height: 1.15;
            margin: 0;
        }
        .sci-brand-sub {
            font-size: 12.5px;
            color: rgba(255, 255, 255, 0.94);
            margin: 3px 0 0 0;
        }
        .sci-pill {
            background: rgba(255, 255, 255, 0.15);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.34);
            border-radius: 999px;
            padding: 5px 12px;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
        }
        .sci-pill-live {
            background: #FFFFFF;
            color: #0F8F6E;
            border: 1px solid #FFFFFF;
        }
        .sci-pill-warn {
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
        }
        .sci-search-hdr {
            font-size: 13px;
            font-weight: 700;
            color: #0F1E2E;
            margin-bottom: 4px;
        }
        .sci-sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 4px 2px 10px 2px;
            margin-bottom: 8px;
            border-bottom: 1px solid #B5DFD1;
            text-align: left;
        }
        .sci-sidebar-brand-name {
            font-size: 16.5px;
            font-weight: 800;
            color: #0F1E2E;
            line-height: 1.15;
            letter-spacing: 0.2px;
        }
        .sci-sidebar-brand-tag {
            font-size: 10.5px;
            font-weight: 600;
            color: #0E5A7A;
            line-height: 1.25;
            margin-top: 2px;
        }
        .sci-search-chip {
            background: linear-gradient(180deg, #E2F4EC 0%, #D3ECE2 100%);
            border: 1px solid #8CCFB8;
            color: #0F5E4A;
            border-radius: 8px;
            padding: 6px 10px;
            font-size: 12px;
            font-weight: 600;
            margin: 6px 0;
        }
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stPopover"] > button,
        [data-testid="stPopover"] > div > button,
        [data-testid="stPopoverButton"] {
            background: linear-gradient(180deg, #E5F5EE 0%, #D1ECE1 100%) !important;
            color: #0F1E2E !important;
            border: 1px solid #8CCFB8 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            min-height: 38px !important;
            box-shadow: 0 1px 4px rgba(15, 143, 110, 0.08) !important;
            transition: all 0.15s ease !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stPopover"] > button:hover,
        [data-testid="stPopover"] > div > button:hover,
        [data-testid="stPopoverButton"]:hover {
            background: linear-gradient(180deg, #D5EFE4 0%, #BEE4D5 100%) !important;
            border-color: #12A861 !important;
            color: #0E5A7A !important;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #12A861 0%, #0F8F6E 55%, #0E5A7A 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid #0E5A7A !important;
            box-shadow: 0 2px 6px rgba(14, 90, 122, 0.24) !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #0F9455 0%, #0D7B5F 55%, #0B4A65 100%) !important;
            color: #FFFFFF !important;
        }
        [data-testid="stSegmentedControl"],
        [data-testid="stSegmentedControl"] > div,
        [data-baseweb="button-group"] {
            background: #D9EFE6 !important;
            border: 1px solid #96D4BE !important;
            border-radius: 10px !important;
            padding: 3px !important;
            gap: 4px !important;
        }
        [data-baseweb="button-group"] button,
        [data-testid="stBaseButton-segmented_control"] {
            background: #EAF7F1 !important;
            color: #0F1E2E !important;
            border: 1px solid #A4DAC6 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        [data-baseweb="button-group"] button:hover,
        [data-testid="stBaseButton-segmented_control"]:hover {
            background: #CEEBE0 !important;
            border-color: #12A861 !important;
            color: #0E5A7A !important;
        }
        [data-baseweb="button-group"] button[aria-checked="true"],
        [data-baseweb="button-group"] button[aria-pressed="true"],
        [data-testid="stBaseButton-segmented_controlActive"] {
            background: linear-gradient(135deg, #12A861 0%, #0F8F6E 55%, #0E5A7A 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid #0E5A7A !important;
            font-weight: 700 !important;
        }
        [data-testid="stRadio"] div[role="radiogroup"] {
            background: #D9EFE6;
            border: 1px solid #96D4BE;
            border-radius: 10px;
            padding: 6px 10px;
            gap: 8px;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {
            background-color: #EFF9F5 !important;
            border-color: #96D4BE !important;
            color: #0F1E2E !important;
            border-radius: 10px !important;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(180deg, #F2FAF7 0%, #E1F3EC 100%);
            border: 1px solid #A7DAD0;
            border-radius: 12px;
            padding: 10px 14px;
            box-shadow: 0 1px 4px rgba(15, 143, 110, 0.06);
        }
        .sci-card {
            background: linear-gradient(180deg, #F2FAF7 0%, #E1F3EC 100%);
            border: 1px solid #A7DAD0;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 2px 6px rgba(15, 143, 110, 0.08);
            margin-bottom: 10px;
        }
        .sci-overview-panel {
            background: linear-gradient(135deg, #D9EFE7 0%, #E4F1FA 100%);
            border: 1px solid #AEDBD0;
            border-radius: 14px;
            padding: 14px 16px 12px 16px;
            margin-bottom: 14px;
            box-shadow: 0 3px 10px rgba(14, 90, 122, 0.09);
        }
        .sci-card-ov {
            background: linear-gradient(180deg, #F2FAF7 0%, #E1F3EC 100%);
            border: 1px solid #A7DAD0;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 2px 6px rgba(15, 143, 110, 0.08);
            margin-bottom: 10px;
        }
        .sci-stat-card {
            background: linear-gradient(180deg, #F2FAF7 0%, #E1F3EC 100%);
            border: 1px solid #A7DAD0;
            border-radius: 10px;
            padding: 10px 12px;
            min-height: 76px;
            box-shadow: 0 1px 4px rgba(15, 143, 110, 0.06);
            margin-bottom: 8px;
        }
        .sci-stat-lbl {
            font-size: 11.5px;
            font-weight: 600;
            color: #475569;
            margin-bottom: 4px;
        }
        .sci-stat-val {
            font-size: 16px;
            font-weight: 800;
            color: #0F1E2E;
            line-height: 1.25;
            overflow-wrap: anywhere;
            word-break: break-word;
        }
        .sci-card-wx {
            background: linear-gradient(180deg, #F2FAF7 0%, #E1F3EC 100%);
            border: 1px solid #A7DAD0;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 6px rgba(15, 143, 110, 0.08);
            margin-bottom: 10px;
        }
        .sci-card-smog {
            background: #F3F6F9;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 2px 6px rgba(15, 30, 46, 0.04);
            margin-bottom: 10px;
        }
        .sci-card-title {
            font-size: 12px;
            font-weight: 600;
            color: #475569;
            margin-bottom: 4px;
        }
        .sci-card-val {
            font-size: 22px;
            font-weight: 800;
            color: #0F1E2E;
            line-height: 1.2;
        }
        .sci-card-sub {
            font-size: 11px;
            color: #475569;
            margin-top: 4px;
        }
        .sci-section-hdr {
            font-size: 16px;
            font-weight: 700;
            color: #0F1E2E;
            margin: 10px 0 8px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initializes session state with Islamabad until user explicitly turns on live location or searches."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"
    if "custom_cities" not in st.session_state:
        st.session_state["custom_cities"] = {}
    if "use_live" not in st.session_state:
        st.session_state["use_live"] = True
    if "search_active" not in st.session_state:
        st.session_state["search_active"] = False
    if "search_error" not in st.session_state:
        st.session_state["search_error"] = ""
    if "pending_clear_search" not in st.session_state:
        st.session_state["pending_clear_search"] = False
    if "location_tracking_active" not in st.session_state:
        st.session_state["location_tracking_active"] = False
    if "location_trigger_pending" not in st.session_state:
        st.session_state["location_trigger_pending"] = False
    if "location_nonce" not in st.session_state:
        st.session_state["location_nonce"] = 0
    if "location_handled_nonce" not in st.session_state:
        st.session_state["location_handled_nonce"] = -1
    if "location_status" not in st.session_state:
        st.session_state["location_status"] = "idle"
    if "manual_city_locked" not in st.session_state:
        st.session_state["manual_city_locked"] = False
    if "gps_coords" not in st.session_state:
        st.session_state["gps_coords"] = None
    if "location_notice" not in st.session_state:
        st.session_state["location_notice"] = ""
    if "location_notice_type" not in st.session_state:
        st.session_state["location_notice_type"] = "info"
    if "detected_city" not in st.session_state or not st.session_state["detected_city"]:
        st.session_state["detected_city"] = "Islamabad"
    if "detected_source" not in st.session_state:
        st.session_state["detected_source"] = "Islamabad"
    if "selected_city" not in st.session_state or not st.session_state["selected_city"]:
        st.session_state["selected_city"] = "Islamabad"
    if "selection_mode" not in st.session_state:
        st.session_state["selection_mode"] = "Islamabad"
    if "refresh_nonce" not in st.session_state:
        st.session_state["refresh_nonce"] = 0

    if st.session_state.get("pending_clear_search"):
        st.session_state["city_search_box"] = None
        st.session_state["pending_clear_search"] = False

    # Process URL GPS query params once if passed directly (e.g. direct deep link or automated tests), then clear
    q_params = st.query_params
    if (
        "gps_lat" in q_params
        and "gps_lon" in q_params
        and not st.session_state.get("gps_applied")
        and not st.session_state.get("manual_city_locked", False)
    ):
        try:
            glat = float(q_params["gps_lat"])
            glon = float(q_params["gps_lon"])
            if np.isfinite(glat) and np.isfinite(glon):
                _apply_gps_coordinates(glat, glon, accuracy_m=None, source_tag="browser GPS")
                st.session_state["gps_applied"] = True
                _clear_geo_query_params()
        except (TypeError, ValueError):
            _clear_geo_query_params()
    elif (
        q_params.get("gps_status") == "denied"
        and not st.session_state.get("gps_denied_handled")
        and not st.session_state.get("manual_city_locked", False)
    ):
        st.session_state["gps_denied_handled"] = True
        st.session_state["location_trigger_pending"] = False
        _clear_geo_query_params()
        _apply_ip_or_islamabad_fallback(reason="permission denied")


def _all_city_options() -> list[str]:
    opts = list(CITIES.keys())
    for k in st.session_state.get("custom_cities", {}).keys():
        if k not in opts:
            opts.append(k)
    return opts


def _search_city_options() -> list[str]:
    opts: list[str] = []
    for name in list(CITIES.keys()) + list(st.session_state.get("custom_cities", {}).keys()) + SUGGESTED_PAKISTAN_CITIES:
        if name not in opts:
            opts.append(name)
    return opts


def _clear_geo_query_params() -> None:
    """Clears stale geolocation query params so old coords never override fresh or manual choices."""
    for qp_key in ("gps_lat", "gps_lon", "gps_status"):
        try:
            if qp_key in st.query_params:
                del st.query_params[qp_key]
        except Exception:
            pass


def _city_coords(city_name: str) -> tuple[float, float, dict[str, Any] | None]:
    gps_meta = st.session_state.get("gps_coords")
    if (
        isinstance(gps_meta, dict)
        and gps_meta.get("city") == city_name
        and st.session_state.get("location_status") == "gps"
        and not st.session_state.get("manual_city_locked", False)
    ):
        base_info = CITIES.get(city_name) or st.session_state.get("custom_cities", {}).get(city_name) or CITIES["Islamabad"]
        return float(gps_meta["lat"]), float(gps_meta["lon"]), base_info
    if city_name in CITIES:
        info = CITIES[city_name]
        return float(info["lat"]), float(info["lon"]), info
    custom = st.session_state.get("custom_cities", {}).get(city_name)
    if custom:
        return float(custom["lat"]), float(custom["lon"]), custom
    fallback = CITIES["Islamabad"]
    return float(fallback["lat"]), float(fallback["lon"]), fallback


def _select_city(
    city_name: str,
    mode_label: str = "Manually Selected",
    clear_search: bool = False,
    mark_search_active: bool = False,
) -> bool:
    clean_name = (city_name or "").strip()
    if not clean_name:
        return False
    if clean_name not in CITIES and clean_name not in st.session_state.get("custom_cities", {}):
        geo = search_city_live(clean_name)
        if geo:
            clean_name = str(geo["name"])
            st.session_state["custom_cities"][clean_name] = geo
        else:
            return False
    st.session_state["selected_city"] = clean_name
    st.session_state["selection_mode"] = mode_label
    st.session_state["search_active"] = bool(mark_search_active)
    st.session_state["search_error"] = ""
    # Prevent any pending/stale background geolocation from overwriting the user's manual selection
    st.session_state["manual_city_locked"] = True
    st.session_state["location_trigger_pending"] = False
    st.session_state["location_status"] = "manual"
    st.session_state["gps_coords"] = None
    st.session_state["location_notice"] = ""
    _clear_geo_query_params()
    if clear_search:
        st.session_state["pending_clear_search"] = True
    return True


def _clear_search_only(clear_text: bool = True) -> None:
    """Clears the search input box and error state without resetting the currently selected city."""
    st.session_state["search_active"] = False
    st.session_state["search_error"] = ""
    if clear_text:
        st.session_state["pending_clear_search"] = True


def _on_google_search_change() -> None:
    """Handles autocomplete city selection, Enter-to-select custom cities, and clearing search without resetting city."""
    picked = st.session_state.get("city_search_box")
    if picked is None or not str(picked).strip():
        _clear_search_only(clear_text=False)
        return

    q = str(picked).strip()
    if _select_city(q, mode_label=f"Searched: {q}", clear_search=False, mark_search_active=True):
        return

    st.session_state["search_error"] = f"City '{q}' was not found. Please check the spelling or try another city."


@st.cache_resource
def _get_browser_geo_component() -> Any:
    """Registers an unsandboxed v2 JS component to query browser GPS cleanly without page reloads."""
    geo_js = """
    export default function(component) {
        const { data, setTriggerValue } = component;
        const nonce = Number((data && data.nonce) || 0);
        if (!nonce) return;

        window.__envirocastGeoHandled = window.__envirocastGeoHandled || {};
        if (window.__envirocastGeoHandled[nonce]) return;
        window.__envirocastGeoHandled[nonce] = true;

        let settled = false;
        const finish = (payload) => {
            if (settled) return;
            settled = true;
            try { clearTimeout(failsafeTimer); } catch (_e) {}
            setTriggerValue('geo', { ...payload, nonce });
        };

        const failsafeTimer = setTimeout(() => {
            finish({ status: 'timeout', reason: 'browser GPS timed out' });
        }, 11500);

        if (!navigator || !navigator.geolocation) {
            finish({ status: 'unavailable', reason: 'browser geolocation API unavailable' });
            return;
        }

        const onOk = (pos) => {
            finish({
                status: 'ok',
                lat: Number(pos.coords.latitude),
                lon: Number(pos.coords.longitude),
                accuracy_m: pos.coords.accuracy != null ? Number(pos.coords.accuracy) : null,
            });
        };

        // First try high-accuracy GPS; if unavailable or timed out (common on laptops/desktops), try network Wi-Fi geo before falling back to IP
        navigator.geolocation.getCurrentPosition(
            onOk,
            (err) => {
                if (err && err.code === 1) {
                    finish({ status: 'denied', reason: 'permission denied' });
                    return;
                }
                navigator.geolocation.getCurrentPosition(
                    onOk,
                    (err2) => {
                        const rsn = (err2 && err2.code === 1)
                            ? 'permission denied'
                            : ((err2 && err2.code === 3) ? 'timed out' : 'unavailable');
                        finish({ status: err2 && err2.code === 1 ? 'denied' : 'unavailable', reason: rsn });
                    },
                    { enableHighAccuracy: false, timeout: 4000, maximumAge: 60000 }
                );
            },
            { enableHighAccuracy: true, timeout: 6500, maximumAge: 0 }
        );
    }
    """
    return components_v2.component("envirocast_browser_geo", js=geo_js)


def _apply_gps_coordinates(
    glat: float,
    glon: float,
    accuracy_m: float | None = None,
    source_tag: str = "browser GPS",
) -> str | None:
    """Applies verified finite GPS coordinates cleanly without fabricating data."""
    if not (np.isfinite(glat) and np.isfinite(glon)) or abs(glat) > 90.0 or abs(glon) > 180.0:
        return None
    near_c, dist_km = nearest_supported_city(glat, glon)
    acc_txt = f", ±{int(round(float(accuracy_m)))} m accuracy" if accuracy_m is not None and np.isfinite(float(accuracy_m)) else ""
    _GEO_LOGGER.info(
        "Browser GPS location found: city=%s lat=%.4f lon=%.4f dist_km=%.1f accuracy=%s",
        near_c, glat, glon, dist_km, accuracy_m,
    )
    st.session_state["detected_city"] = near_c
    st.session_state["detected_source"] = f"GPS Location ({near_c}, ~{dist_km} km)"
    st.session_state["selected_city"] = near_c
    st.session_state["selection_mode"] = st.session_state["detected_source"]
    st.session_state["gps_coords"] = {"city": near_c, "lat": glat, "lon": glon, "accuracy_m": accuracy_m}
    st.session_state["location_tracking_active"] = True
    st.session_state["location_trigger_pending"] = False
    st.session_state["manual_city_locked"] = False
    st.session_state["location_status"] = "gps"
    st.session_state["location_notice"] = (
        f"GPS location found: monitoring {near_c} ({glat:.4f}, {glon:.4f}, ~{dist_km} km from {source_tag}{acc_txt})."
    )
    st.session_state["location_notice_type"] = "success"
    return near_c


def _apply_ip_or_islamabad_fallback(reason: str = "unavailable") -> None:
    """Secondary fallback used strictly when browser GPS is denied, unavailable, or times out."""
    st.session_state["location_trigger_pending"] = False
    st.session_state["gps_coords"] = None

    if st.session_state.get("use_live", True):
        try:
            geo_ip = detect_ip_location(timeout=3.0)
            if geo_ip and geo_ip.get("city"):
                det_city = str(geo_ip["city"])
                provider = str(geo_ip.get("provider") or "IP API")
                raw_c = str(geo_ip.get("raw_city") or det_city)
                if geo_ip.get("is_custom") and geo_ip.get("lat") is not None and geo_ip.get("lon") is not None:
                    st.session_state["custom_cities"][det_city] = {
                        "name": det_city,
                        "lat": float(geo_ip["lat"]),
                        "lon": float(geo_ip["lon"]),
                        "province": str(geo_ip.get("region") or "Pakistan"),
                    }
                _GEO_LOGGER.warning(
                    "Browser GPS %s; using fallback location (IP via %s): %s (raw=%s)",
                    reason, provider, det_city, raw_c,
                )
                st.session_state["detected_city"] = det_city
                st.session_state["detected_source"] = f"Fallback IP ({det_city} via {provider})"
                st.session_state["selected_city"] = det_city
                st.session_state["selection_mode"] = st.session_state["detected_source"]
                st.session_state["location_tracking_active"] = True
                st.session_state["location_status"] = "ip_fallback"
                st.session_state["location_notice"] = (
                    f"Using fallback location ({det_city} via {provider} IP lookup because browser GPS was {reason}). "
                    "Note: ISP gateways may route through another city; use Search City anytime if needed."
                )
                st.session_state["location_notice_type"] = "warning"
                return
        except Exception:
            pass

    _GEO_LOGGER.warning("Browser GPS %s and IP fallback unavailable; keeping Islamabad active.", reason)
    st.session_state["detected_city"] = "Islamabad"
    st.session_state["detected_source"] = "Islamabad"
    st.session_state["selected_city"] = "Islamabad"
    st.session_state["selection_mode"] = "Islamabad"
    st.session_state["location_tracking_active"] = False
    st.session_state["location_status"] = "default_fallback"
    st.session_state["location_notice"] = (
        f"Using fallback location: Islamabad (browser GPS was {reason} and IP location was unavailable)."
    )
    st.session_state["location_notice_type"] = "warning"


def _process_geolocation_trigger(geo_val: Any) -> bool:
    """Handles fresh browser geolocation payload from components.v2 without losing page/tab state."""
    if not isinstance(geo_val, dict):
        return False
    cur_nonce = int(st.session_state.get("location_nonce", 0))
    val_nonce = int(geo_val.get("nonce", -1))
    if val_nonce != cur_nonce or val_nonce <= int(st.session_state.get("location_handled_nonce", -1)):
        return False
    if st.session_state.get("manual_city_locked", False):
        st.session_state["location_trigger_pending"] = False
        st.session_state["location_handled_nonce"] = val_nonce
        return False

    st.session_state["location_handled_nonce"] = val_nonce
    st.session_state["location_trigger_pending"] = False
    status = str(geo_val.get("status") or "unavailable")
    if status == "ok":
        try:
            glat = float(geo_val["lat"])
            glon = float(geo_val["lon"])
            acc_v = geo_val.get("accuracy_m")
            acc_f = float(acc_v) if acc_v is not None else None
            if _apply_gps_coordinates(glat, glon, accuracy_m=acc_f, source_tag="browser GPS"):
                return True
        except (TypeError, ValueError):
            pass

    reason = str(geo_val.get("reason") or status or "unavailable")
    _apply_ip_or_islamabad_fallback(reason=reason)
    return True


def _activate_live_location_tracking() -> None:
    """Starts a fresh browser-first GPS location lookup (never locks onto stale IP data beforehand)."""
    _clear_geo_query_params()
    st.session_state["location_nonce"] = int(st.session_state.get("location_nonce", 0)) + 1
    st.session_state["location_trigger_pending"] = True
    st.session_state["gps_denied_handled"] = False
    st.session_state["gps_applied"] = False
    st.session_state["manual_city_locked"] = False
    st.session_state["gps_coords"] = None

    # Clear any stale non-GPS city before browser responds so a bad cached IP city is never sticky
    if st.session_state.get("location_status") != "gps":
        st.session_state["detected_city"] = "Islamabad"
        st.session_state["detected_source"] = "Islamabad"
    st.session_state["selected_city"] = st.session_state.get("detected_city") or "Islamabad"
    st.session_state["selection_mode"] = "Detecting Location"
    st.session_state["location_status"] = "detecting"
    st.session_state["location_notice"] = (
        "Detecting your location... Checking browser GPS first (please allow location access if prompted)."
    )
    st.session_state["location_notice_type"] = "info"
    _clear_search_only(clear_text=True)


def _reset_to_my_location() -> None:
    """Re-runs fresh browser-first live location tracking and resets active city cleanly."""
    _activate_live_location_tracking()


@st.cache_data(ttl=600, show_spinner=False)
def _cached_overview_bundle(city: str, lat: float, lon: float, use_live: bool, nonce: int) -> dict[str, Any]:
    _ = nonce
    custom_c = {"lat": lat, "lon": lon}
    live_res: LiveResult = get_live_data(city, use_live=use_live, custom_coords=custom_c)
    clean_df, rejected_df, audit = clean_air_data(
        live_res.frame,
        default_city=city,
        default_origin="Open-Meteo API Estimate" if live_res.is_live else live_res.source_label,
        source_label=live_res.source_label,
    )
    working_df = clean_df if not clean_df.empty else live_res.frame
    smog_stats = summarize_smog_metrics(working_df)
    wx_stats = summarize_weather_metrics(working_df)
    return {
        "live": live_res,
        "clean_df": clean_df,
        "rejected_df": rejected_df,
        "audit": audit,
        "working_df": working_df,
        "smog_stats": smog_stats,
        "wx_stats": wx_stats,
    }


@st.cache_data(ttl=600, show_spinner=False)
def _cached_weather_bundle(city: str, lat: float, lon: float, days: int, use_live: bool, nonce: int) -> dict[str, Any]:
    _ = nonce
    wx_res: WeatherForecastResult = fetch_weather_forecast(city, lat, lon, forecast_days=days, use_live=use_live)
    clean_h24, h_audit = clean_weather_dataset(
        wx_res.hourly_24h,
        city=city,
        default_origin="Open-Meteo API Estimate" if wx_res.mode == "live" else "Forecast Estimate",
        source_label=wx_res.source_label,
    )
    clean_daily, d_audit = clean_weather_dataset(
        wx_res.daily,
        city=city,
        default_origin="Forecast Estimate",
        source_label=wx_res.source_label,
    )
    return {
        "wx": wx_res,
        "clean_h24": clean_h24 if not clean_h24.empty else wx_res.hourly_24h,
        "clean_daily": clean_daily if not clean_daily.empty else wx_res.daily,
        "h_audit": h_audit,
        "d_audit": d_audit,
    }


@st.cache_data(ttl=600, show_spinner=False)
def _cached_smog_bundle(city: str, lat: float, lon: float, days: int, use_live: bool, nonce: int) -> dict[str, Any]:
    _ = nonce
    smog_res: SmogForecastResult = fetch_smog_forecast(city, lat, lon, forecast_days=days, use_live=use_live)
    clean_h24, h_audit = clean_smog_dataset(
        smog_res.hourly_24h,
        city=city,
        default_origin="Open-Meteo API Estimate" if smog_res.mode == "live" else "Forecast Estimate",
        source_label=smog_res.source_label,
    )
    clean_daily, d_audit = clean_smog_dataset(
        smog_res.daily,
        city=city,
        default_origin="Forecast Estimate",
        source_label=smog_res.source_label,
    )
    return {
        "smog": smog_res,
        "clean_h24": clean_h24 if not clean_h24.empty else smog_res.hourly_24h,
        "clean_daily": clean_daily if not clean_daily.empty else smog_res.daily,
        "h_audit": h_audit,
        "d_audit": d_audit,
    }


@st.cache_data(ttl=900, show_spinner=False)
def _cached_multi_city_snap(use_live: bool, nonce: int) -> pd.DataFrame:
    _ = nonce
    try:
        city_keys = [c for c, m in CITIES.items() if m.get("tier") != "area"]
        return fetch_multi_city_snapshot(city_keys, use_live=use_live)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def _cached_city_areas_snap(city: str, lat: float, lon: float, use_live: bool, nonce: int) -> pd.DataFrame:
    _ = nonce
    try:
        return fetch_city_areas_snapshot(city, lat, lon, use_live=use_live)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def _cached_historical_window(city: str, lat: float, lon: float, past_days: int, use_live: bool, nonce: int) -> pd.DataFrame:
    _ = nonce
    return fetch_historical_window(city, lat, lon, past_days=past_days, use_live=use_live)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_logged_history(nonce: int) -> pd.DataFrame:
    _ = nonce
    return load_logged_history()


@st.cache_data(ttl=900, show_spinner=False)
def _cached_rankings_bundle(use_live: bool, nonce: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    snap = _cached_multi_city_snap(use_live, nonce)
    return build_city_rankings(snap, top_n=10)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_analytics_exports(
    city: str,
    lat: float,
    lon: float,
    prov_lbl: str,
    src_lbl: str,
    start_key: str,
    end_key: str,
    use_live: bool,
    nonce: int,
) -> tuple[bytes, bytes, str]:
    bundle = _cached_overview_bundle(city, lat, lon, use_live, nonce)
    df: pd.DataFrame = bundle["working_df"].copy()
    if not df.empty and "timestamp" in df.columns and start_key and end_key:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        s_dt = pd.to_datetime(start_key).date()
        e_dt = pd.to_datetime(end_key).date()
        df = df[(df["timestamp"].dt.date >= s_dt) & (df["timestamp"].dt.date <= e_dt)]
    s_stats = summarize_smog_metrics(df)
    w_stats = summarize_weather_metrics(df)
    corrs = weather_pollution_correlations(df)
    gen_pkt = now_pkt_str("%d %b %Y, %I:%M %p PKT")
    trend_png = matplotlib_pdf_trend_chart_png(df, city=city)
    txt_b = build_summary_report_txt(city, s_stats, w_stats, fetched_pkt=gen_pkt).encode("utf-8")
    pdf_b = build_summary_report_pdf(
        city,
        s_stats,
        w_stats,
        fetched_pkt=gen_pkt,
        province=prov_lbl,
        source_label=src_lbl,
        df=df,
        audit=bundle.get("audit"),
        correlations=corrs,
        chart_png_bytes=trend_png,
    )
    return txt_b, pdf_b, gen_pkt


def _render_sidebar() -> None:
    """Cohesive navigation sidebar: compact EnviroCast logo + brand header, 6 nav items, and live search."""
    with st.sidebar:
        sb_logo = envirocast_logo_html(height_px=38, badge=False)
        st.markdown(
            _compact_html(
                f"""
                <div class="sci-sidebar-brand">
                    {sb_logo}
                    <div>
                        <div class="sci-sidebar-brand-name">
                            <span style="color:{EMERALD_PRIMARY};">Enviro</span><span style="color:{NAVY_PRIMARY};">Cast</span>
                        </div>
                        <div class="sci-sidebar-brand-tag">{BRAND_TAGLINE}</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        # 6 navigation buttons (active page highlighted, zero filled dots)
        for page_name, icon in PAGES:
            is_active = st.session_state["active_page"] == page_name
            btn_label = f"{icon}  {'▶ ' if is_active else ''}{page_name}"
            if st.button(
                btn_label,
                key=f"nav_{page_name}",
                width="stretch",
                type="primary" if is_active else "secondary",
            ):
                st.session_state["active_page"] = page_name
                st.rerun()

        st.divider()

        # Google-style live recommendation search bar (autocomplete + Enter-to-select; clear keeps selected city)
        st.markdown('<div class="sci-search-hdr">🔍 Search City</div>', unsafe_allow_html=True)
        cur_city = st.session_state.get("selected_city") or st.session_state.get("detected_city") or "Islamabad"
        st.caption(f"Observing: **{cur_city}**")

        search_opts = _search_city_options()
        if st.session_state.get("search_active") and cur_city in search_opts:
            if st.session_state.get("city_search_box") != cur_city:
                st.session_state["city_search_box"] = cur_city

        sb_kwargs: dict[str, Any] = {"index": None} if "city_search_box" not in st.session_state else {}
        st.selectbox(
            "Search City",
            options=search_opts,
            accept_new_options=True,
            filter_mode="fuzzy",
            placeholder="Type any city & press Enter...",
            key="city_search_box",
            on_change=_on_google_search_change,
            label_visibility="collapsed",
            **sb_kwargs,
        )

        if st.session_state.get("search_error"):
            st.warning(st.session_state["search_error"])

        if st.session_state.get("search_active") or st.session_state.get("city_search_box"):
            if st.button("✕ Clear Search", key="btn_clear_search", width="stretch"):
                _clear_search_only(clear_text=True)
                st.rerun()

        if st.button("🎯 Detect / Reset My Location", key="sidebar_reset_location", width="stretch"):
            _reset_to_my_location()
            st.rerun()

        st.divider()
        st.session_state["use_live"] = st.toggle(
            "Live API Polling",
            value=bool(st.session_state["use_live"]),
            key="toggle_live_api",
        )
        set_background_logger_enabled(bool(st.session_state["use_live"]))


def _render_topbar(active_city: str | None, live_mode: str, current_cond: str) -> None:
    """Top hero header on main screen: EnviroCast logo, brand title, tagline, city, live status, and PKT time."""
    pkt_now = now_pkt_str("%a, %d %b %Y — %I:%M:%S %p PKT")
    city_txt = active_city if active_city else "Islamabad"
    badge_cls = "sci-pill sci-pill-live" if live_mode == "live" else "sci-pill sci-pill-warn"
    status_lbl = "Live Connected" if live_mode == "live" else f"Mode: {live_mode.title()}"
    hero_logo = envirocast_logo_html(height_px=48, badge=True)

    st.markdown(
        _compact_html(
            f"""
            <div class="sci-topbar">
                <div class="sci-brand-wrap">
                    {hero_logo}
                    <div>
                        <div class="sci-brand-title">{BRAND_NAME}</div>
                        <div class="sci-brand-sub">{BRAND_TAGLINE} • {city_txt} • {current_cond}</div>
                    </div>
                </div>
                <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
                    <span class="{badge_cls}">{status_lbl}</span>
                    <span class="sci-pill">🕒 {pkt_now}</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    c_ref, c_rst, _ = st.columns([1.2, 1.8, 5.0])
    with c_ref:
        if st.button("🔄 Refresh", key="topbar_refresh", width="stretch"):
            st.session_state["refresh_nonce"] = int(st.session_state.get("refresh_nonce", 0)) + 1
            st.cache_data.clear()
            st.rerun()
    with c_rst:
        if st.button("🎯 Reset to My Location", key="topbar_reset", width="stretch"):
            _reset_to_my_location()
            st.rerun()


def _metric_card_html(icon: str, title: str, value_str: str, sub_str: str, accent_color: str = EMERALD_DEEP, card_cls: str = "sci-card") -> str:
    return _compact_html(
        f"""
        <div class="{card_cls}" style="border-top:3px solid {accent_color};">
            <div class="sci-card-title">{icon} {title}</div>
            <div class="sci-card-val" style="color:{accent_color};">{value_str}</div>
            <div class="sci-card-sub">{sub_str}</div>
        </div>
        """
    )


def _stat_card_html(label: str, value_str: str, accent_color: str = NAVY_PRIMARY) -> str:
    return _compact_html(
        f"""
        <div class="sci-stat-card">
            <div class="sci-stat-lbl">{label}</div>
            <div class="sci-stat-val" style="color:{accent_color};">{value_str}</div>
        </div>
        """
    )


def _render_timeframe_bar(key: str, options: list[str], default: str = "1 Day") -> str:
    selected = st.segmented_control(
        "Select Graph Timeframe",
        options=options,
        default=default,
        selection_mode="single",
        key=key,
        width="stretch",
        label_visibility="collapsed",
    )
    return selected if isinstance(selected, str) and selected in options else default


def _slice_timeframe_df(
    city: str,
    lat: float,
    lon: float,
    base_df: pd.DataFrame,
    timeframe: str,
    use_live: bool,
    nonce: int,
    forecast_forward: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Builds a real data slice for the chosen graph timeframe across Overview, Weather, Smog, and Analytics."""
    now_naive = datetime.now(PKT_TZ).replace(tzinfo=None)
    logged_df = _logged_city_series(city)

    if timeframe in {"Last 5m", "Last 10m"}:
        mins = 5 if timeframe == "Last 5m" else 10
        if not logged_df.empty:
            sub = logged_df[(logged_df["timestamp"] >= now_naive - timedelta(minutes=mins)) & (logged_df["timestamp"] <= now_naive)]
            if not sub.empty:
                return sub, f"Showing {len(sub)} real 5-minute logged reading(s) in the {timeframe} window."
        return pd.DataFrame(), (
            f"No 5-minute logged readings recorded for {city} in the {timeframe} window yet. "
            "Click 'Capture 5-Min Point Now' or wait for the 5-minute background logger."
        )

    work = base_df.copy() if isinstance(base_df, pd.DataFrame) else pd.DataFrame()
    if not work.empty:
        if "timestamp" not in work.columns:
            for c in ("time_pkt", "timestamp_pkt", "time"):
                if c in work.columns:
                    work["timestamp"] = work[c]
                    break
        if "timestamp" in work.columns:
            work["timestamp"] = pd.to_datetime(work["timestamp"].astype(str).str.replace(" PKT", "", regex=False), errors="coerce")
            work = work.dropna(subset=["timestamp"])

    if forecast_forward and timeframe in {"1 Day", "3 Days", "5 Days", "1 Week", "15 Days"}:
        fwd_map = {"1 Day": 1, "3 Days": 3, "5 Days": 5, "1 Week": 7, "15 Days": 15}
        fwd_days = fwd_map[timeframe]
        if work.empty:
            return pd.DataFrame(), f"No forecast data available for {timeframe}."
        end_dt = now_naive + timedelta(days=fwd_days)
        sliced = work[(work["timestamp"] >= now_naive - timedelta(hours=1)) & (work["timestamp"] <= end_dt)].sort_values("timestamp")
        if sliced.empty:
            sliced = work.sort_values("timestamp").head(fwd_days * 24)
        return sliced, f"Showing {len(sliced)} real forecast points for {timeframe}."

    if timeframe in {"5 Days", "1 Week", "1 Month"} and not forecast_forward:
        days_map = {"5 Days": 5, "1 Week": 7, "1 Month": 30}
        p_days = days_map[timeframe]
        hist_api = _cached_historical_window(city, lat, lon, p_days, use_live, nonce)
        frames = [f for f in [hist_api, work, logged_df] if not f.empty]
        if not frames:
            return pd.DataFrame(), f"No data available for {timeframe}."
        combined = pd.concat(frames, ignore_index=True)
        combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
        combined = combined.dropna(subset=["timestamp"]).sort_values("timestamp")
        combined = combined.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
        cutoff = now_naive - timedelta(days=p_days)
        sliced = combined[(combined["timestamp"] >= cutoff) & (combined["timestamp"] <= now_naive)]
        if sliced.empty:
            sliced = combined[combined["timestamp"] <= now_naive]
        return sliced, f"Showing {len(sliced)} real observations over {timeframe} (up to {_fmt_pkt_ampm(now_naive)})."

    delta_map = {
        "Last 1 Hour": timedelta(hours=1),
        "12 Hours": timedelta(hours=12),
        "1 Day": timedelta(days=1),
        "3 Days": timedelta(days=3),
    }
    delta = delta_map.get(timeframe, timedelta(days=1))
    frames = [f for f in [work, logged_df] if not f.empty]
    if not frames:
        return pd.DataFrame(), f"No data available for {timeframe}."
    combined = pd.concat(frames, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
    combined = combined.dropna(subset=["timestamp"]).sort_values("timestamp")
    combined = combined.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    cutoff = now_naive - delta
    sliced = combined[(combined["timestamp"] >= cutoff) & (combined["timestamp"] <= now_naive)]
    if timeframe == "Last 1 Hour" and len(sliced) < 2:
        up_to_now = combined[combined["timestamp"] <= now_naive]
        if not up_to_now.empty:
            sliced = up_to_now.tail(2)
    return sliced, f"Showing {len(sliced)} real observations for {timeframe} (up to {_fmt_pkt_ampm(now_naive)})."


def _logged_city_series(city: str) -> pd.DataFrame:
    """Converts 5-minute logged CSV/SQLite history for the active city into standard chart columns."""
    hist = _cached_logged_history(int(st.session_state.get("refresh_nonce", 0)))
    if hist.empty or "city_name" not in hist.columns:
        return pd.DataFrame()
    sub = hist[hist["city_name"].astype(str).str.lower() == city.strip().lower()].copy()
    if sub.empty:
        return pd.DataFrame()
    ts_col = "timestamp_pkt" if "timestamp_pkt" in sub.columns else "timestamp"
    sub["timestamp"] = pd.to_datetime(sub[ts_col].astype(str).str.replace(" PKT", "", regex=False), errors="coerce")
    sub = sub.dropna(subset=["timestamp"]).sort_values("timestamp")
    rename_map = {"aqi": "us_aqi", "pm25": "pm2_5"}
    sub = sub.rename(columns={k: v for k, v in rename_map.items() if k in sub.columns and v not in sub.columns})
    return sub.reset_index(drop=True)


def _page_overview(city: str, lat: float, lon: float) -> None:
    """Page 1: Overview — seafoam-tinted frame, AM/PM timestamps, plain PM meanings, timeframe bar, 5 graphs."""
    bundle = _cached_overview_bundle(
        city, lat, lon, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
    )
    live_res: LiveResult = bundle["live"]
    work_df: pd.DataFrame = bundle["working_df"]
    smog_stats: dict[str, Any] = bundle["smog_stats"]
    wx_stats: dict[str, Any] = bundle["wx_stats"]
    curr: dict[str, Any] = live_res.current or {}

    latest_pm25 = smog_stats.get("pm25_latest")
    latest_aqi = pm25_to_us_aqi(latest_pm25) if latest_pm25 is not None else smog_stats.get("latest_aqi")
    if latest_aqi is None:
        latest_aqi = smog_stats.get("latest_aqi")
    latest_pm10 = smog_stats.get("pm10_latest")
    latest_temp = wx_stats.get("temp_latest_c")
    latest_hum = wx_stats.get("humidity_latest_pct")
    latest_wind = wx_stats.get("wind_latest_kmh")
    cls_info = classify_aqi(latest_aqi, latest_pm25)

    delta_aqi = smog_stats.get("trend_delta_aqi")
    trend_txt = f"Trend: {delta_aqi:+.1f} AQI" if delta_aqi is not None else "Trend: N/A"
    last_upd = _fmt_pkt_ampm(curr.get("timestamp") or live_res.api_fetched_pkt)

    st.markdown(
        _compact_html(
            f"""
            <div class="sci-overview-panel">
                <div style="font-size:15px;font-weight:800;color:#0F1E2E;margin-bottom:2px;">
                    📍 Observing: {city} ({lat:.4f}, {lon:.4f})
                </div>
                <div style="font-size:12px;color:#335163;">
                    Updated: {last_upd} • {live_res.source_label}
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    r1 = st.columns(4)
    aqi_basis = (
        "Basis: Observed/Model PM2.5 US-EPA"
        if live_res.is_live
        else f"Basis: {live_res.source_label} (PM2.5 US-EPA)"
    )
    with r1[0]:
        st.markdown(
            _metric_card_html(
                "🌫️",
                "US-EPA AQI (PM2.5)",
                _fmt(latest_aqi, "", 0),
                f"{cls_info['category']} • {trend_txt}<br><span style='color:#0F766E;'>{aqi_basis}</span>",
                cls_info["status_color"],
                "sci-card-ov",
            ),
            unsafe_allow_html=True,
        )
    with r1[1]:
        st.markdown(
            _metric_card_html("💨", "PM2.5 (Smoke)", _fmt(latest_pm25, " µg/m³", 1), f"Avg: {_fmt(smog_stats.get('pm25_avg'), ' µg/m³')}", "#7E22CE", "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with r1[2]:
        st.markdown(
            _metric_card_html("🌪️", "PM10 (Dust)", _fmt(latest_pm10, " µg/m³", 1), f"Avg: {_fmt(smog_stats.get('pm10_avg'), ' µg/m³')}", "#EA580C", "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with r1[3]:
        st.markdown(
            _metric_card_html("🌡️", "Temperature", _fmt(latest_temp, " °C", 1), f"Avg: {_fmt(wx_stats.get('temp_avg_c'), ' °C')}", "#D97706", "sci-card-ov"),
            unsafe_allow_html=True,
        )

    r2 = st.columns(4)
    with r2[0]:
        st.markdown(
            _metric_card_html("💧", "Humidity", _fmt(latest_hum, " %", 0), f"Avg: {_fmt(wx_stats.get('humidity_avg_pct'), ' %', 0)}", "#0284C7", "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with r2[1]:
        st.markdown(
            _metric_card_html("🍃", "Wind Speed", _fmt(latest_wind, " km/h", 1), f"Avg: {_fmt(wx_stats.get('wind_avg_kmh'), ' km/h')}", EMERALD_DEEP, "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with r2[2]:
        st.markdown(
            _metric_card_html("🏷️", "Pollution Category", cls_info["category"], f"Intensity: {cls_info['smog_intensity']}", cls_info["status_color"], "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with r2[3]:
        st.markdown(
            _metric_card_html("🕒", "Last Data Update", last_upd, f"Source: {live_res.source_label}", NAVY_PRIMARY, "sci-card-ov"),
            unsafe_allow_html=True,
        )

    st.caption(f"Data Transparency: {live_res.message}")

    # Compact Summary Statistics (custom responsive cards so category labels never clip)
    st.markdown('<div class="sci-section-hdr">Compact Summary Statistics</div>', unsafe_allow_html=True)
    s_cols = st.columns(6)
    stat_items = [
        ("Average AQI", _fmt(smog_stats.get("avg_aqi"), "", 1), NAVY_PRIMARY),
        ("Avg PM2.5 (Smoke)", _fmt(smog_stats.get("pm25_avg"), " µg/m³", 1), "#7E22CE"),
        ("Highest AQI", _fmt(smog_stats.get("max_aqi"), "", 1), "#DC2626"),
        ("Lowest AQI", _fmt(smog_stats.get("min_aqi"), "", 1), "#16A34A"),
        ("Category", cls_info["category"], cls_info["status_color"]),
        ("Observations", str(smog_stats.get("observations", 0)), EMERALD_DEEP),
    ]
    for idx, (lbl, val_str, col_hex) in enumerate(stat_items):
        with s_cols[idx]:
            st.markdown(_stat_card_html(lbl, val_str, col_hex), unsafe_allow_html=True)

    # Separate Graphs with Horizontal Timeframe Bar
    st.markdown('<div class="sci-section-hdr">Environmental Graphs — Timeframe View</div>', unsafe_allow_html=True)
    tf_options = ["Last 5m", "Last 10m", "Last 1 Hour", "12 Hours", "1 Day", "3 Days", "5 Days", "1 Week", "1 Month"]
    active_tf = _render_timeframe_bar("overview_timeframe_bar", tf_options, default="1 Day")
    plot_df, tf_note = _slice_timeframe_df(
        city,
        lat,
        lon,
        work_df,
        active_tf,
        bool(st.session_state["use_live"]),
        int(st.session_state["refresh_nonce"]),
        forecast_forward=False,
    )
    st.caption(tf_note)

    if plot_df.empty:
        st.info(tf_note)
        if active_tf in {"Last 5m", "Last 10m"}:
            if st.button("⏱️ Capture 5-Min Point Now", key="ov_capture_5m"):
                cnt = log_five_minute_snapshot([city] if city in CITIES else list(CITIES.keys()))
                if cnt > 0:
                    st.success(f"Captured {cnt} live observation(s).")
                    st.rerun()
                else:
                    st.warning("Could not capture a live point right now (offline or city not in 5-min logger list).")
        return

    g_row1 = st.columns(2)
    with g_row1[0]:
        st.plotly_chart(smog_aqi_chart(plot_df, height=270), width="stretch")
    with g_row1[1]:
        st.plotly_chart(weather_wind_chart(plot_df, height=270), width="stretch")

    g_row2 = st.columns(2)
    with g_row2[0]:
        st.plotly_chart(smog_pm25_chart(plot_df, height=270), width="stretch")
    with g_row2[1]:
        st.plotly_chart(smog_pm10_chart(plot_df, height=270), width="stretch")

    g_row3 = st.columns(2)
    with g_row3[0]:
        st.plotly_chart(weather_temperature_chart(plot_df, height=270), width="stretch")
    with g_row3[1]:
        st.plotly_chart(weather_humidity_chart(plot_df, height=270), width="stretch")


def _page_weather_forecast(city: str, lat: float, lon: float) -> None:
    """Page 2: Weather Forecast — dedicated Google-Weather-style outlook without duplicate charts."""
    horizon_options = ["5 Days", "7 Days", "10 Days", "15 Days"]
    horizon_choice = st.segmented_control(
        "Forecast Horizon",
        options=horizon_options,
        default="7 Days",
        selection_mode="single",
        key="wx_horizon_select",
        width="stretch",
        label_visibility="collapsed",
    )
    if not isinstance(horizon_choice, str) or horizon_choice not in horizon_options:
        horizon_choice = "7 Days"
    req_days = {"5 Days": 5, "7 Days": 7, "10 Days": 10, "15 Days": 15}.get(horizon_choice, 7)

    bundle = _cached_weather_bundle(
        city, lat, lon, req_days, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
    )
    wx_res: WeatherForecastResult = bundle["wx"]
    h24_df: pd.DataFrame = bundle["clean_h24"]
    daily_df: pd.DataFrame = bundle["clean_daily"]

    if wx_res.mode == "unavailable" or (h24_df.empty and daily_df.empty):
        st.warning(f"Forecast Unavailable — {wx_res.message}")
        return

    curr = wx_res.current or {}
    pkt_hr = datetime.now(PKT_TZ).hour
    w_icon, w_cond = weather_condition_icon(
        wmo_code=curr.get("weather_code"),
        condition_text=curr.get("condition"),
        hour=pkt_hr,
    )

    # A. Current Weather Hero (Prominent Temp, Condition, Feels Like, Today's High / Low)
    today_hi = daily_df.iloc[0].get("temperature_2m_max") if (daily_df is not None and not daily_df.empty and "temperature_2m_max" in daily_df.columns) else None
    today_lo = daily_df.iloc[0].get("temperature_2m_min") if (daily_df is not None and not daily_df.empty and "temperature_2m_min" in daily_df.columns) else None

    wx_hdr_l, wx_hdr_r = st.columns([4.2, 1.8])
    with wx_hdr_l:
        st.markdown('<div class="sci-section-hdr">Current Weather</div>', unsafe_allow_html=True)
    with wx_hdr_r:
        if st.button("🎯 Reset to My Location", key="wx_reset_location", width="stretch"):
            _reset_to_my_location()
            st.rerun()
    hero_l, hero_r = st.columns([2, 4])
    with hero_l:
        st.markdown(
            _compact_html(
                f"""
                <div class="sci-card-wx">
                    <div style="font-size:12px;font-weight:700;color:#475569;margin-bottom:4px;">{city} ({lat:.4f}, {lon:.4f}) • Now</div>
                    <div style="font-size:40px;line-height:1.1;color:#0F1E2E;">{w_icon} <b>{_fmt(curr.get('temperature_c'), ' °C', 1)}</b></div>
                    <div style="font-size:16px;font-weight:800;color:#0F8F6E;margin-top:6px;">{w_cond}</div>
                    <div style="display:flex;gap:12px;align-items:center;font-size:13px;font-weight:700;margin-top:8px;">
                        <span style="color:#B45309;">H: {_fmt(today_hi, ' °C', 1)}</span>
                        <span style="color:#0369A1;">L: {_fmt(today_lo, ' °C', 1)}</span>
                        <span style="color:#0F1E2E;font-weight:600;">Feels: <b>{_fmt(curr.get('feels_like_c'), ' °C', 1)}</b></span>
                    </div>
                    <div style="font-size:11px;color:#475569;margin-top:8px;">{wx_res.source_label} • Updated: {_fmt_pkt_ampm(wx_res.fetched_pkt)}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with hero_r:
        sunrise_v = _fmt_pkt_ampm(curr.get("sunrise"), include_date=False) if curr.get("sunrise") not in {None, "N/A", ""} else "N/A"
        sunset_v = _fmt_pkt_ampm(curr.get("sunset"), include_date=False) if curr.get("sunset") not in {None, "N/A", ""} else "N/A"

        m1, m2, m3 = st.columns(3)
        m1.markdown(_stat_card_html("💧 Humidity", _fmt(curr.get("humidity_pct"), " %", 0), "#0284C7"), unsafe_allow_html=True)
        m2.markdown(_stat_card_html("🍃 Wind Speed", _fmt(curr.get("wind_speed_kmh"), " km/h", 1), EMERALD_DEEP), unsafe_allow_html=True)
        m3.markdown(_stat_card_html("🧭 Wind Direction", _fmt(curr.get("wind_direction_deg"), "°", 0), NAVY_PRIMARY), unsafe_allow_html=True)

        m4, m5, m6 = st.columns(3)
        m4.markdown(_stat_card_html("💨 Wind Gusts", _fmt(curr.get("wind_gusts_kmh"), " km/h", 1), TEAL_BLUE), unsafe_allow_html=True)
        m5.markdown(_stat_card_html("☁️ Cloud Cover", _fmt(curr.get("cloud_cover_pct"), " %", 0), "#475569"), unsafe_allow_html=True)
        m6.markdown(_stat_card_html("🌧️ Precipitation", _fmt(curr.get("precipitation_mm"), " mm", 1), "#0369A1"), unsafe_allow_html=True)

        m7, m8, m9 = st.columns(3)
        m7.markdown(_stat_card_html("👁️ Visibility", _fmt(curr.get("visibility_m"), " m", 0), NAVY_PRIMARY), unsafe_allow_html=True)
        m8.markdown(_stat_card_html("☀️ UV Index", _fmt(curr.get("uv_index"), "", 1), "#D97706"), unsafe_allow_html=True)
        m9.markdown(
            _stat_card_html("🌅 Sunrise / Sunset", f"{sunrise_v.replace(' PKT', '')} / {sunset_v.replace(' PKT', '')}", "#B45309"),
            unsafe_allow_html=True,
        )

    # B & C. Daily Forecast (5, 7, 10, or up to 15 Days)
    avail_days = int(wx_res.supported_days or len(daily_df))
    st.markdown(
        f'<div class="sci-section-hdr">{avail_days}-Day Weather Forecast (Requested: {req_days} Days)</div>',
        unsafe_allow_html=True,
    )
    if avail_days < req_days:
        st.info(f"API currently returned {avail_days} forecast days; only verified API-supported days are shown.")
    st.markdown(build_seven_day_weather_cards_html(daily_df), unsafe_allow_html=True)

    # D. 24-Hour Hourly Forecast
    st.markdown('<div class="sci-section-hdr">24-Hour Hourly Weather Forecast</div>', unsafe_allow_html=True)
    st.markdown(build_hourly_weather_cards_html(h24_df), unsafe_allow_html=True)


def _page_smog_forecast(city: str, lat: float, lon: float) -> None:
    """Page 3: Smog Forecast — clear AQI metrics, 5-day cards, 24h cards, and pollution graphs."""
    bundle = _cached_smog_bundle(
        city, lat, lon, 5, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
    )
    smog_res: SmogForecastResult = bundle["smog"]
    h24_df: pd.DataFrame = bundle["clean_h24"]
    daily_df: pd.DataFrame = bundle["clean_daily"]
    if isinstance(daily_df, pd.DataFrame) and len(daily_df) > 5:
        daily_df = daily_df.head(5).copy()

    if smog_res.mode == "unavailable" or (h24_df.empty and daily_df.empty):
        st.warning(f"Forecast Unavailable — {smog_res.message}")
        return

    curr = smog_res.current or {}
    c_pm25 = curr.get("pm2_5")
    c_pm10 = curr.get("pm10")
    c_dust = curr.get("dust")
    c_model_aqi = curr.get("us_aqi")
    c_pm25_aqi = curr.get("pm25_us_aqi") or pm25_to_us_aqi(c_pm25)

    sc_aqi = curr.get("ground_station_aqi")
    sc_pm25 = curr.get("ground_station_pm25")
    sc_name = curr.get("ground_station_name")

    display_aqi = sc_aqi if sc_aqi is not None else c_pm25_aqi
    if display_aqi is None:
        display_aqi = c_model_aqi
    display_pm25 = sc_pm25 if sc_pm25 is not None else c_pm25
    aqi_src_lbl = (
        f"Basis: Observed Ground Sensor ({sc_name})"
        if sc_aqi is not None
        else "Basis: Model/Forecast Estimate (PM2.5 US-EPA)"
    )

    cls_info = classify_aqi(display_aqi, display_pm25)
    s_icon = smog_intensity_icon(display_aqi, display_pm25)

    # A. Current Air Quality & Pollutant Composition
    st.markdown('<div class="sci-section-hdr">Current Air Quality & Smog Conditions</div>', unsafe_allow_html=True)
    a1, a2, a3, a4, a5 = st.columns(5)
    with a1:
        st.markdown(
            _metric_card_html(s_icon["icon"], "Current US-EPA AQI", _fmt(cls_info["aqi"], "", 0), aqi_src_lbl, cls_info["status_color"], "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            _metric_card_html("🏷️", "Air Quality Status", cls_info["category"], f"{s_icon['smoke_badge']} • {s_icon['intensity']}", cls_info["status_color"], "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            _metric_card_html("💨", "PM2.5 (Smoke)", _fmt(display_pm25, " µg/m³", 1), f"NEQS 24h: {NEQS_24H_PM25_UGM3} µg/m³", "#7E22CE", "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with a4:
        st.markdown(
            _metric_card_html("🌪️", "PM10 (Dust)", _fmt(c_pm10, " µg/m³", 1), f"WHO 24h: {WHO_24H_PM10_UGM3} µg/m³", "#EA580C", "sci-card-ov"),
            unsafe_allow_html=True,
        )
    with a5:
        st.markdown(
            _metric_card_html("🏜️", "Desert Dust Load", _fmt(c_dust, " µg/m³", 1), f"Multi-Pollutant Model AQI: {_fmt(c_model_aqi, '', 0)}", "#475569", "sci-card-ov"),
            unsafe_allow_html=True,
        )

    g1, g2, g3, g4 = st.columns(4)
    g1.markdown(_stat_card_html("NO₂ (Nitrogen Dioxide)", _fmt(curr.get("nitrogen_dioxide"), " µg/m³", 1), "#0F766E"), unsafe_allow_html=True)
    g2.markdown(_stat_card_html("O₃ (Ground Ozone)", _fmt(curr.get("ozone"), " µg/m³", 1), "#0284C7"), unsafe_allow_html=True)
    g3.markdown(_stat_card_html("SO₂ (Sulphur Dioxide)", _fmt(curr.get("sulphur_dioxide"), " µg/m³", 1), "#B45309"), unsafe_allow_html=True)
    g4.markdown(_stat_card_html("CO (Carbon Monoxide)", _fmt(curr.get("carbon_monoxide"), " µg/m³", 0), "#475569"), unsafe_allow_html=True)

    st.caption(
        f"Data Basis: {'Observed Physical Sensor + ' if sc_aqi is not None else ''}{smog_res.source_label} (Forecast / Model Estimates) | "
        f"Source Time: {_fmt_pkt_ampm(curr.get('source_timestamp'))} | Updated: {_fmt_pkt_ampm(smog_res.fetched_pkt)}"
    )

    # B & C. 5-Day Smog Forecast Cards (Forecast Model Estimates)
    avail_smog_days = int(len(daily_df)) if not daily_df.empty else int(smog_res.supported_days or 0)
    if avail_smog_days > 0:
        st.markdown(f'<div class="sci-section-hdr">{avail_smog_days}-Day Smog Forecast (Model Estimates)</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sci-section-hdr">5-Day Smog Forecast</div>', unsafe_allow_html=True)
    if daily_df.empty:
        st.info("Forecast Unavailable for daily smog horizon.")
    else:
        if avail_smog_days < 5:
            st.caption(f"Open-Meteo Air Quality API currently provides {avail_smog_days} forecast days for this location.")
        st.markdown(build_seven_day_smog_cards_html(daily_df), unsafe_allow_html=True)

    # D. 24-Hour Hourly Smog Forecast Cards
    st.markdown('<div class="sci-section-hdr">24-Hour Hourly Smog Forecast (Model Estimates)</div>', unsafe_allow_html=True)
    if h24_df.empty:
        st.info("Forecast Unavailable for 24-hour smog series.")
    else:
        st.markdown(build_hourly_smog_cards_html(h24_df), unsafe_allow_html=True)

    # E. Separate Smog Graphs with Timeframe Bar
    st.markdown('<div class="sci-section-hdr">Independent Pollution Graphs — Timeframe View</div>', unsafe_allow_html=True)
    smog_tf_opts = ["Last 5m", "Last 10m", "Last 1 Hour", "12 Hours", "1 Day", "3 Days", "5 Days", "1 Week"]
    smog_tf = _render_timeframe_bar("smog_timeframe_bar", smog_tf_opts, default="1 Day")
    smog_src_df = smog_res.hourly_all if not smog_res.hourly_all.empty else h24_df
    smog_plot_df, smog_tf_note = _slice_timeframe_df(
        city,
        lat,
        lon,
        smog_src_df,
        smog_tf,
        bool(st.session_state["use_live"]),
        int(st.session_state["refresh_nonce"]),
        forecast_forward=True,
    )
    st.caption(smog_tf_note)
    if smog_plot_df.empty:
        st.info(smog_tf_note)
        return

    sg1, sg2 = st.columns(2)
    with sg1:
        st.plotly_chart(smog_aqi_chart(smog_plot_df, height=275), width="stretch")
        st.plotly_chart(smog_pm10_chart(smog_plot_df, height=275), width="stretch")
    with sg2:
        st.plotly_chart(smog_pm25_chart(smog_plot_df, height=275), width="stretch")
        st.plotly_chart(smog_dust_chart(smog_plot_df, height=275), width="stretch")

    st.markdown(
        _compact_html(
            """
            <div class="sci-card-ov" style="padding:10px 14px;font-size:12px;color:#1E3A4C;line-height:1.45;">
                <b>Chart Guide (Asia/Karachi PKT):</b>
                <b>US-EPA AQI</b> tracks overall air-quality risk;
                <b>PM2.5 (Smoke)</b> shows fine combustion and winter smog particles;
                <b>PM10 (Dust)</b> captures coarser airborne dust/smoke particulate matter; and
                <b>Surface Dust</b> bars display resuspended/mineral dust concentrations (µg/m³).
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _page_pakistan_map(selected_city: str) -> None:
    """Page 4: Pakistan Map — Complete vs Single City View Mode, Select Province, Select City, & Stats."""
    snap_df = _cached_multi_city_snap(bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"]))
    if snap_df.empty:
        snap_df = pd.DataFrame(
            columns=[
                "City", "Province", "Tier", "lat", "lon", "US AQI", "Category",
                "PM2.5 (µg/m³)", "PM10 (µg/m³)", "Temp (°C)", "Wind (km/h)", "Data Source", "Updated (PKT)",
            ]
        )

    # Ensure every supported Pakistani city is represented cleanly (marking uncached offline cities as Data Unavailable)
    existing_lower = set(snap_df["City"].astype(str).str.lower()) if "City" in snap_df.columns and not snap_df.empty else set()
    missing_rows: list[dict[str, Any]] = []
    for cname, info in CITIES.items():
        if info.get("tier") == "area" or cname.lower() in existing_lower:
            continue
        missing_rows.append({
            "City": cname,
            "Province": info.get("province", "Pakistan"),
            "Tier": str(info.get("tier", "regional")),
            "lat": float(info["lat"]),
            "lon": float(info["lon"]),
            "US AQI": None,
            "Category": "Data Unavailable",
            "PM2.5 (µg/m³)": None,
            "PM10 (µg/m³)": None,
            "Temp (°C)": None,
            "Wind (km/h)": None,
            "Data Source": "Live Data Unavailable (Enable Polling)",
            "Updated (PKT)": "N/A",
        })
    if missing_rows:
        if snap_df.empty:
            snap_df = pd.DataFrame(missing_rows)
        else:
            all_records = snap_df.to_dict(orient="records") + missing_rows
            snap_df = pd.DataFrame(all_records)

    # Sync map focus if user actively searched a city from the sidebar
    last_auto_city = st.session_state.get("map_last_search_city")
    if st.session_state.get("search_active") and selected_city != last_auto_city:
        st.session_state["map_view_mode"] = "Single City"
        st.session_state["map_province_filter"] = "All Provinces"
        st.session_state["map_focus_city"] = selected_city
        st.session_state["map_last_search_city"] = selected_city
    elif not st.session_state.get("search_active") and last_auto_city is not None:
        st.session_state["map_last_search_city"] = None

    ctrl1, ctrl2, ctrl3 = st.columns([1.8, 2.2, 2.2])
    with ctrl1:
        view_opts = ["Complete", "Single City"]
        if st.session_state.get("map_view_mode") not in view_opts:
            st.session_state["map_view_mode"] = "Complete"
        map_mode = st.selectbox(
            "View Mode",
            options=view_opts,
            key="map_view_mode",
        )
    with ctrl2:
        if st.session_state.get("map_province_filter") not in PROVINCES:
            st.session_state["map_province_filter"] = "All Provinces"
        prov_choice = st.selectbox(
            "Select Province",
            options=PROVINCES,
            key="map_province_filter",
        )

    # Filter Select City options by chosen Province
    all_c = [c for c in _all_city_options() if CITIES.get(c, {}).get("tier") != "area"]
    if prov_choice != "All Provinces":
        prov_cities = [
            c for c in all_c
            if _province_matches((CITIES.get(c) or st.session_state.get("custom_cities", {}).get(c) or {}).get("province"), prov_choice)
        ]
    else:
        prov_cities = all_c
    if not prov_cities:
        prov_cities = all_c

    with ctrl3:
        if st.session_state.get("map_focus_city") not in prov_cities:
            st.session_state["map_focus_city"] = selected_city if selected_city in prov_cities else prov_cities[0]
        focus_city = st.selectbox(
            "Select City",
            options=prov_cities,
            key="map_focus_city",
        )

    focus_only = map_mode == "Single City"
    target_focus = focus_city

    if focus_only:
        f_lat, f_lon, _ = _city_coords(target_focus)
        map_source_df = _cached_city_areas_snap(
            target_focus,
            f_lat,
            f_lon,
            bool(st.session_state["use_live"]),
            int(st.session_state["refresh_nonce"]),
        )
        if map_source_df.empty and not snap_df.empty:
            map_source_df = snap_df[snap_df["City"].str.lower() == target_focus.lower()].copy()
    else:
        map_source_df = snap_df.copy()
        if prov_choice != "All Provinces" and not map_source_df.empty and "Province" in map_source_df.columns:
            map_source_df = map_source_df[
                map_source_df["Province"].apply(lambda p: _province_matches(p, prov_choice))
            ].copy()

        # Include searched custom city if it belongs to the active province scope
        if selected_city and selected_city in all_c and not map_source_df.empty and "City" in map_source_df.columns:
            if not (map_source_df["City"].str.lower() == selected_city.lower()).any():
                c_lat, c_lon, c_info = _city_coords(selected_city)
                c_prov = (c_info or {}).get("province", "Pakistan")
                if _province_matches(c_prov, prov_choice):
                    cb = _cached_overview_bundle(selected_city, c_lat, c_lon, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"]))
                    pm25_c = cb["smog_stats"].get("pm25_latest")
                    eff_c = pm25_to_us_aqi(pm25_c) if pm25_c is not None else cb["smog_stats"].get("latest_aqi")
                    extra_row = pd.DataFrame([{
                        "City": selected_city,
                        "Province": c_prov,
                        "Tier": "major",
                        "lat": c_lat,
                        "lon": c_lon,
                        "US AQI": int(round(eff_c)) if eff_c is not None else None,
                        "Category": classify_aqi(eff_c, pm25_c).get("category", "Data Unavailable"),
                        "PM2.5 (µg/m³)": pm25_c,
                        "PM10 (µg/m³)": cb["smog_stats"].get("pm10_latest"),
                        "Temp (°C)": cb["wx_stats"].get("temp_latest_c"),
                        "Wind (km/h)": cb["wx_stats"].get("wind_latest_kmh"),
                        "Data Source": cb["live"].source_label,
                        "Updated (PKT)": cb["live"].api_fetched_pkt,
                    }])
                    map_source_df = pd.concat([map_source_df, extra_row], ignore_index=True)

    # Air quality level filter & matching locations selector
    sc1, sc2 = st.columns([2.2, 3.8])
    with sc1:
        safety_filter = st.selectbox(
            "Air Quality Level",
            options=[
                "All Conditions",
                "Safe Only (AQI <= 100)",
                "Good Green Only (AQI <= 50)",
                "Unsafe Only (AQI > 100)",
            ],
            index=0,
            key="map_safety_filter",
        )

    filt_df = map_source_df.copy()
    if not filt_df.empty and "US AQI" in filt_df.columns:
        aqi_num = pd.to_numeric(filt_df["US AQI"], errors="coerce")
        if safety_filter == "Safe Only (AQI <= 100)":
            filt_df = filt_df[aqi_num <= 100].copy()
        elif safety_filter == "Good Green Only (AQI <= 50)":
            filt_df = filt_df[aqi_num <= 50].copy()
        elif safety_filter == "Unsafe Only (AQI > 100)":
            filt_df = filt_df[aqi_num > 100].copy()

    with sc2:
        avail_names = filt_df["City"].dropna().astype(str).tolist() if (not filt_df.empty and "City" in filt_df.columns) else []
        explorer_opts = (["All Matching Locations"] + avail_names) if avail_names else ["No Matching Safe Locations"]
        picked_loc = st.selectbox(
            f"Matching Locations ({len(avail_names)})",
            options=explorer_opts,
            index=0,
            key="map_safe_area_explorer",
        )

    if picked_loc not in {"All Matching Locations", "No Matching Safe Locations"} and "City" in filt_df.columns:
        map_render_df = filt_df[filt_df["City"].astype(str) == picked_loc].copy()
    else:
        map_render_df = filt_df.copy()

    logged_df = _cached_logged_history(int(st.session_state.get("refresh_nonce", 0)))
    logged_cities: set[str] = set()
    if not logged_df.empty and "city_name" in logged_df.columns:
        logged_cities.update(logged_df["city_name"].dropna().astype(str).unique().tolist())

    use_geo_fallback = st.checkbox(
        "Use Geographic Map Fallback (Offline / No Tile Server Mode)",
        value=bool(st.session_state.get("map_geo_fallback", False)),
        key="map_geo_fallback_chk",
    )
    st.session_state["map_geo_fallback"] = use_geo_fallback

    plot_focus_only = focus_only or (picked_loc not in {"All Matching Locations", "No Matching Safe Locations"})
    plot_target_city = picked_loc if (picked_loc not in {"All Matching Locations", "No Matching Safe Locations"} and not focus_only) else target_focus

    # Guarantee finite coordinates exist before rendering the map
    valid_map_df = map_render_df.copy()
    if not valid_map_df.empty:
        if "lat" not in valid_map_df.columns and "latitude" in valid_map_df.columns:
            valid_map_df["lat"] = valid_map_df["latitude"]
        if "lon" not in valid_map_df.columns and "longitude" in valid_map_df.columns:
            valid_map_df["lon"] = valid_map_df["longitude"]
        valid_map_df["lat"] = pd.to_numeric(valid_map_df.get("lat"), errors="coerce")
        valid_map_df["lon"] = pd.to_numeric(valid_map_df.get("lon"), errors="coerce")
        valid_map_df = valid_map_df.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    if valid_map_df.empty:
        st.info(f"No cities or areas with valid coordinates match '{safety_filter}' under {prov_choice}. Select 'All Conditions' or 'All Provinces' to view all markers.")
    else:
        try:
            fig_map = plotly_pakistan_map(
                snap_df=valid_map_df,
                selected_city=plot_target_city,
                selected_province="All Pakistan" if plot_focus_only else prov_choice,
                focus_city_only=plot_focus_only,
                radius_km=10.0,
                logged_cities=logged_cities,
                use_fallback_geo=use_geo_fallback,
            )
            st.plotly_chart(fig_map, width="stretch", key="pakistan_main_map")
        except Exception as map_err:
            st.session_state["map_geo_fallback"] = True
            st.warning(f"Primary map provider fallback triggered ({map_err}). Showing compatible geographic map.")
            fig_fb = plotly_pakistan_map(
                snap_df=valid_map_df,
                selected_city=plot_target_city,
                selected_province="All Pakistan" if plot_focus_only else prov_choice,
                focus_city_only=plot_focus_only,
                radius_km=10.0,
                logged_cities=logged_cities,
                use_fallback_geo=True,
            )
            st.plotly_chart(fig_fb, width="stretch", key="pakistan_fallback_map")

    st.caption(
        "Marker Colors Follow US-EPA PM2.5 AQI: Green (0-50 Good), Yellow (51-100 Moderate), "
        "Orange (101-150 Sensitive), Red (151-200 Unhealthy), Purple (201-300 Very Unhealthy), Maroon (301+ Hazardous), Gray (Unavailable)."
    )

    # Map Statistics (computed across the active Province/City scope)
    valid_aqi_df = map_source_df.dropna(subset=["US AQI"]).copy() if (not map_source_df.empty and "US AQI" in map_source_df.columns) else pd.DataFrame()
    total_locs = int(len(map_source_df))
    safe_cnt = 0
    good_cnt = 0
    unsafe_cnt = 0
    cleanest_str = "N/A"
    highest_str = "N/A"
    if not valid_aqi_df.empty:
        aqi_s = pd.to_numeric(valid_aqi_df["US AQI"], errors="coerce").dropna()
        if not aqi_s.empty:
            good_cnt = int((aqi_s <= 50).sum())
            safe_cnt = int((aqi_s <= 100).sum())
            unsafe_cnt = int((aqi_s > 100).sum())
            max_row = valid_aqi_df.loc[aqi_s.idxmax()]
            min_row = valid_aqi_df.loc[aqi_s.idxmin()]
            cleanest_str = f"{_fmt(aqi_s.min(), '', 0)} ({min_row['City']})"
            highest_str = f"{_fmt(aqi_s.max(), '', 0)} ({max_row['City']})"

    st.markdown('<div class="sci-section-hdr">Map Safety & Coverage Statistics</div>', unsafe_allow_html=True)
    ms_cols = st.columns(6)
    ms_cols[0].markdown(_stat_card_html("Locations Shown", str(len(filt_df)) + f" / {total_locs}", NAVY_PRIMARY), unsafe_allow_html=True)
    ms_cols[1].markdown(_stat_card_html("Safe (AQI <= 100)", str(safe_cnt), "#16A34A"), unsafe_allow_html=True)
    ms_cols[2].markdown(_stat_card_html("Good Green (<= 50)", str(good_cnt), "#15803D"), unsafe_allow_html=True)
    ms_cols[3].markdown(_stat_card_html("Unsafe (AQI > 100)", str(unsafe_cnt), "#DC2626"), unsafe_allow_html=True)
    ms_cols[4].markdown(_stat_card_html("Cleanest Point", cleanest_str, EMERALD_DEEP), unsafe_allow_html=True)
    ms_cols[5].markdown(_stat_card_html("Highest AQI", highest_str, "#7E22CE"), unsafe_allow_html=True)

    # Location Details Table (clean headers, 1-decimal rounding, no duplicate categories, explicit AQI basis)
    st.markdown('<div class="sci-section-hdr">City / Area Location Details</div>', unsafe_allow_html=True)
    if not map_render_df.empty:
        clean_map_tbl = compare_cities_analytics(map_render_df)
        st.dataframe(clean_map_tbl, width="stretch", hide_index=True)


def _build_city_safety_assessment(
    target_city: str,
    ov_bundle: dict[str, Any],
    use_live: bool,
    nonce: int,
) -> dict[str, Any]:
    """Combines actual Weather + Air Quality readings for target_city into a dynamic Outdoor Safety verdict."""
    t_lat, t_lon, _ = _city_coords(target_city)
    wx_b = _cached_weather_bundle(target_city, t_lat, t_lon, 3, use_live, nonce)
    wx_res_obj = wx_b.get("wx") if wx_b else None
    wx_curr = (wx_res_obj.current or {}) if wx_res_obj is not None else {}
    live_curr = (ov_bundle["live"].current or {}) if ov_bundle and ov_bundle.get("live") else {}
    s_stats = ov_bundle.get("smog_stats", {}) if ov_bundle else {}
    w_stats = ov_bundle.get("wx_stats", {}) if ov_bundle else {}

    def _pick(*vals: Any) -> Any:
        for v in vals:
            if v is not None and not (isinstance(v, float) and pd.isna(v)):
                return v
        return None

    pm25_v = _pick(s_stats.get("pm25_latest"), live_curr.get("pm2_5"))
    pm10_v = _pick(s_stats.get("pm10_latest"), live_curr.get("pm10"))
    eff_aqi = pm25_to_us_aqi(pm25_v) if pm25_v is not None else _pick(s_stats.get("latest_aqi"), live_curr.get("us_aqi"))

    precip_v = _pick(wx_curr.get("precipitation_mm"), live_curr.get("precipitation_mm"))
    w_code = _pick(wx_curr.get("weather_code"), live_curr.get("weather_code"))
    w_icon, w_cond = weather_condition_icon(
        wmo_code=w_code,
        condition_text=wx_curr.get("condition"),
        hour=datetime.now(PKT_TZ).hour,
        precip_mm=precip_v,
    )
    wx_desc = f"{w_icon} {w_cond}" if w_cond else ""

    return city_outdoor_safety_assessment(
        city=target_city,
        aqi=eff_aqi,
        pm25=pm25_v,
        pm10=pm10_v,
        temp_c=_pick(wx_curr.get("temperature_c"), w_stats.get("temp_latest_c"), live_curr.get("temperature_c")),
        wind_kmh=_pick(wx_curr.get("wind_speed_kmh"), w_stats.get("wind_latest_kmh"), live_curr.get("wind_speed_kmh")),
        precip_mm=precip_v,
        visibility_m=wx_curr.get("visibility_m"),
        uv_index=wx_curr.get("uv_index"),
        weather_code=w_code,
        humidity_pct=_pick(wx_curr.get("humidity_pct"), w_stats.get("humidity_latest_pct"), live_curr.get("humidity_pct")),
        weather_desc=wx_desc,
    )


def _page_analytics(city: str, lat: float, lon: float) -> None:
    """Page 5: Analytics — historical trends, PM2.5/PM10, city comparison, daily/weekly/monthly, correlations."""
    bundle = _cached_overview_bundle(
        city, lat, lon, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
    )
    df: pd.DataFrame = bundle["working_df"].copy()
    if df.empty or "timestamp" not in df.columns:
        st.info("Insufficient historical data available for Analytics.")
        return

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    min_d = df["timestamp"].min().date()
    max_d = df["timestamp"].max().date()
    d_range = st.date_input(
        "Date Range Filter (PKT)",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
        key="analytics_date_range",
    )
    if isinstance(d_range, (list, tuple)) and len(d_range) == 2:
        start_d, end_d = d_range[0], d_range[1]
        df = df[(df["timestamp"].dt.date >= start_d) & (df["timestamp"].dt.date <= end_d)]

    s_stats = summarize_smog_metrics(df)
    w_stats = summarize_weather_metrics(df)

    st.markdown('<div class="sci-section-hdr">Pollution & Weather Summary</div>', unsafe_allow_html=True)
    trend_txt = str(s_stats.get("trend_label") or "N/A")
    trend_color = "#DC2626" if "Rising" in trend_txt else ("#16A34A" if "Falling" in trend_txt else EMERALD_DEEP)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_stat_card_html("📊 Avg / Max US-EPA AQI", f"{_fmt(s_stats.get('avg_aqi'), '', 1)} / {_fmt(s_stats.get('max_aqi'), '', 1)}", NAVY_PRIMARY), unsafe_allow_html=True)
    c2.markdown(_stat_card_html("💨 Avg PM2.5 (Smoke)", _fmt(s_stats.get("pm25_avg"), " µg/m³", 1), "#7E22CE"), unsafe_allow_html=True)
    c3.markdown(_stat_card_html("🌪️ Avg PM10 (Dust)", _fmt(s_stats.get("pm10_avg"), " µg/m³", 1), "#EA580C"), unsafe_allow_html=True)
    c4.markdown(_stat_card_html("📈 Historical AQI Trend", trend_txt, trend_color), unsafe_allow_html=True)

    w1, w2, w3 = st.columns(3)
    w1.markdown(_stat_card_html("🌡️ Avg Temperature", _fmt(w_stats.get("temp_avg_c"), " °C", 1), "#D97706"), unsafe_allow_html=True)
    w2.markdown(_stat_card_html("💧 Avg Humidity", _fmt(w_stats.get("humidity_avg_pct"), " %", 1), "#0284C7"), unsafe_allow_html=True)
    w3.markdown(_stat_card_html("🍃 Avg Wind Speed", _fmt(w_stats.get("wind_avg_kmh"), " km/h", 1), EMERALD_DEEP), unsafe_allow_html=True)

    # Dynamic City-Specific Weather & Air Quality Outdoor Safety Precautions
    active_safety = _build_city_safety_assessment(
        city, bundle, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
    )
    st.markdown(build_city_safety_precautions_html(active_safety), unsafe_allow_html=True)

    # Separate Pollution & Weather Graphs with Timeframe Bar
    st.markdown('<div class="sci-section-hdr">Historical Trend Graphs — Timeframe View</div>', unsafe_allow_html=True)
    an_tf_opts = ["Last 5m", "Last 10m", "Last 1 Hour", "12 Hours", "1 Day", "3 Days", "5 Days", "1 Week", "1 Month"]
    an_tf = _render_timeframe_bar("analytics_timeframe_bar", an_tf_opts, default="3 Days")
    an_plot_df, an_tf_note = _slice_timeframe_df(
        city,
        lat,
        lon,
        df,
        an_tf,
        bool(st.session_state["use_live"]),
        int(st.session_state["refresh_nonce"]),
        forecast_forward=False,
    )
    st.caption(an_tf_note)
    if not an_plot_df.empty:
        ag1, ag2 = st.columns(2)
        with ag1:
            st.plotly_chart(smog_aqi_chart(an_plot_df, height=270), width="stretch")
            st.plotly_chart(smog_pm10_chart(an_plot_df, height=270), width="stretch")
        with ag2:
            st.plotly_chart(smog_pm25_chart(an_plot_df, height=270), width="stretch")
            st.plotly_chart(weather_temperature_chart(an_plot_df, height=270), width="stretch")
    else:
        st.info(an_tf_note)

    # Daily / Weekly / Monthly Aggregation
    st.markdown('<div class="sci-section-hdr">Daily, Weekly & Monthly Aggregation (PKT)</div>', unsafe_allow_html=True)
    agg_freq_lbl = st.selectbox("Aggregation Period", ["Daily", "Weekly", "Monthly", "Hourly"], key="analytics_agg_freq")
    freq_code = {"Daily": "D", "Weekly": "W", "Monthly": "ME", "Hourly": "H"}[agg_freq_lbl]
    agg_df = aggregate_temporal(df, freq=freq_code)
    if not agg_df.empty:
        st.dataframe(agg_df, width="stretch", hide_index=True)

    # Correlations (without claiming causation or confirmed vertical inversion)
    st.markdown('<div class="sci-section-hdr">Weather & Pollution Correlation (Non-Causal)</div>', unsafe_allow_html=True)
    corrs = weather_pollution_correlations(df)
    st.caption(
        "Statistical correlation only measures linear association; it does not imply causation or confirm vertical atmospheric inversion."
    )
    cr1, cr2, cr3 = st.columns(3)
    cr1.markdown(
        _stat_card_html(
            "🍃 Wind vs PM2.5 (r)",
            f"{_fmt(corrs['wind_vs_pm25'].get('r'), '', 3)} ({corrs['wind_vs_pm25'].get('strength', 'N/A')}, n={corrs['wind_vs_pm25'].get('n', 0)})",
            EMERALD_DEEP,
        ),
        unsafe_allow_html=True,
    )
    cr2.markdown(
        _stat_card_html(
            "🌡️ Temp vs PM2.5 (r)",
            f"{_fmt(corrs['temp_vs_pm25'].get('r'), '', 3)} ({corrs['temp_vs_pm25'].get('strength', 'N/A')}, n={corrs['temp_vs_pm25'].get('n', 0)})",
            "#D97706",
        ),
        unsafe_allow_html=True,
    )
    cr3.markdown(
        _stat_card_html(
            "💧 Humidity vs PM2.5 (r)",
            f"{_fmt(corrs['humidity_vs_pm25'].get('r'), '', 3)} ({corrs['humidity_vs_pm25'].get('strength', 'N/A')}, n={corrs['humidity_vs_pm25'].get('n', 0)})",
            "#0284C7",
        ),
        unsafe_allow_html=True,
    )

    # Two-Column Live City Rankings (Top 10 Most Polluted & Top 10 Cleanest + Clickable City Inspector)
    st.markdown('<div class="sci-section-hdr">Live Pakistan City Air-Quality Rankings (Top 10)</div>', unsafe_allow_html=True)
    polluted_df, cleanest_df, rank_meta = _cached_rankings_bundle(
        bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
    )
    total_catalog = sum(1 for m in CITIES.values() if m.get("tier") != "area")

    def _on_pick_polluted_city() -> None:
        v = st.session_state.get("analytics_pick_polluted")
        if v:
            st.session_state["inspected_analytics_city"] = str(v)

    def _on_pick_cleanest_city() -> None:
        v = st.session_state.get("analytics_pick_cleanest")
        if v:
            st.session_state["inspected_analytics_city"] = str(v)

    rk_l, rk_r = st.columns(2)
    with rk_l:
        st.markdown(build_aqi_ranking_list_html(polluted_df, "🔴 Most Polluted Cities Ranking", "#DC2626"), unsafe_allow_html=True)
        pol_cities = polluted_df["City"].tolist() if not polluted_df.empty else []
        st.selectbox(
            "Inspect City from Most Polluted List",
            options=pol_cities,
            index=None,
            placeholder="Select any ranked city above to inspect...",
            key="analytics_pick_polluted",
            on_change=_on_pick_polluted_city,
        )
    with rk_r:
        st.markdown(build_aqi_ranking_list_html(cleanest_df, "🟢 Cleanest Cities Ranking", "#16A34A"), unsafe_allow_html=True)
        cln_cities = cleanest_df["City"].tolist() if not cleanest_df.empty else []
        st.selectbox(
            "Inspect City from Cleanest List",
            options=cln_cities,
            index=None,
            placeholder="Select any ranked city above to inspect...",
            key="analytics_pick_cleanest",
            on_change=_on_pick_cleanest_city,
        )

    st.caption(
        f"Showing {rank_meta['total_ranked']} ranked cities with valid readings out of {total_catalog} Pakistan catalog cities • "
        f"Data Basis: {rank_meta['data_basis']} • Snapshot Time: {rank_meta['updated_pkt']}"
    )

    hl_cols = st.columns(4)
    with hl_cols[0]:
        st.markdown(
            _stat_card_html(
                "Highest-AQI City",
                f"{rank_meta['highest_city']} ({_fmt(rank_meta['highest_aqi'], ' AQI', 0)})",
                rank_meta["highest_color"],
            ),
            unsafe_allow_html=True,
        )
        if rank_meta["highest_city"] != "N/A":
            if st.button(f"🔍 Inspect {rank_meta['highest_city']}", key="btn_inspect_highest", width="stretch"):
                st.session_state["inspected_analytics_city"] = rank_meta["highest_city"]
                st.rerun()
    with hl_cols[1]:
        st.markdown(
            _stat_card_html(
                "Lowest-AQI City",
                f"{rank_meta['lowest_city']} ({_fmt(rank_meta['lowest_aqi'], ' AQI', 0)})",
                rank_meta["lowest_color"],
            ),
            unsafe_allow_html=True,
        )
        if rank_meta["lowest_city"] != "N/A":
            if st.button(f"🔍 Inspect {rank_meta['lowest_city']}", key="btn_inspect_lowest", width="stretch"):
                st.session_state["inspected_analytics_city"] = rank_meta["lowest_city"]
                st.rerun()
    with hl_cols[2]:
        st.markdown(
            _stat_card_html("Cities Ranked", f"{rank_meta['total_ranked']} / {total_catalog}", NAVY_PRIMARY),
            unsafe_allow_html=True,
        )
    with hl_cols[3]:
        st.markdown(
            _stat_card_html("Last Ranked Timestamp (PKT)", str(rank_meta["updated_pkt"]), TEAL_BLUE),
            unsafe_allow_html=True,
        )

    # Interactive City Details / Inspector Box
    inspected_city = st.session_state.get("inspected_analytics_city")
    if inspected_city:
        i_lat, i_lon, i_meta = _city_coords(inspected_city)
        i_prov = str((i_meta or {}).get("province") or "Pakistan")
        i_ov = _cached_overview_bundle(inspected_city, i_lat, i_lon, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"]))
        i_smog_b = _cached_smog_bundle(inspected_city, i_lat, i_lon, 5, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"]))
        i_s = i_ov["smog_stats"]
        i_w = i_ov["wx_stats"]
        i_curr = i_ov["live"].current or {}
        i_pm25 = i_s.get("pm25_latest")
        i_aqi = pm25_to_us_aqi(i_pm25) if i_pm25 is not None else i_s.get("latest_aqi")
        i_cls = classify_aqi(i_aqi, i_pm25)
        iw_icon, iw_cond = weather_condition_icon(wmo_code=i_curr.get("weather_code"), hour=datetime.now(PKT_TZ).hour)

        i_daily = i_smog_b.get("clean_daily")
        if isinstance(i_daily, pd.DataFrame) and not i_daily.empty:
            d_aqis = pd.to_numeric(i_daily.get("pm25_us_aqi", i_daily.get("us_aqi")), errors="coerce").dropna()
            fc_summary = (
                f"{len(i_daily)}-Day Forecast AQI range: {_fmt(d_aqis.min(), '', 0)}–{_fmt(d_aqis.max(), '', 0)} "
                f"({i_smog_b['smog'].source_label})"
                if not d_aqis.empty
                else f"Forecast loaded ({i_smog_b['smog'].source_label})"
            )
        else:
            fc_summary = i_smog_b["smog"].message

        st.markdown('<div class="sci-section-hdr">🔍 City Details &amp; Inspector Box</div>', unsafe_allow_html=True)
        st.markdown(
            _compact_html(
                f"""
                <div class="sci-overview-panel" style="border-left:5px solid {i_cls['status_color']};">
                    <div style="font-size:16px;font-weight:800;color:#0F1E2E;margin-bottom:4px;">
                        📍 {inspected_city} ({i_prov}) — <span style="color:{i_cls['status_color']};">AQI {_fmt(i_aqi, '', 0)} ({i_cls['category']})</span>
                    </div>
                    <div style="font-size:13px;color:#1E3A4C;line-height:1.55;">
                        • <b>Particulates:</b> PM2.5 (Smoke): <b>{_fmt(i_pm25, ' µg/m³', 1)}</b> | PM10 (Dust): <b>{_fmt(i_s.get('pm10_latest'), ' µg/m³', 1)}</b><br>
                        • <b>Current Weather:</b> {iw_icon} {iw_cond} • Temp: <b>{_fmt(i_w.get('temp_latest_c'), ' °C', 1)}</b> • Humidity: <b>{_fmt(i_w.get('humidity_latest_pct'), ' %', 0)}</b> • Wind: <b>{_fmt(i_w.get('wind_latest_kmh'), ' km/h', 1)}</b><br>
                        • <b>Smog / Air Forecast:</b> {fc_summary}
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        insp_safety = _build_city_safety_assessment(
            inspected_city, i_ov, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
        )
        st.markdown(build_city_safety_precautions_html(insp_safety), unsafe_allow_html=True)
        ic_b1, ic_b2, _ = st.columns([1.8, 1.5, 4.7])
        with ic_b1:
            if st.button(f"📍 Set {inspected_city} as Active City", key="btn_set_inspected_active", type="primary", width="stretch"):
                _select_city(inspected_city, mode_label=f"Selected from Rankings: {inspected_city}", clear_search=False, mark_search_active=False)
                st.rerun()
        with ic_b2:
            if st.button("✕ Close Inspector", key="btn_close_inspector", width="stretch"):
                st.session_state["inspected_analytics_city"] = None
                st.rerun()

    # Report Export (Cached TXT & Executive Multi-Section PDF)
    st.markdown('<div class="sci-section-hdr">Export Summary Report</div>', unsafe_allow_html=True)
    _, _, c_meta = _city_coords(city)
    prov_lbl = str((c_meta or {}).get("province") or "Pakistan")
    src_lbl = f"{bundle['live'].source_label} (Observed / Open-Meteo Model)"
    s_key = str(df["timestamp"].min().date()) if not df.empty else ""
    e_key = str(df["timestamp"].max().date()) if not df.empty else ""
    txt_bytes, pdf_bytes, _ = _cached_analytics_exports(
        city,
        lat,
        lon,
        prov_lbl,
        src_lbl,
        s_key,
        e_key,
        bool(st.session_state["use_live"]),
        int(st.session_state["refresh_nonce"]),
    )
    exp1, exp2 = st.columns(2)
    with exp1:
        st.download_button("📄 Download Summary (.TXT)", data=txt_bytes, file_name=f"{city.lower()}_summary_pkt.txt", mime="text/plain")
    with exp2:
        st.download_button("📑 Download Executive Report (.PDF)", data=pdf_bytes, file_name=f"{city.lower()}_executive_report_pkt.pdf", mime="application/pdf")


def _page_safety_and_data(city: str, lat: float, lon: float) -> None:
    """Page 6: Outdoor Safety & Data Management (maximum 2 tabs: Safety & Purifier | Data & Deletion)."""
    tab1, tab2 = st.tabs(["🏃 Outdoor Safety & Purifier Calculator", "🗄️ Data Management & Safe Deletion"])

    with tab1:
        bundle = _cached_overview_bundle(
            city, lat, lon, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
        )
        s_stats = bundle["smog_stats"]
        w_stats = bundle["wx_stats"]
        eff_p25 = s_stats.get("pm25_latest")
        eff_aqi = pm25_to_us_aqi(eff_p25) if eff_p25 is not None else s_stats.get("latest_aqi")
        adv = outdoor_activity_advisory(
            aqi=eff_aqi,
            pm25=eff_p25,
            wind_kmh=w_stats.get("wind_latest_kmh"),
            temp_c=w_stats.get("temp_latest_c"),
        )
        st.markdown(f"**Current Pollution Risk ({city}):** `{adv['risk_level']}` — {adv['summary']}")
        st.caption(adv["disclaimer"])

        act_rows = [
            {"Activity": act, "Guidance Level": status, "Recommendation": desc}
            for act, (status, desc) in adv["activities"].items()
        ]
        st.dataframe(pd.DataFrame(act_rows), width="stretch", hide_index=True)

        # Hourly pollution forecast preview
        smog_b = _cached_smog_bundle(city, lat, lon, 7, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"]))
        h24_smog = smog_b["clean_h24"]
        if isinstance(h24_smog, pd.DataFrame) and not h24_smog.empty:
            st.markdown('<div class="sci-section-hdr">Hourly Pollution Forecast</div>', unsafe_allow_html=True)
            st.markdown(build_hourly_smog_cards_html(h24_smog), unsafe_allow_html=True)

        # Room Purifier, Conditioner Power & Monthly Electricity Bill Calculator
        st.markdown('<div class="sci-section-hdr">Room Air Conditioner, Purifier & Monthly Bill Calculator</div>', unsafe_allow_html=True)
        cur_aqi_num = float(eff_aqi) if eff_aqi is not None else 75.0
        rec_ach = 3.0 if cur_aqi_num <= 50 else (5.0 if cur_aqi_num <= 150 else 6.0)
        rec_hrs = 6.0 if cur_aqi_num <= 50 else (12.0 if cur_aqi_num <= 150 else 18.0)

        p1, p2, p3 = st.columns(3)
        with p1:
            room_l = st.number_input("Room Length (m)", min_value=0.5, max_value=100.0, value=5.0, step=0.5, key="pur_l")
            room_w = st.number_input("Room Width (m)", min_value=0.5, max_value=100.0, value=4.0, step=0.5, key="pur_w")
            room_h = st.number_input("Room Height (m)", min_value=1.5, max_value=25.0, value=3.0, step=0.2, key="pur_h")
        with p2:
            app_type = st.selectbox(
                "Room Conditioner / Device Type",
                options=["HEPA Air Purifier", "Heavy-Duty Smog Purifier", "Inverter AC + HEPA Purifier"],
                index=0,
                key="pur_app_type",
            )
            ach_val = st.number_input(
                f"Desired ACH (Recommended: {rec_ach:.0f} h⁻¹)",
                min_value=1.0,
                max_value=20.0,
                value=float(rec_ach),
                step=0.5,
                key="pur_ach",
            )
            ex_cadr = st.number_input("Existing CADR (m³/h, 0 = Auto)", min_value=0.0, max_value=5000.0, value=180.0, step=10.0, key="pur_cadr")
        with p3:
            unit_price = st.number_input("Electricity Unit Price (PKR / Unit)", min_value=1.0, max_value=500.0, value=45.0, step=1.0, key="pur_unit_price")
            daily_hrs = st.number_input("Daily Operating Hours (hrs/day)", min_value=0.5, max_value=24.0, value=float(rec_hrs), step=0.5, key="pur_daily_hrs")
            days_mo = st.number_input("Operating Days / Month", min_value=1, max_value=31, value=30, step=1, key="pur_days_mo")
            custom_w = st.number_input("Custom Power Override (Watts, 0 = Auto)", min_value=0.0, max_value=10000.0, value=0.0, step=10.0, key="pur_custom_w")

        calc = purifier_calculator(
            room_l,
            room_w,
            room_h,
            ach_val,
            ex_cadr,
            unit_price_pkr=unit_price,
            daily_hours=daily_hrs,
            days_per_month=int(days_mo),
            appliance_type=app_type,
            custom_power_watts=custom_w if custom_w > 0 else None,
        )

        r_size = st.columns(4)
        r_size[0].markdown(_stat_card_html("📐 Room Area", f"{calc['area_m2']} m² ({calc['area_sqft']} sq ft)", NAVY_PRIMARY), unsafe_allow_html=True)
        r_size[1].markdown(_stat_card_html("📦 Room Volume", f"{calc['room_volume_m3']} m³", TEAL_BLUE), unsafe_allow_html=True)
        r_size[2].markdown(_stat_card_html("💨 Required CADR", f"{calc['required_cadr_m3h']} m³/h", "#7E22CE"), unsafe_allow_html=True)
        r_size[3].markdown(_stat_card_html("🔄 Effective ACH", f"{calc['effective_ach']} h⁻¹", "#0284C7"), unsafe_allow_html=True)

        r_bill = st.columns(4)
        r_bill[0].markdown(_stat_card_html("⚡ Calculated Power", f"{calc['power_watts']} W ({calc['power_kw']:.3f} kW)", "#D97706"), unsafe_allow_html=True)
        r_bill[1].markdown(_stat_card_html("🔋 Daily Energy", f"{calc['daily_kwh']} kWh / day", EMERALD_DEEP), unsafe_allow_html=True)
        r_bill[2].markdown(_stat_card_html("📊 Monthly Energy & Units", f"{calc['monthly_kwh']} kWh ({calc['monthly_units']} Units)", NAVY_PRIMARY), unsafe_allow_html=True)
        r_bill[3].markdown(_stat_card_html("💵 Estimated Monthly Bill", f"PKR {calc['monthly_bill_pkr']:,.0f} / mo (PKR {calc['daily_bill_pkr']:,.0f}/day)", "#16A34A" if calc["monthly_bill_pkr"] <= 3000 else "#DC2626"), unsafe_allow_html=True)

        # Smart Recommendations based on Room Condition, AQI & Electricity Cost
        if cur_aqi_num <= 50:
            aqi_rec = f"Air quality in {city} is Good (AQI {cur_aqi_num:.0f}); eco/low fan speed (~6 hrs/day) is sufficient."
        elif cur_aqi_num <= 150:
            aqi_rec = f"Moderate-to-Elevated pollution in {city} (AQI {cur_aqi_num:.0f}); run purifier 10-14 hrs/day with windows sealed."
        else:
            aqi_rec = f"High smog in {city} (AQI {cur_aqi_num:.0f}); keep room sealed and run purifier continuously (16-24 hrs/day) at >= {calc['required_cadr_m3h']:.0f} m³/h CADR."

        st.markdown(
            _compact_html(
                f"""
                <div class="sci-card-ov" style="border-left:4px solid #12A861;margin-top:8px;">
                    <div style="font-size:14px;font-weight:700;color:#0F1E2E;margin-bottom:4px;">💡 Room Conditioning & Efficiency Recommendations</div>
                    <div style="font-size:12.5px;color:#1E3A4C;line-height:1.5;">
                        • <b>Sizing Verdict:</b> {calc['suitability']}<br>
                        • <b>City Air Guidance:</b> {aqi_rec}<br>
                        • <b>Energy & Bill Summary:</b> Running <b>{calc['appliance_type']}</b> at <b>{calc['power_watts']} W</b> for <b>{calc['daily_hours']:.1f} hrs/day</b> over <b>{calc['days_per_month']} days</b> consumes <b>{calc['monthly_kwh']} kWh ({calc['monthly_units']} units)</b>, costing <b>PKR {calc['monthly_bill_pkr']:,.2f}</b> at <b>PKR {calc['unit_price_pkr']:.1f}/unit</b>. Seal window gaps so the fan can step down to Eco mode once indoor air clears.
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with tab2:
        start_background_logger(300)
        if st.button("⏱️ Log Current Snapshot Now (5-Min Logger)", key="btn_log_now"):
            logged_cnt = log_five_minute_snapshot(list(CITIES.keys()))
            if logged_cnt > 0:
                st.cache_data.clear()
                st.success(f"Logged {logged_cnt} new observations to CSV & SQLite (PKT).")
            else:
                st.info("No new rows logged (offline/unavailable or current 5-minute PKT bucket is already logged).")

        hist_df = load_logged_history()
        trash_df = load_trash_records()
        subtab_active, subtab_bin = st.tabs([
            f"📄 Active CSV History ({len(hist_df)})",
            f"🗑️ Bin ({len(trash_df)})",
        ])

        with subtab_active:
            st.markdown('<div class="sci-section-hdr">Logged Environmental CSV History (~1 Month / 30-Day Retention, PKT)</div>', unsafe_allow_html=True)
            if hist_df.empty:
                st.info(f"No 5-minute logged records yet ({AUTO_LOG_CSV.name}). Check the Bin tab if you recently deleted records.")
            else:
                if "hist_selected_ids" not in st.session_state:
                    st.session_state["hist_selected_ids"] = set()
                if "hist_editor_rev" not in st.session_state:
                    st.session_state["hist_editor_rev"] = 0

                # Derive timestamps and AQI category dynamically from real saved records (never fabricating values)
                ts_parsed = pd.to_datetime(
                    hist_df.get("timestamp_pkt", pd.Series(dtype=str)).astype(str).str.replace(" PKT", "", regex=False),
                    errors="coerce",
                )
                aqi_cat_series = pd.Series(
                    [
                        classify_aqi(r.get("aqi"), r.get("pm25")).get("category", "Data Unavailable")
                        for _, r in hist_df.iterrows()
                    ],
                    index=hist_df.index,
                )

                city_opts = sorted(hist_df["city_name"].dropna().astype(str).unique().tolist()) if "city_name" in hist_df.columns else []
                prov_opts = sorted(hist_df["province"].dropna().astype(str).unique().tolist()) if "province" in hist_df.columns else []
                aqi_level_opts = sorted(aqi_cat_series.dropna().astype(str).unique().tolist())
                valid_ts = ts_parsed.dropna()
                min_ts_dt = valid_ts.min().to_pydatetime() if not valid_ts.empty else datetime.now(PKT_TZ).replace(tzinfo=None)
                max_ts_dt = valid_ts.max().to_pydatetime() if not valid_ts.empty else datetime.now(PKT_TZ).replace(tzinfo=None)

                time_presets = [
                    "All Saved Time (~30 Days)",
                    "Last 1 Hour",
                    "Last 24 Hours",
                    "Last 7 Days",
                    "Last 30 Days",
                    "Custom Date/Time Range",
                ]
                if st.session_state.get("hist_flt_time") not in time_presets:
                    st.session_state["hist_flt_time"] = "All Saved Time (~30 Days)"

                def _reset_hist_filters() -> None:
                    st.session_state["hist_flt_time"] = "All Saved Time (~30 Days)"
                    st.session_state["hist_flt_city"] = []
                    st.session_state["hist_flt_prov"] = []
                    st.session_state["hist_flt_aqi"] = []
                    st.session_state["hist_flt_d_range"] = (min_ts_dt.date(), max_ts_dt.date())
                    st.session_state["hist_flt_t_start"] = min_ts_dt.strftime("%H:%M")
                    st.session_state["hist_flt_t_end"] = max_ts_dt.strftime("%H:%M")
                    st.session_state["hist_selected_ids"] = set()
                    st.session_state["hist_editor_rev"] = int(st.session_state.get("hist_editor_rev", 0)) + 1

                # Compact Filter Panel + Top Toolbar Actions
                dl_slot, flt_slot, sel_all_slot, clr_sel_slot, rst_flt_slot = st.columns([2.2, 1.4, 1.5, 1.4, 1.4])
                with flt_slot:
                    with st.popover("🔍 Filter", width="stretch"):
                        st.markdown("**Filter Saved CSV Data**")
                        t_preset = st.selectbox("Time Range (Saved PKT Data)", options=time_presets, key="hist_flt_time")
                        if not valid_ts.empty and t_preset == "Custom Date/Time Range":
                            d_rng = st.date_input(
                                "Date Range (PKT)",
                                value=st.session_state.get("hist_flt_d_range", (min_ts_dt.date(), max_ts_dt.date())),
                                min_value=min_ts_dt.date(),
                                max_value=max_ts_dt.date(),
                                key="hist_flt_d_range",
                            )
                            tc1, tc2 = st.columns(2)
                            with tc1:
                                t_s_txt = st.text_input("Start Time (HH:MM)", value=st.session_state.get("hist_flt_t_start", "00:00"), key="hist_flt_t_start")
                            with tc2:
                                t_e_txt = st.text_input("End Time (HH:MM)", value=st.session_state.get("hist_flt_t_end", "23:59"), key="hist_flt_t_end")
                        else:
                            d_rng = (min_ts_dt.date(), max_ts_dt.date())
                            t_s_txt = "00:00"
                            t_e_txt = "23:59"

                        sel_cities = st.multiselect("City", options=city_opts, key="hist_flt_city", placeholder="All cities...")
                        sel_provs = st.multiselect("Province", options=prov_opts, key="hist_flt_prov", placeholder="All provinces...")
                        sel_aqis = st.multiselect("Air Quality Level", options=aqi_level_opts, key="hist_flt_aqi", placeholder="All AQI levels...")

                        st.button("↺ Reset Filters", key="btn_reset_filters_pop", width="stretch", on_click=_reset_hist_filters)

                # Apply active filters cleanly
                f_mask = pd.Series(True, index=hist_df.index)
                t_choice = st.session_state.get("hist_flt_time", "All Saved Time (~30 Days)")
                if not valid_ts.empty:
                    ref_max = valid_ts.max()
                    preset_deltas = {
                        "Last 1 Hour": timedelta(hours=1),
                        "Last 24 Hours": timedelta(hours=24),
                        "Last 7 Days": timedelta(days=7),
                        "Last 30 Days": timedelta(days=30),
                    }
                    if t_choice in preset_deltas:
                        f_mask = f_mask & ts_parsed.notna() & (ts_parsed >= (ref_max - preset_deltas[t_choice]))
                    elif t_choice == "Custom Date/Time Range" and isinstance(d_rng, (list, tuple)) and len(d_rng) == 2:
                        def _parse_hhmm(raw: str, fallback: Any) -> Any:
                            try:
                                return datetime.strptime(str(raw).strip(), "%H:%M").time()
                            except Exception:
                                return fallback

                        st_t = _parse_hhmm(t_s_txt, datetime.min.time())
                        en_t = _parse_hhmm(t_e_txt, datetime.max.time().replace(microsecond=0))
                        c_start = datetime.combine(d_rng[0], st_t)
                        c_end = datetime.combine(d_rng[1], en_t)
                        f_mask = f_mask & ts_parsed.notna() & (ts_parsed >= pd.Timestamp(c_start)) & (ts_parsed <= pd.Timestamp(c_end))

                sel_cities = st.session_state.get("hist_flt_city", [])
                sel_provs = st.session_state.get("hist_flt_prov", [])
                sel_aqis = st.session_state.get("hist_flt_aqi", [])
                if sel_cities and "city_name" in hist_df.columns:
                    f_mask = f_mask & hist_df["city_name"].astype(str).isin(sel_cities)
                if sel_provs and "province" in hist_df.columns:
                    f_mask = f_mask & hist_df["province"].astype(str).isin(sel_provs)
                if sel_aqis:
                    f_mask = f_mask & aqi_cat_series.astype(str).isin(sel_aqis)

                filt_hist_df = hist_df.loc[f_mask].copy().reset_index(drop=True)
                filters_active = (
                    t_choice != "All Saved Time (~30 Days)"
                    or bool(sel_cities)
                    or bool(sel_provs)
                    or bool(sel_aqis)
                )

                with dl_slot:
                    dl_lbl = f"⬇️ Download {'Filtered ' if filters_active else ''}CSV ({len(filt_hist_df)})"
                    st.download_button(
                        dl_lbl,
                        data=filt_hist_df.to_csv(index=False).encode("utf-8"),
                        file_name="airguard_5min_filtered_pkt.csv" if filters_active else "airguard_5min_history_pkt.csv",
                        mime="text/csv",
                        key="btn_dl_hist_top",
                        width="stretch",
                    )

                filt_record_ids = (
                    filt_hist_df["record_id"].dropna().astype(str).tolist()
                    if "record_id" in filt_hist_df.columns
                    else []
                )

                with sel_all_slot:
                    if st.button("☑️ Select All Filtered", key="btn_hist_select_all", width="stretch", disabled=filt_hist_df.empty):
                        st.session_state["hist_selected_ids"] = set(filt_record_ids)
                        st.session_state["hist_editor_rev"] = int(st.session_state.get("hist_editor_rev", 0)) + 1
                        st.rerun()

                with clr_sel_slot:
                    if st.button("⬜ Clear Selection", key="btn_hist_clear_sel", width="stretch"):
                        st.session_state["hist_selected_ids"] = set()
                        st.session_state["hist_editor_rev"] = int(st.session_state.get("hist_editor_rev", 0)) + 1
                        st.rerun()

                with rst_flt_slot:
                    st.button("↺ Reset Filters", key="btn_reset_filters_bar", width="stretch", disabled=(not filters_active), on_click=_reset_hist_filters)

                # Retention & Dataset Summary Metrics
                m_tot, m_flt, m_ret = st.columns(3)
                m_tot.markdown(_stat_card_html("📦 Total Stored Records", str(len(hist_df)), NAVY_PRIMARY), unsafe_allow_html=True)
                m_flt.markdown(_stat_card_html("👁️ Filtered Records Shown", str(len(filt_hist_df)), EMERALD_DEEP), unsafe_allow_html=True)
                m_ret.markdown(_stat_card_html("🗓️ Retention Window", f"Up to {LOG_RETENTION_DAYS} Days (~1 Month)", TEAL_BLUE), unsafe_allow_html=True)

                if filters_active:
                    st.download_button(
                        f"⬇️ Download Complete Stored Dataset ({len(hist_df)} rows)",
                        data=hist_df.to_csv(index=False).encode("utf-8"),
                        file_name="airguard_5min_history_pkt.csv",
                        mime="text/csv",
                        key="btn_dl_hist_full_extra",
                    )

                if filt_hist_df.empty:
                    st.warning("No stored CSV records match the active filters. Click Reset Filters to view all saved data.")
                else:
                    saved_sel_set = set(st.session_state.get("hist_selected_ids", set()))
                    data_cols = list(filt_hist_df.columns)
                    view_df = filt_hist_df.copy()
                    if "record_id" in view_df.columns:
                        view_df.insert(0, "Select", view_df["record_id"].astype(str).isin(saved_sel_set))
                    else:
                        view_df.insert(0, "Select", False)

                    rev = int(st.session_state.get("hist_editor_rev", 0))
                    edited_view = st.data_editor(
                        view_df,
                        key=f"hist_data_editor_{rev}",
                        hide_index=True,
                        width="stretch",
                        disabled=data_cols,
                        column_config={
                            "Select": st.column_config.CheckboxColumn("Select", help="Select rows from the active filtered view to move to Bin", default=False),
                        },
                    )

                    selected_ids: list[str] = []
                    if "Select" in edited_view.columns and "record_id" in edited_view.columns:
                        selected_ids = (
                            edited_view.loc[edited_view["Select"].fillna(False).astype(bool), "record_id"]
                            .dropna()
                            .astype(str)
                            .tolist()
                        )
                    st.session_state["hist_selected_ids"] = set(selected_ids)

                    del_l, del_r = st.columns([3.8, 2.2])
                    with del_l:
                        st.caption(
                            f"Selected in current view: **{len(selected_ids)}** row(s) out of **{len(filt_hist_df)}** shown "
                            f"(Deleted rows move into the **Bin** so you can restore them anytime; backup saved automatically)."
                        )
                    with del_r:
                        if st.button(
                            f"🗑️ Delete Selected Rows ({len(selected_ids)})",
                            key="btn_delete_selected_rows",
                            type="primary",
                            disabled=(len(selected_ids) == 0),
                            width="stretch",
                        ):
                            deleted_n, total_b, b_path = delete_logged_records(record_ids=selected_ids, move_to_trash=True)
                            st.session_state["hist_selected_ids"] = set()
                            st.session_state["hist_editor_rev"] = int(st.session_state.get("hist_editor_rev", 0)) + 1
                            st.cache_data.clear()
                            st.success(f"Moved {deleted_n} of {total_b} selected row(s) to Bin. Backup saved at: {b_path}")
                            st.rerun()

            # Upload & Clean Station CSV
            st.markdown('<div class="sci-section-hdr">Upload & Validate Station CSV</div>', unsafe_allow_html=True)
            up_file = st.file_uploader("Upload Station CSV", type=["csv"], key="up_station_csv")
            if up_file is not None:
                raw_up = pd.DataFrame()
                try:
                    raw_up = pd.read_csv(up_file)
                except UnicodeDecodeError:
                    up_file.seek(0)
                    raw_up = pd.read_csv(up_file, encoding="latin1")
                except Exception as read_err:
                    st.error(f"Uploaded CSV could not be read: {read_err}")
                    raw_up = pd.DataFrame()

                if raw_up.empty:
                    st.warning("Uploaded CSV file has no readable data rows.")
                else:
                    c_up, r_up, aud_up = prepare_uploaded_csv(raw_up, batch_name=up_file.name, default_city=city)
                    st.caption(
                        f"Total: {aud_up.total_rows} | Accepted: {aud_up.accepted_rows} | Rejected: {aud_up.rejected_rows} | "
                        f"Duplicates Removed: {aud_up.duplicates_removed} | Out-of-Range Repaired: {aud_up.out_of_range_repaired} | "
                        f"Stuck Sensor Flags: {aud_up.stuck_sensor_flagged} | IQR Outliers: {aud_up.iqr_outliers_flagged}"
                    )
                    if not c_up.empty:
                        st.dataframe(c_up.head(30), width="stretch", hide_index=True)
                        uc1, uc2 = st.columns(2)
                        with uc1:
                            if st.button("💾 Save Cleaned Rows to SQLite", key="btn_save_uploaded_sql"):
                                saved_cnt = save_uploaded_records(up_file.name, c_up)
                                st.success(f"Saved {saved_cnt} cleaned rows from '{up_file.name}' into SQLite (historical_uploads).")
                        with uc2:
                            st.download_button(
                                "⬇️ Download Cleaned CSV",
                                data=c_up.to_csv(index=False).encode("utf-8"),
                                file_name=f"cleaned_{up_file.name}",
                                mime="text/csv",
                                key="btn_dl_cleaned_up",
                            )
                    if not r_up.empty:
                        with st.expander(f"View Rejected Rows ({len(r_up)})"):
                            st.dataframe(r_up, width="stretch", hide_index=True)

            saved_uploads_df = load_uploaded_records(limit=50)
            if not saved_uploads_df.empty:
                with st.expander(f"Saved Uploaded Station Records in SQLite (Latest {len(saved_uploads_df)})"):
                    st.dataframe(saved_uploads_df, width="stretch", hide_index=True)

            # Safe Deletion with Record Count & Confirmation (moves deleted rows to Bin + creates backup)
            st.markdown('<div class="sci-section-hdr">Safe Historical Record Deletion</div>', unsafe_allow_html=True)
            del_opt = st.selectbox(
                "Deletion Window",
                options=[
                    "Last 10 minutes",
                    "Last 1 hour",
                    "Last 24 hours",
                    "Last 3 days",
                    "Last 7 days",
                    "Last 30 days",
                    "Custom range",
                    "Delete all",
                ],
                key="del_window_select",
            )

            now_pkt_dt = datetime.now(PKT_TZ).replace(tzinfo=None)
            s_dt: datetime | None = None
            e_dt: datetime | None = None
            is_all = del_opt == "Delete all"

            delta_map = {
                "Last 10 minutes": timedelta(minutes=10),
                "Last 1 hour": timedelta(hours=1),
                "Last 24 hours": timedelta(hours=24),
                "Last 3 days": timedelta(days=3),
                "Last 7 days": timedelta(days=7),
                "Last 30 days": timedelta(days=30),
            }
            if del_opt in delta_map:
                s_dt = now_pkt_dt - delta_map[del_opt]
                e_dt = now_pkt_dt
            elif del_opt == "Custom range":
                c_d1, c_d2 = st.columns(2)
                with c_d1:
                    d_start = st.date_input("Start Date (PKT)", value=now_pkt_dt.date() - timedelta(days=1), key="del_start_d")
                with c_d2:
                    d_end = st.date_input("End Date (PKT)", value=now_pkt_dt.date(), key="del_end_d")
                s_dt = datetime.combine(d_start, datetime.min.time())
                e_dt = datetime.combine(d_end, datetime.max.time())

            affected_cnt = 0
            if not hist_df.empty and "timestamp_pkt" in hist_df.columns:
                if is_all:
                    affected_cnt = int(len(hist_df))
                else:
                    ts_s = pd.to_datetime(hist_df["timestamp_pkt"].astype(str).str.replace(" PKT", "", regex=False), errors="coerce")
                    m = pd.Series(True, index=hist_df.index)
                    if s_dt is not None:
                        m = m & (ts_s >= pd.Timestamp(s_dt))
                    if e_dt is not None:
                        m = m & (ts_s <= pd.Timestamp(e_dt))
                    affected_cnt = int(m.sum())

            st.warning(f"Affected records in logged history: **{affected_cnt}**")
            confirm_del = st.checkbox("I confirm moving matching logged records to the Bin (backup is created automatically).", key="confirm_del_chk")
            if st.button("🗑️ Execute Safe Deletion", key="btn_exec_del", disabled=(not confirm_del or affected_cnt == 0)):
                deleted_n, total_b, b_path = delete_logged_records(start_pkt=s_dt, end_pkt=e_dt, delete_all=is_all, move_to_trash=True)
                st.cache_data.clear()
                st.success(f"Moved {deleted_n} of {total_b} records to Bin. Backup saved at: {b_path}")
                st.rerun()

        with subtab_bin:
            st.markdown(f'<div class="sci-section-hdr">🗑️ Recycle Bin / Deleted Records ({len(trash_df)})</div>', unsafe_allow_html=True)
            if trash_df.empty:
                st.info("The Bin is currently empty. Rows deleted from your CSV dataset move here so you can inspect or restore them anytime.")
            else:
                if "bin_selected_ids" not in st.session_state:
                    st.session_state["bin_selected_ids"] = set()
                if "bin_editor_rev" not in st.session_state:
                    st.session_state["bin_editor_rev"] = 0

                bin_aqi_series = pd.Series(
                    [classify_aqi(r.get("aqi"), r.get("pm25")).get("category", "Data Unavailable") for _, r in trash_df.iterrows()],
                    index=trash_df.index,
                )
                bin_city_opts = sorted(trash_df["city_name"].dropna().astype(str).unique().tolist()) if "city_name" in trash_df.columns else []
                bin_aqi_opts = sorted(bin_aqi_series.dropna().astype(str).unique().tolist())

                def _reset_bin_filters() -> None:
                    st.session_state["bin_flt_city"] = []
                    st.session_state["bin_flt_aqi"] = []
                    st.session_state["bin_selected_ids"] = set()
                    st.session_state["bin_editor_rev"] = int(st.session_state.get("bin_editor_rev", 0)) + 1

                bf1, bf2, bf3 = st.columns([2.3, 2.3, 1.4])
                with bf1:
                    b_cities = st.multiselect("Filter Bin by City", options=bin_city_opts, key="bin_flt_city", placeholder="All deleted cities...")
                with bf2:
                    b_aqis = st.multiselect("Filter Bin by Air Quality Level", options=bin_aqi_opts, key="bin_flt_aqi", placeholder="All AQI levels...")
                with bf3:
                    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                    st.button("↺ Reset Bin", key="btn_reset_bin_filters", width="stretch", disabled=(not (b_cities or b_aqis)), on_click=_reset_bin_filters)

                b_mask = pd.Series(True, index=trash_df.index)
                if b_cities and "city_name" in trash_df.columns:
                    b_mask = b_mask & trash_df["city_name"].astype(str).isin(b_cities)
                if b_aqis:
                    b_mask = b_mask & bin_aqi_series.astype(str).isin(b_aqis)
                filt_trash_df = trash_df.loc[b_mask].copy().reset_index(drop=True)

                bm1, bm2 = st.columns(2)
                bm1.markdown(_stat_card_html("🗑️ Records in Bin", str(len(trash_df)), "#D97706"), unsafe_allow_html=True)
                bm2.markdown(_stat_card_html("👁️ Bin Records Shown", str(len(filt_trash_df)), NAVY_PRIMARY), unsafe_allow_html=True)

                bin_filt_ids = (
                    filt_trash_df["record_id"].dropna().astype(str).tolist()
                    if "record_id" in filt_trash_df.columns
                    else []
                )
                bt1, bt2, bt3 = st.columns([1.6, 1.6, 2.8])
                with bt1:
                    if st.button("☑️ Select All in Bin", key="btn_bin_select_all", width="stretch", disabled=filt_trash_df.empty):
                        st.session_state["bin_selected_ids"] = set(bin_filt_ids)
                        st.session_state["bin_editor_rev"] = int(st.session_state.get("bin_editor_rev", 0)) + 1
                        st.rerun()
                with bt2:
                    if st.button("⬜ Clear Bin Selection", key="btn_bin_clear_sel", width="stretch"):
                        st.session_state["bin_selected_ids"] = set()
                        st.session_state["bin_editor_rev"] = int(st.session_state.get("bin_editor_rev", 0)) + 1
                        st.rerun()

                if filt_trash_df.empty:
                    st.warning("No deleted records match the active Bin filter.")
                    bin_selected_ids: list[str] = []
                else:
                    saved_bin_sel = set(st.session_state.get("bin_selected_ids", set()))
                    bin_data_cols = list(filt_trash_df.columns)
                    bin_view_df = filt_trash_df.copy()
                    if "record_id" in bin_view_df.columns:
                        bin_view_df.insert(0, "Select", bin_view_df["record_id"].astype(str).isin(saved_bin_sel))
                    else:
                        bin_view_df.insert(0, "Select", False)

                    bin_rev = int(st.session_state.get("bin_editor_rev", 0))
                    edited_bin = st.data_editor(
                        bin_view_df,
                        key=f"trash_data_editor_{bin_rev}",
                        hide_index=True,
                        width="stretch",
                        disabled=bin_data_cols,
                        column_config={
                            "Select": st.column_config.CheckboxColumn("Select", help="Select deleted rows to restore or permanently delete", default=False),
                        },
                    )
                    bin_selected_ids = []
                    if "Select" in edited_bin.columns and "record_id" in edited_bin.columns:
                        bin_selected_ids = (
                            edited_bin.loc[edited_bin["Select"].fillna(False).astype(bool), "record_id"]
                            .dropna()
                            .astype(str)
                            .tolist()
                        )
                    st.session_state["bin_selected_ids"] = set(bin_selected_ids)

                with bt3:
                    if st.button(
                        f"♻️ Restore Selected ({len(bin_selected_ids)})",
                        key="btn_restore_selected_bin",
                        type="primary",
                        disabled=(len(bin_selected_ids) == 0),
                        width="stretch",
                    ):
                        rest_n, rem_bin = restore_trash_records(record_ids=bin_selected_ids)
                        st.session_state["bin_selected_ids"] = set()
                        st.session_state["bin_editor_rev"] = int(st.session_state.get("bin_editor_rev", 0)) + 1
                        st.cache_data.clear()
                        st.success(f"Restored {rest_n} record(s) back into the active CSV dataset ({rem_bin} remaining in Bin).")
                        st.rerun()

                st.divider()
                confirm_perm = st.checkbox(
                    "I confirm permanent deletion from the Bin (permanently deleted records cannot be restored from Bin).",
                    key="confirm_bin_perm_chk",
                )
                pb1, pb2, _ = st.columns([2.0, 2.0, 2.0])
                with pb1:
                    if st.button(
                        f"🗑️ Delete Selected Permanently ({len(bin_selected_ids)})",
                        key="btn_bin_perm_del",
                        disabled=(not confirm_perm or len(bin_selected_ids) == 0),
                        width="stretch",
                    ):
                        rm_n, rem_b = empty_trash_records(record_ids=bin_selected_ids, delete_all=False)
                        st.session_state["bin_selected_ids"] = set()
                        st.session_state["bin_editor_rev"] = int(st.session_state.get("bin_editor_rev", 0)) + 1
                        st.cache_data.clear()
                        st.success(f"Permanently deleted {rm_n} record(s) from Bin ({rem_b} remaining).")
                        st.rerun()
                with pb2:
                    if st.button(
                        f"🗑️ Empty Bin ({len(trash_df)})",
                        key="btn_empty_bin",
                        disabled=(not confirm_perm or trash_df.empty),
                        width="stretch",
                    ):
                        rm_n, _ = empty_trash_records(delete_all=True)
                        st.session_state["bin_selected_ids"] = set()
                        st.session_state["bin_editor_rev"] = int(st.session_state.get("bin_editor_rev", 0)) + 1
                        st.cache_data.clear()
                        st.success(f"Emptied Bin permanently ({rm_n} record(s) removed).")
                        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title=f"{BRAND_NAME} — {BRAND_TAGLINE}",
        page_icon=get_envirocast_logo_pil(64),
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    init_db()
    _init_session_state()
    set_background_logger_enabled(bool(st.session_state.get("use_live", True)))
    start_background_logger(300)

    _render_sidebar()

    active_city = st.session_state.get("selected_city") or "Islamabad"
    lat, lon, _ = _city_coords(active_city)
    ov_bundle = _cached_overview_bundle(
        active_city, lat, lon, bool(st.session_state["use_live"]), int(st.session_state["refresh_nonce"])
    )
    live_mode = ov_bundle["live"].mode
    w_icon, w_desc = weather_condition_icon(
        wmo_code=ov_bundle["live"].current.get("weather_code"),
        hour=datetime.now(PKT_TZ).hour,
        precip_mm=ov_bundle["live"].current.get("precipitation_mm"),
    )
    _render_topbar(active_city, live_mode, f"{w_icon} {w_desc}")

    # Startup "Turn On Your Location" Card & On-Demand Live Geolocation Tracking
    if st.session_state.get("location_trigger_pending"):
        loc_nonce = int(st.session_state.get("location_nonce", 0))
        geo_comp = _get_browser_geo_component()
        geo_res = geo_comp(
            key="envirocast_browser_geo",
            data={"nonce": loc_nonce},
            on_geo_change=lambda: None,
        )
        geo_payload = getattr(geo_res, "geo", None)
        if _process_geolocation_trigger(geo_payload):
            st.rerun()

    if not st.session_state.get("location_tracking_active") and not st.session_state.get("location_trigger_pending"):
        lc_txt, lc_btn = st.columns([4.4, 1.8])
        with lc_txt:
            st.markdown(
                _compact_html(
                    f"""
                    <div class="sci-card-ov" style="border-left:4px solid #12A861;padding:10px 14px;margin-bottom:8px;">
                        <div style="font-size:13.5px;font-weight:800;color:#0F1E2E;">📍 Turn On Your Location</div>
                        <div style="font-size:12px;color:#335163;">Currently monitoring <b>{active_city}</b> ({lat:.4f}, {lon:.4f}). Enable live location to automatically detect your nearest Pakistani city via browser GPS.</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
        with lc_btn:
            if st.button("📍 Turn On Location & Track My City", key="btn_turn_on_location", type="primary", width="stretch"):
                _activate_live_location_tracking()
                st.rerun()

    if st.session_state.get("location_notice"):
        nt_type = st.session_state.get("location_notice_type", "info")
        if nt_type == "success":
            st.success(st.session_state["location_notice"])
        elif nt_type == "warning":
            st.warning(st.session_state["location_notice"])
        else:
            st.info(st.session_state["location_notice"])

    page = st.session_state.get("active_page", "Overview")
    if page == "Overview":
        _page_overview(active_city, lat, lon)
    elif page == "Weather Forecast":
        _page_weather_forecast(active_city, lat, lon)
    elif page == "Smog Forecast":
        _page_smog_forecast(active_city, lat, lon)
    elif page == "Pakistan Map":
        _page_pakistan_map(active_city)
    elif page == "Analytics":
        _page_analytics(active_city, lat, lon)
    elif page == "Outdoor Safety & Data Management":
        _page_safety_and_data(active_city, lat, lon)
    else:
        _page_overview(active_city, lat, lon)


if __name__ == "__main__":
    main()