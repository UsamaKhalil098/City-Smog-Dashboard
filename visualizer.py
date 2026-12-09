from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# EnviroCast — Independent Weather, Smog, Map & Card Visualizers
BRAND_NAME = "EnviroCast"
BRAND_TAGLINE = "Check the Air Before You Step Out"
EMERALD_PRIMARY = "#12A861"
EMERALD_DEEP = "#0F8F6E"
TEAL_BLUE = "#0E5A7A"
NAVY_PRIMARY = "#0F1E2E"
TEAL_ACCENT = "#0F8F6E"
LIGHT_BLUE_BG = "#EAF3FA"
SOFT_TEAL_BG = "#E6F5F2"
LIGHT_GREY_BG = "#F3F6F9"
CARD_WHITE = "#FFFFFF"
BORDER_SUBTLE = "#D8E2EC"
TEXT_MUTED = "#475569"

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_LOGO_CANDIDATES: tuple[str, ...] = (
    "envirocast_logo.png",
    "envirocast_logo.jpg",
    "envirocast_logo.jpeg",
    "envirocast_logo.webp",
    "envirocast_logo.svg",
    "logo.png",
    "logo.jpg",
    "logo.jpeg",
    "logo.webp",
    "logo.svg",
)


def envirocast_fallback_svg() -> str:
    """Built-in crisp SVG emblem (shield + blue wind waves + green leaf) matching EnviroCast."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">'
        "<defs>"
        '<linearGradient id="ecShield" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#12A861"/>'
        '<stop offset="55%" stop-color="#0F8F6E"/>'
        '<stop offset="100%" stop-color="#0E5A7A"/>'
        "</linearGradient>"
        '<linearGradient id="ecLeaf" x1="0%" y1="100%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#0E5A7A"/>'
        '<stop offset="55%" stop-color="#12A861"/>'
        '<stop offset="100%" stop-color="#4ADE80"/>'
        "</linearGradient>"
        '<linearGradient id="ecWave" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#38BDF8"/>'
        '<stop offset="100%" stop-color="#0E5A7A"/>'
        "</linearGradient>"
        "</defs>"
        '<path d="M64 12 L102 25 V58 C102 84 85 103 64 114 C43 103 26 84 26 58 V25 Z" '
        'fill="#F8FCFA" stroke="url(#ecShield)" stroke-width="7" stroke-linejoin="round"/>'
        '<path d="M44 43 C54 32 74 32 84 43" fill="none" stroke="url(#ecShield)" stroke-width="5.5" stroke-linecap="round"/>'
        '<path d="M51 52 C58 45 70 45 77 52" fill="none" stroke="url(#ecWave)" stroke-width="5" stroke-linecap="round"/>'
        '<path d="M12 61 C28 53 42 66 60 57" fill="none" stroke="url(#ecWave)" stroke-width="5.2" stroke-linecap="round"/>'
        '<path d="M16 72 C32 64 44 76 62 67" fill="none" stroke="url(#ecWave)" stroke-width="5.2" stroke-linecap="round"/>'
        '<path d="M22 83 C36 76 46 86 60 79" fill="none" stroke="url(#ecWave)" stroke-width="4.6" stroke-linecap="round"/>'
        '<path d="M64 106 C65 82 77 63 102 52 C100 79 86 96 64 106 Z" fill="url(#ecLeaf)"/>'
        '<path d="M64 105 C71 86 81 73 94 61" fill="none" stroke="#ECFDF5" stroke-width="2.2" stroke-linecap="round"/>'
        "</svg>"
    )


def envirocast_fallback_png_bytes(size: int = 128) -> bytes:
    """Built-in PNG emblem (shield + blue wind waves + green leaf) using Matplotlib paths."""
    fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=max(64, int(size // 2)))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 128)
    ax.set_aspect("equal")
    ax.axis("off")

    # Shield outline (y flipped to SVG orientation: 128 - y)
    shield_verts = [
        (64, 116), (102, 103), (102, 70),
        (102, 44), (85, 25), (64, 14),
        (43, 25), (26, 44), (26, 70),
        (26, 103), (64, 116), (64, 116),
    ]
    shield_codes = [
        MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(shield_verts, shield_codes), facecolor="#F8FCFA", edgecolor=EMERALD_DEEP, lw=4.2, joinstyle="round"))

    # Two top curved signal arcs
    arc1 = MplPath([(44, 85), (54, 96), (74, 96), (84, 85)], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    arc2 = MplPath([(51, 76), (58, 83), (70, 83), (77, 76)], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    ax.add_patch(PathPatch(arc1, facecolor="none", edgecolor=EMERALD_PRIMARY, lw=3.2, capstyle="round"))
    ax.add_patch(PathPatch(arc2, facecolor="none", edgecolor=TEAL_BLUE, lw=3.0, capstyle="round"))

    # Three sweeping blue wind waves
    for verts, lw in (
        ([(12, 67), (28, 75), (42, 62), (60, 71)], 3.1),
        ([(16, 56), (32, 64), (44, 52), (62, 61)], 3.1),
        ([(22, 45), (36, 52), (46, 42), (60, 49)], 2.8),
    ):
        ax.add_patch(PathPatch(MplPath(verts, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]), facecolor="none", edgecolor="#1D8BBF", lw=lw, capstyle="round"))

    # Green leaf
    leaf = MplPath(
        [(64, 22), (65, 46), (77, 65), (102, 76), (100, 49), (86, 32), (64, 22)],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    ax.add_patch(PathPatch(leaf, facecolor=EMERALD_PRIMARY, edgecolor=EMERALD_DEEP, lw=1.2))

    buf = BytesIO()
    fig.savefig(buf, format="png", transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return buf.getvalue()


def get_envirocast_logo_path() -> Path | None:
    """Detects custom EnviroCast logo placed inside assets/ (e.g., assets/envirocast_logo.png)."""
    if not ASSETS_DIR.exists() or not ASSETS_DIR.is_dir():
        return None
    for name in _LOGO_CANDIDATES:
        cand = ASSETS_DIR / name
        if cand.is_file():
            return cand
    for ext in ("png", "jpg", "jpeg", "webp", "svg"):
        matches = sorted(ASSETS_DIR.glob(f"*envirocast*.{ext}"))
        if matches:
            return matches[0]
    return None


def _trim_uniform_margin(img: Any, pad_frac: float = 0.06) -> Any:
    """Trims excessive uniform background borders (e.g. square studio margins) without altering files on disk."""
    arr = np.asarray(img.convert("RGBA"))
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return img
    corners = np.vstack([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]]).astype(float)
    bg = corners.mean(axis=0)
    diff = np.abs(arr[:, :, :3].astype(float) - bg).max(axis=2)
    mask = (diff > 18) & (arr[:, :, 3] > 20)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return img
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if (x1 - x0) < w * 0.12 or (y1 - y0) < h * 0.12:
        return img
    side = max(x1 - x0 + 1, y1 - y0 + 1)
    pad = max(2, int(round(side * pad_frac)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = side // 2 + pad
    left = max(0, cx - half)
    top = max(0, cy - half)
    right = min(w, cx + half)
    bottom = min(h, cy + half)
    return img.crop((left, top, right, bottom))


@lru_cache(maxsize=8)
def _cached_logo_png(path_str: str, mtime_ns: int, size: int | None, trim_padding: bool) -> bytes:
    del mtime_ns  # Cache key invalidates automatically when file changes on disk.
    from PIL import Image

    if path_str:
        p = Path(path_str)
        if p.is_file() and p.suffix.lower() != ".svg":
            try:
                with Image.open(p) as raw_im:
                    im = raw_im.convert("RGBA")
                    if trim_padding:
                        im = _trim_uniform_margin(im, pad_frac=0.06)
                    if size is not None and size > 0:
                        im.thumbnail((int(size), int(size)), Image.Resampling.LANCZOS)
                    out = BytesIO()
                    im.save(out, format="PNG")
                    return out.getvalue()
            except Exception:
                pass
    return envirocast_fallback_png_bytes(size=size or 128)


def get_envirocast_logo_png_bytes(size: int | None = 160, trim_padding: bool = True) -> bytes:
    """Returns EnviroCast logo PNG bytes from assets/ if available, else built-in crisp PNG emblem."""
    lp = get_envirocast_logo_path()
    if lp is not None and lp.suffix.lower() != ".svg":
        try:
            st_ns = lp.stat().st_mtime_ns
            return _cached_logo_png(str(lp), st_ns, size, trim_padding)
        except Exception:
            pass
    return _cached_logo_png("", 0, size, trim_padding)


def get_envirocast_logo_pil(size: int = 64) -> Any:
    """Returns a PIL.Image for Streamlit page_icon (falls back cleanly to shield emoji)."""
    try:
        from PIL import Image

        png_b = get_envirocast_logo_png_bytes(size=size, trim_padding=True)
        return Image.open(BytesIO(png_b)).convert("RGBA")
    except Exception:
        return "🛡️"


def get_envirocast_logo_data_uri(size: int | None = 140, trim_padding: bool = True) -> str:
    """Returns a data URI (SVG or PNG) ready for zero-broken-image HTML embedding."""
    lp = get_envirocast_logo_path()
    if lp is not None and lp.suffix.lower() == ".svg":
        try:
            b64 = base64.b64encode(lp.read_bytes()).decode("ascii")
            return f"data:image/svg+xml;base64,{b64}"
        except Exception:
            pass
    if lp is not None:
        png_b = get_envirocast_logo_png_bytes(size=size, trim_padding=trim_padding)
        b64 = base64.b64encode(png_b).decode("ascii")
        return f"data:image/png;base64,{b64}"
    b64_svg = base64.b64encode(envirocast_fallback_svg().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64_svg}"


def envirocast_logo_html(height_px: int = 40, badge: bool = False) -> str:
    """Returns compact HTML <img> tag for the EnviroCast logo."""
    uri = get_envirocast_logo_data_uri(size=max(96, height_px * 3), trim_padding=True)
    if badge:
        style = (
            f"height:{height_px}px;width:{height_px}px;object-fit:contain;display:block;"
            "background:#FFFFFF;border-radius:10px;padding:3px;box-shadow:0 2px 6px rgba(15,30,46,0.18);"
        )
    else:
        style = f"height:{height_px}px;width:{height_px}px;object-fit:contain;display:block;border-radius:8px;"
    return f'<img src="{uri}" alt="{BRAND_NAME} Logo" style="{style}"/>'

AQI_COLOR_MAP: dict[str, str] = {
    "Good": "#16A34A",
    "Moderate": "#EAB308",
    "Unhealthy for Sensitive Groups": "#F97316",
    "Elevated": "#F97316",
    "Unhealthy": "#DC2626",
    "Very Unhealthy": "#7E22CE",
    "Hazardous": "#7F1D1D",
    "Data Unavailable": "#64748B",
}


def _num_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fmt_val(val: Any, suffix: str = "", decimals: int = 1, na_text: str = "N/A") -> str:
    f = _num_or_none(val)
    if f is None:
        return na_text
    if decimals == 0:
        return f"{int(round(f))}{suffix}"
    return f"{f:.{decimals}f}{suffix}"


def _extract_time_axis(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype="datetime64[ns]")
    for col in ("timestamp", "timestamp_pkt", "time_pkt", "time", "date", "date_dt"):
        if col in df.columns:
            raw = df[col].astype(str).str.replace(" PKT", "", regex=False)
            dt = pd.to_datetime(raw, errors="coerce")
            if dt.notna().any():
                return dt
    return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")


def weather_condition_icon(
    wmo_code: Any = None,
    condition_text: str | None = None,
    hour: int | None = None,
    is_day: bool | None = None,
    precip_mm: Any = None,
) -> tuple[str, str]:
    """
    Google-Weather-style condition icons and labels across sunny, clear night, mostly sunny,
    partly cloudy, cloudy, foggy, drizzle/light rain, rainy, snowy, and thunderstorm conditions.
    """
    txt = (condition_text or "").strip().lower()
    if is_day is None and hour is not None:
        night_mode = hour < 6 or hour >= 19
    elif is_day is not None:
        night_mode = not bool(is_day)
    else:
        night_mode = False

    code_int: int | None = None
    if wmo_code is not None and not (isinstance(wmo_code, float) and pd.isna(wmo_code)):
        try:
            code_int = int(float(wmo_code))
        except (TypeError, ValueError):
            code_int = None

    p_val = _num_or_none(precip_mm)
    if p_val is not None and p_val > 0.0 and (code_int is None or code_int < 51):
        if p_val >= 10.0:
            return ("🌧️", "Heavy Rain")
        if p_val >= 2.0:
            return ("🌧️", "Rain")
        return ("🌦️", "Light Rain")

    if code_int is not None:
        if code_int in {95, 96, 99}:
            return ("⛈️", condition_text or ("Thunderstorm & Hail" if code_int >= 96 else "Thunderstorm"))
        if code_int == 82:
            return ("⛈️", condition_text or "Heavy Showers")
        if code_int in {45, 48}:
            return ("🌫️", condition_text or ("Freezing Fog" if code_int == 48 else "Foggy"))
        if code_int in {73, 75, 86}:
            return ("❄️", condition_text or ("Heavy Snow" if code_int in {75, 86} else "Snow"))
        if code_int in {71, 77, 85}:
            return ("🌨️", condition_text or ("Snow Showers" if code_int == 85 else "Light Snow"))
        if code_int in {55, 56, 57, 63, 65, 66, 67, 81}:
            return ("🌧️", condition_text or ("Heavy Rain" if code_int == 65 else "Rain"))
        if code_int in {51, 53, 61, 80}:
            return ("🌦️", condition_text or ("Light Showers" if code_int == 80 else ("Light Rain" if code_int == 61 else "Light Drizzle")))
        if code_int == 3:
            return ("☁️", condition_text or "Cloudy")
        if code_int == 2:
            return ("⛅", condition_text or "Partly Cloudy")
        if code_int == 1:
            return ("🌙" if night_mode else "🌤️", condition_text or ("Mostly Clear" if night_mode else "Mostly Sunny"))
        if code_int == 0:
            return ("🌙" if night_mode else "☀️", condition_text or ("Clear Night" if night_mode else "Sunny"))

    if "thunder" in txt or "storm" in txt:
        return ("⛈️", condition_text or "Thunderstorm")
    if "snow" in txt or "sleet" in txt or "blizzard" in txt:
        return ("❄️" if "heavy" in txt else "🌨️", condition_text or "Snow")
    if "fog" in txt or "mist" in txt or "haze" in txt:
        return ("🌫️", condition_text or "Foggy")
    if "drizzle" in txt or "light rain" in txt or "shower" in txt:
        return ("🌦️", condition_text or "Light Rain")
    if "rain" in txt:
        return ("🌧️", condition_text or "Rain")
    if "partly" in txt:
        return ("⛅", condition_text or "Partly Cloudy")
    if "cloud" in txt or "overcast" in txt:
        return ("☁️", condition_text or "Cloudy")
    if "mostly" in txt or "mainly" in txt:
        return ("🌙" if night_mode else "🌤️", condition_text or ("Mostly Clear" if night_mode else "Mostly Sunny"))
    if "sun" in txt or "clear" in txt:
        return ("🌙" if night_mode else "☀️", condition_text or ("Clear Night" if night_mode else "Sunny"))
    return ("⛅", condition_text or "Partly Cloudy")


def smog_intensity_icon(aqi_val: Any = None, pm25_val: Any = None) -> dict[str, str]:
    """
    Alag smog/pollution visual icon aur grey/dark smoke intensity.
    Jitni pollution barhti hai, grey/dark smoke intensity aur status color utna gehra hota hai.
    """
    aqi = _num_or_none(aqi_val)
    pm25 = _num_or_none(pm25_val)

    score = aqi
    if score is None and pm25 is not None:
        # Approximate US-EPA AQI reference from PM2.5 when AQI field is absent
        if pm25 <= 12.0:
            score = (50.0 / 12.0) * pm25
        elif pm25 <= 35.4:
            score = 51.0 + ((100.0 - 51.0) / (35.4 - 12.1)) * max(0.0, pm25 - 12.1)
        elif pm25 <= 55.4:
            score = 101.0 + ((150.0 - 101.0) / (55.4 - 35.5)) * max(0.0, pm25 - 35.5)
        elif pm25 <= 150.4:
            score = 151.0 + ((200.0 - 151.0) / (150.4 - 55.5)) * max(0.0, pm25 - 55.5)
        elif pm25 <= 250.4:
            score = 201.0 + ((300.0 - 201.0) / (250.4 - 150.5)) * max(0.0, pm25 - 150.5)
        else:
            score = 301.0 + min(199.0, max(0.0, (pm25 - 250.5) * 0.8))

    if score is None:
        return {
            "icon": "❔",
            "smoke_badge": "No Pollution Data",
            "intensity": "Unavailable",
            "category": "Data Unavailable",
            "color": "#64748B",
            "bg": "#F1F5F9",
        }

    if score <= 50:
        return {
            "icon": "🍃",
            "smoke_badge": "Clean Air",
            "intensity": "Minimal Smoke",
            "category": "Good",
            "color": "#16A34A",
            "bg": "#DCFCE7",
        }
    if score <= 100:
        return {
            "icon": "🌫️",
            "smoke_badge": "Light Haze",
            "intensity": "Light Grey Haze",
            "category": "Moderate",
            "color": "#CA8A04",
            "bg": "#FEF9C3",
        }
    if score <= 150:
        return {
            "icon": "🌫️💨",
            "smoke_badge": "Moderate Smog",
            "intensity": "Medium Grey Smoke",
            "category": "Unhealthy for Sensitive Groups",
            "color": "#EA580C",
            "bg": "#FFEDD5",
        }
    if score <= 200:
        return {
            "icon": "🏭🌫️",
            "smoke_badge": "Heavy Smog",
            "intensity": "Thick Grey Smoke",
            "category": "Unhealthy",
            "color": "#DC2626",
            "bg": "#FEE2E2",
        }
    if score <= 300:
        return {
            "icon": "🏭💨",
            "smoke_badge": "Very Heavy Smog",
            "intensity": "Dense Dark Smoke",
            "category": "Very Unhealthy",
            "color": "#7E22CE",
            "bg": "#F3E8FF",
        }
    return {
        "icon": "⛔💨",
        "smoke_badge": "Hazardous Smog",
        "intensity": "Severe Dark Smoke",
        "category": "Hazardous",
        "color": "#7F1D1D",
        "bg": "#FEE2E2",
    }


def _base_plotly_figure(
    df: pd.DataFrame,
    col_candidates: list[str],
    title: str,
    y_label: str,
    line_color: str,
    fill_rgba: str | None = None,
    height: int = 300,
    chart_type: str = "line",
) -> go.Figure:
    """Reusable HD Plotly helper jo single variable ko readable PKT timestamps k sath plot krta hai."""
    fig = go.Figure()
    if df is None or df.empty:
        fig.update_layout(
            title=f"{title} — No Data Available",
            height=height,
            paper_bgcolor=CARD_WHITE,
            plot_bgcolor=LIGHT_GREY_BG,
            margin=dict(l=48, r=20, t=46, b=46),
        )
        return fig

    dt = _extract_time_axis(df)
    target_col = next((c for c in col_candidates if c in df.columns), None)
    if target_col is None or dt.isna().all():
        fig.update_layout(
            title=f"{title} — Metric Unavailable",
            height=height,
            paper_bgcolor=CARD_WHITE,
            plot_bgcolor=LIGHT_GREY_BG,
            margin=dict(l=48, r=20, t=46, b=46),
        )
        return fig

    y_vals = pd.to_numeric(df[target_col], errors="coerce")
    plot_df = pd.DataFrame({"ts": dt, "y": y_vals}).dropna(subset=["ts", "y"]).sort_values("ts")
    if plot_df.empty:
        fig.update_layout(
            title=f"{title} — No Valid Readings",
            height=height,
            paper_bgcolor=CARD_WHITE,
            plot_bgcolor=LIGHT_GREY_BG,
            margin=dict(l=48, r=20, t=46, b=46),
        )
        return fig

    x_vals = plot_df["ts"]
    if chart_type == "bar":
        fig.add_trace(
            go.Bar(
                x=x_vals,
                y=plot_df["y"],
                name=y_label,
                marker=dict(color=line_color),
                hovertemplate="<b>%{x|%Y-%m-%d %I:%M %p} PKT</b><br>" + y_label + ": %{y}<extra></extra>",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=plot_df["y"],
                mode="lines+markers",
                name=y_label,
                line=dict(color=line_color, width=2.4),
                marker=dict(size=5, color=line_color),
                fill="tozeroy" if fill_rgba else None,
                fillcolor=fill_rgba,
                hovertemplate="<b>%{x|%Y-%m-%d %I:%M %p} PKT</b><br>" + y_label + ": %{y}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=NAVY_PRIMARY)),
        height=height,
        autosize=True,
        paper_bgcolor=CARD_WHITE,
        plot_bgcolor=LIGHT_GREY_BG,
        margin=dict(l=52, r=20, t=46, b=52),
        xaxis=dict(
            title="Time (PKT — AM/PM)",
            showgrid=True,
            gridcolor="#E2E8F0",
            tickformat="%b %d %I:%M %p",
            tickangle=-20,
            tickfont=dict(size=10, color=TEXT_MUTED),
        ),
        yaxis=dict(
            title=y_label,
            showgrid=True,
            gridcolor="#E2E8F0",
            rangemode="tozero" if any(k in y_label.lower() for k in ("aqi", "pm2.5", "pm10", "dust", "wind", "precipitation", "humidity")) else "normal",
            tickfont=dict(size=10, color=TEXT_MUTED),
        ),
        showlegend=False,
    )
    return fig


# --- Independent Weather Graphs ---

def weather_temperature_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    return _base_plotly_figure(
        df,
        ["temperature", "temperature_2m", "temperature_c", "temperature_2m_max"],
        "Temperature Trend",
        "Temperature (°C)",
        line_color="#D97706",
        fill_rgba="rgba(217, 119, 6, 0.12)",
        height=height,
        chart_type="line",
    )


def weather_humidity_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    return _base_plotly_figure(
        df,
        ["humidity", "relative_humidity_2m", "humidity_pct"],
        "Relative Humidity Trend",
        "Relative Humidity (%)",
        line_color="#0284C7",
        fill_rgba="rgba(2, 132, 199, 0.12)",
        height=height,
        chart_type="line",
    )


def weather_wind_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    return _base_plotly_figure(
        df,
        ["wind_speed", "wind_speed_10m", "wind_speed_kmh"],
        "Wind Speed Trend",
        "Wind Speed (km/h)",
        line_color="#0F9D94",
        fill_rgba="rgba(15, 157, 148, 0.12)",
        height=height,
        chart_type="line",
    )


def weather_precipitation_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    return _base_plotly_figure(
        df,
        ["precipitation", "precipitation_mm", "precipitation_sum", "rain"],
        "Precipitation",
        "Precipitation (mm)",
        line_color="#1D4ED8",
        height=height,
        chart_type="bar",
    )


# --- Independent Smog / Air-Quality Graphs ---

def smog_aqi_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    plot_df = df
    if df is not None and not df.empty:
        has_aqi = any(c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any() for c in ("us_aqi", "aqi_effective", "aqi"))
        if not has_aqi and ("pm2_5" in df.columns or "pm25" in df.columns):
            from analytics import pm25_to_us_aqi
            pcol = "pm2_5" if "pm2_5" in df.columns else "pm25"
            plot_df = df.copy()
            plot_df["aqi_effective"] = [pm25_to_us_aqi(v) for v in plot_df[pcol].tolist()]
    return _base_plotly_figure(
        plot_df,
        ["us_aqi", "aqi_effective", "aqi"],
        "US-EPA AQI Trend",
        "US AQI (Index)",
        line_color="#DC2626",
        fill_rgba="rgba(220, 38, 38, 0.10)",
        height=height,
        chart_type="line",
    )


def smog_pm25_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    return _base_plotly_figure(
        df,
        ["pm2_5", "pm25"],
        "PM2.5 (Smoke) Concentration Trend",
        "PM2.5 (Smoke) (µg/m³)",
        line_color="#7E22CE",
        fill_rgba="rgba(126, 34, 206, 0.10)",
        height=height,
        chart_type="line",
    )


def smog_pm10_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    return _base_plotly_figure(
        df,
        ["pm10"],
        "PM10 (Dust) Concentration Trend",
        "PM10 (Dust) (µg/m³)",
        line_color="#EA580C",
        fill_rgba="rgba(234, 88, 12, 0.10)",
        height=height,
        chart_type="line",
    )


def smog_dust_chart(df: pd.DataFrame, height: int = 290) -> go.Figure:
    return _base_plotly_figure(
        df,
        ["dust"],
        "Dust Concentration Trend",
        "Dust (µg/m³)",
        line_color="#475569",
        height=height,
        chart_type="bar",
    )


# --- Reusable Forecast Card Builders (HTML + Data Table Helpers) ---

def _compact_html(raw: str) -> str:
    """Strips leading indentation so Streamlit st.markdown never renders HTML as a code block."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def build_seven_day_weather_cards_html(daily_df: pd.DataFrame) -> str:
    """Builds horizontal daily weather forecast cards HTML with visual High-Low temperature range bars."""
    if daily_df is None or daily_df.empty:
        return "<div style='padding:12px;color:#475569;'>Forecast Unavailable</div>"

    tmax_all = pd.to_numeric(daily_df.get("temperature_2m_max", pd.Series(dtype=float)), errors="coerce").dropna()
    tmin_all = pd.to_numeric(daily_df.get("temperature_2m_min", pd.Series(dtype=float)), errors="coerce").dropna()
    global_min = float(tmin_all.min()) if not tmin_all.empty else None
    global_max = float(tmax_all.max()) if not tmax_all.empty else None
    span = (global_max - global_min) if (global_min is not None and global_max is not None and global_max > global_min) else 1.0

    cards: list[str] = []
    for _, row in daily_df.iterrows():
        raw_day = row.get("day_name")
        if raw_day is not None and pd.notna(raw_day) and str(raw_day).strip():
            day_lbl = str(raw_day).strip()
        else:
            parsed_d = _extract_time_axis(pd.DataFrame([row])).iloc[0]
            day_lbl = parsed_d.strftime("%a") if pd.notna(parsed_d) else "Day"
        date_lbl = str(row.get("date_label") or row.get("time") or "")[:10]
        w_code = row.get("weather_code")
        icon, cond = weather_condition_icon(wmo_code=w_code)
        tmax_num = _num_or_none(row.get("temperature_2m_max"))
        tmin_num = _num_or_none(row.get("temperature_2m_min"))
        tmax = _fmt_val(tmax_num, "°C")
        tmin = _fmt_val(tmin_num, "°C")
        pop = _fmt_val(row.get("precipitation_probability_max"), "%", decimals=0)
        wind = _fmt_val(row.get("wind_speed_10m_max"), " km/h")
        hum = _fmt_val(row.get("humidity_mean"), "%", decimals=0)

        if global_min is not None and global_max is not None and tmin_num is not None and tmax_num is not None and global_max > global_min:
            left_pct = max(0.0, min(92.0, ((tmin_num - global_min) / span) * 100.0))
            width_pct = max(8.0, min(100.0 - left_pct, ((tmax_num - tmin_num) / span) * 100.0))
            bar_html = (
                "<div style='position:relative;height:7px;background:#DCECE8;border-radius:999px;overflow:hidden;margin:6px 0;'>"
                f"<div style='position:absolute;left:{left_pct:.1f}%;width:{width_pct:.1f}%;height:100%;"
                "background:linear-gradient(90deg, #0284C7 0%, #F59E0B 60%, #EA580C 100%);border-radius:999px;'></div>"
                "</div>"
            )
        else:
            bar_html = "<div style='height:7px;background:#DCECE8;border-radius:999px;margin:6px 0;'></div>"

        cards.append(
            _compact_html(
                f"""
                <div style="min-width:162px;flex:1;background:linear-gradient(180deg, #F4FBF9 0%, #E1F3EF 100%);
                            border:1px solid #9BD6CB;border-radius:12px;padding:13px 13px;box-sizing:border-box;
                            box-shadow:0 2px 6px rgba(15,157,148,0.08);line-height:1.35;">
                    <div style="font-weight:800;color:{NAVY_PRIMARY};font-size:14.5px;">{day_lbl}</div>
                    <div style="color:{TEXT_MUTED};font-size:11px;margin-bottom:6px;">{date_lbl}</div>
                    <div style="font-size:28px;line-height:1.1;margin:4px 0;">{icon}</div>
                    <div style="font-size:12px;font-weight:700;color:#0F766E;margin-bottom:8px;">{cond}</div>
                    <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;">
                        <span style="color:#0369A1;font-weight:700;">L: {tmin}</span>
                        <span style="color:#B45309;font-weight:800;">H: {tmax}</span>
                    </div>
                    {bar_html}
                    <div style="font-size:11px;color:{TEXT_MUTED};margin-top:4px;">Rain: <b>{pop}</b></div>
                    <div style="font-size:11px;color:{TEXT_MUTED};">Wind: <b>{wind}</b></div>
                    <div style="font-size:11px;color:{TEXT_MUTED};">Humidity: <b>{hum}</b></div>
                </div>
                """
            )
        )

    return "<div style='display:flex;gap:10px;overflow-x:auto;padding:4px 12px 10px 4px;box-sizing:border-box;'>" + "".join(cards) + "<div style='min-width:4px;flex-shrink:0;'></div></div>"


def build_hourly_weather_cards_html(hourly_df: pd.DataFrame) -> str:
    """Builds horizontal scrollable hourly weather forecast cards HTML without right-edge clipping."""
    if hourly_df is None or hourly_df.empty:
        return "<div style='padding:12px;color:#475569;'>Forecast Unavailable</div>"

    dt = _extract_time_axis(hourly_df)
    items: list[str] = []
    for i, (_, row) in enumerate(hourly_df.iterrows()):
        t_val = dt.iloc[i] if i < len(dt) and pd.notna(dt.iloc[i]) else None
        t_str = t_val.strftime("%I:%M %p") if t_val is not None else str(row.get("time", ""))[-5:]
        hr = int(t_val.hour) if t_val is not None else None
        icon, cond = weather_condition_icon(wmo_code=row.get("weather_code"), hour=hr)
        temp = _fmt_val(row.get("temperature_2m"), "°C")
        pop = _fmt_val(row.get("precipitation_probability"), "%", decimals=0)
        wind = _fmt_val(row.get("wind_speed_10m"), " km/h")

        items.append(
            _compact_html(
                f"""
                <div style="min-width:146px;background:linear-gradient(180deg, #F4FBF9 0%, #E1F3EF 100%);
                            border:1px solid #9BD6CB;border-radius:12px;padding:12px;text-align:center;
                            flex-shrink:0;box-sizing:border-box;white-space:normal;overflow-wrap:anywhere;
                            box-shadow:0 2px 5px rgba(15,157,148,0.06);line-height:1.35;">
                    <div style="font-weight:800;color:{NAVY_PRIMARY};font-size:12px;">{t_str}</div>
                    <div style="font-size:24px;margin:6px 0;">{icon}</div>
                    <div style="font-size:15px;font-weight:800;color:{NAVY_PRIMARY};">{temp}</div>
                    <div style="font-size:11.5px;font-weight:700;color:#0F766E;margin:3px 0 6px 0;">{cond}</div>
                    <div style="font-size:11px;color:#0284C7;">Rain: <b>{pop}</b></div>
                    <div style="font-size:11px;color:{TEXT_MUTED};">Wind: <b>{wind}</b></div>
                </div>
                """
            )
        )

    return "<div style='display:flex;gap:10px;overflow-x:auto;padding:4px 14px 10px 4px;box-sizing:border-box;'>" + "".join(items) + "<div style='min-width:6px;flex-shrink:0;'></div></div>"


def build_seven_day_smog_cards_html(daily_df: pd.DataFrame) -> str:
    """Builds horizontal daily smog/air-quality forecast cards HTML (pollution data only)."""
    if daily_df is None or daily_df.empty:
        return "<div style='padding:12px;color:#475569;'>Forecast Unavailable</div>"

    cards: list[str] = []
    for _, row in daily_df.iterrows():
        day_lbl = str(row.get("day_name") or "Day")
        date_lbl = str(row.get("date_label") or "")[:10]
        aqi_v = _num_or_none(row.get("pm25_us_aqi"))
        if aqi_v is None:
            aqi_v = _num_or_none(row.get("us_aqi"))
        peak_v = _num_or_none(row.get("us_aqi_max"))
        pm25_v = _num_or_none(row.get("pm2_5"))
        pm10_v = _num_or_none(row.get("pm10"))
        info = smog_intensity_icon(aqi_val=aqi_v, pm25_val=pm25_v)
        peak_line = (
            f"<div style='font-size:11px;color:{TEXT_MUTED};margin-top:2px;'>"
            f"Peak Model AQI: <b>{_fmt_val(peak_v, '', decimals=0)}</b></div>"
            if peak_v is not None else ""
        )

        cards.append(
            _compact_html(
                f"""
                <div style="min-width:168px;flex:1;background:linear-gradient(180deg, #F6FCFA 0%, {info['bg']} 100%);
                            border:2px solid {info['color']};border-radius:12px;padding:14px 13px;
                            box-shadow:0 2px 6px rgba(20,43,69,0.07);line-height:1.35;">
                    <div style="font-weight:800;color:{NAVY_PRIMARY};font-size:14.5px;">{day_lbl}</div>
                    <div style="color:{TEXT_MUTED};font-size:11px;margin-bottom:8px;">{date_lbl}</div>
                    <div style="font-size:26px;line-height:1.1;margin:4px 0 6px 0;">{info['icon']}</div>
                    <div style="display:inline-block;background:{info['bg']};border:1px solid {info['color']};
                                border-radius:999px;padding:2px 8px;font-size:11px;font-weight:700;
                                color:{info['color']};margin-bottom:4px;">{info['smoke_badge']}</div>
                    <div style="font-size:11px;color:{NAVY_PRIMARY};margin-bottom:8px;">{info['intensity']}</div>
                    <div style="font-size:15px;font-weight:800;color:{NAVY_PRIMARY};">Forecast AQI: {_fmt_val(aqi_v, '', decimals=0)}</div>
                    <div style="font-size:10.5px;color:{TEXT_MUTED};">Basis: PM2.5 Est. ({info['category']})</div>
                    {peak_line}
                    <div style="font-size:11.5px;color:{TEXT_MUTED};margin-top:6px;">PM2.5 (Smoke): <b>{_fmt_val(pm25_v, ' µg/m³')}</b></div>
                    <div style="font-size:11.5px;color:{TEXT_MUTED};margin-top:2px;">PM10 (Dust): <b>{_fmt_val(pm10_v, ' µg/m³')}</b></div>
                </div>
                """
            )
        )

    return "<div style='display:flex;gap:12px;overflow-x:auto;padding-bottom:8px;'>" + "".join(cards) + "</div>"


def build_hourly_smog_cards_html(hourly_df: pd.DataFrame) -> str:
    """Builds horizontal scrollable hourly smog cards without right-edge clipping or duplicate sub-labels."""
    if hourly_df is None or hourly_df.empty:
        return "<div style='padding:12px;color:#475569;'>Forecast Unavailable</div>"

    dt = _extract_time_axis(hourly_df)
    items: list[str] = []
    for i, (_, row) in enumerate(hourly_df.iterrows()):
        t_val = dt.iloc[i] if i < len(dt) and pd.notna(dt.iloc[i]) else None
        t_str = t_val.strftime("%I:%M %p") if t_val is not None else str(row.get("time", ""))[-5:]
        pm25_v = _num_or_none(row.get("pm2_5"))
        pm10_v = _num_or_none(row.get("pm10"))
        aqi_v = _num_or_none(row.get("pm25_us_aqi"))
        if aqi_v is None:
            aqi_v = _num_or_none(row.get("us_aqi"))
        info = smog_intensity_icon(aqi_val=aqi_v, pm25_val=pm25_v)

        items.append(
            _compact_html(
                f"""
                <div style="min-width:158px;background:linear-gradient(180deg, #F6FCFA 0%, {info['bg']} 100%);
                            border:1.5px solid {info['color']};border-radius:12px;padding:12px;text-align:center;
                            flex-shrink:0;box-sizing:border-box;white-space:normal;overflow-wrap:anywhere;
                            box-shadow:0 2px 5px rgba(15,157,148,0.07);line-height:1.35;">
                    <div style="font-weight:800;color:{NAVY_PRIMARY};font-size:12.5px;margin-bottom:4px;">{t_str}</div>
                    <div style="font-size:22px;margin:4px 0 6px 0;">{info['icon']}</div>
                    <div style="font-size:14px;font-weight:800;color:{info['color']};">Est. AQI {_fmt_val(aqi_v, '', decimals=0)}</div>
                    <div style="display:inline-block;background:{info['bg']};border:1px solid {info['color']};
                                border-radius:999px;padding:2px 9px;font-size:10.5px;font-weight:700;
                                color:{info['color']};margin:6px 0 6px 0;">{info['smoke_badge']}</div>
                    <div style="font-size:11.5px;color:{NAVY_PRIMARY};">PM2.5: <b>{_fmt_val(pm25_v, ' µg/m³')}</b></div>
                    <div style="font-size:11.5px;color:{TEXT_MUTED};margin-top:2px;">PM10: <b>{_fmt_val(pm10_v, ' µg/m³')}</b></div>
                </div>
                """
            )
        )

    return "<div style='display:flex;gap:10px;overflow-x:auto;padding:4px 14px 10px 4px;box-sizing:border-box;'>" + "".join(items) + "<div style='min-width:6px;flex-shrink:0;'></div></div>"


def build_aqi_ranking_list_html(rank_df: pd.DataFrame, header_title: str, accent_hex: str = EMERALD_DEEP) -> str:
    """Renders a clean styled ranking card (#1-#10 by default, scrollable only if >12 rows) with rank, city, and AQI pill."""
    if rank_df is None or rank_df.empty:
        return _compact_html(
            f"""
            <div style="background:linear-gradient(180deg,#F4FBF9 0%,#E4F4F0 100%);border:1px solid #A7DAD1;
                        border-radius:12px;padding:14px;color:#475569;">
                <div style="font-weight:800;color:{NAVY_PRIMARY};font-size:15px;margin-bottom:6px;">{header_title}</div>
                <div>No valid city AQI observations available.</div>
            </div>
            """
        )

    rows_html: list[str] = []
    for _, row in rank_df.iterrows():
        rk = str(row.get("Rank") or "")
        cname = str(row.get("City") or "")
        prov = str(row.get("Province") or "")
        aqi_val = _fmt_val(row.get("US AQI"), "", decimals=0)
        cat = str(row.get("AQI Category") or "")
        col = str(row.get("Color") or "#64748B")
        pm25_s = _fmt_val(row.get("PM2.5 (µg/m³)"), " µg/m³")

        rows_html.append(
            _compact_html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;
                            padding:8px 10px;margin-bottom:6px;border-radius:9px;
                            background:rgba(255,255,255,0.78);border:1px solid #CBE7E1;">
                    <div style="display:flex;align-items:center;gap:10px;min-width:0;">
                        <span style="font-weight:800;font-size:12px;color:#0F766E;min-width:30px;">{rk}</span>
                        <div>
                            <div style="font-weight:700;font-size:13.5px;color:{NAVY_PRIMARY};line-height:1.2;">{cname}</div>
                            <div style="font-size:10.5px;color:{TEXT_MUTED};">{prov} • PM2.5: {pm25_s}</div>
                        </div>
                    </div>
                    <span style="background:{col};color:#FFFFFF;border-radius:999px;padding:3px 10px;
                                 font-size:11.5px;font-weight:800;white-space:nowrap;"
                          title="{cat}">AQI {aqi_val}</span>
                </div>
                """
            )
        )

    cnt_lbl = f"<span style='font-size:11.5px;font-weight:600;color:#475569;'>(Top {len(rank_df)} shown)</span>"
    list_wrap_style = "max-height:520px;overflow-y:auto;padding-right:4px;" if len(rank_df) > 12 else ""
    return _compact_html(
        f"""
        <div style="background:linear-gradient(180deg, #F4FBF9 0%, #E1F3EF 100%);
                    border:1px solid #9BD6CB;border-top:4px solid {accent_hex};
                    border-radius:12px;padding:14px;box-shadow:0 2px 6px rgba(15,157,148,0.08);">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                <span style="font-weight:800;color:{NAVY_PRIMARY};font-size:15px;">{header_title}</span>
                {cnt_lbl}
            </div>
            <div style="{list_wrap_style}">
                {''.join(rows_html)}
            </div>
        </div>
        """
    )


def build_city_safety_precautions_html(assessment: dict[str, Any]) -> str:
    """Renders the dynamic city-specific Weather + Air Quality Outdoor Safety & Precautions card HTML."""
    city = str(assessment.get("city") or "Selected City")
    verdict = str(assessment.get("verdict") or "Go Out with Caution")
    v_icon = str(assessment.get("verdict_icon") or "⚠️")
    v_col = str(assessment.get("verdict_color") or "#D97706")
    v_bg = str(assessment.get("verdict_bg") or "#FFFBEB")
    why_txt = str(assessment.get("why_verdict") or "")
    snap = assessment.get("metrics_snapshot") or {}
    precautions = assessment.get("precautions") or []
    disclaimer = str(
        assessment.get("disclaimer")
        or "Informational guidance only based on available weather and air-quality readings; not medical advice."
    )

    chips = [
        f"US AQI: <b>{snap.get('aqi', 'N/A')}</b> ({snap.get('category', 'N/A')})",
        f"PM2.5: <b>{snap.get('pm25', 'N/A')}</b>",
        f"PM10: <b>{snap.get('pm10', 'N/A')}</b>",
        f"Weather: <b>{snap.get('weather', 'N/A')}</b> • <b>{snap.get('temp', 'N/A')}</b>",
        f"Wind: <b>{snap.get('wind', 'N/A')}</b>",
    ]
    if snap.get("precip", "N/A") not in {"N/A", "0.0 mm"}:
        chips.append(f"Rain: <b>{snap['precip']}</b>")
    if snap.get("visibility", "N/A") != "N/A":
        chips.append(f"Visibility: <b>{snap['visibility']}</b>")

    chip_html = "".join(
        f"<span style='display:inline-block;background:#FFFFFF;border:1px solid #B5DFD1;border-radius:999px;"
        f"padding:3px 10px;font-size:11.5px;color:{NAVY_PRIMARY};margin:2px 6px 2px 0;'>{c}</span>"
        for c in chips
    )

    tip_icons = {
        "Outdoor Movement": "🚶",
        "Mask & Respiratory": "😷",
        "Weather, Gear & Visibility": "🌦️",
        "Children, Elderly & Sensitive": "🛡️",
    }
    tip_cards: list[str] = []
    for title, desc in precautions:
        ico = tip_icons.get(str(title), "•")
        tip_cards.append(
            _compact_html(
                f"""
                <div style="background:rgba(255,255,255,0.88);border:1px solid #CBE7DC;
                            border-left:3.5px solid {v_col};border-radius:9px;padding:10px 12px;">
                    <div style="font-size:12.5px;font-weight:800;color:{NAVY_PRIMARY};margin-bottom:3px;">{ico} {title}</div>
                    <div style="font-size:12px;color:#334155;line-height:1.45;">{desc}</div>
                </div>
                """
            )
        )

    return _compact_html(
        f"""
        <div style="background:linear-gradient(135deg,#F2FAF7 0%,#E8F4FA 100%);
                    border:1.5px solid #9BD6C4;border-top:4px solid {v_col};
                    border-radius:14px;padding:16px 18px;margin:8px 0 14px 0;
                    box-shadow:0 3px 10px rgba(14,90,122,0.08);">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;">
                <div>
                    <div style="font-size:16px;font-weight:800;color:{NAVY_PRIMARY};">🛡️ Outdoor Safety &amp; Precautions — {city}</div>
                    <div style="font-size:11.5px;color:{TEXT_MUTED};margin-top:2px;">Live Weather &amp; Air-Quality Readiness Assessment</div>
                </div>
                <span style="background:{v_bg};color:{v_col};border:1.5px solid {v_col};
                             border-radius:999px;padding:6px 14px;font-size:13px;font-weight:800;white-space:nowrap;">
                    {v_icon} {verdict}
                </span>
            </div>
            <div style="margin-bottom:10px;">{chip_html}</div>
            <div style="background:#FFFFFF;border:1px solid #CBE7DC;border-left:4px solid {TEAL_BLUE};
                        border-radius:9px;padding:10px 12px;margin-bottom:12px;">
                <div style="font-size:12px;font-weight:800;color:{TEAL_BLUE};margin-bottom:2px;">Why This Verdict?</div>
                <div style="font-size:12.5px;color:{NAVY_PRIMARY};line-height:1.45;">{why_txt}</div>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin-bottom:10px;">
                {''.join(tip_cards)}
            </div>
            <div style="font-size:11px;font-style:italic;color:{TEXT_MUTED};">{disclaimer}</div>
        </div>
        """
    )


# --- Existing Compatibility Functions (Map & Matplotlib) ---

def _radius_circle_coords(lat: float, lon: float, radius_km: float = 10.0, n_pts: int = 72) -> tuple[list[float], list[float]]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_pts)
    dlat = (radius_km / 111.32) * np.cos(angles)
    cos_lat = max(0.15, math.cos(math.radians(lat)))
    dlon = (radius_km / (111.32 * cos_lat)) * np.sin(angles)
    return (lat + dlat).tolist(), (lon + dlon).tolist()


def plotly_pakistan_map(
    snap_df: pd.DataFrame,
    selected_city: str = "Bahawalpur",
    selected_province: str = "All Pakistan",
    focus_city_only: bool = False,
    radius_km: float = 10.0,
    logged_cities: set[str] | None = None,
    use_fallback_geo: bool = False,
) -> go.Figure:
    """
    Pakistan ka interactive map banata hai (Plotly Scattermap + fallback support).
    10 km circle sirf geographical boundary dikhata hai; fake sensors ya duplicate station readings nahi banata.
    """
    logged_cities = logged_cities or set()
    fig = go.Figure()

    if snap_df is None or snap_df.empty:
        fig.update_layout(
            title="Pakistan Air Quality Map — No Valid Location Data Available",
            height=460,
            paper_bgcolor="#F2FAF8",
            plot_bgcolor="#F2FAF8",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            annotations=[dict(text="No city/area coordinates available for the active filter.", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color=TEXT_MUTED))],
            margin=dict(l=12, r=12, t=46, b=12),
        )
        return fig

    df = snap_df.copy()
    if "lat" in df.columns and "latitude" in df.columns:
        df["lat"] = df["lat"].combine_first(df["latitude"])
    elif "lat" not in df.columns and "latitude" in df.columns:
        df["lat"] = df["latitude"]
    if "lon" in df.columns and "longitude" in df.columns:
        df["lon"] = df["lon"].combine_first(df["longitude"])
    elif "lon" not in df.columns and "longitude" in df.columns:
        df["lon"] = df["longitude"]

    has_area_rows = (
        focus_city_only
        and bool(selected_city)
        and "ParentCity" in df.columns
        and (df["ParentCity"].astype(str).str.lower() == str(selected_city).lower()).any()
    )

    sel_prov_norm = (selected_province or "").strip().lower()
    if sel_prov_norm and sel_prov_norm not in {"all pakistan", "all provinces"} and "Province" in df.columns and not has_area_rows:
        def _prov_eq(pv: Any) -> bool:
            p_low = str(pv or "").strip().lower()
            if sel_prov_norm == "islamabad":
                return p_low in {"islamabad", "islamabad capital territory"}
            if sel_prov_norm in {"azad jammu & kashmir", "azad kashmir", "ajk"}:
                return p_low in {"azad jammu & kashmir", "azad kashmir", "ajk"}
            return p_low == sel_prov_norm

        df = df[df["Province"].apply(_prov_eq)]

    if focus_city_only and selected_city and "City" in df.columns:
        if has_area_rows:
            df = df[df["ParentCity"].astype(str).str.lower() == selected_city.lower()]
        else:
            sub = df[df["City"].astype(str).str.lower() == selected_city.lower()]
            if not sub.empty:
                df = sub

    df["lat"] = pd.to_numeric(df.get("lat"), errors="coerce")
    df["lon"] = pd.to_numeric(df.get("lon"), errors="coerce")
    df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if df.empty:
        fig.update_layout(
            title="Pakistan Air Quality Map — No Matching Coordinates",
            height=460,
            paper_bgcolor="#F2FAF8",
            plot_bgcolor="#F2FAF8",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            annotations=[dict(text="No locations with valid coordinates match the selected filter.", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=14, color=TEXT_MUTED))],
            margin=dict(l=12, r=12, t=46, b=12),
        )
        return fig

    center_lat, center_lon, zoom_lvl = 30.3753, 69.3451, 4.7
    focus_match = df[df["City"].str.lower() == str(selected_city).lower()] if "City" in df.columns else pd.DataFrame()
    if focus_city_only:
        if has_area_rows:
            center_lat = float(df["lat"].mean())
            center_lon = float(df["lon"].mean())
            zoom_lvl = 11.0
        elif not focus_match.empty:
            center_lat = float(focus_match.iloc[0]["lat"])
            center_lon = float(focus_match.iloc[0]["lon"])
            zoom_lvl = 10.6
    elif selected_province and selected_province not in {"All Pakistan", "All Provinces"} and not df.empty:
        center_lat = float(df["lat"].mean())
        center_lon = float(df["lon"].mean())
        zoom_lvl = 5.8

    for _, row in df.iterrows():
        cname = str(row.get("City", "Unknown"))
        aqi_v = _num_or_none(row.get("US AQI"))
        pm25_v = _num_or_none(row.get("PM2.5 (µg/m³)"))
        pm10_v = _num_or_none(row.get("PM10 (µg/m³)"))
        temp_v = _num_or_none(row.get("Temp (°C)"))
        wind_v = _num_or_none(row.get("Wind (km/h)"))
        s_info = smog_intensity_icon(aqi_val=aqi_v, pm25_val=pm25_v)
        cat = str(row.get("Category") or s_info["category"])
        m_color = AQI_COLOR_MAP.get(cat, s_info["color"])
        src_lbl = str(row.get("Data Source") or "Open-Meteo")
        if "Sensor.Community" in src_lbl or "WAQI" in src_lbl:
            basis = "Physical Ground Monitor (PM2.5 US-EPA)"
        elif cname in logged_cities or "Logged" in src_lbl:
            basis = "Logged/Observed + Model (PM2.5 US-EPA)"
        else:
            basis = "Forecast / Model Estimate (PM2.5 US-EPA)"

        hover_html = (
            f"<b>{cname}</b> ({row.get('Province', 'Pakistan')})<br>"
            f"US-EPA AQI: {_fmt_val(aqi_v, '', decimals=0)} ({cat})<br>"
            f"PM2.5: {_fmt_val(pm25_v, ' µg/m³')} | PM10: {_fmt_val(pm10_v, ' µg/m³')}<br>"
            f"Temp: {_fmt_val(temp_v, ' °C')} | Wind: {_fmt_val(wind_v, ' km/h')}<br>"
            f"AQI Basis: {basis}<br>"
            f"Source: {src_lbl}<br>"
            f"Updated: {row.get('Updated (PKT)', 'N/A')}"
        )

        if use_fallback_geo:
            fig.add_trace(
                go.Scattergeo(
                    lat=[float(row["lat"])],
                    lon=[float(row["lon"])],
                    mode="markers+text",
                    text=[cname],
                    textposition="top center",
                    showlegend=False,
                    marker=dict(size=11, color=m_color, line=dict(color=NAVY_PRIMARY, width=1)),
                    hovertext=[hover_html],
                    hoverinfo="text",
                )
            )
        else:
            fig.add_trace(
                go.Scattermap(
                    lat=[float(row["lat"])],
                    lon=[float(row["lon"])],
                    mode="markers+text",
                    text=[cname],
                    textposition="top center",
                    showlegend=False,
                    marker=dict(size=13, color=m_color),
                    hovertext=[hover_html],
                    hoverinfo="text",
                )
            )

    # Legend items
    trace_cls = go.Scattergeo if use_fallback_geo else go.Scattermap
    for leg_label, leg_col in [
        ("Good", "#16A34A"),
        ("Moderate", "#EAB308"),
        ("Unhealthy for Sensitive Groups", "#F97316"),
        ("Unhealthy", "#DC2626"),
        ("Very Unhealthy", "#7E22CE"),
        ("Hazardous", "#7F1D1D"),
    ]:
        fig.add_trace(
            trace_cls(
                lat=[None],
                lon=[None],
                mode="markers",
                name=leg_label,
                marker=dict(size=10, color=leg_col),
                hoverinfo="skip",
            )
        )

    # 10 km geographical radius boundary when focusing on a specific city
    if (not focus_match.empty or has_area_rows) and focus_city_only:
        clat, clons = _radius_circle_coords(center_lat, center_lon, radius_km=float(radius_km))
        fig.add_trace(
            trace_cls(
                lat=clat,
                lon=clons,
                mode="lines",
                name=f"{radius_km:.0f} km City Boundary",
                line=dict(color=NAVY_PRIMARY, width=2.5),
                hovertext=[f"{radius_km:.0f} km boundary around {selected_city}"],
                hoverinfo="text",
            )
        )

    if use_fallback_geo:
        fig.update_layout(
            title=f"{BRAND_NAME} — {selected_city} Area Map (Geo)" if has_area_rows else f"{BRAND_NAME} — Pakistan Air Quality Map (Geo)",
            height=500,
            margin=dict(l=10, r=10, t=46, b=10),
            paper_bgcolor="#F2FAF8",
            geo=dict(
                scope="asia",
                center=dict(lat=center_lat, lon=center_lon),
                projection_scale=18.0 if (focus_city_only or has_area_rows) else 5.8,
                showland=True,
                landcolor="#F1F5F9",
                showcountries=True,
                countrycolor="#94A3B8",
            ),
        )
    else:
        fig.update_layout(
            title=f"{BRAND_NAME} — {selected_city} Area Air Quality Map" if has_area_rows else f"{BRAND_NAME} — Interactive Pakistan Air Quality Map",
            height=500,
            margin=dict(l=10, r=10, t=46, b=10),
            paper_bgcolor="#F2FAF8",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.01,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(242,250,248,0.94)",
            ),
            map=dict(
                style="open-street-map",
                center=dict(lat=center_lat, lon=center_lon),
                zoom=zoom_lvl,
            ),
        )

    return fig


def matplotlib_correlation_png(df: pd.DataFrame, x_col: str = "wind_speed", y_col: str = "pm2_5") -> bytes:
    """Matplotlib scatter + linear trendline PNG bytes banata hai (bina causation claim kiye)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    fig.patch.set_facecolor(CARD_WHITE)
    ax.set_facecolor(LIGHT_GREY_BG)

    if df is None or df.empty or x_col not in df.columns or y_col not in df.columns:
        ax.text(0.5, 0.5, "Insufficient data for correlation plot", ha="center", va="center", color=TEXT_MUTED)
        buf = BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()

    paired = pd.DataFrame({
        "x": pd.to_numeric(df[x_col], errors="coerce"),
        "y": pd.to_numeric(df[y_col], errors="coerce"),
    }).dropna()

    if len(paired) < 2:
        ax.text(0.5, 0.5, "Not enough paired points", ha="center", va="center", color=TEXT_MUTED)
    else:
        ax.scatter(paired["x"], paired["y"], alpha=0.72, color=TEAL_ACCENT, edgecolors=NAVY_PRIMARY, s=28)
        if float(paired["x"].std()) > 0:
            m, b = np.polyfit(paired["x"], paired["y"], 1)
            xs = np.linspace(float(paired["x"].min()), float(paired["x"].max()), 50)
            ax.plot(xs, m * xs + b, color="#DC2626", linewidth=1.8, linestyle="--", label="Linear fit (non-causal)")
            ax.legend(frameon=True, facecolor=CARD_WHITE, fontsize=8)
        r_val = paired["x"].corr(paired["y"])
        ax.set_title(f"{y_col} vs {x_col} (r = {r_val:.2f} — correlation only)", fontsize=10, color=NAVY_PRIMARY)

    ax.set_xlabel(x_col, fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel(y_col, fontsize=9, color=TEXT_MUTED)
    ax.grid(True, linestyle=":", alpha=0.5)

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def matplotlib_purifier_decay_png(room_volume_m3: float, cadr_m3h: float, hours: int = 4) -> bytes:
    """Air purifier room air decay curve ka Matplotlib PNG bytes plot banata hai."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    fig.patch.set_facecolor(CARD_WHITE)
    ax.set_facecolor(LIGHT_GREY_BG)

    vol = max(1.0, float(room_volume_m3))
    cadr = max(0.0, float(cadr_m3h))
    ach_eff = cadr / vol
    t_hrs = np.linspace(0.0, max(0.5, float(hours)), 80)
    remaining_pct = 100.0 * np.exp(-ach_eff * t_hrs)

    ax.plot(t_hrs, remaining_pct, color=TEAL_ACCENT, linewidth=2.4)
    ax.fill_between(t_hrs, remaining_pct, color=TEAL_ACCENT, alpha=0.14)
    ax.set_title(f"Indoor Particle Decay Estimate (Effective ACH = {ach_eff:.2f} h⁻¹)", fontsize=10, color=NAVY_PRIMARY)
    ax.set_xlabel("Elapsed Time (Hours)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Remaining Indoor Fraction (%)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.5)

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def matplotlib_pdf_trend_chart_png(df: pd.DataFrame, city: str = "") -> bytes:
    """
    Generates a crisp 3-panel high-DPI Matplotlib overview figure for executive PDF reports:
      Panel A: PM2.5 hourly & 3-hour moving average with WHO (15), NEQS (35), Alert (75) lines
      Panel B: PM10 & Surface Dust with Pakistan NEQS PM10 (150) reference line
      Panel C: Wind Speed (km/h) & Air Temperature (°C) on dual y-axes
    All subplots share the Asia/Karachi (PKT) timestamp axis and avoid overlapping legends/labels.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10.2, 8.4),
        dpi=220,
        sharex=True,
        gridspec_kw={"hspace": 0.60},
    )
    fig.patch.set_facecolor("#FFFFFF")

    if df is None or df.empty:
        for idx, ax in enumerate(axes):
            ax.set_facecolor("#F8FCFB")
            if idx == 1:
                ax.text(0.5, 0.5, "Insufficient observations available for trend chart.", ha="center", va="center", color=TEXT_MUTED, fontsize=11)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()

    work = df.copy()
    work["_ts"] = _extract_time_axis(work)
    work = work.dropna(subset=["_ts"]).sort_values("_ts").reset_index(drop=True)
    if work.empty:
        for idx, ax in enumerate(axes):
            ax.set_facecolor("#F8FCFB")
            if idx == 1:
                ax.text(0.5, 0.5, "No valid Asia/Karachi (PKT) timestamps available.", ha="center", va="center", color=TEXT_MUTED, fontsize=11)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()

    ts_vals = work["_ts"]
    t_min, t_max = ts_vals.min(), ts_vals.max()
    now_pkt = datetime.now(ZoneInfo("Asia/Karachi")).replace(tzinfo=None)
    show_now = bool(pd.notna(t_min) and pd.notna(t_max) and t_min <= now_pkt <= t_max)

    pm25_s = pd.to_numeric(work["pm2_5"] if "pm2_5" in work else work.get("pm25", pd.Series(dtype=float)), errors="coerce")
    pm10_s = pd.to_numeric(work.get("pm10", pd.Series(dtype=float)), errors="coerce")
    dust_s = pd.to_numeric(work.get("dust", pd.Series(dtype=float)), errors="coerce")
    wind_s = pd.to_numeric(work["wind_speed"] if "wind_speed" in work else work.get("wind_speed_10m", pd.Series(dtype=float)), errors="coerce")
    temp_s = pd.to_numeric(work["temperature"] if "temperature" in work else work.get("temperature_2m", pd.Series(dtype=float)), errors="coerce")

    # Panel A: PM2.5 Concentration Trend & Forecast
    ax_a = axes[0]
    ax_a.set_facecolor("#F8FCFB")
    if pm25_s.notna().any():
        ax_a.plot(ts_vals, pm25_s, color="#7E22CE", linewidth=1.7, alpha=0.85, label="Hourly PM2.5 (µg/m³)")
        ma3 = pm25_s.rolling(window=3, min_periods=1).mean()
        ax_a.plot(ts_vals, ma3, color=NAVY_PRIMARY, linewidth=2.0, label="3-Hr Moving Avg")
    ax_a.axhline(15.0, color="#16A34A", linestyle=":", linewidth=1.3, label="WHO Guideline (15)")
    ax_a.axhline(35.0, color="#D97706", linestyle="--", linewidth=1.3, label="PK NEQS (35)")
    ax_a.axhline(75.0, color="#DC2626", linestyle="-.", linewidth=1.3, label="Alert (75)")
    if show_now:
        ax_a.axvline(now_pkt, color="#0F766E", linestyle="--", linewidth=1.3, label="Current Time (PKT)")
    ax_a.set_ylabel("PM2.5 (µg/m³)", fontsize=9, fontweight="bold", color=NAVY_PRIMARY)
    city_hdr = f" — {city}" if city else ""
    ax_a.set_title(f"Panel A: PM2.5 Concentration Trend & Thresholds{city_hdr}", fontsize=10, fontweight="bold", color=NAVY_PRIMARY, loc="left", pad=34)
    ax_a.grid(True, linestyle=":", alpha=0.45)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Panel B: PM10 & Surface Dust
    ax_b = axes[1]
    ax_b.set_facecolor("#F8FCFB")
    if pm10_s.notna().any():
        ax_b.plot(ts_vals, pm10_s, color="#EA580C", linewidth=1.8, label="PM10 (µg/m³)")
    if dust_s.notna().any():
        ax_b.plot(ts_vals, dust_s, color="#64748B", linewidth=1.5, linestyle="-.", label="Surface Dust (µg/m³)")
    ax_b.axhline(150.0, color="#DC2626", linestyle="--", linewidth=1.3, label="PK NEQS PM10 (150)")
    if show_now:
        ax_b.axvline(now_pkt, color="#0F766E", linestyle="--", linewidth=1.3, label="Current Time (PKT)")
    ax_b.set_ylabel("Concentration (µg/m³)", fontsize=9, fontweight="bold", color=NAVY_PRIMARY)
    ax_b.set_title("Panel B: Coarse Particulate Matter (PM10) & Surface Dust", fontsize=10, fontweight="bold", color=NAVY_PRIMARY, loc="left", pad=26)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Panel C: Wind Speed & Temperature (dual axes)
    ax_c = axes[2]
    ax_c.set_facecolor("#F8FCFB")
    h1, l1 = [], []
    h2, l2 = [], []
    if wind_s.notna().any():
        ax_c.plot(ts_vals, wind_s, color=TEAL_ACCENT, linewidth=1.8, label="Wind Speed (km/h)")
        h1, l1 = ax_c.get_legend_handles_labels()
    if show_now:
        ax_c.axvline(now_pkt, color="#0F766E", linestyle="--", linewidth=1.3, label="Current Time (PKT)")
        h1, l1 = ax_c.get_legend_handles_labels()
    ax_c.set_ylabel("Wind (km/h)", fontsize=9, fontweight="bold", color="#0F766E")

    ax_c2 = ax_c.twinx()
    if temp_s.notna().any():
        ax_c2.plot(ts_vals, temp_s, color="#D97706", linewidth=1.8, label="Air Temperature (°C)")
        h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c2.set_ylabel("Temperature (°C)", fontsize=9, fontweight="bold", color="#B45309")

    ax_c.set_title("Panel C: Meteorological Drivers (Wind Speed & Temperature)", fontsize=10, fontweight="bold", color=NAVY_PRIMARY, loc="left", pad=26)
    ax_c.grid(True, linestyle=":", alpha=0.45)
    if h1 or h2:
        ax_c.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    formatter = mdates.DateFormatter("%d %b\n%I:%M %p")
    ax_c.xaxis.set_major_locator(locator)
    ax_c.xaxis.set_major_formatter(formatter)
    ax_c.set_xlabel("Time (Asia/Karachi — PKT)", fontsize=9, fontweight="bold", color=NAVY_PRIMARY)
    ax_c.tick_params(axis="x", labelsize=8)

    for ax in (ax_a, ax_b, ax_c):
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.tick_params(axis="y", labelsize=8)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()