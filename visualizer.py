"""
visualizer.py
=============
Self-explanatory, publication-grade Matplotlib figures for the City Smog Advisor.

Every chart uses object-oriented Matplotlib Figures (thread-safe in Streamlit),
question-driven titles, clear axis units, WHO / Pakistan NEQS reference lines,
and plain-English legend labels so any user can immediately interpret the data.
"""
from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import analytics as an

INK = "#10252d"
MUTED = "#4b6068"
GRID = "#dce5e8"
TEAL = "#0f766e"
GREEN = "#16a34a"
AMBER = "#d97706"
RED = "#dc2626"
BLUE = "#2563eb"
PURPLE = "#7c3aed"
STATION_COLORS = [TEAL, BLUE, AMBER, PURPLE, "#db2777", "#0891b2", "#65a30d", "#9333ea"]


def _style(ax, title: str, ylabel: str, xlabel: str | None = None) -> None:
    """Apply clean, high-readability styling to an axes object."""
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)
    ax.set_ylabel(ylabel, fontsize=9, fontweight="semibold", color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, fontweight="semibold", color=INK)
    ax.grid(True, color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.2, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9fb1b8")


def _limit_lines(ax, alarm: float | None = None, pm10: bool = False) -> None:
    """Draw international (WHO), national (NEQS), and custom user safety threshold lines."""
    who = an.WHO_24H_PM10 if pm10 else an.WHO_24H_PM25
    neqs = an.NEQS_24H_PM10 if pm10 else an.NEQS_24H_PM25
    ax.axhline(who, color=GREEN, ls="--", lw=1.2, label=f"WHO Safe Limit ({who:.0f} µg/m³)")
    ax.axhline(neqs, color=AMBER, ls="--", lw=1.2, label=f"Pakistan NEQS Limit ({neqs:.0f} µg/m³)")
    if alarm is not None and not pm10:
        ax.axhline(alarm, color=RED, ls=":", lw=1.7, label=f"Your Safety Limit ({alarm:.0f} µg/m³)")


def _time_axis(ax) -> None:
    loc = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


# --------------------------------------------------------------------------- #
# 1. Live City 3-Panel Telemetry & Forecast Figure
# --------------------------------------------------------------------------- #
def plot_live_forecast(df: pd.DataFrame, now: pd.Timestamp, alarm: float,
                       windows: list[dict] | None = None) -> Figure:
    """
    3-panel live & forecast chart:
      Top    : PM2.5 trend + smoothed average + green safe outdoor windows
      Middle : Coarse dust particles (PM10 and surface dust)
      Bottom : Wind speed and air temperature (weather drivers of smog)
    """
    d = df.sort_values("timestamp")
    t = d["timestamp"]
    fig = Figure(figsize=(11, 8.6), dpi=110, constrained_layout=True)
    ax1, ax2, ax3 = fig.subplots(3, 1, sharex=True, height_ratios=[2.2, 1.3, 1.3])

    pm = d["pm2_5"].to_numpy(float)
    ax1.plot(t, pm, color=TEAL, lw=1.0, alpha=0.50, label="Hourly PM2.5 Reading")
    ax1.plot(t, an.moving_average(pm, 3), color=TEAL, lw=2.3, label="3-Hour Smoothed Trend")
    _limit_lines(ax1, alarm)
    for i, w in enumerate(windows or []):
        ax1.axvspan(
            w["start"], w["end"], color=GREEN, alpha=0.18,
            label="Best Time to Go Outside (Safe Window)" if i == 0 else None,
        )
    ax1.axvline(now, color=INK, lw=1.3, ls="-.", label="Current Time (Now)")
    ax1.set_ylim(bottom=0)
    _style(
        ax1,
        "1. Fine Smoke Particles (PM2.5) Over Time — Green Shaded Areas Show Safe Outdoor Hours",
        "PM2.5 (µg/m³)",
    )
    ax1.legend(fontsize=7.6, ncol=3, frameon=False, loc="upper left")

    ax2.plot(t, d["pm10"], color=BLUE, lw=1.7, label="PM10 (Coarse Road & Construction Dust)")
    ax2.plot(t, d["dust"], color=AMBER, lw=1.7, label="Airborne Surface Dust")
    ax2.axhline(
        an.NEQS_24H_PM10, color=RED, ls="--", lw=1.1,
        label=f"Pakistan PM10 Limit ({an.NEQS_24H_PM10:.0f} µg/m³)",
    )
    ax2.axvline(now, color=INK, lw=1.3, ls="-.")
    ax2.set_ylim(bottom=0)
    _style(ax2, "2. Coarse Dust Levels (PM10 & Windblown Dust)", "Concentration (µg/m³)")
    ax2.legend(fontsize=7.6, ncol=3, frameon=False, loc="upper left")

    ax3.plot(t, d["wind_speed"], color=PURPLE, lw=1.7, label="Wind Speed (km/h)")
    ax3.axhline(
        an.INVERSION_WIND_MAX_KMH, color=PURPLE, ls=":", lw=1.1,
        label="Calm-Air Trap Threshold (8 km/h)",
    )
    ax3.set_ylim(bottom=0)
    _style(
        ax3,
        "3. Weather Conditions: Wind Speed & Temperature (Low Wind + Cold Air Traps Smog)",
        "Wind Speed (km/h)",
    )
    ax3b = ax3.twinx()
    ax3b.plot(t, d["temperature"], color=RED, lw=1.7, label="Air Temperature (°C)")
    ax3b.set_ylabel("Temperature (°C)", fontsize=9, fontweight="semibold", color=INK)
    ax3b.tick_params(labelsize=8.2, colors=INK)
    ax3b.spines["top"].set_visible(False)
    ax3.axvline(now, color=INK, lw=1.3, ls="-.")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.6, ncol=3, frameon=False, loc="upper left")
    ax3.set_xlabel("Local Date & Time (Pakistan Standard Time)", fontsize=9, fontweight="semibold", color=INK)
    _time_axis(ax3)
    return fig


# --------------------------------------------------------------------------- #
# 2. Multi-City Live Comparison Horizontal Bar Chart
# --------------------------------------------------------------------------- #
def plot_leaderboard(rows: list[dict], alarm: float) -> Figure:
    """Horizontal bar chart comparing current PM2.5 across major Pakistani cities."""
    fig = Figure(figsize=(10, max(3.6, 0.42 * len(rows) + 1.2)), dpi=110, constrained_layout=True)
    ax = fig.subplots()
    if not rows:
        ax.text(0.5, 0.5, "Live city comparison unavailable offline.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    ordered = list(reversed(rows))
    cities = [r["City"] for r in ordered]
    vals = [r["PM2.5 (µg/m³)"] for r in ordered]
    colors = [GREEN if v <= an.GREEN_MAX else AMBER if v <= an.AMBER_MAX else RED for v in vals]

    bars = ax.barh(cities, vals, color=colors, alpha=0.88, height=0.62)
    _limit_lines(ax, alarm)
    for bar, v in zip(bars, vals):
        aqi, _, _ = an.pm25_to_aqi(v)
        ax.text(
            v + max(vals) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.0f} µg/m³ (AQI {aqi})",
            va="center",
            fontsize=8,
            color=INK,
            fontweight="semibold",
        )
    ax.set_xlim(0, max(vals) * 1.24 if vals else 100)
    _style(
        ax,
        "Live Air Quality Ranking Across Major Pakistani Cities (Top = Most Polluted)",
        "City",
        "Current PM2.5 Concentration (µg/m³)",
    )
    ax.legend(fontsize=7.6, frameon=False, loc="lower right")
    return fig


# --------------------------------------------------------------------------- #
# 3. Historical Multi-Station Comparison & Distribution
# --------------------------------------------------------------------------- #
def plot_station_overview(df: pd.DataFrame, alarm: float) -> Figure:
    """Multi-station PM2.5 time series (top) and spread comparison box-plots (bottom)."""
    fig = Figure(figsize=(11, 7.6), dpi=110, constrained_layout=True)
    ax1, ax2 = fig.subplots(2, 1, height_ratios=[1.7, 1.15])
    stations = sorted(df["station_id"].unique())
    data = []
    for i, stn in enumerate(stations):
        g = df[df["station_id"] == stn].sort_values("timestamp")
        c = STATION_COLORS[i % len(STATION_COLORS)]
        ax1.plot(
            g["timestamp"], an.moving_average(g["pm2_5"].to_numpy(float), 3),
            color=c, lw=1.6, label=stn,
        )
        data.append(g["pm2_5"].to_numpy(float))
    _limit_lines(ax1, alarm)
    ax1.set_ylim(bottom=0)
    _style(
        ax1,
        "Cleaned PM2.5 Trends by Monitoring Station (3-Hour Moving Average)",
        "PM2.5 (µg/m³)",
        "Date & Time",
    )
    ax1.legend(fontsize=7.5, ncol=4, frameon=False, loc="upper left")
    _time_axis(ax1)

    bp = ax2.boxplot(
        data, patch_artist=True, showfliers=False, widths=0.52,
        medianprops={"color": INK, "linewidth": 1.6},
    )
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor(STATION_COLORS[i % len(STATION_COLORS)])
        box.set_alpha(0.6)
    ax2.set_xticks(range(1, len(stations) + 1))
    ax2.set_xticklabels(stations, fontsize=8.2, rotation=12)
    _limit_lines(ax2, alarm)
    ax2.set_ylim(bottom=0)
    _style(
        ax2,
        "Pollution Range by Station (Middle Line = Median, Box = Typical 50% Range)",
        "PM2.5 (µg/m³)",
        "Monitoring Station",
    )
    ax2.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper left")
    return fig


# --------------------------------------------------------------------------- #
# 4. 24-Hour Daily Cycle Bar Chart
# --------------------------------------------------------------------------- #
def plot_hourly_profile(profile: np.ndarray, alarm: float, windows: list[dict],
                        fallback: dict | None = None) -> Figure:
    """Average PM2.5 for each hour of the day (00:00 to 23:00)."""
    fig = Figure(figsize=(11, 4.4), dpi=110, constrained_layout=True)
    ax = fig.subplots()
    hours = np.arange(24)
    vals = np.nan_to_num(profile, nan=0.0)
    colors = [GREEN if v <= an.GREEN_MAX else AMBER if v <= an.AMBER_MAX else RED for v in vals]
    ax.bar(hours, vals, color=colors, alpha=0.86, width=0.78)
    for w in windows:
        ax.axvspan(w["start_hour"] - 0.5, w["end_hour"] - 0.5, color=GREEN, alpha=0.18)
    if not windows and fallback:
        ax.axvspan(fallback["start_hour"] - 0.5, fallback["end_hour"] - 0.5, color=BLUE, alpha=0.15)
    _limit_lines(ax, alarm)
    ax.set_xticks(hours)
    ax.set_xticklabels([f"{h:02d}:00" for h in hours], fontsize=7.4, rotation=30)
    ax.set_xlim(-0.7, 23.7)
    _style(
        ax,
        "Which Hours of the Day Have the Cleanest Air? (24-Hour Average Pattern)",
        "Average PM2.5 (µg/m³)",
        "Hour of Day (24-Hour Clock)",
    )
    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Patch(color=GREEN, alpha=0.6),
        Patch(color=AMBER, alpha=0.7),
        Patch(color=RED, alpha=0.7),
        Patch(color=GREEN, alpha=0.18),
    ]
    labels += ["Safe Air", "Moderate Smog", "Hazardous Smog", "Best Outdoor Window"]
    ax.legend(handles, labels, fontsize=7.5, ncol=4, frameon=False, loc="upper left")
    return fig


# --------------------------------------------------------------------------- #
# 5. Weather Impact Scatter Plots (Wind & Temperature vs Smog)
# --------------------------------------------------------------------------- #
def plot_correlation(df: pd.DataFrame, corr: dict) -> Figure:
    """Scatter plots showing how wind speed and cool temperatures influence PM2.5."""
    fig = Figure(figsize=(11, 4.5), dpi=110, constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)
    d = df.dropna(subset=["pm2_5", "wind_speed", "temperature"])
    if d.empty:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "Wind and temperature data not available in this file.", ha="center", va="center")
            ax.set_axis_off()
        return fig

    flag = an.inversion_flag(d)
    pm = d["pm2_5"].to_numpy(float)
    specs = (
        (ax1, "wind_speed", "Wind Speed (km/h)", "corr_wind", "Does Wind Blow Smog Away? (PM2.5 vs Wind Speed)"),
        (ax2, "temperature", "Air Temperature (°C)", "corr_temp", "Does Cold Air Trap Smog? (PM2.5 vs Temperature)"),
    )
    for ax, col, xlabel, key, title in specs:
        x = d[col].to_numpy(float)
        ax.scatter(x[~flag], pm[~flag], s=18, color=TEAL, alpha=0.52, label="Normal Hours")
        if flag.any():
            ax.scatter(x[flag], pm[flag], s=24, color=RED, alpha=0.82, label="Cold & Calm Night Trap Hours")
        if np.std(x) > 0 and x.size > 2:
            m, b = np.polyfit(x, pm, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            r = corr.get(key, np.nan)
            ax.plot(
                xs, m * xs + b, color=INK, lw=1.9,
                label=f"Overall Trend (r = {r:.2f})" if np.isfinite(r) else "Overall Trend",
            )
        ax.axhline(an.NEQS_24H_PM25, color=AMBER, ls="--", lw=1.1, label="Pakistan NEQS (35 µg/m³)")
        ax.set_ylim(bottom=0)
        _style(ax, title, "PM2.5 (µg/m³)", xlabel)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    return fig


# --------------------------------------------------------------------------- #
# 6. Indoor Air-Purifier Clean-Up Curve
# --------------------------------------------------------------------------- #
def plot_purifier(res: an.PurifierResult) -> Figure:
    """Show how fast indoor PM2.5 drops once doors/windows close and purifier turns on."""
    fig = Figure(figsize=(8.2, 4.1), dpi=110, constrained_layout=True)
    ax = fig.subplots()
    t = np.linspace(0, 3, 200)
    ax.plot(
        t * 60, an.indoor_curve(res, t, True), color=TEAL, lw=2.5,
        label=f"With Recommended Purifier ({res.cadr_recommended:.0f} m³/h)",
    )
    ax.plot(
        t * 60, an.indoor_curve(res, t, False), color=AMBER, lw=2.0,
        label="Without Any Purifier (Doors Closed Only)",
    )
    ax.axhline(res.alarm_limit, color=RED, ls=":", lw=1.6, label=f"Your Safety Limit ({res.alarm_limit:.0f} µg/m³)")
    ax.axhline(an.WHO_24H_PM25, color=GREEN, ls="--", lw=1.1, label=f"WHO Safe Limit ({an.WHO_24H_PM25:.0f} µg/m³)")
    if res.minutes_to_clean is not None and 0 < res.minutes_to_clean <= 180:
        ax.axvline(res.minutes_to_clean, color=TEAL, ls="-.", lw=1.1)
        ax.annotate(
            f"Safe in {res.minutes_to_clean:.0f} min",
            (res.minutes_to_clean, res.alarm_limit),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color=TEAL,
        )
    ax.set_ylim(bottom=0)
    _style(
        ax,
        "How Fast Does the Air Purifier Clean Your Closed Room?",
        "Indoor PM2.5 (µg/m³)",
        "Time After Closing Room (Minutes)",
    )
    ax.legend(fontsize=7.6, frameon=False)
    return fig