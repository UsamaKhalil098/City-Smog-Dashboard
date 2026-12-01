"""
visualizer.py
=============
Publication-grade Matplotlib figures (object-oriented API, no pyplot state, so
they are safe to render repeatedly inside Streamlit).

Every chart carries axis labels, units, a legend and the WHO / Pakistan NEQS
threshold lines.
"""
from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import analytics as an

INK = "#10252d"
GRID = "#d9e2e5"
TEAL = "#0f766e"
GREEN = "#16a34a"
AMBER = "#d97706"
RED = "#dc2626"
BLUE = "#2563eb"
PURPLE = "#7c3aed"
STATION_COLORS = [TEAL, BLUE, AMBER, PURPLE, "#db2777", "#0891b2", "#65a30d", "#9333ea"]


def _style(ax, title: str, ylabel: str, xlabel: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9fb1b8")


def _limit_lines(ax, alarm: float | None = None, pm10: bool = False) -> None:
    who = an.WHO_24H_PM10 if pm10 else an.WHO_24H_PM25
    neqs = an.NEQS_24H_PM10 if pm10 else an.NEQS_24H_PM25
    ax.axhline(who, color=GREEN, ls="--", lw=1.2, label=f"WHO 24h ({who:.0f})")
    ax.axhline(neqs, color=AMBER, ls="--", lw=1.2, label=f"Pakistan NEQS ({neqs:.0f})")
    if alarm is not None and not pm10:
        ax.axhline(alarm, color=RED, ls=":", lw=1.6, label=f"Alarm limit ({alarm:.0f})")


def _time_axis(ax) -> None:
    loc = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


# --------------------------------------------------------------------------- #
def plot_live_forecast(df: pd.DataFrame, now: pd.Timestamp, alarm: float,
                       windows: list[dict] | None = None) -> Figure:
    """3-panel live view: PM2.5 (+MA, limits, safe windows), PM10 & dust, wind & temperature."""
    d = df.sort_values("timestamp")
    t = d["timestamp"]
    fig = Figure(figsize=(11, 8.2), dpi=110, constrained_layout=True)
    ax1, ax2, ax3 = fig.subplots(3, 1, sharex=True, height_ratios=[2.2, 1.3, 1.3])

    pm = d["pm2_5"].to_numpy(float)
    ax1.plot(t, pm, color=TEAL, lw=1.0, alpha=0.55, label="PM2.5 (hourly)")
    ax1.plot(t, an.moving_average(pm, 3), color=TEAL, lw=2.2, label="3-h moving average")
    _limit_lines(ax1, alarm)
    for i, w in enumerate(windows or []):
        ax1.axvspan(w["start"], w["end"], color=GREEN, alpha=0.18,
                    label="Safe outdoor window" if i == 0 else None)
    ax1.axvline(now, color=INK, lw=1.2, ls="-.", label="Now")
    ax1.set_ylim(bottom=0)
    _style(ax1, "PM2.5 - hourly with safe outdoor windows", "PM2.5 (µg/m³)")
    ax1.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper left")

    ax2.plot(t, d["pm10"], color=BLUE, lw=1.6, label="PM10")
    ax2.plot(t, d["dust"], color=AMBER, lw=1.6, label="Dust")
    ax2.axhline(an.NEQS_24H_PM10, color=RED, ls="--", lw=1.0, label=f"PM10 NEQS ({an.NEQS_24H_PM10:.0f})")
    ax2.axvline(now, color=INK, lw=1.2, ls="-.")
    ax2.set_ylim(bottom=0)
    _style(ax2, "PM10 and dust", "Concentration (µg/m³)")
    ax2.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper left")

    ax3.plot(t, d["wind_speed"], color=PURPLE, lw=1.6, label="Wind speed")
    ax3.axhline(an.INVERSION_WIND_MAX_KMH, color=PURPLE, ls=":", lw=1.0, label="Calm-air threshold")
    ax3.set_ylim(bottom=0)
    _style(ax3, "Wind speed and temperature", "Wind (km/h)")
    ax3b = ax3.twinx()
    ax3b.plot(t, d["temperature"], color=RED, lw=1.6, label="Temperature")
    ax3b.set_ylabel("Temperature (°C)", fontsize=9, color=INK)
    ax3b.tick_params(labelsize=8, colors=INK)
    ax3b.spines["top"].set_visible(False)
    ax3.axvline(now, color=INK, lw=1.2, ls="-.")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.5, ncol=3, frameon=False, loc="upper left")
    ax3.set_xlabel("Local time (Asia/Karachi)", fontsize=9, color=INK)
    _time_axis(ax3)
    return fig


def plot_station_overview(df: pd.DataFrame, alarm: float) -> Figure:
    """Multi-station PM2.5 time series (top) and distribution box-plots (bottom)."""
    fig = Figure(figsize=(11, 7.4), dpi=110, constrained_layout=True)
    ax1, ax2 = fig.subplots(2, 1, height_ratios=[1.7, 1.1])
    stations = sorted(df["station_id"].unique())
    data = []
    for i, stn in enumerate(stations):
        g = df[df["station_id"] == stn].sort_values("timestamp")
        c = STATION_COLORS[i % len(STATION_COLORS)]
        ax1.plot(g["timestamp"], an.moving_average(g["pm2_5"].to_numpy(float), 3),
                 color=c, lw=1.5, label=stn)
        data.append(g["pm2_5"].to_numpy(float))
    _limit_lines(ax1, alarm)
    ax1.set_ylim(bottom=0)
    _style(ax1, "Cleaned PM2.5 by station (3-h moving average)", "PM2.5 (µg/m³)", "Date / time")
    ax1.legend(fontsize=7, ncol=4, frameon=False, loc="upper left")
    _time_axis(ax1)

    bp = ax2.boxplot(data, patch_artist=True, showfliers=False, widths=0.55,
                     medianprops={"color": INK, "linewidth": 1.5})
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor(STATION_COLORS[i % len(STATION_COLORS)])
        box.set_alpha(0.55)
    ax2.set_xticks(range(1, len(stations) + 1))
    ax2.set_xticklabels(stations, fontsize=8, rotation=15)
    _limit_lines(ax2, alarm)
    ax2.set_ylim(bottom=0)
    _style(ax2, "PM2.5 distribution per station", "PM2.5 (µg/m³)", "Station")
    ax2.legend(fontsize=7, ncol=3, frameon=False, loc="upper left")
    return fig


def plot_hourly_profile(profile: np.ndarray, alarm: float, windows: list[dict],
                        fallback: dict | None = None) -> Figure:
    """Mean PM2.5 by hour of day, bars coloured by band, safe windows shaded."""
    fig = Figure(figsize=(11, 4.2), dpi=110, constrained_layout=True)
    ax = fig.subplots()
    hours = np.arange(24)
    vals = np.nan_to_num(profile, nan=0.0)
    colors = [GREEN if v <= an.GREEN_MAX else AMBER if v <= an.AMBER_MAX else RED for v in vals]
    ax.bar(hours, vals, color=colors, alpha=0.85, width=0.8)
    for w in windows:
        ax.axvspan(w["start_hour"] - 0.5, w["end_hour"] - 0.5, color=GREEN, alpha=0.18)
    if not windows and fallback:
        ax.axvspan(fallback["start_hour"] - 0.5, fallback["end_hour"] - 0.5, color=BLUE, alpha=0.15)
    _limit_lines(ax, alarm)
    ax.set_xticks(hours)
    ax.set_xticklabels([f"{h:02d}" for h in hours], fontsize=7.5)
    ax.set_xlim(-0.7, 23.7)
    _style(ax, "Average PM2.5 by hour of day - find the cleanest outdoor hours",
           "Mean PM2.5 (µg/m³)", "Hour of day (local)")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(color=GREEN, alpha=0.5), Patch(color=AMBER, alpha=0.7), Patch(color=RED, alpha=0.7),
                Patch(color=GREEN, alpha=0.18)]
    labels += ["Safe band", "Moderate band", "Hazardous band", "Safe outdoor window"]
    ax.legend(handles, labels, fontsize=7.5, ncol=4, frameon=False, loc="upper left")
    return fig


def plot_correlation(df: pd.DataFrame, corr: dict) -> Figure:
    """PM2.5 vs wind speed and vs temperature, inversion-like hours highlighted."""
    fig = Figure(figsize=(11, 4.4), dpi=110, constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)
    d = df.dropna(subset=["pm2_5", "wind_speed", "temperature"])
    if d.empty:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "No wind/temperature data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        return fig
    flag = an.inversion_flag(d)
    pm = d["pm2_5"].to_numpy(float)
    for ax, col, xlabel, key in ((ax1, "wind_speed", "Wind speed (km/h)", "corr_wind"),
                                 (ax2, "temperature", "Temperature (°C)", "corr_temp")):
        x = d[col].to_numpy(float)
        ax.scatter(x[~flag], pm[~flag], s=16, color=TEAL, alpha=0.5, label="Other hours")
        if flag.any():
            ax.scatter(x[flag], pm[flag], s=22, color=RED, alpha=0.8, label="Inversion-like hours")
        if np.std(x) > 0 and x.size > 2:
            m, b = np.polyfit(x, pm, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            r = corr.get(key, np.nan)
            ax.plot(xs, m * xs + b, color=INK, lw=1.8,
                    label=f"Trend (r = {r:.2f})" if np.isfinite(r) else "Trend")
        ax.axhline(an.NEQS_24H_PM25, color=AMBER, ls="--", lw=1.1, label="NEQS (35)")
        ax.set_ylim(bottom=0)
        _style(ax, f"PM2.5 vs {xlabel.split(' (')[0].lower()}", "PM2.5 (µg/m³)", xlabel)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    return fig


def plot_purifier(res: an.PurifierResult) -> Figure:
    """Indoor PM2.5 decay with and without the recommended purifier."""
    fig = Figure(figsize=(8, 4), dpi=110, constrained_layout=True)
    ax = fig.subplots()
    t = np.linspace(0, 3, 200)
    ax.plot(t * 60, an.indoor_curve(res, t, True), color=TEAL, lw=2.4,
            label=f"With purifier ({res.cadr_recommended:.0f} m³/h)")
    ax.plot(t * 60, an.indoor_curve(res, t, False), color=AMBER, lw=2.0, label="No purifier")
    ax.axhline(res.alarm_limit, color=RED, ls=":", lw=1.6, label=f"Alarm limit ({res.alarm_limit:.0f})")
    ax.axhline(an.WHO_24H_PM25, color=GREEN, ls="--", lw=1.1, label=f"WHO 24h ({an.WHO_24H_PM25:.0f})")
    if res.minutes_to_clean is not None and 0 < res.minutes_to_clean <= 180:
        ax.axvline(res.minutes_to_clean, color=TEAL, ls="-.", lw=1.0)
        ax.annotate(f"{res.minutes_to_clean:.0f} min", (res.minutes_to_clean, res.alarm_limit),
                    xytext=(6, 10), textcoords="offset points", fontsize=8, color=TEAL)
    ax.set_ylim(bottom=0)
    _style(ax, "Indoor PM2.5 after closing the room", "Indoor PM2.5 (µg/m³)", "Minutes")
    ax.legend(fontsize=7.5, frameon=False)
    return fig
