#!/usr/bin/env python3
"""SOFAR Spotter Buoy Evaluation App: multi-region & multi-model comparison, customization, and reproducible script export."""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xarray as xr
import yaml
from dash import Dash, Input, Output, State, ctx, dcc, html
from matplotlib.path import Path

DEFAULT_INIT_GLOB = "gfs.*/*/products/wave/gridded/global.0p25/gfs.t*z.global.0p25.f000.grib2"

# Maps YAML variable key -> (GRIB2 candidates, label, units, obs_col, model_col, is_direction)
GRIB_CANDIDATES = {
    "hs":    (["swh", "htsgw"], "Significant Wave Height (Hs)", "m", "obs_hs", "model_hs", False),
    "wnd":   (["ws", "wind", "si10"], "10m Wind Speed (U10)", "m/s", "obs_wnd", "model_wnd", False),
    "wdir":  (["wdir"], "Wind Direction", "deg", "obs_wdir", "model_wdir", True),
    "mwp":   (["mp1", "mwp", "mp2", "perpw"], "Mean Wave Period", "s", "obs_mwp", "model_mwp", False),
    "pwp":   (["perpw"], "Peak Wave Period", "s", "obs_pwp", "model_pwp", False),
    "mwdir": (["dirpw", "wvdir"], "Dominant Wave Direction", "deg", "obs_mwdir", "model_mwdir", True),
}

TRACE_PALETTE = [
    "#111827", "#1d4ed8", "#dc2626", "#059669", "#7c3aed",
    "#d97706", "#0891b2", "#be123c", "#4f46e5", "#0f766e",
]

PLOT_TYPE_OPTIONS = [
    {"label": "Time Series", "value": "time_series"},
    {"label": "Scatter Plot", "value": "scatter"},
    {"label": "Error Distribution (Histogram)", "value": "hist"},
]

METRIC_OPTIONS = [
    {"label": "Mean Error and Root Mean Square Error", "value": "me_rmse"},
    {"label": "Mean Error (Bias)", "value": "mean"},
    {"label": "Root Mean Square Error (RMSE)", "value": "rmse"},
    {"label": "Mean Square Error (MSE)", "value": "mse"},
    {"label": "Correlation (R)", "value": "corr"},
    {"label": "Error Std Dev", "value": "error_std"},
    {"label": "Scatter Index (SI)", "value": "scatter_index"},
    {"label": "Observation Count", "value": "count"},
]

DATE_RANGE_OPTIONS = [
    {"label": "All Available", "value": "all"},
    {"label": "Last 7 Days", "value": "7"},
    {"label": "Last 30 Days", "value": "30"},
    {"label": "Last 90 Days", "value": "90"},
]

VALID_HOUR_OPTIONS = [
    {"label": "All", "value": "all"},
    {"label": "00Z", "value": "0"},
    {"label": "06Z", "value": "6"},
    {"label": "12Z", "value": "12"},
    {"label": "18Z", "value": "18"},
]

PRESET_REGIONS = {
    "global": ("Global", None),
    "nh":     ("Northern Hemisphere (20°N–80°N)", (20, 80, -180, 180)),
    "sh":     ("Southern Hemisphere (80°S–20°S)", (-80, -20, -180, 180)),
    "trop":   ("Tropics (20°S–20°N)", (-20, 20, -180, 180)),
    "natl":   ("North Atlantic (20°N–65°N, 80°W–0°)", (20, 65, -80, 0)),
    "npac":   ("North Pacific (20°N–65°N, 120°E–110°W)", (20, 65, 120, -110)),
    "lasso":  ("Custom Lasso / Box Selection", None),
    "buoy":   ("Single Selected Buoy", None),
}

REGION_OPTIONS = [{"label": label, "value": key} for key, (label, _) in PRESET_REGIONS.items()]


def parse_model_entry(entry: str | dict) -> dict:
    if isinstance(entry, str):
        return {
            "matchup_path": entry,
            "model_base_dir": None,
            "model_init_glob": DEFAULT_INIT_GLOB,
            "model_grid_path": None,
        }
    return {
        "matchup_path": entry.get("matchup_path"),
        "model_base_dir": entry.get("model_base_dir"),
        "model_init_glob": entry.get("model_init_glob", DEFAULT_INIT_GLOB),
        "model_grid_path": entry.get("model_grid_path"),
    }


def _extract_init_dt(path: str) -> pd.Timestamp | None:
    m = re.search(r"gfs\.(\d{8})[/\\](\d{2})[/\\]", path)
    if m:
        return pd.to_datetime(f"{m.group(1)}{m.group(2)}", format="%Y%m%d%H")
    return None


def discover_cycles_for_model(
    model_entry: dict,
    config_dir: str,
    init_start: str | None = None,
    init_end: str | None = None,
) -> dict[str, str]:
    cycles: dict[str, str] = {}
    base_dir = model_entry.get("model_base_dir")
    if not base_dir:
        return cycles

    resolved_base = os.path.expanduser(os.path.expandvars(base_dir))
    if not os.path.isabs(resolved_base):
        resolved_base = os.path.abspath(os.path.join(config_dir, resolved_base))

    if init_start and init_end:
        t_start = pd.to_datetime(init_start)
        t_end = pd.to_datetime(init_end)
        if t_end.hour == 0 and t_end.minute == 0 and len(str(init_end).strip()) <= 10:
            t_end = t_end + pd.Timedelta(hours=18)

        for dt in pd.date_range(start=t_start, end=t_end, freq="6h"):
            date_str = dt.strftime("%Y%m%d")
            hr_str = dt.strftime("%H")
            candidate = os.path.join(
                resolved_base,
                f"gfs.{date_str}",
                hr_str,
                "products",
                "wave",
                "gridded",
                "global.0p25",
                f"gfs.t{hr_str}z.global.0p25.f000.grib2",
            )
            if os.path.exists(candidate):
                cycles[dt.strftime("%Y-%m-%d %H:%MZ")] = candidate
        return cycles

    rel_glob = model_entry.get("model_init_glob", DEFAULT_INIT_GLOB)
    for path in sorted(glob.glob(os.path.join(resolved_base, rel_glob))):
        dt = _extract_init_dt(path)
        if dt is None:
            continue
        cycles[dt.strftime("%Y-%m-%d %H:%MZ")] = path

    return cycles


def find_forecast_files_for_cycle(
    f000_path: str,
    step_hours: int = 6,
    max_forecast_hours: int = 48,
) -> list[tuple[pd.Timestamp, int, str]]:
    init_dt = _extract_init_dt(f000_path)
    f_pattern = re.sub(r"\.f\d{3}\.", ".f*.", f000_path)
    candidates = sorted(glob.glob(f_pattern)) or [f000_path]

    results = []
    for path in candidates:
        m = re.search(r"\.f(\d{3})\.", path)
        fhr = int(m.group(1)) if m else 0
        if fhr > max_forecast_hours:
            continue
        if step_hours > 0 and fhr % step_hours != 0:
            continue
        valid_dt = (init_dt + pd.Timedelta(hours=fhr)) if init_dt is not None else pd.Timestamp.now()
        results.append((valid_dt, fhr, path))

    results.sort(key=lambda x: x[1])
    return results


def load_buoy_frames(
    matchup_path: str,
    config_dir: str,
    var_keys: list[str],
    freq: str = "6h",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    resolved = os.path.expanduser(os.path.expandvars(matchup_path))
    if not os.path.isabs(resolved):
        resolved = os.path.abspath(os.path.join(config_dir, resolved))

    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Matchup file not found: {resolved}")

    ds = xr.open_zarr(resolved) if resolved.endswith(".zarr") else xr.open_dataset(resolved)

    id_col = next((c for c in ["buoy_id", "platform_id", "lstn"] if c in ds), None)
    obs_type_col = next((c for c in ["obs_type", "platform_type", "buoy_type"] if c in ds), None)
    fhr_col = "fcst_hr" if "fcst_hr" in ds else None

    data_cols = []
    for v in var_keys:
        meta = GRIB_CANDIDATES.get(v, ([v], v.upper(), "", f"obs_{v}", f"model_{v}", False))
        data_cols.extend([meta[3], meta[4]])
    data_cols_present = [c for c in dict.fromkeys(data_cols) if c in ds]

    keep = [c for c in ["latitude", "longitude", "time", id_col, obs_type_col, fhr_col] if c is not None and c in ds]
    keep.extend(data_cols_present)

    df = ds[keep].compute().to_dataframe().reset_index()

    if id_col is not None:
        df["buoy_id"] = df[id_col].apply(
            lambda x: x.decode("utf-8", errors="ignore").strip()
            if isinstance(x, (bytes, bytearray)) else str(x).strip()
        )
    else:
        df["buoy_id"] = "SOFAR"

    if obs_type_col is not None:
        df["obs_type"] = df[obs_type_col].apply(
            lambda x: x.decode("utf-8", errors="ignore").strip()
            if isinstance(x, (bytes, bytearray)) else str(x).strip()
        )
    else:
        df["obs_type"] = "SOFAR Spotter"

    if np.issubdtype(df["time"].dtype, np.number):
        df["time"] = pd.to_datetime(df["time"], unit="s")
    else:
        df["time"] = pd.to_datetime(df["time"])

    df = df.dropna(subset=["latitude", "longitude", "time"])
    df["longitude"] = ((df["longitude"].astype(float) + 180.0) % 360.0) - 180.0
    df["frame_time"] = df["time"].dt.floor(freq)
    df["valid_hour"] = df["frame_time"].dt.hour

    if fhr_col is not None:
        df["fcst_hr_bin"] = (np.round(df[fhr_col].astype(float) / 6.0) * 6).astype("Int64")
    else:
        df["fcst_hr_bin"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    agg_cols = ["frame_time", "buoy_id", "latitude", "longitude", "obs_type", "valid_hour", "fcst_hr_bin"] + data_cols_present
    df_binned = (
        df.sort_values("time")
        .groupby(["frame_time", "buoy_id"], as_index=False)
        .last()[agg_cols]
        .sort_values(["frame_time", "buoy_id"])
    )
    df_binned["time_label"] = df_binned["frame_time"].dt.strftime("%Y-%m-%d %H:%MZ")
    return df_binned, df


def apply_selection_spec(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Applies any selection spec: preset region, lasso polygon, bounding box, or single buoy."""
    stype = spec.get("type", "preset")
    if stype == "preset":
        key = spec.get("key", "global")
        if key not in PRESET_REGIONS:
            return df
        _, bounds = PRESET_REGIONS[key]
        if bounds is None:
            return df
        lat_min, lat_max, lon_min, lon_max = bounds
        lon_mask = (
            (df["longitude"] >= lon_min) & (df["longitude"] <= lon_max)
            if lon_min <= lon_max
            else (df["longitude"] >= lon_min) | (df["longitude"] <= lon_max)
        )
        return df[(df["latitude"] >= lat_min) & (df["latitude"] <= lat_max) & lon_mask]
    if stype == "buoy":
        return df[df["buoy_id"] == str(spec.get("buoy_id"))]
    if stype == "lasso":
        poly = Path(list(zip(spec["lon"], spec["lat"])))
        mask = poly.contains_points(np.column_stack([df["longitude"], df["latitude"]]))
        return df[mask]
    if stype == "box":
        lon_min, lon_max = min(spec["lon"]), max(spec["lon"])
        lat_min, lat_max = min(spec["lat"]), max(spec["lat"])
        mask = (
            (df["longitude"] >= lon_min) & (df["longitude"] <= lon_max)
            & (df["latitude"] >= lat_min) & (df["latitude"] <= lat_max)
        )
        return df[mask]
    return df


def _compute_buoy_bias_and_customdata(
    sub: pd.DataFrame, obs_col: str, model_col: str, is_dir: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    n = len(sub)
    obs = sub[obs_col].to_numpy(dtype=float) if obs_col in sub.columns else np.full(n, np.nan)
    mod = sub[model_col].to_numpy(dtype=float) if model_col in sub.columns else np.full(n, np.nan)
    bias = mod - obs
    if is_dir:
        bias = ((bias + 180.0) % 360.0) - 180.0
    obs_str = np.array([f"{v:.2f}" if np.isfinite(v) else "N/A" for v in obs], dtype=object)
    mod_str = np.array([f"{v:.2f}" if np.isfinite(v) else "N/A" for v in mod], dtype=object)
    bias_str = np.array([f"{v:+.2f}" if np.isfinite(v) else "N/A" for v in bias], dtype=object)
    return bias, np.column_stack([sub["buoy_id"].to_numpy(), obs_str, mod_str, bias_str])


def _compute_stat_value(obs: np.ndarray, mod: np.ndarray, is_dir: bool, stat_key: str) -> float:
    valid = np.isfinite(obs) & np.isfinite(mod)
    obs, mod = obs[valid], mod[valid]
    n = obs.size
    if n == 0:
        return 0.0 if stat_key == "count" else np.nan
    if stat_key == "count":
        return float(n)
    err = mod - obs
    if is_dir:
        err = ((err + 180.0) % 360.0) - 180.0
    if stat_key in ("mean", "bias"):
        return float(np.mean(err))
    mse = float(np.mean(err ** 2))
    if stat_key == "mse":
        return mse
    rmse = float(np.sqrt(mse))
    if stat_key == "rmse":
        return rmse
    if stat_key == "error_std":
        return float(np.std(err, ddof=1)) if n > 1 else np.nan
    if stat_key == "scatter_index":
        obs_mean = float(np.mean(obs))
        return (rmse / obs_mean) if obs_mean != 0 else np.nan
    if stat_key == "corr":
        return float(np.corrcoef(obs, mod)[0, 1]) if (n > 1 and np.std(obs) > 0 and np.std(mod) > 0) else np.nan
    return np.nan


def compute_region_stats(
    df: pd.DataFrame, obs_col: str, model_col: str, is_dir: bool, requested_stats: list[str]
) -> dict[str, str]:
    if obs_col not in df.columns or model_col not in df.columns or df.empty:
        return {s: "N/A" for s in requested_stats}
    obs = df[obs_col].to_numpy(dtype=float)
    mod = df[model_col].to_numpy(dtype=float)
    out = {}
    for s in requested_stats:
        val = _compute_stat_value(obs, mod, is_dir, s)
        if not np.isfinite(val):
            out[s] = "N/A"
        elif s == "count":
            out[s] = f"{int(val):,}"
        elif s in ("mean", "bias"):
            out[s] = f"{val:+.3f}"
        else:
            out[s] = f"{val:.3f}"
    return out


def build_verification_figure(
    series_entries: list[tuple[str, pd.DataFrame]],
    obs_col: str,
    model_col: str,
    var_label: str,
    units: str,
    is_dir: bool,
    plot_type: str,
    metric_key: str,
    obs_type_label: str,
    valid_hr_label: str,
    fcst_hr_label: str,
    custom_title: str = "",
    custom_subtitle: str = "",
    custom_xlabel: str = "",
    custom_ylabel: str = "",
    line_width: float = 1.8,
    marker_size: int = 6,
    show_grid: bool = True,
    y_min: float | None = None,
    y_max: float | None = None,
) -> go.Figure:
    """Builds a customizable multi-model / multi-region comparison figure."""
    fig = go.Figure()

    non_empty = [(lbl, d) for lbl, d in series_entries if not d.empty and obs_col in d.columns and model_col in d.columns]
    if not non_empty:
        fig.update_layout(
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(color="#111827"),
            annotations=[dict(
                text="No valid matchups for the selected models / regions / filters.",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                font=dict(color="#4b5563", size=14),
            )],
            margin=dict(l=60, r=30, t=60, b=60),
        )
        return fig

    all_t_min = min(d["frame_time"].min() for _, d in non_empty).strftime("%d %b %Y %HZ")
    all_t_max = max(d["frame_time"].max() for _, d in non_empty).strftime("%d %b %Y %HZ")
    metric_label = dict((o["value"], o["label"]) for o in METRIC_OPTIONS).get(metric_key, metric_key.upper())

    main_title = custom_title.strip() if custom_title and custom_title.strip() else f"{metric_label} — Multi-Region / Model Comparison"
    sub_title = (
        custom_subtitle.strip()
        if custom_subtitle and custom_subtitle.strip()
        else f"{var_label} | Obs: {obs_type_label} | valid {all_t_min} - {all_t_max} | Valid Hr: {valid_hr_label} | Fcst Hr: {fcst_hr_label}"
    )
    title_text = f"<b>{main_title}</b><br><span style='font-size:12px'>{sub_title}</span>"

    if plot_type == "scatter":
        all_lo, all_hi = np.inf, -np.inf
        for i, (label, df) in enumerate(non_empty):
            color = TRACE_PALETTE[i % len(TRACE_PALETTE)]
            obs = df[obs_col].to_numpy(dtype=float)
            mod = df[model_col].to_numpy(dtype=float)
            valid = np.isfinite(obs) & np.isfinite(mod)
            obs, mod = obs[valid], mod[valid]
            if obs.size:
                all_lo = min(all_lo, float(np.min(obs)), float(np.min(mod)))
                all_hi = max(all_hi, float(np.max(obs)), float(np.max(mod)))
            fig.add_trace(go.Scatter(
                x=obs, y=mod, mode="markers", name=label,
                marker=dict(size=marker_size, color=color, opacity=0.45),
            ))
        if np.isfinite(all_lo) and np.isfinite(all_hi):
            fig.add_trace(go.Scatter(
                x=[all_lo, all_hi], y=[all_lo, all_hi], mode="lines", name="1:1 Line",
                line=dict(color="#111827", width=1.5, dash="dash"),
            ))
        default_xlab = f"Observed {var_label} ({units})"
        default_ylab = f"Model {var_label} ({units})"

    elif plot_type == "hist":
        for i, (label, df) in enumerate(non_empty):
            color = TRACE_PALETTE[i % len(TRACE_PALETTE)]
            obs = df[obs_col].to_numpy(dtype=float)
            mod = df[model_col].to_numpy(dtype=float)
            valid = np.isfinite(obs) & np.isfinite(mod)
            err = mod[valid] - obs[valid]
            if is_dir:
                err = ((err + 180.0) % 360.0) - 180.0
            fig.add_trace(go.Histogram(
                x=err, nbinsx=40, name=label,
                opacity=0.55 if len(non_empty) > 1 else 0.9,
                marker=dict(color=color, line=dict(color="#0f172a", width=0.4)),
            ))
        fig.add_vline(x=0, line_dash="dash", line_color="#111827", line_width=1.5)
        if len(non_empty) > 1:
            fig.update_layout(barmode="overlay")
        default_xlab = f"Error (Model - Obs) ({units})"
        default_ylab = "Count"

    else:
        for i, (label, df) in enumerate(non_empty):
            color = TRACE_PALETTE[i % len(TRACE_PALETTE)]
            times, me_vals, rmse_vals, single_vals = [], [], [], []
            for t, grp in df.groupby("frame_time", sort=True):
                obs = grp[obs_col].to_numpy(dtype=float)
                mod = grp[model_col].to_numpy(dtype=float)
                times.append(t)
                if metric_key == "me_rmse":
                    me_vals.append(_compute_stat_value(obs, mod, is_dir, "mean"))
                    rmse_vals.append(_compute_stat_value(obs, mod, is_dir, "rmse"))
                else:
                    single_vals.append(_compute_stat_value(obs, mod, is_dir, metric_key))

            if metric_key == "me_rmse":
                fig.add_trace(go.Scatter(
                    x=times, y=me_vals, mode="lines+markers",
                    name=f"ME — {label}",
                    line=dict(color=color, width=line_width),
                    marker=dict(size=marker_size, color=color),
                ))
                fig.add_trace(go.Scatter(
                    x=times, y=rmse_vals, mode="lines+markers",
                    name=f"RMSE — {label}",
                    line=dict(color=color, width=line_width, dash="dashdot"),
                    marker=dict(size=marker_size, color=color),
                ))
            else:
                fig.add_trace(go.Scatter(
                    x=times, y=single_vals, mode="lines+markers",
                    name=f"{metric_key.upper()} — {label}",
                    line=dict(color=color, width=line_width),
                    marker=dict(size=marker_size, color=color),
                ))

        if metric_key in ("me_rmse", "mean", "bias", "corr"):
            fig.add_hline(y=0, line_dash="dash", line_color="#4b5563", line_width=1)

        default_xlab = "Valid Date"
        if metric_key == "me_rmse":
            default_ylab = f"{var_label} ({units})"
        else:
            y_unit = "" if metric_key in ("corr", "count", "scatter_index") else f" ({units})"
            default_ylab = f"{metric_label}{y_unit}"
        fig.update_xaxes(tickformat="%HZ %m/%d")

    fig.update_xaxes(
        title_text=custom_xlabel.strip() if custom_xlabel and custom_xlabel.strip() else default_xlab,
        showgrid=show_grid, gridcolor="#e5e7eb",
        minor=dict(showgrid=show_grid, gridcolor="#f3f4f6"),
        linecolor="#6b7280", mirror=True,
    )
    yaxis_kwargs = dict(
        title_text=custom_ylabel.strip() if custom_ylabel and custom_ylabel.strip() else default_ylab,
        showgrid=show_grid, gridcolor="#e5e7eb",
        minor=dict(showgrid=show_grid, gridcolor="#f3f4f6"),
        linecolor="#6b7280", mirror=True,
    )
    if y_min is not None or y_max is not None:
        yaxis_kwargs["range"] = [y_min, y_max]
    fig.update_yaxes(**yaxis_kwargs)

    fig.update_layout(
        title=dict(text=title_text, x=0.5, xanchor="center", y=0.95, font=dict(size=14, color="#111827")),
        autosize=True,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#111827", size=11),
        margin=dict(l=70, r=30, t=92, b=76),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.22,
            xanchor="center", x=0.5,
            bordercolor="#cbd5e1", borderwidth=1,
            bgcolor="#f8fafc",
        ),
        hovermode="x unified",
    )
    return fig


def generate_reproducible_script(
    experiment_spec: dict,
) -> str:
    """Generates a standalone Python script that reproduces the exact data filtering, metrics, and plot outside Dash."""
    spec_json = json.dumps(experiment_spec, indent=2)
    return f'''#!/usr/bin/env python3
"""
Auto-generated reproducible SOFAR Spotter Buoy Evaluation script.
Generated by: SOFAR Spotter Buoy Evaluation App

Usage:
    python recreate_sofar_plot.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path

EXPERIMENT_SPEC = json.loads(r"""{spec_json}""")

PRESET_BOUNDS = {{
    "global": None,
    "nh": (20, 80, -180, 180),
    "sh": (-80, -20, -180, 180),
    "trop": (-20, 20, -180, 180),
    "natl": (20, 65, -80, 0),
    "npac": (20, 65, 120, -110),
}}

PALETTE = ["#111827", "#1d4ed8", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2", "#be123c"]


def load_matchup(path: str, obs_col: str, model_col: str, freq: str) -> pd.DataFrame:
    resolved = os.path.expanduser(os.path.expandvars(path))
    ds = xr.open_zarr(resolved) if resolved.endswith(".zarr") else xr.open_dataset(resolved)
    id_col = next((c for c in ["buoy_id", "platform_id", "lstn"] if c in ds), None)
    obs_type_col = next((c for c in ["obs_type", "platform_type", "buoy_type"] if c in ds), None)
    fhr_col = "fcst_hr" if "fcst_hr" in ds else None
    keep = [c for c in ["latitude", "longitude", "time", id_col, obs_type_col, fhr_col, obs_col, model_col] if c and c in ds]
    df = ds[keep].compute().to_dataframe().reset_index()

    df["buoy_id"] = df[id_col].apply(lambda x: x.decode("utf-8", "ignore").strip() if isinstance(x, (bytes, bytearray)) else str(x).strip()) if id_col else "SOFAR"
    df["obs_type"] = df[obs_type_col].apply(lambda x: x.decode("utf-8", "ignore").strip() if isinstance(x, (bytes, bytearray)) else str(x).strip()) if obs_type_col else "SOFAR Spotter"
    df["time"] = pd.to_datetime(df["time"], unit="s") if np.issubdtype(df["time"].dtype, np.number) else pd.to_datetime(df["time"])
    df = df.dropna(subset=["latitude", "longitude", "time"])
    df["longitude"] = ((df["longitude"].astype(float) + 180.0) % 360.0) - 180.0
    df["frame_time"] = df["time"].dt.floor(freq)
    df["valid_hour"] = df["frame_time"].dt.hour
    df["fcst_hr_bin"] = (np.round(df[fhr_col].astype(float) / 6.0) * 6).astype("Int64") if fhr_col else pd.Series([pd.NA] * len(df), dtype="Int64")
    return df


def apply_selection(df: pd.DataFrame, sel: dict) -> pd.DataFrame:
    stype = sel.get("type", "preset")
    if stype == "preset":
        bounds = PRESET_BOUNDS.get(sel.get("key", "global"))
        if bounds is None:
            return df
        lat_min, lat_max, lon_min, lon_max = bounds
        lon_mask = (df["longitude"] >= lon_min) & (df["longitude"] <= lon_max) if lon_min <= lon_max else (df["longitude"] >= lon_min) | (df["longitude"] <= lon_max)
        return df[(df["latitude"] >= lat_min) & (df["latitude"] <= lat_max) & lon_mask]
    if stype == "buoy":
        return df[df["buoy_id"] == str(sel["buoy_id"])]
    if stype == "lasso":
        poly = Path(list(zip(sel["lon"], sel["lat"])))
        return df[poly.contains_points(np.column_stack([df["longitude"], df["latitude"]]))]
    if stype == "box":
        return df[
            (df["longitude"] >= min(sel["lon"])) & (df["longitude"] <= max(sel["lon"]))
            & (df["latitude"] >= min(sel["lat"])) & (df["latitude"] <= max(sel["lat"]))
        ]
    return df


def compute_stat(obs: np.ndarray, mod: np.ndarray, is_dir: bool, stat_key: str) -> float:
    valid = np.isfinite(obs) & np.isfinite(mod)
    obs, mod = obs[valid], mod[valid]
    n = obs.size
    if n == 0:
        return 0.0 if stat_key == "count" else np.nan
    if stat_key == "count":
        return float(n)
    err = mod - obs
    if is_dir:
        err = ((err + 180.0) % 360.0) - 180.0
    if stat_key in ("mean", "bias"):
        return float(np.mean(err))
    mse = float(np.mean(err ** 2))
    if stat_key == "mse":
        return mse
    rmse = float(np.sqrt(mse))
    if stat_key == "rmse":
        return rmse
    if stat_key == "error_std":
        return float(np.std(err, ddof=1)) if n > 1 else np.nan
    if stat_key == "scatter_index":
        return (rmse / float(np.mean(obs))) if np.mean(obs) != 0 else np.nan
    if stat_key == "corr":
        return float(np.corrcoef(obs, mod)[0, 1]) if (n > 1 and np.std(obs) > 0 and np.std(mod) > 0) else np.nan
    return np.nan


def main():
    spec = EXPERIMENT_SPEC
    obs_col = spec["obs_col"]
    model_col = spec["model_col"]
    is_dir = spec["is_dir"]
    metric_key = spec["metric_key"]
    plot_type = spec["plot_type"]
    freq = spec["frame_freq"]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)

    idx = 0
    for model_name, matchup_path in spec["model_paths"].items():
        df = load_matchup(matchup_path, obs_col, model_col, freq)
        if spec["date_range"] != "all" and not df.empty:
            df = df[df["frame_time"] >= df["frame_time"].max() - pd.Timedelta(days=int(spec["date_range"]))]
        if spec["valid_hour"] != "all":
            df = df[df["valid_hour"] == int(spec["valid_hour"])]
        if spec["fcst_hour"] != "all":
            df = df[df["fcst_hr_bin"] == int(spec["fcst_hour"])]
        if spec["obs_type"] != "all":
            df = df[df["obs_type"] == spec["obs_type"]]

        for sel in spec["selections"]:
            sub = apply_selection(df, sel)
            if sub.empty:
                continue
            color = PALETTE[idx % len(PALETTE)]
            label = f"{{model_name}} | {{sel['label']}}"
            idx += 1

            if plot_type == "scatter":
                ax.scatter(sub[obs_col], sub[model_col], s=spec["marker_size"] * 3, alpha=0.45, color=color, label=label)
            elif plot_type == "hist":
                err = (sub[model_col] - sub[obs_col]).dropna().to_numpy()
                if is_dir:
                    err = ((err + 180.0) % 360.0) - 180.0
                ax.hist(err, bins=40, alpha=0.55, color=color, label=label)
            else:
                times, me_vals, rmse_vals, single_vals = [], [], [], []
                for t, grp in sub.groupby("frame_time", sort=True):
                    o, m = grp[obs_col].to_numpy(dtype=float), grp[model_col].to_numpy(dtype=float)
                    times.append(t)
                    if metric_key == "me_rmse":
                        me_vals.append(compute_stat(o, m, is_dir, "mean"))
                        rmse_vals.append(compute_stat(o, m, is_dir, "rmse"))
                    else:
                        single_vals.append(compute_stat(o, m, is_dir, metric_key))
                if metric_key == "me_rmse":
                    ax.plot(times, me_vals, "-o", color=color, lw=spec["line_width"], ms=spec["marker_size"] * 0.6, label=f"ME — {{label}}")
                    ax.plot(times, rmse_vals, "-.o", color=color, lw=spec["line_width"], ms=spec["marker_size"] * 0.6, label=f"RMSE — {{label}}")
                else:
                    ax.plot(times, single_vals, "-o", color=color, lw=spec["line_width"], ms=spec["marker_size"] * 0.6, label=f"{{metric_key.upper()}} — {{label}}")

    if plot_type == "time_series" and metric_key in ("me_rmse", "mean", "bias", "corr"):
        ax.axhline(0, color="#4b5563", linestyle="--", linewidth=1)
    if plot_type == "hist":
        ax.axvline(0, color="#111827", linestyle="--", linewidth=1.5)

    ax.set_title(spec["title"] or f"{{metric_key.upper()}} — {{spec['var_label']}}", fontweight="bold")
    ax.set_xlabel(spec["xlabel"] or "Valid Date")
    ax.set_ylabel(spec["ylabel"] or f"{{spec['var_label']}} ({{spec['units']}})")
    if spec["show_grid"]:
        ax.grid(True, linestyle=":", alpha=0.6)
    if spec["y_min"] is not None or spec["y_max"] is not None:
        ax.set_ylim(spec["y_min"], spec["y_max"])
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    plt.tight_layout()

    out_png = "recreated_sofar_plot.png"
    fig.savefig(out_png, dpi=200)
    print(f"Saved reproducible plot to {{out_png}}")


if __name__ == "__main__":
    main()
'''


def load_model_grid_slice(
    grid_path: str, var_key: str, stride: int = 4
) -> tuple[pd.DataFrame | None, str, str]:
    if not grid_path or not os.path.exists(grid_path):
        return None, var_key, ""
    candidates, label, units, _, _, _ = GRIB_CANDIDATES.get(
        var_key, ([var_key], var_key.upper(), "", f"obs_{var_key}", f"model_{var_key}", False)
    )
    if grid_path.endswith((".grib2", ".grb2", ".grib")):
        ds = xr.open_dataset(
            grid_path, engine="cfgrib", chunks={},
            backend_kwargs={"filter_by_keys": {"typeOfLevel": "surface"}, "indexpath": ""},
        )
    elif grid_path.endswith(".zarr"):
        ds = xr.open_zarr(grid_path)
    else:
        ds = xr.open_dataset(grid_path, chunks={})

    matched = next((v for v in candidates if v in ds.data_vars), None)
    if matched is None:
        return None, label, units
    da = ds[matched]
    for dim in ("time", "valid_time", "step"):
        if dim in da.dims and da.sizes[dim] > 1:
            da = da.isel({dim: 0})
    da = da.squeeze(drop=True)
    lat_name = "latitude" if "latitude" in da.coords else "lat"
    lon_name = "longitude" if "longitude" in da.coords else "lon"
    da_sub = da.isel({lat_name: slice(None, None, stride), lon_name: slice(None, None, stride)}).compute()
    grid_df = da_sub.to_dataframe(name="val").reset_index().dropna(subset=["val"])
    grid_df["lat"] = grid_df[lat_name].astype(float)
    grid_df["lon"] = ((grid_df[lon_name].astype(float) + 180.0) % 360.0) - 180.0
    return grid_df[["lat", "lon", "val"]], label, units


def build_animated_map(
    df: pd.DataFrame,
    model_label: str,
    selected_var: str,
    init_label: str = "None",
    grid_frames: list[tuple[str, int, pd.DataFrame]] | None = None,
    grid_var_label: str = "",
    grid_units: str = "",
) -> go.Figure:
    _, default_label, default_units, obs_col, model_col, is_dir = GRIB_CANDIDATES.get(
        selected_var, ([selected_var], selected_var.upper(), "", f"obs_{selected_var}", f"model_{selected_var}", False)
    )
    var_label = grid_var_label or default_label
    units = grid_units or default_units

    buoy_hover = (
        "<b>Buoy %{customdata[0]}</b><br>"
        "Lat: %{lat:.2f}°, Lon: %{lon:.2f}°<br>"
        f"Obs {var_label}: %{{customdata[1]}} {units}<br>"
        f"Model {var_label}: %{{customdata[2]}} {units}<br>"
        f"<b>Bias (Model - Obs): %{{customdata[3]}} {units}</b><extra></extra>"
    )

    all_bias, _ = _compute_buoy_bias_and_customdata(df, obs_col, model_col, is_dir)
    finite_abs = np.abs(all_bias[np.isfinite(all_bias)])
    bmax = float(np.nanpercentile(finite_abs, 95)) if finite_abs.size > 0 else 1.0
    if bmax <= 0:
        bmax = 1.0

    buoy_marker_style = dict(
        size=8, opacity=0.95, colorscale="RdBu_r", cmin=-bmax, cmax=bmax, cmid=0.0,
        line=dict(width=0.9, color="#0b1120"),
        colorbar=dict(
            title=dict(text=f"Bias ({units})", font=dict(color="#f1f5f9", size=11)),
            tickfont=dict(color="#cbd5e1", size=10),
            thickness=12, len=0.65, x=0.01, xanchor="left",
        ),
    )

    has_grid = bool(grid_frames)
    if has_grid:
        frame_labels = [f"{lbl} (f{fhr:03d})" for lbl, fhr, _ in grid_frames]
        vmin = float(np.nanpercentile(grid_frames[0][2]["val"], 2))
        vmax = float(np.nanpercentile(grid_frames[0][2]["val"], 98))
        first_raw_label, _, first_grid = grid_frames[0]
        first_buoy = df[df["time_label"] == first_raw_label]
        first_bias, first_cdata = _compute_buoy_bias_and_customdata(first_buoy, obs_col, model_col, is_dir)

        fig = go.Figure(
            data=[
                go.Scattergeo(
                    lat=first_grid["lat"], lon=first_grid["lon"], mode="markers",
                    name=f"{model_label} {var_label}", hoverinfo="skip",
                    marker=dict(
                        symbol="square", size=5, opacity=0.6, color=first_grid["val"],
                        colorscale="Viridis", cmin=vmin, cmax=vmax,
                        colorbar=dict(
                            title=dict(text=f"{var_label} ({units})", font=dict(color="#f1f5f9", size=11)),
                            tickfont=dict(color="#cbd5e1", size=10),
                            thickness=14, len=0.65, x=0.98,
                        ),
                    ),
                ),
                go.Scattergeo(
                    lat=first_buoy["latitude"], lon=first_buoy["longitude"], mode="markers",
                    name=f"{model_label} Buoys", customdata=first_cdata,
                    marker={**buoy_marker_style, "color": first_bias},
                    selected=dict(marker=dict(size=10, opacity=1.0)),
                    unselected=dict(marker=dict(opacity=0.2)),
                    hovertemplate=buoy_hover,
                ),
            ]
        )
        frames = []
        for (raw_label, _, gdf), display_label in zip(grid_frames, frame_labels):
            sub = df[df["time_label"] == raw_label]
            sub_bias, sub_cdata = _compute_buoy_bias_and_customdata(sub, obs_col, model_col, is_dir)
            frames.append(go.Frame(
                name=display_label, traces=[0, 1],
                data=[
                    go.Scattergeo(lat=gdf["lat"], lon=gdf["lon"], marker=dict(color=gdf["val"])),
                    go.Scattergeo(lat=sub["latitude"], lon=sub["longitude"], customdata=sub_cdata, marker=dict(color=sub_bias)),
                ],
                layout=go.Layout(title=dict(text=f"{model_label} (Init {init_label})  |  Valid: {display_label}  |  {len(sub):,} active buoys")),
            ))
        fig.frames = frames
        initial_title = f"{model_label} (Init {init_label})  |  Valid: {frame_labels[0]}  |  {len(first_buoy):,} active buoys"
    else:
        frame_labels = df["time_label"].unique().tolist()
        first_buoy = df[df["time_label"] == frame_labels[0]]
        first_bias, first_cdata = _compute_buoy_bias_and_customdata(first_buoy, obs_col, model_col, is_dir)
        fig = go.Figure(data=[
            go.Scattergeo(
                lat=first_buoy["latitude"], lon=first_buoy["longitude"], mode="markers",
                name=f"{model_label} Buoys", customdata=first_cdata,
                marker={**buoy_marker_style, "color": first_bias},
                selected=dict(marker=dict(size=10, opacity=1.0)),
                unselected=dict(marker=dict(opacity=0.2)),
                hovertemplate=buoy_hover,
            )
        ])
        frames = []
        for t_label in frame_labels:
            sub = df[df["time_label"] == t_label]
            sub_bias, sub_cdata = _compute_buoy_bias_and_customdata(sub, obs_col, model_col, is_dir)
            frames.append(go.Frame(
                name=t_label, traces=[0],
                data=[go.Scattergeo(lat=sub["latitude"], lon=sub["longitude"], customdata=sub_cdata, marker=dict(color=sub_bias))],
                layout=go.Layout(title=dict(text=f"{model_label}  |  Buoys: {t_label}  ({len(sub):,} active)")),
            ))
        fig.frames = frames
        initial_title = f"{model_label}  |  Buoys: {frame_labels[0]}  ({len(first_buoy):,} active)"

    slider_steps = [
        dict(method="animate", label=t_label, args=[[t_label], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
        for t_label in frame_labels
    ]

    fig.update_layout(
        title=dict(text=initial_title, x=0.02, y=0.97, font=dict(color="#f1f5f9", size=14)),
        geo=dict(
            projection_type="natural earth", resolution=110,
            showcoastlines=True, coastlinecolor="#38bdf8", coastlinewidth=1.0,
            showland=True, landcolor="#1e293b", showocean=True, oceancolor="#0b1120",
            showcountries=True, countrycolor="#334155", countrywidth=0.5, showframe=False,
            lataxis=dict(range=[-80, 85], showgrid=True, gridcolor="#1e293b"),
            lonaxis=dict(range=[-180, 180], showgrid=True, gridcolor="#1e293b"),
        ),
        updatemenus=[dict(
            type="buttons", direction="left", x=0.02, y=0.06, xanchor="left", yanchor="bottom",
            bgcolor="#1e293b", bordercolor="#38bdf8", font=dict(color="#f1f5f9"),
            buttons=[
                dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=400, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
                dict(label="⏸ Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))]),
            ],
        )],
        sliders=[dict(
            active=0, x=0.16, y=0.04, len=0.81, pad=dict(t=10, b=10),
            bgcolor="#1e293b", activebgcolor="#38bdf8", bordercolor="#334155",
            font=dict(color="#cbd5e1", size=10),
            currentvalue=dict(prefix="Valid Time: ", visible=True, xanchor="left", font=dict(color="#38bdf8", size=13)),
            steps=slider_steps,
        )],
        margin=dict(l=0, r=0, t=36, b=0),
        paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
        dragmode="pan", clickmode="event+select",
        hovermode="closest", hoverdistance=30,
        showlegend=False, uirevision="keep-map-view",
    )
    return fig


def build_app(config: dict, config_dir: str) -> Dash:
    models_cfg = config.get("models") or {}
    if not models_cfg:
        raise ValueError("No `models:` entries found in the YAML config.")

    app_cfg = config.get("app", {}) or {}
    frame_freq = app_cfg.get("frame_freq", "6h")
    stride = int(app_cfg.get("model_grid_stride", 4))
    step_hours = int(app_cfg.get("model_step_hours", 6))
    max_forecast_hours = int(app_cfg.get("max_forecast_hours", 48))

    time_cfg = config.get("time", {}) or {}
    init_start = time_cfg.get("start")
    init_end = time_cfg.get("end")

    var_keys = config.get("variables") or ["hs", "wnd", "mwp"]
    requested_stats = config.get("statistics") or ["mean", "mse", "rmse", "corr", "error_std", "scatter_index", "count"]
    var_options = [{"label": GRIB_CANDIDATES.get(v, ([v], v.upper(), "", "", "", False))[1], "value": v} for v in var_keys]

    parsed_models = {name: parse_model_entry(entry) for name, entry in models_cfg.items()}
    model_names = list(parsed_models.keys())
    default_model = model_names[0]

    print(f"Filtering init cycles to window: [{init_start} -> {init_end}]", flush=True)
    model_cycles = {
        name: discover_cycles_for_model(info, config_dir, init_start=init_start, init_end=init_end)
        for name, info in parsed_models.items()
    }

    model_buoy_binned: dict[str, pd.DataFrame] = {}
    model_buoy_full: dict[str, pd.DataFrame] = {}
    model_resolved_paths: dict[str, str] = {}
    for name, info in parsed_models.items():
        if not info.get("matchup_path"):
            raise ValueError(f"Model '{name}' is missing 'matchup_path' in YAML config.")
        res_path = os.path.expanduser(os.path.expandvars(info["matchup_path"]))
        if not os.path.isabs(res_path):
            res_path = os.path.abspath(os.path.join(config_dir, res_path))
        model_resolved_paths[name] = res_path

        print(f"Loading buoy frames ({frame_freq}) for {name}: {info['matchup_path']}", flush=True)
        binned, full = load_buoy_frames(info["matchup_path"], config_dir, var_keys=var_keys, freq=frame_freq)
        model_buoy_binned[name] = binned
        model_buoy_full[name] = full
        print(f"  -> {binned['time_label'].nunique()} frames, {len(model_cycles[name])} init cycle(s) in window.", flush=True)

    default_cycles = model_cycles[default_model]
    init_options = [{"label": k, "value": k} for k in default_cycles.keys()]
    default_init = init_options[0]["value"] if init_options else None

    obs_types_unique = sorted(model_buoy_full[default_model]["obs_type"].dropna().unique().tolist())
    obs_type_options = [{"label": "All", "value": "all"}] + [{"label": t, "value": t} for t in obs_types_unique]
    default_obs_type = obs_types_unique[0] if len(obs_types_unique) == 1 else "all"

    fhr_unique = sorted(model_buoy_full[default_model]["fcst_hr_bin"].dropna().unique().tolist())
    fhr_options = [{"label": "All", "value": "all"}] + [{"label": f"F{int(h):03d}", "value": str(int(h))} for h in fhr_unique]

    app = Dash(__name__, title="SOFAR Spotter Buoy Evaluation App")

    bar_row_style = {
        "display": "flex", "alignItems": "center", "justifyContent": "center", "flexWrap": "wrap",
        "gap": "10px", "padding": "6px 14px", "backgroundColor": "#e5e7eb",
        "borderBottom": "1px solid #9ca3af", "color": "#111827", "fontSize": "13px",
    }
    section_label_style = {"color": "#b91c1c", "fontWeight": "700", "marginRight": "4px"}
    field_label_style = {"fontWeight": "600", "marginLeft": "6px", "marginRight": "4px"}
    btn_style = {
        "padding": "5px 10px", "fontSize": "12px", "fontWeight": "600",
        "borderRadius": "4px", "border": "1px solid #17304d", "cursor": "pointer",
    }

    app.layout = html.Div(
        style={
            "backgroundColor": "#f3f4f6", "minHeight": "100vh", "width": "100vw",
            "margin": "0", "padding": "0", "display": "flex", "flexDirection": "column",
            "overflowX": "hidden", "fontFamily": "Inter, system-ui, sans-serif",
        },
        children=[
            dcc.Store(id="lasso-region-store", data=None),
            dcc.Store(id="saved-selections-store", data=[]),
            dcc.Download(id="download-script"),

            # Header banner
            html.Div(
                id="header-banner",
                style={
                    "backgroundColor": "#17304d", "color": "#ffffff", "textAlign": "center",
                    "padding": "10px 16px", "fontSize": "22px", "fontWeight": "800", "letterSpacing": "0.5px",
                },
                children=f"SOFAR Spotter Buoy Evaluation App — {GRIB_CANDIDATES.get(var_keys[0], ([], var_keys[0].upper()))[1]}",
            ),

            # Row 1: Plot Type, Metric, Models (multi), Variable
            html.Div(style=bar_row_style, children=[
                html.Span("Select Plot Type and Metric:", style=section_label_style),
                html.Span("Plot Type:", style=field_label_style),
                dcc.Dropdown(id="plot-type-dropdown", options=PLOT_TYPE_OPTIONS, value="time_series", clearable=False, style={"width": "165px", "fontSize": "13px"}),
                html.Span("Metric:", style=field_label_style),
                dcc.Dropdown(id="metric-dropdown", options=METRIC_OPTIONS, value="me_rmse", clearable=False, style={"width": "280px", "fontSize": "13px"}),
                html.Span("Models:", style=field_label_style),
                dcc.Dropdown(id="model-dropdown", options=[{"label": m, "value": m} for m in model_names], value=[default_model], multi=True, clearable=False, style={"minWidth": "160px", "maxWidth": "340px", "fontSize": "13px"}),
                html.Span("Variable:", style=field_label_style),
                dcc.Dropdown(id="var-dropdown", options=var_options, value=var_keys[0], clearable=False, style={"width": "205px", "fontSize": "13px"}),
            ]),

            # Row 2: Date Range, Valid Hour, Forecast Hour, Map Init Time
            html.Div(style=bar_row_style, children=[
                html.Span("Select Date Range and Forecast:", style=section_label_style),
                html.Span("Date Range:", style=field_label_style),
                dcc.Dropdown(id="date-range-dropdown", options=DATE_RANGE_OPTIONS, value="all", clearable=False, style={"width": "135px", "fontSize": "13px"}),
                html.Span("Valid Hour:", style=field_label_style),
                dcc.Dropdown(id="valid-hour-dropdown", options=VALID_HOUR_OPTIONS, value="all", clearable=False, style={"width": "85px", "fontSize": "13px"}),
                html.Span("Forecast Hour:", style=field_label_style),
                dcc.Dropdown(id="fcst-hour-dropdown", options=fhr_options, value="all", clearable=False, style={"width": "95px", "fontSize": "13px"}),
                html.Span("Map Init Time:", style=field_label_style),
                dcc.Dropdown(id="init-time-dropdown", options=init_options, value=default_init, placeholder="None", clearable=True, style={"width": "175px", "fontSize": "12px"}),
            ]),

            # Row 3: Observation Type, Region, Multi-Region Comparison & Export Script buttons
            html.Div(style=bar_row_style, children=[
                html.Span("Observation Type & Region:", style=section_label_style),
                dcc.Dropdown(id="obs-type-dropdown", options=obs_type_options, value=default_obs_type, clearable=False, style={"width": "155px", "fontSize": "12px"}),
                dcc.Dropdown(id="region-dropdown", options=REGION_OPTIONS, value="global", clearable=False, style={"width": "220px", "fontSize": "12px"}),
                dcc.Input(id="selection-label-input", type="text", placeholder="Optional label (e.g. North Atl)", style={"width": "195px", "padding": "5px 8px", "fontSize": "12px", "border": "1px solid #9ca3af", "borderRadius": "4px"}),
                html.Button("+ Add Current Selection to Plot", id="add-selection-btn", n_clicks=0, style={**btn_style, "backgroundColor": "#1d4ed8", "color": "#ffffff"}),
                html.Button("Clear Saved", id="clear-selections-btn", n_clicks=0, style={**btn_style, "backgroundColor": "#ffffff", "color": "#111827"}),
                html.Button("⬇ Export Reproducible Script (.py)", id="export-script-btn", n_clicks=0, style={**btn_style, "backgroundColor": "#059669", "color": "#ffffff"}),
            ]),

            # Active saved comparison badges
            html.Div(id="saved-selections-bar", style={"display": "flex", "flexWrap": "wrap", "gap": "8px", "padding": "4px 16px", "backgroundColor": "#f1f5f9", "borderBottom": "1px solid #cbd5e1", "fontSize": "12px", "minHeight": "26px", "alignItems": "center"}),

            # Collapsible Plot Customization Panel
            html.Details(
                style={"backgroundColor": "#1e293b", "color": "#f1f5f9", "padding": "6px 16px", "fontSize": "12px", "borderBottom": "1px solid #334155"},
                children=[
                    html.Summary("🎨 Customize Plot Title, Axes, Lines & Styling", style={"cursor": "pointer", "color": "#38bdf8", "fontWeight": "600", "userSelect": "none"}),
                    html.Div(
                        style={"display": "flex", "flexWrap": "wrap", "gap": "12px", "padding": "8px 0", "alignItems": "flex-end"},
                        children=[
                            html.Div([html.Label("Custom Title", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-title", type="text", placeholder="Auto", style={"width": "210px", "padding": "4px"})]),
                            html.Div([html.Label("Subtitle", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-subtitle", type="text", placeholder="Auto", style={"width": "240px", "padding": "4px"})]),
                            html.Div([html.Label("X-Axis Label", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-xlabel", type="text", placeholder="Auto", style={"width": "140px", "padding": "4px"})]),
                            html.Div([html.Label("Y-Axis Label", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ylabel", type="text", placeholder="Auto", style={"width": "140px", "padding": "4px"})]),
                            html.Div([html.Label("Line Width", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-lw", type="number", value=1.8, step=0.2, min=0.5, max=6, style={"width": "70px", "padding": "4px"})]),
                            html.Div([html.Label("Marker Size", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ms", type="number", value=6, step=1, min=0, max=16, style={"width": "70px", "padding": "4px"})]),
                            html.Div([html.Label("Y Min", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ymin", type="number", placeholder="Auto", style={"width": "75px", "padding": "4px"})]),
                            html.Div([html.Label("Y Max", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ymax", type="number", placeholder="Auto", style={"width": "75px", "padding": "4px"})]),
                            dcc.Checklist(id="custom-grid", options=[{"label": " Show Grid", "value": "grid"}], value=["grid"], style={"paddingBottom": "5px"}),
                        ],
                    ),
                ],
            ),

            # Resizable & directly editable Verification Plot
            html.Div(
                style={
                    "width": "100%", "height": "48vh", "minHeight": "260px", "minWidth": "400px",
                    "resize": "both", "overflow": "auto", "backgroundColor": "#ffffff",
                    "borderBottom": "2px solid #9ca3af", "boxSizing": "border-box", "margin": "0 auto",
                },
                children=[
                    dcc.Graph(
                        id="verification-plot", responsive=True, style={"width": "100%", "height": "100%"},
                        config={
                            "displaylogo": False, "editable": True,
                            "edits": {"titleText": True, "axisTitleText": True, "legendText": True, "legendPosition": True, "annotationText": True},
                            "toImageButtonOptions": {"format": "png", "filename": "sofar_evaluation_plot", "scale": 2},
                        },
                    ),
                ],
            ),

            # Summary statistics strip
            html.Div(
                id="region-stats-panel",
                style={
                    "display": "flex", "alignItems": "center", "gap": "20px", "padding": "8px 16px",
                    "backgroundColor": "#131c31", "borderTop": "1px solid #2a3b63", "borderBottom": "1px solid #2a3b63",
                    "color": "#f1f5f9", "fontSize": "13px", "flexShrink": "0", "overflowX": "auto",
                },
            ),

            # Collapsible symbolic definitions panel
            html.Details(
                style={"backgroundColor": "#0f172a", "color": "#cbd5e1", "padding": "6px 16px", "fontSize": "12px", "borderBottom": "1px solid #2a3b63"},
                children=[
                    html.Summary("📐 Show / Hide Statistics Definitions (Symbolic Formulas)", style={"cursor": "pointer", "color": "#38bdf8", "fontWeight": "600", "userSelect": "none"}),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(260px, 1fr))", "gap": "8px 18px", "paddingTop": "8px", "paddingBottom": "4px", "lineHeight": "1.5"},
                        children=[
                            html.Div([html.B("Error (scalar): "), "eᵢ = Mᵢ − Oᵢ"]),
                            html.Div([html.B("Error (direction): "), "eᵢ = ((Mᵢ − Oᵢ + 180°) mod 360°) − 180°"]),
                            html.Div([html.B("Count (N): "), "Number of finite (Mᵢ, Oᵢ) pairs"]),
                            html.Div([html.B("Mean Error / Bias (ME): "), "ME = (1/N) Σ eᵢ"]),
                            html.Div([html.B("Mean Square Error (MSE): "), "MSE = (1/N) Σ eᵢ²"]),
                            html.Div([html.B("RMSE: "), "RMSE = √((1/N) Σ eᵢ²)"]),
                            html.Div([html.B("Error Std Dev (σₑ): "), "σₑ = √((1/(N−1)) Σ (eᵢ − ME)²)"]),
                            html.Div([html.B("Scatter Index (SI): "), "SI = RMSE / Ō,  where Ō = (1/N) Σ Oᵢ"]),
                            html.Div([html.B("Correlation (R): "), "R = Σ(Oᵢ−Ō)(Mᵢ−M̄) / √[Σ(Oᵢ−Ō)² Σ(Mᵢ−M̄)²]"]),
                        ],
                    ),
                ],
            ),

            # Animated world map
            dcc.Graph(
                id="world-base-map",
                style={"height": "52vh", "width": "100vw"},
                config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["autoScale2d"]},
            ),
        ],
    )

    @app.callback(Output("header-banner", "children"), Input("var-dropdown", "value"))
    def update_banner(selected_var: str):
        label = GRIB_CANDIDATES.get(selected_var, ([], selected_var.upper()))[1]
        return f"SOFAR Spotter Buoy Evaluation App — {label}"

    @app.callback(
        Output("init-time-dropdown", "options"), Output("init-time-dropdown", "value"),
        Output("obs-type-dropdown", "options"), Output("obs-type-dropdown", "value"),
        Output("fcst-hour-dropdown", "options"), Output("fcst-hour-dropdown", "value"),
        Input("model-dropdown", "value"),
    )
    def update_model_dependent_options(selected_models):
        primary_model = (selected_models[0] if isinstance(selected_models, list) else selected_models) if selected_models else model_names[0]
        cycles = model_cycles.get(primary_model, {})
        init_opts = [{"label": k, "value": k} for k in cycles.keys()]
        df_full = model_buoy_full[primary_model]
        ot_vals = sorted(df_full["obs_type"].dropna().unique().tolist())
        ot_opts = [{"label": "All", "value": "all"}] + [{"label": t, "value": t} for t in ot_vals]
        fhrs = sorted(df_full["fcst_hr_bin"].dropna().unique().tolist())
        fhr_opts = [{"label": "All", "value": "all"}] + [{"label": f"F{int(h):03d}", "value": str(int(h))} for h in fhrs]
        return init_opts, (init_opts[0]["value"] if init_opts else None), ot_opts, (ot_vals[0] if len(ot_vals) == 1 else "all"), fhr_opts, "all"

    @app.callback(
        Output("lasso-region-store", "data"), Output("region-dropdown", "value"),
        Input("world-base-map", "selectedData"), Input("world-base-map", "clickData"),
        Input("region-dropdown", "value"), State("lasso-region-store", "data"),
    )
    def sync_region_selection(selected_data, click_data, region_dd, current_region):
        triggered = ctx.triggered_id
        if triggered == "region-dropdown":
            return (current_region, region_dd) if region_dd in ("lasso", "buoy") else (None, region_dd)
        if triggered == "world-base-map":
            if click_data and not selected_data:
                pts = click_data.get("points") or []
                if pts and isinstance(pts[0].get("customdata"), (list, tuple)):
                    return {"type": "buoy", "buoy_id": str(pts[0]["customdata"][0])}, "buoy"
            if not selected_data:
                return None, "global"
            if "lassoPoints" in selected_data and "geo" in selected_data["lassoPoints"]:
                geo_pts = selected_data["lassoPoints"]["geo"]
                if len(geo_pts) >= 3:
                    return {"type": "lasso", "lon": [p[0] for p in geo_pts], "lat": [p[1] for p in geo_pts]}, "lasso"
            if "range" in selected_data and "geo" in selected_data["range"]:
                geo_rng = selected_data["range"]["geo"]
                return {"type": "box", "lon": [geo_rng[0][0], geo_rng[1][0]], "lat": [geo_rng[0][1], geo_rng[1][1]]}, "lasso"
            pts = selected_data.get("points") or []
            if len(pts) == 1 and isinstance(pts[0].get("customdata"), (list, tuple)):
                return {"type": "buoy", "buoy_id": str(pts[0]["customdata"][0])}, "buoy"
        return current_region, region_dd

    @app.callback(
        Output("saved-selections-store", "data"),
        Output("saved-selections-bar", "children"),
        Input("add-selection-btn", "n_clicks"),
        Input("clear-selections-btn", "n_clicks"),
        State("saved-selections-store", "data"),
        State("lasso-region-store", "data"),
        State("region-dropdown", "value"),
        State("selection-label-input", "value"),
        prevent_initial_call=True,
    )
    def manage_saved_selections(_, __, saved, current_region, region_key, custom_label):
        triggered = ctx.triggered_id
        saved = list(saved or [])
        if triggered == "clear-selections-btn":
            return [], [html.Span("Showing current active selection (use '+ Add Current Selection to Plot' to compare multiple regions).", style={"color": "#64748b"})]

        if triggered == "add-selection-btn":
            if region_key in ("lasso", "buoy") and current_region:
                default_lbl = (
                    f"Buoy {current_region['buoy_id']}" if current_region.get("type") == "buoy"
                    else f"Lasso #{len(saved) + 1}"
                )
                entry = {**current_region, "label": (custom_label or "").strip() or default_lbl}
            else:
                default_lbl = PRESET_REGIONS.get(region_key, ("Global", None))[0]
                entry = {"type": "preset", "key": region_key, "label": (custom_label or "").strip() or default_lbl}
            saved.append(entry)

        badges = [
            html.Span(
                f"#{i+1} {s['label']}",
                style={"backgroundColor": TRACE_PALETTE[i % len(TRACE_PALETTE)], "color": "#ffffff", "padding": "2px 8px", "borderRadius": "12px", "fontWeight": "600"},
            )
            for i, s in enumerate(saved)
        ]
        return saved, ([html.B("Saved Comparisons: ")] + badges if badges else [])

    @app.callback(
        Output("world-base-map", "figure"),
        Input("model-dropdown", "value"),
        Input("init-time-dropdown", "value"),
        Input("var-dropdown", "value"),
    )
    def update_map(selected_models, selected_init: str | None, selected_var: str):
        primary_model = (selected_models[0] if isinstance(selected_models, list) else selected_models) if selected_models else model_names[0]
        df = model_buoy_binned[primary_model]
        cycles = model_cycles.get(primary_model, {})
        grid_frames, grid_label, grid_units = [], "", ""
        if selected_init and selected_init in cycles:
            for valid_dt, fhr, f_path in find_forecast_files_for_cycle(cycles[selected_init], step_hours, max_forecast_hours):
                gdf, lbl, units = load_model_grid_slice(f_path, selected_var, stride=stride)
                if gdf is not None and not gdf.empty:
                    grid_frames.append((valid_dt.strftime("%Y-%m-%d %H:%MZ"), fhr, gdf))
                    grid_label, grid_units = lbl, units
        return build_animated_map(df, primary_model, selected_var, selected_init or "None", grid_frames or None, grid_label, grid_units)

    @app.callback(
        Output("region-stats-panel", "children"),
        Output("verification-plot", "figure"),
        Input("saved-selections-store", "data"),
        Input("lasso-region-store", "data"),
        Input("model-dropdown", "value"),
        Input("var-dropdown", "value"),
        Input("plot-type-dropdown", "value"),
        Input("metric-dropdown", "value"),
        Input("date-range-dropdown", "value"),
        Input("valid-hour-dropdown", "value"),
        Input("fcst-hour-dropdown", "value"),
        Input("obs-type-dropdown", "value"),
        Input("region-dropdown", "value"),
        Input("custom-title", "value"),
        Input("custom-subtitle", "value"),
        Input("custom-xlabel", "value"),
        Input("custom-ylabel", "value"),
        Input("custom-lw", "value"),
        Input("custom-ms", "value"),
        Input("custom-grid", "value"),
        Input("custom-ymin", "value"),
        Input("custom-ymax", "value"),
    )
    def update_verification(
        saved_selections, region_data, selected_models, selected_var, plot_type, metric_key,
        date_range, valid_hour, fcst_hour, obs_type, region_key,
        c_title, c_sub, c_xlab, c_ylab, c_lw, c_ms, c_grid, c_ymin, c_ymax,
    ):
        selected_list = (selected_models if isinstance(selected_models, list) else [selected_models]) if selected_models else [model_names[0]]
        _, var_label, units, obs_col, model_col, is_dir = GRIB_CANDIDATES.get(
            selected_var, ([selected_var], selected_var.upper(), "", f"obs_{selected_var}", f"model_{selected_var}", False)
        )
        valid_hr_label = "All" if valid_hour == "all" else f"{int(valid_hour):02d}Z"
        fcst_hr_label = "All" if fcst_hour == "all" else f"F{int(fcst_hour):03d}"
        obs_type_label = "All Platforms" if obs_type == "all" else obs_type

        if saved_selections:
            active_specs = saved_selections
        elif region_key in ("lasso", "buoy") and region_data:
            lbl = f"Buoy {region_data['buoy_id']}" if region_data.get("type") == "buoy" else "Custom Lasso Region"
            active_specs = [{**region_data, "label": lbl}]
        else:
            active_specs = [{"type": "preset", "key": region_key, "label": PRESET_REGIONS.get(region_key, ("Global", None))[0]}]

        series_entries: list[tuple[str, pd.DataFrame]] = []
        for m_name in selected_list:
            df = model_buoy_full[m_name]
            if date_range != "all" and not df.empty:
                df = df[df["frame_time"] >= df["frame_time"].max() - pd.Timedelta(days=int(date_range))]
            if valid_hour != "all":
                df = df[df["valid_hour"] == int(valid_hour)]
            if fcst_hour != "all":
                df = df[df["fcst_hr_bin"] == int(fcst_hour)]
            if obs_type != "all":
                df = df[df["obs_type"] == obs_type]

            for spec in active_specs:
                sub = apply_selection_spec(df, spec)
                series_entries.append((f"{m_name} | {spec['label']}", sub))

        first_label, first_df = series_entries[0] if series_entries else ("N/A", pd.DataFrame())
        stats = compute_region_stats(first_df, obs_col, model_col, is_dir, requested_stats)
        stat_badges = [
            html.Div(style={"display": "flex", "flexDirection": "column", "minWidth": "75px"}, children=[
                html.Span(k.upper().replace("_", " "), style={"color": "#94a3b8", "fontSize": "10px", "fontWeight": "600"}),
                html.Span(v, style={"color": "#38bdf8", "fontSize": "14px", "fontWeight": "700"}),
            ])
            for k, v in stats.items()
        ]
        stats_bar = [
            html.Div(style={"display": "flex", "flexDirection": "column", "paddingRight": "16px", "borderRight": "1px solid #2a3b63", "minWidth": "220px"}, children=[
                html.Span(f"{first_label} · {var_label} ({units})", style={"fontWeight": "700", "fontSize": "12px", "color": "#f1f5f9"}),
                html.Span(f"{len(series_entries)} plotted series", style={"color": "#f59e0b", "fontSize": "11px"}),
            ]),
            *stat_badges,
        ]

        verif_fig = build_verification_figure(
            series_entries, obs_col, model_col, var_label, units, is_dir,
            plot_type, metric_key, obs_type_label, valid_hr_label, fcst_hr_label,
            custom_title=c_title or "", custom_subtitle=c_sub or "",
            custom_xlabel=c_xlab or "", custom_ylabel=c_ylab or "",
            line_width=float(c_lw) if c_lw is not None else 1.8,
            marker_size=int(c_ms) if c_ms is not None else 6,
            show_grid=bool(c_grid and "grid" in c_grid),
            y_min=float(c_ymin) if c_ymin is not None else None,
            y_max=float(c_ymax) if c_ymax is not None else None,
        )
        return stats_bar, verif_fig

    @app.callback(
        Output("download-script", "data"),
        Input("export-script-btn", "n_clicks"),
        State("saved-selections-store", "data"),
        State("lasso-region-store", "data"),
        State("model-dropdown", "value"),
        State("var-dropdown", "value"),
        State("plot-type-dropdown", "value"),
        State("metric-dropdown", "value"),
        State("date-range-dropdown", "value"),
        State("valid-hour-dropdown", "value"),
        State("fcst-hour-dropdown", "value"),
        State("obs-type-dropdown", "value"),
        State("region-dropdown", "value"),
        State("custom-title", "value"),
        State("custom-xlabel", "value"),
        State("custom-ylabel", "value"),
        State("custom-lw", "value"),
        State("custom-ms", "value"),
        State("custom-grid", "value"),
        State("custom-ymin", "value"),
        State("custom-ymax", "value"),
        prevent_initial_call=True,
    )
    def export_reproducible_script(
        _, saved_selections, region_data, selected_models, selected_var, plot_type, metric_key,
        date_range, valid_hour, fcst_hour, obs_type, region_key,
        c_title, c_xlab, c_ylab, c_lw, c_ms, c_grid, c_ymin, c_ymax,
    ):
        selected_list = (selected_models if isinstance(selected_models, list) else [selected_models]) if selected_models else [model_names[0]]
        _, var_label, units, obs_col, model_col, is_dir = GRIB_CANDIDATES.get(
            selected_var, ([selected_var], selected_var.upper(), "", f"obs_{selected_var}", f"model_{selected_var}", False)
        )
        if saved_selections:
            active_specs = saved_selections
        elif region_key in ("lasso", "buoy") and region_data:
            lbl = f"Buoy {region_data['buoy_id']}" if region_data.get("type") == "buoy" else "Custom Lasso Region"
            active_specs = [{**region_data, "label": lbl}]
        else:
            active_specs = [{"type": "preset", "key": region_key, "label": PRESET_REGIONS.get(region_key, ("Global", None))[0]}]

        experiment_spec = {
            "model_paths": {m: model_resolved_paths[m] for m in selected_list},
            "var_key": selected_var, "var_label": var_label, "units": units,
            "obs_col": obs_col, "model_col": model_col, "is_dir": is_dir,
            "frame_freq": frame_freq, "plot_type": plot_type, "metric_key": metric_key,
            "date_range": date_range, "valid_hour": valid_hour, "fcst_hour": fcst_hour,
            "obs_type": obs_type, "selections": active_specs,
            "title": c_title or "", "xlabel": c_xlab or "", "ylabel": c_ylab or "",
            "line_width": float(c_lw) if c_lw is not None else 1.8,
            "marker_size": int(c_ms) if c_ms is not None else 6,
            "show_grid": bool(c_grid and "grid" in c_grid),
            "y_min": float(c_ymin) if c_ymin is not None else None,
            "y_max": float(c_ymax) if c_ymax is not None else None,
        }
        code = generate_reproducible_script(experiment_spec)
        return dict(content=code, filename="recreate_sofar_plot.py")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch SOFAR Spotter Buoy Evaluation App.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    config_path = os.path.abspath(os.path.expanduser(args.config))
    with open(config_path, "r") as f:
        config = yaml.safe_load(f) or {}

    app_cfg = config.get("app", {}) or {}
    if app_cfg.get("enabled", True) is False:
        print("app.enabled is false in YAML config. Exiting.", flush=True)
        sys.exit(0)

    port = args.port if args.port is not None else int(app_cfg.get("port", 8050))
    app = build_app(config, config_dir=os.path.dirname(config_path))

    print(f"Starting SOFAR Spotter Buoy Evaluation App on http://127.0.0.1:{port} ...", flush=True)
    runner = app.run if hasattr(app, "run") else app.run_server
    runner(host=args.host, port=port, debug=False)


if __name__ == "__main__":
    main()