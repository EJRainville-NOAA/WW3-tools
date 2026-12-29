#!/usr/bin/env python3
"""SOFAR Spotter Buoy Evaluation App: multi-region/model comparison, point drill-down scatter/histogram inspector, map outlier pinning, and reproducible script export."""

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
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from matplotlib.path import Path
from plotly.subplots import make_subplots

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
    {"label": "Line Series", "value": "time_series"},
    {"label": "Scatter Plot", "value": "scatter"},
    {"label": "Error Distribution (Histogram)", "value": "hist"},
]

X_AXIS_OPTIONS = [
    {"label": "Valid Date", "value": "valid_time"},
    {"label": "Forecast Hour", "value": "fcst_hr"},
]

DRILLDOWN_VIEW_OPTIONS = [
    {"label": "1:1 Scatter + Error Histogram", "value": "scatter_hist"},
    {"label": "1:1 Scatter + Error vs. Exact Time", "value": "scatter_time"},
    {"label": "1:1 Scatter Only", "value": "scatter_only"},
    {"label": "Error Histogram Only", "value": "hist_only"},
]

DRILLDOWN_COLOR_OPTIONS = [
    {"label": "Signed Error (Model − Obs)", "value": "bias"},
    {"label": "Model / Region Series", "value": "series"},
    {"label": "Exact Observation Time", "value": "time"},
    {"label": "Absolute Latitude (|Lat|)", "value": "lat"},
]

MARKER_SYMBOL_OPTIONS = [
    {"label": "Circle (●)", "value": "circle"},
    {"label": "Square (■)", "value": "square"},
    {"label": "Diamond (◆)", "value": "diamond"},
    {"label": "Triangle Up (▲)", "value": "triangle-up"},
    {"label": "Triangle Down (▼)", "value": "triangle-down"},
    {"label": "Cross / Plus (✚)", "value": "cross"},
    {"label": "X (✖)", "value": "x"},
    {"label": "Star (★)", "value": "star"},
    {"label": "Pentagon (⬟)", "value": "pentagon"},
    {"label": "Hexagon (⬢)", "value": "hexagon"},
    {"label": "Open Circle (○)", "value": "circle-open"},
    {"label": "Open Square (□)", "value": "square-open"},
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
    fhr_bin_hours: float = 6.0,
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
    init_col = "init_time" if "init_time" in ds else None

    data_cols = []
    for v in var_keys:
        meta = GRIB_CANDIDATES.get(v, ([v], v.upper(), "", f"obs_{v}", f"model_{v}", False))
        data_cols.extend([meta[3], meta[4]])
    data_cols_present = [c for c in dict.fromkeys(data_cols) if c in ds]

    keep = [
        c for c in ["latitude", "longitude", "time", id_col, obs_type_col, fhr_col, init_col]
        if c is not None and c in ds
    ]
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
    df["time_label"] = df["frame_time"].dt.strftime("%Y-%m-%d %H:%MZ")
    df["valid_hour"] = df["frame_time"].dt.hour

    if fhr_col is not None:
        raw_fhr = pd.to_numeric(df[fhr_col], errors="coerce")
        df["fcst_hr_bin"] = (np.round(raw_fhr / fhr_bin_hours) * fhr_bin_hours).round().astype("Int64")
    elif init_col is not None:
        init_dt = (
            pd.to_datetime(df[init_col], unit="s")
            if np.issubdtype(df[init_col].dtype, np.number)
            else pd.to_datetime(df[init_col])
        )
        raw_fhr = (df["time"] - init_dt).dt.total_seconds() / 3600.0
        df["fcst_hr_bin"] = (np.round(raw_fhr / fhr_bin_hours) * fhr_bin_hours).round().astype("Int64")
    else:
        df["fcst_hr_bin"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    agg_cols = ["frame_time", "time_label", "buoy_id", "latitude", "longitude", "obs_type", "valid_hour", "fcst_hr_bin"] + data_cols_present
    df_binned = (
        df.sort_values("time")
        .groupby(["frame_time", "buoy_id"], as_index=False)
        .last()[agg_cols]
        .sort_values(["frame_time", "buoy_id"])
    )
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


def resolve_active_specs(
    saved_selections: list[dict] | None,
    region_key: str,
    region_data: dict | None,
) -> list[dict]:
    if saved_selections:
        return saved_selections
    if region_key in ("lasso", "buoy") and region_data:
        lbl = f"Buoy {region_data['buoy_id']}" if region_data.get("type") == "buoy" else "Custom Lasso Region"
        return [{**region_data, "label": lbl}]
    return [{"type": "preset", "key": region_key, "label": PRESET_REGIONS.get(region_key, ("Global", None))[0]}]


def build_filtered_series_entries(
    model_buoy_full: dict[str, pd.DataFrame],
    selected_list: list[str],
    active_specs: list[dict],
    date_range: str,
    valid_hour: str,
    fcst_hour: str,
    obs_type: str,
) -> list[tuple[str, pd.DataFrame]]:
    """Filters each selected model and region spec using the active toolbar filters."""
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
    return series_entries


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


def render_saved_badges(saved: list[dict]) -> list:
    """Renders saved selection chips with individual ✕ remove buttons."""
    if not saved:
        return [
            html.Span(
                "Showing current active selection (click '+ Add Current Selection to Plot' to compare multiple regions).",
                style={"color": "#64748b"},
            )
        ]

    badges = [html.B("Saved Comparisons: ", style={"marginRight": "4px"})]
    for i, s in enumerate(saved):
        color = TRACE_PALETTE[i % len(TRACE_PALETTE)]
        badges.append(
            html.Span(
                style={
                    "display": "inline-flex",
                    "alignItems": "center",
                    "gap": "6px",
                    "backgroundColor": color,
                    "color": "#ffffff",
                    "padding": "2px 8px 2px 10px",
                    "borderRadius": "12px",
                    "fontWeight": "600",
                },
                children=[
                    html.Span(f"#{i + 1} {s['label']}"),
                    html.Button(
                        "✕",
                        id={"type": "remove-saved-btn", "index": i},
                        n_clicks=0,
                        title=f"Remove {s['label']}",
                        style={
                            "background": "rgba(255,255,255,0.2)",
                            "border": "none",
                            "color": "#ffffff",
                            "cursor": "pointer",
                            "fontWeight": "800",
                            "fontSize": "11px",
                            "lineHeight": "1",
                            "padding": "2px 5px",
                            "borderRadius": "50%",
                        },
                    ),
                ],
            )
        )
    return badges


def _build_marker_dict(size: int, symbol: str, color: str, opacity: float | None = None) -> dict:
    """Builds a Plotly marker dictionary supporting solid and hollow (`*-open`) symbols."""
    m: dict = {"size": size, "symbol": symbol, "color": color}
    if opacity is not None:
        m["opacity"] = opacity
    if symbol.endswith("-open"):
        m["line"] = {"width": 1.6, "color": color}
    return m


def build_verification_figure(
    series_entries: list[tuple[str, pd.DataFrame]],
    obs_col: str,
    model_col: str,
    var_label: str,
    units: str,
    is_dir: bool,
    plot_type: str,
    x_axis_mode: str,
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
    marker_symbol: str = "circle",
    show_grid: bool = True,
    y_min: float | None = None,
    y_max: float | None = None,
    drilldown_target: dict | None = None,
) -> go.Figure:
    """Builds a customizable multi-model / multi-region comparison figure across Valid Date or Forecast Hour."""
    fig = go.Figure()

    non_empty = [
        (lbl, d) for lbl, d in series_entries
        if not d.empty and obs_col in d.columns and model_col in d.columns
    ]
    if not non_empty:
        fig.update_layout(
            autosize=True,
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

    if x_axis_mode == "fcst_hr" and plot_type == "time_series":
        non_empty_fhr = [(lbl, d.dropna(subset=["fcst_hr_bin"])) for lbl, d in non_empty]
        non_empty_fhr = [(lbl, d) for lbl, d in non_empty_fhr if not d.empty]
        if not non_empty_fhr:
            fig.update_layout(
                autosize=True,
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(color="#111827"),
                annotations=[dict(
                    text="No forecast hour (`fcst_hr` / `init_time`) metadata found in the selected matchup dataset.",
                    x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                    font=dict(color="#4b5563", size=14),
                )],
                margin=dict(l=60, r=30, t=60, b=60),
            )
            return fig
        non_empty = non_empty_fhr

    all_t_min = min(d["frame_time"].min() for _, d in non_empty).strftime("%d %b %Y %HZ")
    all_t_max = max(d["frame_time"].max() for _, d in non_empty).strftime("%d %b %Y %HZ")
    metric_label = dict((o["value"], o["label"]) for o in METRIC_OPTIONS).get(metric_key, metric_key.upper())

    axis_tag = "by Forecast Hour" if (plot_type == "time_series" and x_axis_mode == "fcst_hr") else "Multi-Region / Model Comparison"
    main_title = custom_title.strip() if custom_title and custom_title.strip() else f"{metric_label} — {axis_tag}"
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
                marker=_build_marker_dict(marker_size, marker_symbol, color, opacity=0.45),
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
        group_col = "fcst_hr_bin" if x_axis_mode == "fcst_hr" else "frame_time"
        all_fhrs: set[int] = set()

        for i, (label, df) in enumerate(non_empty):
            color = TRACE_PALETTE[i % len(TRACE_PALETTE)]
            mk_dict = _build_marker_dict(marker_size, marker_symbol, color)
            x_vals, me_vals, rmse_vals, single_vals = [], [], [], []
            for gx, grp in df.groupby(group_col, sort=True):
                if pd.isna(gx):
                    continue
                x_item = int(gx) if x_axis_mode == "fcst_hr" else gx
                if x_axis_mode == "fcst_hr":
                    all_fhrs.add(x_item)
                obs = grp[obs_col].to_numpy(dtype=float)
                mod = grp[model_col].to_numpy(dtype=float)
                x_vals.append(x_item)
                if metric_key == "me_rmse":
                    me_vals.append(_compute_stat_value(obs, mod, is_dir, "mean"))
                    rmse_vals.append(_compute_stat_value(obs, mod, is_dir, "rmse"))
                else:
                    single_vals.append(_compute_stat_value(obs, mod, is_dir, metric_key))

            if metric_key == "me_rmse":
                fig.add_trace(go.Scatter(
                    x=x_vals, y=me_vals, mode="lines+markers",
                    name=f"ME — {label}",
                    line=dict(color=color, width=line_width),
                    marker=mk_dict,
                ))
                fig.add_trace(go.Scatter(
                    x=x_vals, y=rmse_vals, mode="lines+markers",
                    name=f"RMSE — {label}",
                    line=dict(color=color, width=line_width, dash="dashdot"),
                    marker=mk_dict,
                ))
            else:
                fig.add_trace(go.Scatter(
                    x=x_vals, y=single_vals, mode="lines+markers",
                    name=f"{metric_key.upper()} — {label}",
                    line=dict(color=color, width=line_width),
                    marker=mk_dict,
                ))

        if metric_key in ("me_rmse", "mean", "bias", "corr"):
            fig.add_hline(y=0, line_dash="dash", line_color="#4b5563", line_width=1)

        # Highlight the active drill-down vertical slice on the line chart
        if drilldown_target and drilldown_target.get("mode") == x_axis_mode:
            vx = (
                int(drilldown_target["fhr"])
                if x_axis_mode == "fcst_hr" and drilldown_target.get("fhr") is not None
                else pd.to_datetime(drilldown_target["time_iso"])
                if drilldown_target.get("time_iso")
                else None
            )
            if vx is not None:
                fig.add_vline(x=vx, line_dash="dot", line_color="#d97706", line_width=2.2)

        if x_axis_mode == "fcst_hr":
            default_xlab = "Forecast Hour (Lead Time)"
            sorted_fhrs = sorted(all_fhrs)
            if sorted_fhrs and len(sorted_fhrs) <= 25:
                fig.update_xaxes(
                    tickmode="array",
                    tickvals=sorted_fhrs,
                    ticktext=[f"F{h:03d}" for h in sorted_fhrs],
                )
            else:
                fig.update_xaxes(ticksuffix="h")
        else:
            default_xlab = "Valid Date"
            fig.update_xaxes(tickformat="%HZ %m/%d")

        if metric_key == "me_rmse":
            default_ylab = f"{var_label} ({units})"
        else:
            y_unit = "" if metric_key in ("corr", "count", "scatter_index") else f" ({units})"
            default_ylab = f"{metric_label}{y_unit}"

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
        clickmode="event",
    )
    return fig


def slice_series_for_drilldown(
    series_entries: list[tuple[str, pd.DataFrame]],
    drilldown_target: dict,
    obs_col: str,
    model_col: str,
) -> list[tuple[str, int, pd.DataFrame]]:
    """Slices each plotted series down to the single clicked Valid Date or Forecast Hour bin."""
    mode = drilldown_target.get("mode", "valid_time")
    out: list[tuple[str, int, pd.DataFrame]] = []

    for idx, (label, df) in enumerate(series_entries):
        if df.empty or obs_col not in df.columns or model_col not in df.columns:
            continue
        if mode == "fcst_hr" and drilldown_target.get("fhr") is not None:
            sub = df[df["fcst_hr_bin"] == int(drilldown_target["fhr"])]
        elif drilldown_target.get("time_iso"):
            t_dt = pd.to_datetime(drilldown_target["time_iso"])
            sub = df[df["frame_time"] == t_dt]
        else:
            continue

        if sub.empty:
            continue
        valid_mask = np.isfinite(sub[obs_col].to_numpy(dtype=float)) & np.isfinite(sub[model_col].to_numpy(dtype=float))
        sub_valid = sub.loc[valid_mask]
        if not sub_valid.empty:
            out.append((label, idx, sub_valid))

    return out


def build_drilldown_figure(
    sliced_entries: list[tuple[str, int, pd.DataFrame]],
    obs_col: str,
    model_col: str,
    var_label: str,
    units: str,
    is_dir: bool,
    view_mode: str,
    color_mode: str,
    bin_title: str,
    highlighted_buoy: dict | None = None,
) -> tuple[go.Figure, list[dict]]:
    """Builds the drill-down scatter / histogram / error-vs-time figure plus top |error| outlier rows."""
    if not sliced_entries:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(color="#111827"),
            annotations=[dict(
                text=f"No finite matchup pairs found in {bin_title} for the selected series.",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                font=dict(color="#4b5563", size=13),
            )],
            margin=dict(l=55, r=25, t=45, b=45),
        )
        return empty_fig, []

    # Prepare enriched arrays per series and gather top outliers
    prepared = []
    all_obs_min, all_obs_max = np.inf, -np.inf
    all_abs_err = []
    outlier_rows: list[dict] = []

    for label, s_idx, sub in sliced_entries:
        obs = sub[obs_col].to_numpy(dtype=float)
        mod = sub[model_col].to_numpy(dtype=float)
        err = mod - obs
        if is_dir:
            err = ((err + 180.0) % 360.0) - 180.0

        all_obs_min = min(all_obs_min, float(np.min(obs)), float(np.min(mod)))
        all_obs_max = max(all_obs_max, float(np.max(obs)), float(np.max(mod)))
        all_abs_err.append(np.abs(err))

        lats = sub["latitude"].to_numpy(dtype=float)
        lons = sub["longitude"].to_numpy(dtype=float)
        bids = sub["buoy_id"].astype(str).to_numpy()
        frame_lbls = sub["time_label"].astype(str).to_numpy()
        exact_times = pd.to_datetime(sub["time"])
        exact_strs = exact_times.dt.strftime("%Y-%m-%d %H:%M:%SZ").to_numpy()
        epoch_hrs = (exact_times.astype("int64") / 1e9 / 3600.0).to_numpy(dtype=float)
        fhrs_raw = sub["fcst_hr_bin"].to_numpy()
        fhr_strs = np.array([f"F{int(h):03d}" if pd.notna(h) else "F---" for h in fhrs_raw], dtype=object)

        obs_strs = np.array([f"{v:.2f}" for v in obs], dtype=object)
        mod_strs = np.array([f"{v:.2f}" for v in mod], dtype=object)
        err_strs = np.array([f"{v:+.2f}" for v in err], dtype=object)
        lat_strs = np.array([f"{v:.2f}" for v in lats], dtype=object)
        lon_strs = np.array([f"{v:.2f}" for v in lons], dtype=object)
        lbl_arr = np.full(len(sub), label, dtype=object)

        cdata = np.column_stack([
            bids, frame_lbls, exact_strs, lat_strs, lon_strs,
            obs_strs, mod_strs, err_strs, lbl_arr, fhr_strs, lats, lons,
        ])
        prepared.append((label, s_idx, obs, mod, err, exact_times, epoch_hrs, lats, lons, bids, frame_lbls, cdata))

        # Keep top outliers from this series
        top_k = np.argsort(np.abs(err))[::-1][:8]
        for k in top_k:
            outlier_rows.append({
                "abs_err": float(abs(err[k])),
                "series": label,
                "buoy_id": str(bids[k]),
                "exact_time": str(exact_strs[k]),
                "time_label": str(frame_lbls[k]),
                "fhr": str(fhr_strs[k]),
                "lat": float(lats[k]),
                "lon": float(lons[k]),
                "obs": str(obs_strs[k]),
                "mod": str(mod_strs[k]),
                "bias": str(err_strs[k]),
            })

    outlier_rows.sort(key=lambda r: r["abs_err"], reverse=True)
    top_outliers = outlier_rows[:6]

    concat_abs = np.concatenate(all_abs_err) if all_abs_err else np.array([1.0])
    bmax = float(np.nanpercentile(concat_abs, 96)) if concat_abs.size else 1.0
    if bmax <= 0:
        bmax = 1.0

    total_pts = int(sum(len(p[2]) for p in prepared))
    point_hover = (
        "<b>%{customdata[8]} — Buoy %{customdata[0]}</b><br>"
        "Exact Time: %{customdata[2]} (%{customdata[9]})<br>"
        "Lat: %{customdata[3]}°, Lon: %{customdata[4]}°<br>"
        f"Obs: %{{customdata[5]}} {units}  |  Model: %{{customdata[6]}} {units}<br>"
        f"<b>Error (Model − Obs): %{{customdata[7]}} {units}</b><br>"
        "<i>Click dot to pin & highlight buoy on map</i><extra></extra>"
    )

    if view_mode == "scatter_hist":
        fig = make_subplots(
            rows=1, cols=2, column_widths=[0.50, 0.50], horizontal_spacing=0.11,
            subplot_titles=(
                f"1:1 Obs vs. Model ({total_pts:,} matchups — click dot to map)",
                f"Error Histogram (Model − Obs) ({units})",
            ),
        )
    elif view_mode == "scatter_time":
        fig = make_subplots(
            rows=1, cols=2, column_widths=[0.46, 0.54], horizontal_spacing=0.11,
            subplot_titles=(
                f"1:1 Obs vs. Model ({total_pts:,} matchups)",
                f"Individual Matchup Error vs. Exact UTC Time ({units})",
            ),
        )
    elif view_mode == "scatter_only":
        fig = make_subplots(
            rows=1, cols=1,
            subplot_titles=(f"1:1 Obs vs. Model — {bin_title} ({total_pts:,} matchups)",),
        )
    else:
        fig = make_subplots(
            rows=1, cols=1,
            subplot_titles=(f"Error Histogram (Model − Obs) — {bin_title} ({total_pts:,} matchups)",),
        )

    def _scatter_marker(idx: int, s_idx: int, err_arr: np.ndarray, epoch_hrs: np.ndarray, lats: np.ndarray, show_cb: bool) -> dict:
        s_color = TRACE_PALETTE[s_idx % len(TRACE_PALETTE)]
        cb_x = 0.43 if view_mode in ("scatter_hist", "scatter_time") else 1.01
        if color_mode == "bias":
            mk = dict(
                size=7, opacity=0.82, color=err_arr, colorscale="RdBu_r",
                cmin=-bmax, cmax=bmax, cmid=0.0,
                line=dict(width=0.6, color="#0f172a"),
            )
            if show_cb:
                mk["colorbar"] = dict(
                    title=dict(text=f"Error ({units})", font=dict(size=10)),
                    thickness=11, len=0.82, x=cb_x, tickfont=dict(size=9),
                )
            return mk
        if color_mode == "lat":
            mk = dict(
                size=7, opacity=0.82, color=np.abs(lats), colorscale="Plasma",
                cmin=0, cmax=80, line=dict(width=0.6, color="#0f172a"),
            )
            if show_cb:
                mk["colorbar"] = dict(
                    title=dict(text="|Lat| (°)", font=dict(size=10)),
                    thickness=11, len=0.82, x=cb_x, tickfont=dict(size=9),
                )
            return mk
        if color_mode == "time":
            t_rel = epoch_hrs - min(float(np.min(p[6])) for p in prepared)
            mk = dict(
                size=7, opacity=0.82, color=t_rel, colorscale="Viridis",
                line=dict(width=0.6, color="#0f172a"),
            )
            if show_cb:
                mk["colorbar"] = dict(
                    title=dict(text="+Hours", font=dict(size=10)),
                    thickness=11, len=0.82, x=cb_x, tickfont=dict(size=9),
                )
            return mk
        return dict(size=7, opacity=0.72, color=s_color, line=dict(width=0.5, color="#0f172a"))

    # Add 1:1 Scatter traces (Col 1)
    if view_mode in ("scatter_hist", "scatter_time", "scatter_only"):
        for idx, (label, s_idx, obs, mod, err, exact_times, epoch_hrs, lats, lons, bids, frame_lbls, cdata) in enumerate(prepared):
            fig.add_trace(
                go.Scatter(
                    x=obs, y=mod, mode="markers",
                    name=label,
                    legendgroup=label,
                    showlegend=(color_mode == "series" or view_mode == "scatter_only"),
                    customdata=cdata,
                    marker=_scatter_marker(idx, s_idx, err, epoch_hrs, lats, show_cb=(idx == 0)),
                    hovertemplate=point_hover,
                ),
                row=1, col=1,
            )
        if np.isfinite(all_obs_min) and np.isfinite(all_obs_max):
            fig.add_trace(
                go.Scatter(
                    x=[all_obs_min, all_obs_max], y=[all_obs_min, all_obs_max],
                    mode="lines", name="1:1 Line", showlegend=False,
                    line=dict(color="#111827", width=1.5, dash="dash"),
                    hoverinfo="skip",
                ),
                row=1, col=1,
            )

        # Circle the currently pinned buoy inside the 1:1 scatter plot
        if highlighted_buoy:
            hb_id = str(highlighted_buoy.get("buoy_id", ""))
            hb_tlbl = str(highlighted_buoy.get("time_label", ""))
            hx, hy = [], []
            for _, _, obs, mod, _, _, _, _, _, bids, frame_lbls, _ in prepared:
                mask = (bids == hb_id) & (frame_lbls == hb_tlbl)
                if np.any(mask):
                    hx.extend(obs[mask].tolist())
                    hy.extend(mod[mask].tolist())
            if hx:
                fig.add_trace(
                    go.Scatter(
                        x=hx, y=hy, mode="markers",
                        name=f"Pinned: {hb_id}", showlegend=True,
                        marker=dict(symbol="circle-open", size=16, color="#d97706", line=dict(width=3, color="#d97706")),
                        hoverinfo="skip",
                    ),
                    row=1, col=1,
                )

        fig.update_xaxes(title_text=f"Observed {var_label} ({units})", row=1, col=1)
        fig.update_yaxes(title_text=f"Model {var_label} ({units})", row=1, col=1)

    # Add Histogram traces
    if view_mode in ("scatter_hist", "hist_only"):
        h_col = 2 if view_mode == "scatter_hist" else 1
        for label, s_idx, obs, mod, err, *_ in prepared:
            s_color = TRACE_PALETTE[s_idx % len(TRACE_PALETTE)]
            me_val = float(np.mean(err))
            rmse_val = float(np.sqrt(np.mean(err ** 2)))
            fig.add_trace(
                go.Histogram(
                    x=err, nbinsx=32,
                    name=f"{label} (ME {me_val:+.2f}, RMSE {rmse_val:.2f})",
                    legendgroup=label,
                    opacity=0.58 if len(prepared) > 1 else 0.88,
                    marker=dict(color=s_color, line=dict(color="#0f172a", width=0.4)),
                ),
                row=1, col=h_col,
            )
            fig.add_vline(x=me_val, line_dash="dot", line_color=s_color, line_width=1.6, row=1, col=h_col)

        fig.add_vline(x=0, line_dash="dash", line_color="#111827", line_width=1.5, row=1, col=h_col)
        if len(prepared) > 1:
            fig.update_layout(barmode="overlay")
        fig.update_xaxes(title_text=f"Error (Model − Obs) ({units})", row=1, col=h_col)
        fig.update_yaxes(title_text="Matchup Count", row=1, col=h_col)

    # Add Error vs. Exact Time traces (Col 2)
    if view_mode == "scatter_time":
        for idx, (label, s_idx, obs, mod, err, exact_times, epoch_hrs, lats, lons, bids, frame_lbls, cdata) in enumerate(prepared):
            s_color = TRACE_PALETTE[s_idx % len(TRACE_PALETTE)]
            fig.add_trace(
                go.Scatter(
                    x=exact_times, y=err, mode="markers",
                    name=label, legendgroup=label,
                    showlegend=True,
                    customdata=cdata,
                    marker=dict(
                        size=7,
                        opacity=0.80,
                        color=err if color_mode == "bias" else s_color,
                        colorscale="RdBu_r" if color_mode == "bias" else None,
                        cmin=-bmax if color_mode == "bias" else None,
                        cmax=bmax if color_mode == "bias" else None,
                        cmid=0.0 if color_mode == "bias" else None,
                        line=dict(width=0.5, color="#0f172a"),
                    ),
                    hovertemplate=point_hover,
                ),
                row=1, col=2,
            )
        fig.add_hline(y=0, line_dash="dash", line_color="#111827", line_width=1.4, row=1, col=2)
        fig.update_xaxes(title_text="Exact Observation Time (UTC)", row=1, col=2)
        fig.update_yaxes(title_text=f"Error (Model − Obs) ({units})", row=1, col=2)

    fig.update_xaxes(showgrid=True, gridcolor="#e5e7eb", linecolor="#6b7280", mirror=True)
    fig.update_yaxes(showgrid=True, gridcolor="#e5e7eb", linecolor="#6b7280", mirror=True)
    fig.update_layout(
        autosize=True,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#111827", size=11),
        margin=dict(l=58, r=28, t=42, b=52),
        legend=dict(
            orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5,
            bgcolor="#f8fafc", bordercolor="#cbd5e1", borderwidth=1, font=dict(size=10),
        ),
        hovermode="closest",
        clickmode="event",
    )
    return fig, top_outliers


def generate_reproducible_script(
    experiment_spec: dict,
) -> str:
    """Generates a standalone Python script reproducing the verification plot and any active point drill-down."""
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

PALETTE = ["#111827", "#1d4ed8", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2", "#be123c", "#4f46e5", "#0f766e"]

MPL_MARKERS = {{
    "circle": ("o", False),
    "square": ("s", False),
    "diamond": ("D", False),
    "triangle-up": ("^", False),
    "triangle-down": ("v", False),
    "cross": ("P", False),
    "x": ("X", False),
    "star": ("*", False),
    "pentagon": ("p", False),
    "hexagon": ("h", False),
    "circle-open": ("o", True),
    "square-open": ("s", True),
}}


def load_matchup(path: str, obs_col: str, model_col: str, freq: str, fhr_bin_hours: float = 6.0) -> pd.DataFrame:
    resolved = os.path.expanduser(os.path.expandvars(path))
    ds = xr.open_zarr(resolved) if resolved.endswith(".zarr") else xr.open_dataset(resolved)
    id_col = next((c for c in ["buoy_id", "platform_id", "lstn"] if c in ds), None)
    obs_type_col = next((c for c in ["obs_type", "platform_type", "buoy_type"] if c in ds), None)
    fhr_col = "fcst_hr" if "fcst_hr" in ds else None
    init_col = "init_time" if "init_time" in ds else None
    keep = [c for c in ["latitude", "longitude", "time", id_col, obs_type_col, fhr_col, init_col, obs_col, model_col] if c and c in ds]
    df = ds[keep].compute().to_dataframe().reset_index()

    df["buoy_id"] = df[id_col].apply(lambda x: x.decode("utf-8", "ignore").strip() if isinstance(x, (bytes, bytearray)) else str(x).strip()) if id_col else "SOFAR"
    df["obs_type"] = df[obs_type_col].apply(lambda x: x.decode("utf-8", "ignore").strip() if isinstance(x, (bytes, bytearray)) else str(x).strip()) if obs_type_col else "SOFAR Spotter"
    df["time"] = pd.to_datetime(df["time"], unit="s") if np.issubdtype(df["time"].dtype, np.number) else pd.to_datetime(df["time"])
    df = df.dropna(subset=["latitude", "longitude", "time"])
    df["longitude"] = ((df["longitude"].astype(float) + 180.0) % 360.0) - 180.0
    df["frame_time"] = df["time"].dt.floor(freq)
    df["valid_hour"] = df["frame_time"].dt.hour

    if fhr_col:
        raw_fhr = pd.to_numeric(df[fhr_col], errors="coerce")
        df["fcst_hr_bin"] = (np.round(raw_fhr / fhr_bin_hours) * fhr_bin_hours).round().astype("Int64")
    elif init_col:
        init_dt = pd.to_datetime(df[init_col], unit="s") if np.issubdtype(df[init_col].dtype, np.number) else pd.to_datetime(df[init_col])
        raw_fhr = (df["time"] - init_dt).dt.total_seconds() / 3600.0
        df["fcst_hr_bin"] = (np.round(raw_fhr / fhr_bin_hours) * fhr_bin_hours).round().astype("Int64")
    else:
        df["fcst_hr_bin"] = pd.Series([pd.NA] * len(df), dtype="Int64")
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
    x_axis_mode = spec.get("x_axis_mode", "valid_time")
    freq = spec["frame_freq"]
    m_char, is_hollow = MPL_MARKERS.get(spec.get("marker_symbol", "circle"), ("o", False))

    fig_w = float(spec.get("fig_width_in", 11.0))
    fig_h = float(spec.get("fig_height_in", 5.2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)

    idx = 0
    all_fhrs = set()
    loaded_series = []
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
            m_face = "none" if is_hollow else color
            label = f"{{model_name}} | {{sel['label']}}"
            loaded_series.append((label, color, sub))
            idx += 1

            if plot_type == "scatter":
                ax.scatter(
                    sub[obs_col], sub[model_col],
                    s=spec["marker_size"] * 3, marker=m_char,
                    facecolors=m_face, edgecolors=color, alpha=0.5, label=label,
                )
            elif plot_type == "hist":
                err = (sub[model_col] - sub[obs_col]).dropna().to_numpy()
                if is_dir:
                    err = ((err + 180.0) % 360.0) - 180.0
                ax.hist(err, bins=40, alpha=0.55, color=color, label=label)
            else:
                group_col = "fcst_hr_bin" if x_axis_mode == "fcst_hr" else "frame_time"
                x_vals, me_vals, rmse_vals, single_vals = [], [], [], []
                for gx, grp in sub.groupby(group_col, sort=True):
                    if pd.isna(gx):
                        continue
                    x_item = int(gx) if x_axis_mode == "fcst_hr" else gx
                    if x_axis_mode == "fcst_hr":
                        all_fhrs.add(x_item)
                    o, m = grp[obs_col].to_numpy(dtype=float), grp[model_col].to_numpy(dtype=float)
                    x_vals.append(x_item)
                    if metric_key == "me_rmse":
                        me_vals.append(compute_stat(o, m, is_dir, "mean"))
                        rmse_vals.append(compute_stat(o, m, is_dir, "rmse"))
                    else:
                        single_vals.append(compute_stat(o, m, is_dir, metric_key))
                if metric_key == "me_rmse":
                    ax.plot(
                        x_vals, me_vals, linestyle="-", marker=m_char, color=color,
                        markerfacecolor=m_face, markeredgecolor=color,
                        lw=spec["line_width"], ms=spec["marker_size"] * 0.65, label=f"ME — {{label}}",
                    )
                    ax.plot(
                        x_vals, rmse_vals, linestyle="-.", marker=m_char, color=color,
                        markerfacecolor=m_face, markeredgecolor=color,
                        lw=spec["line_width"], ms=spec["marker_size"] * 0.65, label=f"RMSE — {{label}}",
                    )
                else:
                    ax.plot(
                        x_vals, single_vals, linestyle="-", marker=m_char, color=color,
                        markerfacecolor=m_face, markeredgecolor=color,
                        lw=spec["line_width"], ms=spec["marker_size"] * 0.65, label=f"{{metric_key.upper()}} — {{label}}",
                    )

    if plot_type == "time_series" and metric_key in ("me_rmse", "mean", "bias", "corr"):
        ax.axhline(0, color="#4b5563", linestyle="--", linewidth=1)
    if plot_type == "hist":
        ax.axvline(0, color="#111827", linestyle="--", linewidth=1.5)

    default_xlab = "Forecast Hour (Lead Time)" if (plot_type == "time_series" and x_axis_mode == "fcst_hr") else "Valid Date"
    ax.set_title(spec["title"] or f"{{metric_key.upper()}} — {{spec['var_label']}}", fontweight="bold")
    ax.set_xlabel(spec["xlabel"] or default_xlab)
    ax.set_ylabel(spec["ylabel"] or f"{{spec['var_label']}} ({{spec['units']}})")

    if plot_type == "time_series" and x_axis_mode == "fcst_hr" and all_fhrs:
        sorted_fhrs = sorted(all_fhrs)
        if len(sorted_fhrs) <= 25:
            ax.set_xticks(sorted_fhrs)
            ax.set_xticklabels([f"F{{h:03d}}" for h in sorted_fhrs], rotation=30)
    elif plot_type == "time_series":
        fig.autofmt_xdate()

    if spec["show_grid"]:
        ax.grid(True, linestyle=":", alpha=0.6)
    if spec["y_min"] is not None or spec["y_max"] is not None:
        ax.set_ylim(spec["y_min"], spec["y_max"])
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    out_png = "recreated_sofar_plot.png"
    fig.savefig(out_png, dpi=200)
    print(f"Saved reproducible plot ({{fig_w:.1f}}x{{fig_h:.1f}} in) to {{out_png}}")

    # Optional drill-down scatter + error histogram export if active when exported
    dd = spec.get("drilldown_target")
    if dd and loaded_series:
        fig_dd, (ax_s, ax_h) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
        lo, hi = np.inf, -np.inf
        has_dd = False
        for label, color, sub in loaded_series:
            if dd.get("mode") == "fcst_hr" and dd.get("fhr") is not None:
                sbin = sub[sub["fcst_hr_bin"] == int(dd["fhr"])]
            elif dd.get("time_iso"):
                sbin = sub[sub["frame_time"] == pd.to_datetime(dd["time_iso"])]
            else:
                continue
            o = sbin[obs_col].to_numpy(dtype=float)
            m = sbin[model_col].to_numpy(dtype=float)
            v = np.isfinite(o) & np.isfinite(m)
            if not np.any(v):
                continue
            has_dd = True
            o, m = o[v], m[v]
            e = m - o
            if is_dir:
                e = ((e + 180.0) % 360.0) - 180.0
            lo, hi = min(lo, float(o.min()), float(m.min())), max(hi, float(o.max()), float(m.max()))
            ax_s.scatter(o, m, s=22, alpha=0.65, color=color, label=label)
            ax_h.hist(e, bins=30, alpha=0.55, color=color, label=f"{{label}} (ME {{e.mean():+.2f}})")
        if has_dd:
            ax_s.plot([lo, hi], [lo, hi], "--", color="#111827", lw=1.3)
            ax_h.axvline(0, color="#111827", linestyle="--", lw=1.3)
            ax_s.set_xlabel(f"Observed {{spec['var_label']}} ({{spec['units']}})")
            ax_s.set_ylabel(f"Model {{spec['var_label']}} ({{spec['units']}})")
            ax_h.set_xlabel(f"Error (Model - Obs) ({{spec['units']}})")
            ax_h.set_ylabel("Matchup Count")
            ax_s.grid(True, linestyle=":", alpha=0.6)
            ax_h.grid(True, linestyle=":", alpha=0.6)
            ax_h.legend(loc="best", fontsize=8)
            fig_dd.suptitle(f"Point Drill-Down — {{dd.get('display', '')}}", fontweight="bold")
            plt.tight_layout()
            dd_png = "recreated_sofar_drilldown.png"
            fig_dd.savefig(dd_png, dpi=200)
            print(f"Saved reproducible drill-down plot to {{dd_png}}")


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


def _resolve_active_frame_index(
    frame_labels: list[str],
    raw_time_labels: list[str],
    target_time: dict | None,
) -> int:
    """Finds the best-matching animation frame index for a clicked time-series or drill-down point."""
    if not target_time or not frame_labels:
        return 0

    mode = target_time.get("mode", "valid_time")
    t_lbl = target_time.get("time_label", "")
    fhr_tag = target_time.get("fhr_tag", "")

    if mode == "fcst_hr" and fhr_tag:
        for i, lbl in enumerate(frame_labels):
            if fhr_tag in lbl:
                return i

    if t_lbl:
        for i, r_lbl in enumerate(raw_time_labels):
            if r_lbl == t_lbl:
                return i
        for i, lbl in enumerate(frame_labels):
            if lbl == t_lbl or lbl.startswith(t_lbl):
                return i

    return 0


def build_animated_map(
    df: pd.DataFrame,
    model_label: str,
    selected_var: str,
    init_label: str = "None",
    grid_frames: list[tuple[str, int, pd.DataFrame]] | None = None,
    grid_var_label: str = "",
    grid_units: str = "",
    target_time: dict | None = None,
    highlighted_buoy: dict | None = None,
) -> go.Figure:
    _, default_label, default_units, obs_col, model_col, is_dir = GRIB_CANDIDATES.get(
        selected_var, ([selected_var], selected_var.upper(), "", f"obs_{selected_var}", f"model_{selected_var}", False)
    )
    var_label = grid_var_label or default_label
    units = grid_units or default_units

    # If a specific drill-down buoy is pinned, prefer its valid frame timestamp
    effective_target = target_time
    if highlighted_buoy and highlighted_buoy.get("time_label"):
        effective_target = {"mode": "valid_time", "time_label": highlighted_buoy["time_label"], "fhr_tag": ""}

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
        raw_labels = [lbl for lbl, _, _ in grid_frames]
        active_idx = _resolve_active_frame_index(frame_labels, raw_labels, effective_target)

        vmin = float(np.nanpercentile(grid_frames[0][2]["val"], 2))
        vmax = float(np.nanpercentile(grid_frames[0][2]["val"], 98))
        init_raw_label, _, init_grid = grid_frames[active_idx]
        init_buoy = df[df["time_label"] == init_raw_label]
        init_bias, init_cdata = _compute_buoy_bias_and_customdata(init_buoy, obs_col, model_col, is_dir)

        fig = go.Figure(
            data=[
                go.Scattergeo(
                    lat=init_grid["lat"], lon=init_grid["lon"], mode="markers",
                    name=f"{model_label} {var_label}", hoverinfo="skip",
                    marker=dict(
                        symbol="square", size=5, opacity=0.6, color=init_grid["val"],
                        colorscale="Viridis", cmin=vmin, cmax=vmax,
                        colorbar=dict(
                            title=dict(text=f"{var_label} ({units})", font=dict(color="#f1f5f9", size=11)),
                            tickfont=dict(color="#cbd5e1", size=10),
                            thickness=14, len=0.65, x=0.98,
                        ),
                    ),
                ),
                go.Scattergeo(
                    lat=init_buoy["latitude"], lon=init_buoy["longitude"], mode="markers",
                    name=f"{model_label} Buoys", customdata=init_cdata,
                    marker={**buoy_marker_style, "color": init_bias},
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
                layout=go.Layout(title=dict(text=f"Map Model: {model_label} (Init {init_label})  |  Valid: {display_label}  |  {len(sub):,} active buoys")),
            ))
        fig.frames = frames
        initial_title = f"Map Model: {model_label} (Init {init_label})  |  Valid: {frame_labels[active_idx]}  |  {len(init_buoy):,} active buoys"
    else:
        frame_labels = df["time_label"].unique().tolist()
        active_idx = _resolve_active_frame_index(frame_labels, frame_labels, effective_target)
        init_buoy = df[df["time_label"] == frame_labels[active_idx]] if frame_labels else df
        init_bias, init_cdata = _compute_buoy_bias_and_customdata(init_buoy, obs_col, model_col, is_dir)
        fig = go.Figure(data=[
            go.Scattergeo(
                lat=init_buoy["latitude"], lon=init_buoy["longitude"], mode="markers",
                name=f"{model_label} Buoys", customdata=init_cdata,
                marker={**buoy_marker_style, "color": init_bias},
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
                layout=go.Layout(title=dict(text=f"Map Model: {model_label}  |  Buoys: {t_label}  ({len(sub):,} active)")),
            ))
        fig.frames = frames
        initial_title = f"Map Model: {model_label}  |  Buoys: {frame_labels[active_idx] if frame_labels else 'N/A'}  ({len(init_buoy):,} active)"

    # Static overlay target ring for a buoy clicked inside the drill-down scatter/time plot
    if highlighted_buoy and highlighted_buoy.get("lat") is not None and highlighted_buoy.get("lon") is not None:
        fig.add_trace(
            go.Scattergeo(
                lat=[float(highlighted_buoy["lat"])],
                lon=[float(highlighted_buoy["lon"])],
                mode="markers+text",
                name="Pinned Drill-Down Buoy",
                text=[f"  ★ {highlighted_buoy['buoy_id']} ({highlighted_buoy.get('bias_str', '')} {units})"],
                textposition="middle right",
                textfont=dict(color="#fde047", size=12),
                marker=dict(
                    symbol="circle-open",
                    size=21,
                    color="#fde047",
                    line=dict(width=3.5, color="#fde047"),
                ),
                hoverinfo="skip",
            )
        )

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
            active=active_idx, x=0.16, y=0.04, len=0.81, pad=dict(t=10, b=10),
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
        binned, full = load_buoy_frames(
            info["matchup_path"], config_dir, var_keys=var_keys,
            freq=frame_freq, fhr_bin_hours=float(step_hours),
        )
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
            "backgroundColor": "#e2e8f0", "minHeight": "100vh", "width": "100vw",
            "margin": "0", "padding": "0", "display": "flex", "flexDirection": "column",
            "overflowX": "hidden", "fontFamily": "Inter, system-ui, sans-serif",
        },
        children=[
            dcc.Store(id="lasso-region-store", data=None),
            dcc.Store(id="saved-selections-store", data=[]),
            dcc.Store(id="plot-size-store", data={"width": 1100, "height": 460}),
            dcc.Store(id="map-target-time-store", data=None),
            dcc.Store(id="drilldown-target-store", data=None),
            dcc.Store(id="highlighted-buoy-store", data=None),
            dcc.Download(id="download-script"),
            html.Div(id="resizer-init-sink", style={"display": "none"}),
            html.Div(id="map-animate-sink", style={"display": "none"}),

            # Header banner
            html.Div(
                id="header-banner",
                style={
                    "backgroundColor": "#17304d", "color": "#ffffff", "textAlign": "center",
                    "padding": "10px 16px", "fontSize": "22px", "fontWeight": "800", "letterSpacing": "0.5px",
                },
                children=f"SOFAR Spotter Buoy Evaluation App — {GRIB_CANDIDATES.get(var_keys[0], ([], var_keys[0].upper()))[1]}",
            ),

            # Row 1: Plot Type, X-Axis Mode, Metric, Plot Models (multi), Variable
            html.Div(style=bar_row_style, children=[
                html.Span("Plot & Metric:", style=section_label_style),
                html.Span("Plot Type:", style=field_label_style),
                dcc.Dropdown(id="plot-type-dropdown", options=PLOT_TYPE_OPTIONS, value="time_series", clearable=False, style={"width": "155px", "fontSize": "13px"}),
                html.Span("X-Axis:", style=field_label_style),
                dcc.Dropdown(id="x-axis-dropdown", options=X_AXIS_OPTIONS, value="valid_time", clearable=False, style={"width": "145px", "fontSize": "13px"}),
                html.Span("Metric:", style=field_label_style),
                dcc.Dropdown(id="metric-dropdown", options=METRIC_OPTIONS, value="me_rmse", clearable=False, style={"width": "270px", "fontSize": "13px"}),
                html.Span("Plot Models:", style=field_label_style),
                dcc.Dropdown(id="model-dropdown", options=[{"label": m, "value": m} for m in model_names], value=[default_model], multi=True, clearable=False, style={"minWidth": "150px", "maxWidth": "320px", "fontSize": "13px"}),
                html.Span("Variable:", style=field_label_style),
                dcc.Dropdown(id="var-dropdown", options=var_options, value=var_keys[0], clearable=False, style={"width": "195px", "fontSize": "13px"}),
            ]),

            # Row 2: Date Range, Valid Hour, Forecast Hour, Independent Map Model & Map Init Time
            html.Div(style=bar_row_style, children=[
                html.Span("Date, Forecast & Map Controls:", style=section_label_style),
                html.Span("Date Range:", style=field_label_style),
                dcc.Dropdown(id="date-range-dropdown", options=DATE_RANGE_OPTIONS, value="all", clearable=False, style={"width": "130px", "fontSize": "13px"}),
                html.Span("Valid Hour:", style=field_label_style),
                dcc.Dropdown(id="valid-hour-dropdown", options=VALID_HOUR_OPTIONS, value="all", clearable=False, style={"width": "80px", "fontSize": "13px"}),
                html.Span("Forecast Hr Filter:", style=field_label_style),
                dcc.Dropdown(id="fcst-hour-dropdown", options=fhr_options, value="all", clearable=False, style={"width": "90px", "fontSize": "13px"}),
                html.Span("Map Model:", style={**field_label_style, "color": "#1d4ed8"}),
                dcc.Dropdown(
                    id="map-model-dropdown",
                    options=[{"label": m, "value": m} for m in model_names],
                    value=default_model,
                    clearable=False,
                    style={"width": "155px", "fontSize": "13px"},
                ),
                html.Span("Map Init Time:", style=field_label_style),
                dcc.Dropdown(id="init-time-dropdown", options=init_options, value=default_init, placeholder="None", clearable=True, style={"width": "170px", "fontSize": "12px"}),
                html.Span(
                    id="map-sync-status",
                    children="Click any time-series point to sync map & open drill-down",
                    style={
                        "backgroundColor": "#1e293b",
                        "color": "#38bdf8",
                        "padding": "4px 9px",
                        "borderRadius": "12px",
                        "fontSize": "11px",
                        "fontWeight": "600",
                    },
                ),
            ]),

            # Row 3: Observation Type, Region, Multi-Region Comparison & Export Script buttons
            html.Div(style=bar_row_style, children=[
                html.Span("Observation Type & Region:", style=section_label_style),
                dcc.Dropdown(id="obs-type-dropdown", options=obs_type_options, value=default_obs_type, clearable=False, style={"width": "155px", "fontSize": "12px"}),
                dcc.Dropdown(id="region-dropdown", options=REGION_OPTIONS, value="global", clearable=False, style={"width": "220px", "fontSize": "12px"}),
                dcc.Input(id="selection-label-input", type="text", placeholder="Optional label (e.g. North Atl)", style={"width": "195px", "padding": "5px 8px", "fontSize": "12px", "border": "1px solid #9ca3af", "borderRadius": "4px"}),
                html.Button("+ Add Current Selection to Plot", id="add-selection-btn", n_clicks=0, style={**btn_style, "backgroundColor": "#1d4ed8", "color": "#ffffff"}),
                html.Button("Clear All", id="clear-selections-btn", n_clicks=0, style={**btn_style, "backgroundColor": "#ffffff", "color": "#111827"}),
                html.Button("⬇ Export Reproducible Script (.py)", id="export-script-btn", n_clicks=0, style={**btn_style, "backgroundColor": "#059669", "color": "#ffffff"}),
            ]),

            # Active saved comparison badges
            html.Div(
                id="saved-selections-bar",
                children=render_saved_badges([]),
                style={"display": "flex", "flexWrap": "wrap", "gap": "8px", "padding": "5px 16px", "backgroundColor": "#f1f5f9", "borderBottom": "1px solid #cbd5e1", "fontSize": "12px", "minHeight": "28px", "alignItems": "center"},
            ),

            # Collapsible Plot Customization Panel
            html.Details(
                style={"backgroundColor": "#1e293b", "color": "#f1f5f9", "padding": "6px 16px", "fontSize": "12px", "borderBottom": "1px solid #334155"},
                children=[
                    html.Summary("🎨 Customize Plot Title, Axes, Lines, Markers, Dimensions & Styling", style={"cursor": "pointer", "color": "#38bdf8", "fontWeight": "600", "userSelect": "none"}),
                    html.Div(
                        style={"display": "flex", "flexWrap": "wrap", "gap": "12px", "padding": "8px 0", "alignItems": "flex-end"},
                        children=[
                            html.Div([html.Label("Custom Title", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-title", type="text", placeholder="Auto", style={"width": "200px", "padding": "4px"})]),
                            html.Div([html.Label("Subtitle", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-subtitle", type="text", placeholder="Auto", style={"width": "225px", "padding": "4px"})]),
                            html.Div([html.Label("X-Axis Label", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-xlabel", type="text", placeholder="Auto", style={"width": "135px", "padding": "4px"})]),
                            html.Div([html.Label("Y-Axis Label", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ylabel", type="text", placeholder="Auto", style={"width": "135px", "padding": "4px"})]),
                            html.Div([html.Label("Line Width", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-lw", type="number", value=1.8, step=0.2, min=0.5, max=6, style={"width": "68px", "padding": "4px"})]),
                            html.Div([html.Label("Marker Size", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ms", type="number", value=6, step=1, min=0, max=18, style={"width": "68px", "padding": "4px"})]),
                            html.Div([
                                html.Label("Marker Type", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}),
                                dcc.Dropdown(
                                    id="custom-marker-symbol",
                                    options=MARKER_SYMBOL_OPTIONS,
                                    value="circle",
                                    clearable=False,
                                    style={"width": "155px", "color": "#0f172a", "fontSize": "12px"},
                                ),
                            ]),
                            html.Div([html.Label("Y Min", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ymin", type="number", placeholder="Auto", style={"width": "72px", "padding": "4px"})]),
                            html.Div([html.Label("Y Max", style={"display": "block", "fontSize": "10px", "color": "#94a3b8"}), dcc.Input(id="custom-ymax", type="number", placeholder="Auto", style={"width": "72px", "padding": "4px"})]),
                            dcc.Checklist(id="custom-grid", options=[{"label": " Show Grid", "value": "grid"}], value=["grid"], style={"paddingBottom": "5px"}),
                        ],
                    ),
                ],
            ),

            # Workspace wrapper allowing free horizontal & vertical corner-drag resizing
            html.Div(
                style={
                    "padding": "10px 16px 14px 16px",
                    "backgroundColor": "#cbd5e1",
                    "borderBottom": "2px solid #94a3b8",
                    "overflowX": "auto",
                },
                children=[
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "space-between",
                            "marginBottom": "6px",
                            "fontSize": "11px",
                            "color": "#334155",
                        },
                        children=[
                            html.Span(
                                "Tip: Click any point on the Line Series to open its Scatter + Error Histogram drill-down and jump the map to that time. Drag (↘) to resize.",
                                style={"fontWeight": "500"},
                            ),
                            html.Div(
                                style={"display": "flex", "alignItems": "center", "gap": "8px"},
                                children=[
                                    html.Span(
                                        id="plot-size-readout",
                                        style={
                                            "backgroundColor": "#1e293b",
                                            "color": "#38bdf8",
                                            "padding": "2px 8px",
                                            "borderRadius": "4px",
                                            "fontFamily": "monospace",
                                            "fontWeight": "700",
                                        },
                                    ),
                                    html.Button(
                                        "Reset Plot Size",
                                        id="reset-plot-size-btn",
                                        n_clicks=0,
                                        style={
                                            "padding": "2px 8px",
                                            "fontSize": "11px",
                                            "fontWeight": "600",
                                            "borderRadius": "4px",
                                            "border": "1px solid #475569",
                                            "backgroundColor": "#f8fafc",
                                            "color": "#0f172a",
                                            "cursor": "pointer",
                                        },
                                    ),
                                ],
                            ),
                        ],
                    ),

                    html.Div(
                        id="verification-plot-box",
                        style={
                            "position": "relative",
                            "width": "100%",
                            "height": "450px",
                            "minWidth": "380px",
                            "minHeight": "250px",
                            "backgroundColor": "#ffffff",
                            "border": "1px solid #64748b",
                            "borderRadius": "6px",
                            "boxShadow": "0 3px 10px rgba(15, 23, 42, 0.12)",
                            "boxSizing": "border-box",
                            "overflow": "hidden",
                        },
                        children=[
                            dcc.Graph(
                                id="verification-plot",
                                responsive=True,
                                style={"width": "100%", "height": "100%"},
                                config={
                                    "displaylogo": False,
                                    "editable": True,
                                    "edits": {
                                        "titleText": True,
                                        "axisTitleText": True,
                                        "legendText": True,
                                        "legendPosition": True,
                                        "annotationText": True,
                                    },
                                    "toImageButtonOptions": {
                                        "format": "png",
                                        "filename": "sofar_evaluation_plot",
                                        "scale": 2,
                                    },
                                },
                            ),
                            html.Div(
                                id="plot-resize-handle",
                                title="Drag corner to resize plot width & height",
                                children="↘",
                                style={
                                    "position": "absolute",
                                    "right": "0px",
                                    "bottom": "0px",
                                    "width": "24px",
                                    "height": "24px",
                                    "backgroundColor": "#1d4ed8",
                                    "color": "#ffffff",
                                    "display": "flex",
                                    "alignItems": "center",
                                    "justifyContent": "center",
                                    "fontSize": "14px",
                                    "fontWeight": "800",
                                    "cursor": "nwse-resize",
                                    "borderTopLeftRadius": "6px",
                                    "userSelect": "none",
                                    "touchAction": "none",
                                    "zIndex": "30",
                                    "boxShadow": "-1px -1px 4px rgba(15, 23, 42, 0.25)",
                                },
                            ),
                        ],
                    ),
                ],
            ),

            # Idle hint bar when no point drill-down is active
            html.Div(
                id="drilldown-idle-banner",
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "padding": "6px 16px",
                    "backgroundColor": "#fef3c7",
                    "borderBottom": "1px solid #f59e0b",
                    "color": "#78350f",
                    "fontSize": "12px",
                    "fontWeight": "600",
                },
                children="🔍 Point Drill-Down: Click any data point on the Line Series above to inspect the underlying buoy 1:1 scatter, error histogram, and pinpoint spatial/temporal outliers on the map.",
            ),

            # Active Point Drill-Down Inspector Panel
            html.Div(
                id="drilldown-panel",
                style={
                    "display": "none",
                    "backgroundColor": "#f8fafc",
                    "borderBottom": "2px solid #d97706",
                    "padding": "10px 16px",
                },
                children=[
                    # Drill-down toolbar
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "space-between",
                            "flexWrap": "wrap",
                            "gap": "10px",
                            "marginBottom": "8px",
                        },
                        children=[
                            html.Span(
                                id="drilldown-header-title",
                                style={"fontWeight": "800", "fontSize": "14px", "color": "#0f172a"},
                            ),
                            html.Div(
                                style={"display": "flex", "alignItems": "center", "flexWrap": "wrap", "gap": "8px", "fontSize": "12px"},
                                children=[
                                    html.Span("Series:", style={"fontWeight": "600"}),
                                    dcc.Dropdown(
                                        id="drilldown-series-dropdown",
                                        options=[{"label": "All Plotted Series", "value": "__ALL__"}],
                                        value="__ALL__",
                                        clearable=False,
                                        style={"width": "220px", "fontSize": "12px"},
                                    ),
                                    html.Span("View:", style={"fontWeight": "600"}),
                                    dcc.Dropdown(
                                        id="drilldown-view-dropdown",
                                        options=DRILLDOWN_VIEW_OPTIONS,
                                        value="scatter_hist",
                                        clearable=False,
                                        style={"width": "230px", "fontSize": "12px"},
                                    ),
                                    html.Span("Color Scatter By:", style={"fontWeight": "600"}),
                                    dcc.Dropdown(
                                        id="drilldown-color-dropdown",
                                        options=DRILLDOWN_COLOR_OPTIONS,
                                        value="bias",
                                        clearable=False,
                                        style={"width": "205px", "fontSize": "12px"},
                                    ),
                                    html.Button(
                                        "Clear Map Pin",
                                        id="clear-pin-btn",
                                        n_clicks=0,
                                        style={**btn_style, "backgroundColor": "#fef3c7", "color": "#92400e", "borderColor": "#d97706"},
                                    ),
                                    html.Button(
                                        "✕ Close Drill-Down",
                                        id="clear-drilldown-btn",
                                        n_clicks=0,
                                        style={**btn_style, "backgroundColor": "#fee2e2", "color": "#991b1b", "borderColor": "#dc2626"},
                                    ),
                                ],
                            ),
                        ],
                    ),

                    # Side-by-side Drill-Down Graph
                    dcc.Graph(
                        id="drilldown-plot",
                        style={"width": "100%", "height": "360px"},
                        config={
                            "displaylogo": False,
                            "toImageButtonOptions": {"format": "png", "filename": "sofar_point_drilldown", "scale": 2},
                        },
                    ),

                    # Top largest |error| outliers strip
                    html.Div(
                        id="drilldown-outliers-bar",
                        style={
                            "display": "flex",
                            "flexWrap": "wrap",
                            "alignItems": "center",
                            "gap": "8px",
                            "marginTop": "6px",
                            "padding": "6px 10px",
                            "backgroundColor": "#0f172a",
                            "color": "#e2e8f0",
                            "borderRadius": "6px",
                            "fontSize": "11px",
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

    # Clientside corner-drag resizer + ResizeObserver
    app.clientside_callback(
        """
        function(boxId, resetClicks) {
            const box = document.getElementById(boxId);
            const handle = document.getElementById('plot-resize-handle');
            const readout = document.getElementById('plot-size-readout');
            if (!box || !handle) {
                return '';
            }

            const resizePlotly = () => {
                const plotEl = box.querySelector('.js-plotly-plot');
                if (plotEl && window.Plotly && window.Plotly.Plots) {
                    window.Plotly.Plots.resize(plotEl);
                }
                if (readout) {
                    const r = box.getBoundingClientRect();
                    if (r.width > 0 && r.height > 0) {
                        readout.textContent = Math.round(r.width) + ' × ' + Math.round(r.height) + ' px';
                    }
                }
            };

            const syncSizeStore = () => {
                const r = box.getBoundingClientRect();
                if (r.width > 0 && r.height > 0 && window.dash_clientside && window.dash_clientside.set_props) {
                    window.dash_clientside.set_props('plot-size-store', {
                        data: {width: Math.round(r.width), height: Math.round(r.height)}
                    });
                }
            };

            if (!box.dataset.resizerReady) {
                box.dataset.resizerReady = 'true';
                let rafId = null;
                if (window.ResizeObserver) {
                    const ro = new ResizeObserver(() => {
                        if (rafId) cancelAnimationFrame(rafId);
                        rafId = requestAnimationFrame(resizePlotly);
                    });
                    ro.observe(box);
                }

                handle.addEventListener('pointerdown', (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    handle.setPointerCapture(e.pointerId);
                    const rect = box.getBoundingClientRect();
                    const startX = e.clientX;
                    const startY = e.clientY;
                    const startW = rect.width;
                    const startH = rect.height;

                    const onMove = (ev) => {
                        const newW = Math.max(380, Math.round(startW + (ev.clientX - startX)));
                        const newH = Math.max(250, Math.round(startH + (ev.clientY - startY)));
                        box.style.width = newW + 'px';
                        box.style.height = newH + 'px';
                    };

                    const onUp = (ev) => {
                        try { handle.releasePointerCapture(ev.pointerId); } catch (_) {}
                        handle.removeEventListener('pointermove', onMove);
                        handle.removeEventListener('pointerup', onUp);
                        handle.removeEventListener('pointercancel', onUp);
                        resizePlotly();
                        syncSizeStore();
                    };

                    handle.addEventListener('pointermove', onMove);
                    handle.addEventListener('pointerup', onUp);
                    handle.addEventListener('pointercancel', onUp);
                });
            }

            const prevReset = parseInt(box.dataset.lastReset || '0', 10);
            if (resetClicks && resetClicks > prevReset) {
                box.dataset.lastReset = String(resetClicks);
                box.style.width = '100%';
                box.style.height = '450px';
                requestAnimationFrame(() => {
                    resizePlotly();
                    syncSizeStore();
                });
            } else {
                requestAnimationFrame(() => {
                    resizePlotly();
                    syncSizeStore();
                });
            }

            return '';
        }
        """,
        Output("resizer-init-sink", "children"),
        Input("verification-plot-box", "id"),
        Input("reset-plot-size-btn", "n_clicks"),
    )

    # Clientside fast frame jump on world-base-map whenever a time-series or drill-down point is clicked
    app.clientside_callback(
        """
        function(target) {
            if (!target) {
                return '';
            }
            const mapWrapper = document.getElementById('world-base-map');
            if (!mapWrapper) {
                return '';
            }
            const plotEl = mapWrapper.querySelector('.js-plotly-plot');
            if (!plotEl || !window.Plotly || !plotEl.layout || !plotEl.layout.sliders || !plotEl.layout.sliders.length) {
                return '';
            }
            const steps = plotEl.layout.sliders[0].steps || [];
            let matchIdx = -1;

            if (target.mode === 'fcst_hr' && target.fhr_tag) {
                for (let i = 0; i < steps.length; i++) {
                    if ((steps[i].label || '').includes(target.fhr_tag)) {
                        matchIdx = i;
                        break;
                    }
                }
            }
            if (matchIdx < 0 && target.time_label) {
                for (let i = 0; i < steps.length; i++) {
                    const lbl = steps[i].label || '';
                    if (lbl === target.time_label || lbl.startsWith(target.time_label)) {
                        matchIdx = i;
                        break;
                    }
                }
            }

            if (matchIdx >= 0) {
                const frameName = steps[matchIdx].label;
                window.Plotly.animate(plotEl, [frameName], {
                    mode: 'immediate',
                    frame: {duration: 0, redraw: true},
                    transition: {duration: 0}
                });
                window.Plotly.relayout(plotEl, {'sliders[0].active': matchIdx});
            }
            return '';
        }
        """,
        Output("map-animate-sink", "children"),
        Input("map-target-time-store", "data"),
    )

    @app.callback(Output("header-banner", "children"), Input("var-dropdown", "value"))
    def update_banner(selected_var: str):
        label = GRIB_CANDIDATES.get(selected_var, ([], selected_var.upper()))[1]
        return f"SOFAR Spotter Buoy Evaluation App — {label}"

    @app.callback(
        Output("obs-type-dropdown", "options"), Output("obs-type-dropdown", "value"),
        Output("fcst-hour-dropdown", "options"), Output("fcst-hour-dropdown", "value"),
        Input("model-dropdown", "value"),
    )
    def update_plot_filter_options(selected_models):
        selected_list = (selected_models if isinstance(selected_models, list) else [selected_models]) if selected_models else [model_names[0]]
        ot_set: set[str] = set()
        fhr_set: set[int] = set()
        for m in selected_list:
            df_full = model_buoy_full[m]
            ot_set.update(df_full["obs_type"].dropna().unique().tolist())
            fhr_set.update(int(h) for h in df_full["fcst_hr_bin"].dropna().unique().tolist())

        ot_vals = sorted(ot_set)
        ot_opts = [{"label": "All", "value": "all"}] + [{"label": t, "value": t} for t in ot_vals]
        fhr_opts = [{"label": "All", "value": "all"}] + [{"label": f"F{h:03d}", "value": str(h)} for h in sorted(fhr_set)]
        return ot_opts, (ot_vals[0] if len(ot_vals) == 1 else "all"), fhr_opts, "all"

    @app.callback(
        Output("init-time-dropdown", "options"),
        Output("init-time-dropdown", "value"),
        Output("map-target-time-store", "data"),
        Output("drilldown-target-store", "data"),
        Output("highlighted-buoy-store", "data"),
        Output("map-sync-status", "children"),
        Input("map-model-dropdown", "value"),
        Input("verification-plot", "clickData"),
        Input("drilldown-plot", "clickData"),
        Input("clear-drilldown-btn", "n_clicks"),
        Input("clear-pin-btn", "n_clicks"),
        State("init-time-dropdown", "value"),
        State("map-target-time-store", "data"),
        State("drilldown-target-store", "data"),
        State("highlighted-buoy-store", "data"),
        State("plot-type-dropdown", "value"),
        State("x-axis-dropdown", "value"),
    )
    def sync_map_timeseries_and_drilldown(
        map_model: str,
        ts_click_data,
        dd_click_data,
        _clear_dd_clicks,
        _clear_pin_clicks,
        current_init: str | None,
        current_target: dict | None,
        current_drilldown: dict | None,
        current_highlight: dict | None,
        plot_type: str,
        x_axis_mode: str,
    ):
        map_model = map_model or model_names[0]
        cycles = model_cycles.get(map_model, {})
        init_opts = [{"label": k, "value": k} for k in cycles.keys()]
        resolved_init = current_init if (current_init in cycles) else (init_opts[0]["value"] if init_opts else None)

        def _ensure_cycle_for_time_label(t_lbl: str, cur_init: str | None) -> str | None:
            if not cycles or not t_lbl:
                return cur_init
            target_dt = pd.to_datetime(t_lbl.replace("Z", ""))

            def _covers(c_key: str) -> bool:
                f_files = find_forecast_files_for_cycle(cycles[c_key], step_hours, max_forecast_hours)
                return any(v_dt.strftime("%Y-%m-%d %H:%MZ") == t_lbl for v_dt, _, _ in f_files)

            if cur_init and _covers(cur_init):
                return cur_init
            for c_key in sorted(cycles.keys(), key=lambda k: pd.to_datetime(k.replace("Z", "")), reverse=True):
                if pd.to_datetime(c_key.replace("Z", "")) <= target_dt and _covers(c_key):
                    return c_key
            return cur_init

        triggered = ctx.triggered_id

        # Initial load or switching Map Model
        if triggered is None or triggered == "map-model-dropdown":
            status = (
                f"Pinned Buoy: {current_highlight['buoy_id']} @ {current_highlight['time_label']}"
                if current_highlight
                else f"Synced Map Time: {current_target['display']}"
                if current_target and current_target.get("display")
                else "Click any time-series point to sync map & open drill-down"
            )
            return init_opts, resolved_init, current_target, current_drilldown, current_highlight, status

        # Clear just the gold buoy pin on the map
        if triggered == "clear-pin-btn":
            status = (
                f"Synced Map Time: {current_target['display']}"
                if current_target and current_target.get("display")
                else "Click any time-series point to sync map & open drill-down"
            )
            return no_update, no_update, no_update, no_update, None, status

        # Close the entire drill-down panel & clear any buoy pin
        if triggered == "clear-drilldown-btn":
            status = (
                f"Synced Map Time: {current_target['display']}"
                if current_target and current_target.get("display")
                else "Click any time-series point to sync map & open drill-down"
            )
            hl_out = None if current_highlight is not None else no_update
            return no_update, no_update, no_update, None, hl_out, status

        # Clicking an individual buoy matchup dot inside the Drill-Down Scatter / Error-vs-Time plot
        if triggered == "drilldown-plot" and dd_click_data:
            pts = dd_click_data.get("points") or []
            if pts:
                cdata = pts[0].get("customdata")
                if isinstance(cdata, (list, tuple)) and len(cdata) >= 12:
                    bid = str(cdata[0])
                    frame_tlbl = str(cdata[1])
                    exact_t = str(cdata[2])
                    obs_s, mod_s, err_s = str(cdata[5]), str(cdata[6]), str(cdata[7])
                    s_lbl, fhr_s = str(cdata[8]), str(cdata[9])
                    lat_f, lon_f = float(cdata[10]), float(cdata[11])

                    new_init = _ensure_cycle_for_time_label(frame_tlbl, resolved_init)
                    init_out = new_init if new_init != current_init else no_update
                    stamp = pd.Timestamp.now().isoformat()
                    new_target = {
                        "mode": "valid_time",
                        "time_label": frame_tlbl,
                        "fhr_tag": "",
                        "display": frame_tlbl,
                        "ts": stamp,
                    }
                    highlight = {
                        "buoy_id": bid,
                        "time_label": frame_tlbl,
                        "exact_time": exact_t,
                        "lat": lat_f,
                        "lon": lon_f,
                        "obs_str": obs_s,
                        "mod_str": mod_s,
                        "bias_str": err_s,
                        "series_label": s_lbl,
                        "fhr_str": fhr_s,
                    }
                    return (
                        no_update,
                        init_out,
                        new_target,
                        no_update,
                        highlight,
                        f"Pinned Buoy {bid} ({err_s}) @ {frame_tlbl}",
                    )
            return no_update, no_update, no_update, no_update, no_update, no_update

        # Clicking a point on the main Line Series verification plot
        if triggered == "verification-plot" and plot_type == "time_series" and ts_click_data:
            pts = ts_click_data.get("points") or []
            if not pts or "x" not in pts[0]:
                return no_update, no_update, no_update, no_update, no_update, no_update

            x_raw = pts[0]["x"]
            stamp = pd.Timestamp.now().isoformat()
            hl_out = None if current_highlight is not None else no_update

            if x_axis_mode == "fcst_hr":
                fhr = int(round(float(x_raw)))
                fhr_tag = f"(f{fhr:03d})"
                if resolved_init:
                    init_dt = pd.to_datetime(resolved_init.replace("Z", ""))
                    t_lbl = (init_dt + pd.Timedelta(hours=fhr)).strftime("%Y-%m-%d %H:%MZ")
                else:
                    df_map = model_buoy_binned[map_model]
                    sub_fhr = df_map[df_map["fcst_hr_bin"] == fhr]
                    if not sub_fhr.empty:
                        t_lbl = sub_fhr["time_label"].iloc[0]
                    elif not df_map.empty:
                        t_lbl = (df_map["frame_time"].min() + pd.Timedelta(hours=fhr)).strftime("%Y-%m-%d %H:%MZ")
                    else:
                        t_lbl = ""
                target = {"mode": "fcst_hr", "fhr": fhr, "fhr_tag": fhr_tag, "time_label": t_lbl, "display": f"F{fhr:03d} ({t_lbl})", "ts": stamp}
                dd_target = {"mode": "fcst_hr", "fhr": fhr, "time_iso": None, "time_label": t_lbl, "display": f"Forecast Hour F{fhr:03d}", "ts": stamp}
                return no_update, no_update, target, dd_target, hl_out, f"Drill-Down & Map Synced: F{fhr:03d}"

            clicked_dt = pd.to_datetime(x_raw)
            t_lbl = clicked_dt.strftime("%Y-%m-%d %H:%MZ")
            new_init = _ensure_cycle_for_time_label(t_lbl, resolved_init)
            init_out = new_init if new_init != current_init else no_update

            target = {"mode": "valid_time", "time_label": t_lbl, "fhr_tag": "", "display": t_lbl, "ts": stamp}
            dd_target = {"mode": "valid_time", "fhr": None, "time_iso": clicked_dt.isoformat(), "time_label": t_lbl, "display": f"Valid Time {t_lbl}", "ts": stamp}
            return no_update, init_out, target, dd_target, hl_out, f"Drill-Down & Map Synced: {t_lbl}"

        return no_update, no_update, no_update, no_update, no_update, no_update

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
        Input({"type": "remove-saved-btn", "index": ALL}, "n_clicks"),
        State("saved-selections-store", "data"),
        State("lasso-region-store", "data"),
        State("region-dropdown", "value"),
        State("selection-label-input", "value"),
        prevent_initial_call=True,
    )
    def manage_saved_selections(_, __, remove_clicks, saved, current_region, region_key, custom_label):
        triggered = ctx.triggered_id
        saved = list(saved or [])

        if triggered == "clear-selections-btn":
            return [], render_saved_badges([])

        if isinstance(triggered, dict) and triggered.get("type") == "remove-saved-btn":
            rm_idx = triggered.get("index")
            if isinstance(rm_idx, int) and 0 <= rm_idx < len(saved):
                if remove_clicks and rm_idx < len(remove_clicks) and remove_clicks[rm_idx]:
                    saved.pop(rm_idx)
            return saved, render_saved_badges(saved)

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

        return saved, render_saved_badges(saved)

    @app.callback(
        Output("world-base-map", "figure"),
        Input("map-model-dropdown", "value"),
        Input("init-time-dropdown", "value"),
        Input("var-dropdown", "value"),
        Input("highlighted-buoy-store", "data"),
        State("map-target-time-store", "data"),
    )
    def update_map(
        map_model: str,
        selected_init: str | None,
        selected_var: str,
        highlighted_buoy: dict | None,
        target_time: dict | None,
    ):
        map_model = map_model or model_names[0]
        df = model_buoy_binned[map_model]
        cycles = model_cycles.get(map_model, {})
        grid_frames, grid_label, grid_units = [], "", ""
        if selected_init and selected_init in cycles:
            for valid_dt, fhr, f_path in find_forecast_files_for_cycle(cycles[selected_init], step_hours, max_forecast_hours):
                gdf, lbl, units = load_model_grid_slice(f_path, selected_var, stride=stride)
                if gdf is not None and not gdf.empty:
                    grid_frames.append((valid_dt.strftime("%Y-%m-%d %H:%MZ"), fhr, gdf))
                    grid_label, grid_units = lbl, units
        return build_animated_map(
            df, map_model, selected_var, selected_init or "None",
            grid_frames or None, grid_label, grid_units,
            target_time=target_time, highlighted_buoy=highlighted_buoy,
        )

    @app.callback(
        Output("region-stats-panel", "children"),
        Output("verification-plot", "figure"),
        Input("saved-selections-store", "data"),
        Input("lasso-region-store", "data"),
        Input("drilldown-target-store", "data"),
        Input("model-dropdown", "value"),
        Input("var-dropdown", "value"),
        Input("plot-type-dropdown", "value"),
        Input("x-axis-dropdown", "value"),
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
        Input("custom-marker-symbol", "value"),
        Input("custom-grid", "value"),
        Input("custom-ymin", "value"),
        Input("custom-ymax", "value"),
    )
    def update_verification(
        saved_selections, region_data, drilldown_target, selected_models, selected_var,
        plot_type, x_axis_mode, metric_key,
        date_range, valid_hour, fcst_hour, obs_type, region_key,
        c_title, c_sub, c_xlab, c_ylab, c_lw, c_ms, c_msym, c_grid, c_ymin, c_ymax,
    ):
        selected_list = (selected_models if isinstance(selected_models, list) else [selected_models]) if selected_models else [model_names[0]]
        _, var_label, units, obs_col, model_col, is_dir = GRIB_CANDIDATES.get(
            selected_var, ([selected_var], selected_var.upper(), "", f"obs_{selected_var}", f"model_{selected_var}", False)
        )
        valid_hr_label = "All" if valid_hour == "all" else f"{int(valid_hour):02d}Z"
        fcst_hr_label = "All" if fcst_hour == "all" else f"F{int(fcst_hour):03d}"
        obs_type_label = "All Platforms" if obs_type == "all" else obs_type

        active_specs = resolve_active_specs(saved_selections, region_key, region_data)
        series_entries = build_filtered_series_entries(
            model_buoy_full, selected_list, active_specs,
            date_range, valid_hour, fcst_hour, obs_type,
        )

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
            plot_type, x_axis_mode, metric_key, obs_type_label, valid_hr_label, fcst_hr_label,
            custom_title=c_title or "", custom_subtitle=c_sub or "",
            custom_xlabel=c_xlab or "", custom_ylabel=c_ylab or "",
            line_width=float(c_lw) if c_lw is not None else 1.8,
            marker_size=int(c_ms) if c_ms is not None else 6,
            marker_symbol=c_msym or "circle",
            show_grid=bool(c_grid and "grid" in c_grid),
            y_min=float(c_ymin) if c_ymin is not None else None,
            y_max=float(c_ymax) if c_ymax is not None else None,
            drilldown_target=drilldown_target,
        )
        return stats_bar, verif_fig

    @app.callback(
        Output("drilldown-idle-banner", "style"),
        Output("drilldown-panel", "style"),
        Output("drilldown-header-title", "children"),
        Output("drilldown-series-dropdown", "options"),
        Output("drilldown-series-dropdown", "value"),
        Output("drilldown-plot", "figure"),
        Output("drilldown-outliers-bar", "children"),
        Input("drilldown-target-store", "data"),
        Input("highlighted-buoy-store", "data"),
        Input("drilldown-series-dropdown", "value"),
        Input("drilldown-view-dropdown", "value"),
        Input("drilldown-color-dropdown", "value"),
        Input("saved-selections-store", "data"),
        Input("lasso-region-store", "data"),
        Input("model-dropdown", "value"),
        Input("var-dropdown", "value"),
        Input("date-range-dropdown", "value"),
        Input("valid-hour-dropdown", "value"),
        Input("fcst-hour-dropdown", "value"),
        Input("obs-type-dropdown", "value"),
        Input("region-dropdown", "value"),
    )
    def update_drilldown_panel(
        drilldown_target,
        highlighted_buoy,
        selected_dd_series: str,
        dd_view: str,
        dd_color: str,
        saved_selections,
        region_data,
        selected_models,
        selected_var: str,
        date_range: str,
        valid_hour: str,
        fcst_hour: str,
        obs_type: str,
        region_key: str,
    ):
        idle_visible = {
            "display": "flex", "alignItems": "center", "justifyContent": "center",
            "padding": "6px 16px", "backgroundColor": "#fef3c7",
            "borderBottom": "1px solid #f59e0b", "color": "#78350f",
            "fontSize": "12px", "fontWeight": "600",
        }
        panel_visible = {
            "display": "block", "backgroundColor": "#f8fafc",
            "borderBottom": "2px solid #d97706", "padding": "10px 16px",
        }

        if not drilldown_target:
            return (
                idle_visible,
                {"display": "none"},
                "",
                [{"label": "All Plotted Series", "value": "__ALL__"}],
                "__ALL__",
                go.Figure(),
                [],
            )

        selected_list = (selected_models if isinstance(selected_models, list) else [selected_models]) if selected_models else [model_names[0]]
        _, var_label, units, obs_col, model_col, is_dir = GRIB_CANDIDATES.get(
            selected_var, ([selected_var], selected_var.upper(), "", f"obs_{selected_var}", f"model_{selected_var}", False)
        )

        active_specs = resolve_active_specs(saved_selections, region_key, region_data)
        series_entries = build_filtered_series_entries(
            model_buoy_full, selected_list, active_specs,
            date_range, valid_hour, fcst_hour, obs_type,
        )

        sliced_all = slice_series_for_drilldown(series_entries, drilldown_target, obs_col, model_col)
        series_opts = [{"label": "All Plotted Series", "value": "__ALL__"}] + [
            {"label": f"{lbl} ({len(sub):,} pts)", "value": lbl}
            for lbl, _, sub in sliced_all
        ]
        valid_values = {o["value"] for o in series_opts}
        resolved_dd_series = selected_dd_series if selected_dd_series in valid_values else "__ALL__"

        active_sliced = (
            sliced_all if resolved_dd_series == "__ALL__"
            else [item for item in sliced_all if item[0] == resolved_dd_series]
        )

        bin_title = drilldown_target.get("display", "Selected Point")
        total_n = sum(len(item[2]) for item in active_sliced)
        header_text = f"🔍 Point Drill-Down — {bin_title}  ·  {var_label} ({units})  ·  {total_n:,} underlying matchups"

        dd_fig, top_outliers = build_drilldown_figure(
            active_sliced, obs_col, model_col, var_label, units, is_dir,
            view_mode=dd_view or "scatter_hist",
            color_mode=dd_color or "bias",
            bin_title=bin_title,
            highlighted_buoy=highlighted_buoy,
        )

        if top_outliers:
            outlier_chips = [
                html.B("Largest |Error| Matchups in Point (click dot in scatter to pin on map): ", style={"color": "#fbbf24", "marginRight": "4px"})
            ]
            for r in top_outliers:
                is_pinned = (
                    highlighted_buoy
                    and highlighted_buoy.get("buoy_id") == r["buoy_id"]
                    and highlighted_buoy.get("time_label") == r["time_label"]
                )
                outlier_chips.append(
                    html.Span(
                        f"{r['buoy_id']} [{r['series']}] · {r['exact_time']} ({r['fhr']}) · ({r['lat']:.1f}°, {r['lon']:.1f}°) · Obs {r['obs']} / Mod {r['mod']} → {r['bias']} {units}",
                        style={
                            "backgroundColor": "#78350f" if is_pinned else "#1e293b",
                            "border": "1px solid #fde047" if is_pinned else "1px solid #334155",
                            "color": "#fef3c7" if is_pinned else "#e2e8f0",
                            "padding": "3px 8px",
                            "borderRadius": "4px",
                            "fontFamily": "monospace",
                        },
                    )
                )
        else:
            outlier_chips = [html.Span("No valid matchups in this bin.")]

        return (
            {"display": "none"},
            panel_visible,
            header_text,
            series_opts,
            resolved_dd_series,
            dd_fig,
            outlier_chips,
        )

    @app.callback(
        Output("download-script", "data"),
        Input("export-script-btn", "n_clicks"),
        State("saved-selections-store", "data"),
        State("lasso-region-store", "data"),
        State("drilldown-target-store", "data"),
        State("plot-size-store", "data"),
        State("model-dropdown", "value"),
        State("var-dropdown", "value"),
        State("plot-type-dropdown", "value"),
        State("x-axis-dropdown", "value"),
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
        State("custom-marker-symbol", "value"),
        State("custom-grid", "value"),
        State("custom-ymin", "value"),
        State("custom-ymax", "value"),
        prevent_initial_call=True,
    )
    def export_reproducible_script(
        _, saved_selections, region_data, drilldown_target, plot_size,
        selected_models, selected_var, plot_type, x_axis_mode, metric_key,
        date_range, valid_hour, fcst_hour, obs_type, region_key,
        c_title, c_xlab, c_ylab, c_lw, c_ms, c_msym, c_grid, c_ymin, c_ymax,
    ):
        selected_list = (selected_models if isinstance(selected_models, list) else [selected_models]) if selected_models else [model_names[0]]
        _, var_label, units, obs_col, model_col, is_dir = GRIB_CANDIDATES.get(
            selected_var, ([selected_var], selected_var.upper(), "", f"obs_{selected_var}", f"model_{selected_var}", False)
        )
        active_specs = resolve_active_specs(saved_selections, region_key, region_data)

        px_w = float((plot_size or {}).get("width", 1100))
        px_h = float((plot_size or {}).get("height", 450))

        experiment_spec = {
            "model_paths": {m: model_resolved_paths[m] for m in selected_list},
            "var_key": selected_var, "var_label": var_label, "units": units,
            "obs_col": obs_col, "model_col": model_col, "is_dir": is_dir,
            "frame_freq": frame_freq, "plot_type": plot_type, "x_axis_mode": x_axis_mode,
            "metric_key": metric_key, "date_range": date_range, "valid_hour": valid_hour,
            "fcst_hour": fcst_hour, "obs_type": obs_type, "selections": active_specs,
            "title": c_title or "", "xlabel": c_xlab or "", "ylabel": c_ylab or "",
            "line_width": float(c_lw) if c_lw is not None else 1.8,
            "marker_size": int(c_ms) if c_ms is not None else 6,
            "marker_symbol": c_msym or "circle",
            "show_grid": bool(c_grid and "grid" in c_grid),
            "y_min": float(c_ymin) if c_ymin is not None else None,
            "y_max": float(c_ymax) if c_ymax is not None else None,
            "fig_width_in": round(px_w / 100.0, 2),
            "fig_height_in": round(px_h / 100.0, 2),
            "drilldown_target": drilldown_target,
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