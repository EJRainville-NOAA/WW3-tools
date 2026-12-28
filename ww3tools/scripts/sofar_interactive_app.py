#!/usr/bin/env python3
"""Lightweight Dash app animating BOTH the gridded model field and SOFAR buoys from init time."""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xarray as xr
import yaml
from dash import Dash, Input, Output, dcc, html

DEFAULT_INIT_GLOB = "gfs.*/*/products/wave/gridded/global.0p25/gfs.t*z.global.0p25.f000.grib2"

GRIB_CANDIDATES = {
    "hs":    (["swh", "htsgw"], "Significant Wave Height (Hs)", "m"),
    "wnd":   (["ws", "wind", "si10"], "10m Wind Speed (U10)", "m/s"),
    "wdir":  (["wdir"], "Wind Direction", "deg"),
    "mwp":   (["mp1", "mwp", "mp2", "perpw"], "Mean Wave Period", "s"),
    "pwp":   (["perpw"], "Peak Wave Period", "s"),
    "mwdir": (["dirpw", "wvdir"], "Dominant Wave Direction", "deg"),
}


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


def _extract_init_label(path: str) -> str:
    dt = _extract_init_dt(path)
    return dt.strftime("%Y-%m-%d %H:%MZ") if dt is not None else os.path.basename(path)


def discover_cycles_for_model(
    model_entry: dict,
    config_dir: str,
    init_start: str | None = None,
    init_end: str | None = None,
) -> dict[str, str]:
    """Scans a model's `model_base_dir` for init cycle f000 files within [init_start, init_end]."""
    t_start = pd.to_datetime(init_start) if init_start else None
    t_end = pd.to_datetime(init_end) if init_end else None

    cycles: dict[str, str] = {}
    base_dir = model_entry.get("model_base_dir")
    if base_dir:
        resolved_base = os.path.expanduser(os.path.expandvars(base_dir))
        if not os.path.isabs(resolved_base):
            resolved_base = os.path.abspath(os.path.join(config_dir, resolved_base))

        rel_glob = model_entry.get("model_init_glob", DEFAULT_INIT_GLOB)
        for path in sorted(glob.glob(os.path.join(resolved_base, rel_glob))):
            dt = _extract_init_dt(path)
            if dt is not None:
                if t_start is not None and dt < t_start:
                    continue
                if t_end is not None and dt > t_end:
                    continue
            cycles[_extract_init_label(path)] = path

    single_path = model_entry.get("model_grid_path")
    if not cycles and single_path:
        resolved = os.path.expanduser(os.path.expandvars(single_path))
        if not os.path.isabs(resolved):
            resolved = os.path.abspath(os.path.join(config_dir, resolved))
        cycles[_extract_init_label(resolved)] = resolved

    return cycles


def find_forecast_files_for_cycle(
    f000_path: str,
    step_hours: int = 6,
    max_forecast_hours: int = 48,
) -> list[tuple[pd.Timestamp, int, str]]:
    """Finds f000, f006, ... files in the same directory as the selected init cycle."""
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


def load_buoy_frames(matchup_path: str, config_dir: str, freq: str = "6h") -> pd.DataFrame:
    resolved = os.path.expanduser(os.path.expandvars(matchup_path))
    if not os.path.isabs(resolved):
        resolved = os.path.abspath(os.path.join(config_dir, resolved))

    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Matchup file not found: {resolved}")

    ds = xr.open_zarr(resolved) if resolved.endswith(".zarr") else xr.open_dataset(resolved)

    id_col = next((c for c in ["buoy_id", "platform_id", "lstn"] if c in ds), None)
    keep = [c for c in ["latitude", "longitude", "time", id_col] if c is not None and c in ds]

    df = ds[keep].compute().to_dataframe().reset_index()

    if id_col is not None:
        df["buoy_id"] = df[id_col].apply(
            lambda x: x.decode("utf-8", errors="ignore").strip()
            if isinstance(x, (bytes, bytearray)) else str(x).strip()
        )
    else:
        df["buoy_id"] = "SOFAR"

    if np.issubdtype(df["time"].dtype, np.number):
        df["time"] = pd.to_datetime(df["time"], unit="s")
    else:
        df["time"] = pd.to_datetime(df["time"])

    df = df.dropna(subset=["latitude", "longitude", "time"])
    df["longitude"] = ((df["longitude"].astype(float) + 180.0) % 360.0) - 180.0

    df["frame_time"] = df["time"].dt.floor(freq)
    df_binned = (
        df.sort_values("time")
        .groupby(["frame_time", "buoy_id"], as_index=False)
        .last()[["frame_time", "buoy_id", "latitude", "longitude"]]
        .sort_values(["frame_time", "buoy_id"])
    )
    df_binned["time_label"] = df_binned["frame_time"].dt.strftime("%Y-%m-%d %H:%MZ")
    return df_binned


def load_model_grid_slice(
    grid_path: str,
    var_key: str,
    stride: int = 4,
) -> tuple[pd.DataFrame | None, str, str]:
    if not grid_path or not os.path.exists(grid_path):
        return None, var_key, ""

    candidates, label, units = GRIB_CANDIDATES.get(var_key, ([var_key], var_key.upper(), ""))

    if grid_path.endswith((".grib2", ".grb2", ".grib")):
        ds = xr.open_dataset(
            grid_path,
            engine="cfgrib",
            chunks={},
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
    init_label: str = "None",
    grid_frames: list[tuple[str, int, pd.DataFrame]] | None = None,
    grid_var_label: str = "",
    grid_units: str = "",
) -> go.Figure:
    """Animates both the gridded model field and buoys starting from the selected init time."""
    has_grid = bool(grid_frames)

    if has_grid:
        # Combined display label for both frame names and slider readout
        frame_labels = [f"{lbl} (f{fhr:03d})" for lbl, fhr, _ in grid_frames]
        vmin = float(np.nanpercentile(grid_frames[0][2]["val"], 2))
        vmax = float(np.nanpercentile(grid_frames[0][2]["val"], 98))

        first_raw_label, first_fhr, first_grid = grid_frames[0]
        first_buoy = df[df["time_label"] == first_raw_label]

        fig = go.Figure(
            data=[
                go.Scattergeo(
                    lat=first_grid["lat"],
                    lon=first_grid["lon"],
                    mode="markers",
                    name=f"{model_label} {grid_var_label}",
                    marker=dict(
                        symbol="square",
                        size=5,
                        opacity=0.65,
                        color=first_grid["val"],
                        colorscale="Viridis",
                        cmin=vmin,
                        cmax=vmax,
                        colorbar=dict(
                            title=dict(text=f"{grid_var_label} ({grid_units})", font=dict(color="#f1f5f9", size=11)),
                            tickfont=dict(color="#cbd5e1", size=10),
                            thickness=14,
                            len=0.75,
                            x=0.98,
                        ),
                    ),
                    hovertemplate=(
                        f"<b>{model_label} (Init {init_label})</b><br>"
                        "Lat: %{lat:.2f}°, Lon: %{lon:.2f}°<br>"
                        f"{grid_var_label}: %{{marker.color:.2f}} {grid_units}<extra></extra>"
                    ),
                ),
                go.Scattergeo(
                    lat=first_buoy["latitude"],
                    lon=first_buoy["longitude"],
                    mode="markers",
                    name=f"{model_label} Buoys",
                    customdata=first_buoy["buoy_id"],
                    marker=dict(
                        size=7,
                        color="#f59e0b",
                        opacity=0.95,
                        line=dict(width=0.9, color="#0b1120"),
                    ),
                    hovertemplate=(
                        "<b>Buoy %{customdata}</b><br>"
                        "Lat: %{lat:.2f}°, Lon: %{lon:.2f}°<extra></extra>"
                    ),
                ),
            ]
        )

        frames = []
        for (raw_label, fhr, gdf), display_label in zip(grid_frames, frame_labels):
            sub = df[df["time_label"] == raw_label]
            frames.append(
                go.Frame(
                    name=display_label,
                    traces=[0, 1],
                    data=[
                        go.Scattergeo(
                            lat=gdf["lat"],
                            lon=gdf["lon"],
                            marker=dict(color=gdf["val"]),
                        ),
                        go.Scattergeo(
                            lat=sub["latitude"],
                            lon=sub["longitude"],
                            customdata=sub["buoy_id"],
                        ),
                    ],
                    layout=go.Layout(
                        title=dict(
                            text=f"{model_label} (Init {init_label})  |  Valid: {display_label}  |  {len(sub):,} active buoys"
                        )
                    ),
                )
            )
        fig.frames = frames
        initial_title = f"{model_label} (Init {init_label})  |  Valid: {frame_labels[0]}  |  {len(first_buoy):,} active buoys"
    else:
        frame_labels = df["time_label"].unique().tolist()
        first_buoy = df[df["time_label"] == frame_labels[0]]
        fig = go.Figure(
            data=[
                go.Scattergeo(
                    lat=first_buoy["latitude"],
                    lon=first_buoy["longitude"],
                    mode="markers",
                    name=f"{model_label} Buoys",
                    customdata=first_buoy["buoy_id"],
                    marker=dict(size=7, color="#f59e0b", opacity=0.95, line=dict(width=0.9, color="#0b1120")),
                    hovertemplate="<b>Buoy %{customdata}</b><br>Lat: %{lat:.2f}°, Lon: %{lon:.2f}°<extra></extra>",
                )
            ]
        )
        fig.frames = [
            go.Frame(
                name=t_label,
                traces=[0],
                data=[
                    go.Scattergeo(
                        lat=df[df["time_label"] == t_label]["latitude"],
                        lon=df[df["time_label"] == t_label]["longitude"],
                        customdata=df[df["time_label"] == t_label]["buoy_id"],
                    )
                ],
                layout=go.Layout(
                    title=dict(text=f"{model_label}  |  Buoys: {t_label}  ({(df['time_label'] == t_label).sum():,} active)")
                ),
            )
            for t_label in frame_labels
        ]
        initial_title = f"{model_label}  |  Buoys: {frame_labels[0]}  ({len(first_buoy):,} active)"

    slider_steps = [
        dict(
            method="animate",
            label=t_label,
            args=[[t_label], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))],
        )
        for t_label in frame_labels
    ]

    fig.update_layout(
        title=dict(text=initial_title, x=0.02, y=0.97, font=dict(color="#f1f5f9", size=15)),
        geo=dict(
            projection_type="natural earth",
            resolution=110,
            showcoastlines=True,
            coastlinecolor="#38bdf8",
            coastlinewidth=1.0,
            showland=True,
            landcolor="#1e293b",
            showocean=True,
            oceancolor="#0b1120",
            showcountries=True,
            countrycolor="#334155",
            countrywidth=0.5,
            showframe=False,
            lataxis=dict(range=[-80, 85], showgrid=True, gridcolor="#1e293b"),
            lonaxis=dict(range=[-180, 180], showgrid=True, gridcolor="#1e293b"),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.02,
                y=0.06,
                xanchor="left",
                yanchor="bottom",
                bgcolor="#1e293b",
                bordercolor="#38bdf8",
                font=dict(color="#f1f5f9"),
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[None, dict(frame=dict(duration=400, redraw=True), transition=dict(duration=0), fromcurrent=True)],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.16,
                y=0.04,
                len=0.81,
                pad=dict(t=10, b=10),
                bgcolor="#1e293b",
                activebgcolor="#38bdf8",
                bordercolor="#334155",
                font=dict(color="#cbd5e1", size=10),
                currentvalue=dict(prefix="Valid Time: ", visible=True, xanchor="left", font=dict(color="#38bdf8", size=13)),
                steps=slider_steps,
            )
        ],
        margin=dict(l=0, r=0, t=38, b=0),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        dragmode="pan",
        showlegend=False,
        uirevision="keep-map-view",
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

    parsed_models = {name: parse_model_entry(entry) for name, entry in models_cfg.items()}
    model_names = list(parsed_models.keys())
    default_model = model_names[0]

    model_cycles = {
        name: discover_cycles_for_model(info, config_dir)
        for name, info in parsed_models.items()
    }

    model_buoy_dfs: dict[str, pd.DataFrame] = {}
    for name, info in parsed_models.items():
        if not info.get("matchup_path"):
            raise ValueError(f"Model '{name}' is missing 'matchup_path' in YAML config.")
        print(f"Loading buoy frames ({frame_freq}) for {name}: {info['matchup_path']}", flush=True)
        model_buoy_dfs[name] = load_buoy_frames(info["matchup_path"], config_dir, freq=frame_freq)
        print(
            f"  -> {model_buoy_dfs[name]['time_label'].nunique()} frames, "
            f"{len(model_cycles[name])} init cycle(s).",
            flush=True,
        )

    var_keys = config.get("variables") or ["hs", "wnd", "mwp"]
    var_options = [
        {"label": GRIB_CANDIDATES.get(v, ([v], v.upper(), ""))[1], "value": v}
        for v in var_keys
    ]

    default_cycles = model_cycles[default_model]
    init_options = [{"label": k, "value": k} for k in default_cycles.keys()]
    default_init = init_options[0]["value"] if init_options else None

    app = Dash(__name__, title="SOFAR Buoy & Model Explorer")
    label_style = {
        "color": "#94a3b8",
        "fontSize": "11px",
        "fontWeight": "600",
        "textTransform": "uppercase",
        "marginBottom": "3px",
        "display": "block",
    }

    app.layout = html.Div(
        style={
            "backgroundColor": "#0b1120",
            "height": "100vh",
            "width": "100vw",
            "margin": "0",
            "padding": "0",
            "display": "flex",
            "flexDirection": "column",
            "overflow": "hidden",
            "fontFamily": "Inter, system-ui, sans-serif",
        },
        children=[
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "flex-end",
                    "gap": "16px",
                    "padding": "8px 16px",
                    "backgroundColor": "#131c31",
                    "borderBottom": "1px solid #2a3b63",
                    "flexShrink": "0",
                },
                children=[
                    html.Div([
                        html.Label("Model", style=label_style),
                        dcc.Dropdown(
                            id="model-dropdown",
                            options=[{"label": m, "value": m} for m in model_names],
                            value=default_model,
                            clearable=False,
                            style={"width": "160px", "fontSize": "13px", "color": "#0f172a"},
                        ),
                    ]),
                    html.Div([
                        html.Label("Model Init Time", style=label_style),
                        dcc.Dropdown(
                            id="init-time-dropdown",
                            options=init_options,
                            value=default_init,
                            placeholder="No model grids found",
                            clearable=True,
                            style={"width": "210px", "fontSize": "13px", "color": "#0f172a"},
                        ),
                    ]),
                    html.Div([
                        html.Label("Background Variable", style=label_style),
                        dcc.Dropdown(
                            id="var-dropdown",
                            options=var_options,
                            value=var_keys[0],
                            clearable=False,
                            style={"width": "240px", "fontSize": "13px", "color": "#0f172a"},
                        ),
                    ]),
                ],
            ),
            dcc.Graph(
                id="world-base-map",
                style={"flex": "1", "width": "100vw"},
                config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["autoScale2d"]},
            ),
        ],
    )

    @app.callback(
        Output("init-time-dropdown", "options"),
        Output("init-time-dropdown", "value"),
        Input("model-dropdown", "value"),
    )
    def update_init_options(selected_model: str):
        cycles = model_cycles.get(selected_model, {})
        opts = [{"label": k, "value": k} for k in cycles.keys()]
        return opts, (opts[0]["value"] if opts else None)

    @app.callback(
        Output("world-base-map", "figure"),
        Input("model-dropdown", "value"),
        Input("init-time-dropdown", "value"),
        Input("var-dropdown", "value"),
    )
    def update_map(selected_model: str, selected_init: str | None, selected_var: str):
        df = model_buoy_dfs[selected_model]
        cycles = model_cycles.get(selected_model, {})
        grid_frames: list[tuple[str, int, pd.DataFrame]] = []
        grid_label, grid_units = "", ""

        if selected_init and selected_init in cycles:
            f_files = find_forecast_files_for_cycle(
                cycles[selected_init],
                step_hours=step_hours,
                max_forecast_hours=max_forecast_hours,
            )
            for valid_dt, fhr, f_path in f_files:
                gdf, lbl, units = load_model_grid_slice(f_path, selected_var, stride=stride)
                if gdf is not None and not gdf.empty:
                    grid_frames.append((valid_dt.strftime("%Y-%m-%d %H:%MZ"), fhr, gdf))
                    grid_label, grid_units = lbl, units

        return build_animated_map(
            df,
            selected_model,
            init_label=selected_init or "None",
            grid_frames=grid_frames or None,
            grid_var_label=grid_label,
            grid_units=grid_units,
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch animated SOFAR Dash buoy & model map.")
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

    print(f"Starting Dash buoy & model map on http://127.0.0.1:{port} ...", flush=True)
    runner = app.run if hasattr(app, "run") else app.run_server
    runner(host=args.host, port=port, debug=False)


if __name__ == "__main__":
    main()