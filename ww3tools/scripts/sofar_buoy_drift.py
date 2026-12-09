"""
Distance each Sofar buoy travels per time window.
Usage: python sofar_buoy_drift.py --config sofar_buoy_drift.yaml
"""
import argparse
import logging
import os

import yaml

from ww3tools import sofar_tools as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config file")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    outdir = cfg["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logging.basicConfig(filename=os.path.join(outdir, "sofar_buoy_drift.log"),
                        level=logging.INFO, format="%(asctime)s %(message)s")

    positions = sf.load_buoy_positions(cfg["input_files"], cfg.get("start_date"), cfg.get("end_date"))
    logging.info("Loaded %d positions for %d buoys", len(positions), positions["buoy_id"].nunique())

    for window in cfg["window_hours"]:
        windows, summary = sf.compute_buoy_drift(positions, window, cfg["max_gap_hours"])
        summary.to_csv(os.path.join(outdir, f"buoy_drift_summary_{window}h.csv"), index=False, float_format="%.3f")
        logging.info("%s h: %d buoys, mean %.2f km per window",
                     window, len(summary), windows["distance_km"].mean())


if __name__ == "__main__":
    main()