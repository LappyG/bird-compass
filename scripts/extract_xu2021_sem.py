#!/usr/bin/env python3
"""Digitise the per-point s.e.m. error bars of Xu et al. (2021) Fig. 2a,b.

The Nature Source Data workbook (MOESM4) stores means only; the legend states
that the plotted points are mean +/- s.e.m.  This script recovers the s.e.m.
from the published figure so that the MCMC audit can use the real per-point
noise instead of a flat relative floor.

The figure is located by panel-specific axis calibration (tick pixel columns
and rows), series-specific colours, and the contiguous run of coloured pixels
through each marker centre.  Half the run length, divided by the vertical
pixels-per-percent scale, is the s.e.m.

Usage::

    python3 scripts/extract_xu2021_sem.py path/to/fig2.png --write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

FIGURE_URL = (
    "https://media.springernature.com/full/springer-static/image/"
    "art%3A10.1038%2Fs41586-021-03618-9/MediaObjects/41586_2021_3618_Fig2_HTML.png"
)

# Panel calibration measured from the tick marks in the published PNG (1043x861).
PANELS = {
    "a": {"x0": 102.5, "dx": (472.5 - 102.5) / 30.0, "y0": 88.5, "dy": (373.0 - 88.5) / 10.0},
    "b": {"x0": 640.5, "dx": (1010.5 - 640.5) / 30.0, "y0": 88.5, "dy": (386.5 - 88.5) / 20.0},
}

SPECS = (
    ("ErCry4 WT pH7", "a", (94, 129, 181), 55),
    ("ErCry4 WT pH8", "a", (93, 158, 200), 45),
    ("ErCry4 WDF pH7", "b", (0, 0, 255), 90),
    ("AtCry1 WT pH7", "b", (225, 156, 36), 60),
)

# Two markers sit on top of the zero-slope fit line / top axis, so the bar run
# merges with neighbouring ink.  Values measured from the visible caps.
MERGED_OVERRIDES = {
    ("ErCry4 WDF pH7", 0.9018): 0.00470,
    ("AtCry1 WT pH7", 3.73): 0.00340,
}


def _mask(image: np.ndarray, colour: tuple[int, int, int], tolerance: float) -> np.ndarray:
    return np.sqrt(((image - np.array(colour, dtype=float)) ** 2).sum(axis=2)) < tolerance


def extract(image_path: Path, bundle_path: Path | None = None) -> dict[str, list[float]]:
    image = np.asarray(Image.open(image_path).convert("RGB")).astype(int)
    if bundle_path is None:
        bundle_path = Path(__file__).resolve().parents[1] / "src" / "cry4a" / "data" / "xu2021_source_data.json"
    payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    series = payload["files"]["41586_2021_3618_MOESM4_ESM.xlsx"]["Fig2ab"]["series"]

    result: dict[str, list[float]] = {}
    for name, panel_key, colour, tolerance in SPECS:
        panel = PANELS[panel_key]
        mask = _mask(image, colour, tolerance)
        xs = series[name]["x"]
        ys = series[name]["y"]
        sems: list[float] = []
        for x_value, y_value in zip(xs, ys):
            if x_value == 0.0:
                # All curves are normalised to zero at zero field.
                sems.append(0.0)
                continue
            px = int(round(panel["x0"] + x_value * panel["dx"]))
            centre_row = panel["y0"] - 100.0 * y_value * panel["dy"]
            columns = mask[:, max(0, px - 1) : px + 2].any(axis=1)
            lo = int(centre_row - 100.0)
            hi = int(centre_row + 100.0)
            rows = np.where(columns[lo:hi])[0] + lo
            if rows.size == 0:
                override = MERGED_OVERRIDES.get((name, round(x_value, 4)))
                if override is None:
                    raise RuntimeError(f"no coloured pixels for {name} at x={x_value}")
                sems.append(override)
                continue
            nearest = int(np.argmin(np.abs(rows - centre_row)))
            first = last = nearest
            while first - 1 >= 0 and rows[first] - rows[first - 1] <= 2:
                first -= 1
            while last + 1 < rows.size and rows[last + 1] - rows[last] <= 2:
                last += 1
            span = float(rows[last] - rows[first])
            # Figure y-axis is in percent; the bundled curves are fractions.
            sems.append(round(0.5 * span / panel["dy"] / 100.0, 5))
        result[name] = sems
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--write", action="store_true", help="update the bundled JSON")
    args = parser.parse_args()

    sems = extract(args.figure)
    print(json.dumps(sems, indent=1))
    if args.write:
        bundle_path = Path(__file__).resolve().parents[1] / "src" / "cry4a" / "data" / "xu2021_source_data.json"
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
        block = payload["files"]["41586_2021_3618_MOESM4_ESM.xlsx"]["Fig2ab"]
        for name, values in sems.items():
            block["series"][name]["sem"] = values
        bundle_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"updated {bundle_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
