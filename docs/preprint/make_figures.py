#!/usr/bin/env python3
"""Build the figures for the v1.1.0 preprint from saved campaign results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CKPT = ROOT / "results" / "heavy_campaign" / "checkpoints"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.2,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

COLOURS = ["#1b4f72", "#2e86c1", "#c0392b", "#d68910", "#117a65"]


def fig1_sw_vs_field() -> None:
    fields = np.array([0.05, 0.5, 3.0, 21.6])
    real = {
        "dim 3456 (4 FAD + 4 Trp nuclei)": ([5.48, 4.64, -0.62, -0.23], "o", COLOURS[0]),
        "dim 6912 (5 FAD + 4 Trp nuclei)": ([5.95, 4.99, -0.51, -0.10], "s", COLOURS[1]),
    }
    full = [3.734, 3.940, 4.196, 5.0007]
    ref = [2.8374, 2.9531, 4.3986, 5.0257]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.45))
    ax = axes[0]
    for (label, (bias, marker, colour)) in real.items():
        ax.plot(fields, bias, marker=marker, color=colour, label=label, ms=3.5)
    ax.axhline(0.0, color="0.5", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(fields)
    ax.set_xticklabels(["0.05", "0.5", "3", "21.6"])
    ax.set_xlabel("applied field (mT)")
    ax.set_ylabel("SW bias (percentage points)")
    ax.set_title("(a) real FAD/Trp tensors")
    ax.set_ylim(-1.6, 6.9)
    ax.legend(frameon=False, loc="lower left", fontsize=6.8)

    ax = axes[1]
    nuclei = np.array([1, 2, 4, 6, 8, 10, 11, 12])
    bias_50 = np.array([3.91, 5.81, -1.81, 3.33, 2.00, 3.35, 3.44, 3.50])
    bias_3000 = np.array([1.07, 0.74, 0.59, 0.36, -0.15, 0.06, 0.01, 0.03])
    bias_21600 = np.array([1.07, 0.74, 0.59, 0.36, -0.14, 0.06, 0.01, 0.03])
    ax.plot(nuclei, bias_50, "o-", color=COLOURS[2], label="50 µT", ms=3.5)
    ax.plot(nuclei, bias_3000, "s-", color=COLOURS[0], label="3 mT", ms=3.5)
    ax.plot(nuclei, bias_21600, "^-", color=COLOURS[4], label="21.6 mT", ms=3.5)
    ax.axhline(0.0, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("number of coupled nuclei $N$")
    ax.set_ylabel("SW bias (percentage points)")
    ax.set_title("(b) synthetic pair, exact quantum reference")
    ax.set_ylim(-2.6, 6.9)
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)
    fig.savefig(OUT / "fig1_sw_bias.pdf")
    plt.close(fig)


def fig2_m5_map() -> None:
    data = np.load(CKPT / "stage2_m5_phase_diagram.npz")
    r = data["r_stds"] / 1e7
    b = data["sigmas_b0"]
    peak = data["peak_ratio"][:, :, 0]
    rms = data["rms_ratio"][:, :, int(np.argmax(data["sigmas_th"]))]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, values, title in (
        (axes[0], peak, "(a) peak M5/M3, $\\sigma_\\theta=0$"),
        (axes[1], rms, "(b) RMS M5/M3, maximal $\\sigma_\\theta$"),
    ):
        mesh = ax.pcolormesh(r, b, values.T, shading="auto", cmap="RdBu_r",
                             vmin=0.0, vmax=1.6)
        cs = ax.contour(r, b, values.T, levels=[1.0], colors="k", linewidths=0.7)
        ax.clabel(cs, fmt="1.0", fontsize=6)
        ax.set_xlabel("$r_{\\rm std}$ ($10^7$ s$^{-1}$)")
        ax.set_title(title)
        fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046)
    axes[0].set_ylabel("$\\sigma_{B_0}$ (fractional)")
    fig.savefig(OUT / "fig2_m5_map.pdf")
    plt.close(fig)


def fig3_eig(path: Path, legacy_path: Path | None, name: str) -> None:
    new = json.loads(path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35))
    if legacy_path is not None and legacy_path.is_file():
        old = json.loads(legacy_path.read_text(encoding="utf-8"))
        axes[0].plot(
            [r["gates"] for r in old["pcet_pareto"]],
            [r["eig_nats"] for r in old["pcet_pareto"]],
            "o--", color="0.6", label="cold start (v1.0)", ms=3,
        )
        axes[1].plot(
            [r["fields"] for r in old["flavoprotein_pareto"]],
            [r["eig_nats"] for r in old["flavoprotein_pareto"]],
            "o--", color="0.6", label="cold start (v1.0)", ms=3,
        )
    axes[0].plot(
        [r["gates"] for r in new["pcet_pareto"]],
        [r["eig_nats"] for r in new["pcet_pareto"]],
        "o-", color=COLOURS[2], label="warm start (v1.1)", ms=3,
    )
    axes[1].plot(
        [r["fields"] for r in new["flavoprotein_pareto"]],
        [r["eig_nats"] for r in new["flavoprotein_pareto"]],
        "s-", color=COLOURS[0], label="warm start (v1.1)", ms=3,
    )
    axes[0].set_xlabel("number of PCET gates")
    axes[1].set_xlabel("number of flavoprotein fields")
    axes[0].set_ylabel("expected information gain (nats)")
    axes[0].set_title("(a) PCET protocol")
    axes[1].set_title("(b) flavoprotein protocol")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].legend(frameon=False, loc="lower right")
    fig.savefig(OUT / name)
    plt.close(fig)


def fig4_xu() -> None:
    stage4 = json.loads((CKPT / "stage4_summary.json").read_text(encoding="utf-8"))
    labels, means, errs, published = [], [], [], []
    pub_map = {
        "Fig2ab:ErCry4_WT_pH7": (4.9, 1.6),
        "Fig2ab:ErCry4_WDF_pH7": (None, None),
        "Fig2ab:ErCry4_WT_pH8": (None, None),
        "Fig2ab:AtCry1_WT_pH7": (14.3, 1.7),
    }
    pretty = {
        "Fig2ab:ErCry4_WT_pH7": "ErCry4 WT pH 7",
        "Fig2ab:ErCry4_WT_pH8": "ErCry4 WT pH 8",
        "Fig2ab:ErCry4_WDF_pH7": "ErCry4 WDF pH 7",
        "Fig2ab:AtCry1_WT_pH7": "AtCry1 WT pH 7",
    }
    for record in stage4["records"]:
        key = record["dataset_key"]
        labels.append(pretty[key])
        means.append(record["b_half_mean_mT"])
        errs.append(record["b_half_std_mT"])
        published.append(pub_map.get(key, (None, None)))

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    ax.errorbar(means, y, xerr=errs, fmt="o", color=COLOURS[2], ms=4,
                capsize=2, lw=1.0, label="this work (published s.e.m.)")
    for i, (value, err) in enumerate(published):
        if value is not None:
            ax.errorbar([value], [i], xerr=[err], fmt="s", color="0.35", ms=4,
                        capsize=2, lw=0.9, label="Xu et al. (2021)" if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("half-field $B_{1/2}$ (mT)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              ncol=2, fontsize=7)
    fig.savefig(OUT / "fig4_xu.pdf")
    plt.close(fig)


def main() -> None:
    fig1_sw_vs_field()
    fig2_m5_map()
    legacy = CKPT / "archive_stage3_v1" / "stage3_summary.json"
    if (CKPT / "stage3_summary.json").is_file():
        fig3_eig(CKPT / "stage3_summary.json", legacy, "fig3_eig.pdf")
    if (CKPT / "stage4_summary.json").is_file():
        fig4_xu()
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
