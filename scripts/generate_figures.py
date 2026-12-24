#!/usr/bin/env python3
"""Generate publication-grade header and 4-panel empirical/benchmark figure from JSON receipt."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import date
from pathlib import Path

# Keep Matplotlib cache inside system temp dir to avoid home-dir permission issues
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "epflear_mpl_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = REPO_ROOT / "results" / "nyiso_nyc_receipt.json"
ASSETS_DIR = REPO_ROOT / "assets"


def make_header(receipt: dict[str, object]) -> None:
    """Create clean publication-grade header banner (assets/header.jpg) without badges or hype text."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 4.2), dpi=200, facecolor="#0B132B")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B132B")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    # Subtle technical grid
    for x in range(4, 100, 4):
        ax.axvline(x, color="#1C2541", lw=0.5, alpha=0.55)
    for y in range(3, 30, 3):
        ax.axhline(y, color="#1C2541", lw=0.5, alpha=0.55)

    # Right-side real 24-hour diurnal NYISO price profile silhouette from receipt
    hp = receipt["hourly_profile"]
    hrs = np.asarray(hp["hour"], dtype=float)
    mean_p = np.asarray(hp["mean_actual_lbmp"], dtype=float)
    p_norm = (mean_p - mean_p.min()) / max(mean_p.max() - mean_p.min(), 1e-9)
    x_curve = 62.0 + (hrs / 23.0) * 34.0
    y_curve = 6.5 + p_norm * 14.5

    ax.fill_between(x_curve, 5.5, y_curve, color="#3A86FF", alpha=0.16)
    ax.plot(x_curve, y_curve, color="#5BC0BE", lw=2.6, zorder=4)
    ax.scatter(x_curve[::3], y_curve[::3], color="#F4A261", s=26, zorder=5)

    # Sparse L1 stem bars below curve (visualizing Lasso active features per hour)
    df_364 = np.asarray(hp["mean_active_df_364d"], dtype=float)
    df_norm = df_364 / max(df_364.max(), 1e-9)
    for xh, dn in zip(x_curve, df_norm):
        ax.plot([xh, xh], [2.4, 2.4 + dn * 2.4], color="#E76F51", lw=1.6, alpha=0.75)

    ax.text(
        62.0, 23.2,
        "NYISO N.Y.C. 24-Hour Day-Ahead LBMP Profile (2025)",
        color="#A8B8D0", fontsize=9.5, fontweight="medium", family="sans-serif",
    )
    ax.text(
        62.0, 0.9,
        "Delivery Hours 00:00-23:00  |  L1 Active Support Density",
        color="#7C8FA6", fontsize=8.0, family="sans-serif",
    )

    # Left-side clean title block
    ax.text(
        4.2, 21.8,
        "ENERGY ECONOMICS  |  APPLE SILICON ARM64 + NEON",
        color="#5BC0BE", fontsize=9.5, fontweight="bold", family="monospace",
    )
    ax.text(
        4.2, 15.2,
        "epflear-silicon",
        color="#FFFFFF", fontsize=33, fontweight="bold", family="sans-serif",
    )
    ax.text(
        4.2, 10.6,
        "Day-Ahead 24-Hourly Electricity Price Forecasting (LEAR Variant, Apple Silicon)",
        color="#D8E2F0", fontsize=12.5, fontweight="medium", family="sans-serif",
    )
    ax.text(
        4.2, 6.2,
        "Multi-Window Active-Submatrix Lasso Path  •  AICc / BIC Selection  •  DM & HLN (h=1) Tests\n"
        "Standalone ARM64+NEON Mach-O Kernel vs Algorithm-Matched Scalar C & NEON-C on NYISO 2024-2025",
        color="#93A8C4", fontsize=9.3, linespacing=1.55, family="sans-serif",
    )

    out_jpg = ASSETS_DIR / "header.jpg"
    fig.savefig(out_jpg, dpi=200, format="jpeg", pil_kwargs={"quality": 94})
    plt.close(fig)
    print(f"Wrote {out_jpg.name} ({out_jpg.stat().st_size} B)")


def make_benchmark_figure(receipt: dict[str, object]) -> None:
    """Create 4-panel empirical + benchmark figure strictly from results/nyiso_nyc_receipt.json."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8), dpi=200, facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.875, bottom=0.075, wspace=0.22, hspace=0.33)

    ds = receipt["dataset"]
    bm = receipt["benchmarks"]
    em = receipt["empirical_metrics"]
    dm = receipt["dm_hln_tests"]
    hp = receipt["hourly_profile"]
    ser = receipt["daily_series"]
    bins = receipt["binaries"]

    fig.suptitle(
        f"NYISO N.Y.C. Day-Ahead Electricity Price Forecasting (LEAR Variant, {ds['oos_days']}d = {ds['oos_hours']:,} OOS Hours) & Apple Silicon Benchmarks",
        fontsize=13.2, fontweight="bold", color="#0B132B", y=0.965,
    )
    fig.text(
        0.5, 0.927,
        f"Data: NYISO MIS Archive ({ds['panel_start']} to {ds['panel_end']}, P={ds['features_per_hour']})  |  "
        f"Hardware: {receipt['hardware']['cpu']} ({receipt['hardware']['os']})  |  "
        f"ARM64 Binary: {bins['epflear_arm64']['bytes']:,} B (0 dylibs)",
        ha="center", fontsize=9.2, color="#4A5568",
    )

    # --- Panel A: 2025 Daily Mean Day-Ahead LBMP (daily-mean series; legend explicitly states hourly OOS MAE) ---
    ax = axes[0, 0]
    dts = [date.fromisoformat(d) for d in ser["dates"]]
    y_act = np.asarray(ser["actual_daily_mean_lbmp"])
    y_ens = np.asarray(ser["lear_ens_daily_mean_lbmp"])
    y_nai = np.asarray(ser["naive_daily_mean_lbmp"])

    ax.plot(dts, y_nai, color="#CBD5E1", lw=1.0,
            label=f"Seasonal Naive (8,640h MAE ${em['Seasonal-Naive']['mae_usd_mwh']:.2f})")
    ax.plot(dts, y_act, color="#0B132B", lw=1.35, label="Actual NYISO N.Y.C. Daily Mean LBMP")
    ax.plot(dts, y_ens, color="#E63946", lw=1.25, alpha=0.9,
            label=f"LEAR Ensemble (8,640h MAE ${em['LEAR-Ensemble']['mae_usd_mwh']:.2f})")
    ax.set_title("A. 2025 Daily Mean Day-Ahead LBMP (Plotted as 24h Daily Means)", fontweight="bold", loc="left", pad=8)
    ax.set_ylabel("Daily Mean LBMP ($/MWh)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0, loc="upper right")

    # --- Panel B: 24-Hour Diurnal MAE Profile ---
    ax = axes[0, 1]
    hrs = np.asarray(hp["hour"])
    ax.axvspan(14, 20, color="#FEF3C7", alpha=0.55, label="Peak Hours (14:00-20:00)")
    ax.plot(hrs, hp["mae_naive"], color="#94A3B8", lw=1.8, ls="--", marker="o", ms=3.5, label="Seasonal Naive (d-7)")
    ax.plot(hrs, hp["mae_ridge"], color="#2563EB", lw=2.0, marker="s", ms=3.5,
            label=f"Ridge-364d (Hourly MAE ${em['Ridge-364d']['mae_usd_mwh']:.2f})")
    ax.plot(hrs, hp["mae_lear_ens"], color="#D90429", lw=2.3, marker="^", ms=4.2,
            label=f"LEAR Ensemble (rMAE {em['LEAR-Ensemble']['rmae']:.3f})")
    ax.set_title("B. Diurnal Forecast Error by Delivery Hour (00:00-23:00)", fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("Delivery Hour (EST/EDT Normalized)")
    ax.set_ylabel("Hourly Out-of-Sample MAE ($/MWh)")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2, loc="upper left")

    # --- Panel C: Hourly Harvey-Leybourne-Newbold (HLN, h=1) Test Statistics (L1 Loss) ---
    ax = axes[1, 0]
    hln_naive = np.asarray(dm["lear_ens_vs_naive_l1"]["hln_hourly"])
    hln_ridge = np.asarray(dm["lear_ens_vs_ridge_l1"]["hln_hourly"])
    w = 0.40
    ax.bar(hrs - w / 2, hln_naive, width=w, color="#1D3557", alpha=0.88,
           label=(
               f"LEAR vs Naive L1 (Daily HLN={dm['lear_ens_vs_naive_l1']['hln_daily']:.2f}, "
               f"{dm['lear_ens_vs_naive_l1']['hours_lear_sig_better_p05']}/24h p<0.05)"
           ))
    ax.bar(hrs + w / 2, hln_ridge, width=w, color="#2A9D8F", alpha=0.90,
           label=(
               f"LEAR vs Ridge L1 (Daily HLN={dm['lear_ens_vs_ridge_l1']['hln_daily']:.2f}, "
               f"{dm['lear_ens_vs_ridge_l1']['hours_lear_sig_better_p05']}/24h p<0.05)"
           ))
    ax.axhline(-1.9666, color="#DC2626", lw=1.2, ls="--",
               label="5% Two-Sided t(359) = -1.97 (Negative = LEAR Better)")
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_title("C. Hourly HLN (h=1, NW Lags=6) Accuracy Tests (L1 Loss)", fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("Delivery Hour (00:00-23:00)")
    ax.set_ylabel("HLN t-Statistic (h=1, Newey-West 6 Lags)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(min(hln_naive.min(), hln_ridge.min()) - 1.85, 0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8, loc="lower left")

    # --- Panel D: Controlled Interleaved Runtime Across Algorithm-Matched Engines ---
    ax = axes[1, 1]
    full = bm["full_360d_oos"]
    engines = [
        f"Scalar C\n(-fno-vec)\n{bins['epflear_c']['bytes'] / 1024:.1f} KB",
        f"Matched NEON-C\n(<arm_neon.h>)\n{bins['epflear_c_simd']['bytes'] / 1024:.1f} KB",
        f"Raw ARM64+NEON\n(0 dylibs)\n{bins['epflear_arm64']['bytes'] / 1024:.1f} KB",
    ]
    med_t = [
        full["epflear_c_median_sec"],
        full["epflear_c_simd_median_sec"],
        full["epflear_arm64_median_sec"],
    ]
    runs_all = [
        full["epflear_c_sec_runs"],
        full["epflear_c_simd_sec_runs"],
        full["epflear_arm64_sec_runs"],
    ]
    x_pos = np.arange(len(engines))
    colors = ["#94A3B8", "#3B82F6", "#E63946"]
    ax.bar(x_pos, med_t, width=0.50, color=colors, alpha=0.88, zorder=2,
           label=f"Median of {full['repeats']} interleaved rotating trials")

    # Overlay individual interleaved trial timings
    for i, runs in enumerate(runs_all):
        jitter = np.linspace(-0.10, 0.10, len(runs))
        ax.scatter(
            x_pos[i] + jitter, runs,
            color="#0B132B", s=24, zorder=4,
            label="Individual interleaved trials" if i == 0 else None,
        )

    for i, tot in enumerate(med_t):
        spd_scalar = full["epflear_c_median_sec"] / tot
        extra = ""
        if i == 2:
            extra = f"\n({full['speedup_arm64_vs_c_simd']:.2f}x vs NEON-C)"
        ax.text(
            x_pos[i], max(runs_all[i]) + 0.45,
            f"{tot:.2f} s\n{spd_scalar:.2f}x vs Scalar C{extra}",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0B132B",
        )

    ax.set_title("D. Interleaved 360d Runtime (Matched Kernels, max_iter=2000)", fontweight="bold", loc="left", pad=8)
    ax.set_ylabel("Compute Time (seconds, CNTVCT_EL0)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(engines)
    ax.set_ylim(0, max(max(r) for r in runs_all) * 1.28)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper right")

    out_png = ASSETS_DIR / "epflear_benchmark.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_png.name} ({out_png.stat().st_size} B)")


def main() -> int:
    if not RECEIPT_PATH.is_file():
        raise FileNotFoundError(f"Missing receipt {RECEIPT_PATH}; run scripts/benchmark.py first")
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    make_header(receipt)
    make_benchmark_figure(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
