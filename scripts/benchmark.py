#!/usr/bin/env python3
"""Benchmark epflear_c, epflear_c_simd, epflear_arm64, and NumPy on NYISO 2024-2025.

Writes canonical empirical + performance receipt to `results/nyiso_nyc_receipt.json`
with zero private hostnames or absolute user paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from python.epflear_ref import (
    build_lear_design,
    load_nyiso_panel,
    pack_input_bin,
    read_output_bin,
    solve_epflear_numpy,
)

PANEL_CSV = REPO_ROOT / "data" / "nyiso_nyc_panel_2024_2025.csv"
RECEIPT_PATH = REPO_ROOT / "results" / "nyiso_nyc_receipt.json"
DIST_DIR = REPO_ROOT / "dist"

# Canonical NYISO 2024-2025 LEAR specification (Lago et al. 2021)
SPEC = {
    "windows": (56, 84, 364),
    "t_start": 364,
    "n_lam": 36,
    "lambda_min_ratio": 0.02,
    "max_iter": 100,
    "criterion": 0,  # AICc
    "criterion_name": "AICc",
    "nw_lags": 6,
    "cd_tol": 1e-4,
    "ridge_alpha": 0.05,
    "df_cap_frac": 0.50,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_arm64_binary(bin_path: Path) -> dict[str, int]:
    disasm = subprocess.check_output(["otool", "-tV", str(bin_path)], text=True)
    lines = [ln for ln in disasm.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    udf_cnt = sum(1 for ln in lines if re.search(r"\budf\b", ln, re.IGNORECASE))
    x18_cnt = sum(1 for ln in lines if re.search(r"\b[xw]18\b", ln, re.IGNORECASE))
    neon_cnt = sum(1 for ln in lines if re.search(r"\.(2d|16b)\b", ln))
    return {
        "bytes": bin_path.stat().st_size,
        "instructions": len(lines),
        "neon_instructions": neon_cnt,
        "udf_count": udf_cnt,
        "x18_count": x18_cnt,
    }


def cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or platform.machine()


def run_engine_timed(bin_path: Path, in_path: Path, out_path: Path, repeats: int) -> tuple[list[float], dict[str, object]]:
    times: list[float] = []
    last_res: dict[str, object] = {}
    for _ in range(repeats):
        subprocess.run([str(bin_path), str(in_path), str(out_path)], check=True)
        last_res = read_output_bin(out_path)
        times.append(float(last_res["elapsed_sec"]))
    return times, last_res


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark epflear-silicon engines on NYISO 2024-2025")
    parser.add_argument("--repeats", type=int, default=3, help="Timed runs per compiled engine on full 360d NYISO")
    parser.add_argument("--numpy-days", type=int, default=5, help="Days for Python/NumPy parity & speedup slice")
    args = parser.parse_args()

    bin_c = DIST_DIR / "epflear_c"
    bin_simd = DIST_DIR / "epflear_c_simd"
    bin_arm = DIST_DIR / "epflear_arm64"
    for b in (bin_c, bin_simd, bin_arm):
        if not b.is_file():
            raise FileNotFoundError(f"Missing compiled binary: {b.name}")

    dates, Y, L1, L2, dow = load_nyiso_panel(PANEL_CSV)
    adates, X, Y_al, Y_naive_all = build_lear_design(dates, Y, L1, L2, dow)
    t_start = int(SPEC["t_start"])
    n_test = X.shape[0] - t_start
    Y_naive_test = Y_naive_all[t_start:]
    Y_test = Y_al[t_start:]
    test_dates = adates[t_start:]
    lam_ratio = float(SPEC["lambda_min_ratio"] ** (1.0 / (SPEC["n_lam"] - 1)))

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_full = tdp / "nyiso_full.bin"
        out_c = tdp / "out_c.bin"
        out_s = tdp / "out_s.bin"
        out_a = tdp / "out_a.bin"
        pack_input_bin(
            in_full, X, Y_al, Y_naive_test,
            windows=SPEC["windows"],
            t_start=t_start,
            n_test=n_test,
            n_lam=SPEC["n_lam"],
            max_iter=SPEC["max_iter"],
            criterion=SPEC["criterion"],
            nw_lags=SPEC["nw_lags"],
            lambda_ratio=lam_ratio,
            cd_tol=SPEC["cd_tol"],
            ridge_alpha=SPEC["ridge_alpha"],
            df_cap_frac=SPEC["df_cap_frac"],
        )

        print(f"Benchmarking full NYISO panel (n_test={n_test} days = {n_test * 24} hourly forecasts, repeats={args.repeats})...")
        t_c, res_c = run_engine_timed(bin_c, in_full, out_c, args.repeats)
        t_s, res_s = run_engine_timed(bin_simd, in_full, out_s, args.repeats)
        t_a, res_a = run_engine_timed(bin_arm, in_full, out_a, args.repeats)

        med_c = statistics.median(t_c)
        med_s = statistics.median(t_s)
        med_a = statistics.median(t_a)

        # Compute-phase (SYRK+GEMM+Cholesky) microbenchmark on 360d (max_iter=1, n_lam=2)
        in_phase = tdp / "nyiso_phase.bin"
        out_p = tdp / "out_p.bin"
        pack_input_bin(
            in_phase, X, Y_al, Y_naive_test,
            windows=SPEC["windows"],
            t_start=t_start,
            n_test=n_test,
            n_lam=2,
            max_iter=1,
            criterion=0,
            nw_lags=SPEC["nw_lags"],
            lambda_ratio=0.5,
            cd_tol=1e-4,
            ridge_alpha=SPEC["ridge_alpha"],
            df_cap_frac=SPEC["df_cap_frac"],
        )
        tp_c, _ = run_engine_timed(bin_c, in_phase, out_p, 3)
        tp_s, _ = run_engine_timed(bin_simd, in_phase, out_p, 3)
        tp_a, _ = run_engine_timed(bin_arm, in_phase, out_p, 3)
        med_pc = statistics.median(tp_c)
        med_ps = statistics.median(tp_s)
        med_pa = statistics.median(tp_a)

        # NumPy reference parity + timing slice (n_days = args.numpy_days)
        nd = args.numpy_days
        in_py = tdp / "nyiso_py_slice.bin"
        out_py_a = tdp / "out_py_a.bin"
        pack_input_bin(
            in_py, X, Y_al, Y_naive_test[:nd],
            windows=SPEC["windows"],
            t_start=t_start,
            n_test=nd,
            n_lam=SPEC["n_lam"],
            max_iter=SPEC["max_iter"],
            criterion=SPEC["criterion"],
            nw_lags=min(SPEC["nw_lags"], nd - 1),
            lambda_ratio=lam_ratio,
            cd_tol=SPEC["cd_tol"],
            ridge_alpha=SPEC["ridge_alpha"],
            df_cap_frac=SPEC["df_cap_frac"],
        )
        t_py0 = time.perf_counter()
        res_py = solve_epflear_numpy(
            X, Y_al, Y_naive_test[:nd],
            windows=SPEC["windows"],
            t_start=t_start,
            n_test=nd,
            n_lam=SPEC["n_lam"],
            max_iter=SPEC["max_iter"],
            criterion=SPEC["criterion"],
            nw_lags=min(SPEC["nw_lags"], nd - 1),
            lambda_ratio=lam_ratio,
            cd_tol=SPEC["cd_tol"],
            ridge_alpha=SPEC["ridge_alpha"],
            df_cap_frac=SPEC["df_cap_frac"],
        )
        t_py = time.perf_counter() - t_py0
        _, res_py_a = run_engine_timed(bin_arm, in_py, out_py_a, 3)
        t_arm_slice = float(res_py_a["elapsed_sec"])

    # Cross-engine parity checks
    parity_arm_vs_c = {
        "max_abs_diff_ens": float(np.max(np.abs(res_a["forecasts_ens"] - res_c["forecasts_ens"]))),
        "max_abs_diff_win": float(np.max(np.abs(res_a["forecasts_win"] - res_c["forecasts_win"]))),
        "max_abs_diff_ridge": float(np.max(np.abs(res_a["forecasts_ridge"] - res_c["forecasts_ridge"]))),
        "max_abs_diff_metrics": float(np.max(np.abs(res_a["metrics"] - res_c["metrics"]))),
        "max_abs_diff_dm_daily": float(np.max(np.abs(res_a["dm_daily"] - res_c["dm_daily"]))),
        "max_abs_diff_hln_hourly": float(np.max(np.abs(res_a["hln_hourly"] - res_c["hln_hourly"]))),
    }
    parity_arm_vs_simd = {
        "max_abs_diff_ens": float(np.max(np.abs(res_a["forecasts_ens"] - res_s["forecasts_ens"]))),
        "max_abs_diff_win": float(np.max(np.abs(res_a["forecasts_win"] - res_s["forecasts_win"]))),
        "max_abs_diff_ridge": float(np.max(np.abs(res_a["forecasts_ridge"] - res_s["forecasts_ridge"]))),
        "max_abs_diff_metrics": float(np.max(np.abs(res_a["metrics"] - res_s["metrics"]))),
        "max_abs_diff_dm_daily": float(np.max(np.abs(res_a["dm_daily"] - res_s["dm_daily"]))),
        "max_abs_diff_hln_hourly": float(np.max(np.abs(res_a["hln_hourly"] - res_s["hln_hourly"]))),
    }
    parity_arm_vs_numpy = {
        "slice_days": nd,
        "max_abs_diff_ens": float(np.max(np.abs(res_py_a["forecasts_ens"] - res_py["forecasts_ens"]))),
        "max_abs_diff_metrics": float(np.max(np.abs(res_py_a["metrics"] - res_py["metrics"]))),
        "max_abs_diff_dm_daily": float(np.max(np.abs(res_py_a["dm_daily"] - res_py["dm_daily"]))),
    }

    # Assemble empirical metrics & DM/HLN tables
    model_names = ["LEAR-56d", "LEAR-84d", "LEAR-364d", "LEAR-Ensemble", "Ridge-364d", "Seasonal-Naive"]
    metrics_dict: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(model_names):
        mae, rmse, smape, rmae = [float(x) for x in res_a["metrics"][idx]]
        metrics_dict[name] = {
            "mae_usd_mwh": round(mae, 6),
            "rmse_usd_mwh": round(rmse, 6),
            "smape_pct": round(smape, 6),
            "rmae": round(rmae, 6),
        }

    comp_keys = [
        "lear_ens_vs_naive_l1",
        "lear_ens_vs_naive_l2",
        "lear_ens_vs_ridge_l1",
        "lear_ens_vs_ridge_l2",
    ]
    dm_tests: dict[str, dict[str, object]] = {}
    df_t = n_test - 1
    for c, key in enumerate(comp_keys):
        dm_d = float(res_a["dm_daily"][c])
        hln_d = float(res_a["hln_daily"][c])
        p_d = float(2.0 * stats.t.sf(abs(hln_d), df=df_t))
        dm_h = [float(x) for x in res_a["dm_hourly"][c]]
        hln_h = [float(x) for x in res_a["hln_hourly"][c]]
        p_h = [float(2.0 * stats.t.sf(abs(x), df=df_t)) for x in hln_h]
        sig_05 = sum(1 for x, p in zip(hln_h, p_h) if x < 0.0 and p < 0.05)
        dm_tests[key] = {
            "dm_daily": round(dm_d, 6),
            "hln_daily": round(hln_d, 6),
            "hln_daily_p_value": p_d,
            "dm_hourly": [round(x, 6) for x in dm_h],
            "hln_hourly": [round(x, 6) for x in hln_h],
            "hln_hourly_p_value": p_h,
            "hours_lear_sig_better_p05": sig_05,
        }

    # Hourly accuracy profile + daily series for publication-grade charts
    fc_ens = res_a["forecasts_ens"]
    fc_ridge = res_a["forecasts_ridge"]
    hourly_profile = {
        "hour": list(range(24)),
        "mean_actual_lbmp": [round(float(x), 4) for x in np.mean(Y_test, axis=0)],
        "mae_lear_ens": [round(float(x), 4) for x in np.mean(np.abs(Y_test - fc_ens), axis=0)],
        "mae_ridge": [round(float(x), 4) for x in np.mean(np.abs(Y_test - fc_ridge), axis=0)],
        "mae_naive": [round(float(x), 4) for x in np.mean(np.abs(Y_test - Y_naive_test), axis=0)],
        "mean_active_df_56d": [round(float(x), 3) for x in np.mean(res_a["active_df"][0], axis=0)],
        "mean_active_df_84d": [round(float(x), 3) for x in np.mean(res_a["active_df"][1], axis=0)],
        "mean_active_df_364d": [round(float(x), 3) for x in np.mean(res_a["active_df"][2], axis=0)],
    }

    daily_series = {
        "dates": test_dates,
        "actual_daily_mean_lbmp": [round(float(x), 4) for x in np.mean(Y_test, axis=1)],
        "lear_ens_daily_mean_lbmp": [round(float(x), 4) for x in np.mean(fc_ens, axis=1)],
        "ridge_daily_mean_lbmp": [round(float(x), 4) for x in np.mean(fc_ridge, axis=1)],
        "naive_daily_mean_lbmp": [round(float(x), 4) for x in np.mean(Y_naive_test, axis=1)],
    }

    arm_info = inspect_arm64_binary(bin_arm)
    receipt = {
        "schema_version": 1,
        "project": "epflear-silicon",
        "hardware": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.mac_ver()[0]}",
        },
        "dataset": {
            "source": "NYISO MIS Public CSV Archive (damlbmp_zone + day-ahead isolf)",
            "zone": "N.Y.C.",
            "ptid": 61761,
            "panel_start": dates[0],
            "panel_end": dates[-1],
            "panel_days": len(dates),
            "panel_hours": len(dates) * 24,
            "oos_start": test_dates[0],
            "oos_end": test_dates[-1],
            "oos_days": n_test,
            "oos_hours": n_test * 24,
            "features_per_hour": int(X.shape[1]),
        },
        "specification": {
            "windows": list(SPEC["windows"]),
            "n_lam": SPEC["n_lam"],
            "lambda_min_ratio": SPEC["lambda_min_ratio"],
            "max_iter": SPEC["max_iter"],
            "criterion": SPEC["criterion_name"],
            "nw_lags": SPEC["nw_lags"],
            "cd_tol": SPEC["cd_tol"],
            "ridge_alpha": SPEC["ridge_alpha"],
            "df_cap_frac": SPEC["df_cap_frac"],
        },
        "binaries": {
            "epflear_c": {"bytes": bin_c.stat().st_size, "sha256": sha256_file(bin_c)},
            "epflear_c_simd": {"bytes": bin_simd.stat().st_size, "sha256": sha256_file(bin_simd)},
            "epflear_arm64": {**arm_info, "sha256": sha256_file(bin_arm)},
        },
        "benchmarks": {
            "full_360d_oos": {
                "repeats": args.repeats,
                "epflear_c_sec_runs": [round(x, 6) for x in t_c],
                "epflear_c_simd_sec_runs": [round(x, 6) for x in t_s],
                "epflear_arm64_sec_runs": [round(x, 6) for x in t_a],
                "epflear_c_median_sec": round(med_c, 6),
                "epflear_c_simd_median_sec": round(med_s, 6),
                "epflear_arm64_median_sec": round(med_a, 6),
                "speedup_arm64_vs_c_scalar": round(med_c / med_a, 3),
                "speedup_arm64_vs_c_simd": round(med_s / med_a, 3),
                "cd_updates_c_scalar": int(res_c["cd_updates"]),
                "cd_updates_c_simd": int(res_s["cd_updates"]),
                "cd_updates_arm64": int(res_a["cd_updates"]),
                "l2_gram_gbps_arm64": round((int(res_a["cd_updates"]) * 248 * 8) / med_a / 1e9, 2),
            },
            "gram_syrk_gemm_chol_360d": {
                "epflear_c_median_sec": round(med_pc, 6),
                "epflear_c_simd_median_sec": round(med_ps, 6),
                "epflear_arm64_median_sec": round(med_pa, 6),
                "speedup_arm64_vs_c_scalar": round(med_pc / med_pa, 3),
                "speedup_arm64_vs_c_simd": round(med_ps / med_pa, 3),
            },
            "numpy_slice": {
                "slice_days": nd,
                "numpy_sec": round(t_py, 6),
                "arm64_sec": round(t_arm_slice, 6),
                "speedup_arm64_vs_numpy": round(t_py / t_arm_slice, 2),
            },
        },
        "parity": {
            "arm64_vs_c_scalar": parity_arm_vs_c,
            "arm64_vs_c_simd": parity_arm_vs_simd,
            "arm64_vs_numpy_slice": parity_arm_vs_numpy,
        },
        "empirical_metrics": metrics_dict,
        "sparsity_avg_active_features": {
            "LEAR-56d": round(float(np.mean(res_a["active_df"][0])), 3),
            "LEAR-84d": round(float(np.mean(res_a["active_df"][1])), 3),
            "LEAR-364d": round(float(np.mean(res_a["active_df"][2])), 3),
        },
        "dm_hln_tests": dm_tests,
        "hourly_profile": hourly_profile,
        "daily_series": daily_series,
    }

    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {RECEIPT_PATH.name}:")
    print(f"  Full 360d median: C scalar={med_c:.4f}s | NEON-C={med_s:.4f}s | ARM64+NEON={med_a:.4f}s")
    print(f"  Speedups (full) : {med_c / med_a:.2f}x vs C scalar | {med_s / med_a:.2f}x vs NEON-C")
    print(f"  Speedups (SYRK) : {med_pc / med_pa:.2f}x vs C scalar | {med_ps / med_pa:.2f}x vs NEON-C")
    print(f"  Speedup (NumPy) : {t_py / t_arm_slice:.1f}x vs NumPy ({nd}d slice: {t_py:.3f}s vs {t_arm_slice:.4f}s)")
    print(f"  LEAR-Ensemble   : MAE=${metrics_dict['LEAR-Ensemble']['mae_usd_mwh']:.4f}/MWh, "
          f"RMSE=${metrics_dict['LEAR-Ensemble']['rmse_usd_mwh']:.4f}/MWh, "
          f"rMAE={metrics_dict['LEAR-Ensemble']['rmae']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
