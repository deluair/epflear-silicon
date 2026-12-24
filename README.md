# epflear-silicon

![epflear-silicon header](assets/header.jpg)

**Day-Ahead 24-Hourly Electricity Price Forecasting — Multi-Window Lasso-Estimated AutoRegressive (LEAR, Lago et al. 2021) Coordinate Descent, AICc/BIC Regularization Path, and Diebold-Mariano / Harvey-Leybourne-Newbold Tests in Raw Apple Silicon ARM64+NEON.**

`epflear-silicon` emits a standalone, ad-hoc codesigned Apple Silicon ARM64+NEON Mach-O executable (`dist/epflear_arm64`, **16,688 bytes**, **2,272 instructions**, **290 NEON `.2d`/`.16b` instructions**, **zero `libc`/`libm` imports**, **zero `LC_LOAD_DYLIB` entries**) and benchmarks it against a fair scalar C baseline, a fair `<arm_neon.h>` NEON-C baseline, and a NumPy reference on **two full years of real NYISO New York City (`N.Y.C.`) day-ahead electricity market data (2024–2025, 731 days = 17,544 hourly observations, 360 out-of-sample test days = 8,640 hourly forecasts)**.

---

## Empirical Benchmark & Silicon Performance

![NYISO 2025 LEAR Empirical Accuracy and Apple Silicon Benchmarks](assets/epflear_benchmark.png)

All figures and tables below are derived directly from [`results/nyiso_nyc_receipt.json`](results/nyiso_nyc_receipt.json) on real NYISO Market Information System (MIS) public archives (`2024-01-01` through `2025-12-31`, zone `N.Y.C.`, PTID `61761`).

### 1. Out-of-Sample Forecast Accuracy — NYISO N.Y.C. Day-Ahead LBMP (`2025-01-06` to `2025-12-31`, `360` Days / `8,640` Hours)

Every day $d$ in the 360-day test horizon, all 24 delivery hours ($h = 0, \dots, 23$) are re-estimated using strictly ex-ante information available prior to day-ahead market closure: $P = 247$ Lago et al. (2021) regressors (96 lagged day-ahead prices $p_{d-1}, p_{d-2}, p_{d-3}, p_{d-7}$, 72 day-ahead `N.Y.C.` load forecasts issued on $d-1$, 72 day-ahead `NYCA` system load forecasts issued on $d-1$, and 7 day-of-week dummies) over three rolling calibration windows ($W \in \{56, 84, 364\}$ days) with a 36-point geometric $\lambda$-path ($\varepsilon_\lambda = 0.02$) selected via AICc.

| Model | MAE ($/MWh) | RMSE ($/MWh) | sMAPE (%) | rMAE (vs Naive) | Avg Active Features ($/247$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LEAR-56d** (Lasso, 8-week window) | 9.2508 | 17.5163 | 13.75% | 0.3718 | 10.6 (95.7% sparse) |
| **LEAR-84d** (Lasso, 12-week window) | 9.2730 | 16.8918 | 13.95% | 0.3727 | 13.3 (94.6% sparse) |
| **LEAR-364d** (Lasso, 52-week window) | 8.9286 | 17.0237 | 11.90% | 0.3589 | 13.3 (94.6% sparse) |
| **LEAR Multi-Window Ensemble** | **8.4653** | **16.2542** | **11.91%** | **0.3403** | Ensemble of 56d / 84d / 364d |
| **Ridge-364d** ($\alpha = 0.05$, Cholesky) | 9.2769 | 16.4832 | 13.40% | 0.3729 | 247.0 (dense) |
| **Seasonal Naive** ($p_{d-7,h}$) | 24.8781 | 46.7721 | 29.32% | 1.0000 | 1.0 |

The equal-weight **LEAR Multi-Window Ensemble** outperforms every individual calibration window, cuts MAE by **66.0%** relative to Seasonal Naive (`rMAE = 0.3403`), and cuts MAE by **8.75%** relative to dense `Ridge-364d` (`$8.47` vs `$9.28/MWh`) while selecting on average only `10.6–13.3` non-zero predictors per delivery hour.

### 2. Diebold-Mariano (DM) & Harvey-Leybourne-Newbold (HLN) Accuracy Tests

Two-sided tests on daily multivariate loss differentials ($L_1$ and $L_2$ norms across all 24 hours, Newey-West Bartlett HAC variance with `nw_lags = 6`, Student-$t$ with $df = 359$ degrees of freedom). Negative statistics indicate lower out-of-sample loss for the **LEAR Multi-Window Ensemble**:

| Benchmark Comparison | Daily DM | Daily HLN | Two-Sided $p$-Value | Hours LEAR Sig. Better ($p < 0.05$) |
| :--- | ---: | ---: | ---: | ---: |
| **LEAR Ensemble vs Seasonal Naive ($L_1$)** | -5.5106 | -5.4111 | `1.15e-07` | **24 / 24** |
| **LEAR Ensemble vs Seasonal Naive ($L_2$)** | -3.9326 | -3.8616 | `1.34e-04` | **24 / 24** |
| **LEAR Ensemble vs Ridge-364d ($L_1$)** | -2.8659 | -2.8141 | `5.16e-03` | **13 / 24** |
| **LEAR Ensemble vs Ridge-364d ($L_2$)** | -0.4895 | -0.4807 | `6.31e-01` | 4 / 24 |

Under $L_1$ loss, the LEAR Ensemble beats Seasonal Naive on all 24 hours ($p = 1.15 \times 10^{-7}$) and beats dense Ridge-364d at the 1% significance level ($p = 0.0052$, significantly better in 13 of 24 hours). Under $L_2$ squared loss, LEAR significantly beats Seasonal Naive ($p = 1.34 \times 10^{-4}$), while its advantage over Ridge-364d (`RMSE $16.25` vs `$16.48/MWh`, $p = 0.631$) is not statistically significant because quadratic loss is dominated by a handful of extreme winter/summer price spikes (`$200–$425/MWh`, 213 spike hours in 2024–2025).

### 3. Apple Silicon Performance & Cross-Engine Numerical Parity (`Apple M4`, `Darwin 27.3.1`)

All three compiled engines execute the exact same covariance-update active-set Lasso path, Cholesky Ridge benchmark, forecast metrics, and DM/HLN tests over identical pre-touched buffers and identical `CNTVCT_EL0` / `CNTFRQ_EL0` timer boundaries (`3` timed repeats, median reported):

| Engine | Compiler / Implementation | Binary Size | Full 360d Median | Speedup vs Scalar C | Speedup vs NEON-C | SYRK+GEMM+Chol (360d) | Max Abs Diff vs ARM64 (Ens) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `epflear_c` | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize` | 34,120 B | 44.494 s | 1.00× | 0.34× | 4.645 s | `1.42e-11` |
| `epflear_c_simd` | `clang -O3 -mcpu=native` (`<arm_neon.h>`, 4-wide NEON) | 50,672 B | 15.329 s | 2.90× | 1.00× | 1.432 s | `1.47e-11` |
| **`epflear_arm64`** | **Raw ARM64+NEON Mach-O (`emit_epflear_arm64.py`, 0 dylibs)** | **16,688 B** | **12.658 s** | **3.52×** | **1.21×** | **0.849 s (1.69× vs NEON-C)** | **0.0** |
| `python/epflear_ref.py` | NumPy reference (`5d` parity slice: `10.309s` vs `0.170s`) | — | ~742 s est. | — | — | — | `6.99e-12` (5d slice) |

- **Coordinate-update parity:** `552,604,235` (C scalar), `552,604,183` (NEON-C), `552,604,192` (ARM64+NEON) — within 0.00001% across 552.6 million coordinate updates.
- **Metrics & DM/HLN parity:** Max absolute difference across all 6 models' MAE/RMSE/sMAPE/rMAE is **`7.99e-14`** (`ARM64` vs `NEON-C`) and **`6.39e-14`** (`ARM64` vs `C scalar`); daily DM/HLN max difference is **`5.20e-14`**.

---

## Architecture & Speed-Gain Engineering

1. **Shared-Design Decomposition across 24 Delivery Hours:** Because the Lago et al. (2021) LEAR regressor matrix $X_{d,W} \in \mathbb{R}^{W \times 247}$ is identical across all 24 delivery hours on day $d$, every engine standardizes $X$, computes the symmetric Gram matrix $G = \frac{1}{W} X^T X$, and computes the cross-covariance $C = \frac{1}{W} X^T Y$ **once per $(d, W)$** rather than 24 times, then runs the 24 hourly Lasso paths and Cholesky Ridge solves directly in Gram space.
2. **4×4 Register-Blocked NEON SYRK & GEMM (`v16..v31`):** `fn_syrk_4x4` and `fn_gemm_4x4` keep 16 FP64 NEON accumulators live simultaneously (`8` loads per `16` `fmla.2d`, zero register spills), cutting the 360-day Gram + Ridge compute phase from `1.432 s` (fair NEON-C) to **`0.849 s` (`1.69×` vs NEON-C, `5.47×` vs scalar C)**.
3. **128-Byte Cache-Line Rank-8 Delayed-Flush Active-Set CD (`fn_flush_r_8`):** Rather than reloading and storing the `248`-double residual gradient vector $r$ on every individual active-set update, `epflear_arm64` buffers up to `8` exact sequential coordinate updates `(j_0..j_7, d_0..d_7)` (applying scalar dot corrections $r_j - \sum_b d_b G_{j_b,j}$ before each update so the coordinate sequence stays algebraically identical), then flushes all 8 rows of $G$ into $r$ in a single 128-byte cache-line pass using 8 independent FP64 accumulators (`v0..v3, v16..v19`) and non-serial offset `ldp`/`stp`. Across 552.6M updates, this sustains **86.6 GB/s** reading the 492 KB Gram matrix from Apple M4 L2 cache.
4. **Branchless Soft-Thresholding & Subnormal-Safe IEEE-754 `ln(x)`:** Soft-thresholding executes in 6 branchless FP64 instructions (`fabs`/`fsub`/`fneg`/`fcmp`/`fcsel`). AICc/BIC evaluation uses a standalone 35-instruction Cody-Waite + degree-17 odd-series `fn_log_f64` verified by direct native ARM64 Mach-O probe down to `2^-1074` (`4.94e-324`, relative error `0.00e+00`).

---

## Primary Data Provenance & DST Policy

All 49 monthly NYISO ZIP archives (`5.85 MiB` total) and the derived panel (`data/nyiso_nyc_panel_2024_2025.csv`, `17,544` rows) are SHA-256 pinned in [`data/manifest.json`](data/manifest.json):

- **Day-Ahead Zonal LBMP:** `https://mis.nyiso.com/public/csv/damlbmp/YYYYMM01damlbmp_zone_csv.zip` (`2024-01` through `2025-12`, zone `N.Y.C.`, PTID `61761`).
- **Day-Ahead ISO Load Forecast:** `https://mis.nyiso.com/public/csv/isolf/YYYYMM01isolf_csv.zip` (`2023-12` through `2025-12`). Every delivery day $d$ strictly reads the load forecast issued on day $d-1$ (`(d-1)isolf.csv`) for both `N.Y.C.` and `NYISO` (NYCA total), preventing intraday lookahead leakage.
- **Explicit DST Normalization:**
  - *Spring-forward 23-hour days (`2024-03-10`, `2025-03-09`):* missing hour `02:00` is linearly interpolated as `0.5 * (h01 + h03)` and flagged `spring_interp`.
  - *Fall-back 25-hour days (`2024-11-03`, `2025-11-02`):* duplicate hour `01:00` (EDT/EST) is averaged as `0.5 * (h01_a + h01_b)` and flagged `fall_avg`.

---

## Hardening & Verification Gates

Run the full local verification pipeline (zero GitHub-hosted CI workflows):

```bash
./scripts/verify.sh
```

`verify.sh` enforces 7 gates:
1. Zero `.github` directory and zero private paths/emails.
2. Read-only, fail-closed exact-set SHA-256 verification of all 50 pinned data files (`scripts/fetch_data.py --verify`).
3. Fresh builds of `dist/epflear_c`, `dist/epflear_c_simd`, and `dist/epflear_arm64` with SHA-256 digests printed.
4. Raw Mach-O hygiene: `dist/epflear_arm64 <= 65,536 B` (`16,688 B`), empty `otool -L`, empty `nm -u` (`rc=0`), valid `codesign -vvv`, zero `udf`, zero `x18`/`w18`, `290` NEON `.2d`/`.16b` instructions.
5. `118` pytest tests covering exact exit codes (`1` usage, `2` input I/O, `3` magic, `4` dims/domain, `5` file size, `6` non-finite input, `7` TOCTOU-free aliasing across same path/symlink/hardlink preserving input bytes, `8` output I/O), 4-engine parity across AICc/BIC and edge dimensions, direct native ARM64 subnormal `fn_log_f64` probe, and fail-closed manifest checks.
6. Receipt verification against `results/nyiso_nyc_receipt.json` and presence of generated figures.

To re-run the 3-repeat NYISO benchmark and regenerate figures from scratch:

```bash
python3 scripts/benchmark.py --repeats 3 --numpy-days 5
python3 scripts/generate_figures.py
```

---

## Scope, Limitations & Where We Lose

- **L2 Cache Bandwidth Wall on Full-Gradient CD (`1.21×` vs NEON-C end-to-end):** While our 4×4 register-blocked SYRK/GEMM microkernel beats fair NEON-C by **`1.69×`**, the full 360-day runtime is ~93% dominated by 552.6M coordinate-descent residual updates streaming rows of the 492 KB Gram matrix $G$ (which exceeds Apple M4's 128 KB L1D cache). Rank-8 delayed flush cuts `r` traffic 8× and saturates ~86.6 GB/s of L2 bandwidth, capping the end-to-end gain over fair NEON-C at `1.21×`. An active-submatrix (`G_act[s x s]`) solver would shrink the L1 working set by ~50× for both C and ARM64 at the cost of extra active-set gather/re-sync complexity.
- **Single-Threaded Execution & Platform Lock-In:** `dist/epflear_arm64` is a single-threaded macOS Apple Silicon ARM64 Mach-O binary. Across the 360 independent test days (or 24 independent hourly paths per day), an 8-core multi-threaded C/AMX/Accelerate pipeline would easily outperform single-core ARM64 NEON by 5–8× on throughput.
- **Linear Price-Level Model Without Variance-Stabilizing Transforms:** Following the core linear LEAR specification, we forecast day-ahead LBMP in raw `$/MWh` without `arcsinh` / probability-integral variance-stabilizing transforms, gas/fuel price covariates, or probabilistic conformal intervals. As shown by the `LEAR vs Ridge (L2)` test ($p = 0.631$), linear point forecasts remain sensitive to rare extreme price spikes (`>$200/MWh`), where nonlinear neural ensembles (DNN/N-BEATS) or `arcsinh`-transformed LEAR can improve tail RMSE.
- **AICc / BIC vs Nested $K$-Fold Time-Series CV:** Selecting $\lambda^*$ via AICc/BIC on the in-sample covariance path avoids a 7×–10× CV multiplier (consistent with Lago et al. 2021 Section 3.3), but does not optimize out-of-fold validation loss directly under structural regime shifts.

---

## References

- Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021). *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark*. Applied Energy, 293, 116983.
- Friedman, J., Hastie, T., & Tibshirani, R. (2010). *Regularization paths for generalized linear models via coordinate descent*. Journal of Statistical Software, 33(1), 1–22.
- Diebold, F. X., & Mariano, R. S. (1995). *Comparing predictive accuracy*. Journal of Business & Economic Statistics, 13(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). *Testing the equality of prediction mean squared errors*. International Journal of Forecasting, 13(2), 281–291.

## Author & License

**Md Deluair Hossen** (`deluair@users.noreply.github.com`) — MIT License ([LICENSE](LICENSE)).
