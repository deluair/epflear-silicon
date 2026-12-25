# epflear-silicon

![epflear-silicon header](assets/header.jpg)

**Day-Ahead 24-Hourly Electricity Price Forecasting — Multi-Window LEAR-Variant (Inspired by Lago et al. 2021) Active-Submatrix Coordinate Descent, AICc/BIC Regularization Path, and Diebold-Mariano / Harvey-Leybourne-Newbold ($h=1$) Tests in Raw Apple Silicon ARM64+NEON.**

`epflear-silicon` emits a standalone, ad-hoc codesigned Apple Silicon ARM64+NEON Mach-O executable (`dist/epflear_arm64`, **16,688 bytes**, **2,752 instructions**, **544 NEON `.2d`/`.16b` instructions**, **zero `libc`/`libm` imports**, **zero `LC_LOAD_DYLIB` entries**) and benchmarks it under controlled interleaved rotating trials against **algorithm-matched** Scalar C, `<arm_neon.h>` NEON-C, and NumPy implementations on **two full years of real NYISO New York City (`N.Y.C.`) day-ahead electricity market data (2024–2025, 731 days = 17,544 hourly observations, 360 out-of-sample test days = 8,640 hourly forecasts)**.

---

## Empirical Benchmark & Silicon Performance

![NYISO 2025 LEAR Variant Empirical Accuracy and Apple Silicon Benchmarks](assets/epflear_benchmark.png)

All figures and tables below are derived directly from [`results/nyiso_nyc_receipt.json`](results/nyiso_nyc_receipt.json) on real NYISO Market Information System (MIS) public archives (`2024-01-01` through `2025-12-31`, zone `N.Y.C.`, PTID `61761`).

### 1. Out-of-Sample Forecast Accuracy — NYISO N.Y.C. Day-Ahead LBMP (`2025-01-06` to `2025-12-31`, `360` Days / `8,640` Hours)

We implement a **LEAR variant** inspired by Lago et al. (2021) adapted to a 2-year daily panel. Every test day $d$ across the 360-day horizon, all 24 delivery hours ($h = 0, \dots, 23$) are re-estimated using $P = 247$ regressors (96 lagged day-ahead prices $p_{d-1}, p_{d-2}, p_{d-3}, p_{d-7}$, 72 archived `(d-1)isolf.csv` `N.Y.C.` load forecasts, 72 archived `(d-1)isolf.csv` `NYCA` system load forecasts, and 7 day-of-week dummies) over three rolling calibration windows ($W \in \{56, 84, 364\}$ days) with a 36-point geometric $\lambda$-path ($\varepsilon_\lambda = 0.02$, `df_cap_frac = 0.50`, `max_iter = 2000`, dimensionless $\sigma_y$-scaled tolerance `cd_tol = 1e-4`) selected via AICc.

> **Methodological Differences from Canonical Lago et al. (2021):** Section 4.2 of Lago et al. (2021) applies an `asinh` variance-stabilizing price transformation, calibrates over `{56, 84, 1092, 1456}`-day windows (requiring 4+ years of history), and selects $\lambda$ via LARS-AIC followed by coordinate descent (Section 4.2.2). Our 2-year panel variant forecasts raw `$/MWh` price levels over `{56, 84, 364}`-day windows using an active-submatrix coordinate-descent path with `df_cap_frac = 0.50`, `max_iter = 2000`, dimensionless stopping tolerance `eff_tol = cd_tol * max(sd_y, 1.0)` (`cd_tol = 1e-4`, equivalent to `1e-8` in `glmnet` squared-variance units), and AICc/BIC selection that rejects unconverged $\lambda$ candidates.

| Model | MAE ($/MWh) | RMSE ($/MWh) | sMAPE (%) | rMAE (vs Naive) | Avg Active Features ($/247$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LEAR-56d** (Lasso, 8-week window) | 9.2594 | 17.4928 | 13.85% | 0.3722 | 10.9 (95.6% sparse) |
| **LEAR-84d** (Lasso, 12-week window) | 9.2612 | 16.8373 | 13.93% | 0.3723 | 13.3 (94.6% sparse) |
| **LEAR-364d** (Lasso, 52-week window) | 8.9078 | 16.9977 | **11.87%** | 0.3581 | 12.8 (94.8% sparse) |
| **LEAR Multi-Window Ensemble** | **8.4496** | **16.2071** | 11.91% | **0.3396** | Ensemble of 56d / 84d / 364d |
| **Ridge-364d** ($\alpha = 0.05$, Cholesky) | 9.2769 | 16.4832 | 13.40% | 0.3729 | 247.0 (dense) |
| **Seasonal Naive** ($p_{d-7,h}$) | 24.8781 | 46.7721 | 29.32% | 1.0000 | 1.0 |

- The equal-weight **LEAR Multi-Window Ensemble** outperforms every individual calibration window on **MAE, RMSE, and rMAE** (while `LEAR-364d` slightly edges it on sMAPE: `11.87%` vs `11.91%`), cuts MAE by **66.0%** relative to Seasonal Naive (`rMAE = 0.3396`), and cuts MAE by **8.92%** relative to dense `Ridge-364d` (`$8.45` vs `$9.28/MWh`) while selecting on average `10.9–13.3` non-zero predictors per delivery hour.
- **Lasso Convergence Diagnostics:** Across all `25,920` hourly regularization paths (`360` days × `3` windows × `24` hours), **`25,920 / 25,920` (`100.0%`)** of selected AICc fits are strictly converged (unconverged $\lambda$ steps are rejected before AICc/BIC scoring) and **`25,836 / 25,920` (`99.68%`)** paths achieve full convergence at every evaluated $\lambda$ point without hitting `max_iter = 2000` (identical count across Scalar C, Matched NEON-C, and ARM64+NEON).

### 2. Diebold-Mariano (DM) & Harvey-Leybourne-Newbold (HLN) Accuracy Tests

Two-sided tests on daily multivariate loss differentials following Lago et al. (2021): daily $L_1$ norm $\sum_{h=0}^{23} |e_{d,h}|$ and daily Euclidean $L_2$ norm $\sqrt{\sum_{h=0}^{23} e_{d,h}^2}$ (per-hour $L_2$ uses scalar squared error $e_{d,h}^2$), with Newey-West Bartlett HAC variance (`nw_lags = 6`), true day-ahead HLN forecast horizon **`h = 1`** ($\sqrt{(T - 1)/T}$), and Student-$t$ reference distribution ($df = 359$). Negative statistics indicate lower out-of-sample loss for the **LEAR Multi-Window Ensemble**:

| Benchmark Comparison | Daily DM | Daily HLN ($h=1$) | Two-Sided $p$-Value | Hours LEAR Sig. Better ($p < 0.05$) |
| :--- | ---: | ---: | ---: | ---: |
| **LEAR Ensemble vs Seasonal Naive ($L_1$)** | -5.5149 | -5.5072 | `6.96e-08` | **24 / 24** |
| **LEAR Ensemble vs Seasonal Naive ($L_2$)** | -5.7432 | -5.7352 | `2.07e-08` | **24 / 24** |
| **LEAR Ensemble vs Ridge-364d ($L_1$)** | -2.9119 | -2.9078 | `3.87e-03` | **15 / 24** |
| **LEAR Ensemble vs Ridge-364d ($L_2$)** | -2.2281 | -2.2250 | `2.67e-02` | 3 / 24 |

The **LEAR Multi-Window Ensemble** beats Seasonal Naive on both $L_1$ ($p = 6.96 \times 10^{-8}$) and daily Euclidean $L_2$ ($p = 2.07 \times 10^{-8}$) across all 24 hours, and beats dense `Ridge-364d` at the 1% level under daily $L_1$ ($p = 0.0039$, 15/24 hours individually significant) and at the 5% level under daily Euclidean $L_2$ ($p = 0.0267$; under un-rooted per-hour squared errors, extreme winter/summer price spikes up to `$425/MWh`—`213` hours `>$200/MWh` in 2024–2025, `190` in the 2025 OOS window—increase per-hour variance so 3/24 hours are individually significant).

### 3. Controlled Apple Silicon Performance & Cross-Engine Parity (`Apple M5 Max`, `Darwin 27.3.1`)

All three compiled engines execute the **exact same algorithm and microkernel blocking** — shared-design decomposition, 4×4 register-blocked SYRK/GEMM (NEON in `epflear_c_simd` and `epflear_arm64`), and active-submatrix $G_{\text{act}}$ + 128-byte cache-line Rank-8 delayed-flush coordinate descent — timed across **5 interleaved rotating trials** (`(c, simd, arm)`, `(simd, arm, c)`, `(arm, c, simd)`, `(c, arm, simd)`, `(simd, c, arm)` after warm-up) over identical pre-touched buffers and identical `CNTVCT_EL0` / `CNTFRQ_EL0` timer boundaries:

| Engine | Compiler / Implementation | Binary Size | Full 360d Median (5 Interleaved Trials) | Ratio vs Scalar C | Ratio vs Matched NEON-C | CD Updates / sec | Max Abs Diff vs ARM64 (Ens) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `epflear_c` | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize` | 34,120 B | 13.106 s | 1.00× | 0.61× | 70.56 M/s | `1.20e-11` |
| `epflear_c_simd` | `clang -O3 -mcpu=native` (`<arm_neon.h>`, **matched 4×4 + Rank-8**) | 50,704 B | 7.984 s | 1.64× | 1.00× | 115.83 M/s | `0.0` |
| **`epflear_arm64`** | **Raw ARM64+NEON Mach-O (`emit_epflear_arm64.py`, 0 dylibs)** | **16,688 B** | **7.581 s** | **1.73×** | **1.05×** | **121.98 M/s** | **0.0** |
| `python/epflear_ref.py` | NumPy reference (`5d` parity slice: `6.689 s` vs `0.079 s`) | — | ~482 s est. | — | — | — | `2.39e-12` (5d slice) |

- **Honest Controlled Comparison:** Under identical 4×4 register-blocked NEON SYRK/GEMM and active-submatrix Rank-8 delayed-flush CD kernels (strict IEEE-754, zero `-ffast-math` in Clang), after resolving the assembly-side handicaps identified in the Dec 25, 2026 Lower-Tail Two-Sided Audit, our standalone raw Mach-O `epflear_arm64` (`7.581 s`, `16,688 B`, `0` dylibs) achieves **`1.73×` over algorithm-matched Scalar C**, **`84.81×` over NumPy** (5-day slice), and **`1.05×` (`+5.3%`) over matched Clang NEON-C** (`7.984 s`, `50,704 B`, `3.0×` larger).
- **Coordinate-update parity:** `924,743,648` (Scalar C), `924,743,612` (Matched NEON-C), `924,743,612` (ARM64+NEON) — exact match between Matched NEON-C and ARM64+NEON (bit-exact `0.0` ensemble forecast difference) and within `0.000004%` of Scalar C across 924.7M coordinate updates.
- **Metrics & DM/HLN parity:** Max absolute difference across all 6 models' MAE/RMSE/sMAPE/rMAE is **`2.84e-14`** (`ARM64` vs `Scalar C`) and **`7.11e-15`** (`ARM64` vs `Matched NEON-C`); daily DM/HLN max difference is **`3.51e-14`** (`ARM64` vs `Scalar C`) and **`1.29e-14`** (`ARM64` vs `Matched NEON-C`).

### 4. Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Audit Field | Value |
| :--- | :--- |
| **`arm64_ms`** | `7,581.39 ms` (`7.581 s`, median of 5 interleaved rotating trials: `[7.600, 7.580, 7.580, 7.581, 7.584] s`; baseline pre-fix live median: `8,592.27 ms`) |
| **`fair_c_ms`** | `7,983.75 ms` (`7.984 s`, median of 5 interleaved rotating trials: `[8.002, 7.982, 7.985, 7.984, 7.979] s`; Apple Clang `-O3 -mcpu=native` strict IEEE-754) |
| **`live_ratio`** | **`1.053×`** (`fair_c_ms / arm64_ms`; `+5.3%` raw ARM64 edge, `max_abs_diff_ens = 0.0`) |
| **`prior_ratio`** | `0.939×` (`0.94×` in prior receipt: `7,985.00 ms / 8,500.90 ms`; pre-fix live re-measure: `0.945×`) |
| **`asm_handicap_found`** | **Yes (6 verified assembly handicaps fixed):** (1) top-tested `cd_act_fix_pair` + unpredictable odd/even `cd_act_fix_odd` branch with `fmov d7, xzr` in the 50%-hotspot inner CD loop -> replaced with bottom-tested sequential `fmsub` loop (also restoring bit-exact `0.0` Lasso parity with NEON-C); (2) 8-insn soft-thresholding with per-iteration `fmov d2, xzr` and top-tested `cd_act_m_loop` -> 6-insn critical-path soft-thresh with hoisted `-lam`/`0.0` + bottom-tested loop + inlined Rank-8 indexed-element `fmls.2d` flush; (3) data-branching scalar `df_cnt_loop` (`~131 ms`) -> branchless 4-way NEON `fcmeq.2d` + `add.2d` count; (4) non-leaf `flk_ge4` stack spills + nested `bl fn_flush_r_4` -> 100% leaf `fn_flush_r_k` with 128B `fmls.2d` element loops; (5) 16 `ldr_q` + 8 `add` in SYRK/GEMM and single-accumulator Cholesky dot/backward-solve -> 8 `ldp_q` post-increment + 4-way unrolled Cholesky; (6) `movi.4s` -> `movi.2d` FP64 zero-idioms (`0` `eor.16b` zero idioms) + hoisted `inv_sd`/`beta_snap` in KKT/net-flush loops |
| **`c_ffast_math_check`** | **Clean (strict IEEE-754):** zero `-ffast-math`, zero `#pragma clang fp` across all C sources and build scripts |
| **`verdict`** | **`PARITY_RESTORED_ARM64_TIE_PLUS` (`1.053×`, promoted from `0.939×` `LLVM_WINS` into `[0.95×, 1.09×]` parity/slight ARM64 lead at the exact same `16,688 B` single-page footprint)** |

---

## Architecture & Kernel Engineering

1. **Shared-Design Decomposition across 24 Delivery Hours:** Because the 247-feature regressor matrix $X_{d,W} \in \mathbb{R}^{W \times 247}$ is identical across all 24 delivery hours on day $d$, every engine standardizes $X$, computes the symmetric Gram matrix $G = \frac{1}{W} X^T X$, and computes the cross-covariance $C = \frac{1}{W} X^T Y$ **once per $(d, W)$** rather than 24 times, then solves all 24 hourly Lasso paths and Cholesky Ridge regressions in Gram space.
2. **4×4 Register-Blocked NEON SYRK & GEMM (`v16..v31`):** Both `epflear_arm64` (`fn_syrk_4x4`, `fn_gemm_4x4`) and matched `epflear_c_simd` (`neon_syrk_4x4`, `neon_gemm_4x4`) keep 16 FP64 NEON accumulators live simultaneously (`8` vector loads per `16` `fmla.2d`, symmetric lower-tile transpose via `trn1.2d`/`trn2.2d`).
3. **Active-Submatrix $G_{\text{act}}$ + 128-Byte Cache-Line Rank-8 Delayed-Flush CD:** Rather than streaming full `248`-double rows of $G$ (`492 KB`) on every inner coordinate update, all four engines maintain the compact active Gram submatrix $G_{\text{act}}$ over active indices (`mean n_act ≈ 33`, fitting inside Apple Silicon's L1D cache) and flush net active-set coefficient deltas $\Delta\beta$ back into the full residual vector $r$ once per active-set convergence before the KKT check. Both `epflear_arm64` (`fn_flush_r_8`, leaf `fn_flush_r_k`) and matched `epflear_c_simd` (`neon_flush_8`, `neon_flush_k`) buffer up to 8 exact sequential updates and apply them in a single 128-byte cache-line NEON pass.
4. **Branchless Soft-Thresholding & Subnormal-Safe IEEE-754 `ln(x)`:** Soft-thresholding executes in **6** branchless FP64 instructions (`fcmp`/`fadd`/`fcsel`/`fsub`/`fcmp`/`fcsel` with hoisted `±λ` and `0.0`). AICc/BIC evaluation uses a standalone **52-instruction** (including `ret`) Cody-Waite + degree-17 odd-series `fn_log_f64` verified by direct native ARM64 Mach-O probe down to `2^-1074` (`4.94e-324`, relative error `< 1e-14`).

---

## Primary Data Provenance, Load-Forecast Vintage & DST Policy

All 49 monthly NYISO ZIP archives (`5.85 MiB` total) and the derived panel (`data/nyiso_nyc_panel_2024_2025.csv`, `17,544` rows) are SHA-256 pinned in [`data/manifest.json`](data/manifest.json):

- **Day-Ahead Zonal LBMP:** `https://mis.nyiso.com/public/csv/damlbmp/YYYYMM01damlbmp_zone_csv.zip` (`2024-01` through `2025-12`, zone `N.Y.C.`, PTID `61761`). Price regressors use strictly lagged delivery days $d-1, d-2, d-3, d-7$, and calibration windows end on $d-1$, so price features have zero look-ahead.
- **Archived ISO Load Forecasts & Vintage Disclosure:** `https://mis.nyiso.com/public/csv/isolf/YYYYMM01isolf_csv.zip` (`2023-12` through `2025-12`). For each delivery day $d$, `scripts/fetch_data.py` reads the archived member named `(d-1)isolf.csv` for zones `N.Y.C.` and `NYISO` (NYCA total). Inspecting ZIP member modification timestamps shows:
  - **`727 / 731`** selected delivery days have modification timestamps on **`d-2`** (`07:00–09:00`), conservatively prior to $d-1$.
  - **`4 / 731`** selected delivery days (`2024-03-26`, `2024-04-28`, **`2025-02-07`**, and **`2025-05-09`** — `5` total across all 25 archives including `20231227isolf.csv`, with the last two falling in the 2025 OOS window) carry modification timestamps **`6–24` seconds after `05:00` on `d-1`**.
  - Per NYISO's operating timeline, the Day-Ahead Market closes at `05:00` on $d-1$ while NYISO's official load-forecast publication schedule is `08:00` on $d-1$. Because archived ZIP modification timestamps cannot independently certify historical public release times, we do **not** claim certified zero look-ahead for the load-forecast covariates.
- **Explicit DST Normalization & Scoring Impact:**
  - *Spring-forward 23-hour days (`2024-03-10`, `2025-03-09`):* missing hour `02:00` is linearly interpolated as `0.5 * (h01 + h03)` and flagged `spring_interp`.
  - *Fall-back 25-hour days (`2024-11-03`, `2025-11-02`):* duplicate hour `01:00` (EDT/EST) is averaged as `0.5 * (h01_a + h01_b)` and flagged `fall_avg`.
  - Two DST-adjusted target hours (`2025-03-09` h02 and `2025-11-02` h01, `2 / 8,640 = 0.023%`) are included in the 8,640 scored out-of-sample hours.

---

## Hardening & Verification Gates

Run the full local verification pipeline (zero GitHub-hosted CI workflows):

```bash
./scripts/verify.sh
```

`verify.sh` enforces all **7** gates:
1. **Zero `.github/workflows` & Full Tracked-File Privacy Audit:** Rejects any `.github` directory and scans all `git ls-files` raw bytes (including `dist/` and `assets/`, with no self-exemption) for private paths, personal emails, or local hostnames.
2. **Read-Only Fail-Closed Data Manifest Verification:** Exact-set SHA-256 and byte-size check of all 50 pinned files (`scripts/fetch_data.py --verify`).
3. **Fresh Clean Build of All 3 Binaries:** Compiles `dist/epflear_c` (`-fno-tree-vectorize -fno-slp-vectorize -Werror`), `dist/epflear_c_simd` (`-Werror`), and emits/codesigns `dist/epflear_arm64`.
4. **Recorded Binary Sizes & SHA-256 Digests:** Prints byte sizes and SHA-256 digests for all three rebuilt binaries.
5. **Raw ARM64+NEON Mach-O Hygiene & Disassembly Audit:** Enforces `dist/epflear_arm64 <= 65,536 B` (`16,688 B`), empty `otool -L`, empty `nm -u` (`rc=0`), valid `codesign -vvv`, zero `udf`, zero `x18`/`w18`, operand-aware `sp`/`xzr`/`wzr` validation, and `544` NEON `.2d`/`.16b` instructions.
6. **Pytest Suite:** Verifies exact exit codes `1`–`9` (`1` usage, `2` input I/O, `3` magic, `4` dims/domain, `5` file size, `6` non-finite input across `X`/`Y`/`Y_naive`, `7` TOCTOU-free aliasing across same path/symlink/hardlink preserving input bytes, `8` output I/O, `9` post-compute arithmetic overflow preserving destination bytes), 4-engine parity across AICc/BIC/edge dims/convergence counts, direct native ARM64 subnormal `fn_log_f64` probe, operand-aware `sp`/`xzr`/`wzr` disassembly, and exact CLI mutual-exclusion (`rc=2`) + fail-closed manifest checks.
7. **Strict Receipt, Binary Hash, Convergence, README & Asset Verification:** Confirms all three rebuilt binaries match `results/nyiso_nyc_receipt.json` SHA-256 digests and sizes, verifies `100%` selected-fit convergence and `>= 99%` full-path convergence, verifies README accuracy/DM/timing/convergence numbers match the receipt verbatim, and verifies both visual assets exist and are non-empty.

To re-run the 5-trial interleaved NYISO benchmark and regenerate figures from scratch:

```bash
python3 scripts/benchmark.py --repeats 5 --numpy-days 5
python3 scripts/generate_figures.py
```

---

## Scope, Limitations & Where We Lose

- **Only a Modest ~5.3% Single-Core Lead Over Matched Clang NEON-C (`7.581 s` vs `7.984 s`, `1.05×`):** Once NEON-C receives identical 4×4 SYRK/GEMM and active-submatrix Rank-8 delayed-flush blocking, fixing the ARM64 assembly handicaps lifts raw Mach-O from `0.94×` to `1.05×` (`+5.3%` throughput in `16,688 B` / `2,752` insns vs `50,704 B` / `~5,356` insns). That 5% single-core edge does not outweigh portability, safety, and multi-core ergonomics in production; raw Mach-O's clearest advantage here is standalone footprint (`3.0×` smaller, zero external dependencies).
- **Confounded Ridge Benchmark & Single-Window RMSE Loss:** Comparing the 3-window `LEAR Multi-Window Ensemble` against a single-window `Ridge-364d` at fixed $\alpha = 0.05$ mixes multi-window ensembling with L1 vs L2 regularization. On a single-window apples-to-apples basis at $W = 364$ days, **`Ridge-364d` beats `LEAR-364d` on RMSE (`$16.4832` vs `$16.9977/MWh`)**, even though `LEAR-364d` wins on MAE (`$8.9078` vs `$9.2769/MWh`) and sMAPE (`11.87%` vs `13.40%`).
- **Single-Threaded Execution & Platform Lock-In:** `dist/epflear_arm64` is a single-threaded macOS Apple Silicon ARM64 Mach-O binary. Across the 360 independent test days (or 24 independent hourly paths per day), a multi-threaded C/AMX/Accelerate pipeline on Apple M5 Max would outperform single-core execution by an order of magnitude on wall-clock throughput.
- **Linear Price-Level LEAR Variant Without Variance-Stabilizing Transforms:** Unlike Lago et al. (2021) Section 4.2 (`asinh` transform + `{56, 84, 1092, 1456}`-day windows + LARS-AIC), our 2-year panel variant models raw `$/MWh` levels without `asinh`/PIT transformations, natural-gas price covariates, or probabilistic intervals, leaving single-window quadratic error exposed to extreme winter/summer price spikes (`>$200/MWh`, up to `$425/MWh`).
- **In-Sample AICc/BIC vs Out-of-Fold Time-Series CV:** Selecting $\lambda^*$ via AICc/BIC on the in-sample covariance path avoids a 7×–10× cross-validation multiplier, but does not directly optimize out-of-fold validation loss under abrupt fuel or demand regime shifts.

---

## References

- Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021). *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark*. Applied Energy, 293, 116983.
- Friedman, J., Hastie, T., & Tibshirani, R. (2010). *Regularization paths for generalized linear models via coordinate descent*. Journal of Statistical Software, 33(1), 1–22.
- Diebold, F. X., & Mariano, R. S. (1995). *Comparing predictive accuracy*. Journal of Business & Economic Statistics, 13(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). *Testing the equality of prediction mean squared errors*. International Journal of Forecasting, 13(2), 281–291.

## Author & License

**Md Deluair Hossen** (`deluair@users.noreply.github.com`) — MIT License ([LICENSE](LICENSE)).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (epflear-silicon):** **Practical tie / slight raw ARM64 edge (`1.05×` vs matched NEON-C / LLVM after Dec 25, 2026 audit) — Rust / C (LLVM) with explicit NEON intrinsics remains the pragmatic production choice.** Fixing six genuine assembly handicaps (branch-mispredicting `cd_act_fix_pair`/`odd`, 8-insn soft-thresh, scalar branching `df_cnt_loop`, non-leaf `flk_ge4`, scalar SYRK loads, single-accumulator Cholesky) moved raw ASM from `0.94×` (`8.501 s`) to **`1.05×`** (`7.581 s` vs `7.984 s`, bit-exact `0.0` ensemble diff). Even so, a 5.3% single-core margin rarely justifies maintaining 2,752 raw ARM64 instructions over portable Rust/C + NEON (`std::arch::aarch64`) that trivially parallelizes across 24 delivery hours or 360 test days.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`NYISO NYC 360-day 24h LEAR (25,920 converged Lasso paths)`) | **`7,581 ms`** (`1.00×`) | `7,984 ms` (**`1.05×`**) | `13,106 ms` (`1.73×`) | ~482,000 ms est. (`84.8×` vs NumPy (5d parity slice)) |
| **Binary Footprint & Imports** | **`16,688 B`**, `544` NEON `.2d`/`.16b` ops (`63` `movi.2d`, `0` `eor.16b` zero idioms), **`0` libc/libm imports** | `50,704 B` (`clang`/LLVM; same backend as `rustc`) | `34,120 B` (`libSystem.B.dylib`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
