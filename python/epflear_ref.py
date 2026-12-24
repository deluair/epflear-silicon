"""NumPy reference implementation and binary protocol I/O for epflear-silicon.

Implements a Lago et al. (2021)-inspired LEAR variant for day-ahead 24-hourly
electricity price forecasting (raw price levels, 56/84/364-day windows, active-
submatrix coordinate-descent Lasso path with sigma_y-scaled convergence gate and
AICc/BIC selection), Cholesky Ridge benchmark, and Diebold-Mariano /
Harvey-Leybourne-Newbold (h=1, Euclidean daily L2) tests with Newey-West HAC.
"""

from __future__ import annotations

import csv
import math
import struct
from pathlib import Path

import numpy as np

IN_MAGIC = b"EPFLv01\x00"
OUT_MAGIC = b"EPFOv01\x00"
IN_HDR_FMT = "<8s14I4d"
OUT_HDR_FMT = "<8s4I3QdQ"
HOURS = 24


def load_nyiso_panel(panel_csv: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load DST-normalized NYISO N.Y.C. 24-hour panel CSV into daily arrays."""
    dates: list[str] = []
    lbmp_list: list[float] = []
    nyc_load_list: list[float] = []
    nyca_load_list: list[float] = []
    dow_list: list[int] = []

    with panel_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if idx % HOURS == 0:
                dates.append(row["date"])
                dow_list.append(int(row["day_of_week"]))
            lbmp_list.append(float(row["nyc_lbmp_usd_mwh"]))
            nyc_load_list.append(float(row["nyc_load_fcst_mw"]))
            nyca_load_list.append(float(row["nyca_load_fcst_mw"]))

    n_days = len(dates)
    Y = np.asarray(lbmp_list, dtype=np.float64).reshape(n_days, HOURS)
    L_nyc = np.asarray(nyc_load_list, dtype=np.float64).reshape(n_days, HOURS)
    L_nyca = np.asarray(nyca_load_list, dtype=np.float64).reshape(n_days, HOURS)
    dow = np.asarray(dow_list, dtype=np.int32)
    return dates, Y, L_nyc, L_nyca, dow


def build_lear_design(
    dates: list[str],
    Y: np.ndarray,
    L_nyc: np.ndarray,
    L_nyca: np.ndarray,
    dow: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Construct 247-feature LEAR-variant design matrix (inspired by Lago et al. 2021).

    Features per delivery day d (7-day warmup -> aligned index i = d - 7):
      [  0: 24] p_{d-1, 0..23}  (lag-1 day-ahead NYC LBMP)
      [ 24: 48] p_{d-2, 0..23}  (lag-2 day-ahead NYC LBMP)
      [ 48: 72] p_{d-3, 0..23}  (lag-3 day-ahead NYC LBMP)
      [ 72: 96] p_{d-7, 0..23}  (lag-7 day-ahead NYC LBMP)
      [ 96:120] L^{NYC}_{d, 0..23}    (archived (d-1)isolf.csv NYC load forecast)
      [120:144] L^{NYC}_{d-1, 0..23}  (lag-1 NYC load forecast)
      [144:168] L^{NYC}_{d-7, 0..23}  (lag-7 NYC load forecast)
      [168:192] L^{NYCA}_{d, 0..23}   (archived (d-1)isolf.csv NYCA load forecast)
      [192:216] L^{NYCA}_{d-1, 0..23} (lag-1 NYCA load forecast)
      [216:240] L^{NYCA}_{d-7, 0..23} (lag-7 NYCA load forecast)
      [240:247] day-of-week one-hot dummies (Mon..Sun)
    """
    n_raw = Y.shape[0]
    n_aligned = n_raw - 7
    P = 247
    X = np.zeros((n_aligned, P), dtype=np.float64)
    Y_aligned = Y[7:].copy()
    Y_naive_all = Y[:-7].copy()  # p_{d-7, h}
    aligned_dates = dates[7:]

    for i in range(n_aligned):
        d = i + 7
        X[i, 0:24] = Y[d - 1]
        X[i, 24:48] = Y[d - 2]
        X[i, 48:72] = Y[d - 3]
        X[i, 72:96] = Y[d - 7]
        X[i, 96:120] = L_nyc[d]
        X[i, 120:144] = L_nyc[d - 1]
        X[i, 144:168] = L_nyc[d - 7]
        X[i, 168:192] = L_nyca[d]
        X[i, 192:216] = L_nyca[d - 1]
        X[i, 216:240] = L_nyca[d - 7]
        X[i, 240 + int(dow[d])] = 1.0

    return aligned_dates, X, Y_aligned, Y_naive_all


def pack_input_bin(
    path: Path,
    X: np.ndarray,
    Y: np.ndarray,
    Y_naive_test: np.ndarray,
    windows: tuple[int, ...] = (56, 84, 364),
    t_start: int = 364,
    n_test: int | None = None,
    n_lam: int = 40,
    max_iter: int = 200,
    criterion: int = 0,
    nw_lags: int = 6,
    lambda_ratio: float | None = None,
    cd_tol: float = 1e-6,
    ridge_alpha: float = 0.05,
    df_cap_frac: float = 0.65,
) -> None:
    """Write an EPFL v1 binary input payload."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    T, P = X.shape
    H = Y.shape[1]
    if n_test is None:
        n_test = T - t_start
    Y_naive_test = np.ascontiguousarray(Y_naive_test, dtype=np.float64)
    if Y_naive_test.shape != (n_test, H):
        raise ValueError(f"Y_naive_test shape {Y_naive_test.shape} != {(n_test, H)}")

    win4 = [0, 0, 0, 0]
    for i, w in enumerate(windows):
        win4[i] = int(w)

    if lambda_ratio is None:
        lambda_ratio = float(1e-2 ** (1.0 / (n_lam - 1)))

    hdr = struct.pack(
        IN_HDR_FMT,
        IN_MAGIC,
        int(T),
        int(H),
        int(P),
        len(windows),
        win4[0],
        win4[1],
        win4[2],
        win4[3],
        int(t_start),
        int(n_test),
        int(n_lam),
        int(max_iter),
        int(criterion),
        int(nw_lags),
        float(lambda_ratio),
        float(cd_tol),
        float(ridge_alpha),
        float(df_cap_frac),
    )
    assert len(hdr) == 96
    with path.open("wb") as f:
        f.write(hdr)
        f.write(X.tobytes(order="C"))
        f.write(Y.tobytes(order="C"))
        f.write(Y_naive_test.tobytes(order="C"))


def read_output_bin(path: Path) -> dict[str, object]:
    """Read an EPFO v1 binary output payload."""
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Output file too short: {len(raw)} bytes")
    magic, n_test, H, n_win, converged_fits, ticks, freq, cd_updates, elapsed_sec, flags = struct.unpack(
        OUT_HDR_FMT, raw[:64]
    )
    if magic != OUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic!r}")

    vals = np.frombuffer(raw[64:], dtype=np.float64)
    off = 0
    m_len = (n_win + 3) * 4
    metrics = vals[off : off + m_len].reshape(n_win + 3, 4).copy()
    off += m_len
    dm_daily = vals[off : off + 4].copy()
    off += 4
    hln_daily = vals[off : off + 4].copy()
    off += 4
    dm_hourly = vals[off : off + 4 * H].reshape(4, H).copy()
    off += 4 * H
    hln_hourly = vals[off : off + 4 * H].reshape(4, H).copy()
    off += 4 * H
    fc_win = vals[off : off + n_win * n_test * H].reshape(n_win, n_test, H).copy()
    off += n_win * n_test * H
    fc_ens = vals[off : off + n_test * H].reshape(n_test, H).copy()
    off += n_test * H
    fc_ridge = vals[off : off + n_test * H].reshape(n_test, H).copy()
    off += n_test * H
    sel_lam = vals[off : off + n_win * n_test * H].reshape(n_win, n_test, H).copy()
    off += n_win * n_test * H
    act_df = vals[off : off + n_win * n_test * H].reshape(n_win, n_test, H).copy()
    off += n_win * n_test * H
    if off != len(vals):
        raise ValueError(f"Output length mismatch: parsed {off}, total {len(vals)}")

    return {
        "n_test": n_test,
        "H": H,
        "n_win": n_win,
        "converged_fits": converged_fits,
        "ticks": ticks,
        "freq": freq,
        "cd_updates": cd_updates,
        "elapsed_sec": elapsed_sec,
        "flags": flags,
        "metrics": metrics,
        "dm_daily": dm_daily,
        "hln_daily": hln_daily,
        "dm_hourly": dm_hourly,
        "hln_hourly": hln_hourly,
        "forecasts_win": fc_win,
        "forecasts_ens": fc_ens,
        "forecasts_ridge": fc_ridge,
        "selected_lambda": sel_lam,
        "active_df": act_df,
    }


def compute_dm_hln_py(d: np.ndarray, nw_lags: int) -> tuple[float, float]:
    n = len(d)
    mean = float(np.mean(d))
    e = d - mean
    g0 = float(np.dot(e, e)) / n
    var_nw = g0
    for k in range(1, nw_lags + 1):
        gk = float(np.dot(e[k:], e[:-k])) / n
        wt = 1.0 - k / (nw_lags + 1.0)
        var_nw += 2.0 * wt * gk
    var_nw = max(var_nw, 1e-30)
    dm = mean / math.sqrt(var_nw / n)
    # Harvey-Leybourne-Newbold (1997) adjustment for day-ahead horizon h = 1
    h_lead = 1.0
    num = max(n + 1.0 - 2.0 * h_lead + h_lead * (h_lead - 1.0) / n, 1e-12)
    hln = dm * math.sqrt(num / n)
    return dm, hln


def solve_epflear_numpy(
    X: np.ndarray,
    Y: np.ndarray,
    Y_naive_test: np.ndarray,
    windows: tuple[int, ...] = (56, 84, 364),
    t_start: int = 364,
    n_test: int | None = None,
    n_lam: int = 40,
    max_iter: int = 200,
    criterion: int = 0,
    nw_lags: int = 6,
    lambda_ratio: float | None = None,
    cd_tol: float = 1e-6,
    ridge_alpha: float = 0.05,
    df_cap_frac: float = 0.65,
) -> dict[str, object]:
    """Exact NumPy reference implementation matching the C and ARM64 engines."""
    T, P = X.shape
    H = Y.shape[1]
    n_win = len(windows)
    if n_test is None:
        n_test = T - t_start
    if lambda_ratio is None:
        lambda_ratio = float(1e-2 ** (1.0 / (n_lam - 1)))

    max_w_idx = 0
    max_w = 0
    for wi, w in enumerate(windows):
        if w >= max_w:
            max_w = w
            max_w_idx = wi

    fc_win = np.zeros((n_win, n_test, H), dtype=np.float64)
    fc_ens = np.zeros((n_test, H), dtype=np.float64)
    fc_ridge = np.zeros((n_test, H), dtype=np.float64)
    sel_lam = np.zeros((n_win, n_test, H), dtype=np.float64)
    act_df = np.zeros((n_win, n_test, H), dtype=np.float64)
    total_cd_updates = 0
    converged_fits = 0

    for ti in range(n_test):
        day_idx = t_start + ti
        x_day = X[day_idx]
        for wi, W in enumerate(windows):
            inv_W = 1.0 / W
            log_W = math.log(W)
            Xw = X[day_idx - W : day_idx]
            Yw = Y[day_idx - W : day_idx]

            mu = Xw.mean(axis=0)
            Xc = Xw - mu
            sd = np.sqrt(np.mean(Xc * Xc, axis=0))
            valid = sd > 1e-12
            Xs = np.zeros_like(Xw)
            x_new = np.zeros(P, dtype=np.float64)
            Xs[:, valid] = Xc[:, valid] / sd[valid]
            x_new[valid] = (x_day[valid] - mu[valid]) / sd[valid]

            ym = Yw.mean(axis=0)
            Yc = Yw - ym
            y_var = np.mean(Yc * Yc, axis=0)

            G = (Xs.T @ Xs) * inv_W
            C = (Xs.T @ Yc) * inv_W  # P x H

            if wi == max_w_idx:
                A = G + ridge_alpha * np.eye(P)
                L = np.linalg.cholesky(A)
                Z = np.linalg.solve(L, C)
                B = np.linalg.solve(L.T, Z)
                fc_ridge[ti] = ym + x_new @ B

            df_cap = max(1, min(int(df_cap_frac * W), W - 2))
            for h in range(H):
                ch = C[:, h]
                lam_max = float(np.max(np.abs(ch)))
                if lam_max <= 1e-15:
                    fc_win[wi, ti, h] = ym[h]
                    sel_lam[wi, ti, h] = 0.0
                    act_df[wi, ti, h] = 0.0
                    converged_fits += 1
                    continue

                sd_y = math.sqrt(float(y_var[h]))
                eff_tol = cd_tol * max(1.0, sd_y)

                beta = np.zeros(P, dtype=np.float64)
                best_beta = np.zeros(P, dtype=np.float64)
                r = ch.copy()
                active = np.zeros(P, dtype=np.bool_)
                act_idx: list[int] = []
                G_act = np.zeros((P, P), dtype=np.float64)
                best_score = 1e300
                best_lam = lam_max
                best_df = 0
                lam = lam_max
                all_conv = True

                for kl in range(n_lam):
                    sweeps = 0
                    lam_conv = False
                    while sweeps < max_iter:
                        act_conv = True
                        n_act = len(act_idx)
                        if n_act > 0:
                            idx_arr = np.asarray(act_idx, dtype=np.intp)
                            beta_snap = beta[idx_arr].copy()
                            r_act = r[idx_arr].copy()
                            act_conv = False
                            while sweeps < max_iter:
                                sweeps += 1
                                max_diff = 0.0
                                for m in range(n_act):
                                    j = act_idx[m]
                                    old_b = beta[j]
                                    z = r_act[m] + old_b
                                    if z > lam:
                                        new_b = z - lam
                                    elif z < -lam:
                                        new_b = z + lam
                                    else:
                                        new_b = 0.0
                                    diff = new_b - old_b
                                    if diff != 0.0:
                                        beta[j] = new_b
                                        r_act -= diff * G_act[m, :n_act]
                                        total_cd_updates += 1
                                        max_diff = max(max_diff, abs(diff))
                                if max_diff < eff_tol:
                                    act_conv = True
                                    break
                            for m in range(n_act):
                                j = act_idx[m]
                                delta = beta[j] - beta_snap[m]
                                if delta != 0.0:
                                    r -= delta * G[j]
                        if not act_conv:
                            break

                        entered = False
                        for j in range(P):
                            if not valid[j] or active[j]:
                                continue
                            rj = r[j]
                            if abs(rj) > lam:
                                active[j] = True
                                idx = len(act_idx)
                                act_idx.append(j)
                                if idx > 0:
                                    prev = np.asarray(act_idx[:idx], dtype=np.intp)
                                    vals = G[j, prev]
                                    G_act[idx, :idx] = vals
                                    G_act[:idx, idx] = vals
                                G_act[idx, idx] = G[j, j]
                                new_b = rj - lam if rj > lam else rj + lam
                                beta[j] = new_b
                                r -= new_b * G[j]
                                total_cd_updates += 1
                                entered = True
                        if not entered:
                            lam_conv = True
                            break
                        sweeps += 1

                    if not lam_conv:
                        all_conv = False
                    df = int(np.count_nonzero(beta))
                    mse = max(float(y_var[h] - np.dot(beta, ch + r)), 1e-12)
                    if lam_conv and (kl == 0 or df < df_cap):
                        if criterion == 0:
                            score = W * math.log(mse) + 2.0 * df + (2.0 * df * (df + 1.0)) / (W - df - 1.0)
                        else:
                            score = W * math.log(mse) + df * log_W
                        if score < best_score:
                            best_score = score
                            best_lam = lam
                            best_df = df
                            best_beta = beta.copy()
                    if df >= df_cap:
                        break
                    lam *= lambda_ratio

                if all_conv:
                    converged_fits += 1
                fc_win[wi, ti, h] = ym[h] + float(np.dot(x_new, best_beta))
                sel_lam[wi, ti, h] = best_lam
                act_df[wi, ti, h] = float(best_df)

        fc_ens[ti] = np.mean(fc_win[:, ti, :], axis=0)

    Y_test = Y[t_start : t_start + n_test]
    mae_naive = float(np.mean(np.abs(Y_test - Y_naive_test)))
    naive_den = max(mae_naive, 1e-12)

    preds_all = [fc_win[w] for w in range(n_win)] + [fc_ens, fc_ridge, Y_naive_test]
    metrics = np.zeros((n_win + 3, 4), dtype=np.float64)
    for m, pred in enumerate(preds_all):
        err = np.abs(Y_test - pred)
        mae = float(np.mean(err))
        rmse = float(np.sqrt(np.mean(err * err)))
        den = np.maximum(np.abs(Y_test) + np.abs(pred), 1e-12)
        smape = float(np.mean(200.0 * err / den))
        metrics[m] = [mae, rmse, smape, mae / naive_den]

    dm_daily = np.zeros(4, dtype=np.float64)
    hln_daily = np.zeros(4, dtype=np.float64)
    dm_hourly = np.zeros((4, H), dtype=np.float64)
    hln_hourly = np.zeros((4, H), dtype=np.float64)

    benchmarks = [(Y_naive_test, False), (Y_naive_test, True), (fc_ridge, False), (fc_ridge, True)]
    for c, (B, use_l2) in enumerate(benchmarks):
        ea = np.abs(Y_test - fc_ens)
        eb = np.abs(Y_test - B)
        if use_l2:
            d_daily = np.sqrt(np.sum(ea * ea, axis=1)) - np.sqrt(np.sum(eb * eb, axis=1))
            d_mat = ea * ea - eb * eb
        else:
            d_daily = np.sum(ea, axis=1) - np.sum(eb, axis=1)
            d_mat = ea - eb
        dm_daily[c], hln_daily[c] = compute_dm_hln_py(d_daily, nw_lags)
        for h in range(H):
            dm_hourly[c, h], hln_hourly[c, h] = compute_dm_hln_py(d_mat[:, h], nw_lags)

    return {
        "n_test": n_test,
        "H": H,
        "n_win": n_win,
        "converged_fits": converged_fits,
        "cd_updates": total_cd_updates,
        "metrics": metrics,
        "dm_daily": dm_daily,
        "hln_daily": hln_daily,
        "dm_hourly": dm_hourly,
        "hln_hourly": hln_hourly,
        "forecasts_win": fc_win,
        "forecasts_ens": fc_ens,
        "forecasts_ridge": fc_ridge,
        "selected_lambda": sel_lam,
        "active_df": act_df,
    }
