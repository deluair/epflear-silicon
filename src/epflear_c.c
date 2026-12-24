#include "epflear_common.h"

/*
 * Fair scalar C baseline (-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize).
 * Implements the exact same LEAR-variant multi-window active-submatrix Rank-8
 * delayed-flush Lasso path, Cholesky Ridge benchmark, forecast metrics, and
 * DM/HLN (h=1, Euclidean daily L2) tests as epflear_c_simd and epflear_arm64.
 */

static inline double soft_thresh(double z, double lam) {
    if (z > lam) return z - lam;
    if (z < -lam) return z + lam;
    return 0.0;
}

static inline void scalar_flush_k(
    double * __restrict r,
    const double * const *g,
    const double *d,
    uint32_t nb,
    uint32_t n_pad
) {
    for (uint32_t b = 0; b < nb; b++) {
        const double *gb = g[b];
        const double db = d[b];
        for (uint32_t i = 0; i < n_pad; i++) {
            r[i] -= db * gb[i];
        }
    }
}

static uint64_t solve_epflear_scalar(
    const EpflInHeader *hdr,
    const double *X_all,
    const double *Y_all,
    const double *Y_naive,
    double *out_data,
    double *scratch,
    uint32_t *out_converged_fits
) {
    const uint32_t T = hdr->T;
    const uint32_t P = hdr->P;
    const uint32_t P_pad = (P + 7U) & ~7U;
    const uint32_t n_win = hdr->n_win;
    const uint32_t t_start = hdr->t_start;
    const uint32_t n_test = hdr->n_test;
    const uint32_t n_lam = hdr->n_lam;
    const uint32_t max_iter = hdr->max_iter;
    const uint32_t criterion = hdr->criterion;
    const uint32_t nw_lags = hdr->nw_lags;
    const double lam_ratio = hdr->lambda_ratio;
    const double cd_tol = hdr->cd_tol;
    const double ridge_alpha = hdr->ridge_alpha;
    const double df_cap_frac = hdr->df_cap_frac;
    (void)T;

    uint32_t max_w = 0;
    uint32_t max_w_idx = 0;
    for (uint32_t w = 0; w < n_win; w++) {
        if (hdr->win[w] >= max_w) {
            max_w = hdr->win[w];
            max_w_idx = w;
        }
    }
    const uint32_t W_pad_max = (max_w + 3U) & ~3U;

    /* Scratch layout */
    double *ptr = scratch;
    double *Xs_col = ptr;      ptr += (size_t)P_pad * (size_t)W_pad_max;
    double *Yc_col = ptr;      ptr += (size_t)EPFL_HOURS * (size_t)W_pad_max;
    double *G = ptr;           ptr += (size_t)P_pad * (size_t)P_pad;
    double *Lchol = ptr;       ptr += (size_t)P_pad * (size_t)P_pad;
    double *G_act = ptr;       ptr += (size_t)P_pad * (size_t)P_pad;
    double *C = ptr;           ptr += (size_t)EPFL_HOURS * (size_t)P_pad;
    double *mu_x = ptr;        ptr += P_pad;
    double *inv_sd = ptr;      ptr += P_pad;
    double *x_new = ptr;       ptr += P_pad;
    double *beta = ptr;        ptr += P_pad;
    double *best_beta = ptr;   ptr += P_pad;
    double *r = ptr;           ptr += P_pad;
    double *r_act = ptr;       ptr += P_pad;
    double *beta_snap = ptr;   ptr += P_pad;
    double *ym = ptr;          ptr += 32;
    double *y_var = ptr;       ptr += 32;
    double *dm_buf = ptr;      ptr += n_test;
    uint32_t *act_idx = (uint32_t *)ptr; ptr += P_pad;
    uint8_t *active = (uint8_t *)ptr;

    /* Output layout */
    double *metrics = out_data;
    double *dm_daily = metrics + ((size_t)n_win + 3U) * 4U;
    double *hln_daily = dm_daily + 4U;
    double *dm_hourly = hln_daily + 4U;
    double *hln_hourly = dm_hourly + 4U * EPFL_HOURS;
    double *fc_win = hln_hourly + 4U * EPFL_HOURS;
    double *fc_ens = fc_win + (size_t)n_win * (size_t)n_test * EPFL_HOURS;
    double *fc_ridge = fc_ens + (size_t)n_test * EPFL_HOURS;
    double *sel_lam = fc_ridge + (size_t)n_test * EPFL_HOURS;
    double *act_df = sel_lam + (size_t)n_win * (size_t)n_test * EPFL_HOURS;

    uint64_t total_cd_updates = 0;
    uint32_t converged_fits = 0;
    const double *buf_g[8];
    double buf_d[8];

    for (uint32_t ti = 0; ti < n_test; ti++) {
        const uint32_t day_idx = t_start + ti;
        const double *x_day = X_all + (size_t)day_idx * P;

        for (uint32_t wi = 0; wi < n_win; wi++) {
            const uint32_t W = hdr->win[wi];
            const uint32_t W_pad = (W + 3U) & ~3U;
            const double inv_W = 1.0 / (double)W;
            const double log_W = log((double)W);
            const uint32_t w_start = day_idx - W;

            /* 1. Standardize X into column-major Xs_col[P_pad x W_pad] */
            for (uint32_t j = 0; j < P; j++) {
                double s = 0.0;
                for (uint32_t i = 0; i < W; i++) {
                    s += X_all[(size_t)(w_start + i) * P + j];
                }
                double m = s * inv_W;
                mu_x[j] = m;

                double v = 0.0;
                double *col = Xs_col + (size_t)j * W_pad;
                for (uint32_t i = 0; i < W; i++) {
                    double d = X_all[(size_t)(w_start + i) * P + j] - m;
                    col[i] = d;
                    v += d * d;
                }
                for (uint32_t i = W; i < W_pad; i++) col[i] = 0.0;

                double sd = sqrt(v * inv_W);
                if (sd > 1e-12) {
                    double isd = 1.0 / sd;
                    inv_sd[j] = isd;
                    for (uint32_t i = 0; i < W; i++) col[i] *= isd;
                    x_new[j] = (x_day[j] - m) * isd;
                } else {
                    inv_sd[j] = 0.0;
                    for (uint32_t i = 0; i < W; i++) col[i] = 0.0;
                    x_new[j] = 0.0;
                }
            }
            for (uint32_t j = P; j < P_pad; j++) {
                mu_x[j] = 0.0;
                inv_sd[j] = 0.0;
                x_new[j] = 0.0;
                double *col = Xs_col + (size_t)j * W_pad;
                for (uint32_t i = 0; i < W_pad; i++) col[i] = 0.0;
            }

            /* 2. Center Y into Yc_col[24 x W_pad] */
            for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                double s = 0.0;
                for (uint32_t i = 0; i < W; i++) {
                    s += Y_all[(size_t)(w_start + i) * EPFL_HOURS + h];
                }
                double m = s * inv_W;
                ym[h] = m;
                double v = 0.0;
                double *ycol = Yc_col + (size_t)h * W_pad;
                for (uint32_t i = 0; i < W; i++) {
                    double d = Y_all[(size_t)(w_start + i) * EPFL_HOURS + h] - m;
                    ycol[i] = d;
                    v += d * d;
                }
                for (uint32_t i = W; i < W_pad; i++) ycol[i] = 0.0;
                y_var[h] = v * inv_W;
            }

            /* 3. Symmetric Gram matrix G = (1/W) Xs^T Xs */
            for (uint32_t i = 0; i < P_pad; i++) {
                double *gi = G + (size_t)i * P_pad;
                for (uint32_t j = 0; j < P_pad; j++) gi[j] = 0.0;
            }
            for (uint32_t i = 0; i < P; i++) {
                const double *xi = Xs_col + (size_t)i * W_pad;
                for (uint32_t j = i; j < P; j++) {
                    const double *xj = Xs_col + (size_t)j * W_pad;
                    double acc = 0.0;
                    for (uint32_t k = 0; k < W; k++) {
                        acc += xi[k] * xj[k];
                    }
                    double val = acc * inv_W;
                    G[(size_t)i * P_pad + j] = val;
                    G[(size_t)j * P_pad + i] = val;
                }
            }

            /* 4. Cross-covariance C[h, j] = (1/W) Xs_j^T Yc_h */
            for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                const double *yh = Yc_col + (size_t)h * W_pad;
                double *ch = C + (size_t)h * P_pad;
                for (uint32_t j = 0; j < P; j++) {
                    const double *xj = Xs_col + (size_t)j * W_pad;
                    double acc = 0.0;
                    for (uint32_t k = 0; k < W; k++) {
                        acc += xj[k] * yh[k];
                    }
                    ch[j] = acc * inv_W;
                }
                for (uint32_t j = P; j < P_pad; j++) ch[j] = 0.0;
            }

            /* 5. Ridge benchmark on max window via Cholesky of (G + alpha * I) */
            if (wi == max_w_idx) {
                for (uint32_t i = 0; i < P; i++) {
                    double *li = Lchol + (size_t)i * P_pad;
                    const double *gi = G + (size_t)i * P_pad;
                    for (uint32_t j = 0; j < i; j++) {
                        const double *lj = Lchol + (size_t)j * P_pad;
                        double s = gi[j];
                        for (uint32_t k = 0; k < j; k++) s -= li[k] * lj[k];
                        li[j] = s / lj[j];
                    }
                    double diag = gi[i] + ridge_alpha;
                    for (uint32_t k = 0; k < i; k++) diag -= li[k] * li[k];
                    if (diag < 1e-18) diag = 1e-18;
                    li[i] = sqrt(diag);
                }
                for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                    const double *ch = C + (size_t)h * P_pad;
                    /* Forward solve L z = ch */
                    for (uint32_t i = 0; i < P; i++) {
                        const double *li = Lchol + (size_t)i * P_pad;
                        double s = ch[i];
                        for (uint32_t k = 0; k < i; k++) s -= li[k] * r[k];
                        r[i] = s / li[i];
                    }
                    /* Backward solve L^T b = z */
                    for (int32_t i = (int32_t)P - 1; i >= 0; i--) {
                        double s = r[i];
                        for (uint32_t k = (uint32_t)i + 1U; k < P; k++) {
                            s -= Lchol[(size_t)k * P_pad + (uint32_t)i] * beta[k];
                        }
                        beta[i] = s / Lchol[(size_t)i * P_pad + (uint32_t)i];
                    }
                    double pred = ym[h];
                    for (uint32_t j = 0; j < P; j++) pred += x_new[j] * beta[j];
                    fc_ridge[(size_t)ti * EPFL_HOURS + h] = pred;
                }
            }

            /* 6. Per-hour Lasso path with active-submatrix G_act + Rank-8 delayed flush */
            uint32_t df_cap = (uint32_t)(df_cap_frac * (double)W);
            if (df_cap < 1U) df_cap = 1U;
            if (df_cap > W - 2U) df_cap = W - 2U;

            for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                const double *ch = C + (size_t)h * P_pad;
                double lam_max = 0.0;
                for (uint32_t j = 0; j < P; j++) {
                    double a = fabs(ch[j]);
                    if (a > lam_max) lam_max = a;
                }

                const size_t out_idx = ((size_t)wi * n_test + ti) * EPFL_HOURS + h;
                if (lam_max <= 1e-15) {
                    fc_win[out_idx] = ym[h];
                    sel_lam[out_idx] = 0.0;
                    act_df[out_idx] = 0.0;
                    converged_fits++;
                    continue;
                }

                double sd_y = sqrt(y_var[h]);
                double eff_tol = cd_tol * (sd_y > 1.0 ? sd_y : 1.0);

                for (uint32_t j = 0; j < P_pad; j++) {
                    beta[j] = 0.0;
                    best_beta[j] = 0.0;
                    r[j] = ch[j];
                    active[j] = 0;
                }
                uint32_t n_act = 0;
                double best_score = 1e300;
                double best_lam = lam_max;
                uint32_t best_df = 0;
                double lam = lam_max;
                int all_conv = 1;

                for (uint32_t kl = 0; kl < n_lam; kl++) {
                    uint32_t sweeps = 0;
                    int lam_conv = 0;
                    while (sweeps < max_iter) {
                        int act_conv = 1;
                        if (n_act > 0U) {
                            uint32_t n_pad = (n_act + 7U) & ~7U;
                            for (uint32_t m = 0; m < n_act; m++) {
                                uint32_t j = act_idx[m];
                                beta_snap[m] = beta[j];
                                r_act[m] = r[j];
                            }
                            for (uint32_t m = n_act; m < n_pad; m++) r_act[m] = 0.0;

                            act_conv = 0;
                            while (sweeps < max_iter) {
                                sweeps++;
                                double max_diff = 0.0;
                                uint32_t nb = 0;
                                for (uint32_t m = 0; m < n_act; m++) {
                                    uint32_t j = act_idx[m];
                                    double rj = r_act[m];
                                    for (uint32_t b = 0; b < nb; b++) {
                                        rj -= buf_g[b][m] * buf_d[b];
                                    }
                                    double old_b = beta[j];
                                    double z = rj + old_b;
                                    double new_b = soft_thresh(z, lam);
                                    double diff = new_b - old_b;
                                    if (diff != 0.0) {
                                        beta[j] = new_b;
                                        double ad = fabs(diff);
                                        if (ad > max_diff) max_diff = ad;
                                        buf_g[nb] = G_act + (size_t)m * P_pad;
                                        buf_d[nb] = diff;
                                        nb++;
                                        if (nb == 8U) {
                                            total_cd_updates += 8U;
                                            scalar_flush_k(r_act, buf_g, buf_d, 8U, n_pad);
                                            nb = 0;
                                        }
                                    }
                                }
                                if (nb > 0U) {
                                    total_cd_updates += nb;
                                    scalar_flush_k(r_act, buf_g, buf_d, nb, n_pad);
                                }
                                if (max_diff < eff_tol) {
                                    act_conv = 1;
                                    break;
                                }
                            }

                            /* Flush net active-set delta into full r[0..P_pad-1] */
                            uint32_t nb = 0;
                            for (uint32_t m = 0; m < n_act; m++) {
                                uint32_t j = act_idx[m];
                                double delta = beta[j] - beta_snap[m];
                                if (delta != 0.0) {
                                    buf_g[nb] = G + (size_t)j * P_pad;
                                    buf_d[nb] = delta;
                                    nb++;
                                    if (nb == 8U) {
                                        scalar_flush_k(r, buf_g, buf_d, 8U, P_pad);
                                        nb = 0;
                                    }
                                }
                            }
                            if (nb > 0U) {
                                scalar_flush_k(r, buf_g, buf_d, nb, P_pad);
                            }
                        }
                        if (!act_conv) break;

                        /* Full KKT check & active-set entry */
                        uint32_t entered = 0;
                        uint32_t nb = 0;
                        for (uint32_t j = 0; j < P; j++) {
                            if (inv_sd[j] == 0.0 || active[j]) continue;
                            double rj = r[j];
                            for (uint32_t b = 0; b < nb; b++) {
                                rj -= buf_g[b][j] * buf_d[b];
                            }
                            if (fabs(rj) > lam) {
                                active[j] = 1;
                                uint32_t idx = n_act++;
                                act_idx[idx] = j;
                                const double *gj = G + (size_t)j * P_pad;
                                double *gact_new = G_act + (size_t)idx * P_pad;
                                for (uint32_t k = 0; k < idx; k++) {
                                    double v = gj[act_idx[k]];
                                    gact_new[k] = v;
                                    G_act[(size_t)k * P_pad + idx] = v;
                                }
                                gact_new[idx] = gj[j];
                                double new_b = soft_thresh(rj, lam);
                                beta[j] = new_b;
                                entered = 1;
                                buf_g[nb] = gj;
                                buf_d[nb] = new_b;
                                nb++;
                                if (nb == 8U) {
                                    total_cd_updates += 8U;
                                    scalar_flush_k(r, buf_g, buf_d, 8U, P_pad);
                                    nb = 0;
                                }
                            }
                        }
                        if (nb > 0U) {
                            total_cd_updates += nb;
                            scalar_flush_k(r, buf_g, buf_d, nb, P_pad);
                        }
                        if (!entered) {
                            lam_conv = 1;
                            break;
                        }
                        sweeps++;
                    }
                    if (!lam_conv) all_conv = 0;

                    /* Evaluate df and MSE via exact identity: MSE = y_var - beta^T (c + r) */
                    uint32_t df = 0;
                    double dot = 0.0;
                    for (uint32_t j = 0; j < P; j++) {
                        double bj = beta[j];
                        if (bj != 0.0) {
                            df++;
                            dot += bj * (ch[j] + r[j]);
                        }
                    }
                    double mse = y_var[h] - dot;
                    if (mse < 1e-12) mse = 1e-12;

                    /* Require true convergence before accepting AICc/BIC candidate */
                    if (lam_conv && (kl == 0U || df < df_cap)) {
                        double score;
                        if (criterion == 0U) {
                            double ddf = (double)df;
                            score = (double)W * log(mse) + 2.0 * ddf
                                  + (2.0 * ddf * (ddf + 1.0)) / (double)(W - df - 1U);
                        } else {
                            score = (double)W * log(mse) + (double)df * log_W;
                        }
                        if (score < best_score) {
                            best_score = score;
                            best_lam = lam;
                            best_df = df;
                            for (uint32_t j = 0; j < P; j++) best_beta[j] = beta[j];
                        }
                    }
                    if (df >= df_cap) break;
                    lam *= lam_ratio;
                }

                if (all_conv) converged_fits++;
                double pred = ym[h];
                for (uint32_t j = 0; j < P; j++) pred += x_new[j] * best_beta[j];
                fc_win[out_idx] = pred;
                sel_lam[out_idx] = best_lam;
                act_df[out_idx] = (double)best_df;
            }
        }

        /* 7. LEAR multi-window equal-weight ensemble for day ti */
        const double inv_nw = 1.0 / (double)n_win;
        for (uint32_t h = 0; h < EPFL_HOURS; h++) {
            double s = 0.0;
            for (uint32_t wi = 0; wi < n_win; wi++) {
                s += fc_win[((size_t)wi * n_test + ti) * EPFL_HOURS + h];
            }
            fc_ens[(size_t)ti * EPFL_HOURS + h] = s * inv_nw;
        }
    }

    /* 8. Forecast accuracy metrics across all (n_win + 3) models */
    const size_t n_obs = (size_t)n_test * EPFL_HOURS;
    const double inv_obs = 1.0 / (double)n_obs;
    const double *Y_test = Y_all + (size_t)t_start * EPFL_HOURS;

    double mae_naive = 0.0, sq_naive = 0.0, smape_naive = 0.0;
    for (size_t idx = 0; idx < n_obs; idx++) {
        double y = Y_test[idx];
        double yh = Y_naive[idx];
        double e = fabs(y - yh);
        mae_naive += e;
        sq_naive += e * e;
        double den = fabs(y) + fabs(yh);
        if (den < 1e-12) den = 1e-12;
        smape_naive += 200.0 * e / den;
    }
    mae_naive *= inv_obs;
    double naive_den = mae_naive > 1e-12 ? mae_naive : 1e-12;

    for (uint32_t m = 0; m < n_win + 3U; m++) {
        const double *pred;
        if (m < n_win) {
            pred = fc_win + (size_t)m * n_obs;
        } else if (m == n_win) {
            pred = fc_ens;
        } else if (m == n_win + 1U) {
            pred = fc_ridge;
        } else {
            pred = Y_naive;
        }
        double mae = 0.0, sq = 0.0, smape = 0.0;
        for (size_t idx = 0; idx < n_obs; idx++) {
            double y = Y_test[idx];
            double yh = pred[idx];
            double e = fabs(y - yh);
            mae += e;
            sq += e * e;
            double den = fabs(y) + fabs(yh);
            if (den < 1e-12) den = 1e-12;
            smape += 200.0 * e / den;
        }
        mae *= inv_obs;
        metrics[m * 4U + 0U] = mae;
        metrics[m * 4U + 1U] = sqrt(sq * inv_obs);
        metrics[m * 4U + 2U] = smape * inv_obs;
        metrics[m * 4U + 3U] = mae / naive_den;
    }
    (void)sq_naive;
    (void)smape_naive;

    /* 9. Diebold-Mariano & Harvey-Leybourne-Newbold tests (4 comparisons):
     *   0: LEAR Ens vs Seasonal Naive (L1)
     *   1: LEAR Ens vs Seasonal Naive (L2 Euclidean daily norm, squared hourly)
     *   2: LEAR Ens vs Ridge/OLS      (L1)
     *   3: LEAR Ens vs Ridge/OLS      (L2 Euclidean daily norm, squared hourly)
     */
    const double *bench_ptrs[4] = { Y_naive, Y_naive, fc_ridge, fc_ridge };
    const int is_l2[4] = { 0, 1, 0, 1 };

    for (uint32_t c = 0; c < 4U; c++) {
        const double *B = bench_ptrs[c];
        /* Daily multivariate norm (Lago et al. 2021: L1 = sum |e|, L2 = sqrt(sum e^2)) */
        for (uint32_t ti = 0; ti < n_test; ti++) {
            double la = 0.0, lb = 0.0;
            for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                size_t idx = (size_t)ti * EPFL_HOURS + h;
                double ea = fabs(Y_test[idx] - fc_ens[idx]);
                double eb = fabs(Y_test[idx] - B[idx]);
                if (is_l2[c]) {
                    la += ea * ea;
                    lb += eb * eb;
                } else {
                    la += ea;
                    lb += eb;
                }
            }
            dm_buf[ti] = is_l2[c] ? (sqrt(la) - sqrt(lb)) : (la - lb);
        }
        compute_dm_hln(dm_buf, n_test, nw_lags, &dm_daily[c], &hln_daily[c]);

        /* Per-hour DM & HLN */
        for (uint32_t h = 0; h < EPFL_HOURS; h++) {
            for (uint32_t ti = 0; ti < n_test; ti++) {
                size_t idx = (size_t)ti * EPFL_HOURS + h;
                double ea = fabs(Y_test[idx] - fc_ens[idx]);
                double eb = fabs(Y_test[idx] - B[idx]);
                dm_buf[ti] = is_l2[c] ? (ea * ea - eb * eb) : (ea - eb);
            }
            compute_dm_hln(
                dm_buf,
                n_test,
                nw_lags,
                &dm_hourly[c * EPFL_HOURS + h],
                &hln_hourly[c * EPFL_HOURS + h]
            );
        }
    }

    *out_converged_fits = converged_fits;
    return total_cd_updates;
}

int main(int argc, char **argv) {
    if (argc != 3) return RC_USAGE;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return RC_IN_IO;

    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0) {
        close(in_fd);
        return RC_IN_IO;
    }
    if (in_st.st_size < (off_t)sizeof(EpflInHeader)) {
        close(in_fd);
        return RC_BAD_MAGIC;
    }
    if ((uint64_t)in_st.st_size > EPFL_MAX_INPUT_BYTES) {
        close(in_fd);
        return RC_BAD_SIZE;
    }

    size_t in_size = (size_t)in_st.st_size;
    uint8_t *in_buf = (uint8_t *)mmap(NULL, in_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) {
        close(in_fd);
        return RC_IN_IO;
    }
    if (read_all(in_fd, in_buf, in_size) != 0) {
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_IN_IO;
    }

    EpflInHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    int vrc = validate_in_header(&hdr, (uint64_t)in_size);
    if (vrc != RC_OK) {
        munmap(in_buf, in_size);
        close(in_fd);
        return vrc;
    }

    /* Input finiteness guard */
    const double *in_vals = (const double *)(in_buf + sizeof(EpflInHeader));
    size_t n_in_doubles = (in_size - sizeof(EpflInHeader)) / sizeof(double);
    for (size_t i = 0; i < n_in_doubles; i++) {
        if (!is_finite_bits(in_vals[i])) {
            munmap(in_buf, in_size);
            close(in_fd);
            return RC_IN_NONFINITE;
        }
    }

    /* TOCTOU-free aliasing guard: open WITHOUT O_TRUNC, fstat, compare (st_dev, st_ino) */
    int out_fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_OUT_IO;
    }
    struct stat out_st;
    if (fstat(out_fd, &out_st) != 0) {
        close(out_fd);
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_OUT_IO;
    }
    if (out_st.st_dev == in_st.st_dev && out_st.st_ino == in_st.st_ino) {
        close(out_fd);
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_ALIAS;
    }
    if (close(in_fd) != 0) {
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_IN_IO;
    }

    /* Allocate & pre-touch output and scratch buffers BEFORE timer */
    uint64_t out_doubles = compute_out_doubles(hdr.n_win, hdr.n_test);
    size_t out_size = sizeof(EpflOutHeader) + (size_t)out_doubles * sizeof(double);
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    memset(out_buf, 0, out_size);

    uint32_t P_pad = (hdr.P + 7U) & ~7U;
    uint32_t max_w = 0;
    for (uint32_t w = 0; w < hdr.n_win; w++) {
        if (hdr.win[w] > max_w) max_w = hdr.win[w];
    }
    uint32_t W_pad_max = (max_w + 3U) & ~3U;
    size_t scratch_doubles = (size_t)P_pad * W_pad_max
                           + (size_t)EPFL_HOURS * W_pad_max
                           + 3ULL * P_pad * P_pad
                           + (size_t)EPFL_HOURS * P_pad
                           + 10ULL * P_pad + 64ULL + hdr.n_test + P_pad;
    size_t scratch_size = scratch_doubles * sizeof(double) + 4096U;
    double *scratch = (double *)mmap(NULL, scratch_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    memset(scratch, 0, scratch_size);

    const double *X_all = in_vals;
    const double *Y_all = X_all + (size_t)hdr.T * hdr.P;
    const double *Y_naive = Y_all + (size_t)hdr.T * hdr.H;
    double *out_data = (double *)(out_buf + sizeof(EpflOutHeader));

    uint32_t converged_fits = 0;
    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();
    uint64_t cd_updates = solve_epflear_scalar(&hdr, X_all, Y_all, Y_naive, out_data, scratch, &converged_fits);
    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;
    double elapsed = (double)ticks / (double)freq;

    /* Post-compute output finiteness guard */
    if (!is_finite_bits(elapsed)) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_NONFINITE;
    }
    for (uint64_t i = 0; i < out_doubles; i++) {
        if (!is_finite_bits(out_data[i])) {
            munmap(scratch, scratch_size);
            munmap(out_buf, out_size);
            close(out_fd);
            munmap(in_buf, in_size);
            return RC_OUT_NONFINITE;
        }
    }

    EpflOutHeader ohdr;
    memset(&ohdr, 0, sizeof(ohdr));
    ohdr.magic = EPFL_OUT_MAGIC;
    ohdr.n_test = hdr.n_test;
    ohdr.H = hdr.H;
    ohdr.n_win = hdr.n_win;
    ohdr.converged_fits = converged_fits;
    ohdr.ticks = ticks;
    ohdr.freq = freq;
    ohdr.cd_updates = cd_updates;
    ohdr.elapsed_sec = elapsed;
    ohdr.flags = 1ULL;
    memcpy(out_buf, &ohdr, sizeof(ohdr));

    if (ftruncate(out_fd, 0) != 0) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    if (write_all(out_fd, out_buf, out_size) != 0) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    if (close(out_fd) != 0) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }

    munmap(scratch, scratch_size);
    munmap(out_buf, out_size);
    munmap(in_buf, in_size);
    return RC_OK;
}
