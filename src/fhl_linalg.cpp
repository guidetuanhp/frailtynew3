#include "fhl_linalg_cpp.h"

#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

inline const double *real_ptr_or_coerce(SEXP s, std::vector<double> &scratch) {
    if (TYPEOF(s) == REALSXP) return REAL(s);
    const R_xlen_t len = Rf_xlength(s);
    scratch.resize(static_cast<std::size_t>(len));
    if (len <= 0) return scratch.data();
    double *out = scratch.data();
    if (TYPEOF(s) == INTSXP || TYPEOF(s) == LGLSXP) {
        const int *ip = INTEGER(s);
        for (R_xlen_t i = 0; i < len; ++i) {
            out[i] = (ip[i] == NA_INTEGER) ? NA_REAL : static_cast<double>(ip[i]);
        }
    } else {
        fhl::ProtectGuard pg;
        SEXP s_r = pg.protect(Rf_coerceVector(s, REALSXP));
        std::memcpy(out, REAL(s_r), static_cast<std::size_t>(len) * sizeof(double));
    }
    return out;
}

inline bool all_finite(const double *arr, std::size_t len) noexcept {
    for (std::size_t i = 0; i < len; ++i) {
        if (!std::isfinite(arr[i])) return false;
    }
    return true;
}

inline SEXP get_list_elt(SEXP list, const char *name) {
    if (Rf_isNull(list) || TYPEOF(list) != VECSXP) return R_NilValue;
    SEXP names = Rf_getAttrib(list, R_NamesSymbol);
    if (Rf_isNull(names) || TYPEOF(names) != STRSXP) return R_NilValue;
    const int len = Rf_length(list);
    if (Rf_length(names) < len) return R_NilValue;
    for (int i = 0; i < len; ++i) {
        if (std::strcmp(CHAR(STRING_ELT(names, i)), name) == 0) {
            return VECTOR_ELT(list, i);
        }
    }
    return R_NilValue;
}

inline bool is_sparse_z_item(SEXP s_zi) {
    return Rf_isS4(s_zi) && Rf_inherits(s_zi, "dgCMatrix");
}

void inspect_z_item_sexp(SEXP s_zi, int n_expected, int *q_out, std::size_t *nnz_out, int *kind_out, std::vector<double> &scratch) {
    if (is_sparse_z_item(s_zi)) {
        SEXP s_dim = R_do_slot(s_zi, Rf_install("Dim"));
        if (TYPEOF(s_dim) != INTSXP || Rf_length(s_dim) != 2) {
            fhl::throw_error("Invalid dgCMatrix Dim slot in Z");
        }
        const int nr = INTEGER(s_dim)[0];
        const int nc = INTEGER(s_dim)[1];
        if (nr != n_expected || nc < 0) {
            fhl::throw_error("Z block dimension (%d x %d) does not match n = %d", nr, nc, n_expected);
        }
        SEXP s_p = R_do_slot(s_zi, Rf_install("p"));
        SEXP s_i = R_do_slot(s_zi, Rf_install("i"));
        SEXP s_x = R_do_slot(s_zi, Rf_install("x"));
        if (TYPEOF(s_p) != INTSXP || nc > INT_MAX - 1 ||
            static_cast<R_xlen_t>(Rf_xlength(s_p)) != static_cast<R_xlen_t>(nc) + 1 ||
            TYPEOF(s_i) != INTSXP || TYPEOF(s_x) != REALSXP) {
            fhl::throw_error("Invalid dgCMatrix slot types or lengths in Z");
        }
        const int *pp = INTEGER(s_p);
        if (pp[0] != 0) fhl::throw_error("Invalid dgCMatrix p[0] != 0 in Z");
        for (int c = 0; c < nc; ++c) {
            if (pp[c] == NA_INTEGER || pp[c + 1] == NA_INTEGER ||
                pp[c + 1] < pp[c] || pp[c] < 0) {
                fhl::throw_error("Invalid dgCMatrix column pointer monotonicity in Z");
            }
        }
        const int nnz = pp[nc];
        if (Rf_length(s_i) < nnz || Rf_length(s_x) < nnz) {
            fhl::throw_error("Truncated dgCMatrix @i or @x slot in Z");
        }
        const int *ip = INTEGER(s_i);
        const double *xp = REAL(s_x);
        for (int c = 0; c < nc; ++c) {
            int prev_row = -1;
            for (int t = pp[c]; t < pp[c + 1]; ++t) {
                if (ip[t] == NA_INTEGER || ip[t] < 0 || ip[t] >= n_expected) {
                    fhl::throw_error("dgCMatrix row index %d out of range [0, %d)", ip[t], n_expected);
                }
                if (ip[t] <= prev_row) {
                    fhl::throw_error("dgCMatrix row indices must be strictly increasing within each column in Z");
                }
                prev_row = ip[t];
                if (!R_FINITE(xp[t])) {
                    fhl::throw_error("Non-finite value in dgCMatrix @x slot in Z");
                }
            }
        }
        *q_out = nc;
        *nnz_out = static_cast<std::size_t>(nnz);
        *kind_out = 1;
        return;
    }

    SEXP s_grp = Rf_getAttrib(s_zi, Rf_install("fhl_group"));
    if (!Rf_isNull(s_grp) && Rf_isMatrix(s_zi) && Rf_nrows(s_zi) == 1) {
        const int nc = Rf_ncols(s_zi);
        if (nc < 0 || TYPEOF(s_grp) != INTSXP || Rf_length(s_grp) != n_expected) {
            fhl::throw_error("Invalid fhl_group placeholder dimension in Z");
        }
        const int *gp = INTEGER(s_grp);
        for (int r = 0; r < n_expected; ++r) {
            if (gp[r] == NA_INTEGER || gp[r] < 1 || gp[r] > nc) {
                fhl::throw_error("fhl_group index out of range [1, %d] at row %d", nc, r + 1);
            }
        }
        *q_out = nc;
        *nnz_out = static_cast<std::size_t>(n_expected);
        *kind_out = 2;
        return;
    }

    if (!Rf_isMatrix(s_zi)) {
        fhl::throw_error("Each element of Z must be a matrix or dgCMatrix");
    }
    const int nr = Rf_nrows(s_zi);
    const int nc = Rf_ncols(s_zi);
    if (nr != n_expected || nc < 0) {
        fhl::throw_error("Dense Z block dimension (%d x %d) does not match n = %d", nr, nc, n_expected);
    }
    const double *zp = real_ptr_or_coerce(s_zi, scratch);
    std::size_t nnz = 0;
    const std::size_t tot = fhl::checked_mul_size(
        static_cast<std::size_t>(nr), static_cast<std::size_t>(nc),
        "Dense Z dimension overflow in inspect_z_item");
    for (std::size_t k = 0; k < tot; ++k) {
        if (!R_FINITE(zp[k])) {
            fhl::throw_error("Non-finite value in dense Z matrix");
        }
        if (zp[k] != 0.0) ++nnz;
    }
    *q_out = nc;
    *nnz_out = nnz;
    *kind_out = 0;
}

void nested_gram_core(
    const fhl::XZDesignView &xz,
    bool include_x,
    const fhl::RiskSetView &risk,
    const double *h,
    const double *w,
    const double *dw,
    const double *ddw,
    const double *a,
    const double *da,
    const double *dda,
    int lev,
    double *ans,
    fhl::GramWorkspace &ws
) {
    const int n = xz.n;
    const int p = include_x ? xz.p : 0;
    const int Q = xz.Q;
    if (p < 0 || Q < 0 || p > INT_MAX - Q) {
        throw std::overflow_error("Dimension overflow in nested_gram_core");
    }
    const int k = p + Q;
    const int m = risk.m;
    const double *X = xz.X;
    if (k <= 0) return;
    if (m < 0 || n < 0) {
        throw std::invalid_argument("Invalid dimensions in nested_gram_core");
    }

    const std::size_t mp1 = static_cast<std::size_t>(m) + 1;
    const std::size_t kk_len = fhl::checked_mul_size(static_cast<std::size_t>(k), static_cast<std::size_t>(k), "nested_gram_core");

    if (ws.ca.size() < mp1) ws.ca.resize(mp1);
    if (lev >= 1 && ws.cd.size() < mp1) ws.cd.resize(mp1);
    if (lev == 2 && ws.ce.size() < mp1) ws.ce.resize(mp1);

    ws.ca[0] = fhl::DoubleDouble{};
    if (lev >= 1) ws.cd[0] = fhl::DoubleDouble{};
    if (lev == 2) ws.ce[0] = fhl::DoubleDouble{};
    fhl::DoubleDouble sa{}, sd{}, se{};
    for (int r = 0; r < m; ++r) {
        const int j = risk.ord[r] - 1;
        sa.add(a[j]);
        ws.ca[static_cast<std::size_t>(r) + 1] = sa;
        if (lev >= 1) {
            sd.add(da[j]);
            ws.cd[static_cast<std::size_t>(r) + 1] = sd;
        }
        if (lev == 2) {
            se.add(dda[j]);
            ws.ce[static_cast<std::size_t>(r) + 1] = se;
        }
    }

    std::fill_n(ans, kk_len, 0.0);

    if (lev == 0 && include_x && X && p > 0 &&
        static_cast<std::size_t>(xz.nnz) * 4 <= static_cast<std::size_t>(Q) * static_cast<std::size_t>(n)) {
        if (n == 0) return;

        const std::size_t pn_len = fhl::checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(n), "nested_gram_core");
        const std::size_t pq_len = fhl::checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(Q), "nested_gram_core");
        const std::size_t pp_len = fhl::checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(p), "nested_gram_core");
        if (ws.D.size() < pn_len) ws.D.resize(pn_len);
        if (ws.F.size() < pn_len) ws.F.resize(pn_len);
        if (ws.M1.size() < pn_len) ws.M1.resize(pn_len);
        if (pq_len > 0 && ws.M2.size() < pq_len) ws.M2.resize(pq_len);
        if (ws.M3.size() < pp_len) ws.M3.resize(pp_len);
        if (ws.S.size() < static_cast<std::size_t>(p)) ws.S.resize(static_cast<std::size_t>(p));
        if (ws.p_row.size() < static_cast<std::size_t>(p)) ws.p_row.resize(static_cast<std::size_t>(p));
        if (ws.D1.size() < static_cast<std::size_t>(n)) ws.D1.resize(static_cast<std::size_t>(n));
        if (ws.D2.size() < static_cast<std::size_t>(n)) ws.D2.resize(static_cast<std::size_t>(n));

        double *X_rn = ws.D.data();
        double *G_x = ws.F.data();
        double *R_X = ws.M1.data();
        double *ans_xz = (pq_len > 0) ? ws.M2.data() : nullptr;
        double *T_xx = ws.M3.data();
        double *S_x = ws.S.data();
        double *u_xz = ws.p_row.data();
        double *cw_buf = ws.D1.data();
        double *hsub_buf = ws.D2.data();

        if (pq_len > 0) std::fill_n(ans_xz, pq_len, 0.0);
        std::fill_n(S_x, static_cast<std::size_t>(p), 0.0);
        std::fill_n(u_xz, static_cast<std::size_t>(p), 0.0);

        for (int ii = n - 1; ii >= 0; --ii) {
            const int r = risk.obs[ii] - 1;
            const int idx = risk.hi[r];
            const double W = w[r];
            const double cw = ws.ca[static_cast<std::size_t>(idx)].to_double() * W;
            cw_buf[ii] = cw;
            hsub_buf[ii] = h[r] - cw * W;

            double *x_col = X_rn + static_cast<std::size_t>(p) * static_cast<std::size_t>(ii);
            double *rx_col = R_X + static_cast<std::size_t>(p) * static_cast<std::size_t>(ii);
            for (int j = 0; j < p; ++j) {
                const double xv = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                x_col[j] = xv;
                rx_col[j] = u_xz[j];
                u_xz[j] += cw * xv;
            }
        }

        for (int ii = 0; ii < n; ++ii) {
            const int r = risk.obs[ii] - 1;
            const double W = w[r];
            const double cw = cw_buf[ii];
            const double h_sub = hsub_buf[ii];
            const double half_h = 0.5 * h_sub;
            const double *x_col = X_rn + static_cast<std::size_t>(p) * static_cast<std::size_t>(ii);
            double *gx_col = G_x + static_cast<std::size_t>(p) * static_cast<std::size_t>(ii);
            for (int j = 0; j < p; ++j) {
                gx_col[j] = half_h * x_col[j] - cw * S_x[j];
            }

            const int rstart = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
            const int rend = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
            if (rstart < rend) {
                const double *rx_col = R_X + static_cast<std::size_t>(p) * static_cast<std::size_t>(ii);
                for (int j = 0; j < p; ++j) {
                    u_xz[j] = h_sub * x_col[j] - cw * S_x[j] - W * rx_col[j];
                }
                for (int t = rstart; t < rend; ++t) {
                    const double zt = xz.row_val[t];
                    if (zt != 0.0) {
                        const int cz = xz.col_idx[t];
                        if (ans_xz) {
                            double *xz_col = ans_xz + static_cast<std::size_t>(p) * static_cast<std::size_t>(cz);
                            for (int j = 0; j < p; ++j) {
                                xz_col[j] += zt * u_xz[j];
                            }
                        }
                        if (h_sub != 0.0) {
                            const int jt = p + cz;
                            const double h_zt = h_sub * zt;
                            for (int u = rstart; u < rend; ++u) {
                                const double zu = xz.row_val[u];
                                if (zu != 0.0) {
                                    const int ju = p + xz.col_idx[u];
                                    ans[static_cast<std::size_t>(jt) + static_cast<std::size_t>(k) * static_cast<std::size_t>(ju)] += h_zt * zu;
                                }
                            }
                        }
                    }
                }
            }

            for (int j = 0; j < p; ++j) {
                S_x[j] += W * x_col[j];
            }
        }

        Eigen::Map<const Eigen::MatrixXd> Gx_map(G_x, p, n);
        Eigen::Map<const Eigen::MatrixXd> Xrn_map(X_rn, p, n);
        Eigen::Map<Eigen::MatrixXd> T_map(T_xx, p, p);
        T_map.noalias() = Gx_map * Xrn_map.transpose();
        Eigen::Map<Eigen::MatrixXd> ans_map(ans, k, k);
        ans_map.topLeftCorner(p, p).noalias() = T_map + T_map.transpose();

        if (Q > 0) {
            Eigen::Map<const Eigen::MatrixXd> xz_map(ans_xz, p, Q);
            ans_map.topRightCorner(p, Q) = xz_map;
            ans_map.bottomLeftCorner(Q, p) = xz_map.transpose();

            const std::size_t qq_len = fhl::checked_mul_size(static_cast<std::size_t>(Q), static_cast<std::size_t>(Q), "nested_gram_core");
            if (ws.Mmat.size() < qq_len) ws.Mmat.resize(qq_len);
            std::fill_n(ws.Mmat.begin(), qq_len, 0.0);

            int nth = (k >= 128) ? fhl::fhl_omp_threads() : 1;
            const int n_blocks4 = (Q + 3) / 4;
            if (nth > n_blocks4) nth = (n_blocks4 >= 1) ? n_blocks4 : 1;
            const int blocks_per_th = (n_blocks4 + nth - 1) / nth;
            const int strip = blocks_per_th * 4;

            const int n_strips = nth;
            if (ws.strip_pool.size() < static_cast<std::size_t>(nth)) {
                ws.strip_pool.resize(static_cast<std::size_t>(nth));
            }
            for (int tid = 0; tid < nth; ++tid) {
                auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
                if (sb.S_loc.size() < static_cast<std::size_t>(strip)) sb.S_loc.resize(static_cast<std::size_t>(strip));
            }

            double *Mzz = ws.Mmat.data();
            FHL_OMP_PARALLEL(num_threads(nth) if (nth > 1))
            {
                const int tid = omp_get_thread_num();
                double *S_loc = ws.strip_pool[static_cast<std::size_t>(tid)].S_loc.data();
                FHL_OMP_FOR_IN(schedule(static))
                for (int st = 0; st < n_strips; ++st) {
                    const int t_lo = st * strip;
                    const int t_hi = std::min(t_lo + strip, Q);
                    const int len = t_hi - t_lo;
                    if (len <= 0) continue;
                    std::fill_n(S_loc, static_cast<std::size_t>(len), 0.0);
                    Eigen::Map<Eigen::VectorXd> Sz_map(S_loc, len);
                    for (int ii = 0; ii < n; ++ii) {
                        const int r = risk.obs[ii] - 1;
                        const double W = w[r];
                        const double cw = cw_buf[ii];
                        const int rstart = xz.row_ptr[r];
                        const int rend = xz.row_ptr[r + 1];
                        if (cw != 0.0) {
                            for (int t = rstart; t < rend; ++t) {
                                const double zv = xz.row_val[t];
                                if (zv != 0.0) {
                                    const int jz = xz.col_idx[t];
                                    const double sc = cw * zv;
                                    Eigen::Map<Eigen::VectorXd> dst_map(Mzz + static_cast<std::size_t>(Q) * static_cast<std::size_t>(jz) + t_lo, len);
                                    dst_map.noalias() += sc * Sz_map;
                                }
                            }
                        }
                        for (int t = rstart; t < rend; ++t) {
                            const int jz = xz.col_idx[t];
                            if (jz >= t_lo && jz < t_hi) {
                                S_loc[jz - t_lo] += W * xz.row_val[t];
                            }
                        }
                    }
                }
            }

            FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1))
            for (int j = 0; j < Q; ++j) {
                for (int i = 0; i <= j; ++i) {
                    const std::size_t ij_m = static_cast<std::size_t>(i) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(j);
                    const std::size_t ji_m = static_cast<std::size_t>(j) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(i);
                    const std::size_t ij_a = static_cast<std::size_t>(p + i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(p + j);
                    const std::size_t ji_a = static_cast<std::size_t>(p + j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(p + i);
                    const double v = ans[ij_a] - (Mzz[ij_m] + Mzz[ji_m]);
                    ans[ij_a] = v;
                    ans[ji_a] = v;
                }
            }
        }
        return;
    }

    if (lev >= 1) {
        if (ws.Mmat.size() < kk_len) ws.Mmat.resize(kk_len);
        std::fill_n(ws.Mmat.begin(), kk_len, 0.0);
    }

    if (ws.nz_idx.size() < static_cast<std::size_t>(k)) ws.nz_idx.resize(static_cast<std::size_t>(k));
    if (ws.nz_val.size() < static_cast<std::size_t>(k)) ws.nz_val.resize(static_cast<std::size_t>(k));

    int *nz_idx0 = ws.nz_idx.data();
    double *nz_val0 = ws.nz_val.data();

    auto apply_diag_hsub = [&]() {
        for (int ii = 0; ii < n; ++ii) {
            const int r = risk.obs[ii] - 1;
            const int idx = risk.hi[r];
            const double W = w[r];
            const double V = (lev >= 1) ? dw[r] : 0.0;
            const double Qv = (lev == 2) ? ddw[r] : 0.0;
            const double c = ws.ca[static_cast<std::size_t>(idx)].to_double();
            const double d = (lev >= 1) ? ws.cd[static_cast<std::size_t>(idx)].to_double() : 0.0;
            const double e = (lev == 2) ? ws.ce[static_cast<std::size_t>(idx)].to_double() : 0.0;
            double diagcoef = 0.0;
            if (lev == 0) {
                diagcoef = c * W * W;
            } else if (lev == 1) {
                diagcoef = 2.0 * c * W * V + d * W * W;
            } else {
                diagcoef = c * (2.0 * W * Qv + 2.0 * V * V) + 4.0 * d * W * V + e * W * W;
            }

            int count = 0;
            if (include_x && X) {
                for (int j = 0; j < p; ++j) {
                    const double xv = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                    if (xv != 0.0) {
                        nz_idx0[count] = j;
                        nz_val0[count] = xv;
                        ++count;
                    }
                }
            }
            const int rstart = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
            const int rend = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
            for (int t = rstart; t < rend; ++t) {
                const double zv = xz.row_val[t];
                if (zv != 0.0) {
                    nz_idx0[count] = p + xz.col_idx[t];
                    nz_val0[count] = zv;
                    ++count;
                }
            }
            const double h_sub = h[r] - diagcoef;
            if (h_sub != 0.0) {
                if (count == 1) {
                    const int j = nz_idx0[0];
                    const double z0 = nz_val0[0];
                    ans[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(j)] += h_sub * z0 * z0;
                } else {
                    for (int i = 0; i < count; ++i) {
                        const int j = nz_idx0[i];
                        const double h_bj = h_sub * nz_val0[i];
                        for (int t = 0; t < count; ++t) {
                            const int l = nz_idx0[t];
                            ans[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(l)] += h_bj * nz_val0[t];
                        }
                    }
                }
            }
        }
    };
    if (lev >= 1) apply_diag_hsub();

    int nth = (k >= 128) ? fhl::fhl_omp_threads() : 1;
    const int n_blocks4 = (k + 3) / 4;
    if (nth > n_blocks4) nth = (n_blocks4 >= 1) ? n_blocks4 : 1;
    const int blocks_per_th = (n_blocks4 + nth - 1) / nth;
    const int strip = blocks_per_th * 4;
    const bool use_cache_strips = (nth == 1 && lev == 0 && !include_x && k >= 512);
    const int n_passes = use_cache_strips ? ((k + 511) / 512) : nth;
    const int pass_strip = use_cache_strips ? 512 : strip;

    constexpr int kGramTileN = 128;
    const bool use_x_gemm = (lev == 0 && include_x && X && p >= 8 && n >= 200);

    if (ws.strip_pool.size() < static_cast<std::size_t>(nth)) {
        ws.strip_pool.resize(static_cast<std::size_t>(nth));
    }
    for (int tid = 0; tid < nth; ++tid) {
        const int t_lo = tid * pass_strip;
        const int t_hi = std::min(t_lo + pass_strip, k);
        const int len = std::max(0, t_hi - t_lo);
        auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
        if (len > 0) {
            if (sb.S_loc.size() < static_cast<std::size_t>(len)) sb.S_loc.resize(static_cast<std::size_t>(len));
            std::fill_n(sb.S_loc.begin(), static_cast<std::size_t>(len), 0.0);
            if (use_x_gemm) {
                const std::size_t h_need = static_cast<std::size_t>(len) * static_cast<std::size_t>(kGramTileN);
                const std::size_t x_need = static_cast<std::size_t>(kGramTileN) * static_cast<std::size_t>(p);
                if (sb.cr_loc.size() < h_need) sb.cr_loc.resize(h_need);
                if (sb.D_loc.size() < x_need) sb.D_loc.resize(x_need);
            }
            if (lev >= 1) {
                if (sb.D_loc.size() < static_cast<std::size_t>(len)) sb.D_loc.resize(static_cast<std::size_t>(len));
                if (sb.cr_loc.size() < static_cast<std::size_t>(len)) sb.cr_loc.resize(static_cast<std::size_t>(len));
                std::fill_n(sb.D_loc.begin(), static_cast<std::size_t>(len), 0.0);
            }
            if (lev == 2) {
                if (sb.E_loc.size() < static_cast<std::size_t>(len)) sb.E_loc.resize(static_cast<std::size_t>(len));
                std::fill_n(sb.E_loc.begin(), static_cast<std::size_t>(len), 0.0);
            }
            if (sb.nz_i.size() < static_cast<std::size_t>(k)) sb.nz_i.resize(static_cast<std::size_t>(k));
            if (sb.nz_v.size() < static_cast<std::size_t>(k)) sb.nz_v.resize(static_cast<std::size_t>(k));
        }
    }

    double *Mmat = (lev == 0) ? ans : ws.Mmat.data();
    const fhl::DoubleDouble *ca_ptr = ws.ca.data();
    const fhl::DoubleDouble *cd_ptr = (lev >= 1) ? ws.cd.data() : nullptr;
    const fhl::DoubleDouble *ce_ptr = (lev == 2) ? ws.ce.data() : nullptr;

    if (use_cache_strips) {
        auto &sb = ws.strip_pool[0];
        double *S_loc = sb.S_loc.data();
        int *nz_i = sb.nz_i.data();
        double *nz_v = sb.nz_v.data();
        for (int pass = 0; pass < n_passes; ++pass) {
            const int t_lo = pass * pass_strip;
            const int t_hi = std::min(t_lo + pass_strip, k);
            const int len = t_hi - t_lo;
            if (len <= 0) continue;
            std::fill_n(S_loc, static_cast<std::size_t>(len), 0.0);
            for (int ii = 0; ii < n; ++ii) {
                const int r = risk.obs[ii] - 1;
                const int idx = risk.hi[r];
                const double W = w[r];
                const double cw = ca_ptr[idx].to_double() * W;
                const int rstart = xz.row_ptr[r];
                const int rend = xz.row_ptr[r + 1];
                int count = 0;
                for (int t = rstart; t < rend; ++t) {
                    const double zv = xz.row_val[t];
                    if (zv != 0.0) {
                        nz_i[count] = p + xz.col_idx[t];
                        nz_v[count] = zv;
                        ++count;
                    }
                }
                if (cw != 0.0) {
                    for (int i = 0; i < count; ++i) {
                        const int j = nz_i[i];
                        const double sc = cw * nz_v[i];
                        double *dst = Mmat + static_cast<std::size_t>(k) * static_cast<std::size_t>(j) + t_lo;
                        if (len >= 16) {
                            Eigen::Map<Eigen::VectorXd>(dst, len).noalias() +=
                                sc * Eigen::Map<const Eigen::VectorXd>(S_loc, len);
                        } else {
                            for (int u = 0; u < len; ++u) dst[u] += sc * S_loc[u];
                        }
                    }
                }
                for (int i = 0; i < count; ++i) {
                    const int j = nz_i[i];
                    if (j >= t_lo && j < t_hi) S_loc[j - t_lo] += W * nz_v[i];
                }
            }
        }
    } else {
    const int n_strips = nth;
    for (int tid = 0; tid < nth; ++tid) {
        auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
        if (sb.S_loc.size() < static_cast<std::size_t>(strip)) sb.S_loc.resize(static_cast<std::size_t>(strip));
        if (lev >= 1) {
            if (sb.D_loc.size() < static_cast<std::size_t>(strip)) sb.D_loc.resize(static_cast<std::size_t>(strip));
            if (sb.cr_loc.size() < static_cast<std::size_t>(strip)) sb.cr_loc.resize(static_cast<std::size_t>(strip));
        } else if (use_x_gemm) {
            const std::size_t cr_need = static_cast<std::size_t>(strip) * static_cast<std::size_t>(kGramTileN);
            const std::size_t d_need = static_cast<std::size_t>(kGramTileN) * static_cast<std::size_t>(p);
            if (sb.cr_loc.size() < cr_need) sb.cr_loc.resize(cr_need);
            if (sb.D_loc.size() < d_need) sb.D_loc.resize(d_need);
        }
        if (lev == 2 && sb.E_loc.size() < static_cast<std::size_t>(strip)) sb.E_loc.resize(static_cast<std::size_t>(strip));
        if (sb.nz_i.size() < static_cast<std::size_t>(k)) sb.nz_i.resize(static_cast<std::size_t>(k));
        if (sb.nz_v.size() < static_cast<std::size_t>(k)) sb.nz_v.resize(static_cast<std::size_t>(k));
    }
    FHL_OMP_PARALLEL(num_threads(nth) if (nth > 1))
    {
        const int tid = omp_get_thread_num();
        auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
        double *S_loc = sb.S_loc.data();
        double *D_loc = (lev >= 1 || use_x_gemm) ? sb.D_loc.data() : nullptr;
        double *E_loc = (lev == 2) ? sb.E_loc.data() : nullptr;
        double *cr_loc = (lev >= 1 || use_x_gemm) ? sb.cr_loc.data() : nullptr;
        int *nz_i = sb.nz_i.data();
        double *nz_v = sb.nz_v.data();

        FHL_OMP_FOR_IN(schedule(static))
        for (int st = 0; st < n_strips; ++st) {
            const int t_lo = st * strip;
            const int t_hi = std::min(t_lo + strip, k);
            const int len = t_hi - t_lo;
            if (len <= 0) continue;
            std::fill_n(S_loc, static_cast<std::size_t>(len), 0.0);
            if (lev >= 1) std::fill_n(D_loc, static_cast<std::size_t>(len), 0.0);
            if (lev == 2) std::fill_n(E_loc, static_cast<std::size_t>(len), 0.0);

            if (use_x_gemm) {
                const int jx_lo = std::max(0, t_lo);
                const int jx_hi = std::min(p, t_hi);
                for (int ii0 = 0; ii0 < n; ii0 += kGramTileN) {
                    const int b_len = std::min(kGramTileN, n - ii0);
                    for (int bi = 0; bi < b_len; ++bi) {
                        const int r = risk.obs[ii0 + bi] - 1;
                        const int idx = risk.hi[r];
                        const double W = w[r];
                        const double cw = ca_ptr[idx].to_double() * W;
                        double *h_col = cr_loc + static_cast<std::size_t>(bi) * static_cast<std::size_t>(len);
                        for (int u = 0; u < len; ++u) h_col[u] = cw * S_loc[u];
                        for (int j = 0; j < p; ++j) {
                            D_loc[static_cast<std::size_t>(bi) + static_cast<std::size_t>(b_len) * static_cast<std::size_t>(j)] =
                                X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                        }
                        const int rstart = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
                        const int rend = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
                        if (cw != 0.0) {
                            for (int t = rstart; t < rend; ++t) {
                                const double zv = xz.row_val[t];
                                if (zv != 0.0) {
                                    const int jz = p + xz.col_idx[t];
                                    const double sc = cw * zv;
                                    double *dst = Mmat + static_cast<std::size_t>(k) * static_cast<std::size_t>(jz) + t_lo;
                                    for (int u = 0; u < len; ++u) dst[u] += sc * S_loc[u];
                                }
                            }
                        }
                        for (int j = jx_lo; j < jx_hi; ++j) {
                            S_loc[j - t_lo] += W * X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                        }
                        for (int t = rstart; t < rend; ++t) {
                            const int jz = p + xz.col_idx[t];
                            if (jz >= t_lo && jz < t_hi) S_loc[jz - t_lo] += W * xz.row_val[t];
                        }
                    }
                    Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> M_blk(Mmat + t_lo, len, p, Eigen::OuterStride<>(k));
                    Eigen::Map<const Eigen::MatrixXd> H_map(cr_loc, len, b_len);
                    Eigen::Map<const Eigen::MatrixXd> X_map(D_loc, b_len, p);
                    M_blk.noalias() += H_map * X_map;
                }
            } else for (int ii = 0; ii < n; ++ii) {
                const int r = risk.obs[ii] - 1;
                const int idx = risk.hi[r];
                const double W = w[r];
                const double c = ca_ptr[idx].to_double();
                int count = 0;
                if (include_x && X) {
                    for (int j = 0; j < p; ++j) {
                        const double xv = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                        if (xv != 0.0) {
                            nz_i[count] = j;
                            nz_v[count] = xv;
                            ++count;
                        }
                    }
                }
                const int rstart = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
                const int rend = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
                for (int t = rstart; t < rend; ++t) {
                    const double zv = xz.row_val[t];
                    if (zv != 0.0) {
                        nz_i[count] = p + xz.col_idx[t];
                        nz_v[count] = zv;
                        ++count;
                    }
                }

                if (lev == 0) {
                    const double cw = c * W;
                    if (cw != 0.0) {
                        for (int i = 0; i < count; ++i) {
                            const int j = nz_i[i];
                            const double sc = cw * nz_v[i];
                            double *dst = Mmat + static_cast<std::size_t>(k) * static_cast<std::size_t>(j) + t_lo;
                            if (len >= 16) {
                                Eigen::Map<Eigen::VectorXd>(dst, len).noalias() +=
                                    sc * Eigen::Map<const Eigen::VectorXd>(S_loc, len);
                            } else {
                                for (int u = 0; u < len; ++u) dst[u] += sc * S_loc[u];
                            }
                        }
                    }
                    for (int i = 0; i < count; ++i) {
                        const int j = nz_i[i];
                        if (j >= t_lo && j < t_hi) S_loc[j - t_lo] += W * nz_v[i];
                    }
                } else if (lev == 1) {
                    const double V = dw[r];
                    const double d = cd_ptr[idx].to_double();
                    const double a_s = c * V + d * W;
                    const double a_d = c * W;
                    for (int u = 0; u < len; ++u) cr_loc[u] = a_s * S_loc[u] + a_d * D_loc[u];
                    for (int i = 0; i < count; ++i) {
                        const int j = nz_i[i];
                        const double sc = nz_v[i];
                        if (sc != 0.0) {
                            double *dst = Mmat + static_cast<std::size_t>(k) * static_cast<std::size_t>(j) + t_lo;
                            for (int u = 0; u < len; ++u) dst[u] += sc * cr_loc[u];
                        }
                    }
                    for (int i = 0; i < count; ++i) {
                        const int j = nz_i[i];
                        if (j >= t_lo && j < t_hi) {
                            const double bj = nz_v[i];
                            S_loc[j - t_lo] += W * bj;
                            D_loc[j - t_lo] += V * bj;
                        }
                    }
                } else {
                    const double V = dw[r];
                    const double Qv = ddw[r];
                    const double d = cd_ptr[idx].to_double();
                    const double e = ce_ptr[idx].to_double();
                    const double a_s = c * Qv + 2.0 * d * V + e * W;
                    const double a_d = 2.0 * (c * V + d * W);
                    const double a_e = c * W;
                    for (int u = 0; u < len; ++u) cr_loc[u] = a_s * S_loc[u] + a_d * D_loc[u] + a_e * E_loc[u];
                    for (int i = 0; i < count; ++i) {
                        const int j = nz_i[i];
                        const double sc = nz_v[i];
                        if (sc != 0.0) {
                            double *dst = Mmat + static_cast<std::size_t>(k) * static_cast<std::size_t>(j) + t_lo;
                            for (int u = 0; u < len; ++u) dst[u] += sc * cr_loc[u];
                        }
                    }
                    for (int i = 0; i < count; ++i) {
                        const int j = nz_i[i];
                        if (j >= t_lo && j < t_hi) {
                            const double bj = nz_v[i];
                            S_loc[j - t_lo] += W * bj;
                            D_loc[j - t_lo] += V * bj;
                            E_loc[j - t_lo] += Qv * bj;
                        }
                    }
                }
            }
        }
    }
    }

    constexpr int kSymTile = 32;
    const int nb_sym = (k + kSymTile - 1) / kSymTile;
    if (lev == 0) {
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1))
        for (int jb = 0; jb < nb_sym; ++jb) {
            const int j0 = jb * kSymTile;
            const int j1 = std::min(k, j0 + kSymTile);
            for (int ib = 0; ib <= jb; ++ib) {
                const int i0 = ib * kSymTile;
                const int i1 = std::min(k, i0 + kSymTile);
                for (int j = j0; j < j1; ++j) {
                    const int i_end = (ib == jb) ? (j + 1) : i1;
                    for (int i = i0; i < i_end; ++i) {
                        const std::size_t ij = static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(j);
                        const std::size_t ji = static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(i);
                        const double v = -(ans[ij] + ans[ji]);
                        ans[ij] = v;
                        ans[ji] = v;
                    }
                }
            }
        }
        apply_diag_hsub();
    } else {
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1))
        for (int jb = 0; jb < nb_sym; ++jb) {
            const int j0 = jb * kSymTile;
            const int j1 = std::min(k, j0 + kSymTile);
            for (int ib = 0; ib <= jb; ++ib) {
                const int i0 = ib * kSymTile;
                const int i1 = std::min(k, i0 + kSymTile);
                for (int j = j0; j < j1; ++j) {
                    const int i_end = (ib == jb) ? (j + 1) : i1;
                    for (int i = i0; i < i_end; ++i) {
                        const std::size_t ij = static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(j);
                        const std::size_t ji = static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(i);
                        const double v = ans[ij] - (Mmat[ij] + Mmat[ji]);
                        ans[ij] = v;
                        ans[ji] = v;
                    }
                }
            }
        }
    }
}

void build_backward_matrix(
    const fhl::XZDesignView &xz,
    int p,
    const fhl::RiskSetView &risk,
    const double *w,
    double *out_mk,
    fhl::GramWorkspace &ws,
    int nth
) {
    const int n = xz.n;
    const int m = risk.m;
    const int Q = xz.Q;
    const int k = p + Q;
    const double *X = xz.X;
    if (k <= 0 || m <= 0 || risk.n < 0 || risk.m < 0 || risk.n != n) return;

    if (ws.risk_pool.size() < static_cast<std::size_t>(nth)) {
        ws.risk_pool.resize(static_cast<std::size_t>(nth));
    }
    if (ws.strip_pool.size() < static_cast<std::size_t>(nth)) {
        ws.strip_pool.resize(static_cast<std::size_t>(nth));
    }
    for (int tid = 0; tid < nth; ++tid) {
        ws.risk_pool[static_cast<std::size_t>(tid)].ensure(m, n);
        if (ws.strip_pool[static_cast<std::size_t>(tid)].S_loc.size() < static_cast<std::size_t>(std::max(1, n))) {
            ws.strip_pool[static_cast<std::size_t>(tid)].S_loc.resize(static_cast<std::size_t>(std::max(1, n)));
        }
    }

    FHL_OMP_PARALLEL(num_threads(nth) if (k >= 32 && nth > 1))
    {
        const int tid = omp_get_thread_num();
        fhl::RiskWorkspace &rws = ws.risk_pool[static_cast<std::size_t>(tid)];
        double *col_buf = ws.strip_pool[static_cast<std::size_t>(tid)].S_loc.data();

        FHL_OMP_FOR_IN(schedule(static))
        for (int c = 0; c < k; ++c) {
            double *dst = out_mk + static_cast<std::size_t>(c) * static_cast<std::size_t>(m);
            if (c < p) {
                if (!X) {
                    std::fill_n(dst, m, 0.0);
                    continue;
                }
                const double *x_col = X + static_cast<std::size_t>(c) * static_cast<std::size_t>(n);
                for (int i = 0; i < n; ++i) col_buf[i] = w[i] * x_col[i];
                fhl::risk_backward(risk, col_buf, dst, rws);
            } else {
                const int cz = c - p;
                fhl::risk_backward_sparse(
                    risk,
                    xz.col_ptr[cz],
                    xz.col_ptr[cz + 1],
                    xz.row_idx,
                    xz.col_val,
                    w,
                    dst,
                    rws
                );
            }
        }
    }
}

void accum_diag_lower(
    const fhl::XZDesignView &xz,
    bool include_x,
    const double *h,
    int k,
    double *result,
    fhl::GramWorkspace &ws
) {
    const int n = xz.n;
    const int p = include_x ? xz.p : 0;
    const double *X = xz.X;
    if (ws.nz_idx.size() < static_cast<std::size_t>(k)) ws.nz_idx.resize(static_cast<std::size_t>(k));
    if (ws.nz_val.size() < static_cast<std::size_t>(k)) ws.nz_val.resize(static_cast<std::size_t>(k));
    int *nz_idx = ws.nz_idx.data();
    double *nz_val = ws.nz_val.data();

    for (int r = 0; r < n; ++r) {
        const double hr = h[r];
        if (hr == 0.0) continue;
        int count = 0;
        if (include_x && X) {
            for (int j = 0; j < p; ++j) {
                const double xv = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                if (xv != 0.0) {
                    nz_idx[count] = j;
                    nz_val[count] = xv;
                    ++count;
                }
            }
        }
        const int rstart = (xz.Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
        const int rend = (xz.Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
        for (int t = rstart; t < rend; ++t) {
            const double zv = xz.row_val[t];
            if (zv != 0.0) {
                nz_idx[count] = p + xz.col_idx[t];
                nz_val[count] = zv;
                ++count;
            }
        }
        for (int jj = 0; jj < count; ++jj) {
            const int j = nz_idx[jj];
            const double hr_vj = hr * nz_val[jj];
            for (int ii = 0; ii <= jj; ++ii) {
                const int i = nz_idx[ii];
                if (i >= j) {
                    result[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * static_cast<std::size_t>(j)] += hr_vj * nz_val[ii];
                } else {
                    result[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(i)] += hr_vj * nz_val[ii];
                }
            }
        }
    }
}

void general_gram_core(
    const fhl::XZDesignView &xz,
    bool include_x,
    const fhl::RiskSetView &risk,
    const double *h,
    const double *w,
    const double *dw,
    const double *ddw,
    const double *a,
    const double *da,
    const double *dda,
    int lev,
    double *result,
    fhl::GramWorkspace &ws
) {
    const int n = xz.n;
    const int p = include_x ? xz.p : 0;
    const int Q = xz.Q;
    if (p < 0 || Q < 0 || p > INT_MAX - Q) {
        throw std::overflow_error("Dimension overflow in general_gram_core");
    }
    const int k = p + Q;
    const int m = risk.m;
    if (k <= 0) return;
    if (m < 0 || n < 0) {
        throw std::invalid_argument("Invalid dimensions in general_gram_core");
    }

    const std::size_t kk_len = fhl::checked_mul_size(static_cast<std::size_t>(k), static_cast<std::size_t>(k), "general_gram_core");
    const std::size_t mk_len = fhl::checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(k), "general_gram_core");

    std::fill_n(result, kk_len, 0.0);
    accum_diag_lower(xz, include_x, h, k, result, ws);

    if (m > 0) {
        const int nth = (k >= 32) ? fhl::fhl_omp_threads() : 1;
        if (ws.F.size() < mk_len) ws.F.resize(mk_len);
        if (lev >= 1 && ws.D.size() < mk_len) ws.D.resize(mk_len);
        if (lev == 2 && ws.E.size() < mk_len) ws.E.resize(mk_len);

        build_backward_matrix(xz, p, risk, w, ws.F.data(), ws, nth);
        if (lev >= 1) build_backward_matrix(xz, p, risk, dw, ws.D.data(), ws, nth);
        if (lev == 2) build_backward_matrix(xz, p, risk, ddw, ws.E.data(), ws, nth);

        Eigen::Map<Eigen::MatrixXd> out_mat(result, k, k);
        Eigen::Map<const Eigen::MatrixXd> F_mat(ws.F.data(), m, k);

        constexpr int B_COL = 64;
        const int nth_gemm = (k >= 128 && m >= 16) ? fhl::fhl_omp_threads() : 1;
        (void)nth_gemm;
        const int n_panels = (k + B_COL - 1) / B_COL;

        if (lev == 0) {
            bool all_nonneg = true;
            for (int r = 0; r < m; ++r) {
                if (a[r] < 0.0) { all_nonneg = false; break; }
            }
            if (ws.M1.size() < mk_len) ws.M1.resize(mk_len);
            if (all_nonneg) {
                if (ws.a_sqrt.size() < static_cast<std::size_t>(m)) ws.a_sqrt.resize(static_cast<std::size_t>(m));
                for (int r = 0; r < m; ++r) ws.a_sqrt[static_cast<std::size_t>(r)] = std::sqrt(a[r]);
                for (int j = 0; j < k; ++j) {
                    const double *fj = ws.F.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    double *m1j = ws.M1.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    for (int r = 0; r < m; ++r) m1j[r] = ws.a_sqrt[static_cast<std::size_t>(r)] * fj[r];
                }
                Eigen::Map<const Eigen::MatrixXd> Fa_mat(ws.M1.data(), m, k);
                if (k < 128) {
                    out_mat.selfadjointView<Eigen::Lower>().rankUpdate(Fa_mat.transpose(), -1.0);
                } else {
                    FHL_OMP_FOR(num_threads(nth_gemm) schedule(static) if (nth_gemm > 1))
                    for (int pan = 0; pan < n_panels; ++pan) {
                        const int j0 = pan * B_COL;
                        const int len = std::min(B_COL, k - j0);
                        out_mat.block(j0, j0, len, len).selfadjointView<Eigen::Lower>().rankUpdate(
                            Fa_mat.middleCols(j0, len).transpose(), -1.0);
                        const int rem = k - (j0 + len);
                        if (rem > 0) {
                            out_mat.block(j0 + len, j0, rem, len).noalias() -=
                                Fa_mat.middleCols(j0 + len, rem).transpose() * Fa_mat.middleCols(j0, len);
                        }
                    }
                }
            } else {
                for (int j = 0; j < k; ++j) {
                    const double *fj = ws.F.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    double *m1j = ws.M1.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    for (int r = 0; r < m; ++r) m1j[r] = a[r] * fj[r];
                }
                Eigen::Map<const Eigen::MatrixXd> M1_mat(ws.M1.data(), m, k);
                if (k < 128) {
                    for (int pan = 0; pan < n_panels; ++pan) {
                        const int j0 = pan * B_COL;
                        const int len = std::min(B_COL, k - j0);
                        out_mat.block(j0, j0, k - j0, len).noalias() -=
                            F_mat.middleCols(j0, k - j0).transpose() * M1_mat.middleCols(j0, len);
                    }
                } else {
                    FHL_OMP_FOR(num_threads(nth_gemm) schedule(static) if (nth_gemm > 1))
                    for (int pan = 0; pan < n_panels; ++pan) {
                        const int j0 = pan * B_COL;
                        const int len = std::min(B_COL, k - j0);
                        out_mat.block(j0, j0, k - j0, len).noalias() -=
                            F_mat.middleCols(j0, k - j0).transpose() * M1_mat.middleCols(j0, len);
                    }
                }
            }
        } else if (lev == 1) {
            if (ws.M1.size() < mk_len) ws.M1.resize(mk_len);
            if (ws.M2.size() < mk_len) ws.M2.resize(mk_len);
            for (int j = 0; j < k; ++j) {
                const double *fj = ws.F.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                const double *dj = ws.D.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                double *m1j = ws.M1.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                double *m2j = ws.M2.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                for (int r = 0; r < m; ++r) {
                    m1j[r] = a[r] * dj[r] + da[r] * fj[r];
                    m2j[r] = a[r] * fj[r];
                }
            }
            Eigen::Map<const Eigen::MatrixXd> D_mat(ws.D.data(), m, k);
            Eigen::Map<const Eigen::MatrixXd> M1_mat(ws.M1.data(), m, k);
            Eigen::Map<const Eigen::MatrixXd> M2_mat(ws.M2.data(), m, k);
            FHL_OMP_FOR(num_threads(nth_gemm) schedule(static) if (k >= 128 && nth_gemm > 1))
            for (int pan = 0; pan < n_panels; ++pan) {
                const int j0 = pan * B_COL;
                const int len = std::min(B_COL, k - j0);
                out_mat.block(j0, j0, k - j0, len).noalias() -=
                    F_mat.middleCols(j0, k - j0).transpose() * M1_mat.middleCols(j0, len) +
                    D_mat.middleCols(j0, k - j0).transpose() * M2_mat.middleCols(j0, len);
            }
        } else {
            if (ws.M1.size() < mk_len) ws.M1.resize(mk_len);
            if (ws.M2.size() < mk_len) ws.M2.resize(mk_len);
            if (ws.M3.size() < mk_len) ws.M3.resize(mk_len);
            for (int j = 0; j < k; ++j) {
                const double *fj = ws.F.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                const double *dj = ws.D.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                const double *ej = ws.E.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                double *m1j = ws.M1.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                double *m2j = ws.M2.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                double *m3j = ws.M3.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                for (int r = 0; r < m; ++r) {
                    m1j[r] = a[r] * ej[r] + 2.0 * da[r] * dj[r] + dda[r] * fj[r];
                    m2j[r] = a[r] * fj[r];
                    m3j[r] = 2.0 * a[r] * dj[r] + 2.0 * da[r] * fj[r];
                }
            }
            Eigen::Map<const Eigen::MatrixXd> D_mat(ws.D.data(), m, k);
            Eigen::Map<const Eigen::MatrixXd> E_mat(ws.E.data(), m, k);
            Eigen::Map<const Eigen::MatrixXd> M1_mat(ws.M1.data(), m, k);
            Eigen::Map<const Eigen::MatrixXd> M2_mat(ws.M2.data(), m, k);
            Eigen::Map<const Eigen::MatrixXd> M3_mat(ws.M3.data(), m, k);
            FHL_OMP_FOR(num_threads(nth_gemm) schedule(static) if (k >= 128 && nth_gemm > 1))
            for (int pan = 0; pan < n_panels; ++pan) {
                const int j0 = pan * B_COL;
                const int len = std::min(B_COL, k - j0);
                out_mat.block(j0, j0, k - j0, len).noalias() -=
                    F_mat.middleCols(j0, k - j0).transpose() * M1_mat.middleCols(j0, len) +
                    E_mat.middleCols(j0, k - j0).transpose() * M2_mat.middleCols(j0, len) +
                    D_mat.middleCols(j0, k - j0).transpose() * M3_mat.middleCols(j0, len);
            }
        }
    }

    Eigen::Map<Eigen::MatrixXd> out_sym(result, k, k);
    out_sym.triangularView<Eigen::StrictlyUpper>() = out_sym.triangularView<Eigen::StrictlyLower>().transpose();
}

} // namespace

namespace fhl {

void unpack_risk(SEXP s_Mi, RiskSetView &out) {
    out = RiskSetView{};
    if (TYPEOF(s_Mi) != VECSXP) {
        throw std::invalid_argument("Risk-set descriptor Mi must be a list from fhl_build_risk_set()");
    }
    SEXP s_nr = get_list_elt(s_Mi, "nr");
    SEXP s_nc = get_list_elt(s_Mi, "nc");
    SEXP s_nested = get_list_elt(s_Mi, "nested");
    SEXP s_obs = get_list_elt(s_Mi, "obs");
    SEXP s_lo = get_list_elt(s_Mi, "lo");
    SEXP s_hi = get_list_elt(s_Mi, "hi");
    SEXP s_ord = get_list_elt(s_Mi, "ord");
    SEXP s_inv = get_list_elt(s_Mi, "inv");

    out.n = (!Rf_isNull(s_nr)) ? Rf_asInteger(s_nr) : Rf_length(s_hi);
    out.m = (!Rf_isNull(s_nc)) ? Rf_asInteger(s_nc) : Rf_length(s_ord);
    out.nested = (!Rf_isNull(s_nested) && Rf_asLogical(s_nested) == 1);
    out.lo = (!Rf_isNull(s_lo) && TYPEOF(s_lo) == INTSXP) ? INTEGER(s_lo) : nullptr;
    out.hi = (!Rf_isNull(s_hi) && TYPEOF(s_hi) == INTSXP) ? INTEGER(s_hi) : nullptr;
    out.ord = (!Rf_isNull(s_ord) && TYPEOF(s_ord) == INTSXP) ? INTEGER(s_ord) : nullptr;
    out.inv = (!Rf_isNull(s_inv) && TYPEOF(s_inv) == INTSXP) ? INTEGER(s_inv) : nullptr;
    out.obs = (!Rf_isNull(s_obs) && TYPEOF(s_obs) == INTSXP) ? INTEGER(s_obs) : nullptr;

    if (out.n <= 0 || out.m <= 0 ||
        out.lo == nullptr || Rf_length(s_lo) != out.n ||
        out.hi == nullptr || Rf_length(s_hi) != out.n ||
        out.ord == nullptr || Rf_length(s_ord) != out.m ||
        out.inv == nullptr || Rf_length(s_inv) != out.m ||
        (out.nested && (out.obs == nullptr || Rf_length(s_obs) != out.n))) {
        throw std::invalid_argument("Invalid risk-set descriptor Mi");
    }
    for (int i = 0; i < out.n; ++i) {
        if (out.lo[i] == NA_INTEGER || out.hi[i] == NA_INTEGER ||
            out.lo[i] < 0 || out.lo[i] > out.hi[i] || out.hi[i] > out.m) {
            throw std::invalid_argument("Invalid lo/hi risk-set bounds at observation " + std::to_string(i + 1));
        }
        if (out.nested && (out.obs[i] == NA_INTEGER || out.obs[i] < 1 || out.obs[i] > out.n)) {
            throw std::invalid_argument("Invalid nested obs index at observation " + std::to_string(i + 1));
        }
    }
    for (int r = 0; r < out.m; ++r) {
        if (out.ord[r] == NA_INTEGER || out.ord[r] < 1 || out.ord[r] > out.m ||
            out.inv[r] == NA_INTEGER || out.inv[r] < 1 || out.inv[r] > out.m) {
            throw std::invalid_argument("Invalid ord/inv index at event " + std::to_string(r + 1));
        }
    }
}

void risk_forward(const RiskSetView &risk, const double *b, double *out, RiskWorkspace &ws) {
    const int n = risk.n;
    const int m = risk.m;
    if (n < 0 || m < 0) {
        throw std::invalid_argument("Invalid dimensions in risk_forward");
    }
    ws.ensure(m, n);
    ws.cs[0] = DoubleDouble{};
    for (int r = 0; r < m; ++r) {
        ws.cs[static_cast<std::size_t>(r) + 1] = ws.cs[static_cast<std::size_t>(r)];
        ws.cs[static_cast<std::size_t>(r) + 1].add(b[risk.ord[r] - 1]);
    }
    for (int i = 0; i < n; ++i) {
        DoubleDouble d = ws.cs[static_cast<std::size_t>(risk.hi[i])];
        d.sub(ws.cs[static_cast<std::size_t>(risk.lo[i])]);
        out[i] = d.to_double();
    }
}

void risk_backward(const RiskSetView &risk, const double *b, double *out, RiskWorkspace &ws) {
    const int n = risk.n;
    const int m = risk.m;
    if (n < 0 || m < 0) {
        throw std::invalid_argument("Invalid dimensions in risk_backward");
    }
    ws.ensure(m, n);
    ws.zero_backward(m);
    for (int i = 0; i < n; ++i) {
        const double bi = b[i];
        ws.ends[static_cast<std::size_t>(risk.hi[i])].add(bi);
        ws.starts[static_cast<std::size_t>(risk.lo[i])].add(bi);
    }
    DoubleDouble se{}, ss{};
    for (int r = m; r >= 1; --r) {
        se.add(ws.ends[static_cast<std::size_t>(r)]);
        ss.add(ws.starts[static_cast<std::size_t>(r)]);
        DoubleDouble d = se;
        d.sub(ss);
        ws.buf[static_cast<std::size_t>(r)] = d.to_double();
    }
    for (int r = 0; r < m; ++r) {
        out[r] = ws.buf[static_cast<std::size_t>(risk.inv[r])];
    }
}

void risk_backward_sparse(
    const RiskSetView &risk,
    int start,
    int end,
    const int *r_idx,
    const double *r_val,
    const double *w_vec,
    double *out,
    RiskWorkspace &ws
) {
    const int m = risk.m;
    if (m < 0) {
        throw std::invalid_argument("Invalid dimensions in risk_backward_sparse");
    }
    ws.ensure(m, 0);
    ws.zero_backward(m);
    for (int t = start; t < end; ++t) {
        const int r = r_idx[t];
        const double wrv = w_vec[r] * r_val[t];
        ws.ends[static_cast<std::size_t>(risk.hi[r])].add(wrv);
        ws.starts[static_cast<std::size_t>(risk.lo[r])].add(wrv);
    }
    DoubleDouble se{}, ss{};
    for (int r = m; r >= 1; --r) {
        se.add(ws.ends[static_cast<std::size_t>(r)]);
        ss.add(ws.starts[static_cast<std::size_t>(r)]);
        DoubleDouble d = se;
        d.sub(ss);
        ws.buf[static_cast<std::size_t>(r)] = d.to_double();
    }
    for (int r = 0; r < m; ++r) {
        out[r] = ws.buf[static_cast<std::size_t>(risk.inv[r])];
    }
}

void XZDesign::init_from_sexp(SEXP s_x, SEXP s_z_input, int n_expected) {
    n = n_expected;
    p = 0;
    Q = 0;
    X_ext = nullptr;
    X_own.resize(0, 0);

    if (!Rf_isNull(s_x)) {
        if (!Rf_isMatrix(s_x)) fhl::throw_error("X must be a numeric matrix");
        const int nx = Rf_nrows(s_x);
        p = Rf_ncols(s_x);
        if (n < 0) n = nx;
        if (nx != n) fhl::throw_error("X row count (%d) does not match n (%d)", nx, n);
        if (p > 0) {
            if (TYPEOF(s_x) == REALSXP) {
                X_ext = REAL(s_x);
            } else {
                X_own.resize(n, p);
                const R_xlen_t len = static_cast<R_xlen_t>(n) * static_cast<R_xlen_t>(p);
                if (TYPEOF(s_x) == INTSXP || TYPEOF(s_x) == LGLSXP) {
                    const int *ip = INTEGER(s_x);
                    double *dst = X_own.data();
                    for (R_xlen_t i = 0; i < len; ++i) {
                        dst[i] = (ip[i] == NA_INTEGER) ? NA_REAL : static_cast<double>(ip[i]);
                    }
                } else if (len > 0) {
                    fhl::ProtectGuard pg;
                    SEXP s_r = pg.protect(Rf_coerceVector(s_x, REALSXP));
                    std::memcpy(X_own.data(), REAL(s_r), static_cast<std::size_t>(len) * sizeof(double));
                }
                X_ext = X_own.data();
            }
        }
    }
    if (n < 0) fhl::throw_error("Unable to determine row count n in XZDesign::init_from_sexp");

    const bool is_list = (TYPEOF(s_z_input) == VECSXP && !Rf_isS4(s_z_input));
    const int nrand = is_list ? Rf_length(s_z_input) : 1;
    if (nrand <= 0) fhl::throw_error("Z must contain at least one random-effect block");

    std::vector<int> kinds(static_cast<std::size_t>(nrand), 0);
    std::vector<double> z_scratch;
    q_blocks.assign(static_cast<std::size_t>(nrand), 0);
    qcum.assign(static_cast<std::size_t>(nrand) + 1, 0);

    std::size_t total_nnz_sz = 0;
    for (int i = 0; i < nrand; ++i) {
        SEXP s_zi = is_list ? VECTOR_ELT(s_z_input, i) : s_z_input;
        int qi = 0, kind = 0;
        std::size_t nnz_i = 0;
        inspect_z_item_sexp(s_zi, n, &qi, &nnz_i, &kind, z_scratch);
        kinds[static_cast<std::size_t>(i)] = kind;
        q_blocks[static_cast<std::size_t>(i)] = qi;
        if (static_cast<std::size_t>(qcum[static_cast<std::size_t>(i)]) + static_cast<std::size_t>(qi) >
            static_cast<std::size_t>(INT_MAX)) {
            fhl::throw_error("Total random-effect columns Q overflows int");
        }
        qcum[static_cast<std::size_t>(i) + 1] = qcum[static_cast<std::size_t>(i)] + qi;
        if (total_nnz_sz + nnz_i > static_cast<std::size_t>(INT_MAX)) {
            fhl::throw_error("Total sparse Z nonzeros overflows int");
        }
        total_nnz_sz += nnz_i;
    }

    Q = qcum[static_cast<std::size_t>(nrand)];
    if (p > INT_MAX - Q) {
        fhl::throw_error("Total design columns p + Q overflows int");
    }
    const int nnz = static_cast<int>(total_nnz_sz);

    Z_csc.resize(n, Q);
    Z_csc.resizeNonZeros(nnz);
    int *outer = Z_csc.outerIndexPtr();
    int *inner = Z_csc.innerIndexPtr();
    double *vals = Z_csc.valuePtr();

    int pos = 0;
    outer[0] = 0;
    for (int i = 0; i < nrand; ++i) {
        SEXP s_zi = is_list ? VECTOR_ELT(s_z_input, i) : s_z_input;
        const int qi = q_blocks[static_cast<std::size_t>(i)];
        const int col_off = qcum[static_cast<std::size_t>(i)];
        if (kinds[static_cast<std::size_t>(i)] == 1) {
            const int *pp = INTEGER(R_do_slot(s_zi, Rf_install("p")));
            const int *ip = INTEGER(R_do_slot(s_zi, Rf_install("i")));
            const double *xp = REAL(R_do_slot(s_zi, Rf_install("x")));
            for (int c = 0; c < qi; ++c) {
                const int start = pp[c], end = pp[c + 1];
                for (int t = start; t < end; ++t) {
                    inner[pos] = ip[t];
                    vals[pos] = xp[t];
                    ++pos;
                }
                outer[col_off + c + 1] = pos;
            }
        } else if (kinds[static_cast<std::size_t>(i)] == 2) {
            const int *gp = INTEGER(Rf_getAttrib(s_zi, Rf_install("fhl_group")));
            std::vector<int> ccount(static_cast<std::size_t>(std::max(1, qi)), 0);
            for (int r = 0; r < n; ++r) ++ccount[static_cast<std::size_t>(gp[r] - 1)];
            std::vector<int> cwrite(static_cast<std::size_t>(std::max(1, qi)), 0);
            int cur = pos;
            for (int c = 0; c < qi; ++c) {
                cwrite[static_cast<std::size_t>(c)] = cur;
                cur += ccount[static_cast<std::size_t>(c)];
                outer[col_off + c + 1] = cur;
            }
            for (int r = 0; r < n; ++r) {
                const int c = gp[r] - 1;
                const int wpos = cwrite[static_cast<std::size_t>(c)]++;
                inner[wpos] = r;
                vals[wpos] = 1.0;
            }
            pos = cur;
        } else {
            const double *zp = real_ptr_or_coerce(s_zi, z_scratch);
            for (int c = 0; c < qi; ++c) {
                const double *z_col = zp + static_cast<std::size_t>(c) * static_cast<std::size_t>(n);
                for (int r = 0; r < n; ++r) {
                    const double v = z_col[r];
                    if (v != 0.0) {
                        inner[pos] = r;
                        vals[pos] = v;
                        ++pos;
                    }
                }
                outer[col_off + c + 1] = pos;
            }
        }
    }
    Z_csr = Z_csc;
}

void XZDesign::init_identity(const double *X, int n_in, int p_in) {
    n = n_in;
    p = p_in;
    Q = n_in;
    X_ext = (p_in > 0) ? X : nullptr;
    X_own.resize(0, 0);
    q_blocks = {n_in};
    qcum = {0, n_in};

    Z_csc.resize(n, n);
    Z_csc.setIdentity();
    Z_csr.resize(n, n);
    Z_csr.setIdentity();
}

XZDesignView XZDesign::view() const noexcept {
    XZDesignView v{};
    v.n = n;
    v.p = p;
    v.Q = Q;
    v.k_tot = p + Q;
    v.nnz = static_cast<int>(Z_csc.nonZeros());
    v.X = X_ext;
    v.row_ptr = Z_csr.outerIndexPtr();
    v.col_idx = Z_csr.innerIndexPtr();
    v.row_val = Z_csr.valuePtr();
    v.col_ptr = Z_csc.outerIndexPtr();
    v.row_idx = Z_csc.innerIndexPtr();
    v.col_val = Z_csc.valuePtr();
    return v;
}

void z_mv(const XZDesignView &xz, const double *v, double *out) {
    const int n = xz.n;
    const int Q = xz.Q;
    std::fill_n(out, n, 0.0);
    for (int c = 0; c < Q; ++c) {
        const double vc = v[c];
        if (vc == 0.0) continue;
        const int start = xz.col_ptr[c];
        const int end = xz.col_ptr[c + 1];
        for (int t = start; t < end; ++t) {
            out[xz.row_idx[t]] += xz.col_val[t] * vc;
        }
    }
}

void z_tmv(const XZDesignView &xz, const double *r, double *out) {
    const int Q = xz.Q;
    for (int c = 0; c < Q; ++c) {
        double s = 0.0;
        const int start = xz.col_ptr[c];
        const int end = xz.col_ptr[c + 1];
        for (int t = start; t < end; ++t) {
            s += xz.col_val[t] * r[xz.row_idx[t]];
        }
        out[c] = s;
    }
}

void z_diag_quad(const XZDesignView &xz, const double *w, double *out) {
    const int n = xz.n;
    const int Q = xz.Q;
    const std::size_t qq_len = checked_mul_size(static_cast<std::size_t>(Q), static_cast<std::size_t>(Q), "z_diag_quad");
    std::fill_n(out, qq_len, 0.0);
    for (int r = 0; r < n; ++r) {
        const double wr = w[r];
        if (wr == 0.0) continue;
        const int start = xz.row_ptr[r];
        const int end = xz.row_ptr[r + 1];
        for (int jj = start; jj < end; ++jj) {
            const int c = xz.col_idx[jj];
            const double w_zc = wr * xz.row_val[jj];
            for (int ii = start; ii <= jj; ++ii) {
                const int a = xz.col_idx[ii];
                out[static_cast<std::size_t>(a) + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q)] += w_zc * xz.row_val[ii];
            }
        }
    }
    for (int c = 0; c < Q; ++c) {
        for (int r = c + 1; r < Q; ++r) {
            out[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q)] =
                out[static_cast<std::size_t>(c) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)];
        }
    }
}

void gram0(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    double *out, GramWorkspace &ws
) {
    const int n = xz.n;
    if (n < 0) throw std::invalid_argument("Invalid dimensions in gram0");
    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ws.h[static_cast<std::size_t>(i)] = w[i] * b[i];
    if (risk.nested && risk.obs && risk.hi && risk.ord) {
        nested_gram_core(xz, include_x, risk, ws.h.data(), w, nullptr, nullptr, a, nullptr, nullptr, 0, out, ws);
    } else {
        general_gram_core(xz, include_x, risk, ws.h.data(), w, nullptr, nullptr, a, nullptr, nullptr, 0, out, ws);
    }
}

void gram0_zz_accum(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    double scale,
    double *out, GramWorkspace &ws
) {
    const int n = xz.n;
    const int Q = xz.Q;
    const int m = risk.m;
    if (n < 0 || Q < 0 || m < 0) throw std::invalid_argument("Invalid dimensions in gram0_zz_accum");
    if (Q <= 0 || scale == 0.0) return;

    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ws.h[static_cast<std::size_t>(i)] = scale * w[i] * b[i];

    if (risk.nested && risk.obs && risk.hi && risk.ord) {
        const std::size_t mp1 = static_cast<std::size_t>(m) + 1;
        if (ws.ca.size() < mp1) ws.ca.resize(mp1);
        ws.ca[0] = DoubleDouble{};
        DoubleDouble sa{};
        for (int r = 0; r < m; ++r) {
            sa.add(a[risk.ord[r] - 1]);
            ws.ca[static_cast<std::size_t>(r) + 1] = sa;
        }

        if (ws.nz_idx.size() < static_cast<std::size_t>(Q)) ws.nz_idx.resize(static_cast<std::size_t>(Q));
        if (ws.nz_val.size() < static_cast<std::size_t>(Q)) ws.nz_val.resize(static_cast<std::size_t>(Q));
        int *nz_idx0 = ws.nz_idx.data();
        double *nz_val0 = ws.nz_val.data();
        for (int ii = 0; ii < n; ++ii) {
            const int r = risk.obs[ii] - 1;
            const double W = w[r];
            const double c = ws.ca[static_cast<std::size_t>(risk.hi[r])].to_double();
            const double h_sub = ws.h[static_cast<std::size_t>(r)] - scale * (c * W * W);
            if (h_sub == 0.0) continue;
            int count = 0;
            const int rstart = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
            const int rend = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
            for (int t = rstart; t < rend; ++t) {
                const double zv = xz.row_val[t];
                if (zv != 0.0) {
                    nz_idx0[count] = xz.col_idx[t];
                    nz_val0[count] = zv;
                    ++count;
                }
            }
            for (int jj = 0; jj < count; ++jj) {
                const int j = nz_idx0[jj];
                const double h_zj = h_sub * nz_val0[jj];
                for (int ii_z = 0; ii_z <= jj; ++ii_z) {
                    const int i = nz_idx0[ii_z];
                    if (i >= j) {
                        out[static_cast<std::size_t>(i) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(j)] += h_zj * nz_val0[ii_z];
                    } else {
                        out[static_cast<std::size_t>(j) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(i)] += h_zj * nz_val0[ii_z];
                    }
                }
            }
        }

        constexpr int B_STRIP = 64;
        const int n_strips = (Q + B_STRIP - 1) / B_STRIP;
        const int nth = (Q >= 128) ? std::min(n_strips, fhl_omp_threads()) : 1;
        if (ws.strip_pool.size() < static_cast<std::size_t>(nth)) ws.strip_pool.resize(static_cast<std::size_t>(nth));
        const std::size_t buf_need = checked_mul_size(static_cast<std::size_t>(B_STRIP), static_cast<std::size_t>(Q), "gram0_zz_accum");
        for (int tid = 0; tid < nth; ++tid) {
            auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
            if (sb.S_loc.size() < static_cast<std::size_t>(Q)) sb.S_loc.resize(static_cast<std::size_t>(Q));
            if (sb.D_loc.size() < buf_need) sb.D_loc.resize(buf_need);
        }

        const DoubleDouble *ca_ptr = ws.ca.data();
        FHL_OMP_PARALLEL(num_threads(nth) if (nth > 1))
        {
            const int tid = omp_get_thread_num();
            auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
            double *S_loc = sb.S_loc.data();
            double *buf = sb.D_loc.data();

            FHL_OMP_FOR_IN(schedule(static))
            for (int pan = 0; pan < n_strips; ++pan) {
                const int t_lo = pan * B_STRIP;
                const int t_hi = std::min(t_lo + B_STRIP, Q);
                const int len = t_hi - t_lo;
                std::fill_n(S_loc, static_cast<std::size_t>(Q), 0.0);
                std::fill_n(buf, static_cast<std::size_t>(len) * static_cast<std::size_t>(Q), 0.0);

                for (int ii = 0; ii < n; ++ii) {
                    const int r = risk.obs[ii] - 1;
                    const double W = w[r];
                    const double cw = ca_ptr[risk.hi[r]].to_double() * W;
                    const int rstart = xz.row_ptr[r];
                    const int rend = xz.row_ptr[r + 1];
                    if (cw != 0.0) {
                        for (int t = rstart; t < rend; ++t) {
                            const double zv = xz.row_val[t];
                            if (zv == 0.0) continue;
                            const int jz = xz.col_idx[t];
                            const double sc = cw * zv;
                            if (jz >= t_lo) {
                                const int i_end = std::min(len, jz - t_lo + 1);
                                double *bcol = buf + static_cast<std::size_t>(len) * static_cast<std::size_t>(jz);
                                for (int u = 0; u < i_end; ++u) bcol[u] += sc * S_loc[t_lo + u];
                            }
                            if (jz >= t_lo && jz < t_hi) {
                                const int u = jz - t_lo;
                                for (int j = jz; j < Q; ++j) {
                                    buf[static_cast<std::size_t>(u) + static_cast<std::size_t>(len) * static_cast<std::size_t>(j)] += sc * S_loc[j];
                                }
                            }
                        }
                    }
                    for (int t = rstart; t < rend; ++t) {
                        const double zv = xz.row_val[t];
                        if (zv != 0.0) S_loc[xz.col_idx[t]] += W * zv;
                    }
                }
                for (int i = t_lo; i < t_hi; ++i) {
                    const int u = i - t_lo;
                    double *out_col = out + static_cast<std::size_t>(Q) * static_cast<std::size_t>(i);
                    for (int j = i; j < Q; ++j) {
                        out_col[j] -= scale * buf[static_cast<std::size_t>(u) + static_cast<std::size_t>(len) * static_cast<std::size_t>(j)];
                    }
                }
            }
        }
    } else {
        accum_diag_lower(xz, false, ws.h.data(), Q, out, ws);
        if (m > 0) {
            const std::size_t mq_len = checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(Q), "gram0_zz_accum");
            const int nth = (Q >= 32) ? fhl_omp_threads() : 1;
            if (ws.F.size() < mq_len) ws.F.resize(mq_len);
            if (ws.M1.size() < mq_len) ws.M1.resize(mq_len);
            build_backward_matrix(xz, 0, risk, w, ws.F.data(), ws, nth);

            bool all_nonneg = true;
            for (int r = 0; r < m; ++r) {
                if (scale * a[r] < 0.0) { all_nonneg = false; break; }
            }
            Eigen::Map<Eigen::MatrixXd> out_mat(out, Q, Q);
            Eigen::Map<const Eigen::MatrixXd> F_mat(ws.F.data(), m, Q);
            constexpr int B_COL = 64;
            const int nth_gemm = (Q >= 128 && m >= 16) ? fhl_omp_threads() : 1;
            (void)nth_gemm;
            const int n_panels = (Q + B_COL - 1) / B_COL;

            if (all_nonneg) {
                if (ws.a_sqrt.size() < static_cast<std::size_t>(m)) ws.a_sqrt.resize(static_cast<std::size_t>(m));
                for (int r = 0; r < m; ++r) ws.a_sqrt[static_cast<std::size_t>(r)] = std::sqrt(scale * a[r]);
                for (int j = 0; j < Q; ++j) {
                    const double *fj = ws.F.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    double *m1j = ws.M1.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    for (int r = 0; r < m; ++r) m1j[r] = ws.a_sqrt[static_cast<std::size_t>(r)] * fj[r];
                }
                Eigen::Map<const Eigen::MatrixXd> Fa_mat(ws.M1.data(), m, Q);
                if (Q < 128) {
                    out_mat.selfadjointView<Eigen::Lower>().rankUpdate(Fa_mat.transpose(), -1.0);
                } else {
                    FHL_OMP_FOR(num_threads(nth_gemm) schedule(static) if (nth_gemm > 1))
                    for (int pan = 0; pan < n_panels; ++pan) {
                        const int j0 = pan * B_COL;
                        const int len = std::min(B_COL, Q - j0);
                        out_mat.block(j0, j0, len, len).selfadjointView<Eigen::Lower>().rankUpdate(
                            Fa_mat.middleCols(j0, len).transpose(), -1.0);
                        const int rem = Q - (j0 + len);
                        if (rem > 0) {
                            out_mat.block(j0 + len, j0, rem, len).noalias() -=
                                Fa_mat.middleCols(j0 + len, rem).transpose() * Fa_mat.middleCols(j0, len);
                        }
                    }
                }
            } else {
                for (int j = 0; j < Q; ++j) {
                    const double *fj = ws.F.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    double *m1j = ws.M1.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
                    for (int r = 0; r < m; ++r) m1j[r] = (scale * a[r]) * fj[r];
                }
                Eigen::Map<const Eigen::MatrixXd> M1_mat(ws.M1.data(), m, Q);
                FHL_OMP_FOR(num_threads(nth_gemm) schedule(static) if (Q >= 128 && nth_gemm > 1))
                for (int pan = 0; pan < n_panels; ++pan) {
                    const int j0 = pan * B_COL;
                    const int len = std::min(B_COL, Q - j0);
                    out_mat.block(j0, j0, Q - j0, len).noalias() -=
                        F_mat.middleCols(j0, Q - j0).transpose() * M1_mat.middleCols(j0, len);
                }
            }
        }
    }

    Eigen::Map<Eigen::MatrixXd> out_sym(out, Q, Q);
    out_sym.triangularView<Eigen::StrictlyUpper>() = out_sym.triangularView<Eigen::StrictlyLower>().transpose();
}

void gram1(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    const double *dw, const double *db, const double *da,
    double *out, GramWorkspace &ws
) {
    const int n = xz.n;
    if (n < 0) throw std::invalid_argument("Invalid dimensions in gram1");
    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) ws.h[static_cast<std::size_t>(i)] = dw[i] * b[i] + w[i] * db[i];
    if (risk.nested && risk.obs && risk.hi && risk.ord) {
        nested_gram_core(xz, include_x, risk, ws.h.data(), w, dw, nullptr, a, da, nullptr, 1, out, ws);
    } else {
        general_gram_core(xz, include_x, risk, ws.h.data(), w, dw, nullptr, a, da, nullptr, 1, out, ws);
    }
}

void gram1_trace_batch(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *P_sym,
    const double *w, const double *b, const double *a,
    int K,
    const double * const *dw_list,
    const double * const *db_list,
    const double * const *da_list,
    double *tr_out, GramWorkspace &ws
) {
    if (K <= 0 || !tr_out) return;
    std::fill_n(tr_out, K, 0.0);
    const int n = xz.n;
    const int p = include_x ? xz.p : 0;
    const int Q = xz.Q;
    if (n < 0 || p < 0 || Q < 0 || p > INT_MAX - Q) {
        throw std::invalid_argument("Invalid dimensions in gram1_trace_batch");
    }
    const int d = p + Q;
    const int m = risk.m;
    if (d <= 0) return;

    const double *X = xz.X;

    if (risk.nested && risk.obs && risk.hi && risk.ord) {
        const std::size_t mp1 = static_cast<std::size_t>(m) + 1;
        const std::size_t km_len = checked_mul_size(static_cast<std::size_t>(K), mp1, "gram1_trace_batch");
        const std::size_t kd_len = checked_mul_size(static_cast<std::size_t>(K), static_cast<std::size_t>(d), "gram1_trace_batch");

        if (ws.ca.size() < mp1) ws.ca.resize(mp1);
        if (ws.cd_all.size() < km_len) ws.cd_all.resize(km_len);
        if (ws.S.size() < static_cast<std::size_t>(d)) ws.S.resize(static_cast<std::size_t>(d));
        if (ws.D_all.size() < kd_len) ws.D_all.resize(kd_len);
        if (ws.p_row.size() < static_cast<std::size_t>(d)) ws.p_row.resize(static_cast<std::size_t>(d));
        if (ws.dot_D.size() < static_cast<std::size_t>(K)) ws.dot_D.resize(static_cast<std::size_t>(K));
        if (ws.acc.size() < static_cast<std::size_t>(K)) ws.acc.resize(static_cast<std::size_t>(K));
        if (ws.nz_idx.size() < static_cast<std::size_t>(d)) ws.nz_idx.resize(static_cast<std::size_t>(d));
        if (ws.nz_val.size() < static_cast<std::size_t>(d)) ws.nz_val.resize(static_cast<std::size_t>(d));

        std::fill_n(ws.S.begin(), static_cast<std::size_t>(d), 0.0);
        std::fill_n(ws.D_all.begin(), kd_len, 0.0);
        std::fill_n(ws.acc.begin(), static_cast<std::size_t>(K), DoubleDouble{});

        ws.ca[0] = DoubleDouble{};
        DoubleDouble sa{};
        for (int r = 0; r < m; ++r) {
            sa.add(a[risk.ord[r] - 1]);
            ws.ca[static_cast<std::size_t>(r) + 1] = sa;
        }
        for (int kk = 0; kk < K; ++kk) {
            DoubleDouble *cd_k = ws.cd_all.data() + static_cast<std::size_t>(kk) * mp1;
            const double *da_k = da_list[kk];
            cd_k[0] = DoubleDouble{};
            DoubleDouble sdk{};
            for (int r = 0; r < m; ++r) {
                sdk.add(da_k[risk.ord[r] - 1]);
                cd_k[static_cast<std::size_t>(r) + 1] = sdk;
            }
        }

        double *S = ws.S.data();
        double *D_all = ws.D_all.data();
        double *p_row = ws.p_row.data();
        double *dot_D = ws.dot_D.data();
        int *nz_idx = ws.nz_idx.data();
        double *nz_val = ws.nz_val.data();

        const bool use_px = (include_x && X && p > 0);
        constexpr int kTileN = 128;
        double *u_xz = nullptr;
        double *u_dxz = nullptr;
        if (use_px) {
            const std::size_t pp_len = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(p), "gram1_trace_batch");
            const std::size_t kp1_len = checked_mul_size(static_cast<std::size_t>(1 + K), static_cast<std::size_t>(p), "gram1_trace_batch");
            if (ws.M2.size() < pp_len) ws.M2.resize(pp_len);
            if (ws.M1.size() < kp1_len) ws.M1.resize(kp1_len);
            std::fill_n(ws.M1.begin(), kp1_len, 0.0);
            u_xz = ws.M1.data();
            u_dxz = u_xz + p;

            Eigen::Map<const Eigen::MatrixXd> P_full(P_sym, d, d);
            Eigen::Map<Eigen::MatrixXd> Pxx_map(ws.M2.data(), p, p);
            Pxx_map = P_full.topLeftCorner(p, p);

            if (n > 0) {
                const int b_max = std::min(kTileN, n);
                const std::size_t pb_len = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(b_max), "gram1_trace_batch");
                if (ws.D.size() < pb_len) ws.D.resize(pb_len);
                if (ws.F.size() < pb_len) ws.F.resize(pb_len);
            }
        }
        const int tile_step = use_px ? kTileN : ((n > 0) ? n : 1);

        for (int ii0 = 0; ii0 < n; ii0 += tile_step) {
            const int b_len = std::min(tile_step, n - ii0);
            if (use_px) {
                double *X_tile_mut = ws.D.data();
                for (int bi = 0; bi < b_len; ++bi) {
                    const int r = risk.obs[ii0 + bi] - 1;
                    double *x_col = X_tile_mut + static_cast<std::size_t>(p) * static_cast<std::size_t>(bi);
                    for (int j = 0; j < p; ++j) {
                        x_col[j] = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                    }
                }
                Eigen::Map<const Eigen::MatrixXd> Pxx_map(ws.M2.data(), p, p);
                Eigen::Map<const Eigen::MatrixXd> X_tmap(X_tile_mut, p, b_len);
                Eigen::Map<Eigen::MatrixXd> Pxx_X_tmap(ws.F.data(), p, b_len);
                Pxx_X_tmap.noalias() = Pxx_map * X_tmap;
            }
            const double *X_tile = use_px ? ws.D.data() : nullptr;
            const double *Pxx_X_tile = use_px ? ws.F.data() : nullptr;

            for (int bi = 0; bi < b_len; ++bi) {
                const int ii = ii0 + bi;
                const int r = risk.obs[ii] - 1;
                const int idx = risk.hi[r];
                const double W = w[r];
                const double br = b[r];
                const double c = ws.ca[static_cast<std::size_t>(idx)].to_double();

                const int rstart = xz.row_ptr[r];
                const int rend = xz.row_ptr[r + 1];
                int count_z = 0;
                for (int t = rstart; t < rend; ++t) {
                    const double zv = xz.row_val[t];
                    if (zv != 0.0) { nz_idx[count_z] = p + xz.col_idx[t]; nz_val[count_z] = zv; ++count_z; }
                }
                if (!use_px && count_z == 0) continue;

                double bPb = 0.0;
                double dot_S = 0.0;
                const double *x_r = use_px ? (X_tile + static_cast<std::size_t>(p) * static_cast<std::size_t>(bi)) : nullptr;
                if (use_px) {
                    const double *pxx_xr = Pxx_X_tile + static_cast<std::size_t>(p) * static_cast<std::size_t>(bi);
                    double xPx = 0.0, pxS = 0.0, xu = 0.0;
                    for (int j = 0; j < p; ++j) {
                        const double xj = x_r[j];
                        const double pxj = pxx_xr[j];
                        xPx += xj * pxj;
                        pxS += pxj * S[j];
                        xu += xj * u_xz[j];
                    }
                    bPb = xPx;
                    dot_S = pxS + xu;
                    for (int kk = 0; kk < K; ++kk) {
                        const double *Dk = D_all + static_cast<std::size_t>(kk) * static_cast<std::size_t>(d);
                        const double *ud = u_dxz + static_cast<std::size_t>(kk) * static_cast<std::size_t>(p);
                        double pxD = 0.0, xud = 0.0;
                        for (int j = 0; j < p; ++j) {
                            pxD += pxx_xr[j] * Dk[j];
                            xud += x_r[j] * ud[j];
                        }
                        dot_D[kk] = pxD + xud;
                    }
                    if (count_z == 1) {
                        const int j0 = nz_idx[0];
                        const double bj0 = nz_val[0];
                        const double *p_col = P_sym + static_cast<std::size_t>(d) * static_cast<std::size_t>(j0);
                        double xp_z = 0.0;
                        for (int j = 0; j < p; ++j) xp_z += x_r[j] * p_col[j];
                        bPb += 2.0 * bj0 * xp_z + (bj0 * bj0) * p_col[j0];
                        Eigen::Map<const Eigen::VectorXd> pcol_map(p_col, d);
                        Eigen::Map<const Eigen::VectorXd> S_map(S, d);
                        dot_S += bj0 * pcol_map.dot(S_map);
                        for (int kk = 0; kk < K; ++kk) {
                            Eigen::Map<const Eigen::VectorXd> Dk_map(D_all + static_cast<std::size_t>(kk) * static_cast<std::size_t>(d), d);
                            dot_D[kk] += bj0 * pcol_map.dot(Dk_map);
                        }
                    } else if (count_z > 1) {
                        std::fill_n(p_row, d, 0.0);
                        for (int u = 0; u < count_z; ++u) {
                            const int ju = nz_idx[u];
                            const double bju = nz_val[u];
                            const double *p_col = P_sym + static_cast<std::size_t>(d) * static_cast<std::size_t>(ju);
                            for (int l = 0; l < d; ++l) p_row[l] += bju * p_col[l];
                        }
                        double xz_dot = 0.0, zz_dot = 0.0;
                        for (int j = 0; j < p; ++j) xz_dot += x_r[j] * p_row[j];
                        for (int u = 0; u < count_z; ++u) zz_dot += nz_val[u] * p_row[nz_idx[u]];
                        bPb += 2.0 * xz_dot + zz_dot;
                        Eigen::Map<const Eigen::VectorXd> prow_map(p_row, d);
                        Eigen::Map<const Eigen::VectorXd> S_map(S, d);
                        dot_S += prow_map.dot(S_map);
                        for (int kk = 0; kk < K; ++kk) {
                            Eigen::Map<const Eigen::VectorXd> Dk_map(D_all + static_cast<std::size_t>(kk) * static_cast<std::size_t>(d), d);
                            dot_D[kk] += prow_map.dot(Dk_map);
                        }
                    }
                } else if (count_z == 1) {
                    const int j0 = nz_idx[0];
                    const double bj0 = nz_val[0];
                    const double *p_col = P_sym + static_cast<std::size_t>(d) * static_cast<std::size_t>(j0);
                    bPb = (bj0 * bj0) * p_col[j0];
                    if (K == 1) {
                        double ds0 = 0.0, ds1 = 0.0, ds2 = 0.0, ds3 = 0.0;
                        double dd0 = 0.0, dd1 = 0.0, dd2 = 0.0, dd3 = 0.0;
                        const double *D0 = D_all;
                        int l = 0;
                        for (; l + 4 <= d; l += 4) {
                            const double p0 = p_col[l], p1 = p_col[l + 1], p2 = p_col[l + 2], p3 = p_col[l + 3];
                            ds0 += p0 * S[l];     ds1 += p1 * S[l + 1];     ds2 += p2 * S[l + 2];     ds3 += p3 * S[l + 3];
                            dd0 += p0 * D0[l];    dd1 += p1 * D0[l + 1];    dd2 += p2 * D0[l + 2];    dd3 += p3 * D0[l + 3];
                        }
                        double ds = (ds0 + ds1) + (ds2 + ds3);
                        double dd = (dd0 + dd1) + (dd2 + dd3);
                        for (; l < d; ++l) {
                            const double pl = p_col[l];
                            ds += pl * S[l];
                            dd += pl * D0[l];
                        }
                        dot_S = bj0 * ds;
                        dot_D[0] = bj0 * dd;
                    } else {
                        Eigen::Map<const Eigen::VectorXd> pcol_map(p_col, d);
                        Eigen::Map<const Eigen::VectorXd> S_map(S, d);
                        dot_S = bj0 * pcol_map.dot(S_map);
                        for (int kk = 0; kk < K; ++kk) {
                            Eigen::Map<const Eigen::VectorXd> Dk_map(D_all + static_cast<std::size_t>(kk) * static_cast<std::size_t>(d), d);
                            dot_D[kk] = bj0 * pcol_map.dot(Dk_map);
                        }
                    }
                } else {
                    std::fill_n(p_row, d, 0.0);
                    for (int u = 0; u < count_z; ++u) {
                        const int ju = nz_idx[u];
                        const double bju = nz_val[u];
                        const double *p_col = P_sym + static_cast<std::size_t>(d) * static_cast<std::size_t>(ju);
                        for (int l = 0; l < d; ++l) p_row[l] += bju * p_col[l];
                    }
                    for (int u = 0; u < count_z; ++u) {
                        bPb += nz_val[u] * p_row[nz_idx[u]];
                    }
                    Eigen::Map<const Eigen::VectorXd> prow_map(p_row, d);
                    Eigen::Map<const Eigen::VectorXd> S_map(S, d);
                    dot_S = prow_map.dot(S_map);
                    for (int kk = 0; kk < K; ++kk) {
                        Eigen::Map<const Eigen::VectorXd> Dk_map(D_all + static_cast<std::size_t>(kk) * static_cast<std::size_t>(d), d);
                        dot_D[kk] = prow_map.dot(Dk_map);
                    }
                }

                for (int kk = 0; kk < K; ++kk) {
                    const double V = dw_list[kk][r];
                    const double dk = ws.cd_all[static_cast<std::size_t>(kk) * mp1 + static_cast<std::size_t>(idx)].to_double();
                    const double hk = V * br + W * db_list[kk][r];
                    const double diagcoef = 2.0 * c * W * V + dk * W * W;
                    const double term = (hk - diagcoef) * bPb -
                        2.0 * ((c * V + dk * W) * dot_S + (c * W) * dot_D[kk]);
                    ws.acc[static_cast<std::size_t>(kk)].add(term);
                }

                if (use_px) {
                    for (int j = 0; j < p; ++j) {
                        const double xv = x_r[j];
                        if (xv != 0.0) {
                            S[j] += W * xv;
                            for (int kk = 0; kk < K; ++kk) {
                                D_all[static_cast<std::size_t>(kk) * static_cast<std::size_t>(d) + static_cast<std::size_t>(j)] += dw_list[kk][r] * xv;
                            }
                        }
                    }
                    for (int u = 0; u < count_z; ++u) {
                        const int ju = nz_idx[u];
                        const double bju = nz_val[u];
                        const double w_bju = W * bju;
                        S[ju] += w_bju;
                        const double *pxz_col = P_sym + static_cast<std::size_t>(d) * static_cast<std::size_t>(ju);
                        for (int j = 0; j < p; ++j) u_xz[j] += w_bju * pxz_col[j];
                        for (int kk = 0; kk < K; ++kk) {
                            const double dw_bju = dw_list[kk][r] * bju;
                            D_all[static_cast<std::size_t>(kk) * static_cast<std::size_t>(d) + static_cast<std::size_t>(ju)] += dw_bju;
                            double *ud = u_dxz + static_cast<std::size_t>(kk) * static_cast<std::size_t>(p);
                            for (int j = 0; j < p; ++j) ud[j] += dw_bju * pxz_col[j];
                        }
                    }
                } else {
                    for (int u = 0; u < count_z; ++u) {
                        const int ju = nz_idx[u];
                        const double bju = nz_val[u];
                        S[ju] += W * bju;
                        for (int kk = 0; kk < K; ++kk) {
                            D_all[static_cast<std::size_t>(kk) * static_cast<std::size_t>(d) + static_cast<std::size_t>(ju)] += dw_list[kk][r] * bju;
                        }
                    }
                }
            }
        }

        for (int kk = 0; kk < K; ++kk) {
            tr_out[kk] = ws.acc[static_cast<std::size_t>(kk)].to_double();
        }
        return;
    }

    // LTRC (nested == 0): Zero dense d x d Gtmp allocation via cyclic trace FP = F * P_sym.
    const std::size_t md_len = checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(d), "gram1_trace_batch");
    if (ws.bPb.size() < static_cast<std::size_t>(n)) ws.bPb.resize(static_cast<std::size_t>(n));
    if (ws.nz_idx.size() < static_cast<std::size_t>(d)) ws.nz_idx.resize(static_cast<std::size_t>(d));
    if (ws.nz_val.size() < static_cast<std::size_t>(d)) ws.nz_val.resize(static_cast<std::size_t>(d));
    int *nz_idx = ws.nz_idx.data();
    double *nz_val = ws.nz_val.data();

    for (int r = 0; r < n; ++r) {
        int count = 0;
        if (include_x && X) {
            for (int j = 0; j < p; ++j) {
                const double xv = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                if (xv != 0.0) { nz_idx[count] = j; nz_val[count] = xv; ++count; }
            }
        }
        const int rstart = (xz.Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
        const int rend = (xz.Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
        for (int t = rstart; t < rend; ++t) {
            const double zv = xz.row_val[t];
            if (zv != 0.0) { nz_idx[count] = p + xz.col_idx[t]; nz_val[count] = zv; ++count; }
        }
        DoubleDouble quad{};
        for (int u = 0; u < count; ++u) {
            const int ju = nz_idx[u];
            const double bju = nz_val[u];
            const double *p_col = P_sym + static_cast<std::size_t>(d) * static_cast<std::size_t>(ju);
            for (int v = 0; v < count; ++v) {
                quad.add(bju * nz_val[v] * p_col[nz_idx[v]]);
            }
        }
        ws.bPb[static_cast<std::size_t>(r)] = quad.to_double();
    }

    if (m <= 0) {
        for (int kk = 0; kk < K; ++kk) {
            const double *dwk = dw_list[kk];
            const double *dbk = db_list[kk];
            DoubleDouble t1{};
            for (int i = 0; i < n; ++i) {
                t1.add((dwk[i] * b[i] + w[i] * dbk[i]) * ws.bPb[static_cast<std::size_t>(i)]);
            }
            tr_out[kk] = t1.to_double();
        }
        return;
    }

    if (ws.F.size() < md_len) ws.F.resize(md_len);
    if (ws.FP.size() < md_len) ws.FP.resize(md_len);
    if (ws.fP_row.size() < static_cast<std::size_t>(m)) ws.fP_row.resize(static_cast<std::size_t>(m));

    const int nth_cols = (d >= 32) ? fhl_omp_threads() : 1;
    build_backward_matrix(xz, p, risk, w, ws.F.data(), ws, nth_cols);

    Eigen::Map<const Eigen::MatrixXd> F_mat(ws.F.data(), m, d);
    Eigen::Map<const Eigen::MatrixXd> P_mat(P_sym, d, d);
    Eigen::Map<Eigen::MatrixXd> FP_mat(ws.FP.data(), m, d);
    FP_mat.noalias() = F_mat * P_mat.selfadjointView<Eigen::Upper>();

    for (int r = 0; r < m; ++r) {
        DoubleDouble s{};
        for (int j = 0; j < d; ++j) {
            s.add(F_mat(r, j) * FP_mat(r, j));
        }
        ws.fP_row[static_cast<std::size_t>(r)] = s.to_double();
    }

    const int nth_k = (K >= 4 && risk.n == n && risk.m == m && risk.n >= 0 && risk.m >= 0) ? std::min(K, fhl_omp_threads()) : 1;
    if (nth_k > 1) {
        const std::size_t kmd_len = checked_mul_size(static_cast<std::size_t>(nth_k), md_len, "gram1_trace_batch");
        if (ws.D.size() < kmd_len) ws.D.resize(kmd_len);
        if (ws.risk_pool.size() < static_cast<std::size_t>(nth_k)) ws.risk_pool.resize(static_cast<std::size_t>(nth_k));
        if (ws.strip_pool.size() < static_cast<std::size_t>(nth_k)) ws.strip_pool.resize(static_cast<std::size_t>(nth_k));
        for (int tid = 0; tid < nth_k; ++tid) {
            ws.risk_pool[static_cast<std::size_t>(tid)].ensure(m, n);
            if (ws.strip_pool[static_cast<std::size_t>(tid)].S_loc.size() < static_cast<std::size_t>(std::max(1, n))) {
                ws.strip_pool[static_cast<std::size_t>(tid)].S_loc.resize(static_cast<std::size_t>(std::max(1, n)));
            }
        }

        FHL_OMP_PARALLEL(num_threads(nth_k))
        {
            const int tid = omp_get_thread_num();
            RiskWorkspace &rws = ws.risk_pool[static_cast<std::size_t>(tid)];
            double *col_buf = ws.strip_pool[static_cast<std::size_t>(tid)].S_loc.data();
            double *Dk_ptr = ws.D.data() + static_cast<std::size_t>(tid) * md_len;

            FHL_OMP_FOR_IN(schedule(static))
            for (int kk = 0; kk < K; ++kk) {
                const double *dwk = dw_list[kk];
                const double *dbk = db_list[kk];
                const double *dak = da_list[kk];

                for (int c = 0; c < d; ++c) {
                    double *dst = Dk_ptr + static_cast<std::size_t>(c) * static_cast<std::size_t>(m);
                    if (c < p) {
                        if (!X) {
                            std::fill_n(dst, m, 0.0);
                            continue;
                        }
                        const double *x_col = X + static_cast<std::size_t>(c) * static_cast<std::size_t>(n);
                        for (int i = 0; i < n; ++i) col_buf[i] = dwk[i] * x_col[i];
                        risk_backward(risk, col_buf, dst, rws);
                    } else {
                        const int cz = c - p;
                        risk_backward_sparse(risk, xz.col_ptr[cz], xz.col_ptr[cz + 1], xz.row_idx, xz.col_val, dwk, dst, rws);
                    }
                }

                DoubleDouble t1{}, t2{}, t3{};
                for (int i = 0; i < n; ++i) {
                    t1.add((dwk[i] * b[i] + w[i] * dbk[i]) * ws.bPb[static_cast<std::size_t>(i)]);
                }
                for (int j = 0; j < d; ++j) {
                    const double *fp_col = ws.FP.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
                    const double *dk_col = Dk_ptr + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
                    for (int r = 0; r < m; ++r) {
                        t2.add(a[r] * fp_col[r] * dk_col[r]);
                    }
                }
                for (int r = 0; r < m; ++r) {
                    t3.add(dak[r] * ws.fP_row[static_cast<std::size_t>(r)]);
                }
                DoubleDouble tot = t1;
                tot.add(-2.0 * t2.hi);
                tot.add(-2.0 * t2.lo);
                tot.sub(t3);
                tr_out[kk] = tot.to_double();
            }
        }
    } else {
        if (ws.D.size() < md_len) ws.D.resize(md_len);
        for (int kk = 0; kk < K; ++kk) {
            const double *dwk = dw_list[kk];
            const double *dbk = db_list[kk];
            const double *dak = da_list[kk];
            build_backward_matrix(xz, p, risk, dwk, ws.D.data(), ws, nth_cols);

            DoubleDouble t1{}, t2{}, t3{};
            for (int i = 0; i < n; ++i) {
                t1.add((dwk[i] * b[i] + w[i] * dbk[i]) * ws.bPb[static_cast<std::size_t>(i)]);
            }
            for (int j = 0; j < d; ++j) {
                const double *fp_col = ws.FP.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
                const double *dk_col = ws.D.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
                for (int r = 0; r < m; ++r) {
                    t2.add(a[r] * fp_col[r] * dk_col[r]);
                }
            }
            for (int r = 0; r < m; ++r) {
                t3.add(dak[r] * ws.fP_row[static_cast<std::size_t>(r)]);
            }
            DoubleDouble tot = t1;
            tot.add(-2.0 * t2.hi);
            tot.add(-2.0 * t2.lo);
            tot.sub(t3);
            tr_out[kk] = tot.to_double();
        }
    }
}

void gram2(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    const double *dw, const double *db, const double *da,
    const double *ddw, const double *ddb, const double *dda,
    double *out, GramWorkspace &ws
) {
    const int n = xz.n;
    if (n < 0) throw std::invalid_argument("Invalid dimensions in gram2");
    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        ws.h[static_cast<std::size_t>(i)] = ddw[i] * b[i] + 2.0 * dw[i] * db[i] + w[i] * ddb[i];
    }
    if (risk.nested && risk.obs && risk.hi && risk.ord) {
        nested_gram_core(xz, include_x, risk, ws.h.data(), w, dw, ddw, a, da, dda, 2, out, ws);
    } else {
        general_gram_core(xz, include_x, risk, ws.h.data(), w, dw, ddw, a, da, dda, 2, out, ws);
    }
}

double gram2_trace(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *P_bb,
    const double *P_bz,
    const double *H_zz_sym,
    const double *w, const double *b, const double *a,
    const double *dw, const double *db, const double *da,
    const double *ddw, const double *ddb, const double *dda,
    GramWorkspace &ws
) {
    const int n = xz.n, p = xz.p, Q = xz.Q, m = risk.m;
    const int d = p + Q;
    if (d <= 0 || n <= 0) return 0.0;
    const double *X = xz.X;

    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        ws.h[static_cast<std::size_t>(i)] = ddw[i] * b[i] + 2.0 * dw[i] * db[i] + w[i] * ddb[i];
    }
    if (ws.nz_idx.size() < static_cast<std::size_t>(d)) ws.nz_idx.resize(static_cast<std::size_t>(d));
    if (ws.nz_val.size() < static_cast<std::size_t>(d)) ws.nz_val.resize(static_cast<std::size_t>(d));
    if (ws.p_row.size() < static_cast<std::size_t>(d)) ws.p_row.resize(static_cast<std::size_t>(d));
    int *nz_idx = ws.nz_idx.data();
    double *nz_val = ws.nz_val.data();
    double *p_row = ws.p_row.data();

    auto compute_prow_bpb = [&](int r, double &bPb_out) {
        std::fill_n(p_row, d, 0.0);
        int count_z = 0;
        const int rstart = (xz.Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
        const int rend = (xz.Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
        for (int t = rstart; t < rend; ++t) {
            const double zv = xz.row_val[t];
            if (zv != 0.0) { nz_idx[count_z] = xz.col_idx[t]; nz_val[count_z] = zv; ++count_z; }
        }
        double xPx = 0.0, xz_cross = 0.0, zz_quad = 0.0;
        if (p > 0 && X && P_bb) {
            for (int j = 0; j < p; ++j) {
                const double xrj = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                if (xrj == 0.0) continue;
                const double *pbb_col = P_bb + static_cast<std::size_t>(j) * static_cast<std::size_t>(p);
                for (int i = 0; i < p; ++i) p_row[i] += xrj * pbb_col[i];
                if (Q > 0 && P_bz) {
                    for (int cz = 0; cz < Q; ++cz) {
                        p_row[p + cz] += xrj * P_bz[j + static_cast<std::size_t>(cz) * static_cast<std::size_t>(p)];
                    }
                }
            }
            for (int j = 0; j < p; ++j) xPx += X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)] * p_row[j];
        }
        for (int u = 0; u < count_z; ++u) {
            const int cz = nz_idx[u];
            const double zv = nz_val[u];
            if (p > 0 && P_bz) {
                const double *pbz_col = P_bz + static_cast<std::size_t>(cz) * static_cast<std::size_t>(p);
                for (int i = 0; i < p; ++i) p_row[i] += zv * pbz_col[i];
            }
            if (H_zz_sym) {
                const double *h_col = H_zz_sym + static_cast<std::size_t>(cz) * static_cast<std::size_t>(Q);
                for (int l = 0; l < Q; ++l) p_row[p + l] += zv * h_col[l];
            }
        }
        if (p > 0 && X && P_bz) {
            for (int u = 0; u < count_z; ++u) {
                const double zv = nz_val[u];
                const double *pbz_col = P_bz + static_cast<std::size_t>(nz_idx[u]) * static_cast<std::size_t>(p);
                for (int j = 0; j < p; ++j) xz_cross += X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)] * zv * pbz_col[j];
            }
        }
        if (H_zz_sym) {
            for (int u = 0; u < count_z; ++u) {
                const double *h_col = H_zz_sym + static_cast<std::size_t>(nz_idx[u]) * static_cast<std::size_t>(Q);
                for (int v = 0; v < count_z; ++v) zz_quad += nz_val[u] * nz_val[v] * h_col[nz_idx[v]];
            }
        }
        bPb_out = xPx + 2.0 * xz_cross + zz_quad;
        return count_z;
    };

    if (risk.nested && risk.obs && risk.hi && risk.ord) {
        const std::size_t mp1 = static_cast<std::size_t>(m) + 1;
        if (ws.ca.size() < mp1) ws.ca.resize(mp1);
        if (ws.cd.size() < mp1) ws.cd.resize(mp1);
        if (ws.ce.size() < mp1) ws.ce.resize(mp1);
        if (ws.S.size() < static_cast<std::size_t>(d)) ws.S.resize(static_cast<std::size_t>(d));
        if (ws.D1.size() < static_cast<std::size_t>(d)) ws.D1.resize(static_cast<std::size_t>(d));
        if (ws.D2.size() < static_cast<std::size_t>(d)) ws.D2.resize(static_cast<std::size_t>(d));
        std::fill_n(ws.S.data(), d, 0.0);
        std::fill_n(ws.D1.data(), d, 0.0);
        std::fill_n(ws.D2.data(), d, 0.0);

        ws.ca[0] = DoubleDouble{}; ws.cd[0] = DoubleDouble{}; ws.ce[0] = DoubleDouble{};
        DoubleDouble sa{}, sd{}, se{};
        for (int r = 0; r < m; ++r) {
            const int o = risk.ord[r] - 1;
            sa.add(a[o]); sd.add(da[o]); se.add(dda[o]);
            ws.ca[static_cast<std::size_t>(r) + 1] = sa;
            ws.cd[static_cast<std::size_t>(r) + 1] = sd;
            ws.ce[static_cast<std::size_t>(r) + 1] = se;
        }

        double *S = ws.S.data(), *D1 = ws.D1.data(), *D2 = ws.D2.data();
        DoubleDouble acc{};
        for (int ii = 0; ii < n; ++ii) {
            const int r = risk.obs[ii] - 1;
            const int idx = risk.hi[r];
            const double W = w[r], V = dw[r], Qv = ddw[r];
            const double c = ws.ca[static_cast<std::size_t>(idx)].to_double();
            const double df = ws.cd[static_cast<std::size_t>(idx)].to_double();
            const double e = ws.ce[static_cast<std::size_t>(idx)].to_double();

            double bPb = 0.0;
            const int count_z = compute_prow_bpb(r, bPb);

            double dot_S = 0.0, dot_D1 = 0.0, dot_D2 = 0.0;
            for (int l = 0; l < d; ++l) {
                const double pl = p_row[l];
                dot_S += pl * S[l];
                dot_D1 += pl * D1[l];
                dot_D2 += pl * D2[l];
            }

            const double diag_term = e * (W * W) + 2.0 * c * (V * V) + 4.0 * df * (W * V) + 2.0 * c * (W * Qv);
            acc.add((ws.h[static_cast<std::size_t>(r)] - diag_term) * bPb);
            const double a_s = c * Qv + 2.0 * df * V + e * W;
            const double a_d = 2.0 * (c * V + df * W);
            const double a_e = c * W;
            acc.add(-2.0 * (a_s * dot_S + a_d * dot_D1 + a_e * dot_D2));

            if (p > 0 && X) {
                for (int j = 0; j < p; ++j) {
                    const double bj = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                    S[j] += W * bj; D1[j] += V * bj; D2[j] += Qv * bj;
                }
            }
            for (int u = 0; u < count_z; ++u) {
                const int ju = p + nz_idx[u];
                const double bju = nz_val[u];
                S[ju] += W * bju; D1[ju] += V * bju; D2[ju] += Qv * bju;
            }
        }
        return acc.to_double();
    }

    // LTRC (nested == 0)
    DoubleDouble t1{};
    for (int r = 0; r < n; ++r) {
        double bPb = 0.0;
        compute_prow_bpb(r, bPb);
        t1.add(ws.h[static_cast<std::size_t>(r)] * bPb);
    }
    if (m <= 0) return t1.to_double();

    const std::size_t md_len = checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(d), "gram2_trace");
    const int nth_cols = (d >= 32) ? fhl_omp_threads() : 1;
    std::vector<double> F0(md_len), F1(md_len), F2(md_len), FP0(md_len), FP1(md_len);
    build_backward_matrix(xz, p, risk, w, F0.data(), ws, nth_cols);
    build_backward_matrix(xz, p, risk, dw, F1.data(), ws, nth_cols);
    build_backward_matrix(xz, p, risk, ddw, F2.data(), ws, nth_cols);

    auto mul_P = [&](const std::vector<double> &Fin, std::vector<double> &FPout) {
        Eigen::Map<const Eigen::MatrixXd> F_m(Fin.data(), m, d);
        Eigen::Map<Eigen::MatrixXd> FP_m(FPout.data(), m, d);
        FP_m.setZero();
        if (p > 0 && P_bb) {
            FP_m.leftCols(p).noalias() += F_m.leftCols(p) * Eigen::Map<const Eigen::MatrixXd>(P_bb, p, p);
        }
        if (p > 0 && Q > 0 && P_bz) {
            Eigen::Map<const Eigen::MatrixXd> Pbz_m(P_bz, p, Q);
            FP_m.leftCols(p).noalias() += F_m.rightCols(Q) * Pbz_m.transpose();
            FP_m.rightCols(Q).noalias() += F_m.leftCols(p) * Pbz_m;
        }
        if (Q > 0 && H_zz_sym) {
            FP_m.rightCols(Q).noalias() += F_m.rightCols(Q) * Eigen::Map<const Eigen::MatrixXd>(H_zz_sym, Q, Q).selfadjointView<Eigen::Upper>();
        }
    };
    mul_P(F0, FP0);
    mul_P(F1, FP1);

    DoubleDouble t_dda{}, t_f1p1{}, t_f2p0{}, t_f1p0{};
    for (int l = 0; l < m; ++l) {
        double d00 = 0.0, d11 = 0.0, d20 = 0.0, d10 = 0.0;
        for (int j = 0; j < d; ++j) {
            const std::size_t idx = static_cast<std::size_t>(l) + static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
            const double fp0 = FP0[idx];
            d00 += F0[idx] * fp0;
            d11 += F1[idx] * FP1[idx];
            d20 += F2[idx] * fp0;
            d10 += F1[idx] * fp0;
        }
        t_dda.add(dda[l] * d00);
        t_f1p1.add(a[l] * d11);
        t_f2p0.add(a[l] * d20);
        t_f1p0.add(da[l] * d10);
    }
    DoubleDouble tot = t1;
    tot.sub(t_dda);
    tot.add(-2.0 * t_f1p1.hi); tot.add(-2.0 * t_f1p1.lo);
    tot.add(-2.0 * t_f2p0.hi); tot.add(-2.0 * t_f2p0.lo);
    tot.add(-4.0 * t_f1p0.hi); tot.add(-4.0 * t_f1p0.lo);
    return tot.to_double();
}

void gram2_cross(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    const double *dw1, const double *db1, const double *da1,
    const double *dw2, const double *db2, const double *da2,
    const double *ddw12, const double *ddb12, const double *dda12,
    double *out, GramWorkspace &ws
) {
    const int n = xz.n;
    const int p = include_x ? xz.p : 0;
    const int Q = xz.Q;
    if (p < 0 || Q < 0 || p > INT_MAX - Q || n < 0 || risk.m < 0) {
        throw std::invalid_argument("Invalid dimensions in gram2_cross");
    }
    const int k = p + Q;
    const int m = risk.m;
    const double *X = xz.X;
    if (k <= 0) return;

    const std::size_t kk_len = checked_mul_size(static_cast<std::size_t>(k), static_cast<std::size_t>(k), "gram2_cross");
    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        ws.h[static_cast<std::size_t>(i)] = ddw12[i] * b[i] + dw1[i] * db2[i] + dw2[i] * db1[i] + w[i] * ddb12[i];
    }

    if (risk.nested && risk.obs && risk.hi && risk.ord) {
        const std::size_t mp1 = static_cast<std::size_t>(m) + 1;
        if (ws.ca.size() < mp1) ws.ca.resize(mp1);
        if (ws.cd1.size() < mp1) ws.cd1.resize(mp1);
        if (ws.cd2.size() < mp1) ws.cd2.resize(mp1);
        if (ws.ce.size() < mp1) ws.ce.resize(mp1);
        if (ws.S.size() < static_cast<std::size_t>(k)) ws.S.resize(static_cast<std::size_t>(k));
        if (ws.D1.size() < static_cast<std::size_t>(k)) ws.D1.resize(static_cast<std::size_t>(k));
        if (ws.D2.size() < static_cast<std::size_t>(k)) ws.D2.resize(static_cast<std::size_t>(k));
        if (ws.E.size() < static_cast<std::size_t>(k)) ws.E.resize(static_cast<std::size_t>(k));
        if (ws.cross.size() < static_cast<std::size_t>(k)) ws.cross.resize(static_cast<std::size_t>(k));
        if (ws.nz_idx.size() < static_cast<std::size_t>(k)) ws.nz_idx.resize(static_cast<std::size_t>(k));
        if (ws.nz_val.size() < static_cast<std::size_t>(k)) ws.nz_val.resize(static_cast<std::size_t>(k));

        std::fill_n(ws.S.begin(), static_cast<std::size_t>(k), 0.0);
        std::fill_n(ws.D1.begin(), static_cast<std::size_t>(k), 0.0);
        std::fill_n(ws.D2.begin(), static_cast<std::size_t>(k), 0.0);
        std::fill_n(ws.E.begin(), static_cast<std::size_t>(k), 0.0);
        std::fill_n(out, kk_len, 0.0);

        ws.ca[0] = ws.cd1[0] = ws.cd2[0] = ws.ce[0] = DoubleDouble{};
        DoubleDouble sa{}, sd1{}, sd2{}, se{};
        for (int r = 0; r < m; ++r) {
            const int j = risk.ord[r] - 1;
            sa.add(a[j]);
            sd1.add(da1[j]);
            sd2.add(da2[j]);
            se.add(dda12[j]);
            ws.ca[static_cast<std::size_t>(r) + 1] = sa;
            ws.cd1[static_cast<std::size_t>(r) + 1] = sd1;
            ws.cd2[static_cast<std::size_t>(r) + 1] = sd2;
            ws.ce[static_cast<std::size_t>(r) + 1] = se;
        }

        double *S = ws.S.data();
        double *D1 = ws.D1.data();
        double *D2 = ws.D2.data();
        double *E = ws.E.data();
        double *cross = ws.cross.data();
        int *nz_idx = ws.nz_idx.data();
        double *nz_val = ws.nz_val.data();

        for (int ii = 0; ii < n; ++ii) {
            const int r = risk.obs[ii] - 1;
            const int idx = risk.hi[r];
            const double W = w[r], V1 = dw1[r], V2 = dw2[r], Qv = ddw12[r];
            const double c = ws.ca[static_cast<std::size_t>(idx)].to_double();
            const double d1 = ws.cd1[static_cast<std::size_t>(idx)].to_double();
            const double d2 = ws.cd2[static_cast<std::size_t>(idx)].to_double();
            const double e = ws.ce[static_cast<std::size_t>(idx)].to_double();
            const double diagcoef = c * (2.0 * W * Qv + 2.0 * V1 * V2) +
                2.0 * d1 * W * V2 + 2.0 * d2 * W * V1 + e * W * W;
            for (int j = 0; j < k; ++j) {
                cross[j] = c * (Qv * S[j] + W * E[j] + V1 * D2[j] + V2 * D1[j]) +
                    d1 * (V2 * S[j] + W * D2[j]) +
                    d2 * (V1 * S[j] + W * D1[j]) +
                    e * W * S[j];
            }
            int count = 0;
            if (include_x && X) {
                for (int j = 0; j < p; ++j) {
                    const double xv = X[r + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)];
                    if (xv != 0.0) { nz_idx[count] = j; nz_val[count] = xv; ++count; }
                }
            }
            const int rstart = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
            const int rend = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
            for (int t = rstart; t < rend; ++t) {
                const double zv = xz.row_val[t];
                if (zv != 0.0) { nz_idx[count] = p + xz.col_idx[t]; nz_val[count] = zv; ++count; }
            }
            for (int i = 0; i < count; ++i) {
                const int j = nz_idx[i];
                const double bj = nz_val[i];
                for (int t = 0; t < k; ++t) {
                    const double v = bj * cross[t];
                    out[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(t)] -= v;
                    out[static_cast<std::size_t>(t) + static_cast<std::size_t>(k) * static_cast<std::size_t>(j)] -= v;
                }
                for (int t = 0; t < count; ++t) {
                    const int l = nz_idx[t];
                    out[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * static_cast<std::size_t>(l)] +=
                        (ws.h[static_cast<std::size_t>(r)] - diagcoef) * bj * nz_val[t];
                }
                S[j] += W * bj;
                D1[j] += V1 * bj;
                D2[j] += V2 * bj;
                E[j] += Qv * bj;
            }
        }
        return;
    }

    const std::size_t mk_len = checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(k), "gram2_cross");
    std::fill_n(out, kk_len, 0.0);
    accum_diag_lower(xz, include_x, ws.h.data(), k, out, ws);

    if (m > 0) {
        const int nth = (k >= 32) ? fhl_omp_threads() : 1;
        if (ws.F.size() < mk_len) ws.F.resize(mk_len);
        if (ws.D1.size() < mk_len) ws.D1.resize(mk_len);
        if (ws.D2.size() < mk_len) ws.D2.resize(mk_len);
        if (ws.E.size() < mk_len) ws.E.resize(mk_len);
        if (ws.M1.size() < mk_len) ws.M1.resize(mk_len);
        if (ws.M2.size() < mk_len) ws.M2.resize(mk_len);
        if (ws.M3.size() < mk_len) ws.M3.resize(mk_len);
        if (ws.M4.size() < mk_len) ws.M4.resize(mk_len);

        build_backward_matrix(xz, p, risk, w, ws.F.data(), ws, nth);
        build_backward_matrix(xz, p, risk, dw1, ws.D1.data(), ws, nth);
        build_backward_matrix(xz, p, risk, dw2, ws.D2.data(), ws, nth);
        build_backward_matrix(xz, p, risk, ddw12, ws.E.data(), ws, nth);

        for (int j = 0; j < k; ++j) {
            const std::size_t off = static_cast<std::size_t>(m) * static_cast<std::size_t>(j);
            const double *fj = ws.F.data() + off;
            const double *d1j = ws.D1.data() + off;
            const double *d2j = ws.D2.data() + off;
            const double *ej = ws.E.data() + off;
            double *m1j = ws.M1.data() + off;
            double *m2j = ws.M2.data() + off;
            double *m3j = ws.M3.data() + off;
            double *m4j = ws.M4.data() + off;
            for (int r = 0; r < m; ++r) {
                m1j[r] = a[r] * ej[r] + da1[r] * d2j[r] + da2[r] * d1j[r] + dda12[r] * fj[r];
                m2j[r] = a[r] * fj[r];
                m3j[r] = a[r] * d2j[r] + da2[r] * fj[r];
                m4j[r] = a[r] * d1j[r] + da1[r] * fj[r];
            }
        }

        Eigen::Map<Eigen::MatrixXd> out_mat(out, k, k);
        Eigen::Map<const Eigen::MatrixXd> F_mat(ws.F.data(), m, k);
        Eigen::Map<const Eigen::MatrixXd> D1_mat(ws.D1.data(), m, k);
        Eigen::Map<const Eigen::MatrixXd> D2_mat(ws.D2.data(), m, k);
        Eigen::Map<const Eigen::MatrixXd> E_mat(ws.E.data(), m, k);
        Eigen::Map<const Eigen::MatrixXd> M1_mat(ws.M1.data(), m, k);
        Eigen::Map<const Eigen::MatrixXd> M2_mat(ws.M2.data(), m, k);
        Eigen::Map<const Eigen::MatrixXd> M3_mat(ws.M3.data(), m, k);
        Eigen::Map<const Eigen::MatrixXd> M4_mat(ws.M4.data(), m, k);

        constexpr int B_COL = 64;
        const int nth_gemm = (k >= 128 && m >= 16) ? fhl_omp_threads() : 1;
        (void)nth_gemm;
        const int n_panels = (k + B_COL - 1) / B_COL;

        FHL_OMP_FOR(num_threads(nth_gemm) schedule(static) if (k >= 128 && nth_gemm > 1))
        for (int pan = 0; pan < n_panels; ++pan) {
            const int j0 = pan * B_COL;
            const int len = std::min(B_COL, k - j0);
            out_mat.block(j0, j0, k - j0, len).noalias() -=
                F_mat.middleCols(j0, k - j0).transpose() * M1_mat.middleCols(j0, len) +
                E_mat.middleCols(j0, k - j0).transpose() * M2_mat.middleCols(j0, len) +
                D1_mat.middleCols(j0, k - j0).transpose() * M3_mat.middleCols(j0, len) +
                D2_mat.middleCols(j0, k - j0).transpose() * M4_mat.middleCols(j0, len);
        }
    }

    Eigen::Map<Eigen::MatrixXd> out_sym(out, k, k);
    out_sym.triangularView<Eigen::StrictlyUpper>() = out_sym.triangularView<Eigen::StrictlyLower>().transpose();
}

void build_x_blocks(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *expeta,
    const double *clam0,
    const double *as_vec,
    double *H_bb,
    double *H_bz,
    GramWorkspace &ws
) {
    const int n = xz.n, p = xz.p, Q = xz.Q, m = risk.m;
    const std::size_t pp_len = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(p), "build_x_blocks");
    const std::size_t pq_len = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(Q), "build_x_blocks");
    if (pp_len > 0) std::fill_n(H_bb, pp_len, 0.0);
    if (pq_len > 0) std::fill_n(H_bz, pq_len, 0.0);
    if (p <= 0 || n <= 0) return;

    if (ws.risk_pool.empty()) ws.risk_pool.resize(1);
    ws.risk_pool[0].ensure(m, n);
    if (ws.col.size() < static_cast<std::size_t>(n)) ws.col.resize(static_cast<std::size_t>(n));
    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    if (ws.E.size() < static_cast<std::size_t>(n)) ws.E.resize(static_cast<std::size_t>(n));
    if (ws.D1.size() < static_cast<std::size_t>(m)) ws.D1.resize(static_cast<std::size_t>(m));
    if (ws.S.size() < static_cast<std::size_t>(Q)) ws.S.resize(static_cast<std::size_t>(Q));
    const std::size_t mp_len = checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(p), "build_x_blocks");
    if (ws.F.size() < mp_len) ws.F.resize(mp_len);

    if (p <= 0 || !xz.X) return;
    for (int j = 0; j < p; ++j) {
        const double *xj = xz.X + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
        for (int r = 0; r < n; ++r) ws.col[static_cast<std::size_t>(r)] = expeta[r] * xj[r];
        double *fx_j = ws.F.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
        risk_backward(risk, ws.col.data(), fx_j, ws.risk_pool[0]);
        for (int k = 0; k < m; ++k) ws.D1[static_cast<std::size_t>(k)] = as_vec[k] * fx_j[k];
        risk_forward(risk, ws.D1.data(), ws.h.data(), ws.risk_pool[0]);
        for (int r = 0; r < n; ++r) {
            ws.E[static_cast<std::size_t>(r)] = expeta[r] * (clam0[r] * xj[r] - ws.h[static_cast<std::size_t>(r)]);
        }
        if (Q > 0) {
            z_tmv(xz, ws.E.data(), ws.S.data());
            for (int c = 0; c < Q; ++c) {
                H_bz[static_cast<std::size_t>(j) + static_cast<std::size_t>(p) * static_cast<std::size_t>(c)] =
                    ws.S[static_cast<std::size_t>(c)];
            }
        }
        for (int i = 0; i <= j; ++i) {
            const double *xi = xz.X + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            DoubleDouble s{};
            for (int r = 0; r < n; ++r) s.add(xi[r] * ws.E[static_cast<std::size_t>(r)]);
            const double val = s.to_double();
            H_bb[static_cast<std::size_t>(i) + static_cast<std::size_t>(p) * static_cast<std::size_t>(j)] = val;
            H_bb[static_cast<std::size_t>(j) + static_cast<std::size_t>(p) * static_cast<std::size_t>(i)] = val;
        }
    }
}

void h0zz_mv(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *expeta,
    const double *clam0,
    const double *as_vec,
    const double *v,
    double *out,
    GramWorkspace &ws
) {
    const int n = xz.n, Q = xz.Q, m = risk.m;
    if (Q <= 0) return;
    if (n <= 0) {
        std::fill_n(out, Q, 0.0);
        return;
    }
    if (ws.risk_pool.empty()) ws.risk_pool.resize(1);
    ws.risk_pool[0].ensure(m, n);
    if (ws.col.size() < static_cast<std::size_t>(n)) ws.col.resize(static_cast<std::size_t>(n));
    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));
    if (ws.E.size() < static_cast<std::size_t>(n)) ws.E.resize(static_cast<std::size_t>(n));
    if (ws.D1.size() < static_cast<std::size_t>(m)) ws.D1.resize(static_cast<std::size_t>(m));

    z_mv(xz, v, ws.col.data());
    for (int r = 0; r < n; ++r) {
        ws.E[static_cast<std::size_t>(r)] = expeta[r] * ws.col[static_cast<std::size_t>(r)];
    }
    risk_backward(risk, ws.E.data(), ws.D1.data(), ws.risk_pool[0]);
    for (int k = 0; k < m; ++k) ws.D1[static_cast<std::size_t>(k)] *= as_vec[k];
    risk_forward(risk, ws.D1.data(), ws.h.data(), ws.risk_pool[0]);
    for (int r = 0; r < n; ++r) {
        ws.E[static_cast<std::size_t>(r)] =
            expeta[r] * (clam0[r] * ws.col[static_cast<std::size_t>(r)] - ws.h[static_cast<std::size_t>(r)]);
    }
    z_tmv(xz, ws.E.data(), out);
}

void add_x_border_trace_batch(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *P_bb,
    const double *P_bz,
    const double *expeta,
    const double *clam0,
    const double *as_vec,
    int K,
    const double * const *dw_list,
    const double * const *db_list,
    const double * const *da_list,
    double *tr_out,
    GramWorkspace &ws
) {
    const int n = xz.n, p = xz.p, Q = xz.Q, m = risk.m;
    if (p <= 0 || K <= 0 || n <= 0 || !xz.X || !P_bb) return;

    const std::size_t np_len = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(p), "add_x_border_trace_batch");
    const std::size_t mp_len = checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(p), "add_x_border_trace_batch");
    if (ws.risk_pool.empty()) ws.risk_pool.resize(1);
    ws.risk_pool[0].ensure(m, n);
    if (ws.M1.size() < np_len) ws.M1.resize(np_len);
    if (ws.M2.size() < np_len) ws.M2.resize(np_len);
    if (ws.F.size() < mp_len) ws.F.resize(mp_len);
    if (ws.M3.size() < mp_len) ws.M3.resize(mp_len);
    if (ws.FP.size() < mp_len) ws.FP.resize(mp_len);
    if (ws.M4.size() < mp_len) ws.M4.resize(mp_len);
    if (ws.bPb.size() < static_cast<std::size_t>(n)) ws.bPb.resize(static_cast<std::size_t>(n));
    if (ws.fP_row.size() < static_cast<std::size_t>(m)) ws.fP_row.resize(static_cast<std::size_t>(m));
    if (ws.col.size() < static_cast<std::size_t>(n)) ws.col.resize(static_cast<std::size_t>(n));
    if (ws.D1.size() < static_cast<std::size_t>(m)) ws.D1.resize(static_cast<std::size_t>(m));

    double *U_np = ws.M1.data();
    double *XPbb = ws.M2.data();
    double *F_X  = ws.F.data();
    double *F_U  = ws.M3.data();
    double *PF_1 = ws.FP.data();
    double *PF_2 = ws.M4.data();

    std::fill_n(U_np, np_len, 0.0);
    if (Q > 0 && P_bz) {
        for (int c = 0; c < Q; ++c) {
            const int start = xz.col_ptr[c], end = xz.col_ptr[c + 1];
            const double *pbz_c = P_bz + static_cast<std::size_t>(c) * static_cast<std::size_t>(p);
            for (int t = start; t < end; ++t) {
                const int r = xz.row_idx[t];
                const double zv = xz.col_val[t];
                for (int i = 0; i < p; ++i) {
                    U_np[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(r)] += zv * pbz_c[i];
                }
            }
        }
    }

    Eigen::Map<const Eigen::MatrixXd> X_map(xz.X, n, p);
    Eigen::Map<const Eigen::MatrixXd> Pbb_map(P_bb, p, p);
    Eigen::Map<Eigen::MatrixXd> XPbb_map(XPbb, n, p);
    XPbb_map.noalias() = X_map * Pbb_map;

    for (int r = 0; r < n; ++r) {
        DoubleDouble qr{};
        for (int i = 0; i < p; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(r);
            qr.add(xz.X[idx] * (XPbb[idx] + 2.0 * U_np[idx]));
        }
        ws.bPb[static_cast<std::size_t>(r)] = qr.to_double();
    }

    for (int i = 0; i < p; ++i) {
        const double *xi = xz.X + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        for (int r = 0; r < n; ++r) ws.col[static_cast<std::size_t>(r)] = expeta[r] * xi[r];
        risk_backward(risk, ws.col.data(), F_X + static_cast<std::size_t>(i) * static_cast<std::size_t>(m), ws.risk_pool[0]);

        const double *ui = U_np + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        for (int r = 0; r < n; ++r) ws.col[static_cast<std::size_t>(r)] = expeta[r] * ui[r];
        risk_backward(risk, ws.col.data(), F_U + static_cast<std::size_t>(i) * static_cast<std::size_t>(m), ws.risk_pool[0]);
    }

    Eigen::Map<const Eigen::MatrixXd> FX_map(F_X, m, p);
    Eigen::Map<const Eigen::MatrixXd> FU_map(F_U, m, p);
    Eigen::Map<Eigen::MatrixXd> PF1_map(PF_1, m, p);
    Eigen::Map<Eigen::MatrixXd> PF2_map(PF_2, m, p);
    PF1_map.noalias() = FX_map * Pbb_map;
    PF2_map.noalias() = PF1_map + 2.0 * FU_map;
    PF1_map.noalias() += FU_map;

    for (int l = 0; l < m; ++l) {
        DoubleDouble s{};
        for (int i = 0; i < p; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(l);
            s.add(F_X[idx] * PF_2[idx]);
        }
        ws.fP_row[static_cast<std::size_t>(l)] = s.to_double();
    }

    for (int kk = 0; kk < K; ++kk) {
        const double *dwk = dw_list[kk];
        const double *dbk = db_list[kk];
        const double *dak = da_list[kk];
        DoubleDouble t1{}, t2{}, t3{};
        for (int r = 0; r < n; ++r) {
            t1.add((dwk[r] * clam0[r] + expeta[r] * dbk[r]) * ws.bPb[static_cast<std::size_t>(r)]);
        }
        for (int l = 0; l < m; ++l) {
            t3.add(dak[l] * ws.fP_row[static_cast<std::size_t>(l)]);
        }
        for (int i = 0; i < p; ++i) {
            const double *xi = xz.X + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            const double *ui = U_np + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            const double *pf1_i = PF_1 + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
            const double *fx_i = F_X + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);

            for (int r = 0; r < n; ++r) ws.col[static_cast<std::size_t>(r)] = dwk[r] * xi[r];
            risk_backward(risk, ws.col.data(), ws.D1.data(), ws.risk_pool[0]);
            for (int l = 0; l < m; ++l) t2.add(as_vec[l] * ws.D1[static_cast<std::size_t>(l)] * pf1_i[l]);

            for (int r = 0; r < n; ++r) ws.col[static_cast<std::size_t>(r)] = dwk[r] * ui[r];
            risk_backward(risk, ws.col.data(), ws.D1.data(), ws.risk_pool[0]);
            for (int l = 0; l < m; ++l) t2.add(as_vec[l] * ws.D1[static_cast<std::size_t>(l)] * fx_i[l]);
        }
        DoubleDouble tot = t1;
        tot.add(-2.0 * t2.hi);
        tot.add(-2.0 * t2.lo);
        tot.sub(t3);
        tr_out[kk] += tot.to_double();
    }
}

void gram_apply_cols(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    const double *dw1, const double *db1, const double *da1,
    const double *dw2, const double *db2, const double *da2,
    const double *ddw12, const double *ddb12, const double *dda12,
    int lev,
    int ncols,
    const double *V_colmajor,
    double *out_colmajor,
    GramWorkspace &ws
) {
    const int n = xz.n, p = xz.p, Q = xz.Q, m = risk.m;
    const int k = p + Q;
    if (k <= 0 || ncols <= 0) return;
    const std::size_t out_len = checked_mul_size(static_cast<std::size_t>(k), static_cast<std::size_t>(ncols), "gram_apply_cols");
    std::fill_n(out_colmajor, out_len, 0.0);
    if (n <= 0) return;

    const std::size_t nc_len = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(ncols), "gram_apply_cols");
    if (ws.D.size() < nc_len) ws.D.resize(nc_len);
    if (ws.F.size() < nc_len) ws.F.resize(nc_len);
    if (ws.h.size() < static_cast<std::size_t>(n)) ws.h.resize(static_cast<std::size_t>(n));

    double *U_mat = ws.D.data();
    double *Eff_mat = ws.F.data();

    Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> V_b(V_colmajor, p, ncols, Eigen::OuterStride<>(k));
    Eigen::Map<Eigen::MatrixXd> U_map(U_mat, n, ncols);
    if (p > 0 && xz.X) {
        Eigen::Map<const Eigen::MatrixXd> X_map(xz.X, n, p);
        U_map.noalias() = X_map * V_b;
    } else {
        std::fill_n(U_mat, nc_len, 0.0);
    }

    const int nth_z = (n >= 256 && ncols >= 4) ? fhl_omp_threads() : 1;
    (void)nth_z;
    if (Q > 0) {
        FHL_OMP_FOR(num_threads(nth_z) schedule(static) if (nth_z > 1))
        for (int r = 0; r < n; ++r) {
            const int rstart = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r] : 0;
            const int rend = (Q > 0 && xz.row_ptr) ? xz.row_ptr[r + 1] : 0;
            for (int t = rstart; t < rend; ++t) {
                const int cz = xz.col_idx[t];
                const double zv = xz.row_val[t];
                if (zv == 0.0) continue;
                for (int c = 0; c < ncols; ++c) {
                    U_mat[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * static_cast<std::size_t>(c)] +=
                        zv * V_colmajor[static_cast<std::size_t>(p + cz) + static_cast<std::size_t>(k) * static_cast<std::size_t>(c)];
                }
            }
        }
    }

    const bool same12 = (lev == 2 && dw1 == dw2 && db1 == db2 && da1 == da2);
    double *h_diag = ws.h.data();
    if (lev == 0) {
        for (int r = 0; r < n; ++r) h_diag[r] = w[r] * b[r];
    } else if (lev == 1) {
        for (int r = 0; r < n; ++r) h_diag[r] = dw1[r] * b[r] + w[r] * db1[r];
    } else {
        for (int r = 0; r < n; ++r) {
            h_diag[r] = ddw12[r] * b[r] + dw1[r] * db2[r] + dw2[r] * db1[r] + w[r] * ddb12[r];
        }
    }

    const int nth = (ncols >= 4 && risk.n == n && risk.m == m && risk.n >= 0 && risk.m >= 0) ? std::min(ncols, fhl_omp_threads()) : 1;
    if (ws.risk_pool.size() < static_cast<std::size_t>(nth)) ws.risk_pool.resize(static_cast<std::size_t>(nth));
    if (ws.strip_pool.size() < static_cast<std::size_t>(nth)) ws.strip_pool.resize(static_cast<std::size_t>(nth));
    const std::size_t sm = static_cast<std::size_t>(std::max(1, m));
    for (int tid = 0; tid < nth; ++tid) {
        ws.risk_pool[static_cast<std::size_t>(tid)].ensure(m, n);
        auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
        if (sb.S_loc.size() < static_cast<std::size_t>(n)) sb.S_loc.resize(static_cast<std::size_t>(n));
        if (sb.cr_loc.size() < static_cast<std::size_t>(n)) sb.cr_loc.resize(static_cast<std::size_t>(n));
        if (sb.D_loc.size() < 4 * sm) sb.D_loc.resize(4 * sm);
        if (sb.E_loc.size() < 4 * sm) sb.E_loc.resize(4 * sm);
    }

    FHL_OMP_PARALLEL(num_threads(nth) if (nth > 1))
    {
        const int tid = omp_get_thread_num();
        RiskWorkspace &rws = ws.risk_pool[static_cast<std::size_t>(tid)];
        auto &sb = ws.strip_pool[static_cast<std::size_t>(tid)];
        double *in_n  = sb.S_loc.data();
        double *rf_n  = sb.cr_loc.data();
        double *fw    = sb.D_loc.data();
        double *f1    = fw + sm;
        double *f2    = f1 + sm;
        double *f12   = f2 + sm;
        double *m1    = sb.E_loc.data();
        double *m2    = m1 + sm;
        double *m3    = m2 + sm;
        double *m4    = m3 + sm;

        FHL_OMP_FOR_IN(schedule(static))
        for (int c = 0; c < ncols; ++c) {
            const double *uc = U_mat + static_cast<std::size_t>(c) * static_cast<std::size_t>(n);
            double *eff = Eff_mat + static_cast<std::size_t>(c) * static_cast<std::size_t>(n);
            for (int r = 0; r < n; ++r) eff[r] = h_diag[r] * uc[r];
            if (m <= 0) continue;

            for (int r = 0; r < n; ++r) in_n[r] = w[r] * uc[r];
            risk_backward(risk, in_n, fw, rws);

            if (lev == 0) {
                for (int l = 0; l < m; ++l) m1[l] = a[l] * fw[l];
                risk_forward(risk, m1, rf_n, rws);
                for (int r = 0; r < n; ++r) eff[r] -= w[r] * rf_n[r];
            } else if (lev == 1) {
                for (int r = 0; r < n; ++r) in_n[r] = dw1[r] * uc[r];
                risk_backward(risk, in_n, f1, rws);
                for (int l = 0; l < m; ++l) {
                    m1[l] = a[l] * f1[l] + da1[l] * fw[l];
                    m2[l] = a[l] * fw[l];
                }
                risk_forward(risk, m1, rf_n, rws);
                for (int r = 0; r < n; ++r) eff[r] -= w[r] * rf_n[r];
                risk_forward(risk, m2, rf_n, rws);
                for (int r = 0; r < n; ++r) eff[r] -= dw1[r] * rf_n[r];
            } else {
                for (int r = 0; r < n; ++r) in_n[r] = dw1[r] * uc[r];
                risk_backward(risk, in_n, f1, rws);
                if (same12) {
                    std::copy_n(f1, m, f2);
                } else {
                    for (int r = 0; r < n; ++r) in_n[r] = dw2[r] * uc[r];
                    risk_backward(risk, in_n, f2, rws);
                }
                for (int r = 0; r < n; ++r) in_n[r] = ddw12[r] * uc[r];
                risk_backward(risk, in_n, f12, rws);

                for (int l = 0; l < m; ++l) {
                    m1[l] = a[l] * f12[l] + da1[l] * f2[l] + da2[l] * f1[l] + dda12[l] * fw[l];
                    m2[l] = a[l] * fw[l];
                    m3[l] = a[l] * f2[l] + da2[l] * fw[l];
                    m4[l] = a[l] * f1[l] + da1[l] * fw[l];
                }
                risk_forward(risk, m1, rf_n, rws);
                for (int r = 0; r < n; ++r) eff[r] -= w[r] * rf_n[r];
                risk_forward(risk, m2, rf_n, rws);
                for (int r = 0; r < n; ++r) eff[r] -= ddw12[r] * rf_n[r];
                risk_forward(risk, m3, rf_n, rws);
                for (int r = 0; r < n; ++r) eff[r] -= dw1[r] * rf_n[r];
                if (same12) {
                    for (int r = 0; r < n; ++r) eff[r] -= dw2[r] * rf_n[r];
                } else {
                    risk_forward(risk, m4, rf_n, rws);
                    for (int r = 0; r < n; ++r) eff[r] -= dw2[r] * rf_n[r];
                }
            }
        }
    }

    Eigen::Map<const Eigen::MatrixXd> Eff_map(Eff_mat, n, ncols);
    Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> Out_b(out_colmajor, p, ncols, Eigen::OuterStride<>(k));
    if (p > 0 && xz.X) {
        Eigen::Map<const Eigen::MatrixXd> X_map(xz.X, n, p);
        Out_b.noalias() = X_map.transpose() * Eff_map;
    }

    const int nth_out = (Q >= 128 && ncols >= 4) ? fhl_omp_threads() : 1;
    (void)nth_out;
    if (Q > 0) {
        FHL_OMP_FOR(num_threads(nth_out) schedule(static) if (nth_out > 1))
        for (int cz = 0; cz < Q; ++cz) {
            const int cstart = xz.col_ptr[cz];
            const int cend = xz.col_ptr[cz + 1];
            for (int t = cstart; t < cend; ++t) {
                const int r = xz.row_idx[t];
                const double zv = xz.col_val[t];
                if (zv == 0.0) continue;
                for (int c = 0; c < ncols; ++c) {
                    out_colmajor[static_cast<std::size_t>(p + cz) + static_cast<std::size_t>(k) * static_cast<std::size_t>(c)] +=
                        zv * Eff_mat[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * static_cast<std::size_t>(c)];
                }
            }
        }
    }
}

bool SchurSolver::check_spd_raw(const double *A, int n) {
    if (n <= 0 || !A) return false;
    const std::size_t nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    if (!all_finite(A, nn)) return false;
    for (int j = 0; j < n; ++j) {
        if (A[static_cast<std::size_t>(j) + static_cast<std::size_t>(j) * static_cast<std::size_t>(n)] <= 0.0) {
            return false;
        }
        for (int i = j + 1; i < n; ++i) {
            const double aij = A[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(n)];
            const double aji = A[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * static_cast<std::size_t>(n)];
            const double scale = std::max({1.0, std::abs(aij), std::abs(aji)});
            if (std::abs(aij - aji) > 1e-10 * scale) return false;
        }
    }
    return true;
}

bool SchurSolver::symmetrize_pcg_schur(double *S, const double *H_bb, int p, double rtol) {
    if (p <= 0 || !S || !H_bb || !std::isfinite(rtol) || rtol < 0.0) return false;
    const std::size_t sp = static_cast<std::size_t>(p);
    const std::size_t pp = sp * sp;
    if (!all_finite(S, pp) || !all_finite(H_bb, pp)) return false;

    double s_norm = 1.0;
    for (int j = 0; j < p; ++j) {
        const std::size_t sj = static_cast<std::size_t>(j);
        const double sii = S[sj + sj * sp];
        if (sii <= 0.0) return false;
        s_norm = std::max({s_norm, sii, std::abs(H_bb[sj + sj * sp])});
        for (int i = j + 1; i < p; ++i) {
            const std::size_t si = static_cast<std::size_t>(i);
            const double hij = H_bb[si + sj * sp];
            const double hji = H_bb[sj + si * sp];
            const double hscale = std::max({1.0, std::abs(hij), std::abs(hji)});
            if (std::abs(hij - hji) > 1e-10 * hscale) return false;
            s_norm = std::max({s_norm, std::abs(S[si + sj * sp]), std::abs(S[sj + si * sp])});
        }
    }

    const double asym_tol = std::max(1e-8, 1e3 * rtol) * s_norm;
    for (int j = 0; j < p; ++j) {
        const std::size_t sj = static_cast<std::size_t>(j);
        for (int i = j + 1; i < p; ++i) {
            const std::size_t si = static_cast<std::size_t>(i);
            const double sij = S[si + sj * sp];
            const double sji = S[sj + si * sp];
            if (std::abs(sij - sji) > asym_tol) return false;
            const double avg = 0.5 * (sij + sji);
            S[si + sj * sp] = avg;
            S[sj + si * sp] = avg;
        }
    }
    return true;
}

bool SchurSolver::solve_inv(const double *A, double *inv, int n) {
    if (n <= 0 || !A || !inv) return false;
    const std::size_t nn = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(n), "solve_inv");
    if (!check_spd_raw(A, n)) return false;
    ensure_vec(buf_Hzz_, nn);
    std::copy_n(A, nn, buf_Hzz_.data());
    Eigen::Map<Eigen::MatrixXd> A_mat(buf_Hzz_.data(), n, n);
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(A_mat);
    if (llt.info() != Eigen::Success) return false;
    for (int i = 0; i < n; ++i) {
        const double dii = A_mat(i, i);
        if (!std::isfinite(dii) || dii <= 0.0) return false;
    }
    Eigen::Map<Eigen::MatrixXd> inv_mat(inv, n, n);
    inv_mat.setIdentity();
    llt.solveInPlace(inv_mat);
    return all_finite(inv, nn);
}

bool SchurSolver::solve_spd(const double *A, const double *B, double *X, int n, int nrhs) {
    if (n <= 0 || nrhs <= 0 || !A || !B || !X) return false;
    const std::size_t nn = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(n), "solve_spd");
    const std::size_t nrhs_len = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(nrhs), "solve_spd");
    if (!check_spd_raw(A, n) || !all_finite(B, nrhs_len)) return false;
    ensure_vec(buf_Hzz_, nn);
    std::copy_n(A, nn, buf_Hzz_.data());
    Eigen::Map<Eigen::MatrixXd> A_mat(buf_Hzz_.data(), n, n);
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(A_mat);
    if (llt.info() != Eigen::Success) return false;
    for (int i = 0; i < n; ++i) {
        const double dii = A_mat(i, i);
        if (!std::isfinite(dii) || dii <= 0.0) return false;
    }
    if (X != B) std::copy_n(B, nrhs_len, X);
    Eigen::Map<Eigen::MatrixXd> X_mat(X, n, nrhs);
    llt.solveInPlace(X_mat);
    return all_finite(X, nrhs_len);
}

bool SchurSolver::solve_gesv(const double *A, const double *B, double *X, int n, int nrhs) {
    if (n <= 0 || nrhs <= 0 || !A || !B || !X) return false;
    const std::size_t nn = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(n), "solve_gesv");
    const std::size_t nrhs_len = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(nrhs), "solve_gesv");
    if (!all_finite(A, nn) || !all_finite(B, nrhs_len)) return false;

    if (lu_mat_.rows() != n || lu_mat_.cols() != n) lu_mat_.resize(n, n);
    std::copy_n(A, nn, lu_mat_.data());
    lu_work_.compute(lu_mat_);
    const auto &lu_raw = lu_work_.matrixLU();
    for (int i = 0; i < n; ++i) {
        const double uii = lu_raw(i, i);
        if (!std::isfinite(uii) || uii == 0.0) return false;
    }
    if (X == B) {
        ensure_vec(buf_P1_, nrhs_len);
        std::copy_n(B, nrhs_len, buf_P1_.data());
        Eigen::Map<const Eigen::MatrixXd> B_copy(buf_P1_.data(), n, nrhs);
        Eigen::Map<Eigen::MatrixXd> X_mat(X, n, nrhs);
        X_mat.noalias() = lu_work_.solve(B_copy);
    } else {
        Eigen::Map<const Eigen::MatrixXd> B_mat(B, n, nrhs);
        Eigen::Map<Eigen::MatrixXd> X_mat(X, n, nrhs);
        X_mat.noalias() = lu_work_.solve(B_mat);
    }
    return all_finite(X, nrhs_len);
}

bool SchurSolver::solve_gesv_inv(const double *A, double *inv, int n) {
    if (n <= 0 || !A || !inv) return false;
    if (n == 1) {
        if (!std::isfinite(A[0]) || A[0] == 0.0) return false;
        inv[0] = 1.0 / A[0];
        return std::isfinite(inv[0]);
    }
    const std::size_t nn = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(n), "solve_gesv_inv");
    if (!all_finite(A, nn)) return false;
    if (lu_mat_.rows() != n || lu_mat_.cols() != n) lu_mat_.resize(n, n);
    std::copy_n(A, nn, lu_mat_.data());
    lu_work_.compute(lu_mat_);
    const auto &lu_raw = lu_work_.matrixLU();
    for (int i = 0; i < n; ++i) {
        const double uii = lu_raw(i, i);
        if (!std::isfinite(uii) || uii == 0.0) return false;
    }
    Eigen::Map<Eigen::MatrixXd> inv_mat(inv, n, n);
    inv_mat.setIdentity();
    ensure_vec(buf_P1_, nn);
    std::copy_n(inv, nn, buf_P1_.data());
    Eigen::Map<const Eigen::MatrixXd> I_mat(buf_P1_.data(), n, n);
    inv_mat.noalias() = lu_work_.solve(I_mat);
    return all_finite(inv, nn);
}

bool SchurSolver::lognormal_inverse_logdet(
    const double *H, int p, int Q,
    const double *Dinv_in,
    double *Hinv_out,
    double *Dinv_out,
    double *logdet_out
) {
    if (p <= 0 || Q <= 0 || !H || !Hinv_out) return false;
    if (p > INT_MAX - Q) throw std::overflow_error("Dimension overflow in lognormal_inverse_logdet");
    const int k = p + Q;
    const std::size_t pp = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(p), "lognormal_inverse_logdet");
    const std::size_t pq = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(Q), "lognormal_inverse_logdet");
    const std::size_t qq = checked_mul_size(static_cast<std::size_t>(Q), static_cast<std::size_t>(Q), "lognormal_inverse_logdet");

    if (logdet_out != nullptr && Dinv_in != nullptr) return false;
    if (Dinv_in != nullptr) {
        Eigen::Map<const Eigen::MatrixXd> Dinv_in_map(Dinv_in, Q, Q);
        if (!Dinv_in_map.allFinite()) return false;
    }

    ensure_vec(buf_Hxx_, pp);
    ensure_vec(buf_Hxz_, pq);
    ensure_vec(buf_Hzz_, qq);
    if (!Dinv_out) ensure_vec(buf_Dinv_, qq);
    ensure_vec(buf_BD_, pq);
    ensure_vec(buf_S_, pp);
    ensure_vec(buf_Sinv_, pp);
    ensure_vec(buf_top_, pq);
    ensure_vec(buf_bot_, qq);

    double *H_xx = buf_Hxx_.data();
    double *H_xz = buf_Hxz_.data();
    double *H_zz = buf_Hzz_.data();
    double *Dinv = Dinv_out ? Dinv_out : buf_Dinv_.data();

    Eigen::Map<const Eigen::MatrixXd> H_map(H, k, k);
    Eigen::Map<Eigen::MatrixXd> Hxx_map(H_xx, p, p);
    Eigen::Map<Eigen::MatrixXd> Hxz_map(H_xz, p, Q);
    Eigen::Map<Eigen::MatrixXd> Hzz_map(H_zz, Q, Q);

    Hxx_map = H_map.topLeftCorner(p, p);
    Hxz_map = H_map.topRightCorner(p, Q);
    Hzz_map = H_map.bottomRightCorner(Q, Q);

    if (!Hxx_map.allFinite() || !Hxz_map.allFinite() || !Hzz_map.allFinite() ||
        !H_map.bottomLeftCorner(Q, p).allFinite()) {
        return false;
    }

    for (int j = 0; j < p; ++j) {
        for (int i = j + 1; i < p; ++i) {
            const double aij = Hxx_map(i, j);
            const double aji = Hxx_map(j, i);
            const double scale = std::max({1.0, std::abs(aij), std::abs(aji)});
            if (std::abs(aij - aji) > 1e-10 * scale) return false;
        }
    }

    for (int c = 0; c < Q; ++c) {
        for (int i = 0; i < p; ++i) {
            const double aij = Hxz_map(i, c);
            const double aji = H_map(p + c, i);
            const double scale = std::max({1.0, std::abs(aij), std::abs(aji)});
            if (std::abs(aij - aji) > 1e-10 * scale) return false;
        }
    }

    double logdet_zz = 0.0;
    double logdet_S = 0.0;
    if (Dinv_in == nullptr) {
        for (int j = 0; j < Q; ++j) {
            if (Hzz_map(j, j) <= 0.0) return false;
            for (int i = j + 1; i < Q; ++i) {
                const double aij = Hzz_map(i, j);
                const double aji = Hzz_map(j, i);
                const double scale = std::max({1.0, std::abs(aij), std::abs(aji)});
                if (std::abs(aij - aji) > 1e-10 * scale) return false;
            }
        }
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_zz(Hzz_map);
        if (llt_zz.info() != Eigen::Success) return false;
        for (int i = 0; i < Q; ++i) {
            const double dii = Hzz_map(i, i);
            if (!std::isfinite(dii) || dii <= 0.0) return false;
            logdet_zz += std::log(dii);
        }
        logdet_zz *= 2.0;
        Eigen::Map<Eigen::MatrixXd> Dinv_map(Dinv, Q, Q);
        if (Q <= 64) {
            Dinv_map.setIdentity();
            llt_zz.solveInPlace(Dinv_map);
        } else {
            // Invert lower-triangular L in-place in B = 48 blocks: L21 <- -(L22_inv * L21) * L11_inv.
            constexpr int kInvBlock = 48;
            const int n_blk = (Q + kInvBlock - 1) / kInvBlock;
            ensure_vec(buf_P1_, static_cast<std::size_t>(Q) * static_cast<std::size_t>(kInvBlock));
            for (int b = n_blk - 1; b >= 0; --b) {
                const int j0 = b * kInvBlock;
                const int bs = std::min(kInvBlock, Q - j0);
                const int rem = Q - (j0 + bs);
                for (int j = j0; j < j0 + bs; ++j) {
                    const double inv_jj = 1.0 / Hzz_map(j, j);
                    Hzz_map(j, j) = inv_jj;
                    const int tail_len = (j0 + bs) - 1 - j;
                    if (tail_len > 0) {
                        Hzz_map.col(j).segment(j + 1, tail_len) *= -inv_jj;
                        for (int k_col = j + 1; k_col < j0 + bs; ++k_col) {
                            const double x_kj = Hzz_map(k_col, j) / Hzz_map(k_col, k_col);
                            Hzz_map(k_col, j) = x_kj;
                            if (x_kj != 0.0) {
                                const int rem_in = (j0 + bs) - 1 - k_col;
                                if (rem_in > 0) {
                                    Hzz_map.col(j).segment(k_col + 1, rem_in).noalias() -=
                                        x_kj * Hzz_map.col(k_col).segment(k_col + 1, rem_in);
                                }
                            }
                        }
                    }
                }
                if (rem > 0) {
                    Eigen::Map<Eigen::MatrixXd> P_map(buf_P1_.data(), rem, bs);
                    auto L21 = Hzz_map.block(j0 + bs, j0, rem, bs);
                    auto L22_inv = Hzz_map.block(j0 + bs, j0 + bs, rem, rem);
                    auto L11_inv = Hzz_map.block(j0, j0, bs, bs);
                    P_map.noalias() = L22_inv.triangularView<Eigen::Lower>() * L21;
                    P_map *= -1.0;
                    L21.noalias() = P_map * L11_inv.triangularView<Eigen::Lower>();
                }
            }
            constexpr int kMulBlock = 48;
            double d11_buf[kMulBlock * kMulBlock];
            for (int j0 = 0; j0 < Q; j0 += kMulBlock) {
                const int bs = std::min(kMulBlock, Q - j0);
                const int rem = Q - (j0 + bs);
                auto L11 = Hzz_map.block(j0, j0, bs, bs);
                Eigen::Map<Eigen::MatrixXd> L11_tr(buf_P1_.data(), bs, bs);
                L11_tr.setZero();
                L11_tr.triangularView<Eigen::Lower>() = L11;
                Eigen::Map<Eigen::MatrixXd> P11(d11_buf, bs, bs);
                P11.noalias() = L11_tr.transpose() * L11_tr;
                if (rem > 0) {
                    auto L21 = Hzz_map.block(j0 + bs, j0, rem, bs);
                    auto L22 = Hzz_map.block(j0 + bs, j0 + bs, rem, rem);
                    P11.noalias() += L21.transpose() * L21;
                    Eigen::Map<Eigen::MatrixXd> P21(buf_P1_.data(), rem, bs);
                    P21.noalias() = L22.triangularView<Eigen::Lower>().transpose() * L21;
                    L21 = P21;
                }
                L11 = P11;
            }
            Dinv_map.triangularView<Eigen::Lower>() = Hzz_map;
            Dinv_map.triangularView<Eigen::StrictlyUpper>() = Hzz_map.triangularView<Eigen::StrictlyLower>().transpose();
        }
        if (!Dinv_map.allFinite()) return false;
    } else if (Dinv != Dinv_in) {
        std::copy_n(Dinv_in, qq, Dinv);
    }

    Eigen::Map<const Eigen::MatrixXd> Dinv_map(Dinv, Q, Q);
    Eigen::Map<Eigen::MatrixXd> BD_map(buf_BD_.data(), p, Q);
    Eigen::Map<Eigen::MatrixXd> S_map(buf_S_.data(), p, p);
    Eigen::Map<Eigen::MatrixXd> Si_map(buf_Sinv_.data(), p, p);
    Eigen::Map<Eigen::MatrixXd> top_map(buf_top_.data(), p, Q);
    Eigen::Map<Eigen::MatrixXd> bot_map(buf_bot_.data(), Q, Q);

    BD_map.noalias() = Hxz_map * Dinv_map;
    S_map.noalias() = Hxx_map - BD_map * Hxz_map.transpose();

    if (!check_spd_raw(buf_S_.data(), p)) return false;
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
    if (llt_s.info() != Eigen::Success) return false;
    for (int i = 0; i < p; ++i) {
        const double dii = S_map(i, i);
        if (!std::isfinite(dii) || dii <= 0.0) return false;
        logdet_S += std::log(dii);
    }
    logdet_S *= 2.0;
    if (logdet_out) {
        const double ld = logdet_zz + logdet_S;
        if (!std::isfinite(ld)) return false;
        *logdet_out = ld;
    }

    Si_map.setIdentity();
    llt_s.solveInPlace(Si_map);
    if (!Si_map.allFinite()) return false;

    top_map.noalias() = -Si_map * BD_map;
    bot_map.noalias() = Dinv_map - BD_map.transpose() * top_map;
    if (!top_map.allFinite() || !bot_map.allFinite()) return false;

    Eigen::Map<Eigen::MatrixXd> Hinv_map(Hinv_out, k, k);
    Hinv_map.topLeftCorner(p, p) = Si_map;
    Hinv_map.topRightCorner(p, Q) = top_map;
    Hinv_map.bottomLeftCorner(Q, p) = top_map.transpose();
    Hinv_map.bottomRightCorner(Q, Q) = bot_map;
    return true;
}

bool SchurSolver::lognormal_inverse(
    const double *H, int p, int Q,
    const double *Dinv_in,
    double *Hinv_out,
    double *Dinv_out
) {
    return lognormal_inverse_logdet(H, p, Q, Dinv_in, Hinv_out, Dinv_out, nullptr);
}

bool SchurSolver::schur_solve_step(
    const double *H, int p, int Q,
    const double *Dinv_in,
    const double *rhs,
    double *step_out
) {
    if (p < 0 || Q < 0 || p > INT_MAX - Q) {
        throw std::overflow_error("Dimension overflow in schur_solve_step");
    }
    const int k = p + Q;
    if (k <= 0 || !H || !rhs || !step_out) return false;
    if (p <= 0 || Q <= 0) {
        return solve_spd(H, rhs, step_out, k, 1);
    }

    const std::size_t pp = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(p), "schur_solve_step");
    const std::size_t pq = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(Q), "schur_solve_step");
    const std::size_t qq = checked_mul_size(static_cast<std::size_t>(Q), static_cast<std::size_t>(Q), "schur_solve_step");
    const std::size_t qp1 = checked_mul_size(static_cast<std::size_t>(Q), static_cast<std::size_t>(p) + 1, "schur_solve_step");
    const std::size_t kk = checked_mul_size(static_cast<std::size_t>(k), static_cast<std::size_t>(k), "schur_solve_step");

    if (!all_finite(H, kk) || (Dinv_in != nullptr && !all_finite(Dinv_in, qq)) ||
        !all_finite(rhs, static_cast<std::size_t>(k))) {
        return false;
    }

    ensure_vec(buf_Hxx_, pp);
    ensure_vec(buf_Hxz_, pq);
    ensure_vec(buf_Wu_, qp1);
    if (Dinv_in == nullptr) ensure_vec(buf_Hzz_, qq);
    else ensure_vec(buf_Wsol_, qp1);
    ensure_vec(buf_S_, pp);
    ensure_vec(buf_rs_, static_cast<std::size_t>(p));
    ensure_vec(buf_sx_, static_cast<std::size_t>(p));

    Eigen::Map<const Eigen::MatrixXd> H_map(H, k, k);
    Eigen::Map<Eigen::MatrixXd> Hxx_map(buf_Hxx_.data(), p, p);
    Eigen::Map<Eigen::MatrixXd> Hxz_map(buf_Hxz_.data(), p, Q);
    Eigen::Map<Eigen::MatrixXd> Wu_map(buf_Wu_.data(), Q, p + 1);

    Hxx_map = H_map.topLeftCorner(p, p);
    Hxz_map = H_map.topRightCorner(p, Q);
    Wu_map.leftCols(p) = H_map.bottomLeftCorner(Q, p);
    Wu_map.col(p) = Eigen::Map<const Eigen::VectorXd>(rhs + p, Q);

    double *sol_ptr = nullptr;
    if (Dinv_in == nullptr) {
        Eigen::Map<Eigen::MatrixXd> Hzz_map(buf_Hzz_.data(), Q, Q);
        Hzz_map = H_map.bottomRightCorner(Q, Q);
        if (!check_spd_raw(buf_Hzz_.data(), Q)) return false;
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_zz(Hzz_map);
        if (llt_zz.info() != Eigen::Success) return false;
        for (int i = 0; i < Q; ++i) {
            if (!std::isfinite(Hzz_map(i, i)) || Hzz_map(i, i) <= 0.0) return false;
        }
        llt_zz.solveInPlace(Wu_map);
        sol_ptr = buf_Wu_.data();
    } else {
        Eigen::Map<const Eigen::MatrixXd> Dinv_map(Dinv_in, Q, Q);
        Eigen::Map<Eigen::MatrixXd> Wsol_map(buf_Wsol_.data(), Q, p + 1);
        Wsol_map.noalias() = Dinv_map * Wu_map;
        sol_ptr = buf_Wsol_.data();
    }

    Eigen::Map<const Eigen::MatrixXd> W_map(sol_ptr, Q, p);
    Eigen::Map<const Eigen::VectorXd> uz_map(sol_ptr + pq, Q);
    Eigen::Map<Eigen::MatrixXd> S_map(buf_S_.data(), p, p);
    Eigen::Map<Eigen::VectorXd> rs_map(buf_rs_.data(), p);
    Eigen::Map<Eigen::VectorXd> sx_map(buf_sx_.data(), p);

    S_map.noalias() = Hxx_map - Hxz_map * W_map;
    rs_map = Eigen::Map<const Eigen::VectorXd>(rhs, p);
    rs_map.noalias() -= Hxz_map * uz_map;

    if (!solve_spd(buf_S_.data(), buf_rs_.data(), buf_sx_.data(), p, 1)) return false;

    std::copy_n(buf_sx_.data(), p, step_out);
    Eigen::Map<Eigen::VectorXd> sz_out(step_out + p, Q);
    sz_out.noalias() = uz_map - W_map * sx_map;
    return sz_out.allFinite();
}

bool SchurSolver::scaled_eval(
    int p, int Q,
    const double *H0,
    const double *d_diag,
    const double *rhs,
    double pi_const,
    double *Hinv_out,
    double *H22_inv_out,
    double *step_out,
    double *logdet_W_out,
    double *logdet_S2pi_out,
    double *R_diag_out
) {
    return scaled_eval_winv(
        p, Q, H0, d_diag, rhs, pi_const,
        Hinv_out, H22_inv_out, step_out, logdet_W_out, logdet_S2pi_out, R_diag_out,
        nullptr, nullptr
    );
}

bool SchurSolver::scaled_eval_winv(
    int p, int Q,
    const double *H0,
    const double *d_diag,
    const double *rhs,
    double pi_const,
    double *Hinv_out,
    double *H22_inv_out,
    double *step_out,
    double *logdet_W_out,
    double *logdet_S2pi_out,
    double *R_diag_out,
    const double *W_inv_in,
    double *W_inv_out
) {
    if (p < 0 || Q < 0 || p > INT_MAX - Q) return false;
    const int k = p + Q;
    const std::size_t kk_len = checked_mul_size(static_cast<std::size_t>(k), static_cast<std::size_t>(k), "scaled_eval");
    const std::size_t qq_len = checked_mul_size(static_cast<std::size_t>(Q), static_cast<std::size_t>(Q), "scaled_eval");
    const std::size_t pp_len = checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(p), "scaled_eval");

    if ((kk_len > 0 && (!H0 || !all_finite(H0, kk_len))) ||
        (Q > 0 && (!d_diag || !all_finite(d_diag, static_cast<std::size_t>(Q)))) ||
        (rhs && k > 0 && !all_finite(rhs, static_cast<std::size_t>(k)))) {
        return false;
    }

    int Q_act = 0;
    for (int r = 0; r < Q; ++r) {
        if (d_diag[r] > 0.0) ++Q_act;
    }

    if (Hinv_out && kk_len > 0) std::fill_n(Hinv_out, kk_len, 0.0);
    if (H22_inv_out && qq_len > 0) std::fill_n(H22_inv_out, qq_len, 0.0);
    if (step_out && k > 0) std::fill_n(step_out, static_cast<std::size_t>(k), 0.0);
    if (R_diag_out && Q > 0) std::fill_n(R_diag_out, static_cast<std::size_t>(Q), 0.0);
    if (logdet_W_out) *logdet_W_out = 0.0;
    if (logdet_S2pi_out) *logdet_S2pi_out = 0.0;
    if (k == 0) return true;

    const std::size_t qa = static_cast<std::size_t>(Q_act);
    const std::size_t qa2 = qa * qa;
    const std::size_t qap = qa * static_cast<std::size_t>(p);

    if (Q_act > 0) {
        ensure_ivec(buf_act_, qa);
        ensure_vec(buf_sd_, qa);
        ensure_vec(buf_H0sc_, qa2);
        ensure_vec(buf_W_, qa2);
        ensure_vec(buf_Winv_, qa2);
        if (p > 0) {
            ensure_vec(buf_Bsc_, qap);
            ensure_vec(buf_WBsc_, qap);
            if (Hinv_out || R_diag_out) {
                ensure_vec(buf_Kbp_, qap);
                ensure_vec(buf_Adj_, qa2);
            }
        }
        if (rhs && step_out) {
            ensure_vec(buf_rhs_sc_, qa);
            ensure_vec(buf_vtmp_, qa);
        }
    }
    if (p > 0) {
        ensure_vec(buf_S_, pp_len);
        ensure_vec(buf_Sinv_, pp_len);
        if (logdet_S2pi_out) ensure_vec(buf_S2pi_, pp_len);
        if (rhs && step_out) {
            ensure_vec(buf_rhs_b_, static_cast<std::size_t>(p));
            ensure_vec(buf_step_b_, static_cast<std::size_t>(p));
        }
    }

    int *act = buf_act_.data();
    double *sd = buf_sd_.data();
    double *H0_sc = buf_H0sc_.data();
    double *W = buf_W_.data();
    double *W_inv = buf_Winv_.data();
    double *B_sc = buf_Bsc_.data();
    double *WB_sc = buf_WBsc_.data();
    double *S_bb = buf_S_.data();
    double *S_inv = buf_Sinv_.data();
    double *S_2pi = buf_S2pi_.data();
    double *K_bp = buf_Kbp_.data();
    double *Adj = buf_Adj_.data();

    bool ok = true;
    if (Q_act > 0) {
        int a_idx = 0;
        for (int r = 0; r < Q; ++r) {
            if (d_diag[r] > 0.0) {
                act[a_idx] = r;
                sd[a_idx] = std::sqrt(d_diag[r]);
                ++a_idx;
            }
        }
        if (W_inv_in != nullptr && !logdet_W_out && !R_diag_out) {
            if (!all_finite(W_inv_in, qa2)) ok = false;
            else std::copy_n(W_inv_in, qa2, W_inv);
        } else {
            for (int b = 0; b < Q_act; ++b) {
                const int cb = p + act[b];
                const double sdb = sd[b];
                for (int a = 0; a < Q_act; ++a) {
                    const double h_ab = sd[a] * H0[static_cast<std::size_t>(p + act[a]) + static_cast<std::size_t>(cb) * static_cast<std::size_t>(k)] * sdb;
                    H0_sc[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * qa] = h_ab;
                    W[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * qa] = ((a == b) ? 1.0 : 0.0) + h_ab;
                }
            }
            if (W_inv_in != nullptr) {
                if (!all_finite(W_inv_in, qa2)) {
                    ok = false;
                } else {
                    std::copy_n(W_inv_in, qa2, W_inv);
                    if (logdet_W_out) {
                        *logdet_W_out = logdet_spd(W, Q_act, 0, 0.0, 0, 0.0);
                        if (!std::isfinite(*logdet_W_out)) ok = false;
                    }
                }
            } else {
                if (!check_spd_raw(W, Q_act)) {
                    ok = false;
                } else {
                    ensure_vec(buf_Hzz_, qa2);
                    std::copy_n(W, qa2, buf_Hzz_.data());
                    Eigen::Map<Eigen::MatrixXd> W_chol(buf_Hzz_.data(), Q_act, Q_act);
                    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_w(W_chol);
                    if (llt_w.info() != Eigen::Success) {
                        ok = false;
                    } else {
                        double ld = 0.0;
                        for (int i = 0; i < Q_act; ++i) {
                            const double dii = W_chol(i, i);
                            if (!std::isfinite(dii) || dii <= 0.0) { ok = false; break; }
                            ld += std::log(dii);
                        }
                        if (ok) {
                            if (logdet_W_out) *logdet_W_out = 2.0 * ld;
                            Eigen::Map<Eigen::MatrixXd> Winv_map(W_inv, Q_act, Q_act);
                            Winv_map.setIdentity();
                            llt_w.solveInPlace(Winv_map);
                            if (!all_finite(W_inv, qa2)) ok = false;
                        }
                    }
                }
            }
        }
        if (ok && W_inv_out) std::copy_n(W_inv, qa2, W_inv_out);
        if (ok && H22_inv_out) {
            for (int b = 0; b < Q_act; ++b) {
                const int cb = act[b];
                const double sdb = sd[b];
                for (int a = 0; a < Q_act; ++a) {
                    H22_inv_out[static_cast<std::size_t>(act[a]) + static_cast<std::size_t>(cb) * static_cast<std::size_t>(Q)] =
                        sd[a] * W_inv[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * qa] * sdb;
                }
            }
        }
    }

    if (ok && p > 0) {
        Eigen::Map<const Eigen::MatrixXd> H0_map(H0, k, k);
        Eigen::Map<Eigen::MatrixXd> S_map(S_bb, p, p);
        S_map = H0_map.topLeftCorner(p, p);

        if (Q_act > 0) {
            for (int j = 0; j < p; ++j) {
                for (int a = 0; a < Q_act; ++a) {
                    B_sc[static_cast<std::size_t>(a) + static_cast<std::size_t>(j) * qa] =
                        sd[a] * H0[static_cast<std::size_t>(p + act[a]) + static_cast<std::size_t>(j) * static_cast<std::size_t>(k)];
                }
            }
            Eigen::Map<const Eigen::MatrixXd> Winv_map(W_inv, Q_act, Q_act);
            Eigen::Map<const Eigen::MatrixXd> Bsc_map(B_sc, Q_act, p);
            Eigen::Map<Eigen::MatrixXd> WBsc_map(WB_sc, Q_act, p);
            WBsc_map.noalias() = Winv_map * Bsc_map;
            S_map.noalias() -= Bsc_map.transpose() * WBsc_map;
        }
        ok = solve_inv(S_bb, S_inv, p);
        if (ok && logdet_S2pi_out) {
            const double inv_2pi = 1.0 / (2.0 * pi_const);
            for (std::size_t idx = 0; idx < pp_len; ++idx) S_2pi[idx] = S_bb[idx] * inv_2pi;
            *logdet_S2pi_out = logdet_spd(S_2pi, p, 0, 0.0, 0, 0.0);
            if (!std::isfinite(*logdet_S2pi_out)) ok = false;
        }
    }

    if (ok && step_out && rhs) {
        double *rhs_sc = buf_rhs_sc_.data();
        double *vtmp = buf_vtmp_.data();
        if (Q_act > 0) {
            for (int a = 0; a < Q_act; ++a) rhs_sc[a] = sd[a] * rhs[p + act[a]];
            Eigen::Map<const Eigen::MatrixXd> Winv_map(W_inv, Q_act, Q_act);
            Eigen::Map<const Eigen::VectorXd> rsc_map(rhs_sc, Q_act);
            Eigen::Map<Eigen::VectorXd> vtmp_map(vtmp, Q_act);
            vtmp_map.noalias() = Winv_map * rsc_map;
        }
        if (p > 0) {
            double *rhs_b = buf_rhs_b_.data();
            double *step_b = buf_step_b_.data();
            std::copy_n(rhs, p, rhs_b);
            Eigen::Map<Eigen::VectorXd> rb_map(rhs_b, p);
            if (Q_act > 0) {
                Eigen::Map<const Eigen::MatrixXd> Bsc_map(B_sc, Q_act, p);
                Eigen::Map<const Eigen::VectorXd> vtmp_map(vtmp, Q_act);
                rb_map.noalias() -= Bsc_map.transpose() * vtmp_map;
            }
            Eigen::Map<const Eigen::MatrixXd> Sinv_map(S_inv, p, p);
            Eigen::Map<Eigen::VectorXd> sb_map(step_b, p);
            sb_map.noalias() = Sinv_map * rb_map;
            std::copy_n(step_b, p, step_out);
            if (Q_act > 0) {
                Eigen::Map<const Eigen::MatrixXd> WBsc_map(WB_sc, Q_act, p);
                Eigen::Map<Eigen::VectorXd> vtmp_map(vtmp, Q_act);
                vtmp_map.noalias() -= WBsc_map * sb_map;
            }
        }
        for (int a = 0; a < Q_act; ++a) {
            step_out[p + act[a]] = sd[a] * vtmp[a];
        }
    }

    if (ok && (Hinv_out || R_diag_out)) {
        if (Q_act > 0 && p > 0) {
            Eigen::Map<const Eigen::MatrixXd> Sinv_map(S_inv, p, p);
            Eigen::Map<const Eigen::MatrixXd> WBsc_map(WB_sc, Q_act, p);
            Eigen::Map<Eigen::MatrixXd> Kbp_map(K_bp, p, Q_act);
            Eigen::Map<Eigen::MatrixXd> Adj_map(Adj, Q_act, Q_act);
            Kbp_map.noalias() = Sinv_map * WBsc_map.transpose();
            Adj_map.noalias() = WBsc_map * Kbp_map;
        }
        if (Hinv_out) {
            if (p > 0) {
                for (int j = 0; j < p; ++j) {
                    std::copy_n(S_inv + static_cast<std::size_t>(j) * static_cast<std::size_t>(p),
                                p, Hinv_out + static_cast<std::size_t>(j) * static_cast<std::size_t>(k));
                }
            }
            if (Q_act > 0) {
                if (p > 0) {
                    for (int b = 0; b < Q_act; ++b) {
                        const int col_r = p + act[b];
                        const double sdb = sd[b];
                        for (int j = 0; j < p; ++j) {
                            const double val = -K_bp[static_cast<std::size_t>(j) + static_cast<std::size_t>(b) * static_cast<std::size_t>(p)] * sdb;
                            Hinv_out[static_cast<std::size_t>(j) + static_cast<std::size_t>(col_r) * static_cast<std::size_t>(k)] = val;
                            Hinv_out[static_cast<std::size_t>(col_r) + static_cast<std::size_t>(j) * static_cast<std::size_t>(k)] = val;
                        }
                    }
                }
                for (int b = 0; b < Q_act; ++b) {
                    const int col_r = p + act[b];
                    const double sdb = sd[b];
                    for (int a = 0; a < Q_act; ++a) {
                        const double w_plus = W_inv[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * qa] +
                            ((p > 0) ? Adj[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * qa] : 0.0);
                        Hinv_out[static_cast<std::size_t>(p + act[a]) + static_cast<std::size_t>(col_r) * static_cast<std::size_t>(k)] =
                            sd[a] * w_plus * sdb;
                    }
                }
            }
        }
        if (R_diag_out && Q_act > 0) {
            for (int a = 0; a < Q_act; ++a) {
                DoubleDouble wh{};
                for (int c = 0; c < Q_act; ++c) {
                    wh.add(W_inv[static_cast<std::size_t>(a) + static_cast<std::size_t>(c) * qa] *
                           H0_sc[static_cast<std::size_t>(c) + static_cast<std::size_t>(a) * qa]);
                }
                const double sub_p = (p > 0) ? Adj[static_cast<std::size_t>(a) + static_cast<std::size_t>(a) * qa] : 0.0;
                wh.add(-sub_p);
                R_diag_out[act[a]] = wh.to_double();
            }
        }
    }

    return ok;
}

double SchurSolver::trace_ab(const double *A, const double *B, int n) {
    DoubleDouble s{};
    for (int j = 0; j < n; ++j) {
        const std::size_t jn = static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
        for (int i = 0; i < n; ++i) {
            s.add(A[static_cast<std::size_t>(i) + jn] * B[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * static_cast<std::size_t>(n)]);
        }
    }
    return s.to_double();
}

double SchurSolver::trace_hinv_hd_prod(
    const double *Hinv,
    const double *Hd1,
    const double *Hd2,
    int k
) {
    if (k <= 0 || !Hinv || !Hd1 || !Hd2) return 0.0;
    const std::size_t kk = checked_mul_size(static_cast<std::size_t>(k), static_cast<std::size_t>(k), "trace_hinv_hd_prod");
    const bool same = (Hd1 == Hd2);

    ensure_ivec(buf_mask1_, static_cast<std::size_t>(k));
    ensure_ivec(buf_idx1_, static_cast<std::size_t>(k));
    std::fill_n(buf_mask1_.begin(), static_cast<std::size_t>(k), 0);
    if (!same) {
        ensure_ivec(buf_mask2_, static_cast<std::size_t>(k));
        ensure_ivec(buf_idx2_, static_cast<std::size_t>(k));
        std::fill_n(buf_mask2_.begin(), static_cast<std::size_t>(k), 0);
    }

    int *mask1 = buf_mask1_.data();
    int *mask2 = same ? mask1 : buf_mask2_.data();
    int *idx1 = buf_idx1_.data();
    int *idx2 = same ? idx1 : buf_idx2_.data();

    for (int c = 0; c < k; ++c) {
        const double *col = Hd1 + static_cast<std::size_t>(c) * static_cast<std::size_t>(k);
        for (int r = 0; r < k; ++r) {
            if (col[r] != 0.0) {
                mask1[c] = 1;
                mask1[r] = 1;
            }
        }
    }
    int n1 = 0;
    for (int i = 0; i < k; ++i) {
        if (mask1[i]) idx1[n1++] = i;
    }
    if (n1 == 0) return 0.0;

    int n2 = n1;
    if (!same) {
        for (int c = 0; c < k; ++c) {
            const double *col = Hd2 + static_cast<std::size_t>(c) * static_cast<std::size_t>(k);
            for (int r = 0; r < k; ++r) {
                if (col[r] != 0.0) {
                    mask2[c] = 1;
                    mask2[r] = 1;
                }
            }
        }
        n2 = 0;
        for (int i = 0; i < k; ++i) {
            if (mask2[i]) idx2[n2++] = i;
        }
        if (n2 == 0) return 0.0;
    }

    if (n1 <= (3 * k) / 4 || n2 <= (3 * k) / 4) {
        const std::size_t n21 = static_cast<std::size_t>(n2) * static_cast<std::size_t>(n1);
        const std::size_t n11 = static_cast<std::size_t>(n1) * static_cast<std::size_t>(n1);
        ensure_vec(buf_H21_, n21);
        ensure_vec(buf_Hd1s_, n11);
        ensure_vec(buf_P1_, n21);

        for (int j = 0; j < n1; ++j) {
            const int cj = idx1[j];
            const double *hcol = Hinv + static_cast<std::size_t>(cj) * static_cast<std::size_t>(k);
            const double *dcol = Hd1 + static_cast<std::size_t>(cj) * static_cast<std::size_t>(k);
            double *h_dst = buf_H21_.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n2);
            double *d_dst = buf_Hd1s_.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n1);
            for (int i = 0; i < n2; ++i) h_dst[i] = hcol[idx2[i]];
            for (int i = 0; i < n1; ++i) d_dst[i] = dcol[idx1[i]];
        }
        Eigen::Map<const Eigen::MatrixXd> H21_map(buf_H21_.data(), n2, n1);
        Eigen::Map<const Eigen::MatrixXd> Hd1s_map(buf_Hd1s_.data(), n1, n1);
        Eigen::Map<Eigen::MatrixXd> P1_map(buf_P1_.data(), n2, n1);
        P1_map.noalias() = H21_map * Hd1s_map;

        if (same) {
            DoubleDouble s{};
            for (int j = 0; j < n1; ++j) {
                for (int i = 0; i < n1; ++i) {
                    s.add(P1_map(i, j) * P1_map(j, i));
                }
            }
            return s.to_double();
        }

        const std::size_t n22 = static_cast<std::size_t>(n2) * static_cast<std::size_t>(n2);
        ensure_vec(buf_H12_, n21);
        ensure_vec(buf_Hd2s_, n22);
        ensure_vec(buf_P2_, n21);
        for (int j = 0; j < n2; ++j) {
            const int cj = idx2[j];
            const double *hcol = Hinv + static_cast<std::size_t>(cj) * static_cast<std::size_t>(k);
            const double *dcol = Hd2 + static_cast<std::size_t>(cj) * static_cast<std::size_t>(k);
            double *h_dst = buf_H12_.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n1);
            double *d_dst = buf_Hd2s_.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n2);
            for (int i = 0; i < n1; ++i) h_dst[i] = hcol[idx1[i]];
            for (int i = 0; i < n2; ++i) d_dst[i] = dcol[idx2[i]];
        }
        Eigen::Map<const Eigen::MatrixXd> H12_map(buf_H12_.data(), n1, n2);
        Eigen::Map<const Eigen::MatrixXd> Hd2s_map(buf_Hd2s_.data(), n2, n2);
        Eigen::Map<Eigen::MatrixXd> P2_map(buf_P2_.data(), n1, n2);
        P2_map.noalias() = H12_map * Hd2s_map;

        DoubleDouble s{};
        for (int j = 0; j < n1; ++j) {
            for (int i = 0; i < n2; ++i) {
                s.add(P1_map(i, j) * P2_map(j, i));
            }
        }
        return s.to_double();
    }

    ensure_vec(buf_P1_, kk);
    if (!same) ensure_vec(buf_P2_, kk);
    ensure_vec(buf_col_sums_, static_cast<std::size_t>(k));

    const int nth = (k >= 64) ? fhl_omp_threads() : 1;
    symm_left(k, Hinv, Hd1, buf_P1_.data(), nth);
    if (!same) {
        symm_left(k, Hinv, Hd2, buf_P2_.data(), nth);
    }

    const double *P1 = buf_P1_.data();
    const double *P2 = same ? P1 : buf_P2_.data();
    double *col_sums = buf_col_sums_.data();

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (k >= 128 && nth > 1))
    for (int j = 0; j < k; ++j) {
        const std::size_t jk = static_cast<std::size_t>(j) * static_cast<std::size_t>(k);
        DoubleDouble cs{};
        for (int i = 0; i < k; ++i) {
            cs.add(P1[static_cast<std::size_t>(i) + jk] * P2[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * static_cast<std::size_t>(k)]);
        }
        col_sums[j] = cs.to_double();
    }

    DoubleDouble s_tot{};
    for (int j = 0; j < k; ++j) s_tot.add(col_sums[j]);
    return s_tot.to_double();
}

double SchurSolver::logdet_spd(
    const double *M, int n,
    int has_lower, double lower_clip,
    int has_upper, double upper_clip
) {
    if (n <= 0) return 0.0;
    if (!M) return NA_REAL;
    const std::size_t nn = checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(n), "logdet_spd");
    if (!all_finite(M, nn)) return NA_REAL;

    if (!has_lower && !has_upper) {
        if (!check_spd_raw(M, n)) return NA_REAL;
        ensure_vec(buf_Hzz_, nn);
        std::copy_n(M, nn, buf_Hzz_.data());
        Eigen::Map<Eigen::MatrixXd> M_mat(buf_Hzz_.data(), n, n);
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(M_mat);
        if (llt.info() != Eigen::Success) return NA_REAL;
        double sum_log = 0.0;
        for (int i = 0; i < n; ++i) {
            const double dii = M_mat(i, i);
            if (!std::isfinite(dii) || dii <= 0.0) return NA_REAL;
            sum_log += std::log(dii);
        }
        return 2.0 * sum_log;
    }

    Eigen::Map<const Eigen::MatrixXd> M_map(M, n, n);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(M_map);
    const auto &svals = svd.singularValues();
    double sum_log = 0.0;
    for (int i = 0; i < n; ++i) {
        double di = svals[i];
        if (has_lower && di < lower_clip) di = 1.0;
        if (has_upper && di > upper_clip) di = 1.0;
        if (!std::isfinite(di) || di <= 0.0) return NA_REAL;
        sum_log += std::log(di);
    }
    return sum_log;
}

void SchurSolver::symm_left(int r, const double *A, const double *B, double *C, int nth) {
    (void)nth;
    if (r <= 0 || !A || !B || !C) return;
    Eigen::Map<const Eigen::MatrixXd> A_mat(A, r, r);
    Eigen::Map<const Eigen::MatrixXd> B_mat(B, r, r);
    Eigen::Map<Eigen::MatrixXd> C_mat(C, r, r);

    constexpr int B_COL = 64;
    if (r >= 128) {
        const int n_panels = (r + B_COL - 1) / B_COL;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1))
        for (int pan = 0; pan < n_panels; ++pan) {
            const int j0 = pan * B_COL;
            const int len = std::min(B_COL, r - j0);
            C_mat.middleCols(j0, len).noalias() = A_mat.selfadjointView<Eigen::Upper>() * B_mat.middleCols(j0, len);
        }
    } else {
        C_mat.noalias() = A_mat.selfadjointView<Eigen::Upper>() * B_mat;
    }
}

bool SchurSolver::eval_exact_schur_inplace(
    int p, int Q,
    Eigen::MatrixXd &schur_buf,
    const double *H_bb,
    const double *H_bz,
    const double *rhs_b,
    const double *rhs_z,
    double *step_b_out,
    double *step_z_out,
    double *S_inv_out,
    double *logdet_out
) {
    if (p < 0 || Q < 0) return false;
    if (Q == 0) {
        if (p == 0) {
            if (logdet_out) *logdet_out = 0.0;
            return true;
        }
        if (!H_bb) return false;
        if (logdet_out) {
            const double ld = logdet_spd(H_bb, p);
            if (!std::isfinite(ld)) return false;
            *logdet_out = ld;
        }
        if (S_inv_out && !solve_inv(H_bb, S_inv_out, p)) return false;
        if (rhs_b && step_b_out && !solve_spd(H_bb, rhs_b, step_b_out, p, 1)) return false;
        return true;
    }

    if (schur_buf.rows() != Q || schur_buf.cols() != Q) return false;
    if (!check_spd_raw(schur_buf.data(), Q)) return false;

    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_zz(schur_buf);
    if (llt_zz.info() != Eigen::Success) return false;
    double logdet_zz = 0.0;
    for (int i = 0; i < Q; ++i) {
        const double dii = schur_buf(i, i);
        if (!std::isfinite(dii) || dii <= 0.0) return false;
        logdet_zz += std::log(dii);
    }
    logdet_zz *= 2.0;

    // Solve H_zz * [W_b | u_z] = [H_zb | rhs_z] using O(Q * (p + 1)) buffer (no extra Q^2).
    const int nrhs = p + (rhs_z ? 1 : 0);
    if (nrhs > 0) {
        ensure_vec(buf_Wu_, static_cast<std::size_t>(Q) * static_cast<std::size_t>(nrhs));
        Eigen::Map<Eigen::MatrixXd> Wu_map(buf_Wu_.data(), Q, nrhs);
        if (p > 0) {
            if (!H_bz) return false;
            Eigen::Map<const Eigen::MatrixXd> Hbz_map(H_bz, p, Q);
            Wu_map.leftCols(p) = Hbz_map.transpose();
        }
        if (rhs_z) {
            Wu_map.col(p) = Eigen::Map<const Eigen::VectorXd>(rhs_z, Q);
        }
        llt_zz.solveInPlace(Wu_map);
        if (!all_finite(buf_Wu_.data(), static_cast<std::size_t>(Q) * static_cast<std::size_t>(nrhs))) return false;
    }

    const std::size_t pp = static_cast<std::size_t>(p) * static_cast<std::size_t>(p);
    if (p > 0) {
        if (!H_bb) return false;
        ensure_vec(buf_S_, pp);
        ensure_vec(buf_Sinv_, pp);
        Eigen::Map<const Eigen::MatrixXd> Hbb_map(H_bb, p, p);
        Eigen::Map<const Eigen::MatrixXd> Hbz_map(H_bz, p, Q);
        Eigen::Map<const Eigen::MatrixXd> Wb_map(buf_Wu_.data(), Q, p);
        Eigen::Map<Eigen::MatrixXd> S_map(buf_S_.data(), p, p);
        S_map.noalias() = Hbb_map - Hbz_map * Wb_map;

        if (!check_spd_raw(buf_S_.data(), p)) return false;
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
        if (llt_s.info() != Eigen::Success) return false;
        double logdet_S = 0.0;
        for (int i = 0; i < p; ++i) {
            const double dii = S_map(i, i);
            if (!std::isfinite(dii) || dii <= 0.0) return false;
            logdet_S += std::log(dii);
        }
        logdet_S *= 2.0;
        if (logdet_out) {
            const double ld_tot = logdet_zz + logdet_S;
            if (!std::isfinite(ld_tot)) return false;
            *logdet_out = ld_tot;
        }

        Eigen::Map<Eigen::MatrixXd> Sinv_map(buf_Sinv_.data(), p, p);
        Sinv_map.setIdentity();
        llt_s.solveInPlace(Sinv_map);
        if (!all_finite(buf_Sinv_.data(), pp)) return false;
        if (S_inv_out) std::copy_n(buf_Sinv_.data(), pp, S_inv_out);

        if ((rhs_b || rhs_z) && (step_b_out || step_z_out)) {
            ensure_vec(buf_rs_, static_cast<std::size_t>(p));
            ensure_vec(buf_sx_, static_cast<std::size_t>(p));
            Eigen::Map<Eigen::VectorXd> rs_map(buf_rs_.data(), p);
            Eigen::Map<Eigen::VectorXd> sb_map(step_b_out ? step_b_out : buf_sx_.data(), p);
            if (rhs_b) {
                if (!all_finite(rhs_b, static_cast<std::size_t>(p))) return false;
                rs_map = Eigen::Map<const Eigen::VectorXd>(rhs_b, p);
            } else {
                rs_map.setZero();
            }
            if (rhs_z) {
                Eigen::Map<const Eigen::VectorXd> uz_map(buf_Wu_.data() + static_cast<std::size_t>(Q) * static_cast<std::size_t>(p), Q);
                rs_map.noalias() -= Hbz_map * uz_map;
            }
            sb_map.noalias() = Sinv_map * rs_map;
            if (!sb_map.allFinite()) return false;
            if (step_z_out) {
                Eigen::Map<Eigen::VectorXd> sz_map(step_z_out, Q);
                if (rhs_z) {
                    Eigen::Map<const Eigen::VectorXd> uz_map(buf_Wu_.data() + static_cast<std::size_t>(Q) * static_cast<std::size_t>(p), Q);
                    sz_map.noalias() = uz_map - Wb_map * sb_map;
                } else {
                    sz_map.noalias() = -(Wb_map * sb_map);
                }
                if (!sz_map.allFinite()) return false;
            }
        }
    } else {
        if (logdet_out) *logdet_out = logdet_zz;
        if (rhs_z && step_z_out) {
            std::copy_n(buf_Wu_.data(), Q, step_z_out);
        }
    }

    // Invert lower-triangular L in-place inside schur_buf:
    // Step 1: L <- L^{-1} (lower triangular, unit-stride column forward substitution)
    for (int j = 0; j < Q; ++j) {
        const double inv_jj = 1.0 / schur_buf(j, j);
        schur_buf(j, j) = inv_jj;
        const int tail_len = Q - 1 - j;
        if (tail_len > 0) {
            schur_buf.col(j).tail(tail_len) *= -inv_jj;
            for (int k = j + 1; k < Q; ++k) {
                const double x_kj = schur_buf(k, j) / schur_buf(k, k);
                schur_buf(k, j) = x_kj;
                if (x_kj != 0.0) {
                    const int rem = Q - 1 - k;
                    if (rem > 0) {
                        schur_buf.col(j).tail(rem).noalias() -= x_kj * schur_buf.col(k).tail(rem);
                    }
                }
            }
        }
    }
    // Step 2: H_zz^{-1} = L^{-T} * L^{-1} in-place in lower triangle of schur_buf
    for (int j = 0; j < Q; ++j) {
        for (int i = j; i < Q; ++i) {
            const int len = Q - i;
            schur_buf(i, j) = schur_buf.col(i).tail(len).dot(schur_buf.col(j).tail(len));
        }
    }

    // Step 3: Add Schur rank-p update W_b * S^{-1} * W_b^T in-place in lower triangle
    if (p > 0) {
        ensure_vec(buf_BD_, static_cast<std::size_t>(Q) * static_cast<std::size_t>(p));
        ensure_vec(buf_S2pi_, pp);
        std::copy_n(buf_Sinv_.data(), pp, buf_S2pi_.data());
        Eigen::Map<Eigen::MatrixXd> Sinv_chol(buf_S2pi_.data(), p, p);
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_sinv(Sinv_chol);
        if (llt_sinv.info() != Eigen::Success) return false;
        Eigen::Map<const Eigen::MatrixXd> Wb_map(buf_Wu_.data(), Q, p);
        Eigen::Map<Eigen::MatrixXd> WbL_map(buf_BD_.data(), Q, p);
        WbL_map.noalias() = Wb_map * Sinv_chol.triangularView<Eigen::Lower>();
        schur_buf.selfadjointView<Eigen::Lower>().rankUpdate(WbL_map, 1.0);
    }

    // Mirror lower -> upper
    schur_buf.triangularView<Eigen::StrictlyUpper>() = schur_buf.triangularView<Eigen::StrictlyLower>().transpose();
    return all_finite(schur_buf.data(), static_cast<std::size_t>(Q) * static_cast<std::size_t>(Q));
}

static void gemm_syrk_lower_16(Eigen::Ref<Eigen::MatrixXd> C, const Eigen::Ref<const Eigen::MatrixXd> &A) {
    const int n = static_cast<int>(C.rows());
    if (n <= 16) {
        C.selfadjointView<Eigen::Lower>().rankUpdate(A.transpose());
        return;
    }
    const int n1 = (n / 2) & ~7;
    const int n2 = n - n1;
    auto C11 = C.topLeftCorner(n1, n1);
    auto C21 = C.bottomLeftCorner(n2, n1);
    auto C22 = C.bottomRightCorner(n2, n2);
    auto A1 = A.leftCols(n1);
    auto A2 = A.rightCols(n2);
    gemm_syrk_lower_16(C11, A1);
    C21.noalias() += A2.transpose() * A1;
    gemm_syrk_lower_16(C22, A2);
}

static void rec_trmm_left_lower_16(const Eigen::Ref<const Eigen::MatrixXd> &L, Eigen::Ref<Eigen::MatrixXd> B, double *tmp) {
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    if (m <= 16 || n <= 16) {
        Eigen::Map<Eigen::MatrixXd> T(tmp, m, n);
        T.noalias() = L.triangularView<Eigen::Lower>() * B;
        B = T;
        return;
    }
    const int m1 = (m / 2) & ~7;
    const int m2 = m - m1;
    auto L11 = L.topLeftCorner(m1, m1);
    auto L21 = L.bottomLeftCorner(m2, m1);
    auto L22 = L.bottomRightCorner(m2, m2);
    auto B1 = B.topRows(m1);
    auto B2 = B.bottomRows(m2);
    rec_trmm_left_lower_16(L22, B2, tmp);
    B2.noalias() += L21 * B1;
    rec_trmm_left_lower_16(L11, B1, tmp);
}

static void rec_trmm_right_lower_16(Eigen::Ref<Eigen::MatrixXd> B, const Eigen::Ref<const Eigen::MatrixXd> &L, double *tmp) {
    const int m = static_cast<int>(B.rows());
    const int n = static_cast<int>(L.rows());
    if (m <= 16 || n <= 16) {
        Eigen::Map<Eigen::MatrixXd> T(tmp, m, n);
        T.noalias() = B * L.triangularView<Eigen::Lower>();
        B = T;
        return;
    }
    const int n1 = (n / 2) & ~7;
    const int n2 = n - n1;
    auto L11 = L.topLeftCorner(n1, n1);
    auto L21 = L.bottomLeftCorner(n2, n1);
    auto L22 = L.bottomRightCorner(n2, n2);
    auto B1 = B.leftCols(n1);
    auto B2 = B.rightCols(n2);
    rec_trmm_right_lower_16(B1, L11, tmp);
    B1.noalias() += B2 * L21;
    rec_trmm_right_lower_16(B2, L22, tmp);
}

static void rec_trmm_left_lowerT_16(const Eigen::Ref<const Eigen::MatrixXd> &L, Eigen::Ref<Eigen::MatrixXd> B, double *tmp) {
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    if (m <= 16 || n <= 16) {
        Eigen::Map<Eigen::MatrixXd> T(tmp, m, n);
        T.noalias() = L.triangularView<Eigen::Lower>().transpose() * B;
        B = T;
        return;
    }
    const int m1 = (m / 2) & ~7;
    const int m2 = m - m1;
    auto L11 = L.topLeftCorner(m1, m1);
    auto L21 = L.bottomLeftCorner(m2, m1);
    auto L22 = L.bottomRightCorner(m2, m2);
    auto B1 = B.topRows(m1);
    auto B2 = B.bottomRows(m2);
    rec_trmm_left_lowerT_16(L11, B1, tmp);
    B1.noalias() += L21.transpose() * B2;
    rec_trmm_left_lowerT_16(L22, B2, tmp);
}

bool SchurSolver::chol_inplace(Eigen::Ref<Eigen::MatrixXd> A) {
    if (A.rows() != A.cols()) return false;
    const int n = static_cast<int>(A.rows());
    if (n <= 32) {
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(A);
        if (llt.info() != Eigen::Success) return false;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(A(i, i)) || A(i, i) <= 0.0) return false;
        }
        return true;
    }
    const int n1 = (n / 2) & ~7;
    const int n2 = n - n1;
    auto A11 = A.topLeftCorner(n1, n1);
    auto A21 = A.bottomLeftCorner(n2, n1);
    auto A22 = A.bottomRightCorner(n2, n2);
    if (!chol_inplace(A11)) return false;
    A11.triangularView<Eigen::Lower>().transpose().solveInPlace<Eigen::OnTheRight>(A21);
    if (n2 <= 32) {
        A22.selfadjointView<Eigen::Lower>().rankUpdate(A21, -1.0);
    } else {
        const int m1 = (n2 / 2) & ~7;
        const int m2 = n2 - m1;
        auto B1 = A21.topRows(m1);
        auto B2 = A21.bottomRows(m2);
        auto D11 = A22.topLeftCorner(m1, m1);
        auto D21 = A22.bottomLeftCorner(m2, m1);
        auto D22 = A22.bottomRightCorner(m2, m2);
        D11.selfadjointView<Eigen::Lower>().rankUpdate(B1, -1.0);
        D21.noalias() -= B2 * B1.transpose();
        D22.selfadjointView<Eigen::Lower>().rankUpdate(B2, -1.0);
    }
    return chol_inplace(A22);
}

static void rec_trtri_inplace_impl(Eigen::Ref<Eigen::MatrixXd> A, double *tmp) {
    const int n = static_cast<int>(A.rows());
    if (n <= 16) {
        for (int j = 0; j < n; ++j) {
            const double inv_jj = 1.0 / A(j, j);
            A(j, j) = inv_jj;
            const int tail_len = n - 1 - j;
            if (tail_len > 0) {
                A.col(j).segment(j + 1, tail_len) *= -inv_jj;
                for (int k_col = j + 1; k_col < n; ++k_col) {
                    const double x_kj = A(k_col, j) / A(k_col, k_col);
                    A(k_col, j) = x_kj;
                    if (x_kj != 0.0) {
                        const int rem_in = n - 1 - k_col;
                        if (rem_in > 0) {
                            A.col(j).segment(k_col + 1, rem_in).noalias() -=
                                x_kj * A.col(k_col).segment(k_col + 1, rem_in);
                        }
                    }
                }
            }
        }
        return;
    }
    const int n1 = (n / 2) & ~7;
    const int n2 = n - n1;
    auto A11 = A.topLeftCorner(n1, n1);
    auto A21 = A.bottomLeftCorner(n2, n1);
    auto A22 = A.bottomRightCorner(n2, n2);
    rec_trtri_inplace_impl(A11, tmp);
    rec_trtri_inplace_impl(A22, tmp);
    A21 = -A21;
    rec_trmm_left_lower_16(A22, A21, tmp);
    rec_trmm_right_lower_16(A21, A11, tmp);
}

static void rec_ltl_inplace_impl(Eigen::Ref<Eigen::MatrixXd> A, double *tmp) {
    const int n = static_cast<int>(A.rows());
    if (n <= 16) {
        Eigen::Map<Eigen::MatrixXd> L(tmp, n, n);
        L.setZero();
        L.triangularView<Eigen::Lower>() = A;
        Eigen::Map<Eigen::MatrixXd> P(tmp + static_cast<std::size_t>(n) * static_cast<std::size_t>(n), n, n);
        P.noalias() = L.transpose() * L;
        A.triangularView<Eigen::Lower>() = P.triangularView<Eigen::Lower>();
        return;
    }
    const int n1 = (n / 2) & ~7;
    const int n2 = n - n1;
    auto A11 = A.topLeftCorner(n1, n1);
    auto A21 = A.bottomLeftCorner(n2, n1);
    auto A22 = A.bottomRightCorner(n2, n2);
    rec_ltl_inplace_impl(A11, tmp);
    gemm_syrk_lower_16(A11, A21);
    rec_trmm_left_lowerT_16(A22, A21, tmp);
    rec_ltl_inplace_impl(A22, tmp);
}

bool SchurSolver::invert_lower_chol_inplace(Eigen::MatrixXd &A, int Q, std::vector<double> &p1_buf) {
    if (Q <= 0) return true;
    if (Q > A.rows() || Q > A.cols()) return false;
    for (int j = 0; j < Q; ++j) {
        const double d = A(j, j);
        if (!std::isfinite(d) || d <= 0.0) return false;
    }
    const std::size_t half = static_cast<std::size_t>(Q / 2 + 64);
    const std::size_t rec_need = std::max(half * half, static_cast<std::size_t>(48) * static_cast<std::size_t>(48) * 2);
    if (p1_buf.size() < rec_need) p1_buf.resize(rec_need);
    double *tmp_ptr = p1_buf.data();

    rec_trtri_inplace_impl(A.topLeftCorner(Q, Q), tmp_ptr);
    rec_ltl_inplace_impl(A.topLeftCorner(Q, Q), tmp_ptr);

    double *ap = A.data();
    const std::size_t ld = static_cast<std::size_t>(A.outerStride());
    constexpr int kMirTile = 32;
    for (int jb = 0; jb < Q; jb += kMirTile) {
        const int j1 = std::min(Q, jb + kMirTile);
        for (int ib = jb; ib < Q; ib += kMirTile) {
            const int i1 = std::min(Q, ib + kMirTile);
            for (int j = jb; j < j1; ++j) {
                const int i_start = (ib == jb) ? (j + 1) : ib;
                for (int i = i_start; i < i1; ++i) {
                    ap[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * ld] =
                        ap[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ld];
                }
            }
        }
    }
    for (int j = 0; j < Q; ++j) {
        const double *col = ap + static_cast<std::size_t>(j) * ld;
        for (int i = 0; i < Q; ++i) {
            if (!std::isfinite(col[i])) return false;
        }
    }
    return true;
}

} // namespace fhl
