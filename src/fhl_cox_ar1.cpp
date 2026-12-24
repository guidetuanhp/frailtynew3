// Cox AR(1) Frailty Model Engine (C++17 + Eigen Sparse + Schur-PCG + Lanczos, pure .Call ABI)

#include "fhl_linalg_cpp.h"
#include "fhl_native_api_cpp.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

struct Ar1Obs {
    int cluster;
    int seq;
    int row;
};

struct Ar1Prec {
    int n = 0;
    int qq = 0;
    int q_active = 0;
    int n_edges = 0;
    int max_cl_size = 0;
    double rho = 0.0;

    std::vector<int> role;     // 0=singleton, 1=endpoint, 2=interior
    std::vector<int> edge_u;
    std::vector<int> edge_v;
    std::vector<double> diag;
    std::vector<int> cl_ptr;
    std::vector<int> cl_rows;
    std::vector<int> row_to_cl;
    std::vector<int> row_to_pos;

    // Event buckets for O(n + m) risk sweep
    std::vector<int> enter_head;
    std::vector<int> enter_next;
    std::vector<int> exit_head;
    std::vector<int> exit_next;

    // Block-tridiagonal Thomas LDL^T factors for P_til = alpha_sc * diag(mu) + prec_sc * IArho(rho)
    std::vector<double> th_d, th_l, th_inv_d;
    mutable std::vector<double> th_tmp;
    bool th_ready = false;

    void init_topology(SEXP z_input, int n_in, const fhl::RiskSetView &risk) {
        n = n_in;
        SEXP z1_s = z_input;
        if (TYPEOF(z_input) == VECSXP && !Rf_isS4(z_input)) {
            if (Rf_length(z_input) < 1) fhl::throw_error("AR(1) Z list must contain at least one element");
            z1_s = VECTOR_ELT(z_input, 0);
        }

        std::vector<int> cluster_id(static_cast<std::size_t>(std::max(1, n)), -1);
        std::vector<int> seq_arr(static_cast<std::size_t>(std::max(1, n)));
        for (int r = 0; r < n; ++r) seq_arr[static_cast<std::size_t>(r)] = r;

        SEXP s_seq = Rf_getAttrib(z1_s, Rf_install("fhl_ar1_seq"));
        if (!Rf_isNull(s_seq)) {
            if (TYPEOF(s_seq) != INTSXP || Rf_length(s_seq) != n) {
                fhl::throw_error("Invalid AR(1) sequence attribute length");
            }
            const int *sp = INTEGER(s_seq);
            for (int r = 0; r < n; ++r) {
                if (sp[r] == NA_INTEGER) fhl::throw_error("Missing value in AR(1) ordering sequence");
                seq_arr[static_cast<std::size_t>(r)] = sp[r];
            }
        }

        qq = 0;
        SEXP s_grp = Rf_getAttrib(z1_s, Rf_install("fhl_group"));
        if (TYPEOF(z1_s) == INTSXP && !Rf_isMatrix(z1_s)) {
            qq = Rf_length(z1_s);
            if (qq <= 0) fhl::throw_error("AR(1) cluster sizes must be non-empty");
            const int *src = INTEGER(z1_s);
            int off = 0;
            for (int c = 0; c < qq; ++c) {
                const int qi = src[c];
                if (qi == NA_INTEGER || qi < 0 || qi > n - off) fhl::throw_error("Invalid AR(1) cluster sizes");
                for (int k = 0; k < qi; ++k) cluster_id[static_cast<std::size_t>(off + k)] = c;
                off += qi;
            }
            if (off != n) fhl::throw_error("AR(1) cluster sizes do not sum to n");
        } else if (!Rf_isNull(s_grp)) {
            if (TYPEOF(s_grp) != INTSXP || Rf_length(s_grp) != n) {
                fhl::throw_error("Invalid fhl_group in AR(1) design");
            }
            SEXP s_dim = Rf_getAttrib(z1_s, R_DimSymbol);
            if (TYPEOF(s_dim) != INTSXP || Rf_length(s_dim) != 2) {
                fhl::throw_error("Invalid fhl_group placeholder dimension in AR(1) design");
            }
            qq = INTEGER(s_dim)[1];
            if (qq == NA_INTEGER || qq <= 0) fhl::throw_error("Invalid fhl_group column count in AR(1) design");
            const int *grp = INTEGER(s_grp);
            for (int r = 0; r < n; ++r) {
                const int g = grp[r];
                if (g == NA_INTEGER || g < 1 || g > qq) fhl::throw_error("Invalid cluster index in AR(1) design");
                cluster_id[static_cast<std::size_t>(r)] = g - 1;
            }
        } else if (Rf_isS4(z1_s) && Rf_inherits(z1_s, "dgCMatrix")) {
            SEXP s_dim = R_do_slot(z1_s, Rf_install("Dim"));
            if (TYPEOF(s_dim) != INTSXP || Rf_length(s_dim) != 2) {
                fhl::throw_error("Invalid dgCMatrix Dim slot in AR(1) Z");
            }
            const int nr = INTEGER(s_dim)[0], nc = INTEGER(s_dim)[1];
            if (nr == NA_INTEGER || nc == NA_INTEGER || nr != n || nc <= 0) {
                fhl::throw_error("AR(1) Z matrix dimension (%d x %d) is invalid for n = %d", nr, nc, n);
            }
            qq = nc;
            SEXP s_p = R_do_slot(z1_s, Rf_install("p"));
            SEXP s_i = R_do_slot(z1_s, Rf_install("i"));
            SEXP s_x = R_do_slot(z1_s, Rf_install("x"));
            if (TYPEOF(s_p) != INTSXP || qq > INT_MAX - 1 ||
                static_cast<R_xlen_t>(Rf_xlength(s_p)) != static_cast<R_xlen_t>(qq) + 1 ||
                TYPEOF(s_i) != INTSXP || TYPEOF(s_x) != REALSXP) {
                fhl::throw_error("Invalid dgCMatrix slot types or lengths in AR(1) Z");
            }
            const int *pp = INTEGER(s_p);
            if (pp[0] != 0) fhl::throw_error("Invalid dgCMatrix p[0] != 0 in AR(1) Z");
            for (int c = 0; c < qq; ++c) {
                if (pp[c] == NA_INTEGER || pp[c + 1] == NA_INTEGER || pp[c + 1] < pp[c] || pp[c] < 0) {
                    fhl::throw_error("Invalid dgCMatrix column pointer monotonicity in AR(1) Z");
                }
            }
            const int nnz = pp[qq];
            if (Rf_length(s_i) < nnz || Rf_length(s_x) < nnz) {
                fhl::throw_error("Truncated dgCMatrix @i or @x slot in AR(1) Z");
            }
            const int *pi = INTEGER(s_i);
            const double *px = REAL(s_x);
            for (int c = 0; c < qq; ++c) {
                for (int t = pp[c]; t < pp[c + 1]; ++t) {
                    const int row = pi[t];
                    if (row == NA_INTEGER || row < 0 || row >= n) {
                        fhl::throw_error("dgCMatrix row index %d out of range [0, %d) in AR(1) Z", row, n);
                    }
                    const double xv = px[t];
                    if (!R_FINITE(xv)) fhl::throw_error("Non-finite entry in AR(1) Z matrix");
                    if (xv == 0.0) continue;
                    if (std::abs(xv - 1.0) > 1e-12) {
                        fhl::throw_error("AR(1) frailty currently supports only random-intercept terms '(1 | cluster)'");
                    }
                    if (cluster_id[static_cast<std::size_t>(row)] != -1) {
                        fhl::throw_error("AR(1) frailty requires each observation to belong to exactly one cluster");
                    }
                    cluster_id[static_cast<std::size_t>(row)] = c;
                }
            }
        } else {
            if (!Rf_isMatrix(z1_s) || TYPEOF(z1_s) != REALSXP) {
                fhl::throw_error("AR(1) Z must be a numeric matrix, dgCMatrix, or cluster size vector");
            }
            if (Rf_nrows(z1_s) != n) fhl::throw_error("AR(1) Z matrix row count does not match n");
            qq = Rf_ncols(z1_s);
            if (qq <= 0) fhl::throw_error("AR(1) Z matrix must have a positive number of columns");
            const double *z1_p = REAL(z1_s);
            for (int c = 0; c < qq; ++c) {
                for (int r = 0; r < n; ++r) {
                    const double xv = z1_p[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * static_cast<std::size_t>(c)];
                    if (!R_FINITE(xv)) fhl::throw_error("Non-finite entry in AR(1) Z matrix");
                    if (xv == 0.0) continue;
                    if (std::abs(xv - 1.0) > 1e-12) {
                        fhl::throw_error("AR(1) frailty currently supports only random-intercept terms '(1 | cluster)'");
                    }
                    if (cluster_id[static_cast<std::size_t>(r)] != -1) {
                        fhl::throw_error("AR(1) frailty requires each observation to belong to exactly one cluster");
                    }
                    cluster_id[static_cast<std::size_t>(r)] = c;
                }
            }
        }

        for (int r = 0; r < n; ++r) {
            if (cluster_id[static_cast<std::size_t>(r)] < 0 || cluster_id[static_cast<std::size_t>(r)] >= qq) {
                fhl::throw_error("AR(1) frailty requires every observation to belong to a valid cluster");
            }
        }

        std::vector<Ar1Obs> obs(static_cast<std::size_t>(n));
        for (int r = 0; r < n; ++r) {
            obs[static_cast<std::size_t>(r)] = Ar1Obs{cluster_id[static_cast<std::size_t>(r)], seq_arr[static_cast<std::size_t>(r)], r};
        }
        std::sort(obs.begin(), obs.end(), [](const Ar1Obs &a, const Ar1Obs &b) {
            if (a.cluster != b.cluster) return a.cluster < b.cluster;
            if (a.seq != b.seq) return a.seq < b.seq;
            return a.row < b.row;
        });

        role.assign(static_cast<std::size_t>(n), 0);
        diag.assign(static_cast<std::size_t>(n), 0.0);
        cl_rows.resize(static_cast<std::size_t>(n));
        row_to_cl.resize(static_cast<std::size_t>(n));
        row_to_pos.resize(static_cast<std::size_t>(n));
        cl_ptr.clear();
        edge_u.clear();
        edge_v.clear();

        q_active = 0;
        max_cl_size = 0;
        int pos = 0;
        while (pos < n) {
            const int c_id = obs[static_cast<std::size_t>(pos)].cluster;
            int end = pos + 1;
            while (end < n && obs[static_cast<std::size_t>(end)].cluster == c_id) ++end;
            const int m_i = end - pos;
            cl_ptr.push_back(pos);
            for (int k = 0; k < m_i; ++k) {
                const int r = obs[static_cast<std::size_t>(pos + k)].row;
                cl_rows[static_cast<std::size_t>(pos + k)] = r;
                row_to_cl[static_cast<std::size_t>(r)] = q_active;
                row_to_pos[static_cast<std::size_t>(r)] = k;
            }
            if (m_i > max_cl_size) max_cl_size = m_i;
            if (m_i == 1) {
                role[static_cast<std::size_t>(obs[static_cast<std::size_t>(pos)].row)] = 0;
            } else {
                for (int k = 0; k < m_i; ++k) {
                    role[static_cast<std::size_t>(obs[static_cast<std::size_t>(pos + k)].row)] = (k == 0 || k == m_i - 1) ? 1 : 2;
                }
                for (int k = 0; k < m_i - 1; ++k) {
                    edge_u.push_back(obs[static_cast<std::size_t>(pos + k)].row);
                    edge_v.push_back(obs[static_cast<std::size_t>(pos + k + 1)].row);
                }
            }
            ++q_active;
            pos = end;
        }
        cl_ptr.push_back(n);
        n_edges = static_cast<int>(edge_u.size());
        if (n_edges == 0) {
            fhl::throw_error("AR(1) correlation requires repeated observations within at least one cluster");
        }

        // Build event buckets for O(n + m) sweep
        const int m = risk.m;
        enter_head.assign(static_cast<std::size_t>(m + 1), -1);
        exit_head.assign(static_cast<std::size_t>(m + 1), -1);
        enter_next.assign(static_cast<std::size_t>(n), -1);
        exit_next.assign(static_cast<std::size_t>(n), -1);
        for (int i = 0; i < n; ++i) {
            const int hi = risk.hi[i];
            const int lo = risk.lo[i];
            enter_next[static_cast<std::size_t>(i)] = enter_head[static_cast<std::size_t>(hi)];
            enter_head[static_cast<std::size_t>(hi)] = i;
            exit_next[static_cast<std::size_t>(i)] = exit_head[static_cast<std::size_t>(lo)];
            exit_head[static_cast<std::size_t>(lo)] = i;
        }
    }

    bool factorize_P(const double *mu, double alpha_scale, double prec_scale) {
        if (!th_ready) {
            th_d.resize(static_cast<std::size_t>(std::max(1, n)));
            th_l.resize(static_cast<std::size_t>(std::max(1, n)));
            th_inv_d.resize(static_cast<std::size_t>(std::max(1, n)));
            if (max_cl_size > 64) {
                const int max_th = std::max(1, fhl::fhl_omp_threads());
                th_tmp.resize(static_cast<std::size_t>(max_cl_size) * static_cast<std::size_t>(max_th));
            }
            th_ready = true;
        }
        const double off_val = -prec_scale * rho;
        for (int c = 0; c < q_active; ++c) {
            const int st = cl_ptr[static_cast<std::size_t>(c)];
            const int mi = cl_ptr[static_cast<std::size_t>(c + 1)] - st;
            const int *rows = cl_rows.data() + st;
            const double d0 = alpha_scale * mu[rows[0]] + prec_scale * diag[static_cast<std::size_t>(rows[0])];
            if (!std::isfinite(d0) || d0 <= 0.0) return false;
            th_d[static_cast<std::size_t>(st)] = d0;
            th_inv_d[static_cast<std::size_t>(st)] = 1.0 / d0;
            for (int a = 1; a < mi; ++a) {
                const int r = rows[a];
                const double lp = off_val * th_inv_d[static_cast<std::size_t>(st + a - 1)];
                th_l[static_cast<std::size_t>(st + a - 1)] = lp;
                const double da = (alpha_scale * mu[r] + prec_scale * diag[static_cast<std::size_t>(r)]) - off_val * lp;
                if (!std::isfinite(da) || da <= 0.0) return false;
                th_d[static_cast<std::size_t>(st + a)] = da;
                th_inv_d[static_cast<std::size_t>(st + a)] = 1.0 / da;
            }
        }
        return true;
    }

    inline void solve_cluster_P(int c, const double *rhs_c, double *sol_c) const noexcept {
        const int st = cl_ptr[static_cast<std::size_t>(c)];
        const int mi = cl_ptr[static_cast<std::size_t>(c + 1)] - st;
        const double *l_c = th_l.data() + st;
        const double *invd_c = th_inv_d.data() + st;
        sol_c[0] = rhs_c[0];
        for (int a = 1; a < mi; ++a) {
            sol_c[a] = rhs_c[a] - l_c[a - 1] * sol_c[a - 1];
        }
        sol_c[mi - 1] *= invd_c[mi - 1];
        for (int a = mi - 2; a >= 0; --a) {
            sol_c[a] = sol_c[a] * invd_c[a] - l_c[a] * sol_c[a + 1];
        }
    }

    void solve_P(const double *r_in, double *z_out, int nth = 1) const {
        if (max_cl_size <= 64) {
            FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && q_active >= 256))
            for (int c = 0; c < q_active; ++c) {
                const int st = cl_ptr[static_cast<std::size_t>(c)];
                const int mi = cl_ptr[static_cast<std::size_t>(c + 1)] - st;
                const int *rows = cl_rows.data() + st;
                double buf[64];
                buf[0] = r_in[rows[0]];
                for (int a = 1; a < mi; ++a) {
                    buf[a] = r_in[rows[a]] - th_l[static_cast<std::size_t>(st + a - 1)] * buf[a - 1];
                }
                buf[mi - 1] *= th_inv_d[static_cast<std::size_t>(st + mi - 1)];
                for (int a = mi - 2; a >= 0; --a) {
                    buf[a] = buf[a] * th_inv_d[static_cast<std::size_t>(st + a)] - th_l[static_cast<std::size_t>(st + a)] * buf[a + 1];
                }
                for (int a = 0; a < mi; ++a) z_out[rows[a]] = buf[a];
            }
        } else {
            const std::size_t stride = static_cast<std::size_t>(max_cl_size);
            const std::size_t need = stride * static_cast<std::size_t>(std::max(1, nth));
            if (th_tmp.size() < need) th_tmp.resize(need);
            FHL_OMP_PARALLEL(num_threads(nth) if (nth > 1 && q_active >= 64))
            {
                const int tid = omp_get_thread_num();
                double *buf = th_tmp.data() + static_cast<std::size_t>(tid) * stride;
                FHL_OMP_FOR_IN(schedule(static))
                for (int c = 0; c < q_active; ++c) {
                    const int st = cl_ptr[static_cast<std::size_t>(c)];
                    const int mi = cl_ptr[static_cast<std::size_t>(c + 1)] - st;
                    const int *rows = cl_rows.data() + st;
                    buf[0] = r_in[rows[0]];
                    for (int a = 1; a < mi; ++a) {
                        buf[a] = r_in[rows[a]] - th_l[static_cast<std::size_t>(st + a - 1)] * buf[a - 1];
                    }
                    buf[mi - 1] *= th_inv_d[static_cast<std::size_t>(st + mi - 1)];
                    for (int a = mi - 2; a >= 0; --a) {
                        buf[a] = buf[a] * th_inv_d[static_cast<std::size_t>(st + a)] - th_l[static_cast<std::size_t>(st + a)] * buf[a + 1];
                    }
                    for (int a = 0; a < mi; ++a) z_out[rows[a]] = buf[a];
                }
            }
        }
    }

    void update_rho(double rho_in) noexcept {
        const double rho2 = rho_in * rho_in;
        const double d_single = 1.0 - rho2;
        const double d_end = 1.0;
        const double d_mid = 1.0 + rho2;
        for (int r = 0; r < n; ++r) {
            const int rl = role[static_cast<std::size_t>(r)];
            diag[static_cast<std::size_t>(r)] = (rl == 0) ? d_single : ((rl == 1) ? d_end : d_mid);
        }
        rho = rho_in;
    }

    void prec_mv(const double *v, double *out) const noexcept {
        const double neg_rho = -rho;
        for (int r = 0; r < n; ++r) out[r] = diag[static_cast<std::size_t>(r)] * v[r];
        for (int e = 0; e < n_edges; ++e) {
            const int u = edge_u[static_cast<std::size_t>(e)], w = edge_v[static_cast<std::size_t>(e)];
            out[u] += neg_rho * v[w];
            out[w] += neg_rho * v[u];
        }
    }

    void prec_deriv_mv(const double *v, double *out) const noexcept {
        const double two_rho = 2.0 * rho;
        for (int r = 0; r < n; ++r) {
            const int rl = role[static_cast<std::size_t>(r)];
            out[r] = (rl == 0) ? (-two_rho * v[r]) : ((rl == 2) ? (two_rho * v[r]) : 0.0);
        }
        for (int e = 0; e < n_edges; ++e) {
            const int u = edge_u[static_cast<std::size_t>(e)], w = edge_v[static_cast<std::size_t>(e)];
            out[u] -= v[w];
            out[w] -= v[u];
        }
    }

    void add_scaled_prec(double *mat, int ld, int offset, double scale) const noexcept {
        const double off_val = (-rho) * scale;
        for (int r = 0; r < n; ++r) {
            mat[(offset + r) + static_cast<std::size_t>(ld) * static_cast<std::size_t>(offset + r)] +=
                diag[static_cast<std::size_t>(r)] * scale;
        }
        for (int e = 0; e < n_edges; ++e) {
            const int u = edge_u[static_cast<std::size_t>(e)], w = edge_v[static_cast<std::size_t>(e)];
            mat[(offset + u) + static_cast<std::size_t>(ld) * static_cast<std::size_t>(offset + w)] += off_val;
            mat[(offset + w) + static_cast<std::size_t>(ld) * static_cast<std::size_t>(offset + u)] += off_val;
        }
    }
};

struct Ar1Workspace {
    fhl::XZDesign xz;
    fhl::RiskSetView risk;
    fhl::RiskWorkspace risk_ws;
    fhl::GramWorkspace gram_ws;
    fhl::SchurSolver solver;
    fhl::PcgWorkspace pcg_ws;
    Ar1Prec prec;

    std::vector<double> beta_curr, v_curr;
    std::vector<double> muh, Wi, denom, cla0, As, clam0, res_vec, dft1, IArho_v0, IArho_vh;
    std::vector<double> step_all, alpha_dft_z, mu_step, x_beta;

    // mord == 1 & dord >= 1
    std::vector<double> dv_k, dmu0_k, mt_wxz, dcla0b_k, dc, temp4_k;
    std::vector<double> c_vh1, dv1, dWi1, mt_dWi1, dcla01, dBi1, dAs1, h1_vec;
    std::vector<double> tp_v, c_rho, dv_rho, dWi_rho, mt_rho, dcla_r, dBi_rho, dAs_rho;

    // Dense Regime S (n <= 500)
    std::vector<double> H0, H, Hinv, H22, dinv, zmatz_u, H22_oa, Hzz_oa, G_rho, Hd1;

    // Tier-M (500 < n <= 1500) & Tier-L (n > 1500)
    std::vector<double> H0_bb, H0_bz, S_bb, S_inv, Wb, u_z, V_bz, P_bz, chol_inv_buf;
    std::vector<double> mv_tmp_n, mv_tmp_m, mv_tmp_f, mv_prec_tmp;

    // eval_F_dord2 per-thread pool
    struct D2Buf {
        std::vector<double> th_d, th_l, Dtilde, Dmat, dDmat, w_vec, dmu_vec, diag_wt, dw_vec, tmp_m;
    };
    std::vector<D2Buf> d2_pool;
    std::vector<double> d2_f_blk, d2_df_blk;

    // Cluster sweep & Lanczos buffers (Tier-L)
    std::vector<double> u_w, u_dw, val0, val1, val2, val3, val_h1, val_wdw;
    std::vector<int> dirty_flag, dirty_list;
    std::vector<double> th_d_buf, th_l_buf, rhs_c_buf;

    std::vector<double> lan_u0, lan_r, lan_z, lan_Pz, lan_Rq;
    std::vector<double> lan_Q, lan_PQ;
    std::vector<double> lan_fdw, lan_n_buf, lan_row_buf;
    std::vector<double> tr_mord_p, h1_ord_buf, h1_mord_ord_buf;
    std::vector<double> diag_c_buf, inv_d_buf, inv_sub_buf, puw_buf, u_dw_mord_buf, val_wdw_mord_buf, val_prph1_mord_buf;
    std::vector<double> alpha_lan_buf, beta_lan_buf, Hzb_buf, E_vbz, G_vbz;

    void init_sizes(int n, int p, int m, int tier, int mord, int dord, int varfixed) {
        const int r_tot = p + n;
        const std::size_t sn = static_cast<std::size_t>(std::max(1, n));
        const std::size_t sp = static_cast<std::size_t>(std::max(1, p));
        const std::size_t sm = static_cast<std::size_t>(std::max(1, m));
        const std::size_t sr = static_cast<std::size_t>(std::max(1, r_tot));

        beta_curr.resize(sp);
        v_curr.resize(sn);
        muh.resize(sn);
        Wi.resize(sn);
        denom.resize(sm);
        cla0.resize(sm);
        As.resize(sm);
        clam0.resize(sn);
        res_vec.resize(sn);
        dft1.resize(sp);
        IArho_v0.resize(sn);
        IArho_vh.resize(sn);
        step_all.resize(sr);
        alpha_dft_z.resize(sn);
        mu_step.resize(sn);
        x_beta.resize(sn);

        if (mord == 1 && p > 0) {
            dv_k.resize(sn * sp);
            dmu0_k.resize(sn * sp);
            mt_wxz.resize(sm);
            dcla0b_k.resize(sm);
            dc.resize(sn * sp);
            temp4_k.resize(sm * sp);
        }
        if (dord >= 1) {
            c_vh1.resize(sn);
            dv1.resize(sn);
            dWi1.resize(sn);
            mt_dWi1.resize(sm);
            dcla01.resize(sm);
            dBi1.resize(sn);
            dAs1.resize(sm);
            h1_vec.resize(sn);
            if (varfixed) {
                tp_v.resize(sn);
                c_rho.resize(sn);
                dv_rho.resize(sn);
                dWi_rho.resize(sn);
                mt_rho.resize(sm);
                dcla_r.resize(sm);
                dBi_rho.resize(sn);
                dAs_rho.resize(sm);
            }
        }

        if (tier == 0) {
            const std::size_t rr = sr * sr;
            const std::size_t nn = sn * sn;
            H0.resize(rr);
            H.resize(rr);
            Hinv.resize(rr);
            H22.resize(nn);
            if (mord == 1 && p > 0) {
                dinv.resize(nn);
                zmatz_u.resize(nn);
            }
            H22_oa.resize(nn);
            Hzz_oa.resize(nn);
        } else {
            H0_bb.resize(sp * sp);
            H0_bz.resize(sp * sn);
            S_bb.resize(sp * sp);
            S_inv.resize(sp * sp);
            Wb.resize(sn * sp);
            u_z.resize(sn);
            V_bz.resize(sn * sp);
            P_bz.resize(sp * sn);
            if (p > 0 && dord >= 1) {
                E_vbz.resize(sr * sp);
                G_vbz.resize(sr * sp);
            }
            if (tier == 2) {
                mv_tmp_n.resize(sn);
                mv_tmp_m.resize(sm);
                mv_tmp_f.resize(sn);
                mv_prec_tmp.resize(sn);
                Hzb_buf.resize(sn * sp);
                pcg_ws.ensure(n);
            }
        }

        risk_ws.ensure(m, n);
    }
};

// O(m_i^2) tridiagonal Thomas LDL^T + solve on I_{m_i} for cluster matrix
// H_c = diag(a_c) + off * tridiag_offdiag(1)
inline bool tridiag_invert_cluster(
    int mi, const double *diag_c, double off,
    double *Pinv_c, double *th_d, double *th_l, double *logdet_out
) {
    if (mi <= 0) return true;
    th_d[0] = diag_c[0];
    if (!std::isfinite(th_d[0]) || th_d[0] <= 0.0) return false;
    double ld = std::log(th_d[0]);
    for (int a = 1; a < mi; ++a) {
        const double l_prev = off / th_d[a - 1];
        th_l[a - 1] = l_prev;
        const double d_cur = diag_c[a] - l_prev * off;
        if (!std::isfinite(d_cur) || d_cur <= 0.0) return false;
        th_d[a] = d_cur;
        ld += std::log(d_cur);
    }
    if (logdet_out) *logdet_out += ld;

    // Solve L D L^T * col = e_b for b = 0..mi-1 (O(mi^2))
    for (int b = 0; b < mi; ++b) {
        double *col = Pinv_c + static_cast<std::size_t>(b) * static_cast<std::size_t>(mi);
        // Forward L * y = e_b
        for (int a = 0; a < b; ++a) col[a] = 0.0;
        col[b] = 1.0;
        for (int a = b + 1; a < mi; ++a) col[a] = -th_l[a - 1] * col[a - 1];
        // Divide by D and backward L^T * x = y/D
        col[mi - 1] /= th_d[mi - 1];
        for (int a = mi - 2; a >= 0; --a) {
            col[a] = (col[a] / th_d[a]) - th_l[a] * col[a + 1];
        }
    }
    return true;
}

// O(m_i) Thomas LDL^T + Takahashi recursion for diagonal and first subdiagonal of tridiagonal cluster inverse
inline bool tridiag_takahashi_diag_edge(
    int mi, const double *diag_c, double off,
    std::vector<double> &th_d, std::vector<double> &th_l,
    std::vector<double> &inv_d, std::vector<double> &inv_sub, double *logdet_out
) {
    if (mi <= 0) return true;
    th_d.resize(static_cast<std::size_t>(mi));
    th_l.resize(static_cast<std::size_t>(std::max(1, mi - 1)));
    inv_d.resize(static_cast<std::size_t>(mi));
    inv_sub.resize(static_cast<std::size_t>(std::max(1, mi - 1)));

    th_d[0] = diag_c[0];
    if (!std::isfinite(th_d[0]) || th_d[0] <= 0.0) return false;
    double ld = std::log(th_d[0]);
    for (int a = 1; a < mi; ++a) {
        const double l_prev = off / th_d[a - 1];
        th_l[static_cast<std::size_t>(a - 1)] = l_prev;
        const double d_cur = diag_c[a] - l_prev * off;
        if (!std::isfinite(d_cur) || d_cur <= 0.0) return false;
        th_d[static_cast<std::size_t>(a)] = d_cur;
        ld += std::log(d_cur);
    }
    if (logdet_out) *logdet_out += ld;

    inv_d[static_cast<std::size_t>(mi - 1)] = 1.0 / th_d[static_cast<std::size_t>(mi - 1)];
    for (int a = mi - 2; a >= 0; --a) {
        const double l_a = th_l[static_cast<std::size_t>(a)];
        const double sub = -l_a * inv_d[static_cast<std::size_t>(a + 1)];
        inv_sub[static_cast<std::size_t>(a)] = sub;
        inv_d[static_cast<std::size_t>(a)] = (1.0 / th_d[static_cast<std::size_t>(a)]) - l_a * sub;
    }
    return true;
}

// Fast O(n * m_avg) tridiagonal Thomas solver + OpenMP for F_AR1(h) and dF_AR1(h)/dalpha (dord == 2)
void ar1_eval_F_dord2(
    Ar1Workspace &ws,
    double alpha,
    const double *mu,
    const double *dv1,
    double *F_out,
    double *dF_out
) {
    const Ar1Prec &prec = ws.prec;
    const int m_max = std::max(1, prec.max_cl_size);
    const double rho = prec.rho, rho2 = rho * rho;
    const bool need_df = (dF_out != nullptr && dv1 != nullptr);
    const int q_act = prec.q_active;
    const int nth = (q_act >= 64) ? fhl::fhl_omp_threads() : 1;

    constexpr int kBlk = 64;
    const int n_blk = (q_act + kBlk - 1) / kBlk;
    if (ws.d2_f_blk.size() < static_cast<std::size_t>(n_blk)) ws.d2_f_blk.resize(static_cast<std::size_t>(n_blk));
    if (need_df && ws.d2_df_blk.size() < static_cast<std::size_t>(n_blk)) ws.d2_df_blk.resize(static_cast<std::size_t>(n_blk));
    if (ws.d2_pool.size() < static_cast<std::size_t>(nth)) ws.d2_pool.resize(static_cast<std::size_t>(nth));

    const std::size_t mm = static_cast<std::size_t>(m_max) * static_cast<std::size_t>(m_max);
    for (int tid = 0; tid < nth; ++tid) {
        auto &b = ws.d2_pool[static_cast<std::size_t>(tid)];
        if (b.th_d.size() < static_cast<std::size_t>(m_max)) b.th_d.resize(static_cast<std::size_t>(m_max));
        if (b.th_l.size() < static_cast<std::size_t>(m_max)) b.th_l.resize(static_cast<std::size_t>(m_max));
        if (b.Dtilde.size() < mm) b.Dtilde.resize(mm);
        if (b.Dmat.size() < mm) b.Dmat.resize(mm);
        if (b.w_vec.size() < static_cast<std::size_t>(m_max)) b.w_vec.resize(static_cast<std::size_t>(m_max));
        if (need_df) {
            if (b.dDmat.size() < mm) b.dDmat.resize(mm);
            if (b.tmp_m.size() < mm) b.tmp_m.resize(mm);
            if (b.dmu_vec.size() < static_cast<std::size_t>(m_max)) b.dmu_vec.resize(static_cast<std::size_t>(m_max));
            if (b.diag_wt.size() < static_cast<std::size_t>(m_max)) b.diag_wt.resize(static_cast<std::size_t>(m_max));
            if (b.dw_vec.size() < static_cast<std::size_t>(m_max)) b.dw_vec.resize(static_cast<std::size_t>(m_max));
        }
    }

    int fail_flag = 0;
    FHL_OMP_PARALLEL(num_threads(nth) if (nth > 1))
    {
        const int tid = omp_get_thread_num();
        auto &b = ws.d2_pool[static_cast<std::size_t>(tid)];

        FHL_OMP_FOR_IN(schedule(static))
        for (int blk = 0; blk < n_blk; ++blk) {
            const int c0 = blk * kBlk;
            const int c1 = std::min(c0 + kBlk, q_act);
            fhl::DoubleDouble f_loc{}, df_loc{};
            for (int c = c0; c < c1; ++c) {
                const int st = prec.cl_ptr[static_cast<std::size_t>(c)];
                const int mi = prec.cl_ptr[static_cast<std::size_t>(c + 1)] - st;
                const int *rows = prec.cl_rows.data() + st;
                if (mi == 1) {
                    const int r0 = rows[0];
                    const double m0 = mu[r0];
                    const double dt = 1.0 / (alpha * m0 + (1.0 - rho2));
                    const double D0 = alpha * dt;
                    const double D0_2 = D0 * D0, D0_3 = D0_2 * D0;
                    f_loc.add(3.0 * m0 * D0_2 - 5.0 * (m0 * m0) * D0_3);
                    if (need_df) {
                        const double dv_r = dv1[r0];
                        const double dm0 = m0 * dv_r;
                        const double dD0 = dt - alpha * (m0 * (1.0 + alpha * dv_r)) * (dt * dt);
                        df_loc.add(3.0 * (dm0 * D0_2 + 2.0 * m0 * D0 * dD0) -
                                   5.0 * (2.0 * dm0 * m0 * D0_3 + 3.0 * (m0 * m0) * D0_2 * dD0));
                    }
                } else {
                    for (int a = 0; a < mi; ++a) {
                        const double t_diag = (a == 0 || a == mi - 1) ? 1.0 : (1.0 + rho2);
                        b.w_vec[static_cast<std::size_t>(a)] = alpha * mu[rows[a]] + t_diag;
                    }
                    if (!tridiag_invert_cluster(mi, b.w_vec.data(), -rho, b.Dtilde.data(),
                                                b.th_d.data(), b.th_l.data(), nullptr)) {
#ifdef _OPENMP
                        #pragma omp atomic write
#endif
                        fail_flag = 1;
                        continue;
                    }
                    for (std::size_t idx = 0; idx < static_cast<std::size_t>(mi) * static_cast<std::size_t>(mi); ++idx) {
                        b.Dmat[idx] = alpha * b.Dtilde[idx];
                    }
                    for (int a = 0; a < mi; ++a) {
                        b.w_vec[static_cast<std::size_t>(a)] = mu[rows[a]] * b.Dmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(a)];
                    }
                    double f1 = 0.0, f2 = 0.0, f3 = 0.0;
                    for (int a = 0; a < mi; ++a) {
                        const double Da = b.Dmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(a)];
                        f1 += mu[rows[a]] * Da * Da;
                    }
                    for (int bb = 0; bb < mi; ++bb) {
                        const double mb = mu[rows[bb]], wb = b.w_vec[static_cast<std::size_t>(bb)];
                        for (int a = 0; a < mi; ++a) {
                            const double Dab = b.Dmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(bb)];
                            f2 += b.w_vec[static_cast<std::size_t>(a)] * Dab * wb;
                            f3 += mu[rows[a]] * mb * (Dab * Dab * Dab);
                        }
                    }
                    f_loc.add(3.0 * f1 - 3.0 * f2 - 2.0 * f3);

                    if (need_df) {
                        for (int k = 0; k < mi; ++k) {
                            const int rk = rows[k];
                            const double dv_k = dv1[rk];
                            b.dmu_vec[static_cast<std::size_t>(k)] = mu[rk] * dv_k;
                            b.diag_wt[static_cast<std::size_t>(k)] = alpha * mu[rk] * (1.0 + alpha * dv_k);
                        }
                        Eigen::Map<const Eigen::MatrixXd> Dt_m(b.Dtilde.data(), mi, mi);
                        Eigen::Map<Eigen::MatrixXd> T_m(b.tmp_m.data(), mi, mi);
                        Eigen::Map<Eigen::MatrixXd> dD_m(b.dDmat.data(), mi, mi);
                        for (int k = 0; k < mi; ++k) {
                            T_m.col(k).noalias() = b.diag_wt[static_cast<std::size_t>(k)] * Dt_m.col(k);
                        }
                        dD_m.noalias() = Dt_m - T_m * Dt_m.transpose();

                        for (int a = 0; a < mi; ++a) {
                            b.dw_vec[static_cast<std::size_t>(a)] =
                                b.dmu_vec[static_cast<std::size_t>(a)] * b.Dmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(a)] +
                                mu[rows[a]] * b.dDmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(a)];
                        }
                        double df1 = 0.0, df2 = 0.0, df3 = 0.0;
                        for (int a = 0; a < mi; ++a) {
                            const double Da = b.Dmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(a)];
                            const double dDa = b.dDmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(a)];
                            df1 += b.dmu_vec[static_cast<std::size_t>(a)] * Da * Da + 2.0 * mu[rows[a]] * Da * dDa;
                        }
                        for (int bb = 0; bb < mi; ++bb) {
                            const double mb = mu[rows[bb]], wb = b.w_vec[static_cast<std::size_t>(bb)];
                            for (int a = 0; a < mi; ++a) {
                                const double Dab = b.Dmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(bb)];
                                const double dDab = b.dDmat[static_cast<std::size_t>(a) + static_cast<std::size_t>(mi) * static_cast<std::size_t>(bb)];
                                df2 += 2.0 * b.dw_vec[static_cast<std::size_t>(a)] * Dab * wb + b.w_vec[static_cast<std::size_t>(a)] * dDab * wb;
                                df3 += 2.0 * b.dmu_vec[static_cast<std::size_t>(a)] * mb * (Dab * Dab * Dab) +
                                       3.0 * mu[rows[a]] * mb * (Dab * Dab) * dDab;
                            }
                        }
                        df_loc.add(3.0 * df1 - 3.0 * df2 - 2.0 * df3);
                    }
                }
            }
            ws.d2_f_blk[static_cast<std::size_t>(blk)] = f_loc.to_double();
            if (need_df) ws.d2_df_blk[static_cast<std::size_t>(blk)] = df_loc.to_double();
        }
    }
    if (fail_flag) fhl::throw_error("Singular cluster matrix in AR1frailtyHL (dord=2)");

    fhl::DoubleDouble F_tot{}, dF_tot{};
    for (int blk = 0; blk < n_blk; ++blk) {
        F_tot.add(ws.d2_f_blk[static_cast<std::size_t>(blk)]);
        if (need_df) dF_tot.add(ws.d2_df_blk[static_cast<std::size_t>(blk)]);
    }
    if (F_out) *F_out = F_tot.to_double();
    if (dF_out) *dF_out = dF_tot.to_double();
}

// Tier-L (n > 500) matrix-free Schur-PCG solver:
// Solves (alpha_sc * H0_zz + prec_sc * IArho) * [Wb | u_z] = [H0_zb | rhs_z_til]
// and S = H0_bb - alpha_sc * H0_bz * Wb -> S_inv, step_b, step_z.
bool ar1_solve_schur_pcg(
    Ar1Workspace &ws,
    int p, int n,
    double alpha_sc, double prec_sc,
    const double *H0_bb, const double *H0_bz,
    const double *rhs_b, const double *rhs_z_til,
    bool solve_step_also,
    double *S_inv_out, double *Wb_out,
    double *step_b_out, double *step_z_out,
    const fhl::PcgConfig &cfg, int nth
) {
    Ar1Prec &prec = ws.prec;
    const fhl::RiskSetView &risk = ws.risk;
    const double *Wi = ws.Wi.data();
    const double *clam0 = ws.clam0.data();
    const double *As = ws.As.data();

    auto hzz_mv = [&](const double *v, double *y) {
        for (int r = 0; r < n; ++r) ws.mv_tmp_n[static_cast<std::size_t>(r)] = Wi[r] * v[r];
        fhl::risk_backward(risk, ws.mv_tmp_n.data(), ws.mv_tmp_m.data(), ws.risk_ws);
        for (int k = 0; k < risk.m; ++k) ws.mv_tmp_m[static_cast<std::size_t>(k)] *= As[k];
        fhl::risk_forward(risk, ws.mv_tmp_m.data(), ws.mv_tmp_f.data(), ws.risk_ws);
        prec.prec_mv(v, ws.mv_prec_tmp.data());
        for (int r = 0; r < n; ++r) {
            const double h0v = Wi[r] * (clam0[r] * v[r] - ws.mv_tmp_f[static_cast<std::size_t>(r)]);
            y[r] = alpha_sc * h0v + prec_sc * ws.mv_prec_tmp[static_cast<std::size_t>(r)];
        }
    };

    auto hzz_precond = [&](const double *r_in, double *z_out) {
        prec.solve_P(r_in, z_out, nth);
    };

    if (rhs_z_til && solve_step_also) {
        const fhl::PcgResult rz = fhl::pcg_solve(n, rhs_z_til, ws.u_z.data(), hzz_mv, hzz_precond, ws.pcg_ws, cfg, nth, true);
        if (!rz.converged) return false;
    } else {
        std::fill_n(ws.u_z.data(), n, 0.0);
    }

    if (p == 0) {
        if (solve_step_also && step_z_out) std::copy_n(ws.u_z.data(), n, step_z_out);
        return true;
    }

    Eigen::Map<const Eigen::MatrixXd> Hbz_map(H0_bz, p, n);
    Eigen::Map<Eigen::MatrixXd>(ws.Hzb_buf.data(), n, p).noalias() = Hbz_map.transpose();

    const fhl::PcgResult rwb = fhl::block_pcg_solve(n, p, ws.Hzb_buf.data(), Wb_out, hzz_mv, hzz_precond, ws.pcg_ws, cfg, nth, true);
    if (!rwb.converged) return false;

    Eigen::Map<const Eigen::MatrixXd> Hbb_map(H0_bb, p, p);
    Eigen::Map<const Eigen::MatrixXd> Wb_map(Wb_out, n, p);
    Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
    S_map.noalias() = Hbb_map - alpha_sc * (Hbz_map * Wb_map);
    for (int j = 0; j < p; ++j) {
        for (int i = j + 1; i < p; ++i) {
            const double avg = 0.5 * (S_map(i, j) + S_map(j, i));
            S_map(i, j) = avg;
            S_map(j, i) = avg;
        }
    }
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
    if (llt_s.info() != Eigen::Success) return false;
    for (int i = 0; i < p; ++i) {
        if (!std::isfinite(S_map(i, i)) || S_map(i, i) <= 0.0) return false;
    }

    if (S_inv_out) {
        Eigen::Map<Eigen::MatrixXd> Si_map(S_inv_out, p, p);
        Si_map.setIdentity();
        llt_s.solveInPlace(Si_map);
        for (int idx = 0; idx < p * p; ++idx) {
            if (!std::isfinite(S_inv_out[idx])) return false;
        }
    }

    if (solve_step_also && rhs_b) {
        Eigen::VectorXd rs = Eigen::Map<const Eigen::VectorXd>(rhs_b, p) - Hbz_map * Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), n);
        Eigen::VectorXd sb = rs;
        llt_s.solveInPlace(sb);
        for (int i = 0; i < p; ++i) {
            if (!std::isfinite(sb[i])) return false;
        }
        if (step_b_out) std::copy_n(sb.data(), p, step_b_out);
        if (step_z_out) {
            Eigen::Map<Eigen::VectorXd>(step_z_out, n).noalias() =
                Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), n) - alpha_sc * (Wb_map * sb);
        }
    }
    return true;
}

// Compute exact 0th+1st order cluster sweep + deterministic preconditioned Lanczos
// for traces of H_til^{-1} = (P_til - R_til)^{-1} where P_til = alpha_sc * diag(mu) + prec_sc * IArho,
// R_til = alpha_sc * diag(w) M diag(a) M^T diag(w).
struct Ar1TraceResult {
    double logdet_Htil = 0.0;
    double tr_M1 = 0.0; // tr(H_til^{-1} I)
    double tr_M2 = 0.0; // tr(H_til^{-1} M_edge) = L2_Htil
    double tr_M3 = 0.0; // tr(H_til^{-1} M_end)
    double tr_G1 = 0.0; // tr(H_til^{-1} G1_zz) if dord >= 1
};

// shortcut: fixed-rank Lanczos (r_lanczos=25/35) for Tier-L traces; upgrade to Takahashi/exact Schur if higher-rank spectrum accuracy needed
bool ar1_eval_traces_tier_l(
    Ar1Workspace &ws,
    int n, int m,
    double alpha_sc, double prec_sc,
    const double *w, const double *clam0, const double *as_vec, const double *mu,
    bool need_g1, const double *dw1, const double *db1, const double *da1,
    int K_mord, const double * const *dw_mord, const double * const *db_mord, const double * const *da_mord,
    double *tr_mord_out,
    bool need_logdet,
    int r_lanczos,
    int nth,
    Ar1TraceResult &out
) {
    out = Ar1TraceResult{};
    if (K_mord > 0 && tr_mord_out) std::fill_n(tr_mord_out, K_mord, 0.0);

    const Ar1Prec &prec = ws.prec;
    const fhl::RiskSetView &risk = ws.risk;
    const int q_act = prec.q_active;
    const int max_cl = std::max(1, prec.max_cl_size);

    if (need_g1) {
        ws.h1_ord_buf.resize(static_cast<std::size_t>(n));
        for (int r = 0; r < n; ++r) ws.h1_vec[static_cast<std::size_t>(r)] = dw1[r] * clam0[r] + w[r] * db1[r];
        for (int idx = 0; idx < n; ++idx) {
            ws.h1_ord_buf[static_cast<std::size_t>(idx)] = ws.h1_vec[static_cast<std::size_t>(prec.cl_rows[static_cast<std::size_t>(idx)])];
        }
    }
    if (K_mord > 0) {
        ws.h1_mord_ord_buf.resize(static_cast<std::size_t>(K_mord) * static_cast<std::size_t>(n));
        for (int km = 0; km < K_mord; ++km) {
            double *h1o = ws.h1_mord_ord_buf.data() + static_cast<std::size_t>(km) * static_cast<std::size_t>(n);
            const double *dw_k = dw_mord[km];
            const double *db_k = db_mord[km];
            for (int idx = 0; idx < n; ++idx) {
                const int r = prec.cl_rows[static_cast<std::size_t>(idx)];
                h1o[idx] = dw_k[r] * clam0[r] + w[r] * db_k[r];
            }
        }
    }

    double logdet_P = 0.0;
    fhl::DoubleDouble L1_0{}, L2_0{}, L3_0{}, tr_P_h1{};
    fhl::DoubleDouble tr_PR{}, tr_PRPM1{}, tr_PRPM2{}, tr_PRPM3{}, tr_PRP_h1{}, tr_P_G1risk{};
    std::vector<fhl::DoubleDouble> tr_P_mord(static_cast<std::size_t>(std::max(1, K_mord)));

    // 0th-order traces via O(n) Takahashi on each tridiagonal cluster block (works for ANY cluster size)
    ws.diag_c_buf.resize(static_cast<std::size_t>(max_cl));
    ws.th_d_buf.resize(static_cast<std::size_t>(max_cl));
    ws.th_l_buf.resize(static_cast<std::size_t>(max_cl));
    ws.inv_d_buf.resize(static_cast<std::size_t>(max_cl));
    ws.inv_sub_buf.resize(static_cast<std::size_t>(max_cl));
    ws.puw_buf.resize(static_cast<std::size_t>(max_cl));

    const double off_val = -prec_sc * prec.rho;
    for (int c = 0; c < q_act; ++c) {
        const int st = prec.cl_ptr[static_cast<std::size_t>(c)];
        const int mi = prec.cl_ptr[static_cast<std::size_t>(c + 1)] - st;
        const int *rows = prec.cl_rows.data() + st;
        for (int a = 0; a < mi; ++a) {
            const int r = rows[a];
            ws.diag_c_buf[static_cast<std::size_t>(a)] = alpha_sc * mu[r] + prec_sc * prec.diag[static_cast<std::size_t>(r)];
        }
        if (!tridiag_takahashi_diag_edge(mi, ws.diag_c_buf.data(), off_val, ws.th_d_buf, ws.th_l_buf,
                                         ws.inv_d_buf, ws.inv_sub_buf, need_logdet ? &logdet_P : nullptr)) {
            return false;
        }
        double l1_c = 0.0;
        for (int a = 0; a < mi; ++a) l1_c += ws.inv_d_buf[static_cast<std::size_t>(a)];
        L1_0.add(l1_c);
        if (mi == 1) {
            L3_0.add(2.0 * ws.inv_d_buf[0]);
        } else {
            L3_0.add(ws.inv_d_buf[0] + ws.inv_d_buf[static_cast<std::size_t>(mi - 1)]);
            double l2_c = 0.0;
            for (int a = 0; a < mi - 1; ++a) l2_c += ws.inv_sub_buf[static_cast<std::size_t>(a)];
            L2_0.add(l2_c);
        }
        if (need_g1) {
            const double *h1c = ws.h1_ord_buf.data() + st;
            double p_h1_c = 0.0;
            for (int a = 0; a < mi; ++a) p_h1_c += ws.inv_d_buf[static_cast<std::size_t>(a)] * h1c[a];
            tr_P_h1.add(p_h1_c);
        }
        for (int km = 0; km < K_mord; ++km) {
            const double *h1c_k = ws.h1_mord_ord_buf.data() + static_cast<std::size_t>(km) * static_cast<std::size_t>(n) + st;
            double p_h1_k = 0.0;
            for (int a = 0; a < mi; ++a) p_h1_k += ws.inv_d_buf[static_cast<std::size_t>(a)] * h1c_k[a];
            tr_P_mord[static_cast<std::size_t>(km)].add(p_h1_k);
        }
    }

    // 1st-order R traces and 0th-order G1_risk traces in ONE O(n + m) sweep using O(m_c) Thomas solve_cluster_P
    ws.u_w.assign(static_cast<std::size_t>(n), 0.0);
    ws.val0.assign(static_cast<std::size_t>(q_act), 0.0);
    ws.val1.assign(static_cast<std::size_t>(q_act), 0.0);
    ws.val2.assign(static_cast<std::size_t>(q_act), 0.0);
    ws.val3.assign(static_cast<std::size_t>(q_act), 0.0);
    if (need_g1) {
        ws.u_dw.assign(static_cast<std::size_t>(n), 0.0);
        ws.val_h1.assign(static_cast<std::size_t>(q_act), 0.0);
        ws.val_wdw.assign(static_cast<std::size_t>(q_act), 0.0);
    }
    std::vector<double> u_dw_mord, val_wdw_mord;
    if (K_mord > 0) {
        u_dw_mord.assign(static_cast<std::size_t>(K_mord) * static_cast<std::size_t>(n), 0.0);
        val_wdw_mord.assign(static_cast<std::size_t>(K_mord) * static_cast<std::size_t>(q_act), 0.0);
        ws.val_prph1_mord_buf.assign(static_cast<std::size_t>(K_mord) * static_cast<std::size_t>(q_act), 0.0);
    }

    ws.dirty_flag.assign(static_cast<std::size_t>(q_act), 0);
    ws.dirty_list.clear();

    fhl::DoubleDouble S0{}, S1{}, S2{}, S3{}, Sh1{}, Swdw{};
    std::vector<fhl::DoubleDouble> Smord_wdw(static_cast<std::size_t>(std::max(1, K_mord)));
    std::vector<fhl::DoubleDouble> Smord_prph1(static_cast<std::size_t>(std::max(1, K_mord)));

    for (int r = m; r >= 1; --r) {
        for (int i = prec.enter_head[static_cast<std::size_t>(r)]; i >= 0; i = prec.enter_next[static_cast<std::size_t>(i)]) {
            const int cl = prec.row_to_cl[static_cast<std::size_t>(i)];
            const int st = prec.cl_ptr[static_cast<std::size_t>(cl)];
            const int p_off = st + prec.row_to_pos[static_cast<std::size_t>(i)];
            ws.u_w[static_cast<std::size_t>(p_off)] += w[i];
            if (need_g1) ws.u_dw[static_cast<std::size_t>(p_off)] += dw1[i];
            for (int km = 0; km < K_mord; ++km) {
                u_dw_mord[static_cast<std::size_t>(km) * static_cast<std::size_t>(n) + static_cast<std::size_t>(p_off)] += dw_mord[km][i];
            }
            if (!ws.dirty_flag[static_cast<std::size_t>(cl)]) {
                ws.dirty_flag[static_cast<std::size_t>(cl)] = 1;
                ws.dirty_list.push_back(cl);
            }
        }
        for (int i = prec.exit_head[static_cast<std::size_t>(r)]; i >= 0; i = prec.exit_next[static_cast<std::size_t>(i)]) {
            const int cl = prec.row_to_cl[static_cast<std::size_t>(i)];
            const int st = prec.cl_ptr[static_cast<std::size_t>(cl)];
            const int p_off = st + prec.row_to_pos[static_cast<std::size_t>(i)];
            ws.u_w[static_cast<std::size_t>(p_off)] -= w[i];
            if (need_g1) ws.u_dw[static_cast<std::size_t>(p_off)] -= dw1[i];
            for (int km = 0; km < K_mord; ++km) {
                u_dw_mord[static_cast<std::size_t>(km) * static_cast<std::size_t>(n) + static_cast<std::size_t>(p_off)] -= dw_mord[km][i];
            }
            if (!ws.dirty_flag[static_cast<std::size_t>(cl)]) {
                ws.dirty_flag[static_cast<std::size_t>(cl)] = 1;
                ws.dirty_list.push_back(cl);
            }
        }

        for (int cl : ws.dirty_list) {
            ws.dirty_flag[static_cast<std::size_t>(cl)] = 0;
            const int st = prec.cl_ptr[static_cast<std::size_t>(cl)];
            const int mi = prec.cl_ptr[static_cast<std::size_t>(cl + 1)] - st;
            const double *uw = ws.u_w.data() + st;
            double *puw = ws.puw_buf.data();
            prec.solve_cluster_P(cl, uw, puw);

            double v0 = 0.0, v1 = 0.0, v2 = 0.0;
            for (int a = 0; a < mi; ++a) {
                const double pa = puw[a];
                v0 += uw[a] * pa;
                v1 += pa * pa;
            }
            for (int a = 0; a < mi - 1; ++a) v2 += puw[a] * puw[a + 1];
            const double v3 = (mi == 1) ? (2.0 * puw[0] * puw[0]) : (puw[0] * puw[0] + puw[mi - 1] * puw[mi - 1]);

            S0.add(v0 - ws.val0[static_cast<std::size_t>(cl)]); ws.val0[static_cast<std::size_t>(cl)] = v0;
            S1.add(v1 - ws.val1[static_cast<std::size_t>(cl)]); ws.val1[static_cast<std::size_t>(cl)] = v1;
            S2.add(v2 - ws.val2[static_cast<std::size_t>(cl)]); ws.val2[static_cast<std::size_t>(cl)] = v2;
            S3.add(v3 - ws.val3[static_cast<std::size_t>(cl)]); ws.val3[static_cast<std::size_t>(cl)] = v3;

            if (need_g1) {
                const double *h1c = ws.h1_ord_buf.data() + st;
                const double *udw = ws.u_dw.data() + st;
                double vh1 = 0.0, vwdw = 0.0;
                for (int a = 0; a < mi; ++a) {
                    const double pa = puw[a];
                    vh1 += h1c[a] * (pa * pa);
                    vwdw += pa * udw[a];
                }
                Sh1.add(vh1 - ws.val_h1[static_cast<std::size_t>(cl)]); ws.val_h1[static_cast<std::size_t>(cl)] = vh1;
                Swdw.add(vwdw - ws.val_wdw[static_cast<std::size_t>(cl)]); ws.val_wdw[static_cast<std::size_t>(cl)] = vwdw;
            }
            for (int km = 0; km < K_mord; ++km) {
                const double *h1c_k = ws.h1_mord_ord_buf.data() + static_cast<std::size_t>(km) * static_cast<std::size_t>(n) + st;
                const double *udw_km = u_dw_mord.data() + static_cast<std::size_t>(km) * static_cast<std::size_t>(n) + st;
                double vh1_k = 0.0, vwdw_k = 0.0;
                for (int a = 0; a < mi; ++a) {
                    const double pa = puw[a];
                    vh1_k += h1c_k[a] * (pa * pa);
                    vwdw_k += pa * udw_km[a];
                }
                const std::size_t vidx = static_cast<std::size_t>(km) * static_cast<std::size_t>(q_act) + static_cast<std::size_t>(cl);
                Smord_prph1[static_cast<std::size_t>(km)].add(vh1_k - ws.val_prph1_mord_buf[vidx]);
                ws.val_prph1_mord_buf[vidx] = vh1_k;
                Smord_wdw[static_cast<std::size_t>(km)].add(vwdw_k - val_wdw_mord[vidx]);
                val_wdw_mord[vidx] = vwdw_k;
            }
        }
        ws.dirty_list.clear();

        const int k = risk.ord[r - 1] - 1;
        const double ak = as_vec[k];
        const double a_sc_k = alpha_sc * ak;
        const double s0_cur = S0.to_double();
        tr_PR.add(a_sc_k * s0_cur);
        tr_PRPM1.add(a_sc_k * S1.to_double());
        tr_PRPM2.add(a_sc_k * S2.to_double());
        tr_PRPM3.add(a_sc_k * S3.to_double());
        if (need_g1) {
            tr_PRP_h1.add(a_sc_k * Sh1.to_double());
            tr_P_G1risk.add(2.0 * ak * Swdw.to_double() + da1[k] * s0_cur);
        }
        for (int km = 0; km < K_mord; ++km) {
            tr_P_mord[static_cast<std::size_t>(km)].add(
                a_sc_k * Smord_prph1[static_cast<std::size_t>(km)].to_double() -
                (2.0 * ak * Smord_wdw[static_cast<std::size_t>(km)].to_double() + da_mord[km][k] * s0_cur)
            );
        }
    }

    // Deterministic Preconditioned Lanczos on (P_til, R_til)
    ws.lan_u0.resize(static_cast<std::size_t>(n));
    ws.lan_r.resize(static_cast<std::size_t>(n));
    ws.lan_z.resize(static_cast<std::size_t>(n));
    ws.lan_Pz.resize(static_cast<std::size_t>(n));
    ws.lan_Rq.resize(static_cast<std::size_t>(n));
    ws.lan_Q.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(r_lanczos));
    ws.lan_PQ.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(r_lanczos));

    auto r_til_mv = [&](const double *v, double *y) {
        for (int r = 0; r < n; ++r) ws.mv_tmp_n[static_cast<std::size_t>(r)] = w[r] * v[r];
        fhl::risk_backward(risk, ws.mv_tmp_n.data(), ws.mv_tmp_m.data(), ws.risk_ws);
        for (int k = 0; k < m; ++k) ws.mv_tmp_m[static_cast<std::size_t>(k)] *= as_vec[k];
        fhl::risk_forward(risk, ws.mv_tmp_m.data(), ws.mv_tmp_f.data(), ws.risk_ws);
        for (int r = 0; r < n; ++r) y[r] = alpha_sc * w[r] * ws.mv_tmp_f[static_cast<std::size_t>(r)];
    };

    auto p_til_mv = [&](const double *v, double *y) {
        prec.prec_mv(v, ws.mv_prec_tmp.data());
        for (int r = 0; r < n; ++r) {
            y[r] = alpha_sc * mu[r] * v[r] + prec_sc * ws.mv_prec_tmp[static_cast<std::size_t>(r)];
        }
    };

    // Permutation-invariant deterministic initial vector
    for (int c = 0; c < q_act; ++c) {
        const int st = prec.cl_ptr[static_cast<std::size_t>(c)];
        const int mi = prec.cl_ptr[static_cast<std::size_t>(c + 1)] - st;
        for (int k = 0; k < mi; ++k) {
            ws.lan_u0[static_cast<std::size_t>(prec.cl_rows[static_cast<std::size_t>(st + k)])] =
                1.0 + 0.1 * std::sin(static_cast<double>(k + 1));
        }
    }
    r_til_mv(ws.lan_u0.data(), ws.lan_r.data());
    prec.solve_P(ws.lan_r.data(), ws.lan_z.data(), nth);
    p_til_mv(ws.lan_z.data(), ws.lan_Pz.data());
    double beta0 = std::sqrt(std::max(0.0, fhl::fast_det_dot(n, ws.lan_z.data(), ws.lan_Pz.data(), ws.pcg_ws.block_buf, nth)));

    int k_eff = 0;
    ws.alpha_lan_buf.assign(static_cast<std::size_t>(r_lanczos), 0.0);
    ws.beta_lan_buf.assign(static_cast<std::size_t>(r_lanczos), 0.0);
    std::vector<double> &alpha_lan = ws.alpha_lan_buf;
    std::vector<double> &beta_lan = ws.beta_lan_buf;

    if (beta0 > 0.0) {
        const double inv_b0 = 1.0 / beta0;
        double *q0 = ws.lan_Q.data();
        double *pq0 = ws.lan_PQ.data();
        for (int r = 0; r < n; ++r) {
            q0[r] = ws.lan_z[static_cast<std::size_t>(r)] * inv_b0;
            pq0[r] = ws.lan_Pz[static_cast<std::size_t>(r)] * inv_b0;
        }
        for (int j = 0; j < r_lanczos; ++j) {
            k_eff = j + 1;
            const double *qj = ws.lan_Q.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
            r_til_mv(qj, ws.lan_Rq.data());
            prec.solve_P(ws.lan_Rq.data(), ws.lan_z.data(), nth);
            if (j > 0) {
                const double bj_prev = beta_lan[static_cast<std::size_t>(j - 1)];
                const double *qj_prev = ws.lan_Q.data() + static_cast<std::size_t>(j - 1) * static_cast<std::size_t>(n);
                for (int r = 0; r < n; ++r) ws.lan_z[static_cast<std::size_t>(r)] -= bj_prev * qj_prev[r];
            }
            // Deterministic 2-pass Eigen CGS P-reorthogonalization (single-threaded -DEIGEN_DONT_PARALLELIZE)
            Eigen::Map<const Eigen::MatrixXd> Q_cur(ws.lan_Q.data(), n, j + 1);
            Eigen::Map<const Eigen::MatrixXd> PQ_cur(ws.lan_PQ.data(), n, j + 1);
            Eigen::Map<Eigen::VectorXd> z_vec(ws.lan_z.data(), n);
            ws.lan_row_buf.resize(static_cast<std::size_t>(j + 1));
            Eigen::Map<Eigen::VectorXd> h_vec(ws.lan_row_buf.data(), j + 1);
            h_vec.noalias() = PQ_cur.transpose() * z_vec;
            z_vec.noalias() -= Q_cur * h_vec;
            double aj = h_vec[j];
            h_vec.noalias() = PQ_cur.transpose() * z_vec;
            z_vec.noalias() -= Q_cur * h_vec;
            aj += h_vec[j];
            alpha_lan[static_cast<std::size_t>(j)] = aj;

            if (j + 1 >= r_lanczos) break;
            p_til_mv(ws.lan_z.data(), ws.lan_Pz.data());
            const double nz = fhl::fast_det_dot(n, ws.lan_z.data(), ws.lan_Pz.data(), ws.pcg_ws.block_buf, nth);
            const double bj = (nz > 0.0) ? std::sqrt(nz) : 0.0;
            if (bj <= 1e-13 * beta0) break;
            beta_lan[static_cast<std::size_t>(j)] = bj;
            const double inv_bj = 1.0 / bj;
            double *q_next = ws.lan_Q.data() + static_cast<std::size_t>(j + 1) * static_cast<std::size_t>(n);
            double *pq_next = ws.lan_PQ.data() + static_cast<std::size_t>(j + 1) * static_cast<std::size_t>(n);
            for (int r = 0; r < n; ++r) {
                q_next[r] = ws.lan_z[static_cast<std::size_t>(r)] * inv_bj;
                pq_next[r] = ws.lan_Pz[static_cast<std::size_t>(r)] * inv_bj;
            }
        }
    }

    fhl::DoubleDouble lan_M1{}, lan_M2{}, lan_M3{}, lan_h1{}, lan_G1r{}, lan_ld{};
    std::vector<fhl::DoubleDouble> lan_mord(static_cast<std::size_t>(std::max(1, K_mord)));

    if (k_eff > 0) {
        Eigen::MatrixXd T_lan = Eigen::MatrixXd::Zero(k_eff, k_eff);
        for (int j = 0; j < k_eff; ++j) {
            T_lan(j, j) = alpha_lan[static_cast<std::size_t>(j)];
            if (j + 1 < k_eff) {
                T_lan(j, j + 1) = beta_lan[static_cast<std::size_t>(j)];
                T_lan(j + 1, j) = beta_lan[static_cast<std::size_t>(j)];
            }
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(T_lan);
        const auto &evals = eig.eigenvalues();
        const auto &evecs = eig.eigenvectors();

        // Reuse ws.lan_PQ (dead after Lanczos loop) for V_m = Q_m * evecs (zero extra n x k_eff matrix!)
        Eigen::Map<const Eigen::MatrixXd> Q_m(ws.lan_Q.data(), n, k_eff);
        Eigen::Map<Eigen::MatrixXd> V_m(ws.lan_PQ.data(), n, k_eff);
        V_m.noalias() = Q_m * evecs;

        if (need_g1 || K_mord > 0) {
            ws.lan_fdw.resize(static_cast<std::size_t>(m));
            ws.lan_n_buf.resize(static_cast<std::size_t>(n));
        }

        // Reuse ws.lan_Q (dead after V_m = Q_m * evecs) for transposed W_T (k_eff x n) so M2 edge lookup is cache-contiguous
        ws.lan_u0.assign(static_cast<std::size_t>(n), 0.0); // diag_w: sum_j w_ge2 * vj[r]^2
        Eigen::Map<Eigen::MatrixXd> Wt_m(ws.lan_Q.data(), k_eff, n);
        Wt_m.noalias() = V_m.transpose();

        for (int j = 0; j < k_eff; ++j) {
            double lam = evals[j];
            if (lam < 0.0) lam = 0.0;
            if (lam > 1.0 - 1e-12) lam = 1.0 - 1e-12;
            const double w_ge1 = lam / (1.0 - lam);
            const double w_ge2 = (lam * lam) / (1.0 - lam);
            const double *vj = V_m.col(j).data();

            if (need_logdet) {
                lan_ld.add(std::log(1.0 - lam) + lam);
            }
            for (int r = 0; r < n; ++r) {
                ws.lan_u0[static_cast<std::size_t>(r)] += w_ge2 * vj[r] * vj[r];
            }

            if (need_g1 || K_mord > 0) {
                for (int r = 0; r < n; ++r) ws.lan_n_buf[static_cast<std::size_t>(r)] = w[r] * vj[r];
                fhl::risk_backward(risk, ws.lan_n_buf.data(), ws.mv_tmp_m.data(), ws.risk_ws);
                const double *fw_j = ws.mv_tmp_m.data();

                if (need_g1) {
                    for (int r = 0; r < n; ++r) ws.lan_n_buf[static_cast<std::size_t>(r)] = dw1[r] * vj[r];
                    fhl::risk_backward(risk, ws.lan_n_buf.data(), ws.lan_fdw.data(), ws.risk_ws);
                    double g1r = 0.0;
                    for (int k = 0; k < m; ++k) {
                        const double fwk = fw_j[k];
                        g1r += 2.0 * as_vec[k] * fwk * ws.lan_fdw[static_cast<std::size_t>(k)] + da1[k] * fwk * fwk;
                    }
                    lan_G1r.add(w_ge1 * g1r);
                }
                for (int km = 0; km < K_mord; ++km) {
                    double vh1_k = 0.0;
                    for (int r = 0; r < n; ++r) {
                        const double h1r = dw_mord[km][r] * clam0[r] + w[r] * db_mord[km][r];
                        vh1_k += h1r * vj[r] * vj[r];
                    }
                    for (int r = 0; r < n; ++r) ws.lan_n_buf[static_cast<std::size_t>(r)] = dw_mord[km][r] * vj[r];
                    fhl::risk_backward(risk, ws.lan_n_buf.data(), ws.lan_fdw.data(), ws.risk_ws);
                    double g1r_k = 0.0;
                    for (int k = 0; k < m; ++k) {
                        const double fwk = fw_j[k];
                        g1r_k += 2.0 * as_vec[k] * fwk * ws.lan_fdw[static_cast<std::size_t>(k)] + da_mord[km][k] * fwk * fwk;
                    }
                    lan_mord[static_cast<std::size_t>(km)].add(w_ge2 * vh1_k - w_ge1 * g1r_k);
                }
            }
        }

        // Compute lan_M1, lan_M3, lan_h1 in a single n-pass, and lan_M2 in a single contiguous n_edges pass
        ws.lan_row_buf.resize(static_cast<std::size_t>(k_eff));
        for (int j = 0; j < k_eff; ++j) {
            double lam = evals[j];
            if (lam < 0.0) lam = 0.0;
            if (lam > 1.0 - 1e-12) lam = 1.0 - 1e-12;
            ws.lan_row_buf[static_cast<std::size_t>(j)] = (lam * lam) / (1.0 - lam);
        }
        double m1_sum = 0.0, m3_sum = 0.0, h1_sum = 0.0;
        for (int r = 0; r < n; ++r) {
            const double dw = ws.lan_u0[static_cast<std::size_t>(r)];
            m1_sum += dw;
            const int rl = prec.role[static_cast<std::size_t>(r)];
            if (rl == 0) m3_sum += 2.0 * dw;
            else if (rl == 1) m3_sum += dw;
            if (need_g1) h1_sum += ws.h1_vec[static_cast<std::size_t>(r)] * dw;
        }
        lan_M1.add(m1_sum);
        lan_M3.add(m3_sum);
        if (need_g1) lan_h1.add(h1_sum);

        double m2_sum = 0.0;
        const double *wt_p = ws.lan_Q.data();
        const double *w2_p = ws.lan_row_buf.data();
        for (int e = 0; e < prec.n_edges; ++e) {
            const double *vu = wt_p + static_cast<std::size_t>(prec.edge_u[static_cast<std::size_t>(e)]) * static_cast<std::size_t>(k_eff);
            const double *vv = wt_p + static_cast<std::size_t>(prec.edge_v[static_cast<std::size_t>(e)]) * static_cast<std::size_t>(k_eff);
            double s = 0.0;
            for (int j = 0; j < k_eff; ++j) s += w2_p[j] * vu[j] * vv[j];
            m2_sum += s;
        }
        lan_M2.add(m2_sum);
    }

    out.logdet_Htil = logdet_P - tr_PR.to_double() + lan_ld.to_double();
    out.tr_M1 = L1_0.to_double() + tr_PRPM1.to_double() + lan_M1.to_double();
    out.tr_M2 = L2_0.to_double() + tr_PRPM2.to_double() + lan_M2.to_double();
    out.tr_M3 = L3_0.to_double() + tr_PRPM3.to_double() + lan_M3.to_double();
    if (need_g1) {
        out.tr_G1 = (tr_P_h1.to_double() + tr_PRP_h1.to_double() + lan_h1.to_double()) -
                    (tr_P_G1risk.to_double() + lan_G1r.to_double());
    }
    for (int km = 0; km < K_mord; ++km) {
        tr_mord_out[km] = tr_P_mord[static_cast<std::size_t>(km)].to_double() + lan_mord[static_cast<std::size_t>(km)].to_double();
    }
    return true;
}

void ar1_step_core(
    Ar1Workspace &ws,
    int n, int p, int m,
    const double *x, const double *del, const double *di,
    const double *beta_h0, const double *v_h0, double alpha_h0_in,
    int mord, int dord, int varfixed, int varnonneg,
    double rho_0, int tier, bool need_full_hinv_out,
    double *beta_h, double *v_h, double *alpha_h0_out, double *alpha_h_out,
    double *dft, double *Hinv_out, double *clam0_out, double *se_beta_h,
    double *rho_out, double *se_rho_out, int *rho_capped_out
) {
    if (rho_capped_out) *rho_capped_out = 0;
    const int r_tot = p + n;
    const fhl::XZDesignView xzv = ws.xz.view();
    Ar1Prec &prec = ws.prec;

    // MOD-06 Fixed-Zero Cox limit: alpha = 0, v = 0, skip rho update
    if (varfixed && alpha_h0_in <= 0.0) {
        *alpha_h0_out = 0.0;
        *alpha_h_out = 0.0;
        std::fill_n(v_h, n, 0.0);
        std::fill_n(dft, r_tot, 0.0);
        if (Hinv_out) std::fill_n(Hinv_out, static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(r_tot), 0.0);

        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
            Eigen::Map<Eigen::VectorXd>(ws.muh.data(), n).noalias() = X_map * Eigen::Map<const Eigen::VectorXd>(beta_h0, p);
        } else {
            std::fill_n(ws.muh.data(), n, 0.0);
        }
        for (int r = 0; r < n; ++r) {
            const double wi = std::exp(ws.muh[static_cast<std::size_t>(r)]);
            if (!std::isfinite(wi)) fhl::throw_error("Overflow in AR1frailtyHL (exp(eta))");
            ws.Wi[static_cast<std::size_t>(r)] = wi;
        }
        fhl::risk_backward(ws.risk, ws.Wi.data(), ws.denom.data(), ws.risk_ws);
        for (int k = 0; k < m; ++k) {
            const double den = ws.denom[static_cast<std::size_t>(k)];
            if (!std::isfinite(den) || den <= 0.0) fhl::throw_error("Degenerate risk denominator in AR1frailtyHL");
            const double c0 = di[k] / den;
            ws.cla0[static_cast<std::size_t>(k)] = c0;
            ws.As[static_cast<std::size_t>(k)] = (c0 * c0) / di[k];
        }
        fhl::risk_forward(ws.risk, ws.cla0.data(), clam0_out, ws.risk_ws);
        for (int r = 0; r < n; ++r) ws.res_vec[static_cast<std::size_t>(r)] = del[r] - ws.Wi[static_cast<std::size_t>(r)] * clam0_out[r];
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
            Eigen::Map<Eigen::VectorXd>(dft, p).noalias() = X_map.transpose() * Eigen::Map<const Eigen::VectorXd>(ws.res_vec.data(), n);
            if (tier == 0) {
                fhl::gram0(xzv, true, ws.risk, ws.Wi.data(), clam0_out, ws.As.data(), ws.H0.data(), ws.gram_ws);
                Eigen::MatrixXd H0_bb = Eigen::Map<const Eigen::MatrixXd>(ws.H0.data(), r_tot, r_tot).topLeftCorner(p, p);
                Eigen::MatrixXd H0_bb_inv(p, p);
                if (!ws.solver.solve_inv(H0_bb.data(), H0_bb_inv.data(), p)) fhl::throw_error("Singular matrix in AR1frailtyHL (Cox limit H0_bb)");
                if (Hinv_out) Eigen::Map<Eigen::MatrixXd>(Hinv_out, r_tot, r_tot).topLeftCorner(p, p) = H0_bb_inv;
                Eigen::VectorXd step_b = H0_bb_inv * Eigen::Map<const Eigen::VectorXd>(dft, p);
                for (int r = 0; r < p; ++r) {
                    beta_h[r] = beta_h0[r] + step_b[r];
                    se_beta_h[r] = std::sqrt(std::max(0.0, H0_bb_inv(r, r)));
                }
            } else {
                fhl::build_x_blocks(xzv, ws.risk, ws.Wi.data(), clam0_out, ws.As.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);
                if (!ws.solver.solve_inv(ws.H0_bb.data(), ws.S_inv.data(), p)) fhl::throw_error("Singular matrix in AR1frailtyHL (Cox limit H0_bb)");
                if (Hinv_out) Eigen::Map<Eigen::MatrixXd>(Hinv_out, r_tot, r_tot).topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                Eigen::VectorXd step_b = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p) * Eigen::Map<const Eigen::VectorXd>(dft, p);
                for (int r = 0; r < p; ++r) {
                    beta_h[r] = beta_h0[r] + step_b[r];
                    se_beta_h[r] = std::sqrt(std::max(0.0, ws.S_inv[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(p)]));
                }
            }
        }
        *rho_out = rho_0;
        *se_rho_out = 0.0;
        return;
    }

    const double alpha_h0 = (!varfixed && alpha_h0_in < 1e-6) ? 1e-6 : ((alpha_h0_in < 1e-30) ? 1e-30 : alpha_h0_in);
    double alpha_h = alpha_h0;
    *alpha_h0_out = alpha_h0;
    const bool use_scaled = (alpha_h0 <= 1e-3);
    const double ial = 1.0 / alpha_h;

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
        Eigen::Map<Eigen::VectorXd>(ws.muh.data(), n).noalias() = X_map * Eigen::Map<const Eigen::VectorXd>(beta_h0, p);
    } else {
        std::fill_n(ws.muh.data(), n, 0.0);
    }
    for (int r = 0; r < n; ++r) {
        ws.muh[static_cast<std::size_t>(r)] += v_h0[r];
        const double wi = std::exp(ws.muh[static_cast<std::size_t>(r)]);
        if (!std::isfinite(wi)) fhl::throw_error("Overflow in AR1frailtyHL (exp(eta))");
        ws.Wi[static_cast<std::size_t>(r)] = wi;
    }

    fhl::risk_backward(ws.risk, ws.Wi.data(), ws.denom.data(), ws.risk_ws);
    for (int k = 0; k < m; ++k) {
        const double den = ws.denom[static_cast<std::size_t>(k)];
        if (!std::isfinite(den) || den <= 0.0) fhl::throw_error("Degenerate risk denominator in AR1frailtyHL");
        const double c0 = di[k] / den;
        ws.cla0[static_cast<std::size_t>(k)] = c0;
        ws.As[static_cast<std::size_t>(k)] = (c0 * c0) / di[k];
    }
    fhl::risk_forward(ws.risk, ws.cla0.data(), clam0_out, ws.risk_ws);
    std::copy_n(clam0_out, n, ws.clam0.data());

    for (int r = 0; r < n; ++r) ws.res_vec[static_cast<std::size_t>(r)] = del[r] - ws.Wi[static_cast<std::size_t>(r)] * clam0_out[r];
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
        Eigen::Map<Eigen::VectorXd>(ws.dft1.data(), p).noalias() = X_map.transpose() * Eigen::Map<const Eigen::VectorXd>(ws.res_vec.data(), n);
    }

    prec.prec_mv(v_h0, ws.IArho_v0.data());
    for (int r = 0; r < n; ++r) dft[p + r] = ws.res_vec[static_cast<std::size_t>(r)] - ial * ws.IArho_v0[static_cast<std::size_t>(r)];

    if (tier == 0) {
        // Dense Regime S (n <= 500)
        const std::size_t rr_len = static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(r_tot);
        const std::size_t nn_len = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
        fhl::gram0(xzv, true, ws.risk, ws.Wi.data(), clam0_out, ws.As.data(), ws.H0.data(), ws.gram_ws);

        if (mord == 1 && p > 0) {
            if (use_scaled) {
                for (int c = 0; c < n; ++c) {
                    for (int r = 0; r < n; ++r) {
                        ws.zmatz_u[static_cast<std::size_t>(r) + static_cast<std::size_t>(n) * static_cast<std::size_t>(c)] =
                            alpha_h0 * ws.H0[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + c)];
                    }
                }
                prec.add_scaled_prec(ws.zmatz_u.data(), n, 0, 1.0);
                if (!ws.solver.solve_inv(ws.zmatz_u.data(), ws.dinv.data(), n)) fhl::throw_error("Singular matrix in AR1frailtyHL (zmatz_u)");
                for (std::size_t idx = 0; idx < nn_len; ++idx) ws.dinv[idx] *= alpha_h0;
            } else {
                for (int c = 0; c < n; ++c) {
                    std::copy_n(ws.H0.data() + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(r_tot) + p,
                                n, ws.zmatz_u.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(n));
                }
                prec.add_scaled_prec(ws.zmatz_u.data(), n, 0, ial);
                if (!ws.solver.solve_inv(ws.zmatz_u.data(), ws.dinv.data(), n)) fhl::throw_error("Singular matrix in AR1frailtyHL (zmatz_u)");
            }

            std::vector<const double *> dw_p(static_cast<std::size_t>(p)), db_p(static_cast<std::size_t>(p)), da_p(static_cast<std::size_t>(p));
            std::vector<double> ad1_v(static_cast<std::size_t>(p));
            Eigen::Map<const Eigen::MatrixXd> dinv_m(ws.dinv.data(), n, n);
            for (int k = 0; k < p; ++k) {
                double *dmu0_col = ws.dmu0_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *dc_col = ws.dc.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *da_col = ws.temp4_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
                dw_p[static_cast<std::size_t>(k)] = dmu0_col;
                db_p[static_cast<std::size_t>(k)] = dc_col;
                da_p[static_cast<std::size_t>(k)] = da_col;
                Eigen::Map<const Eigen::VectorXd> g_zk(ws.H0.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(r_tot) + p, n);
                Eigen::Map<Eigen::VectorXd> dv_m(ws.dv_k.data(), n);
                dv_m.noalias() = -(dinv_m * g_zk);
                const double *x_col = x + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                for (int r = 0; r < n; ++r) dmu0_col[r] = ws.Wi[static_cast<std::size_t>(r)] * (x_col[r] + dv_m[r]);
                fhl::risk_backward(ws.risk, dmu0_col, ws.mt_wxz.data(), ws.risk_ws);
                for (int j = 0; j < m; ++j) {
                    const double dcl = -ws.As[static_cast<std::size_t>(j)] * ws.mt_wxz[static_cast<std::size_t>(j)];
                    ws.dcla0b_k[static_cast<std::size_t>(j)] = dcl;
                    da_col[j] = (2.0 * ws.cla0[static_cast<std::size_t>(j)] / di[j]) * dcl;
                }
                fhl::risk_forward(ws.risk, ws.dcla0b_k.data(), dc_col, ws.risk_ws);
            }
            fhl::gram1_trace_batch(xzv, false, ws.risk, ws.dinv.data(), ws.Wi.data(), clam0_out, ws.As.data(),
                                   p, dw_p.data(), db_p.data(), da_p.data(), ad1_v.data(), ws.gram_ws);
            for (int k = 0; k < p; ++k) ws.dft1[static_cast<std::size_t>(k)] -= 0.5 * ad1_v[static_cast<std::size_t>(k)];
        }
        for (int r = 0; r < p; ++r) dft[r] = ws.dft1[static_cast<std::size_t>(r)];

        std::copy_n(ws.H0.data(), rr_len, ws.H.data());
        prec.add_scaled_prec(ws.H.data(), r_tot, p, ial);

        if (use_scaled) {
            for (int r = 0; r < n; ++r) ws.alpha_dft_z[static_cast<std::size_t>(r)] = alpha_h0 * ws.res_vec[static_cast<std::size_t>(r)] - ws.IArho_v0[static_cast<std::size_t>(r)];
            // Schur scaled eval on H0_zz
            Eigen::MatrixXd sc_H22(n, n), sc_H22_inv(n, n);
            for (int c = 0; c < n; ++c) {
                for (int r = 0; r < n; ++r) sc_H22(r, c) = alpha_h0 * ws.H0[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + c)];
            }
            prec.add_scaled_prec(sc_H22.data(), n, 0, 1.0);
            if (!ws.solver.solve_inv(sc_H22.data(), sc_H22_inv.data(), n)) fhl::throw_error("Singular matrix in AR1frailtyHL (scaled H)");
            std::copy_n(sc_H22_inv.data(), nn_len, ws.H22_oa.data());

            if (p > 0) {
                Eigen::MatrixXd B_sc(n, p), WB_sc(n, p), S_bb(p, p), S_inv(p, p);
                Eigen::Map<const Eigen::MatrixXd> H0_m(ws.H0.data(), r_tot, r_tot);
                S_bb = H0_m.topLeftCorner(p, p);
                B_sc = H0_m.bottomLeftCorner(n, p);
                WB_sc.noalias() = sc_H22_inv * B_sc;
                S_bb.noalias() -= alpha_h0 * (B_sc.transpose() * WB_sc);
                if (!ws.solver.solve_inv(S_bb.data(), S_inv.data(), p)) fhl::throw_error("Singular matrix in AR1frailtyHL (scaled H)");

                Eigen::VectorXd vtmp = sc_H22_inv * Eigen::Map<const Eigen::VectorXd>(ws.alpha_dft_z.data(), n);
                Eigen::VectorXd sb = S_inv * (Eigen::Map<const Eigen::VectorXd>(dft, p) - B_sc.transpose() * vtmp);
                std::copy_n(sb.data(), p, ws.step_all.data());
                Eigen::Map<Eigen::VectorXd>(ws.step_all.data() + p, n).noalias() = vtmp - alpha_h0 * (WB_sc * sb);

                Eigen::MatrixXd K_bp = S_inv * WB_sc.transpose();
                Eigen::Map<Eigen::MatrixXd>(ws.Hzz_oa.data(), n, n).noalias() = sc_H22_inv + alpha_h0 * (WB_sc * K_bp);
                Eigen::Map<Eigen::MatrixXd> Hi_m(ws.Hinv.data(), r_tot, r_tot);
                Hi_m.topLeftCorner(p, p) = S_inv;
                Hi_m.topRightCorner(p, n).noalias() = -alpha_h0 * K_bp;
                Hi_m.bottomLeftCorner(n, p).noalias() = -alpha_h0 * K_bp.transpose();
                Hi_m.bottomRightCorner(n, n).noalias() = alpha_h0 * Eigen::Map<const Eigen::MatrixXd>(ws.Hzz_oa.data(), n, n);
            } else {
                Eigen::Map<Eigen::VectorXd>(ws.step_all.data(), n).noalias() =
                    sc_H22_inv * Eigen::Map<const Eigen::VectorXd>(ws.alpha_dft_z.data(), n);
                std::copy_n(sc_H22_inv.data(), nn_len, ws.Hzz_oa.data());
                for (std::size_t idx = 0; idx < nn_len; ++idx) ws.Hinv[idx] = alpha_h0 * sc_H22_inv.data()[idx];
            }
        } else {
            const bool inv_ok = (p > 0)
                ? ws.solver.lognormal_inverse(ws.H.data(), p, n, nullptr, ws.Hinv.data(), ws.H22.data())
                : ws.solver.solve_inv(ws.H.data(), ws.Hinv.data(), r_tot);
            if (!inv_ok) fhl::throw_error("Singular matrix in AR1frailtyHL (H)");
            if (p == 0) std::copy_n(ws.Hinv.data(), nn_len, ws.H22.data());
            Eigen::Map<Eigen::VectorXd>(ws.step_all.data(), r_tot).noalias() =
                Eigen::Map<const Eigen::MatrixXd>(ws.Hinv.data(), r_tot, r_tot) * Eigen::Map<const Eigen::VectorXd>(dft, r_tot);
        }

        for (int r = 0; r < p; ++r) {
            beta_h[r] = beta_h0[r] + ws.step_all[static_cast<std::size_t>(r)];
            se_beta_h[r] = std::sqrt(std::max(0.0, ws.Hinv[static_cast<std::size_t>(r) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(r)]));
        }
        for (int r = 0; r < n; ++r) v_h[r] = v_h0[r] + ws.step_all[static_cast<std::size_t>(p + r)];
        if (Hinv_out) std::copy_n(ws.Hinv.data(), rr_len, Hinv_out);

        prec.prec_mv(v_h, ws.IArho_vh.data());
        const double nonneg_adj = varnonneg ? 2.0 : 0.0;

        if (dord == 0) {
            fhl::DoubleDouble tr_hinv_IArho_oa{}, v_IArho_v{};
            for (int j = 0; j < n; ++j) {
                v_IArho_v.add(v_h[j] * ws.IArho_vh[static_cast<std::size_t>(j)]);
                const double h_jj = use_scaled
                    ? ws.Hzz_oa[static_cast<std::size_t>(j) + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)]
                    : ws.Hinv[static_cast<std::size_t>(p + j) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + j)];
                tr_hinv_IArho_oa.add(prec.diag[static_cast<std::size_t>(j)] * h_jj);
            }
            for (int e = 0; e < prec.n_edges; ++e) {
                const int u = prec.edge_u[static_cast<std::size_t>(e)], w = prec.edge_v[static_cast<std::size_t>(e)];
                const double h_uw = use_scaled
                    ? ws.Hzz_oa[static_cast<std::size_t>(u) + static_cast<std::size_t>(n) * static_cast<std::size_t>(w)]
                    : ws.Hinv[static_cast<std::size_t>(p + u) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + w)];
                const double h_wu = use_scaled
                    ? ws.Hzz_oa[static_cast<std::size_t>(w) + static_cast<std::size_t>(n) * static_cast<std::size_t>(u)]
                    : ws.Hinv[static_cast<std::size_t>(p + w) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + u)];
                tr_hinv_IArho_oa.add(-prec.rho * (h_uw + h_wu));
            }
            const double gamma0 = use_scaled ? tr_hinv_IArho_oa.to_double() : (tr_hinv_IArho_oa.to_double() / alpha_h);
            const double viv = v_IArho_v.to_double();
            if (!varfixed) {
                const double denom_a = static_cast<double>(n) - gamma0 - nonneg_adj;
                const double a_old = alpha_h;
                if (!std::isfinite(viv) || !std::isfinite(denom_a)) fhl::throw_error("Singular dispersion update in AR1frailtyHL");
                if (denom_a <= 0.0) alpha_h = (viv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
                else {
                    const double a_raw = viv / denom_a;
                    const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                    alpha_h = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
                }
            }
        } else {
            const double ial2 = ial * ial;
            if (use_scaled) {
                for (int r = 0; r < n; ++r) ws.c_vh1[static_cast<std::size_t>(r)] = ws.IArho_vh[static_cast<std::size_t>(r)] / alpha_h;
                Eigen::Map<Eigen::VectorXd>(ws.dv1.data(), n).noalias() =
                    Eigen::Map<const Eigen::MatrixXd>(ws.H22_oa.data(), n, n) * Eigen::Map<const Eigen::VectorXd>(ws.c_vh1.data(), n);
            } else {
                for (int r = 0; r < n; ++r) ws.c_vh1[static_cast<std::size_t>(r)] = ial2 * ws.IArho_vh[static_cast<std::size_t>(r)];
                Eigen::Map<Eigen::VectorXd>(ws.dv1.data(), n).noalias() =
                    Eigen::Map<const Eigen::MatrixXd>(ws.H22.data(), n, n) * Eigen::Map<const Eigen::VectorXd>(ws.c_vh1.data(), n);
            }
            for (int r = 0; r < n; ++r) ws.dWi1[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * ws.dv1[static_cast<std::size_t>(r)];
            fhl::risk_backward(ws.risk, ws.dWi1.data(), ws.mt_dWi1.data(), ws.risk_ws);
            for (int k = 0; k < m; ++k) {
                const double dc1 = -(di[k] / (ws.denom[static_cast<std::size_t>(k)] * ws.denom[static_cast<std::size_t>(k)])) * ws.mt_dWi1[static_cast<std::size_t>(k)];
                ws.dcla01[static_cast<std::size_t>(k)] = dc1;
                ws.dAs1[static_cast<std::size_t>(k)] = 2.0 * ws.cla0[static_cast<std::size_t>(k)] * dc1 / di[k];
            }
            fhl::risk_forward(ws.risk, ws.dcla01.data(), ws.dBi1.data(), ws.risk_ws);
            const double *dw_p = ws.dWi1.data(), *db_p = ws.dBi1.data(), *da_p = ws.dAs1.data();
            double tr_g1 = 0.0;
            fhl::gram1_trace_batch(xzv, true, ws.risk, ws.Hinv.data(), ws.Wi.data(), clam0_out, ws.As.data(),
                                   1, &dw_p, &db_p, &da_p, &tr_g1, ws.gram_ws);

            double gamma1 = 0.0;
            if (use_scaled) {
                fhl::DoubleDouble tr_Hzz_oa_IArho{};
                for (int j = 0; j < n; ++j) {
                    tr_Hzz_oa_IArho.add(prec.diag[static_cast<std::size_t>(j)] * ws.Hzz_oa[static_cast<std::size_t>(j) + static_cast<std::size_t>(n) * static_cast<std::size_t>(j)]);
                }
                for (int e = 0; e < prec.n_edges; ++e) {
                    const int u = prec.edge_u[static_cast<std::size_t>(e)], w = prec.edge_v[static_cast<std::size_t>(e)];
                    tr_Hzz_oa_IArho.add(-prec.rho * (ws.Hzz_oa[static_cast<std::size_t>(u) + static_cast<std::size_t>(n) * static_cast<std::size_t>(w)] +
                                                     ws.Hzz_oa[static_cast<std::size_t>(w) + static_cast<std::size_t>(n) * static_cast<std::size_t>(u)]));
                }
                gamma1 = -alpha_h * tr_g1 + tr_Hzz_oa_IArho.to_double();
            } else {
                fhl::DoubleDouble tr_prec_hzz{};
                for (int j = 0; j < n; ++j) tr_prec_hzz.add(prec.diag[static_cast<std::size_t>(j)] * ws.Hinv[static_cast<std::size_t>(p + j) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + j)]);
                for (int e = 0; e < prec.n_edges; ++e) {
                    const int u = prec.edge_u[static_cast<std::size_t>(e)], w = prec.edge_v[static_cast<std::size_t>(e)];
                    tr_prec_hzz.add(-prec.rho * (ws.Hinv[static_cast<std::size_t>(p + u) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + w)] +
                                                 ws.Hinv[static_cast<std::size_t>(p + w) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + u)]));
                }
                gamma1 = -alpha_h * (tr_g1 - ial2 * tr_prec_hzz.to_double());
            }

            double gamma21 = 0.0;
            if (dord == 2) {
                if (p > 0) {
                    Eigen::Map<Eigen::VectorXd>(ws.x_beta.data(), n).noalias() =
                        Eigen::Map<const Eigen::MatrixXd>(x, n, p) * Eigen::Map<const Eigen::VectorXd>(beta_h, p);
                } else {
                    std::fill_n(ws.x_beta.data(), n, 0.0);
                }
                for (int r = 0; r < n; ++r) ws.mu_step[static_cast<std::size_t>(r)] = std::exp(ws.x_beta[static_cast<std::size_t>(r)] + v_h[r]) * clam0_out[r];
                double dF_val = 0.0;
                ar1_eval_F_dord2(ws, alpha_h, ws.mu_step.data(), ws.dv1.data(), nullptr, &dF_val);
                gamma21 = -(alpha_h / 12.0) * dF_val;
            }

            fhl::DoubleDouble v_IArho_v{};
            for (int r = 0; r < n; ++r) v_IArho_v.add(v_h[r] * ws.IArho_vh[static_cast<std::size_t>(r)]);
            const double viv = v_IArho_v.to_double();
            if (!varfixed) {
                const double denom_a = static_cast<double>(n) - gamma1 - gamma21 - nonneg_adj;
                const double a_old = alpha_h;
                if (!std::isfinite(viv) || !std::isfinite(denom_a)) fhl::throw_error("Singular dispersion update in AR1frailtyHL");
                if (denom_a <= 0.0) alpha_h = (viv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
                else {
                    const double a_raw = viv / denom_a;
                    const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                    alpha_h = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
                }
            }
        }
        *alpha_h_out = alpha_h;

        fhl::DoubleDouble L1_dd{}, L2_dd{}, L3_dd{};
        const int q_eff = prec.q_active;
        if (varfixed && use_scaled) {
            for (int idx = 0; idx < n; ++idx) {
                const double diag_oa = ws.Hzz_oa[static_cast<std::size_t>(idx) + static_cast<std::size_t>(n) * static_cast<std::size_t>(idx)] +
                                       (v_h[idx] / alpha_h) * v_h[idx];
                L1_dd.add(diag_oa);
                const int rl = prec.role[static_cast<std::size_t>(idx)];
                if (rl == 0) L3_dd.add(2.0 * diag_oa);
                else if (rl == 1) L3_dd.add(diag_oa);
            }
            for (int e = 0; e < prec.n_edges; ++e) {
                const int iu = prec.edge_u[static_cast<std::size_t>(e)], iw = prec.edge_v[static_cast<std::size_t>(e)];
                const double sub_oa = ws.Hzz_oa[static_cast<std::size_t>(iw) + static_cast<std::size_t>(n) * static_cast<std::size_t>(iu)] + (v_h[iw] / alpha_h) * v_h[iu];
                const double sup_oa = ws.Hzz_oa[static_cast<std::size_t>(iu) + static_cast<std::size_t>(n) * static_cast<std::size_t>(iw)] + (v_h[iu] / alpha_h) * v_h[iw];
                L2_dd.add(0.5 * (sub_oa + sup_oa));
            }
        } else {
            for (int idx = 0; idx < n; ++idx) {
                const int h_idx = p + idx;
                const double diag_val = ws.Hinv[static_cast<std::size_t>(h_idx) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(h_idx)] + v_h[idx] * v_h[idx];
                L1_dd.add(diag_val);
                const int rl = prec.role[static_cast<std::size_t>(idx)];
                if (rl == 0) L3_dd.add(2.0 * diag_val);
                else if (rl == 1) L3_dd.add(diag_val);
            }
            for (int e = 0; e < prec.n_edges; ++e) {
                const int iu = prec.edge_u[static_cast<std::size_t>(e)], iw = prec.edge_v[static_cast<std::size_t>(e)];
                const int hu = p + iu, hw = p + iw;
                const double sub_val = ws.Hinv[static_cast<std::size_t>(hw) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(hu)] + v_h[iw] * v_h[iu];
                const double sup_val = ws.Hinv[static_cast<std::size_t>(hu) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(hw)] + v_h[iu] * v_h[iw];
                L2_dd.add(0.5 * (sub_val + sup_val));
            }
        }
        const double L1 = L1_dd.to_double(), L2 = L2_dd.to_double(), L3 = L3_dd.to_double();
        const double rho2 = rho_0 * rho_0;
        double df_rho = 0.0, d2f_rho = 0.0;
        if (varfixed) {
            const double L1_oa = use_scaled ? L1 : (L1 / alpha_h);
            const double L2_oa = use_scaled ? L2 : (L2 / alpha_h);
            const double L3_oa = use_scaled ? L3 : (L3 / alpha_h);
            df_rho = -static_cast<double>(q_eff) * rho_0 / (1.0 - rho2) - (rho_0 * (L1_oa - L3_oa) - L2_oa);
            d2f_rho = -static_cast<double>(q_eff) * (1.0 + rho2) / ((1.0 - rho2) * (1.0 - rho2)) - (L1_oa - L3_oa);
            if (dord == 1 || dord == 2) {
                prec.prec_deriv_mv(v_h, ws.tp_v.data());
                if (use_scaled) {
                    for (int r = 0; r < n; ++r) ws.c_rho[static_cast<std::size_t>(r)] = -ws.tp_v[static_cast<std::size_t>(r)];
                    Eigen::Map<Eigen::VectorXd>(ws.dv_rho.data(), n).noalias() =
                        Eigen::Map<const Eigen::MatrixXd>(ws.H22_oa.data(), n, n) * Eigen::Map<const Eigen::VectorXd>(ws.c_rho.data(), n);
                } else {
                    for (int r = 0; r < n; ++r) ws.c_rho[static_cast<std::size_t>(r)] = -ial * ws.tp_v[static_cast<std::size_t>(r)];
                    Eigen::Map<Eigen::VectorXd>(ws.dv_rho.data(), n).noalias() =
                        Eigen::Map<const Eigen::MatrixXd>(ws.H22.data(), n, n) * Eigen::Map<const Eigen::VectorXd>(ws.c_rho.data(), n);
                }
                for (int r = 0; r < n; ++r) ws.dWi_rho[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * ws.dv_rho[static_cast<std::size_t>(r)];
                fhl::risk_backward(ws.risk, ws.dWi_rho.data(), ws.mt_rho.data(), ws.risk_ws);
                for (int k = 0; k < m; ++k) {
                    const double dcr = -(di[k] / (ws.denom[static_cast<std::size_t>(k)] * ws.denom[static_cast<std::size_t>(k)])) * ws.mt_rho[static_cast<std::size_t>(k)];
                    ws.dcla_r[static_cast<std::size_t>(k)] = dcr;
                    ws.dAs_rho[static_cast<std::size_t>(k)] = 2.0 * ws.cla0[static_cast<std::size_t>(k)] * dcr / di[k];
                }
                fhl::risk_forward(ws.risk, ws.dcla_r.data(), ws.dBi_rho.data(), ws.risk_ws);
                const double *dw_r = ws.dWi_rho.data(), *db_r = ws.dBi_rho.data(), *da_r = ws.dAs_rho.data();
                double tr_g_rho = 0.0;
                fhl::gram1_trace_batch(xzv, true, ws.risk, ws.Hinv.data(), ws.Wi.data(), clam0_out, ws.As.data(),
                                       1, &dw_r, &db_r, &da_r, &tr_g_rho, ws.gram_ws);
                df_rho -= 0.5 * tr_g_rho;
            }
        } else {
            const double c1 = static_cast<double>(n - q_eff) * (L1 - L3);
            const double c2 = static_cast<double>(2 * q_eff - n) * L2;
            const double c3 = static_cast<double>(n) * L3 - static_cast<double>(n + q_eff) * L1;
            const double c4 = static_cast<double>(n) * L2;
            df_rho = c1 * (rho2 * rho_0) + c2 * rho2 + c3 * rho_0 + c4;
            d2f_rho = 3.0 * c1 * rho2 + 2.0 * c2 * rho_0 + c3;
        }
        if (!std::isfinite(df_rho) || !std::isfinite(d2f_rho) || (!varfixed && d2f_rho == 0.0)) {
            fhl::throw_error("Singular Hessian for rho in AR1frailtyHL");
        }
        double rho_step = 0.0;
        if (varfixed && d2f_rho >= -1e-12) {
            rho_step = std::max(-0.2, std::min(0.2, 0.1 * df_rho));
        } else {
            rho_step = -df_rho / d2f_rho;
            if (varfixed && std::abs(rho_step) > 0.3) rho_step = (rho_step > 0.0) ? 0.3 : -0.3;
        }
        double rho_next = rho_0 + rho_step;
        if (!std::isfinite(rho_next)) fhl::throw_error("Non-finite rho update in AR1frailtyHL");
        if (std::abs(rho_next) >= 1.0) {
            rho_next = 0.5 * (rho_0 + (rho_next > 0.0 ? 0.99 : -0.99));
            if (rho_capped_out) *rho_capped_out = 1;
        }
        *rho_out = rho_next;
        *se_rho_out = (d2f_rho != 0.0) ? std::sqrt(std::abs(-1.0 / d2f_rho)) : 0.0;
        return;
    }

    // Tier-M (500 < n <= 1500, exact 1-buffer Schur) and Tier-L (n > 1500, matrix-free PCG + Lanczos)
    const int nth = fhl::fhl_omp_threads();
    const double alpha_sc = use_scaled ? alpha_h0 : 1.0;
    const double prec_sc = use_scaled ? 1.0 : ial;
    for (int r = 0; r < n; ++r) ws.mu_step[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * clam0_out[r];
    if (tier == 2 && !prec.factorize_P(ws.mu_step.data(), alpha_sc, prec_sc)) {
        fhl::throw_error("Singular matrix in AR1frailtyHL (P_sp)");
    }

    fhl::build_x_blocks(xzv, ws.risk, ws.Wi.data(), clam0_out, ws.As.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);

    const fhl::PcgConfig pcg_cfg{200, 1e-10, 1e-14};
    if (use_scaled) {
        for (int r = 0; r < n; ++r) ws.alpha_dft_z[static_cast<std::size_t>(r)] = alpha_h0 * ws.res_vec[static_cast<std::size_t>(r)] - ws.IArho_v0[static_cast<std::size_t>(r)];
    } else {
        std::copy_n(dft + p, n, ws.alpha_dft_z.data());
    }

    if (tier == 1) {
        Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(n);
        fhl::gram0(xzv, false, ws.risk, ws.Wi.data(), clam0_out, ws.As.data(), H_buf.data(), ws.gram_ws);
        if (use_scaled) {
            H_buf *= alpha_h0;
            prec.add_scaled_prec(H_buf.data(), n, 0, 1.0);
        } else {
            prec.add_scaled_prec(H_buf.data(), n, 0, ial);
        }
        if (!fhl::SchurSolver::chol_inplace(H_buf)) fhl::throw_error("Singular matrix in AR1frailtyHL (Tier-M chol)");
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> Hbz_map(ws.H0_bz.data(), p, n);
            Eigen::Map<Eigen::MatrixXd> Wb_map(ws.Wb.data(), n, p);
            Wb_map.noalias() = Hbz_map.transpose();
            fhl::SchurSolver::llt_solve_from_lower(H_buf, Wb_map);
            Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
            S_map.noalias() = Eigen::Map<const Eigen::MatrixXd>(ws.H0_bb.data(), p, p) - alpha_sc * (Hbz_map * Wb_map);
            for (int j = 0; j < p; ++j) {
                for (int i = j + 1; i < p; ++i) {
                    const double avg = 0.5 * (S_map(i, j) + S_map(j, i));
                    S_map(i, j) = avg;
                    S_map(j, i) = avg;
                }
            }
            if (!ws.solver.solve_inv(ws.S_bb.data(), ws.S_inv.data(), p)) fhl::throw_error("Singular matrix in AR1frailtyHL (Tier-M S)");
        }
        if (!fhl::SchurSolver::invert_lower_chol_inplace(H_buf, n, ws.chol_inv_buf)) {
            fhl::throw_error("Singular matrix in AR1frailtyHL (Tier-M inv)");
        }
        if (mord == 1 && p > 0) {
            std::vector<const double *> dw_m(static_cast<std::size_t>(p)), db_m(static_cast<std::size_t>(p)), da_m(static_cast<std::size_t>(p));
            ws.tr_mord_p.resize(static_cast<std::size_t>(p));
            for (int k = 0; k < p; ++k) {
                double *dmu0_col = ws.dmu0_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *dc_col = ws.dc.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *da_col = ws.temp4_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
                dw_m[static_cast<std::size_t>(k)] = dmu0_col;
                db_m[static_cast<std::size_t>(k)] = dc_col;
                da_m[static_cast<std::size_t>(k)] = da_col;
                const double *x_col = x + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                const double *wb_col = ws.Wb.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                for (int r = 0; r < n; ++r) {
                    dmu0_col[r] = ws.Wi[static_cast<std::size_t>(r)] * (x_col[r] - alpha_sc * wb_col[r]);
                }
                fhl::risk_backward(ws.risk, dmu0_col, ws.mt_wxz.data(), ws.risk_ws);
                for (int j = 0; j < m; ++j) {
                    const double dcl = -ws.As[static_cast<std::size_t>(j)] * ws.mt_wxz[static_cast<std::size_t>(j)];
                    ws.dcla0b_k[static_cast<std::size_t>(j)] = dcl;
                    da_col[j] = (2.0 * ws.cla0[static_cast<std::size_t>(j)] / di[j]) * dcl;
                }
                fhl::risk_forward(ws.risk, ws.dcla0b_k.data(), dc_col, ws.risk_ws);
            }
            fhl::gram1_trace_batch(xzv, false, ws.risk, H_buf.data(), ws.Wi.data(), clam0_out, ws.As.data(),
                                   p, dw_m.data(), db_m.data(), da_m.data(), ws.tr_mord_p.data(), ws.gram_ws);
            for (int k = 0; k < p; ++k) ws.dft1[static_cast<std::size_t>(k)] -= 0.5 * alpha_sc * ws.tr_mord_p[static_cast<std::size_t>(k)];
        }
        Eigen::Map<Eigen::VectorXd>(ws.u_z.data(), n).noalias() =
            H_buf * Eigen::Map<const Eigen::VectorXd>(ws.alpha_dft_z.data(), n);
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> Hbz_m(ws.H0_bz.data(), p, n);
            Eigen::Map<const Eigen::MatrixXd> Wb_m(ws.Wb.data(), n, p);
            Eigen::Map<const Eigen::MatrixXd> Si_m(ws.S_inv.data(), p, p);
            Eigen::VectorXd rs = Eigen::Map<const Eigen::VectorXd>(ws.dft1.data(), p) - Hbz_m * Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), n);
            Eigen::Map<Eigen::VectorXd> sb(ws.step_all.data(), p);
            sb.noalias() = Si_m * rs;
            Eigen::Map<Eigen::VectorXd>(ws.step_all.data() + p, n).noalias() =
                Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), n) - alpha_sc * (Wb_m * sb);
        } else {
            std::copy_n(ws.u_z.data(), n, ws.step_all.data());
        }
    } else {
        // Solve Wb and S_inv (without solving step_b yet if mord == 1 && p > 0)
        if (!ar1_solve_schur_pcg(
                ws, p, n, alpha_sc, prec_sc, ws.H0_bb.data(), ws.H0_bz.data(),
                (mord == 1 && p > 0) ? nullptr : ws.dft1.data(),
                (mord == 1 && p > 0) ? nullptr : ws.alpha_dft_z.data(),
                !(mord == 1 && p > 0),
                ws.S_inv.data(), ws.Wb.data(), ws.step_all.data(), ws.step_all.data() + p,
                pcg_cfg, nth)) {
            fhl::throw_error("Singular matrix in AR1frailtyHL (Schur-PCG)");
        }

        if (mord == 1 && p > 0) {
            std::vector<const double *> dw_m(static_cast<std::size_t>(p)), db_m(static_cast<std::size_t>(p)), da_m(static_cast<std::size_t>(p));
            ws.tr_mord_p.resize(static_cast<std::size_t>(p));
            for (int k = 0; k < p; ++k) {
                double *dmu0_col = ws.dmu0_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *dc_col = ws.dc.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *da_col = ws.temp4_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
                dw_m[static_cast<std::size_t>(k)] = dmu0_col;
                db_m[static_cast<std::size_t>(k)] = dc_col;
                da_m[static_cast<std::size_t>(k)] = da_col;
                const double *x_col = x + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                const double *wb_col = ws.Wb.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                for (int r = 0; r < n; ++r) {
                    dmu0_col[r] = ws.Wi[static_cast<std::size_t>(r)] * (x_col[r] - alpha_sc * wb_col[r]);
                }
                fhl::risk_backward(ws.risk, dmu0_col, ws.mt_wxz.data(), ws.risk_ws);
                for (int j = 0; j < m; ++j) {
                    const double dcl = -ws.As[static_cast<std::size_t>(j)] * ws.mt_wxz[static_cast<std::size_t>(j)];
                    ws.dcla0b_k[static_cast<std::size_t>(j)] = dcl;
                    da_col[j] = (2.0 * ws.cla0[static_cast<std::size_t>(j)] / di[j]) * dcl;
                }
                fhl::risk_forward(ws.risk, ws.dcla0b_k.data(), dc_col, ws.risk_ws);
            }
            Ar1TraceResult tr_m;
            if (!ar1_eval_traces_tier_l(
                    ws, n, m, alpha_sc, prec_sc, ws.Wi.data(), clam0_out, ws.As.data(), ws.mu_step.data(),
                    false, nullptr, nullptr, nullptr,
                    p, dw_m.data(), db_m.data(), da_m.data(), ws.tr_mord_p.data(),
                    false, 25, nth, tr_m)) {
                fhl::throw_error("Singular matrix in AR1frailtyHL (mord=1 trace)");
            }
            for (int k = 0; k < p; ++k) ws.dft1[static_cast<std::size_t>(k)] -= 0.5 * alpha_sc * ws.tr_mord_p[static_cast<std::size_t>(k)];

            // Solve step using already-computed Wb and S_inv (only 1 extra pcg_solve for u_z!)
            auto hzz_mv = [&](const double *v, double *y) {
                for (int r = 0; r < n; ++r) ws.mv_tmp_n[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * v[r];
                fhl::risk_backward(ws.risk, ws.mv_tmp_n.data(), ws.mv_tmp_m.data(), ws.risk_ws);
                for (int k = 0; k < m; ++k) ws.mv_tmp_m[static_cast<std::size_t>(k)] *= ws.As[static_cast<std::size_t>(k)];
                fhl::risk_forward(ws.risk, ws.mv_tmp_m.data(), ws.mv_tmp_f.data(), ws.risk_ws);
                prec.prec_mv(v, ws.mv_prec_tmp.data());
                for (int r = 0; r < n; ++r) {
                    const double h0v = ws.Wi[static_cast<std::size_t>(r)] * (clam0_out[r] * v[r] - ws.mv_tmp_f[static_cast<std::size_t>(r)]);
                    y[r] = alpha_sc * h0v + prec_sc * ws.mv_prec_tmp[static_cast<std::size_t>(r)];
                }
            };
            auto hzz_prec = [&](const double *r_in, double *z_out) {
                prec.solve_P(r_in, z_out, nth);
            };
            const fhl::PcgResult ruz = fhl::pcg_solve(n, ws.alpha_dft_z.data(), ws.u_z.data(), hzz_mv, hzz_prec, ws.pcg_ws, pcg_cfg, nth, true);
            if (!ruz.converged) fhl::throw_error("Singular matrix in AR1frailtyHL (mord=1 u_z)");
            Eigen::Map<const Eigen::MatrixXd> Hbz_m(ws.H0_bz.data(), p, n);
            Eigen::Map<const Eigen::MatrixXd> Wb_m(ws.Wb.data(), n, p);
            Eigen::Map<const Eigen::MatrixXd> Si_m(ws.S_inv.data(), p, p);
            Eigen::VectorXd rs = Eigen::Map<const Eigen::VectorXd>(ws.dft1.data(), p) - Hbz_m * Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), n);
            Eigen::Map<Eigen::VectorXd> sb(ws.step_all.data(), p);
            sb.noalias() = Si_m * rs;
            Eigen::Map<Eigen::VectorXd>(ws.step_all.data() + p, n).noalias() =
                Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), n) - alpha_sc * (Wb_m * sb);
        }
    }
    for (int r = 0; r < p; ++r) dft[r] = ws.dft1[static_cast<std::size_t>(r)];

    for (int r = 0; r < p; ++r) {
        beta_h[r] = beta_h0[r] + ws.step_all[static_cast<std::size_t>(r)];
        se_beta_h[r] = std::sqrt(std::max(0.0, ws.S_inv[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(p)]));
    }
    for (int r = 0; r < n; ++r) v_h[r] = v_h0[r] + ws.step_all[static_cast<std::size_t>(p + r)];

    // Prepare V_bz = alpha_sc * Wb (n x p) and P_bz = -S_inv * V_bz^T (p x n)
    if (p > 0) {
        Eigen::Map<Eigen::MatrixXd>(ws.V_bz.data(), n, p).noalias() =
            alpha_sc * Eigen::Map<const Eigen::MatrixXd>(ws.Wb.data(), n, p);
        Eigen::Map<Eigen::MatrixXd>(ws.P_bz.data(), p, n).noalias() =
            -Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p) * Eigen::Map<const Eigen::MatrixXd>(ws.V_bz.data(), n, p).transpose();
    }

    prec.prec_mv(v_h, ws.IArho_vh.data());
    const double nonneg_adj = varnonneg ? 2.0 : 0.0;

    // For dord >= 1, compute dv1 = H_{22}^{-1} * (ial^2 * IArho * v_h)
    const bool need_g1 = (dord >= 1);
    if (need_g1) {
        const double rhs_sc = use_scaled ? (1.0 / alpha_h) : (ial * ial);
        for (int r = 0; r < n; ++r) ws.c_vh1[static_cast<std::size_t>(r)] = rhs_sc * ws.IArho_vh[static_cast<std::size_t>(r)];
        if (tier == 1) {
            const Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(n);
            Eigen::Map<Eigen::VectorXd>(ws.dv1.data(), n).noalias() =
                H_buf * Eigen::Map<const Eigen::VectorXd>(ws.c_vh1.data(), n);
        } else {
            auto hzz_mv = [&](const double *v, double *y) {
                for (int r = 0; r < n; ++r) ws.mv_tmp_n[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * v[r];
                fhl::risk_backward(ws.risk, ws.mv_tmp_n.data(), ws.mv_tmp_m.data(), ws.risk_ws);
                for (int k = 0; k < m; ++k) ws.mv_tmp_m[static_cast<std::size_t>(k)] *= ws.As[static_cast<std::size_t>(k)];
                fhl::risk_forward(ws.risk, ws.mv_tmp_m.data(), ws.mv_tmp_f.data(), ws.risk_ws);
                prec.prec_mv(v, ws.mv_prec_tmp.data());
                for (int r = 0; r < n; ++r) {
                    const double h0v = ws.Wi[static_cast<std::size_t>(r)] * (clam0_out[r] * v[r] - ws.mv_tmp_f[static_cast<std::size_t>(r)]);
                    y[r] = alpha_sc * h0v + prec_sc * ws.mv_prec_tmp[static_cast<std::size_t>(r)];
                }
            };
            auto hzz_prec = [&](const double *r_in, double *z_out) {
                prec.solve_P(r_in, z_out, nth);
            };
            const fhl::PcgResult rdv = fhl::pcg_solve(n, ws.c_vh1.data(), ws.dv1.data(), hzz_mv, hzz_prec, ws.pcg_ws, pcg_cfg, nth, true);
            if (!rdv.converged) fhl::throw_error("Singular matrix in AR1frailtyHL (dv1 PCG)");
        }

        for (int r = 0; r < n; ++r) ws.dWi1[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * ws.dv1[static_cast<std::size_t>(r)];
        fhl::risk_backward(ws.risk, ws.dWi1.data(), ws.mt_dWi1.data(), ws.risk_ws);
        for (int k = 0; k < m; ++k) {
            const double dc1 = -(di[k] / (ws.denom[static_cast<std::size_t>(k)] * ws.denom[static_cast<std::size_t>(k)])) * ws.mt_dWi1[static_cast<std::size_t>(k)];
            ws.dcla01[static_cast<std::size_t>(k)] = dc1;
            ws.dAs1[static_cast<std::size_t>(k)] = 2.0 * ws.cla0[static_cast<std::size_t>(k)] * dc1 / di[k];
        }
        fhl::risk_forward(ws.risk, ws.dcla01.data(), ws.dBi1.data(), ws.risk_ws);
    }

    // Exact traces for Tier-M or cluster sweep + Lanczos for Tier-L
    Ar1TraceResult tr_res;
    if (tier == 1) {
        const Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(n);
        fhl::DoubleDouble m1{}, m2{}, m3{};
        for (int r = 0; r < n; ++r) {
            const double d = H_buf(r, r);
            m1.add(d);
            const int rl = prec.role[static_cast<std::size_t>(r)];
            if (rl == 0) m3.add(2.0 * d);
            else if (rl == 1) m3.add(d);
        }
        for (int e = 0; e < prec.n_edges; ++e) {
            m2.add(H_buf(prec.edge_u[static_cast<std::size_t>(e)], prec.edge_v[static_cast<std::size_t>(e)]));
        }
        tr_res.tr_M1 = m1.to_double();
        tr_res.tr_M2 = m2.to_double();
        tr_res.tr_M3 = m3.to_double();
        if (need_g1) {
            const double *dw_p = ws.dWi1.data(), *db_p = ws.dBi1.data(), *da_p = ws.dAs1.data();
            fhl::gram1_trace_batch(xzv, false, ws.risk, H_buf.data(), ws.Wi.data(), clam0_out, ws.As.data(),
                                   1, &dw_p, &db_p, &da_p, &tr_res.tr_G1, ws.gram_ws);
        }
    } else {
        if (!ar1_eval_traces_tier_l(
                ws, n, m, alpha_sc, prec_sc, ws.Wi.data(), clam0_out, ws.As.data(), ws.mu_step.data(),
                need_g1, ws.dWi1.data(), ws.dBi1.data(), ws.dAs1.data(),
                0, nullptr, nullptr, nullptr, nullptr,
                false, 25, nth, tr_res)) {
            fhl::throw_error("Singular matrix in AR1frailtyHL (trace)");
        }
    }

    // Combine H_{22}^{-1} traces with rank-p Schur border V_bz * S_inv * V_bz^T
    // Note: H^{ZZ} = alpha_sc * H_til^{-1} + V_bz * S_inv * V_bz^T
    // When varfixed && use_scaled, we want L1_oa, L2_oa, L3_oa = traces of H^{ZZ}/alpha = H_til^{-1} + alpha * Wb * S_inv * Wb^T
    double L1_hinv = alpha_sc * tr_res.tr_M1;
    double L2_hinv = alpha_sc * tr_res.tr_M2;
    double L3_hinv = alpha_sc * tr_res.tr_M3;
    double L1_oa_hinv = (use_scaled ? 1.0 : ial) * tr_res.tr_M1;
    double L2_oa_hinv = (use_scaled ? 1.0 : ial) * tr_res.tr_M2;
    double L3_oa_hinv = (use_scaled ? 1.0 : ial) * tr_res.tr_M3;

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> V_m(ws.V_bz.data(), n, p);
        Eigen::Map<const Eigen::MatrixXd> Si_m(ws.S_inv.data(), p, p);
        Eigen::MatrixXd M1_p = V_m.transpose() * V_m;
        Eigen::MatrixXd M2_p = Eigen::MatrixXd::Zero(p, p);
        Eigen::MatrixXd M3_p = Eigen::MatrixXd::Zero(p, p);
        for (int a = 0; a < p; ++a) {
            const double *va = ws.V_bz.data() + static_cast<std::size_t>(a) * static_cast<std::size_t>(n);
            for (int b = a; b < p; ++b) {
                const double *vb = ws.V_bz.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(n);
                double s3 = 0.0, s2 = 0.0;
                for (int r = 0; r < n; ++r) {
                    const int rl = prec.role[static_cast<std::size_t>(r)];
                    if (rl == 0) s3 += 2.0 * va[r] * vb[r];
                    else if (rl == 1) s3 += va[r] * vb[r];
                }
                for (int e = 0; e < prec.n_edges; ++e) {
                    const int u = prec.edge_u[static_cast<std::size_t>(e)], w = prec.edge_v[static_cast<std::size_t>(e)];
                    s2 += 0.5 * (va[u] * vb[w] + va[w] * vb[u]);
                }
                M3_p(a, b) = s3; M3_p(b, a) = s3;
                M2_p(a, b) = s2; M2_p(b, a) = s2;
            }
        }
        const double b1 = fhl::SchurSolver::trace_ab(Si_m.data(), M1_p.data(), p);
        const double b2 = fhl::SchurSolver::trace_ab(Si_m.data(), M2_p.data(), p);
        const double b3 = fhl::SchurSolver::trace_ab(Si_m.data(), M3_p.data(), p);
        L1_hinv += b1;
        L2_hinv += b2;
        L3_hinv += b3;
        L1_oa_hinv += b1 / alpha_h;
        L2_oa_hinv += b2 / alpha_h;
        L3_oa_hinv += b3 / alpha_h;
    }

    // tr(H^{ZZ} * IArho) = sum_r diag[r]*... = (1-rho^2)*single + 1*end + (1+rho^2)*mid - 2*rho*L2
    // Notice diag[r] = (1+rho^2) if rl==2, 1 if rl==1, (1-rho^2) if rl==0 -> diag = (1+rho^2)*I - rho^2 * M3!
    const double rho2_cur = prec.rho * prec.rho;
    const double tr_Hzz_IArho_oa = (1.0 + rho2_cur) * L1_oa_hinv - rho2_cur * L3_oa_hinv - 2.0 * prec.rho * L2_oa_hinv;

    fhl::DoubleDouble v_IArho_v{};
    for (int r = 0; r < n; ++r) v_IArho_v.add(v_h[r] * ws.IArho_vh[static_cast<std::size_t>(r)]);
    const double viv = v_IArho_v.to_double();

    if (dord == 0) {
        if (!varfixed) {
            const double denom_a = static_cast<double>(n) - tr_Hzz_IArho_oa - nonneg_adj;
            const double a_old = alpha_h;
            if (!std::isfinite(viv) || !std::isfinite(denom_a)) fhl::throw_error("Singular dispersion update in AR1frailtyHL");
            if (denom_a <= 0.0) alpha_h = (viv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
            else {
                const double a_raw = viv / denom_a;
                const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                alpha_h = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
            }
        }
    } else {
        // tr(Hinv * G1) = alpha_sc * tr_res.tr_G1 + border(V_bz, P_bz, S_inv)
        double tr_g1 = alpha_sc * tr_res.tr_G1;
        if (p > 0) {
            const double *dw_p = ws.dWi1.data(), *db_p = ws.dBi1.data(), *da_p = ws.dAs1.data();
            // Add tr(S_inv * G1_bb) + 2 tr(P_bz * G1_zb)
            fhl::add_x_border_trace_batch(xzv, ws.risk, ws.S_inv.data(), ws.P_bz.data(),
                                          ws.Wi.data(), clam0_out, ws.As.data(),
                                          1, &dw_p, &db_p, &da_p, &tr_g1, ws.gram_ws);
            // Add tr(V_bz * S_inv * V_bz^T * G1_zz): compute G1_zz * V_bz via gram_apply_cols (ncols = p)!
            std::fill_n(ws.E_vbz.data(), static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p), 0.0);
            for (int c = 0; c < p; ++c) {
                std::copy_n(ws.V_bz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(n), n,
                            ws.E_vbz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(r_tot) + p);
            }
            fhl::gram_apply_cols(xzv, ws.risk, ws.Wi.data(), clam0_out, ws.As.data(),
                                 dw_p, db_p, da_p, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 1, p, ws.E_vbz.data(), ws.G_vbz.data(), ws.gram_ws);
            Eigen::Map<const Eigen::MatrixXd> V_m(ws.V_bz.data(), n, p);
            Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Gz_m(ws.G_vbz.data() + p, n, p, Eigen::OuterStride<>(r_tot));
            Eigen::MatrixXd VtGV = V_m.transpose() * Gz_m;
            tr_g1 += fhl::SchurSolver::trace_ab(ws.S_inv.data(), VtGV.data(), p);
        }
        const double gamma1 = -alpha_h * tr_g1 + tr_Hzz_IArho_oa;

        double gamma21 = 0.0;
        if (dord == 2) {
            if (p > 0) {
                Eigen::Map<Eigen::VectorXd>(ws.x_beta.data(), n).noalias() =
                    Eigen::Map<const Eigen::MatrixXd>(x, n, p) * Eigen::Map<const Eigen::VectorXd>(beta_h, p);
            } else {
                std::fill_n(ws.x_beta.data(), n, 0.0);
            }
            for (int r = 0; r < n; ++r) ws.mu_step[static_cast<std::size_t>(r)] = std::exp(ws.x_beta[static_cast<std::size_t>(r)] + v_h[r]) * clam0_out[r];
            double dF_val = 0.0;
            ar1_eval_F_dord2(ws, alpha_h, ws.mu_step.data(), ws.dv1.data(), nullptr, &dF_val);
            gamma21 = -(alpha_h / 12.0) * dF_val;
        }
        if (!varfixed) {
            const double denom_a = static_cast<double>(n) - gamma1 - gamma21 - nonneg_adj;
            const double a_old = alpha_h;
            if (!std::isfinite(viv) || !std::isfinite(denom_a)) fhl::throw_error("Singular dispersion update in AR1frailtyHL");
            if (denom_a <= 0.0) alpha_h = (viv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
            else {
                const double a_raw = viv / denom_a;
                const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                alpha_h = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
            }
        }
    }
    *alpha_h_out = alpha_h;

    // rho update (adding v_h outer product to L1, L2, L3)
    fhl::DoubleDouble v1{}, v2{}, v3{};
    if (varfixed && use_scaled) {
        for (int idx = 0; idx < n; ++idx) {
            const double vv = (v_h[idx] / alpha_h) * v_h[idx];
            v1.add(vv);
            const int rl = prec.role[static_cast<std::size_t>(idx)];
            if (rl == 0) v3.add(2.0 * vv);
            else if (rl == 1) v3.add(vv);
        }
        for (int e = 0; e < prec.n_edges; ++e) {
            const int iu = prec.edge_u[static_cast<std::size_t>(e)], iw = prec.edge_v[static_cast<std::size_t>(e)];
            v2.add((v_h[iw] / alpha_h) * v_h[iu]);
        }
    } else {
        for (int idx = 0; idx < n; ++idx) {
            const double vv = v_h[idx] * v_h[idx];
            v1.add(vv);
            const int rl = prec.role[static_cast<std::size_t>(idx)];
            if (rl == 0) v3.add(2.0 * vv);
            else if (rl == 1) v3.add(vv);
        }
        for (int e = 0; e < prec.n_edges; ++e) {
            const int iu = prec.edge_u[static_cast<std::size_t>(e)], iw = prec.edge_v[static_cast<std::size_t>(e)];
            v2.add(v_h[iw] * v_h[iu]);
        }
    }
    const double L1 = (varfixed && use_scaled ? L1_oa_hinv : L1_hinv) + v1.to_double();
    const double L2 = (varfixed && use_scaled ? L2_oa_hinv : L2_hinv) + v2.to_double();
    const double L3 = (varfixed && use_scaled ? L3_oa_hinv : L3_hinv) + v3.to_double();

    const int q_eff = prec.q_active;
    const double rho2 = rho_0 * rho_0;
    double df_rho = 0.0, d2f_rho = 0.0;
    if (varfixed) {
        const double L1_oa = use_scaled ? L1 : (L1 / alpha_h);
        const double L2_oa = use_scaled ? L2 : (L2 / alpha_h);
        const double L3_oa = use_scaled ? L3 : (L3 / alpha_h);
        df_rho = -static_cast<double>(q_eff) * rho_0 / (1.0 - rho2) - (rho_0 * (L1_oa - L3_oa) - L2_oa);
        d2f_rho = -static_cast<double>(q_eff) * (1.0 + rho2) / ((1.0 - rho2) * (1.0 - rho2)) - (L1_oa - L3_oa);
        if (dord == 1 || dord == 2) {
            prec.prec_deriv_mv(v_h, ws.tp_v.data());
            const double sc_r = use_scaled ? -1.0 : -ial;
            for (int r = 0; r < n; ++r) ws.c_rho[static_cast<std::size_t>(r)] = sc_r * ws.tp_v[static_cast<std::size_t>(r)];
            if (tier == 1) {
                const Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(n);
                Eigen::Map<Eigen::VectorXd>(ws.dv_rho.data(), n).noalias() =
                    H_buf * Eigen::Map<const Eigen::VectorXd>(ws.c_rho.data(), n);
            } else {
                auto hzz_mv = [&](const double *v, double *y) {
                    for (int r = 0; r < n; ++r) ws.mv_tmp_n[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * v[r];
                    fhl::risk_backward(ws.risk, ws.mv_tmp_n.data(), ws.mv_tmp_m.data(), ws.risk_ws);
                    for (int k = 0; k < m; ++k) ws.mv_tmp_m[static_cast<std::size_t>(k)] *= ws.As[static_cast<std::size_t>(k)];
                    fhl::risk_forward(ws.risk, ws.mv_tmp_m.data(), ws.mv_tmp_f.data(), ws.risk_ws);
                    prec.prec_mv(v, ws.mv_prec_tmp.data());
                    for (int r = 0; r < n; ++r) {
                        const double h0v = ws.Wi[static_cast<std::size_t>(r)] * (clam0_out[r] * v[r] - ws.mv_tmp_f[static_cast<std::size_t>(r)]);
                        y[r] = alpha_sc * h0v + prec_sc * ws.mv_prec_tmp[static_cast<std::size_t>(r)];
                    }
                };
                auto hzz_prec = [&](const double *r_in, double *z_out) {
                    prec.solve_P(r_in, z_out, nth);
                };
                const fhl::PcgResult rdr = fhl::pcg_solve(n, ws.c_rho.data(), ws.dv_rho.data(), hzz_mv, hzz_prec, ws.pcg_ws, pcg_cfg, nth, true);
                if (!rdr.converged) fhl::throw_error("Singular matrix in AR1frailtyHL (dv_rho PCG)");
            }

            for (int r = 0; r < n; ++r) ws.dWi_rho[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * ws.dv_rho[static_cast<std::size_t>(r)];
            fhl::risk_backward(ws.risk, ws.dWi_rho.data(), ws.mt_rho.data(), ws.risk_ws);
            for (int k = 0; k < m; ++k) {
                const double dcr = -(di[k] / (ws.denom[static_cast<std::size_t>(k)] * ws.denom[static_cast<std::size_t>(k)])) * ws.mt_rho[static_cast<std::size_t>(k)];
                ws.dcla_r[static_cast<std::size_t>(k)] = dcr;
                ws.dAs_rho[static_cast<std::size_t>(k)] = 2.0 * ws.cla0[static_cast<std::size_t>(k)] * dcr / di[k];
            }
            fhl::risk_forward(ws.risk, ws.dcla_r.data(), ws.dBi_rho.data(), ws.risk_ws);
            const double *dw_r = ws.dWi_rho.data(), *db_r = ws.dBi_rho.data(), *da_r = ws.dAs_rho.data();
            Ar1TraceResult tr_rho_res;
            if (tier == 1) {
                const Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(n);
                fhl::gram1_trace_batch(xzv, false, ws.risk, H_buf.data(), ws.Wi.data(), clam0_out, ws.As.data(),
                                       1, &dw_r, &db_r, &da_r, &tr_rho_res.tr_G1, ws.gram_ws);
            } else {
                if (!ar1_eval_traces_tier_l(
                        ws, n, m, alpha_sc, prec_sc, ws.Wi.data(), clam0_out, ws.As.data(), ws.mu_step.data(),
                        true, dw_r, db_r, da_r, 0, nullptr, nullptr, nullptr, nullptr,
                        false, 35, nth, tr_rho_res)) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (rho trace)");
                }
            }
            double tr_g_rho = alpha_sc * tr_rho_res.tr_G1;
            if (p > 0) {
                fhl::add_x_border_trace_batch(xzv, ws.risk, ws.S_inv.data(), ws.P_bz.data(),
                                              ws.Wi.data(), clam0_out, ws.As.data(),
                                              1, &dw_r, &db_r, &da_r, &tr_g_rho, ws.gram_ws);
                std::fill_n(ws.E_vbz.data(), static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p), 0.0);
                for (int c = 0; c < p; ++c) {
                    std::copy_n(ws.V_bz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(n), n,
                                ws.E_vbz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(r_tot) + p);
                }
                fhl::gram_apply_cols(xzv, ws.risk, ws.Wi.data(), clam0_out, ws.As.data(),
                                     dw_r, db_r, da_r, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     1, p, ws.E_vbz.data(), ws.G_vbz.data(), ws.gram_ws);
                Eigen::Map<const Eigen::MatrixXd> V_m(ws.V_bz.data(), n, p);
                Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Gz_m(ws.G_vbz.data() + p, n, p, Eigen::OuterStride<>(r_tot));
                Eigen::MatrixXd VtGV = V_m.transpose() * Gz_m;
                tr_g_rho += fhl::SchurSolver::trace_ab(ws.S_inv.data(), VtGV.data(), p);
            }
            df_rho -= 0.5 * tr_g_rho;
        }
    } else {
        const double c1 = static_cast<double>(n - q_eff) * (L1 - L3);
        const double c2 = static_cast<double>(2 * q_eff - n) * L2;
        const double c3 = static_cast<double>(n) * L3 - static_cast<double>(n + q_eff) * L1;
        const double c4 = static_cast<double>(n) * L2;
        df_rho = c1 * (rho2 * rho_0) + c2 * rho2 + c3 * rho_0 + c4;
        d2f_rho = 3.0 * c1 * rho2 + 2.0 * c2 * rho_0 + c3;
    }
    if (!std::isfinite(df_rho) || !std::isfinite(d2f_rho) || (!varfixed && d2f_rho == 0.0)) {
        fhl::throw_error("Singular Hessian for rho in AR1frailtyHL");
    }
    double rho_step = 0.0;
    if (varfixed && d2f_rho >= -1e-12) rho_step = std::max(-0.2, std::min(0.2, 0.1 * df_rho));
    else {
        rho_step = -df_rho / d2f_rho;
        if (varfixed && std::abs(rho_step) > 0.3) rho_step = (rho_step > 0.0) ? 0.3 : -0.3;
    }
    double rho_next = rho_0 + rho_step;
    if (!std::isfinite(rho_next)) fhl::throw_error("Non-finite rho update in AR1frailtyHL");
    if (std::abs(rho_next) >= 1.0) {
        rho_next = 0.5 * (rho_0 + (rho_next > 0.0 ? 0.99 : -0.99));
        if (rho_capped_out) *rho_capped_out = 1;
    }
    *rho_out = rho_next;
    *se_rho_out = (d2f_rho != 0.0) ? std::sqrt(std::abs(-1.0 / d2f_rho)) : 0.0;
    (void)need_full_hinv_out;
}

void ar1_se_core(
    Ar1Workspace &ws,
    int n, int p,
    const double *x, const double *del, const double *di,
    const double *beta_h1, const double *v_h1,
    double alpha_h, double alpha_h1,
    int varfixed, int varnonneg, int is_cox_limit,
    int tier, double *scalars_out
) {
    const int r_tot = p + n;
    const int m = ws.risk.m;
    const double pi_val = M_PI;
    const fhl::XZDesignView xzv = ws.xz.view();
    Ar1Prec &prec = ws.prec;

    if (p > 0) {
        Eigen::Map<Eigen::VectorXd>(ws.x_beta.data(), n).noalias() =
            Eigen::Map<const Eigen::MatrixXd>(x, n, p) * Eigen::Map<const Eigen::VectorXd>(beta_h1, p);
    } else {
        std::fill_n(ws.x_beta.data(), n, 0.0);
    }
    for (int r = 0; r < n; ++r) {
        ws.muh[static_cast<std::size_t>(r)] = ws.x_beta[static_cast<std::size_t>(r)] + v_h1[r];
        ws.Wi[static_cast<std::size_t>(r)] = std::exp(ws.muh[static_cast<std::size_t>(r)]);
    }

    fhl::risk_backward(ws.risk, ws.Wi.data(), ws.denom.data(), ws.risk_ws);
    for (int k = 0; k < m; ++k) {
        const double c0 = di[k] / ws.denom[static_cast<std::size_t>(k)];
        ws.cla0[static_cast<std::size_t>(k)] = c0;
        ws.As[static_cast<std::size_t>(k)] = (c0 * c0) / di[k];
    }
    fhl::risk_forward(ws.risk, ws.cla0.data(), ws.clam0.data(), ws.risk_ws);

    fhl::DoubleDouble hl1_p1{}, hl1_p2{};
    for (int r = 0; r < n; ++r) hl1_p1.add(del[r] * ws.muh[static_cast<std::size_t>(r)]);
    for (int k = 0; k < m; ++k) hl1_p2.add(di[k] * std::log(ws.denom[static_cast<std::size_t>(k)]));
    const double hlike1 = hl1_p1.to_double() - hl1_p2.to_double();

    double a_se = 0.0;
    if (!is_cox_limit) {
        const double a_cand = (!varfixed && !varnonneg && alpha_h <= 1.0000001e-06 && alpha_h1 <= 1.0000001e-06)
            ? alpha_h : alpha_h1;
        if (varfixed) a_se = (std::isfinite(a_cand) && a_cand > 1e-30) ? a_cand : 1e-30;
        else a_se = (std::isfinite(a_cand) && a_cand > 0.0) ? ((a_cand < 1e-30) ? 1e-30 : a_cand) : 1e-06;
    }

    double hlike2 = 0.0, hlike3 = 0.0, logdet_IArho = 0.0;
    if (!is_cox_limit && a_se > 0.0) {
        logdet_IArho = static_cast<double>(prec.q_active) * std::log(std::abs(1.0 - prec.rho * prec.rho));
        hlike2 = -(static_cast<double>(n) / 2.0) * std::log(2.0 * pi_val) -
                 (static_cast<double>(n) / 2.0) * std::log(a_se) + 0.5 * logdet_IArho;
        prec.prec_mv(v_h1, ws.IArho_vh.data());
        fhl::DoubleDouble quad{};
        for (int r = 0; r < n; ++r) quad.add(v_h1[r] * ws.IArho_vh[static_cast<std::size_t>(r)]);
        hlike3 = -quad.to_double() / (2.0 * a_se);
    }
    const double hliken = hlike1 + hlike2 + hlike3;

    double hpn1 = 0.0, hpn2 = 0.0, second = 0.0, df1 = 0.0;
    if (is_cox_limit) {
        double logdet_bb = 0.0;
        if (p > 0) {
            if (tier == 0) {
                fhl::gram0(xzv, true, ws.risk, ws.Wi.data(), ws.clam0.data(), ws.As.data(), ws.H0.data(), ws.gram_ws);
                Eigen::MatrixXd H0_bb = Eigen::Map<const Eigen::MatrixXd>(ws.H0.data(), r_tot, r_tot).topLeftCorner(p, p);
                Eigen::MatrixXd H0_bb_inv(p, p);
                if (!ws.solver.solve_inv(H0_bb.data(), H0_bb_inv.data(), p)) fhl::throw_error("Singular matrix in AR1frailtyHL (Cox limit H0_bb)");
                H0_bb_inv *= 2.0 * pi_val;
                logdet_bb = ws.solver.logdet_spd(H0_bb_inv.data(), p);
            } else {
                fhl::build_x_blocks(xzv, ws.risk, ws.Wi.data(), ws.clam0.data(), ws.As.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);
                Eigen::MatrixXd H0_bb_inv(p, p);
                if (!ws.solver.solve_inv(ws.H0_bb.data(), H0_bb_inv.data(), p)) fhl::throw_error("Singular matrix in AR1frailtyHL (Cox limit H0_bb)");
                H0_bb_inv *= 2.0 * pi_val;
                logdet_bb = ws.solver.logdet_spd(H0_bb_inv.data(), p);
            }
        }
        hpn2 = hlike1;
        hpn1 = hlike1 + 0.5 * logdet_bb;
        second = 0.0;
        df1 = static_cast<double>(p);
    } else {
        for (int r = 0; r < n; ++r) ws.mu_step[static_cast<std::size_t>(r)] = ws.Wi[static_cast<std::size_t>(r)] * ws.clam0[static_cast<std::size_t>(r)];
        double F_se = 0.0;
        ar1_eval_F_dord2(ws, a_se, ws.mu_step.data(), nullptr, &F_se, nullptr);
        second = -F_se / 24.0;

        if (tier == 0) {
            const std::size_t rr_len = static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(r_tot);
            fhl::gram0(xzv, true, ws.risk, ws.Wi.data(), ws.clam0.data(), ws.As.data(), ws.H0.data(), ws.gram_ws);
            if (a_se <= 1e-3) {
                Eigen::MatrixXd sc_H22(n, n), sc_H22_inv(n, n);
                for (int c = 0; c < n; ++c) {
                    for (int r = 0; r < n; ++r) sc_H22(r, c) = a_se * ws.H0[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(r_tot) * static_cast<std::size_t>(p + c)];
                }
                prec.add_scaled_prec(sc_H22.data(), n, 0, 1.0);
                if (!ws.solver.solve_inv(sc_H22.data(), sc_H22_inv.data(), n)) fhl::throw_error("Singular matrix in AR1frailtyHL (scaled H_se)");
                const double logdet_sc_H22 = ws.solver.logdet_spd(sc_H22.data(), n);
                double logdet_2pi_Sinv = 0.0;
                if (p > 0) {
                    Eigen::Map<const Eigen::MatrixXd> H0_m(ws.H0.data(), r_tot, r_tot);
                    Eigen::MatrixXd B_sc = H0_m.bottomLeftCorner(n, p);
                    Eigen::MatrixXd WB_sc = sc_H22_inv * B_sc;
                    Eigen::MatrixXd S_bb = H0_m.topLeftCorner(p, p) - a_se * (B_sc.transpose() * WB_sc);
                    Eigen::MatrixXd S_inv(p, p);
                    if (!ws.solver.solve_inv(S_bb.data(), S_inv.data(), p)) fhl::throw_error("Singular matrix in AR1frailtyHL (scaled H_se)");
                    Eigen::MatrixXd mat_2pi = (2.0 * pi_val) * S_inv;
                    logdet_2pi_Sinv = ws.solver.logdet_spd(mat_2pi.data(), p);
                    Eigen::MatrixXd K_bp = S_inv * WB_sc.transpose();
                    Eigen::Map<Eigen::MatrixXd> Hi_m(ws.Hinv.data(), r_tot, r_tot);
                    Hi_m.topLeftCorner(p, p) = S_inv;
                    Hi_m.topRightCorner(p, n).noalias() = -a_se * K_bp;
                    Hi_m.bottomLeftCorner(n, p).noalias() = -a_se * K_bp.transpose();
                    Hi_m.bottomRightCorner(n, n).noalias() = a_se * (sc_H22_inv + a_se * (WB_sc * K_bp));
                } else {
                    for (std::size_t idx = 0; idx < static_cast<std::size_t>(n) * static_cast<std::size_t>(n); ++idx) {
                        ws.Hinv[idx] = a_se * sc_H22_inv.data()[idx];
                    }
                }
                hpn2 = hlike1 + hlike3 + 0.5 * logdet_IArho - 0.5 * logdet_sc_H22;
                hpn1 = hpn2 + 0.5 * logdet_2pi_Sinv;
            } else {
                const double ialph1 = 1.0 / a_se;
                std::copy_n(ws.H0.data(), rr_len, ws.H.data());
                prec.add_scaled_prec(ws.H.data(), r_tot, p, ialph1);
                double logdet_tot = 0.0, logdet_zz = 0.0;
                if (p > 0) {
                    if (!ws.solver.lognormal_inverse_logdet(ws.H.data(), p, n, nullptr, ws.Hinv.data(), nullptr, &logdet_tot)) {
                        fhl::throw_error("Singular matrix in AR1frailtyHL (H_se)");
                    }
                    Eigen::MatrixXd S_inv_c = Eigen::Map<const Eigen::MatrixXd>(ws.Hinv.data(), r_tot, r_tot).topLeftCorner(p, p);
                    const double ld_Sinv = ws.solver.logdet_spd(S_inv_c.data(), p);
                    logdet_zz = logdet_tot + ld_Sinv;
                } else {
                    if (!ws.solver.solve_inv(ws.H.data(), ws.Hinv.data(), r_tot)) fhl::throw_error("Singular matrix in AR1frailtyHL (H_se)");
                    logdet_zz = ws.solver.logdet_spd(ws.H.data(), n);
                    logdet_tot = logdet_zz;
                }
                const double logdet1 = static_cast<double>(r_tot) * std::log(2.0 * pi_val) - logdet_tot;
                const double logdet_H22 = logdet_zz - static_cast<double>(n) * std::log(2.0 * pi_val);
                hpn1 = hliken + 0.5 * logdet1;
                hpn2 = hliken - 0.5 * logdet_H22;
            }
            df1 = fhl::SchurSolver::trace_ab(ws.Hinv.data(), ws.H0.data(), r_tot);
        } else {
            // Tier-M (500 < n <= 1500, exact 1-buffer Schur) and Tier-L (n > 1500, matrix-free se_core)
            const int nth = fhl::fhl_omp_threads();
            const bool use_scaled_se = (a_se <= 1e-3);
            const double alpha_sc = use_scaled_se ? a_se : 1.0;
            const double prec_sc = use_scaled_se ? 1.0 : (1.0 / a_se);
            fhl::build_x_blocks(xzv, ws.risk, ws.Wi.data(), ws.clam0.data(), ws.As.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);

            Ar1TraceResult tr_se;
            if (tier == 1) {
                Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(n);
                fhl::gram0(xzv, false, ws.risk, ws.Wi.data(), ws.clam0.data(), ws.As.data(), H_buf.data(), ws.gram_ws);
                if (use_scaled_se) {
                    H_buf *= a_se;
                    prec.add_scaled_prec(H_buf.data(), n, 0, 1.0);
                } else {
                    prec.add_scaled_prec(H_buf.data(), n, 0, prec_sc);
                }
                if (!fhl::SchurSolver::chol_inplace(H_buf)) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (Tier-M H_se)");
                }
                fhl::DoubleDouble ld_dd{};
                for (int r = 0; r < n; ++r) ld_dd.add(2.0 * std::log(H_buf(r, r)));
                tr_se.logdet_Htil = ld_dd.to_double();

                if (p > 0) {
                    Eigen::Map<const Eigen::MatrixXd> Hbz_map(ws.H0_bz.data(), p, n);
                    Eigen::Map<Eigen::MatrixXd> Wb_map(ws.Wb.data(), n, p);
                    Wb_map.noalias() = Hbz_map.transpose();
                    fhl::SchurSolver::llt_solve_from_lower(H_buf, Wb_map);
                    Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
                    S_map.noalias() = Eigen::Map<const Eigen::MatrixXd>(ws.H0_bb.data(), p, p) - alpha_sc * (Hbz_map * Wb_map);
                    for (int j = 0; j < p; ++j) {
                        for (int i = j + 1; i < p; ++i) {
                            const double avg = 0.5 * (S_map(i, j) + S_map(j, i));
                            S_map(i, j) = avg;
                            S_map(j, i) = avg;
                        }
                    }
                    if (!ws.solver.solve_inv(ws.S_bb.data(), ws.S_inv.data(), p)) {
                        fhl::throw_error("Singular matrix in AR1frailtyHL (Tier-M S_se)");
                    }
                    Eigen::Map<Eigen::MatrixXd>(ws.V_bz.data(), n, p).noalias() = alpha_sc * Wb_map;
                }
                if (!fhl::SchurSolver::invert_lower_chol_inplace(H_buf, n, ws.chol_inv_buf)) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (Tier-M inv_se)");
                }
                fhl::DoubleDouble m1{}, m2{}, m3{};
                for (int r = 0; r < n; ++r) {
                    const double d = H_buf(r, r);
                    m1.add(d);
                    const int rl = prec.role[static_cast<std::size_t>(r)];
                    if (rl == 0) m3.add(2.0 * d);
                    else if (rl == 1) m3.add(d);
                }
                for (int e = 0; e < prec.n_edges; ++e) {
                    m2.add(H_buf(prec.edge_u[static_cast<std::size_t>(e)], prec.edge_v[static_cast<std::size_t>(e)]));
                }
                tr_se.tr_M1 = m1.to_double();
                tr_se.tr_M2 = m2.to_double();
                tr_se.tr_M3 = m3.to_double();
            } else {
                if (!prec.factorize_P(ws.mu_step.data(), alpha_sc, prec_sc)) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (P_sp se_core)");
                }
                const fhl::PcgConfig pcg_cfg{200, 1e-10, 1e-14};
                if (p > 0) {
                    if (!ar1_solve_schur_pcg(
                            ws, p, n, alpha_sc, prec_sc, ws.H0_bb.data(), ws.H0_bz.data(),
                            nullptr, nullptr, false, ws.S_inv.data(), ws.Wb.data(),
                            nullptr, nullptr, pcg_cfg, nth)) {
                        fhl::throw_error("Singular matrix in AR1frailtyHL (Schur-PCG se_core)");
                    }
                    Eigen::Map<Eigen::MatrixXd>(ws.V_bz.data(), n, p).noalias() =
                        alpha_sc * Eigen::Map<const Eigen::MatrixXd>(ws.Wb.data(), n, p);
                }
                if (!ar1_eval_traces_tier_l(
                        ws, n, m, alpha_sc, prec_sc, ws.Wi.data(), ws.clam0.data(), ws.As.data(), ws.mu_step.data(),
                        false, nullptr, nullptr, nullptr,
                        0, nullptr, nullptr, nullptr, nullptr,
                        true, 25, nth, tr_se)) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (se_core trace)");
                }
            }

            double logdet_2pi_Sinv = 0.0;
            if (p > 0) {
                Eigen::MatrixXd mat_2pi = (2.0 * pi_val) * Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                logdet_2pi_Sinv = ws.solver.logdet_spd(mat_2pi.data(), p);
            }

            if (use_scaled_se) {
                hpn2 = hlike1 + hlike3 + 0.5 * logdet_IArho - 0.5 * tr_se.logdet_Htil;
                hpn1 = hpn2 + 0.5 * logdet_2pi_Sinv;
            } else {
                const double logdet_H22_scaled = tr_se.logdet_Htil - static_cast<double>(n) * std::log(2.0 * pi_val);
                hpn2 = hliken - 0.5 * logdet_H22_scaled;
                hpn1 = hpn2 + 0.5 * logdet_2pi_Sinv;
            }

            // df1 = p + n - a_se^{-1} * tr(H^{ZZ} * IArho)
            double L1_oa = (use_scaled_se ? 1.0 : (1.0 / a_se)) * tr_se.tr_M1;
            double L2_oa = (use_scaled_se ? 1.0 : (1.0 / a_se)) * tr_se.tr_M2;
            double L3_oa = (use_scaled_se ? 1.0 : (1.0 / a_se)) * tr_se.tr_M3;
            if (p > 0) {
                Eigen::Map<const Eigen::MatrixXd> V_m(ws.V_bz.data(), n, p);
                Eigen::Map<const Eigen::MatrixXd> Si_m(ws.S_inv.data(), p, p);
                Eigen::MatrixXd M1_p = V_m.transpose() * V_m;
                Eigen::MatrixXd M3_p = Eigen::MatrixXd::Zero(p, p);
                for (int r = 0; r < n; ++r) {
                    const int rl = prec.role[static_cast<std::size_t>(r)];
                    if (rl == 0) M3_p.noalias() += 2.0 * (V_m.row(r).transpose() * V_m.row(r));
                    else if (rl == 1) M3_p.noalias() += V_m.row(r).transpose() * V_m.row(r);
                }
                Eigen::MatrixXd M2_p = Eigen::MatrixXd::Zero(p, p);
                for (int e = 0; e < prec.n_edges; ++e) {
                    const int u = prec.edge_u[static_cast<std::size_t>(e)], w = prec.edge_v[static_cast<std::size_t>(e)];
                    M2_p.noalias() += 0.5 * (V_m.row(u).transpose() * V_m.row(w) + V_m.row(w).transpose() * V_m.row(u));
                }
                L1_oa += fhl::SchurSolver::trace_ab(Si_m.data(), M1_p.data(), p) / a_se;
                L2_oa += fhl::SchurSolver::trace_ab(Si_m.data(), M2_p.data(), p) / a_se;
                L3_oa += fhl::SchurSolver::trace_ab(Si_m.data(), M3_p.data(), p) / a_se;
            }
            const double rho2_cur = prec.rho * prec.rho;
            const double tr_Hzz_IArho_oa = (1.0 + rho2_cur) * L1_oa - rho2_cur * L3_oa - 2.0 * prec.rho * L2_oa;
            df1 = static_cast<double>(p + n) - tr_Hzz_IArho_oa;
        }
    }

    const double hpn3 = hpn1 + second;
    scalars_out[0] = hliken;
    scalars_out[1] = hpn1;
    scalars_out[2] = hpn2;
    scalars_out[3] = hpn3;
    scalars_out[4] = hlike1;
    scalars_out[5] = df1;
}

} // namespace

extern "C" SEXP fhl_fit_cox_ar1(
    SEXP x_s, SEXP z_list_s, SEXP y_s, SEXP del_s, SEXP Mi_s,
    SEXP idx2_s, SEXP t2_s, SEXP di_s,
    SEXP beta_init_s, SEXP v_init_s, SEXP alpha_init_s,
    SEXP mord_s, SEXP dord_s, SEXP varfixed_s, SEXP varnonneg_s,
    SEXP max_iter_s, SEXP convergence_s
) {
    (void)y_s;
    (void)t2_s;
    return fhl::fhl_guard_call([&]() -> SEXP {
        if (TYPEOF(x_s) != REALSXP || !Rf_isMatrix(x_s) || Rf_isNull(z_list_s) ||
            TYPEOF(del_s) != REALSXP || TYPEOF(di_s) != REALSXP ||
            TYPEOF(beta_init_s) != REALSXP || TYPEOF(v_init_s) != REALSXP ||
            TYPEOF(alpha_init_s) != REALSXP) {
            fhl::throw_error("Invalid arguments passed to fhl_fit_cox_ar1");
        }
        if (TYPEOF(z_list_s) == VECSXP && !Rf_isS4(z_list_s) && Rf_length(z_list_s) != 1) {
            fhl::throw_error("z_list_s must be a list of length 1 in fhl_fit_cox_ar1");
        }
        const int n = Rf_nrows(x_s), p = Rf_ncols(x_s);
        if (n <= 0 || p < 0) {
            fhl::throw_error("Invalid X dimensions (%d x %d) in fhl_fit_cox_ar1", n, p);
        }
        const int r_tot = p + n;
        if (Rf_length(mord_s) != 1) fhl::throw_error("mord_s must be scalar in fhl_fit_cox_ar1");
        const int mord = Rf_asInteger(mord_s);
        if (mord == NA_INTEGER || (mord != 0 && mord != 1)) fhl::throw_error("mord must be 0 or 1 in fhl_fit_cox_ar1");
        if (Rf_length(dord_s) != 1) fhl::throw_error("dord_s must be scalar in fhl_fit_cox_ar1");
        const int dord = Rf_asInteger(dord_s);
        if (dord == NA_INTEGER || (dord != 0 && dord != 1 && dord != 2)) fhl::throw_error("dord must be 0, 1, or 2 in fhl_fit_cox_ar1");
        if (Rf_length(varfixed_s) != 1) fhl::throw_error("varfixed_s must be scalar in fhl_fit_cox_ar1");
        const int varfixed = Rf_asLogical(varfixed_s);
        if (varfixed == NA_LOGICAL) fhl::throw_error("varfixed must be non-NA logical in fhl_fit_cox_ar1");
        if (Rf_length(varnonneg_s) != 1) fhl::throw_error("varnonneg_s must be scalar in fhl_fit_cox_ar1");
        const int varnonneg = Rf_asLogical(varnonneg_s);
        if (varnonneg == NA_LOGICAL) fhl::throw_error("varnonneg must be non-NA logical in fhl_fit_cox_ar1");
        if (Rf_length(max_iter_s) != 1) fhl::throw_error("max_iter_s must be scalar in fhl_fit_cox_ar1");
        const int max_iter = Rf_asInteger(max_iter_s);
        if (max_iter == NA_INTEGER || max_iter < 1) fhl::throw_error("max_iter must be >= 1 in fhl_fit_cox_ar1");
        if (Rf_length(convergence_s) != 1) fhl::throw_error("convergence_s must be scalar in fhl_fit_cox_ar1");
        const double tol = Rf_asReal(convergence_s);
        if (!R_FINITE(tol) || tol <= 0.0) fhl::throw_error("convergence must be positive finite in fhl_fit_cox_ar1");

        Ar1Workspace ws;
        fhl::unpack_risk(Mi_s, ws.risk);
        if (ws.risk.n != n) fhl::throw_error("Risk-set row count (%d) does not match n (%d) in fhl_fit_cox_ar1", ws.risk.n, n);
        if (Rf_length(idx2_s) != 1 || Rf_asInteger(idx2_s) == NA_INTEGER || Rf_asInteger(idx2_s) != ws.risk.m) {
            fhl::throw_error("idx2_s must equal risk.m (%d) in fhl_fit_cox_ar1", ws.risk.m);
        }
        if (Rf_length(del_s) != n) fhl::throw_error("del_s length mismatch in fhl_fit_cox_ar1 (expected %d)", n);
        if (Rf_length(di_s) != ws.risk.m) fhl::throw_error("di_s length mismatch in fhl_fit_cox_ar1 (expected %d)", ws.risk.m);
        if (Rf_length(beta_init_s) != p) fhl::throw_error("beta_init_s length mismatch in fhl_fit_cox_ar1 (expected %d)", p);
        if (Rf_length(v_init_s) != n) fhl::throw_error("v_init_s length mismatch in fhl_fit_cox_ar1 (expected %d)", n);
        if (Rf_length(alpha_init_s) != 1) fhl::throw_error("alpha_init_s length mismatch in fhl_fit_cox_ar1 (expected 1)");

        const double *del_ptr = REAL(del_s);
        const double *di_ptr = REAL(di_s);
        const double *beta_in = REAL(beta_init_s);
        const double *v_in = REAL(v_init_s);
        double alpha_curr = REAL(alpha_init_s)[0];
        for (int i = 0; i < n; ++i) {
            if (!R_FINITE(del_ptr[i])) fhl::throw_error("del_s contains non-finite values in fhl_fit_cox_ar1");
            if (!R_FINITE(v_in[i])) fhl::throw_error("v_init_s contains non-finite values in fhl_fit_cox_ar1");
        }
        for (int r = 0; r < ws.risk.m; ++r) {
            if (!R_FINITE(di_ptr[r]) || di_ptr[r] <= 0.0) fhl::throw_error("di_s must be positive finite in fhl_fit_cox_ar1");
        }
        for (int j = 0; j < p; ++j) {
            if (!R_FINITE(beta_in[j])) fhl::throw_error("beta_init_s contains non-finite values in fhl_fit_cox_ar1");
        }
        if (!R_FINITE(alpha_curr) || alpha_curr < 0.0) {
            fhl::throw_error("alpha_init_s must be finite and non-negative in fhl_fit_cox_ar1");
        }

        ws.prec.init_topology(z_list_s, n, ws.risk);
        ws.xz.init_identity(REAL(x_s), n, p);

        const bool full_mat = fhl::fhl_option_full_matrix();
        const bool compact_ret = (!full_mat && (n > 2000 || r_tot > 2000));
        const int tier = (n <= 500) ? 0 : ((n <= 1500) ? 1 : 2);
        ws.init_sizes(n, p, ws.risk.m, tier, mord, dord, varfixed);

        if (p > 0) std::copy_n(beta_in, p, ws.beta_curr.data());
        if (n > 0) std::copy_n(v_in, n, ws.v_curr.data());
        double rho = 0.5;

        fhl::ProtectGuard pg;
        SEXP beta_h0_s = pg.protect(Rf_allocMatrix(REALSXP, p, 1));
        SEXP v_h0_s = pg.protect(Rf_allocMatrix(REALSXP, n, 1));
        SEXP beta_h_s = pg.protect(Rf_allocMatrix(REALSXP, p, 1));
        SEXP v_h_s = pg.protect(Rf_allocMatrix(REALSXP, n, 1));
        SEXP alpha_h0_out_s = pg.protect(Rf_allocVector(REALSXP, 1));
        SEXP alpha_h_out_s = pg.protect(Rf_allocVector(REALSXP, 1));
        SEXP dft_s = pg.protect(Rf_allocMatrix(REALSXP, r_tot, 1));
        SEXP Hinv_s = compact_ret ? R_NilValue : pg.protect(Rf_allocMatrix(REALSXP, r_tot, r_tot));
        SEXP clam0_s = pg.protect(Rf_allocMatrix(REALSXP, n, 1));
        SEXP se_beta_s = pg.protect(Rf_allocMatrix(REALSXP, p, 1));

        double err = 1.0;
        int print_i = 1;
        double print_err = 1.0;
        double rho_0_last = 0.5, rho_h_last = 0.5, se_rho_last = 0.0;
        ws.prec.update_rho(rho);

        for (int ii = 1; ii <= max_iter; ++ii) {
            if (ii > 1 && err < tol) break;
            fhl::check_interrupt();
            ws.prec.update_rho(rho);
            if (p > 0) std::copy_n(ws.beta_curr.data(), p, REAL(beta_h0_s));
            if (n > 0) std::copy_n(ws.v_curr.data(), n, REAL(v_h0_s));
            rho_0_last = rho;
            int rho_capped = 0;

            ar1_step_core(
                ws, n, p, ws.risk.m,
                REAL(x_s), del_ptr, di_ptr,
                REAL(beta_h0_s), REAL(v_h0_s), alpha_curr,
                mord, dord, varfixed, varnonneg,
                rho_0_last, tier, (!compact_ret && tier == 0),
                REAL(beta_h_s), REAL(v_h_s), REAL(alpha_h0_out_s), REAL(alpha_h_out_s),
                REAL(dft_s), compact_ret ? nullptr : REAL(Hinv_s), REAL(clam0_s),
                REAL(se_beta_s), &rho_h_last, &se_rho_last, &rho_capped
            );

            const double alpha_h0_val = REAL(alpha_h0_out_s)[0];
            const double alpha_h1_val = REAL(alpha_h_out_s)[0];
            double diff_b = 0.0, diff_v = 0.0;
            for (int j = 0; j < p; ++j) diff_b += std::abs(REAL(beta_h_s)[j] - REAL(beta_h0_s)[j]);
            for (int j = 0; j < n; ++j) diff_v += std::abs(REAL(v_h_s)[j] - REAL(v_h0_s)[j]);
            err = std::abs(alpha_h0_val - alpha_h1_val) + diff_v + diff_b + std::abs(rho_h_last - rho_0_last);
            if (rho_capped && err < tol) err = tol;

            if (p > 0) std::copy_n(REAL(beta_h_s), p, ws.beta_curr.data());
            if (n > 0) std::copy_n(REAL(v_h_s), n, ws.v_curr.data());
            alpha_curr = alpha_h1_val;
            rho = rho_h_last;
            if (!R_FINITE(err)) {
                print_err = NA_REAL;
                print_i = ii;
                break;
            }
            print_err = err;
            print_i = ii;
        }
        ws.prec.update_rho(rho_h_last);

        const int is_cox_limit = (varfixed && REAL(alpha_init_s)[0] <= 0.0) ? 1 : 0;

        // If full_matrix == TRUE (or n in 501..2000 with r_tot <= 2000) and tier >= 1, build exact Hinv_s once at converged point
        if (!compact_ret && tier >= 1 && !is_cox_limit) {
            ws.prec.update_rho(rho_0_last);
            const double a0_fin = REAL(alpha_h0_out_s)[0];
            const bool sc_fin = (a0_fin <= 1e-3);
            Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(n);
            fhl::gram0(ws.xz.view(), false, ws.risk, ws.Wi.data(), REAL(clam0_s), ws.As.data(), H_buf.data(), ws.gram_ws);
            if (sc_fin) {
                H_buf *= a0_fin;
                ws.prec.add_scaled_prec(H_buf.data(), n, 0, 1.0);
                Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_w(H_buf);
                if (llt_w.info() != Eigen::Success) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (full Hinv)");
                }
                if (p > 0) {
                    Eigen::Map<const Eigen::MatrixXd> Hbz_m(ws.H0_bz.data(), p, n);
                    Eigen::MatrixXd Wb_sc = Hbz_m.transpose();
                    llt_w.solveInPlace(Wb_sc);
                    Eigen::MatrixXd S_bb = Eigen::Map<const Eigen::MatrixXd>(ws.H0_bb.data(), p, p) - a0_fin * (Hbz_m * Wb_sc);
                    Eigen::MatrixXd S_inv(p, p);
                    if (!ws.solver.solve_inv(S_bb.data(), S_inv.data(), p)) {
                        fhl::throw_error("Singular matrix in AR1frailtyHL (full Hinv S)");
                    }
                    Eigen::MatrixXd K_bp = S_inv * Wb_sc.transpose();
                    Eigen::MatrixXd W_inv = Eigen::MatrixXd::Identity(n, n);
                    llt_w.solveInPlace(W_inv);
                    Eigen::Map<Eigen::MatrixXd> Hi_m(REAL(Hinv_s), r_tot, r_tot);
                    Hi_m.topLeftCorner(p, p) = S_inv;
                    Hi_m.topRightCorner(p, n).noalias() = -a0_fin * K_bp;
                    Hi_m.bottomLeftCorner(n, p).noalias() = -a0_fin * K_bp.transpose();
                    Hi_m.bottomRightCorner(n, n).noalias() = a0_fin * (W_inv + a0_fin * (Wb_sc * K_bp));
                } else {
                    Eigen::Map<Eigen::MatrixXd> Hi_m(REAL(Hinv_s), n, n);
                    Hi_m.setIdentity();
                    llt_w.solveInPlace(Hi_m);
                    Hi_m *= a0_fin;
                }
            } else {
                ws.prec.add_scaled_prec(H_buf.data(), n, 0, 1.0 / a0_fin);
                if (!fhl::SchurSolver::chol_inplace(H_buf)) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (full Hinv)");
                }
                if (p > 0) {
                    Eigen::Map<const Eigen::MatrixXd> Hbz_m(ws.H0_bz.data(), p, n);
                    Eigen::Map<Eigen::MatrixXd> Wb_m(ws.Wb.data(), n, p);
                    Wb_m.noalias() = Hbz_m.transpose();
                    fhl::SchurSolver::llt_solve_from_lower(H_buf, Wb_m);
                    Eigen::MatrixXd S_bb = Eigen::Map<const Eigen::MatrixXd>(ws.H0_bb.data(), p, p) - Hbz_m * Wb_m;
                    if (!ws.solver.solve_inv(S_bb.data(), ws.S_inv.data(), p)) {
                        fhl::throw_error("Singular matrix in AR1frailtyHL (full Hinv S)");
                    }
                    Eigen::Map<const Eigen::MatrixXd> Si_m(ws.S_inv.data(), p, p);
                    Eigen::Map<Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, n);
                    Pbz_m.noalias() = -Si_m * Wb_m.transpose();
                }
                if (!fhl::SchurSolver::invert_lower_chol_inplace(H_buf, n, ws.chol_inv_buf)) {
                    fhl::throw_error("Singular matrix in AR1frailtyHL (full Hinv)");
                }
                if (p > 0) {
                    Eigen::Map<const Eigen::MatrixXd> Wb_m(ws.Wb.data(), n, p);
                    Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, n);
                    H_buf.noalias() -= Wb_m * Pbz_m;
                }
                Eigen::Map<Eigen::MatrixXd> Hi_m(REAL(Hinv_s), r_tot, r_tot);
                if (p > 0) {
                    Hi_m.topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                    Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, n);
                    Hi_m.topRightCorner(p, n) = Pbz_m;
                    Hi_m.bottomLeftCorner(n, p) = Pbz_m.transpose();
                }
                Hi_m.bottomRightCorner(n, n) = H_buf;
            }
            ws.prec.update_rho(rho_h_last);
        }

        SEXP res2 = pg.protect(Rf_allocVector(VECSXP, 25));
        SET_VECTOR_ELT(res2, 0, x_s);
        SET_VECTOR_ELT(res2, 1, R_NilValue);
        SET_VECTOR_ELT(res2, 2, y_s);
        SET_VECTOR_ELT(res2, 3, del_s);
        SET_VECTOR_ELT(res2, 4, Mi_s);
        SET_VECTOR_ELT(res2, 5, idx2_s);
        SET_VECTOR_ELT(res2, 6, t2_s);
        SET_VECTOR_ELT(res2, 7, di_s);
        SET_VECTOR_ELT(res2, 8, beta_h0_s);
        SET_VECTOR_ELT(res2, 9, v_h0_s);
        SET_VECTOR_ELT(res2, 10, beta_h_s);
        SET_VECTOR_ELT(res2, 11, v_h_s);
        SET_VECTOR_ELT(res2, 12, alpha_h0_out_s);
        SET_VECTOR_ELT(res2, 13, alpha_h_out_s);
        SET_VECTOR_ELT(res2, 14, dft_s);
        SET_VECTOR_ELT(res2, 15, Hinv_s);
        SET_VECTOR_ELT(res2, 16, clam0_s);
        SET_VECTOR_ELT(res2, 17, R_NilValue);
        SET_VECTOR_ELT(res2, 18, R_NilValue);
        SET_VECTOR_ELT(res2, 19, se_beta_s);
        SET_VECTOR_ELT(res2, 20, R_NilValue);
        SET_VECTOR_ELT(res2, 21, R_NilValue);
        SET_VECTOR_ELT(res2, 22, Rf_ScalarReal(rho_0_last));
        SET_VECTOR_ELT(res2, 23, Rf_ScalarReal(rho_h_last));
        SET_VECTOR_ELT(res2, 24, Rf_ScalarReal(se_rho_last));

        double scalars[6]{};
        ar1_se_core(
            ws, n, p, REAL(x_s), del_ptr, di_ptr,
            REAL(beta_h_s), REAL(v_h_s),
            REAL(alpha_h0_out_s)[0], REAL(alpha_h_out_s)[0],
            varfixed, varnonneg, is_cox_limit, tier, scalars
        );

        SEXP res3 = pg.protect(Rf_allocVector(VECSXP, 7));
        SET_VECTOR_ELT(res3, 0, Rf_ScalarReal(0.0));
        for (int j = 0; j < 5; ++j) {
            SEXP s_val = PROTECT(Rf_allocMatrix(REALSXP, 1, 1));
            REAL(s_val)[0] = scalars[j];
            SET_VECTOR_ELT(res3, j + 1, s_val);
            UNPROTECT(1);
        }
        SET_VECTOR_ELT(res3, 6, Rf_ScalarReal(scalars[5]));

        SEXP out = pg.protect(Rf_allocVector(VECSXP, 5));
        SET_VECTOR_ELT(out, 0, res2);
        SET_VECTOR_ELT(out, 1, res3);
        SET_VECTOR_ELT(out, 2, Rf_ScalarInteger(print_i));
        SET_VECTOR_ELT(out, 3, Rf_ScalarReal(print_err));
        SET_VECTOR_ELT(out, 4, R_NilValue);

        pg.release();
        return out;
    });
}
