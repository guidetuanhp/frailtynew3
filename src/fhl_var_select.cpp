#include "fhl_core_cpp.h"
#include "fhl_linalg_cpp.h"
#include "fhl_native_api_cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kLargeQThreshold = 2000;
constexpr int kErrCap = 256;
constexpr int kMaxIter1RE = 2000;
constexpr int kMaxIter2RE = 300;
constexpr double kConvTol = 1e-7;
constexpr double kDivTol = 5.0;
constexpr double kPi = M_PI;

inline std::size_t sz(int n) noexcept {
    return static_cast<std::size_t>(std::max(0, n));
}

inline bool all_finite(const double *a, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) return false;
    }
    return true;
}

inline bool set_err(char *err_buf, std::size_t err_cap, const char *msg) noexcept {
    if (err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s", msg);
        err_buf[err_cap - 1] = '\0';
    }
    return false;
}

inline bool set_err_tag(char *err_buf, std::size_t err_cap, const char *prefix, const char *tag) noexcept {
    if (err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s%s", prefix, tag);
        err_buf[err_cap - 1] = '\0';
    }
    return false;
}

struct VsGridResult {
    bool pt_ok = false;
    int rep = 1;
    int conv = 0;
    int valid = 0;
    double bic = 0.0;
    std::vector<double> B;
    std::vector<double> se;
    std::vector<double> v;
    std::vector<double> alpha;
    char err_buf[kErrCap]{};
};

struct VsThreadWorkspace {
    std::vector<double> alpha_rep, u_diag;
    std::vector<double> eta, zv, expeta, denom, cla0, as_vec, clam0, res_vec;
    std::vector<double> dft, step, wl_diag, hft;
    std::vector<double> B_curr, B_next, v_curr, v_next, alpha_curr, alpha_next, se_curr;

    std::vector<double> c_vh, dv, z_dv, mt_dexp, dcla0;
    std::vector<double> dexpeta_buf, dBi_buf, dAs_buf, tr_out;
    std::vector<const double *> dw_ptrs, db_ptrs, da_ptrs;
    std::vector<double> iB_diag;

    // 2-RE Kronecker buffers
    std::vector<double> iS0, iSig_v, A0_all, iB0_all, dS0, tr_BB_tri, hk, B1_all, B2_all;
    std::vector<const double *> hcols;
    std::vector<double> dk, ddk, ddk_inv, step_a, M0, iS0_check;

    // Dense Q <= kLargeQThreshold buffers
    std::vector<double> G_mat, H22, Hinv;

    // Tier-L Q > kLargeQThreshold buffers (0 QxQ for varfixed; <=1 schur_buffer(q) otherwise)
    std::vector<double> H_bb, H_bz, S_inv, D_zz, P_bz;
    std::vector<double> U_np, XPbb, F_X, F_U, PF_1, PF_2, f_pf2, q_row;
    std::vector<double> eff_j, col_buf, rf_j, a_fj, tmp_q, tmp_n, tmp_m, tmp_p1;

    // Post-fit BIC & sandwich SE buffers
    std::vector<double> mat11, mat12, S_qp, mmat, pos_mmat_WL, neg_minv, tmp_pp, iHs;

    fhl::RiskWorkspace risk_ws;
    fhl::GramWorkspace gram_ws;
    fhl::SchurSolver solver;

    void ensure(int n, int p, int q, int m, int nrand, int n_alpha, bool is_2re, bool varfixed) {
        const std::size_t sn = sz(n), sp = sz(p), sq = sz(q), sm = sz(m);
        const std::size_t sr = sp + sq;
        const std::size_t spp = sp * sp;
        const std::size_t spq = sp * sq;
        const std::size_t snr = sz(nrand);
        const std::size_t sna = sz(n_alpha);
        const std::size_t K = is_2re ? sna : snr;

        auto grow = [](std::vector<double> &vec, std::size_t need) {
            if (vec.size() < need) vec.resize(need);
        };

        grow(alpha_rep, sq);
        grow(u_diag, sq);
        grow(eta, sn);
        grow(zv, sn);
        grow(expeta, sn);
        grow(denom, sm);
        grow(cla0, sm);
        grow(as_vec, sm);
        grow(clam0, sn);
        grow(res_vec, sn);
        grow(dft, sr);
        grow(step, sr);
        grow(wl_diag, sp);
        grow(hft, sp);

        grow(B_curr, sp);
        grow(B_next, sp);
        grow(v_curr, sq);
        grow(v_next, sq);
        grow(alpha_curr, sna);
        grow(alpha_next, sna);
        grow(se_curr, sp);

        if (!varfixed || is_2re) {
            grow(c_vh, sq);
            grow(dv, sq);
            grow(z_dv, sn);
            grow(mt_dexp, sm);
            grow(dcla0, sm);
            grow(dexpeta_buf, K * sn);
            grow(dBi_buf, K * sn);
            grow(dAs_buf, K * sm);
            grow(tr_out, K);
            dw_ptrs.resize(K);
            db_ptrs.resize(K);
            da_ptrs.resize(K);
            for (std::size_t k = 0; k < K; ++k) {
                dw_ptrs[k] = dexpeta_buf.data() + k * sn;
                db_ptrs[k] = dBi_buf.data() + k * sn;
                da_ptrs[k] = dAs_buf.data() + k * sm;
            }
            if (!is_2re) grow(iB_diag, sq);
        }

        if (is_2re) {
            const std::size_t nr2 = snr * snr;
            grow(iS0, nr2);
            grow(iSig_v, sq);
            grow(A0_all, sna * nr2);
            grow(iB0_all, sna * nr2);
            grow(dS0, nr2);
            grow(tr_BB_tri, (sna * (sna + 1)) / 2);
            grow(hk, nr2);
            grow(B1_all, sna * nr2);
            grow(B2_all, sna * nr2);
            hcols.resize(snr);
            grow(dk, sna);
            grow(ddk, sna * sna);
            grow(ddk_inv, sna * sna);
            grow(step_a, sna);
            grow(M0, nr2);
            grow(iS0_check, nr2);
        }

        if (q <= kLargeQThreshold) {
            grow(G_mat, sr * sr);
            grow(H22, sq * sq);
            grow(Hinv, sr * sr);
        } else {
            grow(H_bb, spp);
            grow(H_bz, spq);
            grow(S_inv, spp);
            grow(eff_j, sn);
            grow(col_buf, sn);
            grow(rf_j, sn);
            grow(a_fj, sm);
            grow(F_X, sm * sp);
            grow(tmp_q, sq);
            if (varfixed) {
                grow(D_zz, sq);
                grow(tmp_n, sn);
                grow(tmp_m, sm);
            }
            if (!varfixed || is_2re) {
                grow(P_bz, spq);
                grow(U_np, sn * sp);
                grow(XPbb, sn * sp);
                grow(F_U, sm * sp);
                grow(PF_1, sm * sp);
                grow(PF_2, sm * sp);
                grow(f_pf2, sm);
                grow(q_row, sn);
                grow(tmp_m, sm);
                grow(tmp_p1, sp);
            }
        }

        grow(mat11, spp);
        grow(mat12, spq);
        grow(S_qp, spq);
        grow(mmat, spp);
        grow(pos_mmat_WL, spp);
        grow(neg_minv, spp);
        grow(tmp_pp, spp);
        grow(iHs, spp);
        risk_ws.ensure(m, n);
    }
};

bool penalty_weights(int pen_type, int n, int p, const double *B,
                     double tun1, double tun2,
                     double *hft, double *wl_diag,
                     char *err_buf, std::size_t err_cap) {
    if (pen_type == 0) {
        for (int i = 0; i < p; ++i) {
            hft[i] = tun1;
            wl_diag[i] = tun1 / (std::abs(B[i]) + 1e-8);
        }
        return true;
    }
    if (pen_type == 1) {
        const double lam = tun1;
        const double a = 3.7;
        for (int i = 0; i < p; ++i) {
            const double absB = std::abs(B[i]);
            double h = 0.0;
            if (absB < lam) {
                h = lam;
            } else if (absB < a * lam) {
                h = (a * lam - absB) / (a - 1.0);
            }
            hft[i] = h;
            wl_diag[i] = h / (absB + 1e-8);
        }
        return true;
    }
    const double tau = tun1;
    const double sig = tun2;
    if (std::abs(tau - 2.0) <= 1e-12) {
        const double h_lasso = std::sqrt(1.0 / sig) / static_cast<double>(n);
        if (!std::isfinite(h_lasso) || h_lasso < 0.0) {
            return set_err(err_buf, err_cap, "HL penalty derivative undefined");
        }
        for (int i = 0; i < p; ++i) {
            hft[i] = h_lasso;
            wl_diag[i] = h_lasso / (std::abs(B[i]) + 1e-8);
        }
        return true;
    }
    const double tm2_sq = (2.0 - tau) * (2.0 - tau);
    for (int i = 0; i < p; ++i) {
        const double absB = std::abs(B[i]);
        const double rad = std::sqrt(8.0 * tau * (B[i] * B[i]) / sig + tm2_sq);
        const double u_eff = (rad + 2.0 - tau) / 4.0 + 1e-8;
        if (!std::isfinite(u_eff) || u_eff <= 0.0) {
            return set_err(err_buf, err_cap, "HL penalty derivative undefined");
        }
        wl_diag[i] = 1.0 / (static_cast<double>(n) * sig * u_eff);
        hft[i] = absB * wl_diag[i];
    }
    return true;
}

bool kron_s0_inv_logdet(int nrand, int n_alpha, const double *alphas,
                        double *iS0_out, double *logdet_S0_out) {
    if (nrand <= 0 || nrand > 4) return false;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 4, 4> S0(nrand, nrand);
    const double alpha_cov = (n_alpha > nrand) ? alphas[n_alpha - 1] : 0.0;
    for (int c = 0; c < nrand; ++c) {
        for (int r = 0; r < nrand; ++r) {
            S0(r, c) = (r == c) ? alphas[r] : alpha_cov;
        }
    }
    if (!all_finite(S0.data(), static_cast<std::size_t>(nrand * nrand))) return false;
    for (int r = 0; r < nrand; ++r) {
        if (S0(r, r) <= 0.0) return false;
    }
    if (nrand == 2) {
        const double rho_abs = (std::abs(S0(0, 1)) / std::sqrt(S0(0, 0))) / std::sqrt(S0(1, 1));
        if (!std::isfinite(rho_abs) || rho_abs >= 1.0) return false;
    }
    Eigen::LLT<Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 4, 4>>> llt(S0);
    if (llt.info() != Eigen::Success) return false;
    double ld = 0.0;
    for (int j = 0; j < nrand; ++j) {
        const double d = S0(j, j);
        if (!std::isfinite(d) || d <= 0.0) return false;
        ld += 2.0 * std::log(d);
    }
    if (!std::isfinite(ld)) return false;
    if (logdet_S0_out) *logdet_S0_out = ld;

    Eigen::Map<Eigen::MatrixXd> iS0_map(iS0_out, nrand, nrand);
    iS0_map.setIdentity();
    llt.solveInPlace(iS0_map);
    return all_finite(iS0_out, static_cast<std::size_t>(nrand * nrand));
}

inline void kron_mv(int nrand, int q1, const double *M0, const double *x, double *y) noexcept {
    for (int r_blk = 0; r_blk < nrand; ++r_blk) {
        double *yr = y + sz(r_blk) * sz(q1);
        std::fill_n(yr, q1, 0.0);
        for (int c_blk = 0; c_blk < nrand; ++c_blk) {
            const double w = M0[r_blk + nrand * c_blk];
            const double *xc = x + sz(c_blk) * sz(q1);
            for (int k = 0; k < q1; ++k) yr[k] += w * xc[k];
        }
    }
}

inline void add_kron_to_matrix(int nrand, int q1, const double *M0, double *mat, std::size_t ld) noexcept {
    for (int c_blk = 0; c_blk < nrand; ++c_blk) {
        for (int r_blk = 0; r_blk < nrand; ++r_blk) {
            const double val = M0[r_blk + nrand * c_blk];
            const std::size_t r0 = sz(r_blk) * sz(q1);
            const std::size_t c0 = sz(c_blk) * sz(q1);
            for (int k = 0; k < q1; ++k) {
                mat[(r0 + sz(k)) + ld * (c0 + sz(k))] += val;
            }
        }
    }
}

// Compute G_bb (+ optional n * wl_diag), G_bz, and F_X (m x p) in O(p * (n + m + nnz)) for Q > 2000.
void build_x_blocks(
    const fhl::XZDesignView &xz,
    const fhl::RiskSetView &risk,
    const double *expeta,
    const double *clam0,
    const double *as_vec,
    const double *wl_diag,
    bool add_wl_to_diag,
    double *H_bb,
    double *H_bz,
    VsThreadWorkspace &ws
) {
    const int n = xz.n, p = xz.p, q = xz.Q, m = risk.m;
    std::fill_n(H_bb, sz(p) * sz(p), 0.0);
    std::fill_n(H_bz, sz(p) * sz(q), 0.0);
    if (p <= 0) return;

    for (int j = 0; j < p; ++j) {
        const double *xj = xz.X + sz(j) * sz(n);
        for (int r = 0; r < n; ++r) ws.col_buf[sz(r)] = expeta[r] * xj[r];
        double *fx_j = ws.F_X.data() + sz(j) * sz(m);
        fhl::risk_backward(risk, ws.col_buf.data(), fx_j, ws.risk_ws);
        for (int k = 0; k < m; ++k) ws.a_fj[sz(k)] = as_vec[k] * fx_j[k];
        fhl::risk_forward(risk, ws.a_fj.data(), ws.rf_j.data(), ws.risk_ws);
        for (int r = 0; r < n; ++r) ws.eff_j[sz(r)] = expeta[r] * (clam0[r] * xj[r] - ws.rf_j[sz(r)]);

        fhl::z_tmv(xz, ws.eff_j.data(), ws.tmp_q.data());
        for (int c = 0; c < q; ++c) H_bz[sz(j) + sz(p) * sz(c)] = ws.tmp_q[sz(c)];

        for (int i = 0; i <= j; ++i) {
            const double *xi = xz.X + sz(i) * sz(n);
            fhl::DoubleDouble s{};
            for (int r = 0; r < n; ++r) s.add(xi[r] * ws.eff_j[sz(r)]);
            const double val = s.to_double();
            H_bb[sz(i) + sz(p) * sz(j)] = val;
            H_bb[sz(j) + sz(p) * sz(i)] = val;
        }
        if (add_wl_to_diag) {
            H_bb[sz(j) + sz(p) * sz(j)] += static_cast<double>(n) * wl_diag[j];
        }
    }
}

// Exact O(p * (n + m + nnz)) X-border trace tr(P_bb G_bb,k) + 2 tr(P_bz G_zb,k) added to tr_out[0..K-1].
void add_x_border_trace_batch(
    const fhl::XZDesignView &xz,
    const fhl::RiskSetView &risk,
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
    VsThreadWorkspace &ws
) {
    const int n = xz.n, p = xz.p, q = xz.Q, m = risk.m;
    if (p <= 0 || K <= 0) return;

    // U = Z * P_bz^T (n x p)
    std::fill_n(ws.U_np.data(), sz(n) * sz(p), 0.0);
    for (int c = 0; c < q; ++c) {
        const int start = xz.col_ptr[c], end = xz.col_ptr[c + 1];
        const double *pbz_c = P_bz + sz(c) * sz(p);
        for (int t = start; t < end; ++t) {
            const int r = xz.row_idx[t];
            const double zv = xz.col_val[t];
            for (int i = 0; i < p; ++i) {
                ws.U_np[sz(i) * sz(n) + sz(r)] += zv * pbz_c[i];
            }
        }
    }

    Eigen::Map<const Eigen::MatrixXd> X_map(xz.X, n, p);
    Eigen::Map<const Eigen::MatrixXd> Pbb_map(P_bb, p, p);
    Eigen::Map<Eigen::MatrixXd> XPbb_map(ws.XPbb.data(), n, p);
    XPbb_map.noalias() = X_map * Pbb_map;

    for (int r = 0; r < n; ++r) {
        fhl::DoubleDouble qr{};
        for (int i = 0; i < p; ++i) {
            const std::size_t idx = sz(i) * sz(n) + sz(r);
            qr.add(xz.X[idx] * (ws.XPbb[idx] + 2.0 * ws.U_np[idx]));
        }
        ws.q_row[sz(r)] = qr.to_double();
    }

    for (int i = 0; i < p; ++i) {
        const double *ui = ws.U_np.data() + sz(i) * sz(n);
        for (int r = 0; r < n; ++r) ws.col_buf[sz(r)] = expeta[r] * ui[r];
        fhl::risk_backward(risk, ws.col_buf.data(), ws.F_U.data() + sz(i) * sz(m), ws.risk_ws);
    }

    Eigen::Map<const Eigen::MatrixXd> FX_map(ws.F_X.data(), m, p);
    Eigen::Map<const Eigen::MatrixXd> FU_map(ws.F_U.data(), m, p);
    Eigen::Map<Eigen::MatrixXd> PF1_map(ws.PF_1.data(), m, p);
    Eigen::Map<Eigen::MatrixXd> PF2_map(ws.PF_2.data(), m, p);
    PF1_map.noalias() = FX_map * Pbb_map;
    PF2_map.noalias() = PF1_map + 2.0 * FU_map;
    PF1_map.noalias() += FU_map;

    for (int l = 0; l < m; ++l) {
        fhl::DoubleDouble s{};
        for (int i = 0; i < p; ++i) {
            const std::size_t idx = sz(i) * sz(m) + sz(l);
            s.add(ws.F_X[idx] * ws.PF_2[idx]);
        }
        ws.f_pf2[sz(l)] = s.to_double();
    }

    for (int kk = 0; kk < K; ++kk) {
        const double *dwk = dw_list[kk];
        const double *dbk = db_list[kk];
        const double *dak = da_list[kk];
        fhl::DoubleDouble t1{}, t2{}, t3{};
        for (int r = 0; r < n; ++r) {
            t1.add((dwk[r] * clam0[r] + expeta[r] * dbk[r]) * ws.q_row[sz(r)]);
        }
        for (int l = 0; l < m; ++l) {
            t3.add(dak[l] * ws.f_pf2[sz(l)]);
        }
        for (int i = 0; i < p; ++i) {
            const double *xi = xz.X + sz(i) * sz(n);
            const double *ui = ws.U_np.data() + sz(i) * sz(n);
            const double *pf1_i = ws.PF_1.data() + sz(i) * sz(m);
            const double *fx_i = ws.F_X.data() + sz(i) * sz(m);

            for (int r = 0; r < n; ++r) ws.col_buf[sz(r)] = dwk[r] * xi[r];
            fhl::risk_backward(risk, ws.col_buf.data(), ws.tmp_m.data(), ws.risk_ws);
            for (int l = 0; l < m; ++l) t2.add(as_vec[l] * ws.tmp_m[sz(l)] * pf1_i[l]);

            for (int r = 0; r < n; ++r) ws.col_buf[sz(r)] = dwk[r] * ui[r];
            fhl::risk_backward(risk, ws.col_buf.data(), ws.tmp_m.data(), ws.risk_ws);
            for (int l = 0; l < m; ++l) t2.add(as_vec[l] * ws.tmp_m[sz(l)] * fx_i[l]);
        }
        fhl::DoubleDouble tot = t1;
        tot.add(-2.0 * t2.hi);
        tot.add(-2.0 * t2.lo);
        tot.sub(t3);
        tr_out[kk] += tot.to_double();
    }
}

// Compute eta, expeta, denom, cla0, as_vec, clam0, penalty weights, and score dft.
bool eval_likelihood_and_score(
    int n, int p, int m,
    const fhl::XZDesignView &xz,
    const fhl::RiskSetView &risk,
    const double *di, const double *del,
    int pen_type, double tun1, double tun2,
    const double *B_in, const double *v_in,
    const char *err_tag,
    VsThreadWorkspace &ws,
    char *err_buf, std::size_t err_cap
) {
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(xz.X, n, p);
        Eigen::Map<const Eigen::VectorXd> B_map(B_in, p);
        Eigen::Map<Eigen::VectorXd> eta_map(ws.eta.data(), n);
        eta_map.noalias() = X_map * B_map;
    } else {
        std::fill_n(ws.eta.data(), n, 0.0);
    }
    fhl::z_mv(xz, v_in, ws.zv.data());
    for (int r = 0; r < n; ++r) {
        ws.eta[sz(r)] += ws.zv[sz(r)];
        ws.expeta[sz(r)] = std::exp(ws.eta[sz(r)]);
        if (!std::isfinite(ws.expeta[sz(r)])) {
            return set_err_tag(err_buf, err_cap, "Singular matrix in ", err_tag);
        }
    }

    fhl::risk_backward(risk, ws.expeta.data(), ws.denom.data(), ws.risk_ws);
    for (int k = 0; k < m; ++k) {
        const double dk = ws.denom[sz(k)];
        if (!std::isfinite(dk) || dk <= 0.0) {
            return set_err_tag(err_buf, err_cap, "Singular matrix in ", err_tag);
        }
        ws.cla0[sz(k)] = di[k] / dk;
        ws.as_vec[sz(k)] = (ws.cla0[sz(k)] * ws.cla0[sz(k)]) / di[k];
    }
    fhl::risk_forward(risk, ws.cla0.data(), ws.clam0.data(), ws.risk_ws);

    if (!penalty_weights(pen_type, n, p, B_in, tun1, tun2,
                         ws.hft.data(), ws.wl_diag.data(), err_buf, err_cap)) {
        return false;
    }

    for (int r = 0; r < n; ++r) {
        ws.res_vec[sz(r)] = del[r] - ws.expeta[sz(r)] * ws.clam0[sz(r)];
    }
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(xz.X, n, p);
        Eigen::Map<const Eigen::VectorXd> res_map(ws.res_vec.data(), n);
        Eigen::Map<Eigen::VectorXd> dft_b(ws.dft.data(), p);
        dft_b.noalias() = X_map.transpose() * res_map;
        for (int j = 0; j < p; ++j) {
            ws.dft[sz(j)] -= static_cast<double>(n) * ws.wl_diag[sz(j)] * B_in[j];
        }
    }
    fhl::z_tmv(xz, ws.res_vec.data(), ws.dft.data() + p);
    return true;
}

// Evaluate risk-set derivative vectors (dexpeta, dBi, dAs) for a given dv = H22 * c_vh.
void eval_disp_deriv_vecs(
    int n, int m,
    const fhl::XZDesignView &xz,
    const fhl::RiskSetView &risk,
    const double *di,
    const double *dv,
    double *dexpeta_out,
    double *dBi_out,
    double *dAs_out,
    VsThreadWorkspace &ws
) {
    fhl::z_mv(xz, dv, ws.z_dv.data());
    for (int r = 0; r < n; ++r) dexpeta_out[r] = ws.expeta[sz(r)] * ws.z_dv[sz(r)];
    fhl::risk_backward(risk, dexpeta_out, ws.mt_dexp.data(), ws.risk_ws);
    for (int k = 0; k < m; ++k) {
        const double dk = ws.denom[sz(k)];
        const double dcla = -(di[k] / (dk * dk)) * ws.mt_dexp[sz(k)];
        ws.dcla0[sz(k)] = dcla;
        dAs_out[k] = 2.0 * ws.cla0[sz(k)] * dcla / di[k];
    }
    fhl::risk_forward(risk, ws.dcla0.data(), dBi_out, ws.risk_ws);
}

bool lognorm1_core(
    int n, int p, int q, int nrand,
    const int *qs, const int *rand_idx,
    const fhl::XZDesignView &xz, const fhl::RiskSetView &risk,
    const double *di, const double *del,
    int pen_type, double tun1, double tun2,
    bool varfixed,
    const double *B_in, const double *v_in, const double *alphas_in,
    double *B_out, double *v_out, double *alphas_out,
    VsThreadWorkspace &ws,
    char *err_buf, std::size_t err_cap
) {
    const int m = risk.m;
    const int r_tot = p + q;
    for (int j = 0; j < q; ++j) {
        const double a = alphas_in[rand_idx[j]];
        ws.alpha_rep[sz(j)] = a;
        ws.u_diag[sz(j)] = 1.0 / a;
    }

    const char *err_tag = varfixed ? "lognorm1 (H)" : "lognorm1";
    if (!eval_likelihood_and_score(n, p, m, xz, risk, di, del,
                                   pen_type, tun1, tun2, B_in, v_in,
                                   err_tag, ws, err_buf, err_cap)) {
        return false;
    }
    for (int j = 0; j < q; ++j) {
        ws.dft[sz(p + j)] -= v_in[j] * ws.u_diag[sz(j)];
    }

    const bool large_q = (q > kLargeQThreshold);

    if (varfixed) {
        if (!large_q) {
            fhl::gram0(xz, true, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                       ws.G_mat.data(), ws.gram_ws);
            for (int j = 0; j < p; ++j) {
                ws.G_mat[sz(j) + sz(r_tot) * sz(j)] += static_cast<double>(n) * ws.wl_diag[sz(j)];
            }
            for (int j = 0; j < q; ++j) {
                ws.G_mat[sz(p + j) + sz(r_tot) * sz(p + j)] += ws.u_diag[sz(j)];
            }
            if (!ws.solver.schur_solve_step(ws.G_mat.data(), p, q, nullptr,
                                            ws.dft.data(), ws.step.data())) {
                return set_err(err_buf, err_cap, "Singular matrix in lognorm1 (H)");
            }
        } else {
            build_x_blocks(xz, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                           ws.wl_diag.data(), true, ws.H_bb.data(), ws.H_bz.data(), ws);
            for (int c = 0; c < q; ++c) {
                double s = ws.u_diag[sz(c)];
                for (int t = xz.col_ptr[c]; t < xz.col_ptr[c + 1]; ++t) {
                    const int r = xz.row_idx[t];
                    const double zv = xz.col_val[t];
                    s += zv * zv * ws.expeta[sz(r)] * ws.clam0[sz(r)];
                }
                ws.D_zz[sz(c)] = (s > 1e-12) ? (1.0 / s) : 1.0;
            }
            auto hzz_mv = [&](const double *x, double *y) {
                fhl::z_mv(xz, x, ws.tmp_n.data());
                for (int r = 0; r < n; ++r) ws.col_buf[sz(r)] = ws.expeta[sz(r)] * ws.tmp_n[sz(r)];
                fhl::risk_backward(risk, ws.col_buf.data(), ws.tmp_m.data(), ws.risk_ws);
                for (int k = 0; k < m; ++k) ws.tmp_m[sz(k)] *= ws.as_vec[sz(k)];
                fhl::risk_forward(risk, ws.tmp_m.data(), ws.rf_j.data(), ws.risk_ws);
                for (int r = 0; r < n; ++r) {
                    ws.eff_j[sz(r)] = ws.expeta[sz(r)] * (ws.clam0[sz(r)] * ws.tmp_n[sz(r)] - ws.rf_j[sz(r)]);
                }
                fhl::z_tmv(xz, ws.eff_j.data(), y);
                for (int c = 0; c < q; ++c) y[c] += ws.u_diag[sz(c)] * x[c];
            };
            auto hzz_precond = [&](const double *r_in, double *z_out) {
                for (int c = 0; c < q; ++c) z_out[c] = ws.D_zz[sz(c)] * r_in[c];
            };
            fhl::PcgConfig cfg;
            cfg.max_iter = 1000;
            if (!ws.solver.solve_schur_pcg(p, q, ws.H_bb.data(), ws.H_bz.data(),
                                           ws.dft.data(), ws.dft.data() + p,
                                           hzz_mv, hzz_precond,
                                           ws.step.data(), ws.step.data() + p,
                                           nullptr, nullptr, cfg, 1)) {
                return set_err(err_buf, err_cap, "Singular matrix in lognorm1 (H)");
            }
        }
        for (int j = 0; j < p; ++j) B_out[j] = B_in[j] + ws.step[sz(j)];
        for (int j = 0; j < q; ++j) v_out[j] = v_in[j] + ws.step[sz(p + j)];
        for (int i = 0; i < nrand; ++i) alphas_out[i] = alphas_in[i];
        return true;
    }

    const double *H222_ptr = nullptr;
    std::size_t ld_h222 = 0;

    if (!large_q) {
        fhl::gram0(xz, true, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                   ws.G_mat.data(), ws.gram_ws);
        for (int j = 0; j < p; ++j) {
            ws.G_mat[sz(j) + sz(r_tot) * sz(j)] += static_cast<double>(n) * ws.wl_diag[sz(j)];
        }
        for (int j = 0; j < q; ++j) {
            ws.G_mat[sz(p + j) + sz(r_tot) * sz(p + j)] += ws.u_diag[sz(j)];
        }
        if (!ws.solver.lognormal_inverse(ws.G_mat.data(), p, q, nullptr,
                                         ws.Hinv.data(), ws.H22.data())) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm1");
        }
        Eigen::Map<const Eigen::MatrixXd> Hinv_map(ws.Hinv.data(), r_tot, r_tot);
        Eigen::Map<const Eigen::VectorXd> dft_map(ws.dft.data(), r_tot);
        Eigen::Map<Eigen::VectorXd> step_map(ws.step.data(), r_tot);
        step_map.noalias() = Hinv_map * dft_map;

        H222_ptr = ws.Hinv.data() + p + sz(r_tot) * sz(p);
        ld_h222 = sz(r_tot);
    } else {
        build_x_blocks(xz, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                       ws.wl_diag.data(), true, ws.H_bb.data(), ws.H_bz.data(), ws);
        Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(q);
        fhl::gram0(xz, false, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                   H_buf.data(), ws.gram_ws);
        for (int j = 0; j < q; ++j) H_buf(j, j) += ws.u_diag[sz(j)];

        if (!ws.solver.eval_exact_schur_inplace(p, q, H_buf, ws.H_bb.data(), ws.H_bz.data(),
                                                ws.dft.data(), ws.dft.data() + p,
                                                ws.step.data(), ws.step.data() + p,
                                                ws.S_inv.data(), nullptr)) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm1");
        }
        Eigen::Map<const Eigen::MatrixXd> Hbb_map(ws.H_bb.data(), p, p);
        Eigen::LLT<Eigen::MatrixXd> llt_hbb(Hbb_map);
        if (llt_hbb.info() != Eigen::Success) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm1");
        }
        Eigen::Map<const Eigen::MatrixXd> Hbz_map(ws.H_bz.data(), p, q);
        Eigen::Map<Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, q);
        Pbz_map.noalias() = -(Hbz_map * H_buf);
        llt_hbb.solveInPlace(Pbz_map);

        H222_ptr = H_buf.data();
        ld_h222 = sz(q);
    }

    for (int j = 0; j < p; ++j) B_out[j] = B_in[j] + ws.step[sz(j)];
    for (int j = 0; j < q; ++j) v_out[j] = v_in[j] + ws.step[sz(p + j)];

    for (int j = 0; j < q; ++j) ws.iB_diag[sz(j)] = ws.u_diag[sz(j)] * ws.u_diag[sz(j)];

    if (!large_q) {
        Eigen::Map<const Eigen::MatrixXd> H22_map(ws.H22.data(), q, q);
        for (int i = 0; i < nrand; ++i) {
            for (int j = 0; j < q; ++j) {
                ws.c_vh[sz(j)] = (rand_idx[j] == i) ? (ws.iB_diag[sz(j)] * v_out[j]) : 0.0;
            }
            Eigen::Map<const Eigen::VectorXd> cvh_map(ws.c_vh.data(), q);
            Eigen::Map<Eigen::VectorXd> dv_map(ws.dv.data(), q);
            dv_map.noalias() = H22_map * cvh_map;
            eval_disp_deriv_vecs(n, m, xz, risk, di, ws.dv.data(),
                                 ws.dexpeta_buf.data() + sz(i) * sz(n),
                                 ws.dBi_buf.data() + sz(i) * sz(n),
                                 ws.dAs_buf.data() + sz(i) * sz(m), ws);
        }
        fhl::gram1_trace_batch(xz, true, risk, ws.Hinv.data(),
                               ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                               nrand, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                               ws.tr_out.data(), ws.gram_ws);
    } else {
        Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(q);
        Eigen::Map<const Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, q);
        Eigen::Map<const Eigen::MatrixXd> Sinv_map(ws.S_inv.data(), p, p);
        Eigen::LLT<Eigen::MatrixXd> llt_sinv(Sinv_map);
        if (llt_sinv.info() != Eigen::Success) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm1");
        }
        for (int i = 0; i < nrand; ++i) {
            for (int j = 0; j < q; ++j) {
                ws.c_vh[sz(j)] = (rand_idx[j] == i) ? (ws.iB_diag[sz(j)] * v_out[j]) : 0.0;
            }
            Eigen::Map<const Eigen::VectorXd> cvh_map(ws.c_vh.data(), q);
            Eigen::Map<Eigen::VectorXd> dv_map(ws.dv.data(), q);
            dv_map.noalias() = H_buf * cvh_map;
            if (p > 0) {
                Eigen::Map<Eigen::VectorXd> yp_map(ws.tmp_p1.data(), p);
                yp_map.noalias() = Pbz_map * cvh_map;
                llt_sinv.solveInPlace(yp_map);
                dv_map.noalias() -= Pbz_map.transpose() * yp_map;
            }
            eval_disp_deriv_vecs(n, m, xz, risk, di, ws.dv.data(),
                                 ws.dexpeta_buf.data() + sz(i) * sz(n),
                                 ws.dBi_buf.data() + sz(i) * sz(n),
                                 ws.dAs_buf.data() + sz(i) * sz(m), ws);
        }
        fhl::gram1_trace_batch(xz, false, risk, H_buf.data(),
                               ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                               nrand, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                               ws.tr_out.data(), ws.gram_ws);
        add_x_border_trace_batch(xz, risk, ws.S_inv.data(), ws.P_bz.data(),
                                 ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                 nrand, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                                 ws.tr_out.data(), ws);
    }

    for (int i = 0; i < nrand; ++i) {
        double tr_u = 0.0;
        double ss_vi = 0.0;
        for (int j = 0; j < q; ++j) {
            if (rand_idx[j] == i) {
                tr_u += H222_ptr[sz(j) + ld_h222 * sz(j)] * ws.iB_diag[sz(j)];
                ss_vi += v_out[j] * v_out[j];
            }
        }
        const double tr_Hinv_Hd = ws.tr_out[sz(i)] - tr_u;
        const double sgamma = -alphas_in[i] * tr_Hinv_Hd;
        const double denom_a = static_cast<double>(qs[i]) - sgamma;
        if (!std::isfinite(denom_a) || denom_a <= 0.0) {
            if (alphas_in[i] <= 1e-8 || ss_vi <= 1e-10) {
                alphas_out[i] = 1e-10;
                continue;
            }
            return set_err(err_buf, err_cap,
                           "Non-positive REML degrees-of-freedom denominator (q - sgamma <= 0) in lognorm1");
        }
        double alpha_upd = ss_vi / denom_a;
        if (!std::isfinite(alpha_upd) || alpha_upd < 0.0) {
            if (alphas_in[i] <= 1e-8 || ss_vi <= 1e-10) {
                alphas_out[i] = 1e-10;
                continue;
            }
            return set_err(err_buf, err_cap,
                           "Non-positive or non-finite dispersion alpha update in lognorm1");
        }
        if (alpha_upd <= 1e-10 || (alphas_in[i] <= 1e-10 && ss_vi <= 1e-10)) {
            alpha_upd = 1e-10;
        }
        alphas_out[i] = alpha_upd;
    }
    return true;
}

bool lognorm2_core(
    int n, int p, int q, int nrand, int n_alpha,
    const int *qs,
    const fhl::XZDesignView &xz, const fhl::RiskSetView &risk,
    const double *di, const double *del,
    int pen_type, double tun1, double tun2,
    const double *B_in, const double *v_in, const double *alphas_in,
    double *B_out, double *v_out, double *alphas_out,
    VsThreadWorkspace &ws,
    char *err_buf, std::size_t err_cap
) {
    const int m = risk.m;
    const int r_tot = p + q;
    const int q1 = qs[0];
    for (int i = 1; i < nrand; ++i) {
        if (qs[i] != q1) {
            return set_err(err_buf, err_cap, "lognorm2 requires equal block sizes across random effects");
        }
    }
    const int nr2 = nrand * nrand;
    if (!kron_s0_inv_logdet(nrand, n_alpha, alphas_in, ws.iS0.data(), nullptr)) {
        return set_err(err_buf, err_cap, "S0 not positive definite in lognorm2");
    }

    if (!eval_likelihood_and_score(n, p, m, xz, risk, di, del,
                                   pen_type, tun1, tun2, B_in, v_in,
                                   "lognorm2", ws, err_buf, err_cap)) {
        return false;
    }
    kron_mv(nrand, q1, ws.iS0.data(), v_in, ws.iSig_v.data());
    for (int j = 0; j < q; ++j) ws.dft[sz(p + j)] -= ws.iSig_v[sz(j)];

    const bool large_q = (q > kLargeQThreshold);
    const double *H222 = nullptr;
    std::size_t ld_h222 = 0;

    if (!large_q) {
        fhl::gram0(xz, true, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                   ws.G_mat.data(), ws.gram_ws);
        for (int j = 0; j < p; ++j) {
            ws.G_mat[sz(j) + sz(r_tot) * sz(j)] += static_cast<double>(n) * ws.wl_diag[sz(j)];
        }
        add_kron_to_matrix(nrand, q1, ws.iS0.data(),
                           ws.G_mat.data() + p + sz(r_tot) * sz(p), sz(r_tot));
        if (!ws.solver.lognormal_inverse(ws.G_mat.data(), p, q, nullptr,
                                         ws.Hinv.data(), ws.H22.data())) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm2");
        }
        Eigen::Map<const Eigen::MatrixXd> Hinv_map(ws.Hinv.data(), r_tot, r_tot);
        Eigen::Map<const Eigen::VectorXd> dft_map(ws.dft.data(), r_tot);
        Eigen::Map<Eigen::VectorXd> step_map(ws.step.data(), r_tot);
        step_map.noalias() = Hinv_map * dft_map;

        H222 = ws.Hinv.data() + p + sz(r_tot) * sz(p);
        ld_h222 = sz(r_tot);
    } else {
        build_x_blocks(xz, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                       ws.wl_diag.data(), true, ws.H_bb.data(), ws.H_bz.data(), ws);
        Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(q);
        fhl::gram0(xz, false, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                   H_buf.data(), ws.gram_ws);
        add_kron_to_matrix(nrand, q1, ws.iS0.data(), H_buf.data(), sz(q));
        if (!ws.solver.eval_exact_schur_inplace(p, q, H_buf, ws.H_bb.data(), ws.H_bz.data(),
                                                ws.dft.data(), ws.dft.data() + p,
                                                ws.step.data(), ws.step.data() + p,
                                                ws.S_inv.data(), nullptr)) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm2");
        }
        Eigen::Map<const Eigen::MatrixXd> Hbb_map(ws.H_bb.data(), p, p);
        Eigen::LLT<Eigen::MatrixXd> llt_hbb(Hbb_map);
        if (llt_hbb.info() != Eigen::Success) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm2");
        }
        Eigen::Map<const Eigen::MatrixXd> Hbz_map(ws.H_bz.data(), p, q);
        Eigen::Map<Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, q);
        Pbz_map.noalias() = -(Hbz_map * H_buf);
        llt_hbb.solveInPlace(Pbz_map);

        H222 = H_buf.data();
        ld_h222 = sz(q);
    }

    for (int j = 0; j < p; ++j) B_out[j] = B_in[j] + ws.step[sz(j)];
    for (int j = 0; j < q; ++j) v_out[j] = v_in[j] + ws.step[sz(p + j)];

    Eigen::Map<const Eigen::MatrixXd> iS0_map(ws.iS0.data(), nrand, nrand);
    for (int i = 0; i < n_alpha; ++i) {
        std::fill_n(ws.dS0.data(), nr2, 0.0);
        if (i < nrand) {
            ws.dS0[i + nrand * i] = 1.0;
        } else {
            for (int c = 0; c < nrand; ++c) {
                for (int r = 0; r < nrand; ++r) {
                    if (r != c) ws.dS0[r + nrand * c] = 1.0;
                }
            }
        }
        Eigen::Map<const Eigen::MatrixXd> dS0_map(ws.dS0.data(), nrand, nrand);
        Eigen::Map<Eigen::MatrixXd> A0_map(ws.A0_all.data() + sz(i) * sz(nr2), nrand, nrand);
        Eigen::Map<Eigen::MatrixXd> iB0_map(ws.iB0_all.data() + sz(i) * sz(nr2), nrand, nrand);
        A0_map.noalias() = iS0_map * dS0_map;
        iB0_map.noalias() = A0_map * iS0_map;
    }

    // Fiber-level contraction for tr(B_j B_i) where B_i = H222 * (iB0[i] %x% I_{q1})
    const int na2 = (n_alpha * (n_alpha + 1)) / 2;
    std::fill_n(ws.tr_BB_tri.data(), na2, 0.0);
    double *hk = ws.hk.data();
    for (int l = 0; l < q1; ++l) {
        for (int b = 0; b < nrand; ++b) {
            ws.hcols[sz(b)] = H222 + ld_h222 * (sz(b) * sz(q1) + sz(l));
        }
        for (int k = 0; k < q1; ++k) {
            for (int b = 0; b < nrand; ++b) {
                const double *cb = ws.hcols[sz(b)] + k;
                for (int a = 0; a < nrand; ++a) hk[a + nrand * b] = cb[sz(a) * sz(q1)];
            }
            for (int m_idx = 0; m_idx < n_alpha; ++m_idx) {
                const double *iB0m = ws.iB0_all.data() + sz(m_idx) * sz(nr2);
                double *B1m = ws.B1_all.data() + sz(m_idx) * sz(nr2);
                double *B2m = ws.B2_all.data() + sz(m_idx) * sz(nr2);
                for (int c = 0; c < nrand; ++c) {
                    for (int a = 0; a < nrand; ++a) {
                        double s1 = 0.0, s2 = 0.0;
                        for (int b = 0; b < nrand; ++b) {
                            s1 += hk[a + nrand * b] * iB0m[b + nrand * c];
                            s2 += hk[b + nrand * c] * iB0m[b + nrand * a];
                        }
                        B1m[a + nrand * c] = s1;
                        B2m[c + nrand * a] = s2;
                    }
                }
            }
            int pair_idx = 0;
            for (int i = 0; i < n_alpha; ++i) {
                const double *B2i = ws.B2_all.data() + sz(i) * sz(nr2);
                for (int j = 0; j <= i; ++j) {
                    const double *B1j = ws.B1_all.data() + sz(j) * sz(nr2);
                    double dot_val = 0.0;
                    for (int c = 0; c < nrand; ++c) {
                        for (int a = 0; a < nrand; ++a) {
                            dot_val += B1j[a + nrand * c] * B2i[c + nrand * a];
                        }
                    }
                    ws.tr_BB_tri[sz(pair_idx++)] += dot_val;
                }
            }
        }
    }

    if (!large_q) {
        Eigen::Map<const Eigen::MatrixXd> H22_map(ws.H22.data(), q, q);
        for (int i = 0; i < n_alpha; ++i) {
            const double *iB0i = ws.iB0_all.data() + sz(i) * sz(nr2);
            kron_mv(nrand, q1, iB0i, v_out, ws.c_vh.data());
            Eigen::Map<const Eigen::VectorXd> cvh_map(ws.c_vh.data(), q);
            Eigen::Map<Eigen::VectorXd> dv_map(ws.dv.data(), q);
            dv_map.noalias() = H22_map * cvh_map;
            eval_disp_deriv_vecs(n, m, xz, risk, di, ws.dv.data(),
                                 ws.dexpeta_buf.data() + sz(i) * sz(n),
                                 ws.dBi_buf.data() + sz(i) * sz(n),
                                 ws.dAs_buf.data() + sz(i) * sz(m), ws);
        }
        fhl::gram1_trace_batch(xz, true, risk, ws.Hinv.data(),
                               ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                               n_alpha, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                               ws.tr_out.data(), ws.gram_ws);
    } else {
        Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(q);
        Eigen::Map<const Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, q);
        Eigen::Map<const Eigen::MatrixXd> Sinv_map(ws.S_inv.data(), p, p);
        Eigen::LLT<Eigen::MatrixXd> llt_sinv(Sinv_map);
        if (llt_sinv.info() != Eigen::Success) {
            return set_err(err_buf, err_cap, "Singular matrix H in lognorm2");
        }
        for (int i = 0; i < n_alpha; ++i) {
            const double *iB0i = ws.iB0_all.data() + sz(i) * sz(nr2);
            kron_mv(nrand, q1, iB0i, v_out, ws.c_vh.data());
            Eigen::Map<const Eigen::VectorXd> cvh_map(ws.c_vh.data(), q);
            Eigen::Map<Eigen::VectorXd> dv_map(ws.dv.data(), q);
            dv_map.noalias() = H_buf * cvh_map;
            if (p > 0) {
                Eigen::Map<Eigen::VectorXd> yp_map(ws.tmp_p1.data(), p);
                yp_map.noalias() = Pbz_map * cvh_map;
                llt_sinv.solveInPlace(yp_map);
                dv_map.noalias() -= Pbz_map.transpose() * yp_map;
            }
            eval_disp_deriv_vecs(n, m, xz, risk, di, ws.dv.data(),
                                 ws.dexpeta_buf.data() + sz(i) * sz(n),
                                 ws.dBi_buf.data() + sz(i) * sz(n),
                                 ws.dAs_buf.data() + sz(i) * sz(m), ws);
        }
        fhl::gram1_trace_batch(xz, false, risk, H_buf.data(),
                               ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                               n_alpha, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                               ws.tr_out.data(), ws.gram_ws);
        add_x_border_trace_batch(xz, risk, ws.S_inv.data(), ws.P_bz.data(),
                                 ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                 n_alpha, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                                 ws.tr_out.data(), ws);
    }

    for (int i = 0; i < n_alpha; ++i) {
        const double *A0i = ws.A0_all.data() + sz(i) * sz(nr2);
        const double *iB0i = ws.iB0_all.data() + sz(i) * sz(nr2);
        kron_mv(nrand, q1, iB0i, v_out, ws.c_vh.data());

        double tr_A0i = 0.0;
        for (int r = 0; r < nrand; ++r) tr_A0i += A0i[r + nrand * r];
        const double tr1 = static_cast<double>(q1) * tr_A0i;
        double tr2 = 0.0;
        for (int j = 0; j < q; ++j) tr2 += v_out[j] * ws.c_vh[sz(j)];

        double tr_u = 0.0;
        for (int c_blk = 0; c_blk < nrand; ++c_blk) {
            for (int r_blk = 0; r_blk < nrand; ++r_blk) {
                const double val = iB0i[r_blk + nrand * c_blk];
                const std::size_t r0 = sz(r_blk) * sz(q1);
                const std::size_t c0 = sz(c_blk) * sz(q1);
                double block_tr = 0.0;
                for (int k = 0; k < q1; ++k) {
                    block_tr += H222[(r0 + sz(k)) + ld_h222 * (c0 + sz(k))];
                }
                tr_u += val * block_tr;
            }
        }
        const double tr3 = ws.tr_out[sz(i)] - tr_u;
        ws.dk[sz(i)] = -0.5 * tr1 + 0.5 * tr2 - 0.5 * tr3;

        const int row_base = (i * (i + 1)) / 2;
        Eigen::Map<const Eigen::MatrixXd> A0i_map(A0i, nrand, nrand);
        Eigen::Map<Eigen::MatrixXd> M0_map(ws.M0.data(), nrand, nrand);
        for (int j = 0; j <= i; ++j) {
            const double *A0j = ws.A0_all.data() + sz(j) * sz(nr2);
            const double *iB0j = ws.iB0_all.data() + sz(j) * sz(nr2);
            Eigen::Map<const Eigen::MatrixXd> iB0j_map(iB0j, nrand, nrand);
            M0_map.noalias() = A0i_map * iB0j_map;

            double tr_AiAj = 0.0;
            for (int b = 0; b < nrand; ++b) {
                for (int a = 0; a < nrand; ++a) tr_AiAj += A0i[a + nrand * b] * A0j[b + nrand * a];
            }
            tr_AiAj *= static_cast<double>(q1);

            double tr_H222_ij = 0.0, v_quad = 0.0;
            for (int k = 0; k < q1; ++k) {
                double hk_m = 0.0, vk_m = 0.0;
                for (int b = 0; b < nrand; ++b) {
                    const double vb = v_out[sz(b) * sz(q1) + sz(k)];
                    const double *hcol_b = H222 + ld_h222 * (sz(b) * sz(q1) + sz(k)) + sz(k);
                    for (int a = 0; a < nrand; ++a) {
                        const double va = v_out[sz(a) * sz(q1) + sz(k)];
                        hk_m += hcol_b[sz(a) * sz(q1)] * ws.M0[b + nrand * a];
                        const double m_sym = (j == i)
                            ? ws.M0[a + nrand * b]
                            : 0.5 * (ws.M0[a + nrand * b] + ws.M0[b + nrand * a]);
                        vk_m += va * m_sym * vb;
                    }
                }
                tr_H222_ij += hk_m;
                v_quad += vk_m;
            }
            const double val_ij = -0.5 * tr_AiAj + v_quad - 0.5 * ws.tr_BB_tri[sz(row_base + j)] + tr_H222_ij;
            ws.ddk[sz(i) + sz(n_alpha) * sz(j)] = val_ij;
            ws.ddk[sz(j) + sz(n_alpha) * sz(i)] = val_ij;
        }
    }

    if (!all_finite(ws.ddk.data(), sz(n_alpha) * sz(n_alpha)) ||
        !ws.solver.solve_gesv_inv(ws.ddk.data(), ws.ddk_inv.data(), n_alpha)) {
        return set_err(err_buf, err_cap, "Singular matrix in lognorm2 (ddk)");
    }
    Eigen::Map<const Eigen::MatrixXd> ddk_inv_map(ws.ddk_inv.data(), n_alpha, n_alpha);
    Eigen::Map<const Eigen::VectorXd> dk_map(ws.dk.data(), n_alpha);
    Eigen::Map<Eigen::VectorXd> step_a_map(ws.step_a.data(), n_alpha);
    step_a_map.noalias() = ddk_inv_map * dk_map;
    if (!all_finite(ws.step_a.data(), sz(n_alpha))) {
        return set_err(err_buf, err_cap, "Non-finite dispersion step in lognorm2");
    }

    bool spd_ok = false;
    double damp = 1.0;
    for (int ls = 0; ls <= 24; ++ls) {
        double step_max = 0.0, step_sum = 0.0;
        for (int i = 0; i < n_alpha; ++i) {
            const double ds = damp * ws.step_a[sz(i)];
            const double ads = std::abs(ds);
            if (ads > step_max) step_max = ads;
            step_sum += ads;
            alphas_out[i] = alphas_in[i] + ds;
        }
        if (step_max < 5.0 && step_sum < 5.0 &&
            kron_s0_inv_logdet(nrand, n_alpha, alphas_out, ws.iS0_check.data(), nullptr)) {
            spd_ok = true;
            break;
        }
        damp *= 0.5;
    }
    if (!spd_ok) {
        return set_err(err_buf, err_cap, "S0 not positive definite in lognorm2");
    }
    return true;
}

bool lognorm_post_core(
    int n, int p, int q, int nrand, int n_alpha,
    const int *qs, const int *rand_idx,
    const fhl::XZDesignView &xz, const fhl::RiskSetView &risk,
    const double *di, const double *del,
    int pen_type, double tun1, double tun2,
    const double *beta, const double *v, const double *alphas,
    double err, bool corr,
    double &bic_out, double *se_out, int &valid_out,
    VsThreadWorkspace &ws,
    char *err_buf, std::size_t err_cap
) {
    valid_out = 0;
    if (!std::isfinite(err) || err >= kDivTol ||
        !all_finite(beta, sz(p)) || !all_finite(v, sz(q))) {
        bic_out = 100000.0;
        std::fill_n(se_out, p, 0.0);
        return true;
    }

    const int m = risk.m;
    const int r_tot = p + q;
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(xz.X, n, p);
        Eigen::Map<const Eigen::VectorXd> beta_map(beta, p);
        Eigen::Map<Eigen::VectorXd> eta_map(ws.eta.data(), n);
        eta_map.noalias() = X_map * beta_map;
    } else {
        std::fill_n(ws.eta.data(), n, 0.0);
    }
    fhl::z_mv(xz, v, ws.zv.data());
    for (int r = 0; r < n; ++r) {
        ws.eta[sz(r)] += ws.zv[sz(r)];
        ws.expeta[sz(r)] = std::exp(ws.eta[sz(r)]);
    }
    if (!all_finite(ws.expeta.data(), sz(n))) {
        bic_out = 100000.0;
        std::fill_n(se_out, p, 0.0);
        return true;
    }

    fhl::risk_backward(risk, ws.expeta.data(), ws.denom.data(), ws.risk_ws);
    for (int k = 0; k < m; ++k) {
        const double tk = ws.denom[sz(k)];
        if (!std::isfinite(tk) || tk <= 0.0) {
            bic_out = 100000.0;
            std::fill_n(se_out, p, 0.0);
            return true;
        }
        ws.cla0[sz(k)] = di[k] / tk;
        ws.as_vec[sz(k)] = (ws.cla0[sz(k)] * ws.cla0[sz(k)]) / di[k];
    }
    fhl::risk_forward(risk, ws.cla0.data(), ws.clam0.data(), ws.risk_ws);
    if (!penalty_weights(pen_type, n, p, beta, tun1, tun2,
                         ws.hft.data(), ws.wl_diag.data(), err_buf, err_cap)) {
        return false;
    }

    const bool large_q = (q > kLargeQThreshold);
    double *H22_ptr = nullptr;
    if (!large_q) {
        fhl::gram0(xz, true, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                   ws.G_mat.data(), ws.gram_ws);
        for (int c = 0; c < p; ++c) {
            std::copy_n(ws.G_mat.data() + sz(r_tot) * sz(c), p, ws.mat11.data() + sz(p) * sz(c));
        }
        for (int c = 0; c < q; ++c) {
            std::copy_n(ws.G_mat.data() + sz(r_tot) * sz(p + c), p, ws.mat12.data() + sz(p) * sz(c));
            std::copy_n(ws.G_mat.data() + p + sz(r_tot) * sz(p + c), q, ws.H22.data() + sz(q) * sz(c));
        }
        H22_ptr = ws.H22.data();
    } else {
        build_x_blocks(xz, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                       ws.wl_diag.data(), false, ws.mat11.data(), ws.mat12.data(), ws);
        Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(q);
        fhl::gram0(xz, false, risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                   H_buf.data(), ws.gram_ws);
        H22_ptr = H_buf.data();
    }

    double logdet_Sig = 0.0;
    double v_iSig_v = 0.0;
    if (!corr) {
        for (int j = 0; j < q; ++j) {
            const double aj = alphas[rand_idx[j]];
            const double ujj = 1.0 / aj;
            H22_ptr[sz(j) + sz(q) * sz(j)] += ujj;
            logdet_Sig += std::log(aj);
            v_iSig_v += v[j] * v[j] * ujj;
        }
    } else {
        const int q1 = qs[0];
        for (int i = 1; i < nrand; ++i) {
            if (qs[i] != q1 || q1 * nrand != q) {
                return set_err(err_buf, err_cap, "lognorm2 requires equal block sizes across random effects");
            }
        }
        double logdet_S0 = 0.0;
        if (!kron_s0_inv_logdet(nrand, n_alpha, alphas, ws.iS0.data(), &logdet_S0)) {
            bic_out = 100000.0;
            std::fill_n(se_out, p, 0.0);
            return true;
        }
        logdet_Sig = static_cast<double>(q1) * logdet_S0;
        add_kron_to_matrix(nrand, q1, ws.iS0.data(), H22_ptr, sz(q));
        kron_mv(nrand, q1, ws.iS0.data(), v, ws.iSig_v.data());
        for (int j = 0; j < q; ++j) v_iSig_v += v[j] * ws.iSig_v[sz(j)];
    }

    if (!all_finite(H22_ptr, sz(q) * sz(q))) {
        bic_out = 100000.0;
        std::fill_n(se_out, p, 0.0);
        return true;
    }
    bool chol_ok = true;
    for (int j = 0; j < q; ++j) {
        if (H22_ptr[sz(j) + sz(q) * sz(j)] <= 0.0) { chol_ok = false; break; }
    }
    Eigen::Map<Eigen::MatrixXd> H22_mat(H22_ptr, q, q);
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_h22(H22_mat);
    if (!chol_ok || llt_h22.info() != Eigen::Success) {
        bic_out = 100000.0;
        std::fill_n(se_out, p, 0.0);
        return true;
    }
    double logdet_H22 = 0.0;
    for (int j = 0; j < q; ++j) {
        const double d = H22_mat(j, j);
        if (!std::isfinite(d) || d <= 0.0) { chol_ok = false; break; }
        logdet_H22 += 2.0 * std::log(d);
    }
    if (!chol_ok || !std::isfinite(logdet_H22)) {
        bic_out = 100000.0;
        std::fill_n(se_out, p, 0.0);
        return true;
    }

    Eigen::Map<const Eigen::MatrixXd> mat11_map(ws.mat11.data(), p, p);
    Eigen::Map<const Eigen::MatrixXd> mat12_map(ws.mat12.data(), p, q);
    Eigen::Map<Eigen::MatrixXd> S_map(ws.S_qp.data(), q, p);
    S_map.noalias() = mat12_map.transpose();
    llt_h22.solveInPlace(S_map);
    if (!all_finite(ws.S_qp.data(), sz(q) * sz(p))) {
        return set_err(err_buf, err_cap, "dpotrs failed in fhl_c_lognorm_post");
    }

    Eigen::Map<Eigen::MatrixXd> mmat_map(ws.mmat.data(), p, p);
    mmat_map.noalias() = mat11_map - mat12_map * S_map;
    std::copy_n(ws.mmat.data(), sz(p) * sz(p), ws.pos_mmat_WL.data());
    for (int j = 0; j < p; ++j) {
        ws.pos_mmat_WL[sz(j) + sz(p) * sz(j)] += static_cast<double>(n) * ws.wl_diag[sz(j)];
    }

    if (!ws.solver.solve_inv(ws.pos_mmat_WL.data(), ws.neg_minv.data(), p)) {
        return set_err(err_buf, err_cap, "Singular matrix (mmat + n*WL) in fhl_c_lognorm_post");
    }

    Eigen::Map<const Eigen::MatrixXd> neg_minv_map(ws.neg_minv.data(), p, p);
    Eigen::Map<Eigen::MatrixXd> tmp_pp_map(ws.tmp_pp.data(), p, p);
    Eigen::Map<Eigen::MatrixXd> iHs_map(ws.iHs.data(), p, p);
    tmp_pp_map.noalias() = neg_minv_map * mmat_map;
    iHs_map.noalias() = tmp_pp_map * neg_minv_map;

    bool se_finite = true;
    for (int j = 0; j < p; ++j) {
        const double v_ii = iHs_map(j, j);
        se_out[j] = (std::isfinite(v_ii) && v_ii >= 0.0) ? std::sqrt(v_ii) : NA_REAL;
        if (!std::isfinite(se_out[j])) se_finite = false;
    }

    fhl::DoubleDouble sum_del_eta{}, sum_di_log{};
    for (int r = 0; r < n; ++r) sum_del_eta.add(del[r] * ws.eta[sz(r)]);
    for (int k = 0; k < m; ++k) sum_di_log.add(di[k] * std::log(ws.denom[sz(k)]));
    const double hlike1 = sum_del_eta.to_double() - sum_di_log.to_double();
    const double hlike2 = -0.5 * static_cast<double>(q) * std::log(2.0 * kPi) - 0.5 * logdet_Sig;
    const double hlike3 = -0.5 * v_iSig_v;
    const double adj2 = -0.5 * (logdet_H22 - static_cast<double>(q) * std::log(2.0 * kPi));
    const double pvh = (hlike1 + hlike2 + hlike3) + adj2;

    // elam = tr((mmat + n*WL)^{-1} * mmat) = tr(tmp_pp)
    const double elam = tmp_pp_map.trace();
    bic_out = -2.0 * pvh + std::log(static_cast<double>(n)) * elam;
    valid_out = (std::isfinite(bic_out) && se_finite) ? 1 : 0;
    return true;
}

std::string format_point_failure(int pen_type, double t1, double t2, const char *reason) {
    char tmp[384];
    if (pen_type == 2) {
        std::snprintf(tmp, sizeof(tmp), "(tun1=%.6g, tun2=%.6g) -> %s", t1, t2, reason);
    } else {
        std::snprintf(tmp, sizeof(tmp), "(tun1=%.6g) -> %s", t1, reason);
    }
    tmp[sizeof(tmp) - 1] = '\0';
    return std::string(tmp);
}

void report_grid_failures(int n_grid, const std::vector<std::string> &fail_msgs) {
    const int n_fail = static_cast<int>(fail_msgs.size());
    if (n_fail <= 0) return;
    constexpr std::size_t kCap = 4096;
    std::string joined;
    joined.reserve(std::min<std::size_t>(kCap, static_cast<std::size_t>(n_fail) * 64));
    for (int i = 0; i < n_fail; ++i) {
        const char *sep = (i > 0) ? "; " : "";
        if (joined.size() + std::strlen(sep) + fail_msgs[sz(i)].size() + 32 >= kCap) {
            char rem_buf[32];
            std::snprintf(rem_buf, sizeof(rem_buf), "; ... (%d more)", n_fail - i);
            joined += rem_buf;
            break;
        }
        joined += sep;
        joined += fail_msgs[sz(i)];
    }
    if (n_fail == n_grid) {
        fhl::throw_error("frailty.vs failed at all %d tuning points: %s", n_grid, joined.c_str());
    }
    Rf_warning("frailty.vs failed at %d/%d tuning point(s) (BIC = Inf): %s", n_fail, n_grid, joined.c_str());
}

SEXP build_result_list(
    int p, int q, int n_alpha_out, bool alpha_is_matrix,
    int pen_type, double sel_tun1, double sel_tun2,
    const double *best_B, const double *best_se,
    const double *best_v, const double *best_alpha,
    double best_bic, int best_rep, int best_conv
) {
    SEXP beta_out_s = PROTECT(Rf_allocVector(REALSXP, p));
    SEXP se_out_s = PROTECT(Rf_allocVector(REALSXP, p));
    for (int j = 0; j < p; ++j) {
        REAL(beta_out_s)[j] = Rf_fround(best_B[j], 5.0);
        REAL(se_out_s)[j] = Rf_fround(best_se[j], 5.0);
    }

    SEXP v_out_s = PROTECT(Rf_allocVector(REALSXP, q));
    for (int j = 0; j < q; ++j) REAL(v_out_s)[j] = Rf_fround(best_v[j], 5.0);

    SEXP alpha_out_s = alpha_is_matrix ? PROTECT(Rf_allocMatrix(REALSXP, n_alpha_out, 1))
                                       : PROTECT(Rf_allocVector(REALSXP, n_alpha_out));
    for (int i = 0; i < n_alpha_out; ++i) REAL(alpha_out_s)[i] = Rf_fround(best_alpha[i], 5.0);
    if (alpha_is_matrix && n_alpha_out == 3) {
        double *ao = REAL(alpha_out_s);
        bool r_spd = false;
        if (std::isfinite(ao[0]) && std::isfinite(ao[1]) && std::isfinite(ao[2]) && ao[0] > 0.0 && ao[1] > 0.0) {
            const double rho_r = (std::abs(ao[2]) / std::sqrt(ao[0])) / std::sqrt(ao[1]);
            if (std::isfinite(rho_r) && (rho_r * rho_r) < (1.0 - 1e-15)) r_spd = true;
        }
        if (!r_spd) {
            bool u_spd = false;
            if (std::isfinite(best_alpha[0]) && std::isfinite(best_alpha[1]) && std::isfinite(best_alpha[2]) &&
                best_alpha[0] > 0.0 && best_alpha[1] > 0.0) {
                const double rho_u = (std::abs(best_alpha[2]) / std::sqrt(best_alpha[0])) / std::sqrt(best_alpha[1]);
                if (std::isfinite(rho_u) && (rho_u * rho_u) < (1.0 - 1e-15)) {
                    ao[0] = best_alpha[0];
                    ao[1] = best_alpha[1];
                    ao[2] = best_alpha[2];
                    u_spd = true;
                }
            }
            if (!u_spd && std::isfinite(best_alpha[0]) && std::isfinite(best_alpha[1]) &&
                best_alpha[0] > 0.0 && best_alpha[1] > 0.0) {
                ao[0] = best_alpha[0];
                ao[1] = best_alpha[1];
                const double lim = (1.0 - 1e-5) * std::sqrt(ao[0]) * std::sqrt(ao[1]);
                ao[2] = std::isfinite(best_alpha[2])
                    ? std::copysign(std::min(std::abs(best_alpha[2]), lim), best_alpha[2])
                    : 0.0;
            }
        }
    }

    SEXP tun_out_s;
    if (pen_type == 2) {
        tun_out_s = PROTECT(Rf_allocVector(REALSXP, 2));
        REAL(tun_out_s)[0] = sel_tun1;
        REAL(tun_out_s)[1] = sel_tun2;
    } else {
        tun_out_s = PROTECT(Rf_ScalarReal(sel_tun1));
    }

    SEXP bic_out_s = PROTECT(Rf_ScalarReal(Rf_fround(best_bic, 5.0)));
    SEXP rep_out_s = PROTECT(Rf_ScalarInteger(best_rep));
    SEXP conv_out_s = PROTECT(Rf_ScalarInteger(best_conv));

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 8));
    SET_VECTOR_ELT(out, 0, beta_out_s);
    SET_VECTOR_ELT(out, 1, se_out_s);
    SET_VECTOR_ELT(out, 2, v_out_s);
    SET_VECTOR_ELT(out, 3, alpha_out_s);
    SET_VECTOR_ELT(out, 4, tun_out_s);
    SET_VECTOR_ELT(out, 5, bic_out_s);
    SET_VECTOR_ELT(out, 6, rep_out_s);
    SET_VECTOR_ELT(out, 7, conv_out_s);

    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 8));
    SET_STRING_ELT(nms, 0, Rf_mkChar("beta"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("se"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("v"));
    SET_STRING_ELT(nms, 3, Rf_mkChar("alpha"));
    SET_STRING_ELT(nms, 4, Rf_mkChar("tuning_parameter"));
    SET_STRING_ELT(nms, 5, Rf_mkChar("BIC"));
    SET_STRING_ELT(nms, 6, Rf_mkChar("repetition"));
    SET_STRING_ELT(nms, 7, Rf_mkChar("convergence"));
    Rf_setAttrib(out, R_NamesSymbol, nms);

    UNPROTECT(10);
    return out;
}

template <bool Is2RE, bool AllowInterrupt>
void eval_grid_point(
    int g,
    int n, int p, int q, int nrand, int n_alpha,
    const int *qs, const int *rand_idx,
    const fhl::XZDesignView &xz, const fhl::RiskSetView &risk,
    const double *di, const double *del,
    int pen_type, const double *tunset1, const double *tunset2,
    bool varfixed,
    const double *B_init, const double *v_init, const double *alpha_init,
    VsThreadWorkspace &ws,
    VsGridResult &res
) noexcept(!AllowInterrupt) {
    try {
        std::copy_n(B_init, p, ws.B_curr.data());
        std::copy_n(v_init, q, ws.v_curr.data());
        std::copy_n(alpha_init, n_alpha, ws.alpha_curr.data());

        const double t1 = tunset1[g];
        const double t2 = tunset2 ? tunset2[g] : 0.0;
        const int max_iter = Is2RE ? kMaxIter2RE : kMaxIter1RE;

        int rep = 1;
        int convergeind = 0;
        bool pt_ok = true;
        double conv_err = 3.0;
        double div_err = 3.0;

        while (rep < max_iter && conv_err > kConvTol && div_err < kDivTol) {
            if constexpr (AllowInterrupt) {
                if (rep % 50 == 0) fhl::check_interrupt();
            }
            if constexpr (Is2RE) {
                pt_ok = lognorm2_core(
                    n, p, q, nrand, n_alpha, qs, xz, risk, di, del,
                    pen_type, t1, t2,
                    ws.B_curr.data(), ws.v_curr.data(), ws.alpha_curr.data(),
                    ws.B_next.data(), ws.v_next.data(), ws.alpha_next.data(),
                    ws, res.err_buf, sizeof(res.err_buf)
                );
            } else {
                pt_ok = lognorm1_core(
                    n, p, q, nrand, qs, rand_idx, xz, risk, di, del,
                    pen_type, t1, t2, varfixed,
                    ws.B_curr.data(), ws.v_curr.data(), ws.alpha_curr.data(),
                    ws.B_next.data(), ws.v_next.data(), ws.alpha_next.data(),
                    ws, res.err_buf, sizeof(res.err_buf)
                );
            }
            if (!pt_ok) break;

            double max_b = 0.0, max_v = 0.0, sum_a = 0.0;
            for (int j = 0; j < p; ++j) {
                const double d = std::abs(ws.B_curr[sz(j)] - ws.B_next[sz(j)]);
                if (d > max_b) max_b = d;
            }
            for (int j = 0; j < q; ++j) {
                const double d = std::abs(ws.v_curr[sz(j)] - ws.v_next[sz(j)]);
                if (d > max_v) max_v = d;
            }
            if (Is2RE || !varfixed) {
                for (int i = 0; i < n_alpha; ++i) {
                    sum_a += std::abs(ws.alpha_curr[sz(i)] - ws.alpha_next[sz(i)]);
                }
            }
            div_err = (!Is2RE && varfixed) ? max_b : sum_a;
            conv_err = std::max(sum_a, std::max(max_b, max_v));
            convergeind = (conv_err <= kConvTol) ? 1 : -1;

            std::copy_n(ws.B_next.data(), p, ws.B_curr.data());
            std::copy_n(ws.v_next.data(), q, ws.v_curr.data());
            std::copy_n(ws.alpha_next.data(), n_alpha, ws.alpha_curr.data());
            ++rep;
        }

        if (pt_ok && (!std::isfinite(div_err) || div_err >= kDivTol)) {
            pt_ok = set_err(res.err_buf, sizeof(res.err_buf),
                            "frailty.vs inner iteration diverged (|Delta alpha| >= 5)");
        }

        double bic_g = 0.0;
        int valid_g = 0;
        if (pt_ok) {
            pt_ok = lognorm_post_core(
                n, p, q, nrand, n_alpha, qs, rand_idx, xz, risk, di, del,
                pen_type, t1, t2,
                ws.B_curr.data(), ws.v_curr.data(), ws.alpha_curr.data(),
                div_err, Is2RE, bic_g, ws.se_curr.data(), valid_g,
                ws, res.err_buf, sizeof(res.err_buf)
            );
        }

        res.pt_ok = pt_ok;
        if (pt_ok) {
            res.rep = rep;
            res.conv = convergeind;
            res.valid = valid_g;
            res.bic = bic_g;
            std::copy_n(ws.B_curr.data(), p, res.B.data());
            std::copy_n(ws.se_curr.data(), p, res.se.data());
            std::copy_n(ws.v_curr.data(), q, res.v.data());
            std::copy_n(ws.alpha_curr.data(), n_alpha, res.alpha.data());
        }
    } catch (const fhl::UserInterrupt &) {
        if constexpr (AllowInterrupt) throw;
        res.pt_ok = false;
        set_err(res.err_buf, sizeof(res.err_buf), "User interrupt");
    } catch (const std::exception &e) {
        res.pt_ok = false;
        set_err(res.err_buf, sizeof(res.err_buf), e.what());
    } catch (...) {
        res.pt_ok = false;
        set_err(res.err_buf, sizeof(res.err_buf), "Unknown C++ error in frailty.vs");
    }
}

template <bool Is2RE>
SEXP run_vs_grid(
    SEXP X_s, SEXP B_s, SEXP Z_list_s, SEXP v_list_s,
    SEXP pen_type_s, SEXP alpha_s, SEXP tunset1_s, SEXP tunset2_s,
    SEXP di_s, SEXP Mi_s, SEXP del_s, SEXP varfixed_s
) {
    const char *fn_name = Is2RE ? "fhl_fit_vs_2re" : "fhl_fit_vs_1re";
    if (!Rf_isMatrix(X_s) || TYPEOF(X_s) != REALSXP) {
        fhl::throw_error("X must be a numeric matrix in %s", fn_name);
    }
    if (TYPEOF(B_s) != REALSXP || TYPEOF(alpha_s) != REALSXP ||
        TYPEOF(tunset1_s) != REALSXP || TYPEOF(di_s) != REALSXP || TYPEOF(del_s) != REALSXP ||
        TYPEOF(Z_list_s) != VECSXP || TYPEOF(v_list_s) != VECSXP) {
        fhl::throw_error("Invalid SEXP argument types in %s", fn_name);
    }
    const int n = Rf_nrows(X_s);
    const int p = Rf_ncols(X_s);
    const int nrand = LENGTH(Z_list_s);
    const int n_alpha = LENGTH(alpha_s);
    bool varfixed = false;
    if constexpr (Is2RE) {
        if (Rf_length(pen_type_s) != 1) {
            fhl::throw_error("pen_type must be scalar in fhl_fit_vs_2re");
        }
    } else {
        if (Rf_length(pen_type_s) != 1 || Rf_length(varfixed_s) != 1) {
            fhl::throw_error("pen_type and varfixed must be scalars in fhl_fit_vs_1re");
        }
        const int vf = Rf_asLogical(varfixed_s);
        if (vf == NA_LOGICAL) {
            fhl::throw_error("varfixed must be non-NA logical in fhl_fit_vs_1re");
        }
        varfixed = (vf != 0);
    }
    const int pen_type = Rf_asInteger(pen_type_s);
    const int n_grid = LENGTH(tunset1_s);

    if constexpr (Is2RE) {
        if (nrand != 2 || n_alpha != 3) {
            fhl::throw_error("fhl_fit_vs_2re requires nrand == 2 and n_alpha == 3");
        }
        if (n <= 0 || p <= 0 || LENGTH(B_s) != p || LENGTH(v_list_s) != nrand || n_grid < 1) {
            fhl::throw_error("non-conformable arguments in fhl_fit_vs_2re");
        }
    } else {
        if (n <= 0 || p <= 0 || nrand < 1 || LENGTH(B_s) != p ||
            LENGTH(v_list_s) != nrand || n_alpha != nrand || n_grid < 1) {
            fhl::throw_error("non-conformable arguments in fhl_fit_vs_1re");
        }
    }
    if (pen_type == NA_INTEGER || pen_type < 0 || pen_type > 2) {
        fhl::throw_error("Invalid pen_type in %s", fn_name);
    }
    if (pen_type == 2 && (TYPEOF(tunset2_s) != REALSXP || LENGTH(tunset2_s) != n_grid)) {
        fhl::throw_error("non-conformable tunset2 in %s", fn_name);
    }

    fhl::RiskSetView risk{};
    fhl::unpack_risk(Mi_s, risk);
    if (risk.n != n) {
        fhl::throw_error("Risk-set row count (%d) does not match n (%d) in %s", risk.n, n, fn_name);
    }
    if (LENGTH(del_s) != n || LENGTH(di_s) != risk.m) {
        fhl::throw_error("non-conformable del/di lengths in %s", fn_name);
    }

    fhl::XZDesign xz;
    xz.init_from_sexp(X_s, Z_list_s, n);
    for (int i = 0; i < nrand; ++i) {
        if (xz.q_blocks[sz(i)] <= 0) {
            fhl::throw_error("Random-effect dimension must be positive in %s", fn_name);
        }
    }
    if constexpr (Is2RE) {
        if (xz.q_blocks[1] != xz.q_blocks[0]) {
            fhl::throw_error("fhl_fit_vs_2re requires equal random-effect dimensions qs[0] == qs[1]");
        }
    }
    const int q = xz.Q;

    std::vector<double> v_init(sz(q));
    std::vector<int> rand_idx(sz(q));
    int q_off = 0;
    for (int i = 0; i < nrand; ++i) {
        const int qi = xz.q_blocks[sz(i)];
        SEXP v_i = VECTOR_ELT(v_list_s, i);
        if (TYPEOF(v_i) != REALSXP || LENGTH(v_i) != qi) {
            fhl::throw_error("non-conformable arguments in %s (v)", fn_name);
        }
        std::copy_n(REAL(v_i), qi, v_init.data() + q_off);
        for (int j = 0; j < qi; ++j) {
            if (!std::isfinite(v_init[sz(q_off + j)])) fhl::throw_error("Non-finite v in %s", fn_name);
            rand_idx[sz(q_off + j)] = i;
        }
        q_off += qi;
    }

    const double *di = REAL(di_s);
    const double *del = REAL(del_s);
    const double *tunset1 = REAL(tunset1_s);
    const double *tunset2 = (pen_type == 2) ? REAL(tunset2_s) : nullptr;
    if (!all_finite(del, sz(n))) fhl::throw_error("Non-finite del in %s", fn_name);
    for (int k = 0; k < risk.m; ++k) {
        if (!std::isfinite(di[k]) || di[k] <= 0.0) fhl::throw_error("Non-finite or non-positive di in %s", fn_name);
    }
    for (int g = 0; g < n_grid; ++g) {
        if (!std::isfinite(tunset1[g]) || tunset1[g] < 0.0) {
            fhl::throw_error("tunset1 must be finite and non-negative in %s", fn_name);
        }
        if (tunset2 && (!std::isfinite(tunset2[g]) || tunset2[g] <= 0.0)) {
            fhl::throw_error("tunset2 must be finite and positive in %s", fn_name);
        }
    }

    std::vector<double> B_init(sz(p));
    std::copy_n(REAL(B_s), p, B_init.data());
    if (!all_finite(B_init.data(), sz(p))) fhl::throw_error("Non-finite B in %s", fn_name);

    std::vector<double> alpha_init(sz(n_alpha));
    std::copy_n(REAL(alpha_s), n_alpha, alpha_init.data());
    if constexpr (Is2RE) {
        if (!all_finite(alpha_init.data(), sz(n_alpha))) fhl::throw_error("Non-finite alpha in fhl_fit_vs_2re");
        if (alpha_init[0] <= 0.0 || alpha_init[1] <= 0.0) {
            fhl::throw_error("alpha covariance must be strictly positive definite in fhl_fit_vs_2re");
        }
        const double rho_abs = (std::abs(alpha_init[2]) / std::sqrt(alpha_init[0])) / std::sqrt(alpha_init[1]);
        if (!std::isfinite(rho_abs) || rho_abs >= 1.0) {
            fhl::throw_error("alpha covariance must be strictly positive definite in fhl_fit_vs_2re");
        }
    } else {
        for (int i = 0; i < nrand; ++i) {
            if (!std::isfinite(alpha_init[sz(i)]) || alpha_init[sz(i)] <= 0.0) {
                fhl::throw_error("alpha must be finite and positive in fhl_fit_vs_1re");
            }
        }
    }

    const int nth_grid = (n_grid > 1) ? std::min(n_grid, fhl::fhl_omp_threads()) : 1;
    std::vector<VsGridResult> results(sz(n_grid));
    for (int g = 0; g < n_grid; ++g) {
        results[sz(g)].B.resize(sz(p));
        results[sz(g)].se.resize(sz(p));
        results[sz(g)].v.resize(sz(q));
        results[sz(g)].alpha.resize(sz(n_alpha));
    }
    std::vector<VsThreadWorkspace> ws_pool(sz(nth_grid));
    for (int tid = 0; tid < nth_grid; ++tid) {
        ws_pool[sz(tid)].ensure(n, p, q, risk.m, nrand, n_alpha, Is2RE, varfixed);
    }

    const fhl::XZDesignView xz_view = xz.view();
    const int *qs_ptr = xz.q_blocks.data();
    const int *ridx_ptr = rand_idx.data();

    fhl::check_interrupt();
    if (nth_grid <= 1) {
        for (int g = 0; g < n_grid; ++g) {
            fhl::check_interrupt();
            eval_grid_point<Is2RE, true>(
                g, n, p, q, nrand, n_alpha, qs_ptr, ridx_ptr, xz_view, risk, di, del,
                pen_type, tunset1, tunset2, varfixed,
                B_init.data(), v_init.data(), alpha_init.data(),
                ws_pool[0], results[sz(g)]
            );
        }
    } else {
        FHL_OMP_FOR(num_threads(nth_grid) schedule(dynamic, 1))
        for (int g = 0; g < n_grid; ++g) {
            const int tid = omp_get_thread_num();
            eval_grid_point<Is2RE, false>(
                g, n, p, q, nrand, n_alpha, qs_ptr, ridx_ptr, xz_view, risk, di, del,
                pen_type, tunset1, tunset2, varfixed,
                B_init.data(), v_init.data(), alpha_init.data(),
                ws_pool[sz(tid)], results[sz(g)]
            );
        }
    }

    std::vector<std::string> fail_msgs;
    int first_ok_g = -1;
    bool has_best = false;
    int best_tier = -1, best_g = 0, best_rep = 1, best_conv = 0;
    double best_bic = 0.0, best_bic_r = 0.0;

    for (int g = 0; g < n_grid; ++g) {
        const VsGridResult &res = results[sz(g)];
        if (!res.pt_ok) {
            if (n_grid == 1) fhl::throw_error("%s", res.err_buf);
            fail_msgs.push_back(format_point_failure(
                pen_type, tunset1[g], tunset2 ? tunset2[g] : 0.0, res.err_buf));
            continue;
        }
        if (first_ok_g < 0) first_ok_g = g;

        const int tier_g = res.valid ? ((res.conv == 1) ? 2 : 1) : 0;
        const double bic_r = Rf_fround(res.bic, 5.0);
        if (!std::isnan(bic_r) &&
            (!has_best || tier_g > best_tier || (tier_g == best_tier && bic_r < best_bic_r))) {
            has_best = true;
            best_tier = tier_g;
            best_g = g;
            best_bic = res.bic;
            best_bic_r = bic_r;
            best_rep = res.rep;
            best_conv = res.valid ? res.conv : 0;
        }
    }

    report_grid_failures(n_grid, fail_msgs);

    int val_idx = best_g;
    if (!has_best) {
        best_g = (first_ok_g >= 0) ? first_ok_g : 0;
        val_idx = best_g;
        best_bic = NA_REAL;
        best_rep = results[sz(val_idx)].rep;
        best_conv = results[sz(val_idx)].conv;
    }

    const VsGridResult &sel = results[sz(val_idx)];
    return build_result_list(
        p, q, n_alpha, Is2RE, pen_type,
        tunset1[best_g], tunset2 ? tunset2[best_g] : 0.0,
        sel.B.data(), sel.se.data(), sel.v.data(), sel.alpha.data(),
        best_bic, best_rep, best_conv
    );
}

} // namespace

extern "C" {

SEXP fhl_fit_vs_1re(
    SEXP X_s, SEXP B_s, SEXP Z_list_s, SEXP v_list_s,
    SEXP pen_type_s, SEXP alpha_s, SEXP tunset1_s, SEXP tunset2_s,
    SEXP di_s, SEXP Mi_s, SEXP del_s, SEXP varfixed_s
) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        return run_vs_grid<false>(
            X_s, B_s, Z_list_s, v_list_s, pen_type_s, alpha_s,
            tunset1_s, tunset2_s, di_s, Mi_s, del_s, varfixed_s
        );
    });
}

SEXP fhl_fit_vs_2re(
    SEXP X_s, SEXP B_s, SEXP Z_list_s, SEXP v_list_s,
    SEXP pen_type_s, SEXP alpha_s, SEXP tunset1_s, SEXP tunset2_s,
    SEXP di_s, SEXP Mi_s, SEXP del_s
) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        return run_vs_grid<true>(
            X_s, B_s, Z_list_s, v_list_s, pen_type_s, alpha_s,
            tunset1_s, tunset2_s, di_s, Mi_s, del_s, R_NilValue
        );
    });
}

} // extern "C"
