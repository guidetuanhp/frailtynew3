#include "fhl_linalg_cpp.h"
#include "fhl_native_api_cpp.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

constexpr double kCrThetaMin = 1e-10;
constexpr double kCrActBand = 1e-7;
constexpr double kCrThetaMax = 1e4;
constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kTwoPi = 6.283185307179586476925286766559;

inline std::size_t cr_idx4(int a, int c, int d, int b, int m_s) noexcept {
    const std::size_t ms = static_cast<std::size_t>(m_s);
    return ((static_cast<std::size_t>(a) * ms + static_cast<std::size_t>(c)) * ms +
            static_cast<std::size_t>(d)) * ms + static_cast<std::size_t>(b);
}

inline const double *cr_real_ptr(SEXP s, std::vector<double> &buf) {
    if (TYPEOF(s) == REALSXP) return REAL(s);
    const R_xlen_t len = Rf_xlength(s);
    buf.resize(static_cast<std::size_t>(len));
    if (TYPEOF(s) == INTSXP || TYPEOF(s) == LGLSXP) {
        const int *ip = INTEGER(s);
        for (R_xlen_t i = 0; i < len; ++i) {
            buf[static_cast<std::size_t>(i)] = (ip[i] == NA_INTEGER) ? NA_REAL : static_cast<double>(ip[i]);
        }
    } else if (len > 0) {
        fhl::ProtectGuard pg;
        SEXP s_r = pg.protect(Rf_coerceVector(s, REALSXP));
        std::copy_n(REAL(s_r), static_cast<std::size_t>(len), buf.data());
    }
    return buf.data();
}

struct CRRiskWorkspace {
    std::vector<fhl::DoubleDouble> end_b;
    std::vector<fhl::DoubleDouble> end_ub;
    std::vector<fhl::DoubleDouble> pref_lam;
    std::vector<fhl::DoubleDouble> suf_glam;
    std::vector<double> end_bd;
    std::vector<double> end_ubd;
    std::vector<double> pref_lamd;
    std::vector<double> suf_glamd;
    std::vector<double> rb_d;
    std::vector<double> G_right;

    void ensure(int N, int max_ny) {
        const std::size_t ny1 = static_cast<std::size_t>(std::max(0, max_ny)) + 1;
        if (end_b.size() < ny1) end_b.resize(ny1);
        if (end_ub.size() < ny1) end_ub.resize(ny1);
        if (pref_lam.size() < ny1) pref_lam.resize(ny1);
        if (suf_glam.size() < ny1) suf_glam.resize(ny1);
        if (end_bd.size() < ny1) end_bd.resize(ny1);
        if (end_ubd.size() < ny1) end_ubd.resize(ny1);
        if (pref_lamd.size() < ny1) pref_lamd.resize(ny1);
        if (suf_glamd.size() < ny1) suf_glamd.resize(ny1);
        if (rb_d.size() < static_cast<std::size_t>(std::max(1, N))) {
            rb_d.resize(static_cast<std::size_t>(std::max(1, N)));
        }
        if (G_right.size() < static_cast<std::size_t>(std::max(1, N))) {
            G_right.resize(static_cast<std::size_t>(std::max(1, N)));
        }
    }
};

// Kaplan-Meier censoring survival G(t) for sorted time[0..N-1], index[0..N-1] (0 = censored).
void cr_compute_km_censoring(
    const double *time, const int *index, int N,
    const double *y, int ny, int ipcw_left,
    double *G_obs, double *G_y, CRRiskWorkspace &ws
) {
    bool any_cens = false;
    for (int i = 0; i < N; ++i) {
        if (index[i] == 0) {
            any_cens = true;
            break;
        }
    }
    if (!any_cens) {
        std::fill_n(G_obs, N, 1.0);
        std::fill_n(G_y, ny, 1.0);
        return;
    }

    double *G_right = ipcw_left ? ws.G_right.data() : G_obs;
    double S_km = 1.0;
    int i = 0;
    while (i < N) {
        const double t_val = time[i];
        int i_end = i + 1;
        while (i_end < N && time[i_end] == t_val) ++i_end;
        const int n_risk = N - i;
        int d_c = 0;
        for (int r = i; r < i_end; ++r) {
            if (index[r] == 0) ++d_c;
        }
        const double S_prev = S_km;
        if (d_c > 0) {
            S_km *= (1.0 - static_cast<double>(d_c) / static_cast<double>(n_risk));
        }
        for (int r = i; r < i_end; ++r) {
            G_right[r] = S_km;
            if (ipcw_left) G_obs[r] = S_prev;
        }
        i = i_end;
    }

    int ti = 0;
    for (int j = 0; j < ny; ++j) {
        const double yj = y[j];
        if (ipcw_left) {
            while (ti < N && time[ti] < yj) ++ti;
        } else {
            while (ti < N && time[ti] <= yj) ++ti;
        }
        G_y[j] = (ti == 0) ? 1.0 : G_right[ti - 1];
    }
}

// O(N + ny) backward risk-set sum with DoubleDouble (TwoSum 106-bit) precision:
// out = M^T * b where M[i, j] = 1 if j < hi[i] else (subhazard ? u_ipcw[i] * g_y[j] : 0).
void cr_risk_backward(
    const int *hi, int N, int ny, int subhazard,
    const double *u_ipcw, const double *g_y,
    const double *b, double *out, CRRiskWorkspace &ws
) {
    ws.ensure(N, ny);
    std::fill_n(ws.end_b.begin(), static_cast<std::size_t>(ny + 1), fhl::DoubleDouble{});
    if (subhazard) {
        std::fill_n(ws.end_ub.begin(), static_cast<std::size_t>(ny + 1), fhl::DoubleDouble{});
    }

    for (int i = 0; i < N; ++i) {
        const int h = hi[i];
        ws.end_b[static_cast<std::size_t>(h)].add(b[i]);
        if (subhazard) {
            ws.end_ub[static_cast<std::size_t>(h)].add(u_ipcw[i] * b[i]);
        }
    }

    fhl::DoubleDouble suf{};
    for (int r = ny; r >= 1; --r) {
        suf.add(ws.end_b[static_cast<std::size_t>(r)]);
        out[r - 1] = suf.to_double();
    }

    if (subhazard) {
        fhl::DoubleDouble pref{};
        for (int j = 0; j < ny; ++j) {
            pref.add(ws.end_ub[static_cast<std::size_t>(j)]);
            out[j] += g_y[j] * pref.to_double();
        }
    }
}

// O(N + ny) forward risk-set sum with DoubleDouble precision: out = M * lam.
void cr_risk_forward(
    const int *hi, int N, int ny, int subhazard,
    const double *u_ipcw, const double *g_y,
    const double *lam, double *out, CRRiskWorkspace &ws
) {
    ws.ensure(N, ny);
    ws.pref_lam[0] = fhl::DoubleDouble{};
    fhl::DoubleDouble sp{};
    for (int j = 0; j < ny; ++j) {
        sp.add(lam[j]);
        ws.pref_lam[static_cast<std::size_t>(j + 1)] = sp;
    }

    if (subhazard) {
        ws.suf_glam[static_cast<std::size_t>(ny)] = fhl::DoubleDouble{};
        fhl::DoubleDouble ss{};
        for (int j = ny - 1; j >= 0; --j) {
            ss.add(g_y[j] * lam[j]);
            ws.suf_glam[static_cast<std::size_t>(j)] = ss;
        }
        for (int i = 0; i < N; ++i) {
            const int h = hi[i];
            out[i] = ws.pref_lam[static_cast<std::size_t>(h)].to_double() +
                     u_ipcw[i] * ws.suf_glam[static_cast<std::size_t>(h)].to_double();
        }
    } else {
        for (int i = 0; i < N; ++i) {
            out[i] = ws.pref_lam[static_cast<std::size_t>(hi[i])].to_double();
        }
    }
}

// Fast double-precision O(N + ny) backward/forward risk sweeps for signed Gram apply panels.
void cr_risk_backward_d(
    const int *hi, int N, int ny, int subhazard,
    const double *u_ipcw, const double *g_y,
    const double *b, double *out, CRRiskWorkspace &ws
) {
    ws.ensure(N, ny);
    std::fill_n(ws.end_bd.begin(), static_cast<std::size_t>(ny + 1), 0.0);
    if (subhazard) {
        std::fill_n(ws.end_ubd.begin(), static_cast<std::size_t>(ny + 1), 0.0);
    }
    for (int i = 0; i < N; ++i) {
        const int h = hi[i];
        ws.end_bd[static_cast<std::size_t>(h)] += b[i];
        if (subhazard) ws.end_ubd[static_cast<std::size_t>(h)] += u_ipcw[i] * b[i];
    }
    double suf = 0.0;
    for (int r = ny; r >= 1; --r) {
        suf += ws.end_bd[static_cast<std::size_t>(r)];
        out[r - 1] = suf;
    }
    if (subhazard) {
        double pref = 0.0;
        for (int j = 0; j < ny; ++j) {
            pref += ws.end_ubd[static_cast<std::size_t>(j)];
            out[j] += g_y[j] * pref;
        }
    }
}

void cr_risk_forward_d(
    const int *hi, int N, int ny, int subhazard,
    const double *u_ipcw, const double *g_y,
    const double *lam, double *out, CRRiskWorkspace &ws
) {
    ws.ensure(N, ny);
    ws.pref_lamd[0] = 0.0;
    double sp = 0.0;
    for (int j = 0; j < ny; ++j) {
        sp += lam[j];
        ws.pref_lamd[static_cast<std::size_t>(j + 1)] = sp;
    }
    if (subhazard) {
        ws.suf_glamd[static_cast<std::size_t>(ny)] = 0.0;
        double ss = 0.0;
        for (int j = ny - 1; j >= 0; --j) {
            ss += g_y[j] * lam[j];
            ws.suf_glamd[static_cast<std::size_t>(j)] = ss;
        }
        for (int i = 0; i < N; ++i) {
            const int h = hi[i];
            out[i] = ws.pref_lamd[static_cast<std::size_t>(h)] +
                     u_ipcw[i] * ws.suf_glamd[static_cast<std::size_t>(h)];
        }
    } else {
        for (int i = 0; i < N; ++i) {
            out[i] = ws.pref_lamd[static_cast<std::size_t>(hi[i])];
        }
    }
}

// 1D Brent root-finding solver for order == 2:
// dh/dv(v) = delta_plus - exp(v) * mu_plus - v * inv_theta.
inline double cr_dh_dv(double v, double delta_plus, double mu_plus, double inv_theta) noexcept {
    return delta_plus - std::exp(v) * mu_plus - v * inv_theta;
}

double cr_uniroot_brent_dhdv(
    double ax, double bx, double tol, int maxiter,
    double delta_plus, double mu_plus, double inv_theta, int &ok_out
) {
    if (!std::isfinite(ax) || !std::isfinite(bx) || !std::isfinite(delta_plus) ||
        !std::isfinite(mu_plus) || !std::isfinite(inv_theta)) {
        ok_out = 0;
        return 0.0;
    }
    double a = ax, b = bx;
    double fa = cr_dh_dv(a, delta_plus, mu_plus, inv_theta);
    double fb = cr_dh_dv(b, delta_plus, mu_plus, inv_theta);
    const double eps = DBL_EPSILON;

    if (std::isnan(fa) || std::isnan(fb)) { ok_out = 0; return 0.0; }
    if (fa == 0.0) { ok_out = 1; return a; }
    if (fb == 0.0) { ok_out = 1; return b; }
    for (int widen = 0; widen < 10 && ((fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0)); ++widen) {
        a -= 50.0;
        b += 50.0;
        fa = cr_dh_dv(a, delta_plus, mu_plus, inv_theta);
        fb = cr_dh_dv(b, delta_plus, mu_plus, inv_theta);
        if (std::isnan(fa) || std::isnan(fb)) { ok_out = 0; return 0.0; }
    }
    double c = a;
    double fc = fa;
    if (fa == 0.0) { ok_out = 1; return a; }
    if (fb == 0.0) { ok_out = 1; return b; }
    if (std::isnan(fa) || std::isnan(fb) || (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0)) {
        ok_out = 0;
        return 0.0;
    }

    for (int iter = 0; iter < maxiter; ++iter) {
        const double prev_step = b - a;
        if (std::abs(fc) < std::abs(fb)) {
            a = b; b = c; c = a;
            fa = fb; fb = fc; fc = fa;
        }
        const double tol1 = 2.0 * eps * std::abs(b) + 0.5 * tol;
        double new_step = 0.5 * (c - b);
        if (std::abs(new_step) <= tol1 || fb == 0.0) {
            ok_out = std::isfinite(b) ? 1 : 0;
            return b;
        }
        if (std::isfinite(fa) && std::isfinite(fb) && std::isfinite(fc) &&
            std::abs(prev_step) >= tol1 && std::abs(fa) > std::abs(fb)) {
            const double cb = c - b;
            const double s = fb / fa;
            double p = 0.0, q = 0.0;
            if (a == c) {
                p = cb * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                const double t1 = fb / fc;
                p = s * (cb * q * (q - t1) - (b - a) * (t1 - 1.0));
                q = (q - 1.0) * (t1 - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            else p = -p;
            if (std::isfinite(p) && std::isfinite(q) && q != 0.0 &&
                p < (0.75 * cb * q - 0.5 * std::abs(tol1 * q)) &&
                p < std::abs(0.5 * prev_step * q)) {
                new_step = p / q;
            }
        }
        if (std::abs(new_step) < tol1) {
            new_step = (new_step > 0.0) ? tol1 : -tol1;
        }
        a = b;
        fa = fb;
        b += new_step;
        fb = cr_dh_dv(b, delta_plus, mu_plus, inv_theta);
        if (std::isnan(fb)) { ok_out = 0; return 0.0; }
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a;
            fc = fa;
        }
    }
    const double tol_fin = 2.0 * eps * std::abs(b) + 0.5 * tol;
    ok_out = (std::isfinite(b) && (fb == 0.0 || std::abs(c - b) <= 2.0 * tol_fin)) ? 1 : 0;
    return b;
}

double cr_logdet_spd(fhl::SchurSolver &solver, const double *M, int dim) {
    const double val = solver.logdet_spd(M, dim);
    if (!R_FINITE(val)) {
        fhl::throw_error("Non-positive-definite or asymmetric matrix in competing risks logdet");
    }
    return val;
}

void cr_dSigma(int cov_type, int m_s, int s, int q, double *dSig) {
    (void)s;
    std::fill_n(dSig, static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), 0.0);
    if (cov_type == 0) {
        dSig[0] = 1.0;
    } else if (cov_type == 1) {
        if (q >= 0 && q < m_s) dSig[q + static_cast<std::size_t>(m_s) * q] = 1.0;
    } else if (cov_type == 2) {
        if (q < m_s) {
            dSig[q + static_cast<std::size_t>(m_s) * q] = 1.0;
        } else {
            for (int c = 0; c < m_s; ++c) {
                for (int r = 0; r < m_s; ++r) {
                    if (r != c) dSig[r + static_cast<std::size_t>(m_s) * c] = 1.0;
                }
            }
        }
    } else if (cov_type == 3) {
        int idx = 0;
        for (int c = 0; c < m_s; ++c) {
            for (int r = c; r < m_s; ++r) {
                if (idx == q) {
                    dSig[r + static_cast<std::size_t>(m_s) * c] = 1.0;
                    dSig[c + static_cast<std::size_t>(m_s) * r] = 1.0;
                    return;
                }
                ++idx;
            }
        }
    }
}

inline void cr_small_mm(const double *A, const double *B, double *C, int m_s) {
    Eigen::Map<const Eigen::MatrixXd> Am(A, m_s, m_s);
    Eigen::Map<const Eigen::MatrixXd> Bm(B, m_s, m_s);
    Eigen::Map<Eigen::MatrixXd> Cm(C, m_s, m_s);
    Cm.noalias() = Am * Bm;
}

// out = scale * (A kron I_n) * vec (vec length m_s * n).
void cr_kron_mv(const double *A, int m_s, int n, const double *vec, double *out, double scale) {
    Eigen::Map<const Eigen::MatrixXd> V(vec, n, m_s);
    Eigen::Map<const Eigen::MatrixXd> Am(A, m_s, m_s);
    Eigen::Map<Eigen::MatrixXd> Om(out, n, m_s);
    if (scale == 1.0) {
        Om.noalias() = V * Am.transpose();
    } else {
        Om.noalias() = (scale * V) * Am.transpose();
    }
}

void cr_kron_mv_add(const double *A, int m_s, int n, const double *vec, double *out, double scale) {
    Eigen::Map<const Eigen::MatrixXd> V(vec, n, m_s);
    Eigen::Map<const Eigen::MatrixXd> Am(A, m_s, m_s);
    Eigen::Map<Eigen::MatrixXd> Om(out, n, m_s);
    if (scale == 1.0) {
        Om.noalias() += V * Am.transpose();
    } else {
        Om.noalias() += (scale * V) * Am.transpose();
    }
}

void cr_build_theta_cand(
    int cov_type, int m_s, int s,
    const double *theta_curr, const double *theta_step,
    double step_scale, double *theta_cand
) {
    std::fill_n(theta_cand, static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), 0.0);
    if (cov_type == 0) {
        theta_cand[0] = theta_curr[0] + step_scale * theta_step[0];
    } else if (cov_type == 1) {
        for (int c = 0; c < m_s; ++c) {
            theta_cand[c + static_cast<std::size_t>(m_s) * c] =
                theta_curr[c + static_cast<std::size_t>(m_s) * c] + step_scale * theta_step[c];
        }
    } else if (cov_type == 2) {
        const double off_curr = (m_s > 1) ? theta_curr[1] : 0.0;
        const double off_next = off_curr + step_scale * theta_step[s - 1];
        for (int c = 0; c < m_s; ++c) {
            for (int r = 0; r < m_s; ++r) {
                theta_cand[r + static_cast<std::size_t>(m_s) * c] = (r == c)
                    ? (theta_curr[r + static_cast<std::size_t>(m_s) * c] + step_scale * theta_step[r])
                    : off_next;
            }
        }
    } else if (cov_type == 3) {
        int idx = 0;
        for (int c = 0; c < m_s; ++c) {
            for (int r = c; r < m_s; ++r) {
                const double val = theta_curr[r + static_cast<std::size_t>(m_s) * c] + step_scale * theta_step[idx++];
                theta_cand[r + static_cast<std::size_t>(m_s) * c] = val;
                theta_cand[c + static_cast<std::size_t>(m_s) * r] = val;
            }
        }
    }
}

bool cr_theta_diag_below_min(int m_s, const double *theta_mat) {
    for (int c = 0; c < m_s; ++c) {
        const double v = theta_mat[c + static_cast<std::size_t>(m_s) * c];
        if (!R_FINITE(v) || v < kCrThetaMin) return true;
    }
    return false;
}

void cr_clamp_theta_diag(int m_s, double *theta_mat) {
    for (int c = 0; c < m_s; ++c) {
        const double v = theta_mat[c + static_cast<std::size_t>(m_s) * c];
        if (!R_FINITE(v) || v < kCrThetaMin) {
            theta_mat[c + static_cast<std::size_t>(m_s) * c] = kCrThetaMin;
        }
    }
}

bool cr_sigma_eig(
    int m_s, const double *Sigma, bool compute_vecs,
    double *evals_out, double *vecs_out
) {
    if (m_s <= 0 || !Sigma || !evals_out) return false;
    for (int i = 0; i < m_s * m_s; ++i) {
        if (!R_FINITE(Sigma[i])) return false;
    }
    if (m_s == 1) {
        evals_out[0] = Sigma[0];
        if (compute_vecs && vecs_out) vecs_out[0] = 1.0;
        return true;
    }
    Eigen::MatrixXd A(m_s, m_s);
    for (int c = 0; c < m_s; ++c) {
        A(c, c) = Sigma[c + static_cast<std::size_t>(m_s) * c];
        for (int r = c + 1; r < m_s; ++r) {
            const double sym = 0.5 * (Sigma[r + static_cast<std::size_t>(m_s) * c] +
                                      Sigma[c + static_cast<std::size_t>(m_s) * r]);
            A(r, c) = sym;
            A(c, r) = sym;
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(
        A, compute_vecs ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly
    );
    if (es.info() != Eigen::Success) return false;
    std::copy_n(es.eigenvalues().data(), m_s, evals_out);
    if (compute_vecs && vecs_out) {
        std::copy_n(es.eigenvectors().data(), static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), vecs_out);
    }
    return true;
}

bool cr_sigma_min_eig(int m_s, const double *Sigma, double &min_eig_out) {
    std::vector<double> evals(static_cast<std::size_t>(std::max(1, m_s)));
    if (!cr_sigma_eig(m_s, Sigma, false, evals.data(), nullptr)) return false;
    min_eig_out = evals[0];
    return true;
}

bool cr_project_unstr_pd(int m_s, double *Sigma, double min_floor) {
    std::vector<double> evals(static_cast<std::size_t>(m_s));
    std::vector<double> V(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
    if (!cr_sigma_eig(m_s, Sigma, true, evals.data(), V.data())) return false;
    bool modified = false;
    for (int k = 0; k < m_s; ++k) {
        if (evals[static_cast<std::size_t>(k)] < min_floor) {
            evals[static_cast<std::size_t>(k)] = min_floor;
            modified = true;
        }
    }
    if (modified) {
        for (int c = 0; c < m_s; ++c) {
            for (int r = c; r < m_s; ++r) {
                double acc = 0.0;
                for (int k = 0; k < m_s; ++k) {
                    acc += V[r + static_cast<std::size_t>(m_s) * k] *
                           evals[static_cast<std::size_t>(k)] *
                           V[c + static_cast<std::size_t>(m_s) * k];
                }
                Sigma[r + static_cast<std::size_t>(m_s) * c] = acc;
                Sigma[c + static_cast<std::size_t>(m_s) * r] = acc;
            }
        }
    }
    double trace_abs = 0.0;
    for (int c = 0; c < m_s; ++c) trace_abs += std::abs(Sigma[c + static_cast<std::size_t>(m_s) * c]);
    const double eff_floor = min_floor + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
    double lam_chk = 0.0;
    if (!cr_sigma_min_eig(m_s, Sigma, lam_chk)) return false;
    if (lam_chk < eff_floor) {
        const double nudge = (eff_floor - lam_chk) + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
        for (int c = 0; c < m_s; ++c) {
            Sigma[c + static_cast<std::size_t>(m_s) * c] += nudge;
        }
    }
    return true;
}

void cr_enforce_exch_struct(int m_s, double *Sigma) {
    if (m_s <= 1) return;
    double sum_off = 0.0;
    for (int c = 0; c < m_s; ++c) {
        for (int r = c + 1; r < m_s; ++r) {
            sum_off += 0.5 * (Sigma[r + static_cast<std::size_t>(m_s) * c] +
                              Sigma[c + static_cast<std::size_t>(m_s) * r]);
        }
    }
    const double rho = sum_off / static_cast<double>(m_s * (m_s - 1) / 2);
    for (int c = 0; c < m_s; ++c) {
        for (int r = 0; r < m_s; ++r) {
            if (r != c) Sigma[r + static_cast<std::size_t>(m_s) * c] = rho;
        }
    }
}

bool cr_project_exch_pd(int m_s, double *Sigma, double min_floor) {
    if (m_s <= 1) {
        if (!R_FINITE(Sigma[0]) || Sigma[0] < min_floor) Sigma[0] = min_floor;
        return true;
    }
    cr_enforce_exch_struct(m_s, Sigma);
    if (m_s == 2) return cr_project_unstr_pd(2, Sigma, min_floor);

    const std::size_t mm = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
    std::vector<double> X(Sigma, Sigma + mm);
    std::vector<double> Y(mm), p_spd(mm, 0.0), q_lin(mm, 0.0);

    for (int it = 0; it < 200; ++it) {
        for (std::size_t i = 0; i < mm; ++i) Y[i] = X[i] + p_spd[i];
        if (!cr_project_unstr_pd(m_s, Y.data(), min_floor)) return false;
        for (std::size_t i = 0; i < mm; ++i) p_spd[i] = X[i] + p_spd[i] - Y[i];

        double max_step = 0.0;
        for (std::size_t i = 0; i < mm; ++i) X[i] = Y[i] + q_lin[i];
        cr_enforce_exch_struct(m_s, X.data());
        for (std::size_t i = 0; i < mm; ++i) {
            const double q_new = Y[i] + q_lin[i] - X[i];
            max_step = std::max(max_step, std::abs(X[i] - Y[i]));
            q_lin[i] = q_new;
        }
        double lam_x = 0.0;
        if (max_step < 1e-15 && cr_sigma_min_eig(m_s, X.data(), lam_x) && lam_x >= min_floor) {
            break;
        }
    }
    std::copy_n(X.data(), mm, Sigma);
    cr_clamp_theta_diag(m_s, Sigma);
    double lam_chk = 0.0;
    if (!cr_sigma_min_eig(m_s, Sigma, lam_chk) || lam_chk < min_floor) {
        const double rho0 = Sigma[1];
        double t_lo = 0.0, t_hi = 1.0;
        for (int bs = 0; bs < 60; ++bs) {
            const double t_mid = 0.5 * (t_lo + t_hi);
            const double rho_t = t_mid * rho0;
            for (int c = 0; c < m_s; ++c) {
                for (int r = 0; r < m_s; ++r) {
                    if (r != c) Sigma[r + static_cast<std::size_t>(m_s) * c] = rho_t;
                }
            }
            if (cr_sigma_min_eig(m_s, Sigma, lam_chk) && lam_chk >= min_floor) t_lo = t_mid;
            else t_hi = t_mid;
        }
        const double rho_fin = t_lo * rho0;
        for (int c = 0; c < m_s; ++c) {
            for (int r = 0; r < m_s; ++r) {
                if (r != c) Sigma[r + static_cast<std::size_t>(m_s) * c] = rho_fin;
            }
        }
        double trace_abs = 0.0;
        for (int c = 0; c < m_s; ++c) trace_abs += std::abs(Sigma[c + static_cast<std::size_t>(m_s) * c]);
        const double eff_floor = min_floor + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
        if (cr_sigma_min_eig(m_s, Sigma, lam_chk) && lam_chk < eff_floor) {
            const double nudge = (eff_floor - lam_chk) + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
            for (int c = 0; c < m_s; ++c) Sigma[c + static_cast<std::size_t>(m_s) * c] += nudge;
        }
    }
    return true;
}

inline bool cr_project_cov23_pd(int cov_type, int m_s, double *Sigma, double min_floor) {
    if (cov_type == 2) return cr_project_exch_pd(m_s, Sigma, min_floor);
    return cr_project_unstr_pd(m_s, Sigma, min_floor);
}

bool cr_project_unstr_box(int m_s, double *Sigma, double min_floor, double max_ceil) {
    std::vector<double> evals(static_cast<std::size_t>(m_s));
    std::vector<double> V(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
    if (!cr_sigma_eig(m_s, Sigma, true, evals.data(), V.data())) return false;
    bool modified = false;
    for (int k = 0; k < m_s; ++k) {
        if (evals[static_cast<std::size_t>(k)] < min_floor) {
            evals[static_cast<std::size_t>(k)] = min_floor;
            modified = true;
        } else if (evals[static_cast<std::size_t>(k)] > max_ceil) {
            evals[static_cast<std::size_t>(k)] = max_ceil;
            modified = true;
        }
    }
    if (modified) {
        for (int c = 0; c < m_s; ++c) {
            for (int r = c; r < m_s; ++r) {
                double acc = 0.0;
                for (int k = 0; k < m_s; ++k) {
                    acc += V[r + static_cast<std::size_t>(m_s) * k] *
                           evals[static_cast<std::size_t>(k)] *
                           V[c + static_cast<std::size_t>(m_s) * k];
                }
                Sigma[r + static_cast<std::size_t>(m_s) * c] = acc;
                Sigma[c + static_cast<std::size_t>(m_s) * r] = acc;
            }
        }
    }
    double trace_abs = 0.0;
    for (int c = 0; c < m_s; ++c) trace_abs += std::abs(Sigma[c + static_cast<std::size_t>(m_s) * c]);
    const double eff_floor = min_floor + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
    double lam_chk = 0.0;
    if (!cr_sigma_min_eig(m_s, Sigma, lam_chk)) return false;
    if (lam_chk < eff_floor) {
        const double nudge = (eff_floor - lam_chk) + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
        for (int c = 0; c < m_s; ++c) Sigma[c + static_cast<std::size_t>(m_s) * c] += nudge;
    }
    return true;
}

bool cr_project_exch_box(int m_s, double *Sigma, double min_floor, double max_ceil) {
    if (m_s <= 1) {
        if (!R_FINITE(Sigma[0]) || Sigma[0] > max_ceil) Sigma[0] = max_ceil;
        if (Sigma[0] < min_floor) Sigma[0] = min_floor;
        return true;
    }
    cr_enforce_exch_struct(m_s, Sigma);
    if (m_s == 2) return cr_project_unstr_box(2, Sigma, min_floor, max_ceil);

    const std::size_t mm = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
    std::vector<double> X(Sigma, Sigma + mm);
    std::vector<double> Y(mm), p_spd(mm, 0.0), q_lin(mm, 0.0);
    std::vector<double> ev_chk(static_cast<std::size_t>(m_s));

    for (int it = 0; it < 200; ++it) {
        for (std::size_t i = 0; i < mm; ++i) Y[i] = X[i] + p_spd[i];
        if (!cr_project_unstr_box(m_s, Y.data(), min_floor, max_ceil)) return false;
        for (std::size_t i = 0; i < mm; ++i) p_spd[i] = X[i] + p_spd[i] - Y[i];

        double max_step = 0.0;
        for (std::size_t i = 0; i < mm; ++i) X[i] = Y[i] + q_lin[i];
        cr_enforce_exch_struct(m_s, X.data());
        for (std::size_t i = 0; i < mm; ++i) {
            const double q_new = Y[i] + q_lin[i] - X[i];
            max_step = std::max(max_step, std::abs(X[i] - Y[i]));
            q_lin[i] = q_new;
        }
        if (max_step < 1e-15 && cr_sigma_eig(m_s, X.data(), false, ev_chk.data(), nullptr) &&
            ev_chk[0] >= min_floor && ev_chk[static_cast<std::size_t>(m_s - 1)] <= max_ceil * (1.0 + 1e-12)) {
            break;
        }
    }
    std::copy_n(X.data(), mm, Sigma);
    for (int c = 0; c < m_s; ++c) {
        const double v = Sigma[c + static_cast<std::size_t>(m_s) * c];
        if (!R_FINITE(v) || v < min_floor) Sigma[c + static_cast<std::size_t>(m_s) * c] = min_floor;
        else if (v > max_ceil) Sigma[c + static_cast<std::size_t>(m_s) * c] = max_ceil;
    }
    if (!cr_sigma_eig(m_s, Sigma, false, ev_chk.data(), nullptr) ||
        ev_chk[0] < min_floor || ev_chk[static_cast<std::size_t>(m_s - 1)] > max_ceil * (1.0 + 1e-12)) {
        const double rho0 = Sigma[1];
        double t_lo = 0.0, t_hi = 1.0;
        for (int bs = 0; bs < 60; ++bs) {
            const double t_mid = 0.5 * (t_lo + t_hi);
            const double rho_t = t_mid * rho0;
            for (int c = 0; c < m_s; ++c) {
                for (int r = 0; r < m_s; ++r) {
                    if (r != c) Sigma[r + static_cast<std::size_t>(m_s) * c] = rho_t;
                }
            }
            if (cr_sigma_eig(m_s, Sigma, false, ev_chk.data(), nullptr) &&
                ev_chk[0] >= min_floor && ev_chk[static_cast<std::size_t>(m_s - 1)] <= max_ceil) {
                t_lo = t_mid;
            } else {
                t_hi = t_mid;
            }
        }
        const double rho_fin = t_lo * rho0;
        for (int c = 0; c < m_s; ++c) {
            for (int r = 0; r < m_s; ++r) {
                if (r != c) Sigma[r + static_cast<std::size_t>(m_s) * c] = rho_fin;
            }
        }
        double trace_abs = 0.0;
        for (int c = 0; c < m_s; ++c) trace_abs += std::abs(Sigma[c + static_cast<std::size_t>(m_s) * c]);
        const double eff_floor = min_floor + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
        if (cr_sigma_min_eig(m_s, Sigma, ev_chk[0]) && ev_chk[0] < eff_floor) {
            const double nudge = (eff_floor - ev_chk[0]) + 4.0 * DBL_EPSILON * std::max(trace_abs, min_floor);
            for (int c = 0; c < m_s; ++c) Sigma[c + static_cast<std::size_t>(m_s) * c] += nudge;
        }
    }
    return true;
}

inline bool cr_project_cov23_box(int cov_type, int m_s, double *Sigma, double min_floor, double max_ceil) {
    if (cov_type == 2) return cr_project_exch_box(m_s, Sigma, min_floor, max_ceil);
    return cr_project_unstr_box(m_s, Sigma, min_floor, max_ceil);
}

void cr_clamp_initial_theta(int cov_type, int m_s, double *theta_curr) {
    if (cov_type == 0) {
        if (!R_FINITE(theta_curr[0]) || theta_curr[0] > kCrThetaMax) theta_curr[0] = kCrThetaMax;
        else if (theta_curr[0] < kCrThetaMin) theta_curr[0] = kCrThetaMin;
    } else if (cov_type == 1) {
        const std::size_t ms = static_cast<std::size_t>(m_s);
        for (int c = 0; c < m_s; ++c) {
            for (int r = 0; r < m_s; ++r) {
                if (r != c) theta_curr[static_cast<std::size_t>(r) + ms * static_cast<std::size_t>(c)] = 0.0;
            }
            const double v = theta_curr[static_cast<std::size_t>(c) + ms * static_cast<std::size_t>(c)];
            if (!R_FINITE(v) || v > kCrThetaMax) theta_curr[static_cast<std::size_t>(c) + ms * static_cast<std::size_t>(c)] = kCrThetaMax;
            else if (v < kCrThetaMin) theta_curr[static_cast<std::size_t>(c) + ms * static_cast<std::size_t>(c)] = kCrThetaMin;
        }
    } else {
        bool any_nonfin = false;
        const std::size_t mm = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
        for (std::size_t i = 0; i < mm; ++i) {
            if (!R_FINITE(theta_curr[i])) { any_nonfin = true; break; }
        }
        if (any_nonfin) {
            std::fill_n(theta_curr, mm, 0.0);
            for (int c = 0; c < m_s; ++c) theta_curr[c + static_cast<std::size_t>(m_s) * c] = kCrThetaMax;
            return;
        }
        bool is_asym = false;
        for (int c = 0; c < m_s && !is_asym; ++c) {
            for (int r = c + 1; r < m_s; ++r) {
                const double v_rc = theta_curr[r + static_cast<std::size_t>(m_s) * c];
                const double v_cr = theta_curr[c + static_cast<std::size_t>(m_s) * r];
                if (v_rc != v_cr || (cov_type == 2 && v_rc != theta_curr[1])) {
                    is_asym = true;
                    break;
                }
            }
        }
        if (is_asym) {
            if (cov_type == 2) {
                cr_enforce_exch_struct(m_s, theta_curr);
            } else {
                for (int c = 0; c < m_s; ++c) {
                    for (int r = c + 1; r < m_s; ++r) {
                        const double sym = 0.5 * (theta_curr[r + static_cast<std::size_t>(m_s) * c] +
                                                  theta_curr[c + static_cast<std::size_t>(m_s) * r]);
                        theta_curr[r + static_cast<std::size_t>(m_s) * c] = sym;
                        theta_curr[c + static_cast<std::size_t>(m_s) * r] = sym;
                    }
                }
            }
        }
        std::vector<double> ev_init(static_cast<std::size_t>(std::max(1, m_s)));
        const bool eig_ok = cr_sigma_eig(m_s, theta_curr, false, ev_init.data(), nullptr);
        const bool diag_low = cr_theta_diag_below_min(m_s, theta_curr);
        if (eig_ok && !diag_low && ev_init[0] >= kCrThetaMin &&
            ev_init[static_cast<std::size_t>(m_s - 1)] <= kCrThetaMax) {
            return;
        }
        if (eig_ok && ev_init[static_cast<std::size_t>(m_s - 1)] <= kCrThetaMax) {
            if (!cr_project_cov23_pd(cov_type, m_s, theta_curr, kCrThetaMin)) {
                fhl::throw_error("Failed to project initial Sigma(theta) onto positive-definite cone");
            }
        } else {
            const bool proj_ok = (cov_type == 2)
                ? cr_project_exch_box(m_s, theta_curr, kCrThetaMin, kCrThetaMax)
                : cr_project_unstr_box(m_s, theta_curr, kCrThetaMin, kCrThetaMax);
            if (!proj_ok) {
                fhl::throw_error("Failed to project initial Sigma(theta) onto positive-definite cone");
            }
        }
    }
}

void cr_mat_to_theta(int cov_type, int m_s, int s, const double *Sigma, double *theta_vec) {
    if (cov_type == 0) {
        theta_vec[0] = Sigma[0];
    } else if (cov_type == 1) {
        for (int c = 0; c < m_s; ++c) theta_vec[c] = Sigma[c + static_cast<std::size_t>(m_s) * c];
    } else if (cov_type == 2) {
        for (int c = 0; c < m_s; ++c) theta_vec[c] = Sigma[c + static_cast<std::size_t>(m_s) * c];
        if (s > m_s) theta_vec[s - 1] = (m_s > 1) ? Sigma[1] : 0.0;
    } else {
        int idx = 0;
        for (int c = 0; c < m_s; ++c) {
            for (int r = c; r < m_s; ++r) {
                theta_vec[idx++] = Sigma[r + static_cast<std::size_t>(m_s) * c];
            }
        }
    }
}

void cr_build_grad_mat(int cov_type, int m_s, int s, const double *G_theta, double *M_out) {
    std::fill_n(M_out, static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), 0.0);
    if (cov_type == 2) {
        for (int c = 0; c < m_s; ++c) M_out[c + static_cast<std::size_t>(m_s) * c] = G_theta[c];
        const double off = (m_s > 1) ? (G_theta[s - 1] / static_cast<double>(m_s * (m_s - 1))) : 0.0;
        for (int c = 0; c < m_s; ++c) {
            for (int r = 0; r < m_s; ++r) {
                if (r != c) M_out[r + static_cast<std::size_t>(m_s) * c] = off;
            }
        }
    } else {
        int idx = 0;
        for (int c = 0; c < m_s; ++c) {
            for (int r = c; r < m_s; ++r) {
                if (r == c) {
                    M_out[r + static_cast<std::size_t>(m_s) * c] = G_theta[idx];
                } else {
                    M_out[r + static_cast<std::size_t>(m_s) * c] = 0.5 * G_theta[idx];
                    M_out[c + static_cast<std::size_t>(m_s) * r] = 0.5 * G_theta[idx];
                }
                ++idx;
            }
        }
    }
}

void cr_solve_ridge_sym(
    fhl::SchurSolver &solver, const double *H_sub, const double *g_sub,
    int dim, const double *mode_scale, double *step_out
) {
    std::vector<double> H_inv(static_cast<std::size_t>(dim) * static_cast<std::size_t>(dim));
    if (solver.solve_inv(H_sub, H_inv.data(), dim)) {
        for (int r = 0; r < dim; ++r) {
            double st = 0.0;
            for (int c = 0; c < dim; ++c) st += H_inv[r + static_cast<std::size_t>(dim) * c] * g_sub[c];
            step_out[r] = st;
        }
        return;
    }
    std::vector<double> diag_scale(static_cast<std::size_t>(dim));
    for (int r = 0; r < dim; ++r) {
        const double dv = std::abs(H_sub[r + static_cast<std::size_t>(dim) * r]);
        const double ms_r = mode_scale ? mode_scale[r] : 0.0;
        if (ms_r > 10.0) {
            diag_scale[static_cast<std::size_t>(r)] = dv + std::abs(g_sub[r]) / (0.5 * ms_r) + 1e-12;
        } else {
            diag_scale[static_cast<std::size_t>(r)] = (dv > 1.0) ? dv : 1.0;
        }
    }
    std::vector<double> H_reg(static_cast<std::size_t>(dim) * static_cast<std::size_t>(dim));
    double mult = 1e-4;
    bool reg_ok = false;
    for (int attempt = 0; attempt < 16 && !reg_ok; ++attempt) {
        std::copy_n(H_sub, static_cast<std::size_t>(dim) * static_cast<std::size_t>(dim), H_reg.data());
        for (int r = 0; r < dim; ++r) {
            H_reg[r + static_cast<std::size_t>(dim) * r] += mult * diag_scale[static_cast<std::size_t>(r)];
        }
        if (solver.solve_inv(H_reg.data(), H_inv.data(), dim)) {
            double asc = 0.0;
            bool cap_ok = true;
            for (int r = 0; r < dim; ++r) {
                double st = 0.0;
                for (int c = 0; c < dim; ++c) st += H_inv[r + static_cast<std::size_t>(dim) * c] * g_sub[c];
                step_out[r] = st;
                asc += g_sub[r] * st;
                const double ms_r = mode_scale ? mode_scale[r] : 0.0;
                if (ms_r > 10.0 && std::abs(st) > 0.75 * ms_r) cap_ok = false;
            }
            if (asc > 0.0 && cap_ok) reg_ok = true;
        }
        mult *= 4.0;
    }
    if (!reg_ok) {
        double gnorm = 0.0;
        for (int r = 0; r < dim; ++r) gnorm += g_sub[r] * g_sub[r];
        gnorm = std::sqrt(gnorm);
        const double gdiv = (gnorm > 1.0) ? gnorm : 1.0;
        for (int r = 0; r < dim; ++r) {
            const double ms_r = mode_scale ? mode_scale[r] : 0.0;
            if (ms_r > 10.0) {
                step_out[r] = g_sub[r] / (std::abs(g_sub[r]) / (0.5 * ms_r) + 1e-12);
            } else {
                step_out[r] = g_sub[r] / gdiv;
            }
        }
    }
}

inline double cr_compute_act_band(int m_s, bool eig_ok, const double *evals) {
    const double lam_max_curr = (m_s > 0 && eig_ok) ? evals[m_s - 1] : 1.0;
    double act_band = kCrThetaMin + kCrActBand * (lam_max_curr > 1.0 ? lam_max_curr : 1.0);
    if (act_band > 1e-5) act_band = 1e-5;
    return act_band;
}

void cr_build_eig_basis(
    int m_s, const double *V, int s, double *const *dSig_list,
    int *pair_a_out, int *pair_b_out, double *B_list_out, double *C_B_out
) {
    const int s_eig = (m_s * (m_s + 1)) / 2;
    const std::size_t mm = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
    int u = 0;
    for (int a = 0; a < m_s; ++a) {
        for (int b = a; b < m_s; ++b) {
            if (pair_a_out) pair_a_out[u] = a;
            if (pair_b_out) pair_b_out[u] = b;
            double *B_u = B_list_out + static_cast<std::size_t>(u) * mm;
            if (a == b) {
                for (int c = 0; c < m_s; ++c) {
                    for (int r = 0; r < m_s; ++r) {
                        B_u[r + static_cast<std::size_t>(m_s) * c] =
                            V[r + static_cast<std::size_t>(m_s) * a] * V[c + static_cast<std::size_t>(m_s) * a];
                    }
                }
            } else {
                for (int c = 0; c < m_s; ++c) {
                    for (int r = 0; r < m_s; ++r) {
                        B_u[r + static_cast<std::size_t>(m_s) * c] = kInvSqrt2 * (
                            V[r + static_cast<std::size_t>(m_s) * a] * V[c + static_cast<std::size_t>(m_s) * b] +
                            V[r + static_cast<std::size_t>(m_s) * b] * V[c + static_cast<std::size_t>(m_s) * a]
                        );
                    }
                }
            }
            if (C_B_out && dSig_list) {
                for (int q = 0; q < s; ++q) {
                    double acc = 0.0;
                    for (std::size_t t = 0; t < mm; ++t) acc += B_u[t] * dSig_list[q][t];
                    C_B_out[u + static_cast<std::size_t>(s_eig) * q] = acc;
                }
            }
            ++u;
        }
    }
}

double cr_riemann_step_norm(
    int cov_type, int m_s, int s,
    const double *evals, const double *V, double eig_floor, int n_act_in,
    const double *step_theta
) {
    if (m_s <= 0 || s <= 0 || !evals || !V || !step_theta) return 0.0;
    const std::size_t mm = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
    std::vector<double> dSig_mat(mm, 0.0), tmp_mat(mm), lam_reg(static_cast<std::size_t>(m_s));
    for (int q = 0; q < s; ++q) {
        if (!R_FINITE(step_theta[q])) return DBL_MAX;
        cr_dSigma(cov_type, m_s, s, q, tmp_mat.data());
        for (std::size_t t = 0; t < mm; ++t) dSig_mat[t] += step_theta[q] * tmp_mat[t];
    }
    const double free_floor = std::min(eig_floor, 1e-4);
    for (int a = 0; a < m_s; ++a) {
        const double la = evals[a];
        const double fl = (n_act_in >= 0) ? ((a < n_act_in) ? eig_floor : free_floor) : eig_floor;
        lam_reg[static_cast<std::size_t>(a)] = std::max(la, fl);
    }
    cr_small_mm(dSig_mat.data(), V, tmp_mat.data(), m_s);
    double norm_sq = 0.0;
    for (int b = 0; b < m_s; ++b) {
        for (int a = 0; a < m_s; ++a) {
            double acc = 0.0;
            for (int r = 0; r < m_s; ++r) {
                acc += V[r + static_cast<std::size_t>(m_s) * a] * tmp_mat[r + static_cast<std::size_t>(m_s) * b];
            }
            norm_sq += (acc * acc) / (lam_reg[static_cast<std::size_t>(a)] * lam_reg[static_cast<std::size_t>(b)]);
        }
    }
    return R_FINITE(norm_sq) ? std::sqrt(norm_sq) : DBL_MAX;
}

void cr_solve_riemann_lm(
    fhl::SchurSolver &solver,
    int cov_type, int m_s, int s, int k, const double *Q_sub,
    const double *evals, const double *V, double eig_floor, int n_act_in,
    const double *H_sub, const double *g_sub,
    int use_eig_precond, const double *g_tilde_in, const double *H_tilde_in,
    double *step_out, double *grad_dir_out, double *H_scale_out, int *used_reg_out
) {
    if (used_reg_out) *used_reg_out = 0;
    if (H_scale_out) *H_scale_out = 1.0;
    if (k <= 0 || m_s <= 0 || s <= 0) return;

    const std::size_t mm = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
    const int s_eig = (m_s * (m_s + 1)) / 2;

    std::vector<double> lam_reg(static_cast<std::size_t>(m_s));
    const double free_floor = std::min(eig_floor, 1e-4);
    for (int a = 0; a < m_s; ++a) {
        const double la = evals[a];
        const double fl = (n_act_in >= 0) ? ((a < n_act_in) ? eig_floor : free_floor) : eig_floor;
        lam_reg[static_cast<std::size_t>(a)] = std::max(la, fl);
    }

    std::vector<int> pair_a(static_cast<std::size_t>(s_eig)), pair_b(static_cast<std::size_t>(s_eig));
    std::vector<double> B_list(static_cast<std::size_t>(s_eig) * mm);
    cr_build_eig_basis(m_s, V, s, nullptr, pair_a.data(), pair_b.data(), B_list.data(), nullptr);

    bool use_direct_eig = (Q_sub == nullptr && use_eig_precond && g_tilde_in && H_tilde_in);
    const bool is_path_a = (Q_sub == nullptr && ((cov_type == 3) || (cov_type == 2 && m_s == 2)) && k == s && s == s_eig);
    std::vector<double> W_eig, d_eig_A;
    std::vector<double> P(static_cast<std::size_t>(k) * static_cast<std::size_t>(k));

    if (is_path_a) {
        d_eig_A.resize(static_cast<std::size_t>(s_eig));
        std::vector<double> J_col(static_cast<std::size_t>(s));
        for (int u = 0; u < s_eig; ++u) {
            const double d_u = std::sqrt(lam_reg[static_cast<std::size_t>(pair_a[static_cast<std::size_t>(u)])] *
                                         lam_reg[static_cast<std::size_t>(pair_b[static_cast<std::size_t>(u)])]);
            d_eig_A[static_cast<std::size_t>(u)] = d_u;
            cr_mat_to_theta(cov_type, m_s, s, B_list.data() + static_cast<std::size_t>(u) * mm, J_col.data());
            for (int r = 0; r < k; ++r) {
                P[r + static_cast<std::size_t>(k) * u] = J_col[static_cast<std::size_t>(r)] * d_u;
            }
        }
    } else {
        std::vector<double> dSig_tmp(static_cast<std::size_t>(s) * mm);
        for (int q = 0; q < s; ++q) {
            cr_dSigma(cov_type, m_s, s, q, dSig_tmp.data() + static_cast<std::size_t>(q) * mm);
        }
        std::vector<double> C_B(static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(s));
        for (int u = 0; u < s_eig; ++u) {
            const double *B_u = B_list.data() + static_cast<std::size_t>(u) * mm;
            for (int q = 0; q < s; ++q) {
                double acc = 0.0;
                const double *dSq = dSig_tmp.data() + static_cast<std::size_t>(q) * mm;
                for (std::size_t t = 0; t < mm; ++t) acc += B_u[t] * dSq[t];
                C_B[u + static_cast<std::size_t>(s_eig) * q] = acc;
            }
        }
        Eigen::MatrixXd F(s_eig, k);
        for (int u = 0; u < s_eig; ++u) {
            const double s_inv = 1.0 / std::sqrt(lam_reg[static_cast<std::size_t>(pair_a[static_cast<std::size_t>(u)])] *
                                                 lam_reg[static_cast<std::size_t>(pair_b[static_cast<std::size_t>(u)])]);
            for (int c = 0; c < k; ++c) {
                double acc = 0.0;
                if (Q_sub) {
                    for (int q = 0; q < s; ++q) {
                        acc += C_B[u + static_cast<std::size_t>(s_eig) * q] * Q_sub[q + static_cast<std::size_t>(s) * c];
                    }
                } else {
                    acc = C_B[u + static_cast<std::size_t>(s_eig) * c];
                }
                F(u, c) = s_inv * acc;
            }
        }
        const unsigned int svd_opts =
            (use_direct_eig ? static_cast<unsigned int>(Eigen::ComputeThinU) : 0u) |
            static_cast<unsigned int>(Eigen::ComputeFullV);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(F, svd_opts);
        const auto &svals = svd.singularValues();
        const bool svd_ok = (svals.size() >= k && R_FINITE(svals[0]) && svals[0] > 0.0);
        if (svd_ok) {
            const double s_floor = 1e-14 * svals[0];
            const auto &V_f = svd.matrixV();
            if (use_direct_eig) W_eig.resize(static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(k));
            for (int j = 0; j < k; ++j) {
                const double sj = svals[j];
                const double sig_j = (R_FINITE(sj) && sj > s_floor) ? sj : s_floor;
                for (int r = 0; r < k; ++r) {
                    P[r + static_cast<std::size_t>(k) * j] = V_f(r, j) / sig_j;
                }
                if (use_direct_eig) {
                    const auto &U_f = svd.matrixU();
                    const double ratio_j = sj / sig_j;
                    for (int u = 0; u < s_eig; ++u) {
                        const double d_u = std::sqrt(lam_reg[static_cast<std::size_t>(pair_a[static_cast<std::size_t>(u)])] *
                                                     lam_reg[static_cast<std::size_t>(pair_b[static_cast<std::size_t>(u)])]);
                        W_eig[u + static_cast<std::size_t>(s_eig) * j] = d_u * U_f(u, j) * ratio_j;
                    }
                }
            }
        } else {
            use_direct_eig = false;
            std::fill(P.begin(), P.end(), 0.0);
            for (int r = 0; r < k; ++r) P[r + static_cast<std::size_t>(k) * r] = 1.0;
        }
    }

    std::vector<double> g_hat(static_cast<std::size_t>(k));
    std::vector<double> H_hat(static_cast<std::size_t>(k) * static_cast<std::size_t>(k));
    double gh_norm_sq = 0.0;
    if (use_direct_eig && !W_eig.empty()) {
        std::vector<double> HW(static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(k));
        for (int j = 0; j < k; ++j) {
            double gacc = 0.0;
            for (int u = 0; u < s_eig; ++u) gacc += W_eig[u + static_cast<std::size_t>(s_eig) * j] * g_tilde_in[u];
            g_hat[static_cast<std::size_t>(j)] = gacc;
            gh_norm_sq += gacc * gacc;
            for (int u = 0; u < s_eig; ++u) {
                double hacc = 0.0;
                for (int v = 0; v < s_eig; ++v) {
                    hacc += H_tilde_in[u + static_cast<std::size_t>(s_eig) * v] * W_eig[v + static_cast<std::size_t>(s_eig) * j];
                }
                HW[u + static_cast<std::size_t>(s_eig) * j] = hacc;
            }
        }
        for (int c = 0; c < k; ++c) {
            for (int r = c; r < k; ++r) {
                double acc = 0.0;
                for (int u = 0; u < s_eig; ++u) {
                    acc += W_eig[u + static_cast<std::size_t>(s_eig) * r] * HW[u + static_cast<std::size_t>(s_eig) * c];
                }
                H_hat[r + static_cast<std::size_t>(k) * c] = acc;
                H_hat[c + static_cast<std::size_t>(k) * r] = acc;
            }
        }
    } else if (use_direct_eig && is_path_a && !d_eig_A.empty()) {
        for (int j = 0; j < k; ++j) {
            const double gacc = d_eig_A[static_cast<std::size_t>(j)] * g_tilde_in[j];
            g_hat[static_cast<std::size_t>(j)] = gacc;
            gh_norm_sq += gacc * gacc;
        }
        for (int c = 0; c < k; ++c) {
            for (int r = c; r < k; ++r) {
                const double acc = d_eig_A[static_cast<std::size_t>(r)] *
                                   H_tilde_in[r + static_cast<std::size_t>(s_eig) * c] *
                                   d_eig_A[static_cast<std::size_t>(c)];
                H_hat[r + static_cast<std::size_t>(k) * c] = acc;
                H_hat[c + static_cast<std::size_t>(k) * r] = acc;
            }
        }
    } else {
        std::vector<double> HP(static_cast<std::size_t>(k) * static_cast<std::size_t>(k));
        for (int j = 0; j < k; ++j) {
            double gacc = 0.0;
            for (int r = 0; r < k; ++r) gacc += P[r + static_cast<std::size_t>(k) * j] * g_sub[r];
            g_hat[static_cast<std::size_t>(j)] = gacc;
            gh_norm_sq += gacc * gacc;
            for (int r = 0; r < k; ++r) {
                double hacc = 0.0;
                for (int c = 0; c < k; ++c) {
                    hacc += H_sub[r + static_cast<std::size_t>(k) * c] * P[c + static_cast<std::size_t>(k) * j];
                }
                HP[r + static_cast<std::size_t>(k) * j] = hacc;
            }
        }
        for (int c = 0; c < k; ++c) {
            for (int r = c; r < k; ++r) {
                double acc = 0.0;
                for (int t = 0; t < k; ++t) {
                    acc += P[t + static_cast<std::size_t>(k) * r] * HP[t + static_cast<std::size_t>(k) * c];
                }
                H_hat[r + static_cast<std::size_t>(k) * c] = acc;
                H_hat[c + static_cast<std::size_t>(k) * r] = acc;
            }
        }
    }
    const double gh_norm = std::sqrt(gh_norm_sq);

    if (grad_dir_out) {
        for (int r = 0; r < k; ++r) {
            double acc = 0.0;
            for (int j = 0; j < k; ++j) acc += P[r + static_cast<std::size_t>(k) * j] * g_hat[static_cast<std::size_t>(j)];
            grad_dir_out[r] = acc;
        }
    }
    if (H_scale_out) {
        double max_hd = 1.0;
        for (int r = 0; r < k; ++r) max_hd = std::max(max_hd, std::abs(H_hat[r + static_cast<std::size_t>(k) * r]));
        *H_scale_out = std::max(gh_norm / 0.5, max_hd);
    }

    std::vector<double> H_hat_inv(static_cast<std::size_t>(k) * static_cast<std::size_t>(k));
    std::vector<double> Delta_hat(static_cast<std::size_t>(k));
    bool solved_raw = false;
    if (solver.solve_inv(H_hat.data(), H_hat_inv.data(), k)) {
        double asc = 0.0, norm_sq = 0.0;
        bool fin_ok = true;
        for (int r = 0; r < k; ++r) {
            double st = 0.0;
            for (int c = 0; c < k; ++c) st += H_hat_inv[r + static_cast<std::size_t>(k) * c] * g_hat[static_cast<std::size_t>(c)];
            if (!R_FINITE(st)) { fin_ok = false; break; }
            Delta_hat[static_cast<std::size_t>(r)] = st;
            asc += g_hat[static_cast<std::size_t>(r)] * st;
            norm_sq += st * st;
        }
        const double raw_lim = (k > 6) ? (1.5 * std::sqrt(static_cast<double>(k) / 6.0)) : 1.5;
        if (fin_ok && asc > 0.0 && std::sqrt(norm_sq) <= raw_lim) solved_raw = true;
    }

    if (!solved_raw) {
        if (used_reg_out) *used_reg_out = 1;
        bool reg_ok = false;
        const double sig_lmin = std::max(evals[0], 1e-12);
        const bool use_spec_mod = (k > 6 || evals[m_s - 1] > 100.0 * sig_lmin);
        if (use_spec_mod) {
            std::vector<double> ev_H(static_cast<std::size_t>(k));
            std::vector<double> U_H(static_cast<std::size_t>(k) * static_cast<std::size_t>(k));
            if (cr_sigma_eig(k, H_hat.data(), true, ev_H.data(), U_H.data())) {
                std::vector<double> d_eig_H(static_cast<std::size_t>(k));
                double norm_sq = 0.0, asc = 0.0;
                for (int j = 0; j < k; ++j) {
                    double gj = 0.0;
                    for (int r = 0; r < k; ++r) gj += U_H[r + static_cast<std::size_t>(k) * j] * g_hat[static_cast<std::size_t>(r)];
                    double denom_j = std::max({std::abs(ev_H[static_cast<std::size_t>(j)]), std::abs(gj) / 0.60, 1e-12});
                    const double dj = gj / denom_j;
                    d_eig_H[static_cast<std::size_t>(j)] = dj;
                    norm_sq += dj * dj;
                    asc += gj * dj;
                }
                if (R_FINITE(norm_sq) && asc > 0.0) {
                    const double norm_hat = std::sqrt(norm_sq);
                    const double max_sc = (k > 6) ? (0.60 * std::sqrt(static_cast<double>(k)))
                                                  : (0.52 * std::sqrt(static_cast<double>(k)));
                    if (norm_hat > max_sc && norm_hat > 0.0) {
                        const double sc = max_sc / norm_hat;
                        for (int j = 0; j < k; ++j) d_eig_H[static_cast<std::size_t>(j)] *= sc;
                    }
                    for (int r = 0; r < k; ++r) {
                        double acc = 0.0;
                        for (int j = 0; j < k; ++j) {
                            acc += U_H[r + static_cast<std::size_t>(k) * j] * d_eig_H[static_cast<std::size_t>(j)];
                        }
                        Delta_hat[static_cast<std::size_t>(r)] = acc;
                    }
                    reg_ok = true;
                }
            }
        } else {
            std::vector<double> diag_scale(static_cast<std::size_t>(k));
            for (int r = 0; r < k; ++r) {
                diag_scale[static_cast<std::size_t>(r)] =
                    std::abs(H_hat[r + static_cast<std::size_t>(k) * r]) +
                    std::abs(g_hat[static_cast<std::size_t>(r)]) / 0.5 + 1e-12;
            }
            std::vector<double> H_reg(static_cast<std::size_t>(k) * static_cast<std::size_t>(k));
            double mult = 1e-4;
            for (int attempt = 0; attempt < 20 && !reg_ok; ++attempt) {
                std::copy_n(H_hat.data(), static_cast<std::size_t>(k) * static_cast<std::size_t>(k), H_reg.data());
                for (int r = 0; r < k; ++r) {
                    H_reg[r + static_cast<std::size_t>(k) * r] += mult * diag_scale[static_cast<std::size_t>(r)];
                }
                if (solver.solve_inv(H_reg.data(), H_hat_inv.data(), k)) {
                    double asc = 0.0, norm_sq = 0.0;
                    bool fin_ok = true;
                    for (int r = 0; r < k; ++r) {
                        double st = 0.0;
                        for (int c = 0; c < k; ++c) {
                            st += H_hat_inv[r + static_cast<std::size_t>(k) * c] * g_hat[static_cast<std::size_t>(c)];
                        }
                        if (!R_FINITE(st)) { fin_ok = false; break; }
                        Delta_hat[static_cast<std::size_t>(r)] = st;
                        asc += g_hat[static_cast<std::size_t>(r)] * st;
                        norm_sq += st * st;
                    }
                    const double norm_hat = std::sqrt(norm_sq);
                    if (fin_ok && asc > 0.0) {
                        if (norm_hat <= 0.75) {
                            reg_ok = true;
                        } else if ((mult >= 0.25 || norm_hat <= 2.5) && norm_hat > 0.0) {
                            const double sc = 0.75 / norm_hat;
                            for (int r = 0; r < k; ++r) Delta_hat[static_cast<std::size_t>(r)] *= sc;
                            reg_ok = true;
                        }
                    }
                }
                mult *= 4.0;
            }
        }
        if (!reg_ok) {
            const double gdiv = (gh_norm > 0.5) ? (gh_norm / 0.5) : 1.0;
            for (int r = 0; r < k; ++r) Delta_hat[static_cast<std::size_t>(r)] = g_hat[static_cast<std::size_t>(r)] / gdiv;
        }
    }

    for (int r = 0; r < k; ++r) {
        double acc = 0.0;
        for (int j = 0; j < k; ++j) acc += P[r + static_cast<std::size_t>(k) * j] * Delta_hat[static_cast<std::size_t>(j)];
        step_out[r] = acc;
    }
}

bool cr_project_v_nullspace(int m_s, int n, const double *theta_mat, double *v_vec) {
    if (m_s <= 1 || n <= 0) return false;
    std::vector<double> ev(static_cast<std::size_t>(m_s));
    std::vector<double> V(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
    if (!cr_sigma_eig(m_s, theta_mat, true, ev.data(), V.data())) return false;
    const double act_band = cr_compute_act_band(m_s, true, ev.data());
    if (ev[0] > act_band) return false;

    std::vector<double> Sinv(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
    for (int c = 0; c < m_s; ++c) {
        for (int r = c; r < m_s; ++r) {
            double acc = 0.0;
            for (int a = 0; a < m_s; ++a) {
                const double lam = std::max(ev[static_cast<std::size_t>(a)], kCrThetaMin);
                acc += (V[r + static_cast<std::size_t>(m_s) * a] * V[c + static_cast<std::size_t>(m_s) * a]) / lam;
            }
            Sinv[r + static_cast<std::size_t>(m_s) * c] = acc;
            Sinv[c + static_cast<std::size_t>(m_s) * r] = acc;
        }
    }
    double vqv = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int c1 = 0; c1 < m_s; ++c1) {
            const double vc1 = v_vec[j + static_cast<std::size_t>(n) * c1];
            for (int c2 = 0; c2 < m_s; ++c2) {
                vqv += vc1 * Sinv[c1 + static_cast<std::size_t>(m_s) * c2] * v_vec[j + static_cast<std::size_t>(n) * c2];
            }
        }
    }
    if (R_FINITE(vqv) && vqv <= 1e4) return false;
    for (int a = 0; a < m_s && ev[static_cast<std::size_t>(a)] <= act_band; ++a) {
        for (int j = 0; j < n; ++j) {
            double dot = 0.0;
            for (int c = 0; c < m_s; ++c) dot += V[c + static_cast<std::size_t>(m_s) * a] * v_vec[j + static_cast<std::size_t>(n) * c];
            for (int c = 0; c < m_s; ++c) v_vec[j + static_cast<std::size_t>(n) * c] -= dot * V[c + static_cast<std::size_t>(m_s) * a];
        }
    }
    return true;
}

void cr_cov23_step(
    fhl::SchurSolver &solver,
    int cov_type, int m_s, int s, int iter, int damp_case1b, int exact_deriv,
    const double *theta_curr, const double *G_theta, const double *H_theta,
    const double *theta_step_in, int h_pd_ok, int pd_ok_in, double tol,
    int use_eig_precond, const double *g_tilde_in, const double *H_tilde_in,
    const double *eig_vals_in, const double *eig_vecs_in,
    double *theta_next_out, int *used_damped_out, int *boundary_kkt_out, int *kkt_ok_out
) {
    *used_damped_out = 0;
    *boundary_kkt_out = 0;
    *kkt_ok_out = 0;

    const std::size_t mm = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
    const int s_eig = (m_s * (m_s + 1)) / 2;
    std::vector<double> evals(static_cast<std::size_t>(m_s));
    std::vector<double> V(mm), V0(mm), M(mm), MV(mm), M_eig(mm);
    std::vector<double> theta_curr_vec(static_cast<std::size_t>(s)), theta_cand_vec(static_cast<std::size_t>(s));
    std::vector<double> theta_cand(mm), theta_base(mm), tmp_inv(mm);

    cr_mat_to_theta(cov_type, m_s, s, theta_curr, theta_curr_vec.data());
    cr_build_grad_mat(cov_type, m_s, s, G_theta, M.data());

    bool eig_ok = false;
    if (use_eig_precond && eig_vals_in && eig_vecs_in) {
        std::copy_n(eig_vals_in, m_s, evals.data());
        std::copy_n(eig_vecs_in, mm, V.data());
        eig_ok = true;
    } else {
        eig_ok = cr_sigma_eig(m_s, theta_curr, true, evals.data(), V.data());
    }
    if (eig_ok) std::copy_n(V.data(), mm, V0.data());

    const double act_band = cr_compute_act_band(m_s, eig_ok, evals.data());
    int n_cand_act = 0;
    if (eig_ok) {
        for (int a = 0; a < m_s; ++a) {
            if (evals[static_cast<std::size_t>(a)] <= act_band) ++n_cand_act;
        }
    }

    int n_act = 0;
    double lam_max_act = 0.0;
    bool basis_rotated = false;
    std::vector<double> mu_act_arr(static_cast<std::size_t>(std::max(1, m_s)), 0.0);
    std::vector<double> rayleigh_arr(static_cast<std::size_t>(std::max(1, m_s)));
    for (int a = 0; a < m_s; ++a) {
        rayleigh_arr[static_cast<std::size_t>(a)] = eig_ok ? evals[static_cast<std::size_t>(a)] : 1.0;
    }

    const bool need_meig = (eig_ok && (n_cand_act > 0 || (cov_type == 2 && m_s >= 3 && evals[0] <= 1e-4)));
    if (need_meig) {
        if (use_eig_precond && g_tilde_in && !(cov_type == 2 && m_s >= 3)) {
            int u = 0;
            for (int a = 0; a < m_s; ++a) {
                for (int b = a; b < m_s; ++b) {
                    const double val = (a == b) ? g_tilde_in[u] : (g_tilde_in[u] * kInvSqrt2);
                    M_eig[a + static_cast<std::size_t>(m_s) * b] = val;
                    M_eig[b + static_cast<std::size_t>(m_s) * a] = val;
                    ++u;
                }
            }
        } else {
            cr_small_mm(M.data(), V.data(), MV.data(), m_s);
            for (int c = 0; c < m_s; ++c) {
                for (int r = 0; r < m_s; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < m_s; ++k) {
                        acc += V[k + static_cast<std::size_t>(m_s) * r] * MV[k + static_cast<std::size_t>(m_s) * c];
                    }
                    M_eig[r + static_cast<std::size_t>(m_s) * c] = acc;
                }
            }
        }
        if (n_cand_act == 1) {
            lam_max_act = M_eig[0];
            mu_act_arr[0] = lam_max_act;
            rayleigh_arr[0] = evals[0];
            if (evals[0] <= kCrThetaMin + 1e-11) {
                if (lam_max_act <= tol) n_act = 1;
            } else {
                if (lam_max_act < -tol) n_act = 1;
            }
        } else if (n_cand_act > 1) {
            std::vector<double> M_AA(static_cast<std::size_t>(n_cand_act) * static_cast<std::size_t>(n_cand_act));
            std::vector<double> mu_A(static_cast<std::size_t>(n_cand_act));
            std::vector<double> U_A(static_cast<std::size_t>(n_cand_act) * static_cast<std::size_t>(n_cand_act));
            for (int c = 0; c < n_cand_act; ++c) {
                for (int r = 0; r < n_cand_act; ++r) {
                    M_AA[r + static_cast<std::size_t>(n_cand_act) * c] = M_eig[r + static_cast<std::size_t>(m_s) * c];
                }
            }
            if (cr_sigma_eig(n_cand_act, M_AA.data(), true, mu_A.data(), U_A.data())) {
                std::vector<double> V_rot(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(n_cand_act));
                for (int c = 0; c < n_cand_act; ++c) {
                    for (int r = 0; r < m_s; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < n_cand_act; ++k) {
                            acc += V[r + static_cast<std::size_t>(m_s) * k] * U_A[k + static_cast<std::size_t>(n_cand_act) * c];
                        }
                        V_rot[r + static_cast<std::size_t>(m_s) * c] = acc;
                    }
                }
                std::copy_n(V_rot.data(), static_cast<std::size_t>(m_s) * static_cast<std::size_t>(n_cand_act), V.data());
                basis_rotated = true;

                for (int r = 0; r < n_cand_act; ++r) {
                    for (int c = 0; c < n_cand_act; ++c) {
                        M_eig[r + static_cast<std::size_t>(m_s) * c] = (r == c) ? mu_A[static_cast<std::size_t>(r)] : 0.0;
                    }
                }
                if (n_cand_act < m_s) {
                    const int n_rem = m_s - n_cand_act;
                    std::vector<double> M_AF(static_cast<std::size_t>(n_cand_act) * static_cast<std::size_t>(n_rem));
                    for (int c = 0; c < n_rem; ++c) {
                        for (int r = 0; r < n_cand_act; ++r) {
                            double acc = 0.0;
                            for (int k = 0; k < n_cand_act; ++k) {
                                acc += U_A[k + static_cast<std::size_t>(n_cand_act) * r] *
                                       M_eig[k + static_cast<std::size_t>(m_s) * (n_cand_act + c)];
                            }
                            M_AF[r + static_cast<std::size_t>(n_cand_act) * c] = acc;
                        }
                    }
                    for (int c = 0; c < n_rem; ++c) {
                        for (int r = 0; r < n_cand_act; ++r) {
                            const double vaf = M_AF[r + static_cast<std::size_t>(n_cand_act) * c];
                            M_eig[r + static_cast<std::size_t>(m_s) * (n_cand_act + c)] = vaf;
                            M_eig[(n_cand_act + c) + static_cast<std::size_t>(m_s) * r] = vaf;
                        }
                    }
                }

                std::vector<int> is_act_cand(static_cast<std::size_t>(n_cand_act));
                std::vector<double> ray_cand(static_cast<std::size_t>(n_cand_act));
                for (int a = 0; a < n_cand_act; ++a) {
                    double ray = 0.0;
                    for (int c = 0; c < m_s; ++c) {
                        double sc = 0.0;
                        for (int r = 0; r < m_s; ++r) {
                            sc += theta_curr[r + static_cast<std::size_t>(m_s) * c] *
                                  V[r + static_cast<std::size_t>(m_s) * a];
                        }
                        ray += V[c + static_cast<std::size_t>(m_s) * a] * sc;
                    }
                    ray_cand[static_cast<std::size_t>(a)] = ray;
                    if (ray <= kCrThetaMin + 1e-11) {
                        is_act_cand[static_cast<std::size_t>(a)] = (mu_A[static_cast<std::size_t>(a)] <= tol) ? 1 : 0;
                    } else {
                        is_act_cand[static_cast<std::size_t>(a)] = (mu_A[static_cast<std::size_t>(a)] < -tol) ? 1 : 0;
                    }
                }
                std::vector<int> perm(static_cast<std::size_t>(n_cand_act));
                int pi = 0;
                for (int a = 0; a < n_cand_act; ++a) if (is_act_cand[static_cast<std::size_t>(a)]) perm[static_cast<std::size_t>(pi++)] = a;
                n_act = pi;
                for (int a = 0; a < n_cand_act; ++a) if (!is_act_cand[static_cast<std::size_t>(a)]) perm[static_cast<std::size_t>(pi++)] = a;
                bool need_perm = false;
                for (int a = 0; a < n_cand_act; ++a) {
                    if (perm[static_cast<std::size_t>(a)] != a) { need_perm = true; break; }
                }
                if (need_perm) {
                    std::vector<double> V_tmp(V.begin(), V.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(n_cand_act)));
                    std::vector<double> M_tmp(M_eig);
                    for (int a = 0; a < n_cand_act; ++a) {
                        const int pa = perm[static_cast<std::size_t>(a)];
                        std::copy_n(V_tmp.data() + static_cast<std::size_t>(m_s) * pa, m_s,
                                    V.data() + static_cast<std::size_t>(m_s) * a);
                        mu_act_arr[static_cast<std::size_t>(a)] = mu_A[static_cast<std::size_t>(pa)];
                        rayleigh_arr[static_cast<std::size_t>(a)] = ray_cand[static_cast<std::size_t>(pa)];
                        for (int b = 0; b < n_cand_act; ++b) {
                            M_eig[a + static_cast<std::size_t>(m_s) * b] =
                                M_tmp[pa + static_cast<std::size_t>(m_s) * perm[static_cast<std::size_t>(b)]];
                        }
                        for (int b = n_cand_act; b < m_s; ++b) {
                            const double val = M_tmp[pa + static_cast<std::size_t>(m_s) * b];
                            M_eig[a + static_cast<std::size_t>(m_s) * b] = val;
                            M_eig[b + static_cast<std::size_t>(m_s) * a] = val;
                        }
                    }
                } else {
                    for (int a = 0; a < n_cand_act; ++a) {
                        mu_act_arr[static_cast<std::size_t>(a)] = mu_A[static_cast<std::size_t>(a)];
                        rayleigh_arr[static_cast<std::size_t>(a)] = ray_cand[static_cast<std::size_t>(a)];
                    }
                }
                lam_max_act = (n_act > 0) ? mu_act_arr[static_cast<std::size_t>(n_act - 1)]
                                          : mu_A[static_cast<std::size_t>(n_cand_act - 1)];
                for (int a = 0; a < n_act; ++a) {
                    lam_max_act = std::max(lam_max_act, mu_act_arr[static_cast<std::size_t>(a)]);
                }
            } else {
                n_act = n_cand_act;
                lam_max_act = 1.0;
            }
        }
        if (cov_type == 2 && m_s >= 3 && n_act == n_cand_act) {
            for (int a = n_cand_act; a < m_s; ++a) {
                if (evals[static_cast<std::size_t>(a)] <= 1e-4 &&
                    M_eig[a + static_cast<std::size_t>(m_s) * a] < -tol) {
                    mu_act_arr[static_cast<std::size_t>(n_act)] = M_eig[a + static_cast<std::size_t>(m_s) * a];
                    rayleigh_arr[static_cast<std::size_t>(n_act)] = evals[static_cast<std::size_t>(a)];
                    if (n_act == 0 || mu_act_arr[static_cast<std::size_t>(n_act)] > lam_max_act) {
                        lam_max_act = mu_act_arr[static_cast<std::size_t>(n_act)];
                    }
                    ++n_act;
                } else {
                    break;
                }
            }
        }
    }

    if (n_act == 0 && pd_ok_in == 1) {
        cr_build_theta_cand(cov_type, m_s, s, theta_curr, theta_step_in, 1.0, theta_next_out);
        *used_damped_out = 0;
        return;
    }

    *used_damped_out = 1;

    // Case 1: Active spectral boundary on unstructured or 2x2 exchangeable -> Reduced-Tangent Newton
    if (n_act > 0 && ((cov_type == 3) || (cov_type == 2 && m_s == 2))) {
        std::vector<int> pair_a(static_cast<std::size_t>(s)), pair_b(static_cast<std::size_t>(s)), is_free(static_cast<std::size_t>(s));
        std::vector<double> J(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
        std::vector<double> B_list(static_cast<std::size_t>(s_eig) * mm);
        cr_build_eig_basis(m_s, V.data(), s, nullptr, pair_a.data(), pair_b.data(), B_list.data(), nullptr);

        int n_free = 0;
        for (int u_idx = 0; u_idx < s; ++u_idx) {
            is_free[static_cast<std::size_t>(u_idx)] = !(pair_a[static_cast<std::size_t>(u_idx)] < n_act &&
                                                          pair_b[static_cast<std::size_t>(u_idx)] < n_act) ? 1 : 0;
            if (is_free[static_cast<std::size_t>(u_idx)]) ++n_free;
            cr_mat_to_theta(cov_type, m_s, s, B_list.data() + static_cast<std::size_t>(u_idx) * mm,
                            J.data() + static_cast<std::size_t>(u_idx) * s);
        }
        if (n_free == 0) {
            std::copy_n(theta_curr, mm, theta_next_out);
            *boundary_kkt_out = 1;
            *kkt_ok_out = (lam_max_act <= tol) ? 1 : 0;
            return;
        }

        std::vector<double> g_tilde(static_cast<std::size_t>(s)), H_tilde(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
        if (use_eig_precond && g_tilde_in && H_tilde_in && s == s_eig) {
            if (!basis_rotated) {
                std::copy_n(g_tilde_in, s, g_tilde.data());
                std::copy_n(H_tilde_in, static_cast<std::size_t>(s) * static_cast<std::size_t>(s), H_tilde.data());
            } else {
                std::vector<double> B0_list(static_cast<std::size_t>(s_eig) * mm);
                std::vector<double> Q_U(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
                std::vector<double> HQ(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
                cr_build_eig_basis(m_s, V0.data(), s, nullptr, nullptr, nullptr, B0_list.data(), nullptr);
                for (int u = 0; u < s; ++u) {
                    for (int u0 = 0; u0 < s; ++u0) {
                        double dot = 0.0;
                        const double *b0 = B0_list.data() + static_cast<std::size_t>(u0) * mm;
                        const double *bu = B_list.data() + static_cast<std::size_t>(u) * mm;
                        for (std::size_t t = 0; t < mm; ++t) dot += b0[t] * bu[t];
                        Q_U[u0 + static_cast<std::size_t>(s) * u] = dot;
                    }
                }
                for (int u = 0; u < s; ++u) {
                    double gacc = 0.0;
                    for (int u0 = 0; u0 < s; ++u0) gacc += Q_U[u0 + static_cast<std::size_t>(s) * u] * g_tilde_in[u0];
                    g_tilde[static_cast<std::size_t>(u)] = gacc;
                    for (int r = 0; r < s; ++r) {
                        double hacc = 0.0;
                        for (int u0 = 0; u0 < s; ++u0) {
                            hacc += H_tilde_in[r + static_cast<std::size_t>(s) * u0] * Q_U[u0 + static_cast<std::size_t>(s) * u];
                        }
                        HQ[r + static_cast<std::size_t>(s) * u] = hacc;
                    }
                }
                for (int u2 = 0; u2 < s; ++u2) {
                    for (int u1 = 0; u1 < s; ++u1) {
                        double acc = 0.0;
                        for (int u0 = 0; u0 < s; ++u0) acc += Q_U[u0 + static_cast<std::size_t>(s) * u1] * HQ[u0 + static_cast<std::size_t>(s) * u2];
                        H_tilde[u1 + static_cast<std::size_t>(s) * u2] = acc;
                    }
                }
            }
        } else {
            std::vector<double> HJ(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
            for (int u = 0; u < s; ++u) {
                double gacc = 0.0;
                for (int q = 0; q < s; ++q) gacc += J[q + static_cast<std::size_t>(u) * s] * G_theta[q];
                g_tilde[static_cast<std::size_t>(u)] = gacc;
                for (int r = 0; r < s; ++r) {
                    double hacc = 0.0;
                    for (int q = 0; q < s; ++q) hacc += H_theta[r + static_cast<std::size_t>(s) * q] * J[q + static_cast<std::size_t>(u) * s];
                    HJ[r + static_cast<std::size_t>(u) * s] = hacc;
                }
            }
            for (int u2 = 0; u2 < s; ++u2) {
                for (int u1 = 0; u1 < s; ++u1) {
                    double acc = 0.0;
                    for (int q = 0; q < s; ++q) acc += J[q + static_cast<std::size_t>(u1) * s] * HJ[q + static_cast<std::size_t>(u2) * s];
                    H_tilde[u1 + static_cast<std::size_t>(s) * u2] = acc;
                }
            }
        }

        std::vector<int> free_idx(static_cast<std::size_t>(n_free));
        int fi = 0;
        for (int u = 0; u < s; ++u) if (is_free[static_cast<std::size_t>(u)]) free_idx[static_cast<std::size_t>(fi++)] = u;
        std::vector<double> g_F(static_cast<std::size_t>(n_free));
        std::vector<double> H_FF(static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free));
        std::vector<double> delta_F(static_cast<std::size_t>(n_free));
        double tan_norm_sq = 0.0;
        for (int r = 0; r < n_free; ++r) {
            const int ur = free_idx[static_cast<std::size_t>(r)];
            g_F[static_cast<std::size_t>(r)] = g_tilde[static_cast<std::size_t>(ur)];
            tan_norm_sq += g_F[static_cast<std::size_t>(r)] * g_F[static_cast<std::size_t>(r)];
            for (int c = 0; c < n_free; ++c) {
                const int uc = free_idx[static_cast<std::size_t>(c)];
                double val = H_tilde[ur + static_cast<std::size_t>(s) * uc];
                if (r == c && pair_a[static_cast<std::size_t>(ur)] < n_act && pair_b[static_cast<std::size_t>(ur)] >= n_act) {
                    const int a_i = pair_a[static_cast<std::size_t>(ur)];
                    const int b_i = pair_b[static_cast<std::size_t>(ur)];
                    const double g_aa = M_eig[a_i + static_cast<std::size_t>(m_s) * a_i];
                    const double lam_bi = (b_i < n_cand_act) ? rayleigh_arr[static_cast<std::size_t>(b_i)] : evals[static_cast<std::size_t>(b_i)];
                    const double dlam = lam_bi - rayleigh_arr[static_cast<std::size_t>(a_i)];
                    if (g_aa < 0.0 && dlam > 1e-12) val += (-g_aa) / dlam;
                }
                H_FF[r + static_cast<std::size_t>(n_free) * c] = val;
            }
        }
        const double tan_grad_norm = std::sqrt(tan_norm_sq);
        const bool use_riem_c1 = (eig_ok && evals[static_cast<std::size_t>(m_s - 1)] > 10.0);
        std::vector<double> mode_scale_c1, riem_grad_F_c1;
        double riem_hscale_c1 = 1.0;
        if (use_riem_c1) {
            mode_scale_c1.resize(static_cast<std::size_t>(n_free));
            riem_grad_F_c1.resize(static_cast<std::size_t>(n_free));
            for (int r = 0; r < n_free; ++r) {
                const int ur = free_idx[static_cast<std::size_t>(r)];
                double la = (pair_a[static_cast<std::size_t>(ur)] < n_cand_act)
                    ? rayleigh_arr[static_cast<std::size_t>(pair_a[static_cast<std::size_t>(ur)])]
                    : evals[static_cast<std::size_t>(pair_a[static_cast<std::size_t>(ur)])];
                double lb = (pair_b[static_cast<std::size_t>(ur)] < n_cand_act)
                    ? rayleigh_arr[static_cast<std::size_t>(pair_b[static_cast<std::size_t>(ur)])]
                    : evals[static_cast<std::size_t>(pair_b[static_cast<std::size_t>(ur)])];
                const double fa = (pair_a[static_cast<std::size_t>(ur)] < n_act) ? 1.0 : 1e-4;
                const double fb = (pair_b[static_cast<std::size_t>(ur)] < n_act) ? 1.0 : 1e-4;
                la = std::max(la, fa);
                lb = std::max(lb, fb);
                mode_scale_c1[static_cast<std::size_t>(r)] = std::sqrt(la * lb);
            }
            std::vector<double> g_hat_c1(static_cast<std::size_t>(n_free));
            std::vector<double> H_hat_c1(static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free));
            std::vector<double> H_hat_inv_c1(static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free));
            std::vector<double> Delta_hat_c1(static_cast<std::size_t>(n_free));
            double gh_norm_sq_c1 = 0.0, max_hd_c1 = 1.0;
            for (int r = 0; r < n_free; ++r) {
                g_hat_c1[static_cast<std::size_t>(r)] = mode_scale_c1[static_cast<std::size_t>(r)] * g_F[static_cast<std::size_t>(r)];
                gh_norm_sq_c1 += g_hat_c1[static_cast<std::size_t>(r)] * g_hat_c1[static_cast<std::size_t>(r)];
                riem_grad_F_c1[static_cast<std::size_t>(r)] =
                    mode_scale_c1[static_cast<std::size_t>(r)] * mode_scale_c1[static_cast<std::size_t>(r)] * g_F[static_cast<std::size_t>(r)];
                for (int c = r; c < n_free; ++c) {
                    const double vhc = 0.5 * (H_FF[r + static_cast<std::size_t>(n_free) * c] +
                                              H_FF[c + static_cast<std::size_t>(n_free) * r]);
                    const double scaled_v = mode_scale_c1[static_cast<std::size_t>(r)] * vhc * mode_scale_c1[static_cast<std::size_t>(c)];
                    H_hat_c1[r + static_cast<std::size_t>(n_free) * c] = scaled_v;
                    H_hat_c1[c + static_cast<std::size_t>(n_free) * r] = scaled_v;
                }
                max_hd_c1 = std::max(max_hd_c1, std::abs(H_hat_c1[r + static_cast<std::size_t>(n_free) * r]));
            }
            const double gh_norm_c1 = std::sqrt(gh_norm_sq_c1);
            riem_hscale_c1 = std::max(gh_norm_c1 / 0.5, max_hd_c1);
            bool solved_raw_c1 = false;
            if (solver.solve_inv(H_hat_c1.data(), H_hat_inv_c1.data(), n_free)) {
                double asc = 0.0, norm_sq = 0.0;
                bool fin_ok = true;
                for (int r = 0; r < n_free; ++r) {
                    double st = 0.0;
                    for (int c = 0; c < n_free; ++c) {
                        st += H_hat_inv_c1[r + static_cast<std::size_t>(n_free) * c] * g_hat_c1[static_cast<std::size_t>(c)];
                    }
                    if (!R_FINITE(st)) { fin_ok = false; break; }
                    Delta_hat_c1[static_cast<std::size_t>(r)] = st;
                    asc += g_hat_c1[static_cast<std::size_t>(r)] * st;
                    norm_sq += st * st;
                }
                const double raw_lim_c1 = (n_free > 6) ? (1.5 * std::sqrt(static_cast<double>(n_free) / 6.0)) : 1.5;
                if (fin_ok && asc > 0.0 && std::sqrt(norm_sq) <= raw_lim_c1) solved_raw_c1 = true;
            }
            if (!solved_raw_c1) {
                bool reg_ok = false;
                const double sig_lmin_c1 = std::max(evals[0], 1e-12);
                const bool use_spec_mod_c1 = (n_free > 6 || evals[static_cast<std::size_t>(m_s - 1)] > 100.0 * sig_lmin_c1);
                if (use_spec_mod_c1) {
                    std::vector<double> ev_H1(static_cast<std::size_t>(n_free));
                    std::vector<double> U_H1(static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free));
                    if (cr_sigma_eig(n_free, H_hat_c1.data(), true, ev_H1.data(), U_H1.data())) {
                        std::vector<double> d_eig_H1(static_cast<std::size_t>(n_free));
                        double norm_sq = 0.0, asc = 0.0;
                        for (int j = 0; j < n_free; ++j) {
                            double gj = 0.0;
                            for (int r = 0; r < n_free; ++r) {
                                gj += U_H1[r + static_cast<std::size_t>(n_free) * j] * g_hat_c1[static_cast<std::size_t>(r)];
                            }
                            const double denom_j = std::max({std::abs(ev_H1[static_cast<std::size_t>(j)]), std::abs(gj) / 0.60, 1e-12});
                            const double dj = gj / denom_j;
                            d_eig_H1[static_cast<std::size_t>(j)] = dj;
                            norm_sq += dj * dj;
                            asc += gj * dj;
                        }
                        if (R_FINITE(norm_sq) && asc > 0.0) {
                            const double norm_hat = std::sqrt(norm_sq);
                            const double max_sc = (n_free > 6) ? (0.60 * std::sqrt(static_cast<double>(n_free)))
                                                               : (0.52 * std::sqrt(static_cast<double>(n_free)));
                            if (norm_hat > max_sc && norm_hat > 0.0) {
                                const double sc = max_sc / norm_hat;
                                for (int j = 0; j < n_free; ++j) d_eig_H1[static_cast<std::size_t>(j)] *= sc;
                            }
                            for (int r = 0; r < n_free; ++r) {
                                double acc = 0.0;
                                for (int j = 0; j < n_free; ++j) {
                                    acc += U_H1[r + static_cast<std::size_t>(n_free) * j] * d_eig_H1[static_cast<std::size_t>(j)];
                                }
                                Delta_hat_c1[static_cast<std::size_t>(r)] = acc;
                            }
                            reg_ok = true;
                        }
                    }
                } else {
                    std::vector<double> diag_sc_c1(static_cast<std::size_t>(n_free));
                    for (int r = 0; r < n_free; ++r) {
                        diag_sc_c1[static_cast<std::size_t>(r)] =
                            std::abs(H_hat_c1[r + static_cast<std::size_t>(n_free) * r]) +
                            std::abs(g_hat_c1[static_cast<std::size_t>(r)]) / 0.5 + 1e-12;
                    }
                    std::vector<double> H_reg_c1(static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free));
                    double mult = 1e-4;
                    for (int attempt = 0; attempt < 20 && !reg_ok; ++attempt) {
                        std::copy_n(H_hat_c1.data(), static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free), H_reg_c1.data());
                        for (int r = 0; r < n_free; ++r) {
                            H_reg_c1[r + static_cast<std::size_t>(n_free) * r] += mult * diag_sc_c1[static_cast<std::size_t>(r)];
                        }
                        if (solver.solve_inv(H_reg_c1.data(), H_hat_inv_c1.data(), n_free)) {
                            double asc = 0.0, norm_sq = 0.0;
                            bool fin_ok = true;
                            for (int r = 0; r < n_free; ++r) {
                                double st = 0.0;
                                for (int c = 0; c < n_free; ++c) {
                                    st += H_hat_inv_c1[r + static_cast<std::size_t>(n_free) * c] * g_hat_c1[static_cast<std::size_t>(c)];
                                }
                                if (!R_FINITE(st)) { fin_ok = false; break; }
                                Delta_hat_c1[static_cast<std::size_t>(r)] = st;
                                asc += g_hat_c1[static_cast<std::size_t>(r)] * st;
                                norm_sq += st * st;
                            }
                            const double norm_hat = std::sqrt(norm_sq);
                            if (fin_ok && asc > 0.0) {
                                if (norm_hat <= 0.75) {
                                    reg_ok = true;
                                } else if ((mult >= 0.25 || norm_hat <= 2.5) && norm_hat > 0.0) {
                                    const double sc = 0.75 / norm_hat;
                                    for (int r = 0; r < n_free; ++r) Delta_hat_c1[static_cast<std::size_t>(r)] *= sc;
                                    reg_ok = true;
                                }
                            }
                        }
                        mult *= 4.0;
                    }
                }
                if (!reg_ok) {
                    const double gdiv = (gh_norm_c1 > 0.5) ? (gh_norm_c1 / 0.5) : 1.0;
                    for (int r = 0; r < n_free; ++r) Delta_hat_c1[static_cast<std::size_t>(r)] = g_hat_c1[static_cast<std::size_t>(r)] / gdiv;
                }
            }
            for (int r = 0; r < n_free; ++r) {
                delta_F[static_cast<std::size_t>(r)] = mode_scale_c1[static_cast<std::size_t>(r)] * Delta_hat_c1[static_cast<std::size_t>(r)];
            }
        } else {
            cr_solve_ridge_sym(solver, H_FF.data(), g_F.data(), n_free, nullptr, delta_F.data());
        }

        std::vector<double> delta_tan(static_cast<std::size_t>(s));
        double max_tan_step = 0.0;
        for (int q = 0; q < s; ++q) {
            double acc = 0.0;
            for (int r = 0; r < n_free; ++r) {
                acc += J[q + static_cast<std::size_t>(free_idx[static_cast<std::size_t>(r)]) * s] * delta_F[static_cast<std::size_t>(r)];
            }
            delta_tan[static_cast<std::size_t>(q)] = acc;
            max_tan_step = std::max(max_tan_step, std::abs(acc));
        }

        std::copy_n(theta_curr, mm, theta_base.data());
        bool snapped = false;
        for (int a = 0; a < n_act; ++a) {
            const double lam_a = rayleigh_arr[static_cast<std::size_t>(a)];
            if (lam_a > kCrThetaMin + 1e-11 && mu_act_arr[static_cast<std::size_t>(a)] < -tol) {
                const double shift = lam_a - kCrThetaMin;
                for (int c = 0; c < m_s; ++c) {
                    for (int r = 0; r < m_s; ++r) {
                        theta_base[r + static_cast<std::size_t>(m_s) * c] -=
                            shift * V[r + static_cast<std::size_t>(m_s) * a] * V[c + static_cast<std::size_t>(m_s) * a];
                    }
                }
                snapped = true;
            }
        }
        if (snapped) {
            if (cov_type == 2) cr_enforce_exch_struct(m_s, theta_base.data());
            cr_project_cov23_pd(cov_type, m_s, theta_base.data(), kCrThetaMin);
            double snap_diff = 0.0;
            for (std::size_t i = 0; i < mm; ++i) snap_diff = std::max(snap_diff, std::abs(theta_base[i] - theta_curr[i]));
            if (snap_diff <= 1e-14) snapped = false;
        }

        bool accepted = false;
        std::vector<double> dq_F(static_cast<std::size_t>(n_free)), ev_raw(static_cast<std::size_t>(m_s));
        double step_scale = (!use_riem_c1 && damp_case1b) ? ((iter > 60) ? 0.25 : 0.5) : 1.0;
        for (int hs = 0; hs < 16; ++hs) {
            cr_build_theta_cand(cov_type, m_s, s, theta_base.data(), delta_tan.data(), step_scale, theta_cand.data());
            bool cross_cone = false;
            if (use_riem_c1) {
                if (!cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr)) {
                    cross_cone = true;
                } else {
                    if (hs < 12 && ev_raw[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax) cross_cone = true;
                    if (!cross_cone && n_act < m_s && hs < (evals[static_cast<std::size_t>(n_act)] > 1.0 ? 14 : 4) &&
                        evals[static_cast<std::size_t>(n_act)] > act_band &&
                        ev_raw[static_cast<std::size_t>(n_act)] < 0.2 * evals[static_cast<std::size_t>(n_act)]) {
                        cross_cone = true;
                    }
                }
            } else if (hs < 10 && n_act < m_s && evals[static_cast<std::size_t>(n_act)] > act_band &&
                       cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr)) {
                if (ev_raw[static_cast<std::size_t>(n_act)] < 0.2 * evals[static_cast<std::size_t>(n_act)]) cross_cone = true;
            }
            bool proj_ok = false;
            if (!cross_cone) {
                if (use_riem_c1 && hs >= 12) {
                    proj_ok = cr_project_cov23_box(cov_type, m_s, theta_cand.data(), kCrThetaMin, kCrThetaMax);
                } else {
                    proj_ok = cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin);
                    if (proj_ok && use_riem_c1) {
                        if (!cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr) ||
                            ev_raw[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax) {
                            proj_ok = false;
                        }
                    }
                }
            }
            if (!cross_cone && proj_ok && solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                double asc = 0.0, max_d = 0.0;
                for (int q = 0; q < s; ++q) {
                    const double dq = theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)];
                    asc += G_theta[q] * dq;
                    max_d = std::max(max_d, std::abs(dq));
                }
                double g_dq = 0.0, dq_H_dq = 0.0;
                for (int r = 0; r < n_free; ++r) {
                    const double *bu = B_list.data() + static_cast<std::size_t>(free_idx[static_cast<std::size_t>(r)]) * mm;
                    double fdot = 0.0;
                    for (std::size_t t = 0; t < mm; ++t) fdot += bu[t] * (theta_cand[t] - theta_curr[t]);
                    dq_F[static_cast<std::size_t>(r)] = fdot;
                }
                for (int r = 0; r < n_free; ++r) {
                    g_dq += g_F[static_cast<std::size_t>(r)] * dq_F[static_cast<std::size_t>(r)];
                    double hr = 0.0;
                    for (int c = 0; c < n_free; ++c) {
                        hr += H_FF[r + static_cast<std::size_t>(n_free) * c] * dq_F[static_cast<std::size_t>(c)];
                    }
                    dq_H_dq += dq_F[static_cast<std::size_t>(r)] * hr;
                }
                const double q_gain = g_dq - 0.5 * dq_H_dq;
                if (((snapped ? (asc > 0.0) : (g_dq > 0.0)) && q_gain > 0.0) ||
                    (tan_grad_norm <= tol && (max_tan_step < tol || max_d < 0.1 * tol))) {
                    std::copy_n(theta_cand.data(), mm, theta_next_out);
                    accepted = true;
                    break;
                }
            }
            step_scale *= 0.5;
        }
        if (!accepted) {
            std::vector<double> g_tan(static_cast<std::size_t>(s));
            const double *g_use = use_riem_c1 ? riem_grad_F_c1.data() : g_F.data();
            for (int q = 0; q < s; ++q) {
                double acc = 0.0;
                for (int r = 0; r < n_free; ++r) {
                    acc += J[q + static_cast<std::size_t>(free_idx[static_cast<std::size_t>(r)]) * s] * g_use[r];
                }
                g_tan[static_cast<std::size_t>(q)] = acc;
            }
            double gamma = 1.0;
            if (use_riem_c1) {
                gamma = 1.0 / riem_hscale_c1;
            } else {
                double h_scale = std::max(tan_grad_norm, 1.0);
                for (int r = 0; r < n_free; ++r) {
                    h_scale = std::max(h_scale, std::abs(H_FF[r + static_cast<std::size_t>(n_free) * r]));
                }
                gamma = 1.0 / h_scale;
            }
            for (int hs = 0; hs < 40; ++hs) {
                cr_build_theta_cand(cov_type, m_s, s, theta_base.data(), g_tan.data(), gamma, theta_cand.data());
                bool proj_ok = false;
                if (use_riem_c1 && hs >= 35) {
                    proj_ok = cr_project_cov23_box(cov_type, m_s, theta_cand.data(), kCrThetaMin, kCrThetaMax);
                } else {
                    proj_ok = cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin);
                    if (proj_ok && use_riem_c1) {
                        if (!cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr) ||
                            ev_raw[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax) {
                            proj_ok = false;
                        }
                    }
                }
                if (proj_ok && solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                    cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                    double asc = 0.0;
                    if (snapped) {
                        for (int q = 0; q < s; ++q) {
                            asc += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                        }
                    } else {
                        for (int r = 0; r < n_free; ++r) {
                            const double *bu = B_list.data() + static_cast<std::size_t>(free_idx[static_cast<std::size_t>(r)]) * mm;
                            double fdot = 0.0;
                            for (std::size_t t = 0; t < mm; ++t) fdot += bu[t] * (theta_cand[t] - theta_curr[t]);
                            asc += g_F[static_cast<std::size_t>(r)] * fdot;
                        }
                    }
                    if (asc > 0.0) {
                        std::copy_n(theta_cand.data(), mm, theta_next_out);
                        accepted = true;
                        break;
                    }
                }
                gamma *= 0.5;
            }
        }
        if (!accepted) std::copy_n(theta_curr, mm, theta_next_out);

        double step_diff = 0.0;
        for (std::size_t i = 0; i < mm; ++i) step_diff = std::max(step_diff, std::abs(theta_next_out[i] - theta_curr[i]));
        double lam_next = 0.0;
        if (cr_sigma_min_eig(m_s, theta_next_out, lam_next) && lam_next <= kCrThetaMin + 1e-11) {
            *boundary_kkt_out = 1;
            if (step_diff < tol && lam_max_act <= tol && tan_grad_norm <= tol) *kkt_ok_out = 1;
        }
        return;
    }

    // Case 1b: Active spectral boundary on exchangeable m_s >= 3
    if (n_act > 0 && cov_type == 2 && m_s >= 3) {
        std::vector<double> A_con(static_cast<std::size_t>(s) * static_cast<std::size_t>(s), 0.0);
        std::vector<double> c_vec(static_cast<std::size_t>(s));
        for (int a = 0; a < n_act; ++a) {
            for (int b = a; b < n_act; ++b) {
                double sa = 0.0, sb = 0.0, dot_ab = 0.0;
                for (int r = 0; r < m_s; ++r) {
                    const double vra = V[r + static_cast<std::size_t>(m_s) * a];
                    const double vrb = V[r + static_cast<std::size_t>(m_s) * b];
                    c_vec[static_cast<std::size_t>(r)] = vra * vrb;
                    sa += vra; sb += vrb; dot_ab += vra * vrb;
                }
                c_vec[static_cast<std::size_t>(s - 1)] = sa * sb - dot_ab;
                for (int c = 0; c < s; ++c) {
                    for (int r = 0; r < s; ++r) {
                        A_con[r + static_cast<std::size_t>(s) * c] +=
                            c_vec[static_cast<std::size_t>(r)] * c_vec[static_cast<std::size_t>(c)];
                    }
                }
            }
        }
        std::vector<double> evals_A(static_cast<std::size_t>(s));
        std::vector<double> Q_A(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
        if (cr_sigma_eig(s, A_con.data(), true, evals_A.data(), Q_A.data())) {
            const double max_ev_A = std::max(evals_A[static_cast<std::size_t>(s - 1)], 1.0);
            int n_free = 0;
            for (int u = 0; u < s; ++u) {
                if (evals_A[static_cast<std::size_t>(u)] <= 1e-12 * max_ev_A) ++n_free;
            }
            if (n_free == 0) {
                std::copy_n(theta_curr, mm, theta_base.data());
                bool snapped0 = false;
                if (n_act == m_s) {
                    bool all_want_floor = true;
                    for (int a = 0; a < m_s; ++a) {
                        if (mu_act_arr[static_cast<std::size_t>(a)] > tol) { all_want_floor = false; break; }
                    }
                    if (all_want_floor && evals[static_cast<std::size_t>(m_s - 1)] > kCrThetaMin + 1e-11) {
                        std::fill_n(theta_base.data(), mm, 0.0);
                        for (int c = 0; c < m_s; ++c) theta_base[c + static_cast<std::size_t>(m_s) * c] = kCrThetaMin;
                        snapped0 = true;
                    }
                } else {
                    for (int a = 0; a < n_act; ++a) {
                        const double lam_a = rayleigh_arr[static_cast<std::size_t>(a)];
                        if (lam_a > kCrThetaMin + 1e-11 && mu_act_arr[static_cast<std::size_t>(a)] < -tol) {
                            const double shift = lam_a - kCrThetaMin;
                            for (int c = 0; c < m_s; ++c) {
                                for (int r = 0; r < m_s; ++r) {
                                    theta_base[r + static_cast<std::size_t>(m_s) * c] -=
                                        shift * V[r + static_cast<std::size_t>(m_s) * a] * V[c + static_cast<std::size_t>(m_s) * a];
                                }
                            }
                            snapped0 = true;
                        }
                    }
                    if (snapped0) {
                        cr_enforce_exch_struct(m_s, theta_base.data());
                        cr_project_cov23_pd(cov_type, m_s, theta_base.data(), kCrThetaMin);
                    }
                }
                if (snapped0) {
                    cr_mat_to_theta(cov_type, m_s, s, theta_base.data(), theta_cand_vec.data());
                    double asc0 = 0.0, sdiff0 = 0.0;
                    for (int q = 0; q < s; ++q) {
                        asc0 += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                    }
                    for (std::size_t i = 0; i < mm; ++i) sdiff0 = std::max(sdiff0, std::abs(theta_base[i] - theta_curr[i]));
                    if (sdiff0 >= tol && asc0 > 0.0 && solver.solve_inv(theta_base.data(), tmp_inv.data(), m_s)) {
                        std::copy_n(theta_base.data(), mm, theta_next_out);
                        *boundary_kkt_out = 1;
                        *kkt_ok_out = 0;
                        return;
                    }
                }
                std::copy_n(theta_curr, mm, theta_next_out);
                *boundary_kkt_out = 1;
                *kkt_ok_out = (lam_max_act <= tol) ? 1 : 0;
                return;
            }

            std::vector<double> g_F(static_cast<std::size_t>(n_free));
            std::vector<double> H_FF(static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free));
            std::vector<double> HQ(static_cast<std::size_t>(s) * static_cast<std::size_t>(n_free));
            std::vector<double> delta_F(static_cast<std::size_t>(n_free));

            std::vector<double> B_rot, g_tilde_rot, H_tilde_rot;
            if (use_eig_precond && g_tilde_in && H_tilde_in) {
                B_rot.resize(static_cast<std::size_t>(s_eig) * mm);
                g_tilde_rot.resize(static_cast<std::size_t>(s_eig));
                H_tilde_rot.resize(static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(s_eig));
                cr_build_eig_basis(m_s, V.data(), s, nullptr, nullptr, nullptr, B_rot.data(), nullptr);
                if (!basis_rotated) {
                    std::copy_n(g_tilde_in, s_eig, g_tilde_rot.data());
                    std::copy_n(H_tilde_in, static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(s_eig), H_tilde_rot.data());
                } else {
                    std::vector<double> B0_list(static_cast<std::size_t>(s_eig) * mm);
                    std::vector<double> Q_U(static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(s_eig));
                    std::vector<double> HQ_U(static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(s_eig));
                    cr_build_eig_basis(m_s, V0.data(), s, nullptr, nullptr, nullptr, B0_list.data(), nullptr);
                    for (int u = 0; u < s_eig; ++u) {
                        const double *bu = B_rot.data() + static_cast<std::size_t>(u) * mm;
                        for (int u0 = 0; u0 < s_eig; ++u0) {
                            double dot = 0.0;
                            const double *b0 = B0_list.data() + static_cast<std::size_t>(u0) * mm;
                            for (std::size_t t = 0; t < mm; ++t) dot += b0[t] * bu[t];
                            Q_U[u0 + static_cast<std::size_t>(s_eig) * u] = dot;
                        }
                    }
                    for (int u = 0; u < s_eig; ++u) {
                        double gacc = 0.0;
                        for (int u0 = 0; u0 < s_eig; ++u0) gacc += Q_U[u0 + static_cast<std::size_t>(s_eig) * u] * g_tilde_in[u0];
                        g_tilde_rot[static_cast<std::size_t>(u)] = gacc;
                        for (int r = 0; r < s_eig; ++r) {
                            double hacc = 0.0;
                            for (int u0 = 0; u0 < s_eig; ++u0) {
                                hacc += H_tilde_in[r + static_cast<std::size_t>(s_eig) * u0] * Q_U[u0 + static_cast<std::size_t>(s_eig) * u];
                            }
                            HQ_U[r + static_cast<std::size_t>(s_eig) * u] = hacc;
                        }
                    }
                    for (int u2 = 0; u2 < s_eig; ++u2) {
                        for (int u1 = 0; u1 < s_eig; ++u1) {
                            double acc = 0.0;
                            for (int u0 = 0; u0 < s_eig; ++u0) {
                                acc += Q_U[u0 + static_cast<std::size_t>(s_eig) * u1] * HQ_U[u0 + static_cast<std::size_t>(s_eig) * u2];
                            }
                            H_tilde_rot[u1 + static_cast<std::size_t>(s_eig) * u2] = acc;
                        }
                    }
                }
            }

            std::vector<double> D_r(mm);
            std::vector<double> W_free;
            if (use_eig_precond && !B_rot.empty()) W_free.resize(static_cast<std::size_t>(s_eig) * static_cast<std::size_t>(n_free));
            double tan_norm_sq = 0.0;
            for (int r = 0; r < n_free; ++r) {
                const double rho_r = Q_A[(s - 1) + static_cast<std::size_t>(s) * r];
                for (int c = 0; c < m_s; ++c) {
                    for (int i = 0; i < m_s; ++i) {
                        D_r[i + static_cast<std::size_t>(m_s) * c] = (i == c) ? Q_A[i + static_cast<std::size_t>(s) * r] : rho_r;
                    }
                }
                if (use_eig_precond && !g_tilde_rot.empty() && !B_rot.empty() && !W_free.empty()) {
                    double gacc = 0.0;
                    int u_idx = 0;
                    for (int a = 0; a < m_s; ++a) {
                        for (int b = a; b < m_s; ++b) {
                            if (!(a < n_act && b < n_act)) {
                                double fdot = 0.0;
                                const double *bu = B_rot.data() + static_cast<std::size_t>(u_idx) * mm;
                                for (std::size_t t = 0; t < mm; ++t) fdot += D_r[t] * bu[t];
                                W_free[u_idx + static_cast<std::size_t>(s_eig) * r] = fdot;
                                gacc += fdot * g_tilde_rot[static_cast<std::size_t>(u_idx)];
                            } else {
                                W_free[u_idx + static_cast<std::size_t>(s_eig) * r] = 0.0;
                            }
                            ++u_idx;
                        }
                    }
                    g_F[static_cast<std::size_t>(r)] = gacc;
                } else {
                    double gacc = 0.0;
                    for (int q = 0; q < s; ++q) gacc += Q_A[q + static_cast<std::size_t>(s) * r] * G_theta[q];
                    g_F[static_cast<std::size_t>(r)] = gacc;
                    for (int q1 = 0; q1 < s; ++q1) {
                        double hacc = 0.0;
                        for (int q2 = 0; q2 < s; ++q2) hacc += H_theta[q1 + static_cast<std::size_t>(s) * q2] * Q_A[q2 + static_cast<std::size_t>(s) * r];
                        HQ[q1 + static_cast<std::size_t>(s) * r] = hacc;
                    }
                }
                tan_norm_sq += g_F[static_cast<std::size_t>(r)] * g_F[static_cast<std::size_t>(r)];
            }
            const double tan_grad_norm = std::sqrt(tan_norm_sq);

            std::vector<double> DrV_all(static_cast<std::size_t>(n_free) * mm);
            for (int r = 0; r < n_free; ++r) {
                for (int c = 0; c < n_free; ++c) {
                    double acc = 0.0;
                    if (use_eig_precond && !H_tilde_rot.empty() && !W_free.empty()) {
                        for (int u1 = 0; u1 < s_eig; ++u1) {
                            const double w1 = W_free[u1 + static_cast<std::size_t>(s_eig) * r];
                            if (w1 == 0.0) continue;
                            for (int u2 = 0; u2 < s_eig; ++u2) {
                                const double w2 = W_free[u2 + static_cast<std::size_t>(s_eig) * c];
                                if (w2 != 0.0) acc += w1 * H_tilde_rot[u1 + static_cast<std::size_t>(s_eig) * u2] * w2;
                            }
                        }
                    } else {
                        for (int q = 0; q < s; ++q) acc += Q_A[q + static_cast<std::size_t>(s) * r] * HQ[q + static_cast<std::size_t>(s) * c];
                    }
                    H_FF[r + static_cast<std::size_t>(n_free) * c] = acc;
                }
                const double rho_r = Q_A[(s - 1) + static_cast<std::size_t>(s) * r];
                for (int c = 0; c < m_s; ++c) {
                    for (int i = 0; i < m_s; ++i) {
                        D_r[i + static_cast<std::size_t>(m_s) * c] = (i == c) ? Q_A[i + static_cast<std::size_t>(s) * r] : rho_r;
                    }
                }
                cr_small_mm(D_r.data(), V.data(), DrV_all.data() + static_cast<std::size_t>(r) * mm, m_s);
            }
            for (int r = 0; r < n_free; ++r) {
                for (int c = r; c < n_free; ++c) {
                    double w_curv = 0.0;
                    for (int a = 0; a < n_act; ++a) {
                        const double g_aa = M_eig[a + static_cast<std::size_t>(m_s) * a];
                        if (g_aa >= 0.0) continue;
                        for (int b = n_act; b < m_s; ++b) {
                            const double lam_b = (b < n_cand_act) ? rayleigh_arr[static_cast<std::size_t>(b)] : evals[static_cast<std::size_t>(b)];
                            const double dlam = lam_b - rayleigh_arr[static_cast<std::size_t>(a)];
                            if (dlam <= 1e-12) continue;
                            double sab_r = 0.0, sab_c = 0.0;
                            for (int k = 0; k < m_s; ++k) {
                                sab_r += V[k + static_cast<std::size_t>(m_s) * a] * DrV_all[static_cast<std::size_t>(r) * mm + k + static_cast<std::size_t>(m_s) * b];
                                sab_c += V[k + static_cast<std::size_t>(m_s) * a] * DrV_all[static_cast<std::size_t>(c) * mm + k + static_cast<std::size_t>(m_s) * b];
                            }
                            w_curv += 2.0 * (-g_aa) * sab_r * sab_c / dlam;
                        }
                    }
                    H_FF[r + static_cast<std::size_t>(n_free) * c] += w_curv;
                    if (c != r) H_FF[c + static_cast<std::size_t>(n_free) * r] += w_curv;
                }
            }
            const bool use_riem_c1b = (eig_ok && evals[static_cast<std::size_t>(m_s - 1)] > 10.0);
            std::vector<double> riem_grad_F;
            double riem_hscale_F = 1.0;
            int reg_c1b = 0;
            if (use_riem_c1b) {
                riem_grad_F.resize(static_cast<std::size_t>(n_free));
                cr_solve_riemann_lm(
                    solver, cov_type, m_s, s, n_free, Q_A.data(),
                    evals.data(), V.data(), 1.0, n_act,
                    H_FF.data(), g_F.data(), 0, nullptr, nullptr,
                    delta_F.data(), riem_grad_F.data(), &riem_hscale_F, &reg_c1b
                );
            } else {
                cr_solve_ridge_sym(solver, H_FF.data(), g_F.data(), n_free, nullptr, delta_F.data());
            }
            std::vector<double> delta_tan(static_cast<std::size_t>(s));
            double max_tan_step = 0.0;
            for (int q = 0; q < s; ++q) {
                double acc = 0.0;
                for (int r = 0; r < n_free; ++r) acc += Q_A[q + static_cast<std::size_t>(s) * r] * delta_F[static_cast<std::size_t>(r)];
                delta_tan[static_cast<std::size_t>(q)] = acc;
                max_tan_step = std::max(max_tan_step, std::abs(acc));
            }

            std::copy_n(theta_curr, mm, theta_base.data());
            bool snapped = false;
            for (int a = 0; a < n_act; ++a) {
                const double lam_a = rayleigh_arr[static_cast<std::size_t>(a)];
                if (lam_a > kCrThetaMin + 1e-11 && mu_act_arr[static_cast<std::size_t>(a)] < -tol) {
                    const double shift = lam_a - kCrThetaMin;
                    for (int c = 0; c < m_s; ++c) {
                        for (int r = 0; r < m_s; ++r) {
                            theta_base[r + static_cast<std::size_t>(m_s) * c] -=
                                shift * V[r + static_cast<std::size_t>(m_s) * a] * V[c + static_cast<std::size_t>(m_s) * a];
                        }
                    }
                    snapped = true;
                }
            }
            if (snapped) {
                cr_enforce_exch_struct(m_s, theta_base.data());
                cr_project_cov23_pd(cov_type, m_s, theta_base.data(), kCrThetaMin);
                std::vector<double> ev_base(static_cast<std::size_t>(m_s));
                if (n_act >= 2 && std::abs(theta_base[1]) <= 1e-4 &&
                    cr_sigma_eig(m_s, theta_base.data(), false, ev_base.data(), nullptr) &&
                    ev_base[static_cast<std::size_t>(n_act - 1)] > kCrThetaMin + 1e-11) {
                    std::vector<double> theta_diag_snap(theta_base);
                    for (int c = 0; c < m_s; ++c) {
                        for (int r = 0; r < m_s; ++r) if (r != c) theta_diag_snap[r + static_cast<std::size_t>(m_s) * c] = 0.0;
                    }
                    std::vector<int> used_d(static_cast<std::size_t>(m_s), 0);
                    for (int k = 0; k < n_act; ++k) {
                        int min_idx = -1;
                        double min_val = DBL_MAX;
                        for (int c = 0; c < m_s; ++c) {
                            if (!used_d[static_cast<std::size_t>(c)] && theta_diag_snap[c + static_cast<std::size_t>(m_s) * c] < min_val) {
                                min_val = theta_diag_snap[c + static_cast<std::size_t>(m_s) * c];
                                min_idx = c;
                            }
                        }
                        if (min_idx >= 0) {
                            used_d[static_cast<std::size_t>(min_idx)] = 1;
                            if (theta_diag_snap[min_idx + static_cast<std::size_t>(m_s) * min_idx] <= 1e-3) {
                                theta_diag_snap[min_idx + static_cast<std::size_t>(m_s) * min_idx] = kCrThetaMin;
                            }
                        }
                    }
                    cr_mat_to_theta(cov_type, m_s, s, theta_diag_snap.data(), theta_cand_vec.data());
                    double asc_snap = 0.0;
                    for (int q = 0; q < s; ++q) {
                        asc_snap += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                    }
                    if (asc_snap > 0.0) std::copy_n(theta_diag_snap.data(), mm, theta_base.data());
                } else if (n_act == m_s - 1 && theta_base[1] > 1e-4 &&
                           cr_sigma_eig(m_s, theta_base.data(), false, ev_base.data(), nullptr) &&
                           ev_base[static_cast<std::size_t>(n_act - 1)] > kCrThetaMin + 1e-11) {
                    std::vector<double> theta_eq_snap(mm);
                    const double rho_s = theta_base[1];
                    for (int c = 0; c < m_s; ++c) {
                        for (int r = 0; r < m_s; ++r) {
                            theta_eq_snap[r + static_cast<std::size_t>(m_s) * c] = (r == c) ? (rho_s + kCrThetaMin) : rho_s;
                        }
                    }
                    cr_mat_to_theta(cov_type, m_s, s, theta_eq_snap.data(), theta_cand_vec.data());
                    double asc_eq = 0.0;
                    for (int q = 0; q < s; ++q) {
                        asc_eq += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                    }
                    if (asc_eq > 0.0) std::copy_n(theta_eq_snap.data(), mm, theta_base.data());
                }
                double snap_diff = 0.0;
                for (std::size_t i = 0; i < mm; ++i) snap_diff = std::max(snap_diff, std::abs(theta_base[i] - theta_curr[i]));
                if (snap_diff <= 1e-14) snapped = false;
            }

            bool accepted = false;
            std::vector<double> dq_F(static_cast<std::size_t>(n_free)), ev_raw(static_cast<std::size_t>(m_s)), theta_try_hit(mm);
            double step_scale = (!use_riem_c1b && damp_case1b) ? ((iter > 60) ? 0.25 : 0.5) : 1.0;
            for (int hs = 0; hs < 16; ++hs) {
                cr_build_theta_cand(cov_type, m_s, s, theta_base.data(), delta_tan.data(), step_scale, theta_cand.data());
                bool cross_cone = false;
                bool raw_eig_ok = false;
                if (use_riem_c1b) {
                    raw_eig_ok = cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr);
                    if (!raw_eig_ok) {
                        cross_cone = true;
                    } else {
                        if (hs < 14 && ev_raw[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax) cross_cone = true;
                        if (!cross_cone && hs < 12 &&
                            ev_raw[static_cast<std::size_t>(m_s - 1)] > (reg_c1b ? 1.25 : 1.75) * evals[static_cast<std::size_t>(m_s - 1)]) {
                            cross_cone = true;
                        }
                    }
                }
                const int cone_lim_c1b = (use_riem_c1b && n_act < m_s && evals[static_cast<std::size_t>(n_act)] > 1.0) ? 14 : 10;
                if (!cross_cone && hs < cone_lim_c1b && n_act < m_s && evals[static_cast<std::size_t>(n_act)] > act_band &&
                    (raw_eig_ok || cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr))) {
                    const bool mode_collapsing = (evals[static_cast<std::size_t>(n_act)] < 1e-3 &&
                                                  M_eig[n_act + static_cast<std::size_t>(m_s) * n_act] < -tol);
                    if (!mode_collapsing) {
                        if (ev_raw[static_cast<std::size_t>(n_act)] < 0.2 * evals[static_cast<std::size_t>(n_act)]) cross_cone = true;
                    } else if (ev_raw[static_cast<std::size_t>(n_act)] < kCrThetaMin) {
                        double t_lo = 0.0, t_hi = step_scale;
                        for (int bs = 0; bs < 24; ++bs) {
                            const double t_mid = 0.5 * (t_lo + t_hi);
                            cr_build_theta_cand(cov_type, m_s, s, theta_base.data(), delta_tan.data(), t_mid, theta_try_hit.data());
                            if (cr_sigma_eig(m_s, theta_try_hit.data(), false, ev_raw.data(), nullptr) &&
                                ev_raw[static_cast<std::size_t>(n_act)] >= kCrThetaMin) {
                                t_lo = t_mid;
                            } else {
                                t_hi = t_mid;
                            }
                        }
                        if (t_lo > 0.0) cr_build_theta_cand(cov_type, m_s, s, theta_base.data(), delta_tan.data(), t_lo, theta_cand.data());
                    }
                }
                bool proj_ok = false;
                if (!cross_cone) {
                    if (use_riem_c1b && hs >= 14) {
                        proj_ok = cr_project_cov23_box(cov_type, m_s, theta_cand.data(), kCrThetaMin, kCrThetaMax);
                    } else {
                        proj_ok = cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin);
                    }
                }
                if (!cross_cone && proj_ok && solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                    bool floor_broken = false;
                    const bool need_post_eig = ((hs < 10 && n_act > 0) || use_riem_c1b);
                    if (need_post_eig) {
                        if (!cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr)) {
                            floor_broken = true;
                        } else {
                            const double fb_tol = exact_deriv
                                ? ((n_act > 0 && evals[static_cast<std::size_t>(n_act - 1)] > act_band)
                                   ? evals[static_cast<std::size_t>(n_act - 1)] : act_band)
                                : (use_riem_c1b ? act_band : (kCrThetaMin + 1e-9));
                            if (hs < 10 && n_act > 0 && ev_raw[static_cast<std::size_t>(n_act - 1)] > fb_tol) floor_broken = true;
                            if (use_riem_c1b) {
                                if (hs < 14 && ev_raw[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax) floor_broken = true;
                                if (hs < 12 && ev_raw[static_cast<std::size_t>(m_s - 1)] >
                                    (reg_c1b ? 1.25 : 1.75) * evals[static_cast<std::size_t>(m_s - 1)]) floor_broken = true;
                                if (hs < 14 && n_act < m_s && evals[static_cast<std::size_t>(n_act)] > 1.0 &&
                                    ev_raw[static_cast<std::size_t>(n_act)] < 0.2 * evals[static_cast<std::size_t>(n_act)]) {
                                    floor_broken = true;
                                }
                            }
                        }
                    }
                    if (!floor_broken) {
                        cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                        double asc = 0.0, max_d = 0.0;
                        for (int q = 0; q < s; ++q) {
                            const double dq = theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)];
                            asc += G_theta[q] * dq;
                            max_d = std::max(max_d, std::abs(dq));
                        }
                        double g_dq = 0.0, dq_H_dq = 0.0;
                        for (int r = 0; r < n_free; ++r) {
                            double fdot = 0.0;
                            for (int q = 0; q < s; ++q) {
                                fdot += Q_A[q + static_cast<std::size_t>(s) * r] *
                                        (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                            }
                            dq_F[static_cast<std::size_t>(r)] = fdot;
                        }
                        for (int r = 0; r < n_free; ++r) {
                            g_dq += g_F[static_cast<std::size_t>(r)] * dq_F[static_cast<std::size_t>(r)];
                            double hr = 0.0;
                            for (int c = 0; c < n_free; ++c) {
                                hr += H_FF[r + static_cast<std::size_t>(n_free) * c] * dq_F[static_cast<std::size_t>(c)];
                            }
                            dq_H_dq += dq_F[static_cast<std::size_t>(r)] * hr;
                        }
                        const double q_gain = g_dq - 0.5 * dq_H_dq;
                        if (((snapped ? (asc > 0.0) : (g_dq > 0.0)) && q_gain > 0.0) ||
                            (tan_grad_norm <= tol && (max_tan_step < tol || max_d < 0.1 * tol))) {
                            std::copy_n(theta_cand.data(), mm, theta_next_out);
                            accepted = true;
                            break;
                        }
                    }
                }
                step_scale *= 0.5;
            }
            if (!accepted) {
                std::vector<double> g_tan(static_cast<std::size_t>(s));
                const double *g_use_c1b = use_riem_c1b ? riem_grad_F.data() : g_F.data();
                for (int q = 0; q < s; ++q) {
                    double acc = 0.0;
                    for (int r = 0; r < n_free; ++r) acc += Q_A[q + static_cast<std::size_t>(s) * r] * g_use_c1b[r];
                    g_tan[static_cast<std::size_t>(q)] = acc;
                }
                double gamma = 1.0;
                if (use_riem_c1b) {
                    gamma = 1.0 / riem_hscale_F;
                } else {
                    double h_scale = std::max(tan_grad_norm, 1.0);
                    for (int r = 0; r < n_free; ++r) h_scale = std::max(h_scale, std::abs(H_FF[r + static_cast<std::size_t>(n_free) * r]));
                    gamma = 1.0 / h_scale;
                }
                for (int hs = 0; hs < 40; ++hs) {
                    cr_build_theta_cand(cov_type, m_s, s, theta_base.data(), g_tan.data(), gamma, theta_cand.data());
                    bool proj_ok = false;
                    if (use_riem_c1b && hs >= 35) {
                        proj_ok = cr_project_cov23_box(cov_type, m_s, theta_cand.data(), kCrThetaMin, kCrThetaMax);
                    } else {
                        proj_ok = cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin);
                        if (proj_ok && use_riem_c1b) {
                            if (!cr_sigma_eig(m_s, theta_cand.data(), false, ev_raw.data(), nullptr) ||
                                ev_raw[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax ||
                                (hs < 20 && n_act < m_s && evals[static_cast<std::size_t>(n_act)] > 1.0 &&
                                 ev_raw[static_cast<std::size_t>(n_act)] < 0.2 * evals[static_cast<std::size_t>(n_act)])) {
                                proj_ok = false;
                            }
                        }
                    }
                    if (proj_ok && solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                        cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                        double asc = 0.0;
                        if (snapped) {
                            for (int q = 0; q < s; ++q) {
                                asc += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                            }
                        } else {
                            for (int r = 0; r < n_free; ++r) {
                                double fdot = 0.0;
                                for (int q = 0; q < s; ++q) {
                                    fdot += Q_A[q + static_cast<std::size_t>(s) * r] *
                                            (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                                }
                                asc += g_F[static_cast<std::size_t>(r)] * fdot;
                            }
                        }
                        if (asc > 0.0) {
                            std::copy_n(theta_cand.data(), mm, theta_next_out);
                            accepted = true;
                            break;
                        }
                    }
                    gamma *= 0.5;
                }
            }
            if (!accepted) std::copy_n(theta_curr, mm, theta_next_out);

            double step_diff = 0.0;
            for (std::size_t i = 0; i < mm; ++i) step_diff = std::max(step_diff, std::abs(theta_next_out[i] - theta_curr[i]));
            if (step_diff < tol && n_act >= 2) {
                bool escaped = false;
                for (int a = 0; a < n_act && !escaped; ++a) {
                    double sa = 0.0, ga = 0.0;
                    for (int r = 0; r < m_s; ++r) {
                        const double vr = V[r + static_cast<std::size_t>(m_s) * a];
                        sa += vr;
                        c_vec[static_cast<std::size_t>(r)] = vr * vr;
                        ga += G_theta[r] * c_vec[static_cast<std::size_t>(r)];
                    }
                    c_vec[static_cast<std::size_t>(s - 1)] = sa * sa - 1.0;
                    ga += G_theta[s - 1] * c_vec[static_cast<std::size_t>(s - 1)];
                    if (ga > tol) {
                        double g_try = 1e-2;
                        for (int hs = 0; hs < 6; ++hs) {
                            cr_build_theta_cand(cov_type, m_s, s, theta_curr, c_vec.data(), g_try, theta_cand.data());
                            if (cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin) &&
                                solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                                cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                                double asc_e = 0.0, sd_e = 0.0;
                                for (int q = 0; q < s; ++q) {
                                    asc_e += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                                }
                                for (std::size_t i = 0; i < mm; ++i) sd_e = std::max(sd_e, std::abs(theta_cand[i] - theta_curr[i]));
                                if (asc_e > 0.0 && sd_e >= tol) {
                                    std::copy_n(theta_cand.data(), mm, theta_next_out);
                                    escaped = true;
                                    break;
                                }
                            }
                            g_try *= 0.1;
                        }
                    }
                }
                if (escaped) return;
            }
            double lam_next = 0.0;
            if (cr_sigma_min_eig(m_s, theta_next_out, lam_next) && lam_next <= kCrThetaMin + 1e-11) {
                *boundary_kkt_out = 1;
                if (step_diff < tol && lam_max_act <= tol && tan_grad_norm <= tol) *kkt_ok_out = 1;
            }
            return;
        }
    }

    // Case 2: Interior overshoot OR boundary exit
    double alpha_cap = 1.0;
    if (cov_type == 2) {
        for (int c = 0; c < m_s; ++c) {
            const double tc = theta_curr[c + static_cast<std::size_t>(m_s) * c];
            const double sc = theta_step_in[c];
            if (sc < 0.0) {
                const double ac = (tc > kCrThetaMin) ? ((tc - kCrThetaMin) / (-sc)) : 0.0;
                alpha_cap = std::min(alpha_cap, ac);
            }
        }
    } else {
        int d_idx = 0;
        for (int c = 0; c < m_s; ++c) {
            const double tc = theta_curr[c + static_cast<std::size_t>(m_s) * c];
            const double sc = theta_step_in[d_idx];
            d_idx += (m_s - c);
            if (sc < 0.0) {
                const double ac = (tc > kCrThetaMin) ? ((tc - kCrThetaMin) / (-sc)) : 0.0;
                alpha_cap = std::min(alpha_cap, ac);
            }
        }
    }

    std::vector<double> Delta_mat(mm);
    cr_build_theta_cand(cov_type, m_s, s, theta_curr, theta_step_in, 1.0, Delta_mat.data());
    double curr_norm_sq = 0.0, step_norm_sq = 0.0;
    for (std::size_t i = 0; i < mm; ++i) {
        curr_norm_sq += theta_curr[i] * theta_curr[i];
        const double dm = Delta_mat[i] - theta_curr[i];
        step_norm_sq += dm * dm;
    }
    const double curr_norm = std::sqrt(curr_norm_sq);
    const double step_norm = std::sqrt(step_norm_sq);
    const double tr_radius = std::max(curr_norm, 0.25);
    const double tr_cap = (step_norm > tr_radius && step_norm > 0.0) ? (tr_radius / step_norm) : 1.0;

    const bool use_riem_c2 = (eig_ok && evals[static_cast<std::size_t>(m_s - 1)] > 10.0);
    std::vector<double> ev_c2;
    if (use_riem_c2) ev_c2.resize(static_cast<std::size_t>(m_s));
    bool accepted = false;
    if (use_riem_c2) {
        double step_scale = tr_cap;
        for (int hs = 0; hs < 16; ++hs) {
            cr_build_theta_cand(cov_type, m_s, s, theta_curr, theta_step_in, step_scale, theta_cand.data());
            const bool eig_cand_ok = cr_sigma_eig(m_s, theta_cand.data(), false, ev_c2.data(), nullptr);
            const bool upper_ok = (eig_cand_ok &&
                                   (ev_c2[static_cast<std::size_t>(m_s - 1)] <= kCrThetaMax || hs >= 12 ||
                                    (evals[static_cast<std::size_t>(m_s - 1)] >= 0.99 * kCrThetaMax &&
                                     ev_c2[static_cast<std::size_t>(m_s - 1)] <= 1.05 * kCrThetaMax)) &&
                                   (h_pd_ok || ev_c2[static_cast<std::size_t>(m_s - 1)] <= 1.75 * evals[static_cast<std::size_t>(m_s - 1)]));
            bool cand_ok = false;
            if (upper_ok) {
                if (!cr_theta_diag_below_min(m_s, theta_cand.data()) &&
                    ev_c2[0] >= kCrThetaMin &&
                    ev_c2[static_cast<std::size_t>(m_s - 1)] <= kCrThetaMax) {
                    cand_ok = true;
                } else if (cr_project_cov23_box(cov_type, m_s, theta_cand.data(), kCrThetaMin, kCrThetaMax) &&
                           cr_sigma_eig(m_s, theta_cand.data(), false, ev_c2.data(), nullptr) &&
                           ev_c2[static_cast<std::size_t>(m_s - 1)] <= kCrThetaMax &&
                           (h_pd_ok || ev_c2[static_cast<std::size_t>(m_s - 1)] <= 1.75 * evals[static_cast<std::size_t>(m_s - 1)])) {
                    cand_ok = true;
                }
            }
            if (cand_ok && solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                double asc = 0.0, cdiff_sq = 0.0;
                for (int q = 0; q < s; ++q) {
                    asc += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                }
                for (std::size_t i = 0; i < mm; ++i) {
                    const double dm = theta_cand[i] - theta_curr[i];
                    cdiff_sq += dm * dm;
                }
                if (asc > 0.0 && std::sqrt(cdiff_sq) <= tr_radius + 1e-12) {
                    std::copy_n(theta_cand.data(), mm, theta_next_out);
                    accepted = true;
                    break;
                }
            }
            step_scale *= 0.5;
        }
    } else {
        double step_scale = std::min(alpha_cap, tr_cap);
        for (int hs = 0; hs < 16; ++hs) {
            cr_build_theta_cand(cov_type, m_s, s, theta_curr, theta_step_in, step_scale, theta_cand.data());
            double lam_c = 0.0;
            if (!cr_theta_diag_below_min(m_s, theta_cand.data()) &&
                cr_sigma_min_eig(m_s, theta_cand.data(), lam_c) &&
                lam_c >= kCrThetaMin &&
                solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                double asc = 0.0, cdiff_sq = 0.0;
                for (int q = 0; q < s; ++q) {
                    asc += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                }
                for (std::size_t i = 0; i < mm; ++i) {
                    const double dm = theta_cand[i] - theta_curr[i];
                    cdiff_sq += dm * dm;
                }
                if (asc > 0.0 && std::sqrt(cdiff_sq) <= tr_radius + 1e-12) {
                    std::copy_n(theta_cand.data(), mm, theta_next_out);
                    accepted = true;
                    break;
                }
            }
            step_scale *= 0.5;
        }
        if (!accepted) {
            step_scale = tr_cap;
            for (int hs = 0; hs < 16; ++hs) {
                cr_build_theta_cand(cov_type, m_s, s, theta_curr, theta_step_in, step_scale, theta_cand.data());
                if (cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin) &&
                    solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                    cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                    double asc = 0.0, cdiff_sq = 0.0;
                    for (int q = 0; q < s; ++q) {
                        asc += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                    }
                    for (std::size_t i = 0; i < mm; ++i) {
                        const double dm = theta_cand[i] - theta_curr[i];
                        cdiff_sq += dm * dm;
                    }
                    if (asc > 0.0 && std::sqrt(cdiff_sq) <= tr_radius + 1e-12) {
                        std::copy_n(theta_cand.data(), mm, theta_next_out);
                        accepted = true;
                        break;
                    }
                }
                step_scale *= 0.5;
            }
        }
    }

    if (!accepted) {
        if (use_riem_c2) {
            std::vector<double> riem_step_c2(static_cast<std::size_t>(s)), riem_grad_c2(static_cast<std::size_t>(s));
            double riem_hscale_c2 = 1.0;
            int riem_reg_c2 = 0, n_act_c2 = 0;
            for (int a = 0; a < m_s; ++a) if (evals[static_cast<std::size_t>(a)] <= act_band) ++n_act_c2;
            cr_solve_riemann_lm(
                solver, cov_type, m_s, s, s, nullptr,
                evals.data(), V.data(), 0.1, n_act_c2,
                H_theta, G_theta, (use_eig_precond && !basis_rotated) ? 1 : 0, g_tilde_in, H_tilde_in,
                riem_step_c2.data(), riem_grad_c2.data(), &riem_hscale_c2, &riem_reg_c2
            );
            double gamma = 1.0 / riem_hscale_c2;
            for (int hs = 0; hs < 40; ++hs) {
                cr_build_theta_cand(cov_type, m_s, s, theta_curr, riem_grad_c2.data(), gamma, theta_cand.data());
                bool proj_ok = false;
                if (hs >= 10) {
                    proj_ok = cr_project_cov23_box(cov_type, m_s, theta_cand.data(), kCrThetaMin, kCrThetaMax);
                } else {
                    proj_ok = cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin);
                    if (proj_ok && (!cr_sigma_eig(m_s, theta_cand.data(), false, ev_c2.data(), nullptr) ||
                                    ev_c2[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax)) {
                        proj_ok = false;
                    }
                }
                if (proj_ok && solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                    cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                    double asc = 0.0;
                    for (int q = 0; q < s; ++q) {
                        asc += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                    }
                    if (asc > 0.0) {
                        std::copy_n(theta_cand.data(), mm, theta_next_out);
                        accepted = true;
                        break;
                    }
                }
                gamma *= 0.5;
            }
        } else {
            double m_norm_sq = 0.0;
            for (std::size_t i = 0; i < mm; ++i) m_norm_sq += M[i] * M[i];
            const double m_norm = std::sqrt(m_norm_sq);
            double h_scale = std::max(m_norm, 1.0);
            for (int r = 0; r < s; ++r) h_scale = std::max(h_scale, std::abs(H_theta[r + static_cast<std::size_t>(s) * r]));
            if (eig_ok && evals[0] <= 1e-3 && h_scale > 1e6 * (1.0 + m_norm)) {
                h_scale = std::max(m_norm, 1.0);
            }
            double gamma = std::min(1.0 / h_scale, tr_radius / std::max(m_norm, 1.0));
            for (int hs = 0; hs < 40; ++hs) {
                for (std::size_t i = 0; i < mm; ++i) theta_cand[i] = theta_curr[i] + gamma * M[i];
                if (cr_project_cov23_pd(cov_type, m_s, theta_cand.data(), kCrThetaMin) &&
                    solver.solve_inv(theta_cand.data(), tmp_inv.data(), m_s)) {
                    cr_mat_to_theta(cov_type, m_s, s, theta_cand.data(), theta_cand_vec.data());
                    double asc = 0.0;
                    for (int q = 0; q < s; ++q) {
                        asc += G_theta[q] * (theta_cand_vec[static_cast<std::size_t>(q)] - theta_curr_vec[static_cast<std::size_t>(q)]);
                    }
                    if (asc > 0.0) {
                        std::copy_n(theta_cand.data(), mm, theta_next_out);
                        accepted = true;
                        break;
                    }
                }
                gamma *= 0.5;
            }
        }
    }

    if (!accepted) std::copy_n(theta_curr, mm, theta_next_out);

    double lam_next = 0.0;
    bool any_diag_floor = false;
    for (int c = 0; c < m_s; ++c) {
        if (theta_next_out[c + static_cast<std::size_t>(m_s) * c] <= kCrThetaMin + 1e-11) {
            any_diag_floor = true;
            break;
        }
    }
    if (cr_sigma_min_eig(m_s, theta_next_out, lam_next) &&
        (lam_next <= kCrThetaMin + 1e-11 || any_diag_floor)) {
        *boundary_kkt_out = 1;
        double step_diff = 0.0;
        for (std::size_t i = 0; i < mm; ++i) step_diff = std::max(step_diff, std::abs(theta_next_out[i] - theta_curr[i]));
        if (step_diff < 1e-12 && eig_ok) {
            int n_act_n = 0;
            for (int a = 0; a < m_s; ++a) if (evals[static_cast<std::size_t>(a)] <= kCrThetaMin + 1e-11) ++n_act_n;
            if (n_act_n > 0) {
                if (use_eig_precond && g_tilde_in && !(cov_type == 2 && m_s >= 3)) {
                    int u = 0;
                    for (int a = 0; a < m_s; ++a) {
                        for (int b = a; b < m_s; ++b) {
                            const double val = (a == b) ? g_tilde_in[u] : (g_tilde_in[u] * kInvSqrt2);
                            M_eig[a + static_cast<std::size_t>(m_s) * b] = val;
                            M_eig[b + static_cast<std::size_t>(m_s) * a] = val;
                            ++u;
                        }
                    }
                } else {
                    cr_small_mm(M.data(), V0.data(), MV.data(), m_s);
                    for (int c = 0; c < m_s; ++c) {
                        for (int r = 0; r < m_s; ++r) {
                            double acc = 0.0;
                            for (int k = 0; k < m_s; ++k) {
                                acc += V0[k + static_cast<std::size_t>(m_s) * r] * MV[k + static_cast<std::size_t>(m_s) * c];
                            }
                            M_eig[r + static_cast<std::size_t>(m_s) * c] = acc;
                        }
                    }
                }
                std::copy_n(V0.data(), mm, V.data());
                double max_act_g = -DBL_MAX;
                if (n_act_n == 1) {
                    max_act_g = M_eig[0];
                } else {
                    std::vector<double> M_AA(static_cast<std::size_t>(n_act_n) * static_cast<std::size_t>(n_act_n));
                    std::vector<double> mu_A(static_cast<std::size_t>(n_act_n));
                    std::vector<double> U_A(static_cast<std::size_t>(n_act_n) * static_cast<std::size_t>(n_act_n));
                    for (int c = 0; c < n_act_n; ++c) {
                        for (int r = 0; r < n_act_n; ++r) {
                            M_AA[r + static_cast<std::size_t>(n_act_n) * c] = M_eig[r + static_cast<std::size_t>(m_s) * c];
                        }
                    }
                    if (cr_sigma_eig(n_act_n, M_AA.data(), true, mu_A.data(), U_A.data())) {
                        std::vector<double> V_rot(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(n_act_n));
                        for (int c = 0; c < n_act_n; ++c) {
                            for (int r = 0; r < m_s; ++r) {
                                double acc = 0.0;
                                for (int k = 0; k < n_act_n; ++k) {
                                    acc += V[r + static_cast<std::size_t>(m_s) * k] * U_A[k + static_cast<std::size_t>(n_act_n) * c];
                                }
                                V_rot[r + static_cast<std::size_t>(m_s) * c] = acc;
                            }
                        }
                        std::copy_n(V_rot.data(), static_cast<std::size_t>(m_s) * static_cast<std::size_t>(n_act_n), V.data());
                        for (int r = 0; r < n_act_n; ++r) {
                            for (int c = 0; c < n_act_n; ++c) {
                                M_eig[r + static_cast<std::size_t>(m_s) * c] = (r == c) ? mu_A[static_cast<std::size_t>(r)] : 0.0;
                            }
                        }
                        if (n_act_n < m_s) {
                            const int n_rem = m_s - n_act_n;
                            std::vector<double> M_AF(static_cast<std::size_t>(n_act_n) * static_cast<std::size_t>(n_rem));
                            for (int c = 0; c < n_rem; ++c) {
                                for (int r = 0; r < n_act_n; ++r) {
                                    double acc = 0.0;
                                    for (int k = 0; k < n_act_n; ++k) {
                                        acc += U_A[k + static_cast<std::size_t>(n_act_n) * r] *
                                               M_eig[k + static_cast<std::size_t>(m_s) * (n_act_n + c)];
                                    }
                                    M_AF[r + static_cast<std::size_t>(n_act_n) * c] = acc;
                                }
                            }
                            for (int c = 0; c < n_rem; ++c) {
                                for (int r = 0; r < n_act_n; ++r) {
                                    const double vaf = M_AF[r + static_cast<std::size_t>(n_act_n) * c];
                                    M_eig[r + static_cast<std::size_t>(m_s) * (n_act_n + c)] = vaf;
                                    M_eig[(n_act_n + c) + static_cast<std::size_t>(m_s) * r] = vaf;
                                }
                            }
                        }
                        max_act_g = mu_A[static_cast<std::size_t>(n_act_n - 1)];
                    } else {
                        max_act_g = 1.0;
                    }
                }
                if (max_act_g <= tol) {
                    double tan_norm = 1.0;
                    if ((cov_type == 3) || (cov_type == 2 && m_s == 2)) {
                        double tan_sq = 0.0;
                        for (int b = 0; b < m_s; ++b) {
                            for (int a = 0; a < m_s; ++a) {
                                if (a < n_act_n && b < n_act_n) continue;
                                const double val = M_eig[a + static_cast<std::size_t>(m_s) * b];
                                tan_sq += val * val;
                            }
                        }
                        tan_norm = std::sqrt(tan_sq);
                    } else {
                        std::vector<double> A_con(static_cast<std::size_t>(s) * static_cast<std::size_t>(s), 0.0);
                        std::vector<double> c_vec(static_cast<std::size_t>(s));
                        for (int a = 0; a < n_act_n; ++a) {
                            for (int b = a; b < n_act_n; ++b) {
                                double sa = 0.0, sb = 0.0, dot_ab = 0.0;
                                for (int r = 0; r < m_s; ++r) {
                                    const double vra = V[r + static_cast<std::size_t>(m_s) * a];
                                    const double vrb = V[r + static_cast<std::size_t>(m_s) * b];
                                    c_vec[static_cast<std::size_t>(r)] = vra * vrb;
                                    sa += vra; sb += vrb; dot_ab += vra * vrb;
                                }
                                c_vec[static_cast<std::size_t>(s - 1)] = sa * sb - dot_ab;
                                for (int c = 0; c < s; ++c) {
                                    for (int r = 0; r < s; ++r) {
                                        A_con[r + static_cast<std::size_t>(s) * c] +=
                                            c_vec[static_cast<std::size_t>(r)] * c_vec[static_cast<std::size_t>(c)];
                                    }
                                }
                            }
                        }
                        std::vector<double> evals_A(static_cast<std::size_t>(s));
                        std::vector<double> Q_A(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
                        if (cr_sigma_eig(s, A_con.data(), true, evals_A.data(), Q_A.data())) {
                            const double max_ev_A = std::max(evals_A[static_cast<std::size_t>(s - 1)], 1.0);
                            int n_free = 0;
                            for (int u = 0; u < s; ++u) {
                                if (evals_A[static_cast<std::size_t>(u)] <= 1e-12 * max_ev_A) ++n_free;
                            }
                            double tan_sq = 0.0;
                            for (int r = 0; r < n_free; ++r) {
                                double gacc = 0.0;
                                for (int q = 0; q < s; ++q) gacc += Q_A[q + static_cast<std::size_t>(s) * r] * G_theta[q];
                                tan_sq += gacc * gacc;
                            }
                            tan_norm = std::sqrt(tan_sq);
                        }
                    }
                    if (tan_norm <= tol) *kkt_ok_out = 1;
                }
            }
        }
    }
}

// Precomputed CSR of Z_grp^T (observations belonging to each cluster, sorted by time).
struct CRClusterIndex {
    int n = 0;
    std::vector<int> head; // n + 1
    std::vector<int> obs;  // N

    void init(const int *group, int N, int n_cl) {
        n = n_cl;
        head.assign(static_cast<std::size_t>(n + 1), 0);
        obs.resize(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) ++head[static_cast<std::size_t>(group[i] + 1)];
        for (int c = 0; c < n; ++c) head[static_cast<std::size_t>(c + 1)] += head[static_cast<std::size_t>(c)];
        std::vector<int> cur(head.begin(), head.begin() + n);
        for (int i = 0; i < N; ++i) {
            const int g = group[i];
            obs[static_cast<std::size_t>(cur[static_cast<std::size_t>(g)]++)] = i;
        }
    }
};

// Build F_Z (ny x n) = M^T * diag(w) * Z_grp in O(N + n * ny) with 0.0 ULP OpenMP determinism.
void cr_build_FZ(
    const CRClusterIndex &cl_idx, const int *hi, int ny, int subhazard,
    const double *u_ipcw, const double *g_y, const double *w,
    Eigen::Ref<Eigen::MatrixXd> FZ_out, int nth
) {
    (void)nth;
    const int n = cl_idx.n;
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n >= 64))
    for (int c = 0; c < n; ++c) {
        double *col = FZ_out.col(c).data();
        const int beg = cl_idx.head[static_cast<std::size_t>(c)];
        const int end = cl_idx.head[static_cast<std::size_t>(c + 1)];
        if (beg >= end) {
            std::fill_n(col, ny, 0.0);
            continue;
        }
        fhl::DoubleDouble rem_w{};
        for (int t = beg; t < end; ++t) {
            rem_w.add(w[cl_idx.obs[static_cast<std::size_t>(t)]]);
        }
        fhl::DoubleDouble pref_uw{};
        int prev_j = 0;
        for (int t = beg; t < end; ++t) {
            const int i = cl_idx.obs[static_cast<std::size_t>(t)];
            const int h = hi[i];
            if (h > prev_j) {
                const double rw = rem_w.to_double();
                if (subhazard) {
                    const double puw = pref_uw.to_double();
                    for (int j = prev_j; j < h; ++j) col[j] = rw + g_y[j] * puw;
                } else {
                    std::fill_n(col + prev_j, h - prev_j, rw);
                }
                prev_j = h;
            }
            rem_w.add(-w[i]);
            if (subhazard) pref_uw.add(u_ipcw[i] * w[i]);
        }
        if (prev_j < ny) {
            if (subhazard) {
                const double puw = pref_uw.to_double();
                for (int j = prev_j; j < ny; ++j) col[j] = g_y[j] * puw;
            } else {
                std::fill_n(col + prev_j, ny - prev_j, 0.0);
            }
        }
    }
}

void cr_build_FX(
    const double *X, int N, int p, const int *hi, int ny, int subhazard,
    const double *u_ipcw, const double *g_y, const double *w,
    Eigen::Ref<Eigen::MatrixXd> FX_out, std::vector<CRRiskWorkspace> &risk_pool,
    std::vector<double> &tmp_N_pool, int nth
) {
    (void)nth;
    if (p <= 0) return;
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && p >= 2))
    for (int j = 0; j < p; ++j) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *wb = tmp_N_pool.data() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(N);
        const double *xj = X + static_cast<std::size_t>(j) * static_cast<std::size_t>(N);
        for (int i = 0; i < N; ++i) wb[i] = w[i] * xj[i];
        cr_risk_backward(hi, N, ny, subhazard, u_ipcw, g_y, wb, FX_out.col(j).data(),
                         risk_pool[static_cast<std::size_t>(tid)]);
    }
}

// Compute G0 blocks (G_bb p x p, G_bz p x n, G_zz n x n) for one event k via Eigen BLAS3.
void cr_gram_sweep_blocks(
    const double *X, const int *group, const CRClusterIndex &cl_idx, int N, int p, int n,
    const int *hi, int ny, int subhazard, const double *u_ipcw, const double *g_y,
    const double *w, const double *b, const double *a,
    Eigen::Ref<Eigen::MatrixXd> G_bb_out,
    Eigen::Ref<Eigen::MatrixXd> G_bz_out,
    Eigen::Ref<Eigen::MatrixXd> G_zz_out,
    bool add_to_existing,
    Eigen::MatrixXd &F_buf, Eigen::MatrixXd &X_sc_buf,
    std::vector<CRRiskWorkspace> &risk_pool, std::vector<double> &tmp_N_pool, int nth
) {
    if (F_buf.rows() < ny || F_buf.cols() < p + n) F_buf.resize(ny, p + n);
    auto FX = F_buf.block(0, 0, ny, p);
    auto FZ = F_buf.block(0, p, ny, n);

    cr_build_FX(X, N, p, hi, ny, subhazard, u_ipcw, g_y, w, FX, risk_pool, tmp_N_pool, nth);
    cr_build_FZ(cl_idx, hi, ny, subhazard, u_ipcw, g_y, w, FZ, nth);

    for (int j = 0; j < p + n; ++j) {
        double *col = F_buf.col(j).data();
        for (int r = 0; r < ny; ++r) col[r] *= std::sqrt(a[r]);
    }

    if (!add_to_existing) {
        if (p > 0) {
            G_bb_out.setZero();
            G_bz_out.setZero();
        }
        G_zz_out.setZero();
    }

    if (p > 0) {
        if (X_sc_buf.rows() < N || X_sc_buf.cols() < p) X_sc_buf.resize(N, p);
        Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
        auto X_sc = X_sc_buf.topLeftCorner(N, p);
        for (int j = 0; j < p; ++j) {
            const double *xj = X + static_cast<std::size_t>(j) * static_cast<std::size_t>(N);
            double *xsj = X_sc.col(j).data();
            for (int i = 0; i < N; ++i) xsj[i] = w[i] * b[i] * xj[i];
        }
        G_bb_out.noalias() += Xm.transpose() * X_sc;
        G_bb_out.noalias() -= FX.transpose() * FX;

        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && p >= 2))
        for (int j = 0; j < p; ++j) {
            const double *xsj = X_sc.col(j).data();
            for (int i = 0; i < N; ++i) G_bz_out(j, group[i]) += xsj[i];
        }
        G_bz_out.noalias() -= FX.transpose() * FZ;
    }

    for (int i = 0; i < N; ++i) G_zz_out(group[i], group[i]) += w[i] * b[i];

    constexpr int kPan = 64;
    if (n >= 128) {
        const int n_pan = (n + kPan - 1) / kPan;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1))
        for (int pan = 0; pan < n_pan; ++pan) {
            const int j0 = pan * kPan;
            const int len = std::min(kPan, n - j0);
            const int rows = n - j0;
            G_zz_out.block(j0, j0, rows, len).noalias() -=
                FZ.rightCols(rows).transpose() * FZ.middleCols(j0, len);
        }
    } else {
        G_zz_out.selfadjointView<Eigen::Lower>().rankUpdate(FZ.transpose(), -1.0);
    }
    G_zz_out.triangularView<Eigen::StrictlyUpper>() = G_zz_out.triangularView<Eigen::StrictlyLower>().transpose();
}

// Compute ONLY ZZ block (n x n) directly into G_zz_out (used in dim_Z > 2000 Step B).
void cr_gram_sweep_zz_only(
    const int *group, const CRClusterIndex &cl_idx, int N, int n,
    const int *hi, int ny, int subhazard, const double *u_ipcw, const double *g_y,
    const double *w, const double *b, const double *a,
    Eigen::Ref<Eigen::MatrixXd> G_zz_out, bool add_to_existing,
    Eigen::MatrixXd &FZ_buf, int nth
) {
    if (FZ_buf.rows() < ny || FZ_buf.cols() < n) FZ_buf.resize(ny, n);
    auto FZ = FZ_buf.topLeftCorner(ny, n);
    cr_build_FZ(cl_idx, hi, ny, subhazard, u_ipcw, g_y, w, FZ, nth);
    for (int j = 0; j < n; ++j) {
        double *col = FZ.col(j).data();
        for (int r = 0; r < ny; ++r) col[r] *= std::sqrt(a[r]);
    }
    if (!add_to_existing) G_zz_out.setZero();
    for (int i = 0; i < N; ++i) G_zz_out(group[i], group[i]) += w[i] * b[i];

    constexpr int kPan = 64;
    if (n >= 128) {
        const int n_pan = (n + kPan - 1) / kPan;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1))
        for (int pan = 0; pan < n_pan; ++pan) {
            const int j0 = pan * kPan;
            const int len = std::min(kPan, n - j0);
            const int rows = n - j0;
            G_zz_out.block(j0, j0, rows, len).noalias() -=
                FZ.rightCols(rows).transpose() * FZ.middleCols(j0, len);
        }
    } else {
        G_zz_out.selfadjointView<Eigen::Lower>().rankUpdate(FZ.transpose(), -1.0);
    }
    G_zz_out.triangularView<Eigen::StrictlyUpper>() = G_zz_out.triangularView<Eigen::StrictlyLower>().transpose();
}

// Matrix-free panel Gram apply on V_colmajor ((p + n) x ncols):
// lev = 0: out += G0(w, b, a) * V
// lev = 1: out += G1(w, b, a; dw, db, da) * V
void cr_gram_apply_cols_accum(
    const double *X, const int *group, int N, int p,
    const int *hi, int ny, int subhazard, const double *u_ipcw, const double *g_y,
    const double *w, const double *b, const double *a,
    const double *dw, const double *db, const double *da,
    int lev, int ncols,
    const Eigen::Ref<const Eigen::MatrixXd> &V,
    Eigen::Ref<Eigen::MatrixXd> out,
    Eigen::MatrixXd &U_buf, Eigen::MatrixXd &R_buf,
    Eigen::MatrixXd &Tw_buf, Eigen::MatrixXd &Tdw_buf,
    std::vector<CRRiskWorkspace> &risk_pool, int nth
) {
    (void)nth;
    if (ncols <= 0) return;
    if (U_buf.rows() < N || U_buf.cols() < ncols) U_buf.resize(N, ncols);
    if (R_buf.rows() < N || R_buf.cols() < ncols) R_buf.resize(N, ncols);
    if (Tw_buf.rows() < ny || Tw_buf.cols() < ncols) Tw_buf.resize(ny, ncols);
    if (lev >= 1 && (Tdw_buf.rows() < ny || Tdw_buf.cols() < ncols)) Tdw_buf.resize(ny, ncols);

    auto U = U_buf.topLeftCorner(N, ncols);
    auto R = R_buf.topLeftCorner(N, ncols);

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
        U.noalias() = Xm * V.topRows(p);
    } else {
        U.setZero();
    }
    for (int c = 0; c < ncols; ++c) {
        double *uc = U.col(c).data();
        const double *vz = V.col(c).data() + p;
        for (int i = 0; i < N; ++i) uc[i] += vz[group[i]];
    }

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && ncols >= 2))
    for (int c = 0; c < ncols; ++c) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        CRRiskWorkspace &rws = risk_pool[static_cast<std::size_t>(tid)];
        const double *uc = U.col(c).data();
        double *rc = R.col(c).data();
        double *tw = Tw_buf.col(c).data();

        for (int i = 0; i < N; ++i) rc[i] = w[i] * uc[i];
        cr_risk_backward_d(hi, N, ny, subhazard, u_ipcw, g_y, rc, tw, rws);

        if (lev == 0) {
            for (int j = 0; j < ny; ++j) tw[j] *= a[j];
            cr_risk_forward_d(hi, N, ny, subhazard, u_ipcw, g_y, tw, rc, rws);
            for (int i = 0; i < N; ++i) rc[i] = w[i] * (b[i] * uc[i] - rc[i]);
        } else {
            double *tdw = Tdw_buf.col(c).data();
            for (int i = 0; i < N; ++i) rc[i] = dw[i] * uc[i];
            cr_risk_backward_d(hi, N, ny, subhazard, u_ipcw, g_y, rc, tdw, rws);

            for (int j = 0; j < ny; ++j) {
                const double twj = tw[j];
                tw[j] = a[j] * tdw[j] + da[j] * twj;
                tdw[j] = a[j] * twj;
            }
            cr_risk_forward_d(hi, N, ny, subhazard, u_ipcw, g_y, tw, rc, rws);
            // Save (dw*b + w*db)*U - w*Ra in U, then subtract dw*Rb via a second forward sweep.
            for (int i = 0; i < N; ++i) {
                U(i, c) = (dw[i] * b[i] + w[i] * db[i]) * uc[i] - w[i] * rc[i];
            }
            cr_risk_forward_d(hi, N, ny, subhazard, u_ipcw, g_y, tdw, rc, rws);
            for (int i = 0; i < N; ++i) {
                rc[i] = U(i, c) - dw[i] * rc[i];
            }
        }
    }

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
        out.topRows(p).noalias() += Xm.transpose() * R;
    }
    for (int c = 0; c < ncols; ++c) {
        const double *rc = R.col(c).data();
        double *oz = out.col(c).data() + p;
        for (int i = 0; i < N; ++i) oz[group[i]] += rc[i];
    }
}

// Batched lev=1 panel apply over s_cnt perturbations for fixed (k, V):
// reuses U = B_k * V, tw = M^T(w*U), and Rb = M(a*tw) across all u = 0..s_cnt-1.
void cr_gram_apply_cols_batch_s(
    const double *X, const int *group, int N, int p,
    const int *hi, int ny, int subhazard, const double *u_ipcw, const double *g_y,
    const double *w, const double *b, const double *a,
    int s_cnt,
    const double *const *dw_list, const double *const *db_list, const double *const *da_list,
    int ncols,
    const Eigen::Ref<const Eigen::MatrixXd> &V,
    std::vector<Eigen::MatrixXd> &out_list,
    Eigen::MatrixXd &U_buf, std::vector<Eigen::MatrixXd> &R_list,
    Eigen::MatrixXd &Tw_buf, Eigen::MatrixXd &Tdw_buf,
    std::vector<CRRiskWorkspace> &risk_pool, int nth
) {
    (void)nth;
    if (ncols <= 0 || s_cnt <= 0) return;
    if (U_buf.rows() < N || U_buf.cols() < ncols) U_buf.resize(N, ncols);
    if (Tw_buf.rows() < ny || Tw_buf.cols() < ncols) Tw_buf.resize(ny, ncols);
    if (Tdw_buf.rows() < ny || Tdw_buf.cols() < ncols) Tdw_buf.resize(ny, ncols);
    if (static_cast<int>(R_list.size()) < s_cnt) R_list.resize(static_cast<std::size_t>(s_cnt));
    for (int u = 0; u < s_cnt; ++u) {
        if (R_list[static_cast<std::size_t>(u)].rows() < N || R_list[static_cast<std::size_t>(u)].cols() < ncols) {
            R_list[static_cast<std::size_t>(u)].resize(N, ncols);
        }
    }

    auto U = U_buf.topLeftCorner(N, ncols);
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
        U.noalias() = Xm * V.topRows(p);
    } else {
        U.setZero();
    }
    for (int c = 0; c < ncols; ++c) {
        double *uc = U.col(c).data();
        const double *vz = V.col(c).data() + p;
        for (int i = 0; i < N; ++i) uc[i] += vz[group[i]];
    }

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && ncols >= 2))
    for (int c = 0; c < ncols; ++c) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        CRRiskWorkspace &rws = risk_pool[static_cast<std::size_t>(tid)];
        rws.ensure(N, ny);
        const double *uc = U.col(c).data();
        double *tw = Tw_buf.col(c).data();
        double *tdw = Tdw_buf.col(c).data();
        double *rb = rws.rb_d.data();

        // Compute tw = M^T(w * uc) and Rb = M(a * tw) ONCE for all u.
        for (int i = 0; i < N; ++i) rb[i] = w[i] * uc[i];
        cr_risk_backward_d(hi, N, ny, subhazard, u_ipcw, g_y, rb, tw, rws);
        for (int j = 0; j < ny; ++j) tdw[j] = a[j] * tw[j];
        cr_risk_forward_d(hi, N, ny, subhazard, u_ipcw, g_y, tdw, rb, rws);

        double *ra_tmp = R_list[0].col(c).data();
        for (int u = s_cnt - 1; u >= 0; --u) {
            const double *dw = dw_list[u];
            const double *db = db_list[u];
            const double *da = da_list[u];
            for (int i = 0; i < N; ++i) ra_tmp[i] = dw[i] * uc[i];
            cr_risk_backward_d(hi, N, ny, subhazard, u_ipcw, g_y, ra_tmp, tdw, rws);
            for (int j = 0; j < ny; ++j) tdw[j] = a[j] * tdw[j] + da[j] * tw[j];
            cr_risk_forward_d(hi, N, ny, subhazard, u_ipcw, g_y, tdw, ra_tmp, rws);
            double *ru = R_list[static_cast<std::size_t>(u)].col(c).data();
            for (int i = 0; i < N; ++i) {
                ru[i] = (dw[i] * b[i] + w[i] * db[i]) * uc[i] - w[i] * ra_tmp[i] - dw[i] * rb[i];
            }
        }
    }

    for (int u = 0; u < s_cnt; ++u) {
        auto Ru = R_list[static_cast<std::size_t>(u)].topLeftCorner(N, ncols);
        auto Out_u = out_list[static_cast<std::size_t>(u)].leftCols(ncols);
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
            Out_u.topRows(p).noalias() += Xm.transpose() * Ru;
        }
        for (int c = 0; c < ncols; ++c) {
            const double *rc = Ru.col(c).data();
            double *oz = Out_u.col(c).data() + p;
            for (int i = 0; i < N; ++i) oz[group[i]] += rc[i];
        }
    }
}

struct CRWorkspace {
    int N = 0;
    int p = 0;
    int n = 0;
    int m = 0;
    int s = 0;
    int m_s = 0;
    int npairs = 0;
    int mp = 0;
    int dim_Z = 0;
    int dim_H = 0;
    int s_work = 0;
    int npairs_work = 0;
    int max_ny = 1;
    int nth = 1;

    CRClusterIndex cl_idx;
    std::vector<CRRiskWorkspace> risk_pool;
    std::vector<double> tmp_N_pool;
    fhl::SchurSolver solver;

    // Input & static precomputed arrays
    std::vector<int> group;
    std::vector<std::vector<double>> ys, ds, deltas;
    std::vector<std::vector<int>> his;
    std::vector<int> num_ys;
    std::vector<double> u_ipcw, g_y;
    std::vector<double> delta_sum_cl, mu_sum_cl, v_tilda, exp_Xbeta;
    std::vector<int> q1_idx, q2_idx;
    std::vector<std::vector<double>> dSig_list;

    // Parameters
    std::vector<double> beta_curr, beta_next, theta_curr, theta_next, v_curr, v_next;

    // Cached (beta, v) state
    std::vector<std::vector<double>> exp_eta, denom_k, lambda_0, Lambda_0, as_k;
    Eigen::MatrixXd H0_bb;          // mp x mp
    Eigen::MatrixXd H0_bz;          // mp x dim_Z
    Eigen::MatrixXd H_sc_bz;        // mp x dim_Z (used when use_precond)
    std::vector<Eigen::MatrixXd> H0_zz_blocks; // dim_Z <= 2000: m (or 1) blocks of n x n
    Eigen::MatrixXd Gzz_scratch;    // dim_Z > 2000 && use_precond: single n x n scratch
    std::vector<double> d0_z;       // dim_Z exact/approx diagonal for PCG
    std::vector<double> G0_vec;     // dim_H (cached unpenalized score)
    std::vector<double> G_vec;      // dim_H

    // Factorization state (1-buffer Schur: schur_buf holds HZZ_sc_inv or H^{ZZ})
    Eigen::MatrixXd S_inv;          // mp x mp
    Eigen::MatrixXd W_b;            // dim_Z x mp (H_zz^{-1} H_zb or H_sc_zz^{-1} H_sc_zb)
    Eigen::MatrixXd P_bz;           // mp x dim_Z (-S_inv * W_b^T * (D_sig if precond))
    Eigen::MatrixXd P_sc_bz;        // mp x dim_Z (-S_inv * W_b^T in scaled coords)
    Eigen::MatrixXd Wu_solve;       // dim_Z x (mp + 1)
    Eigen::MatrixXd S_mat;          // mp x mp
    Eigen::MatrixXd WbL_mat;        // dim_Z x mp
    std::vector<double> chol_work;
    std::vector<double> pcg_step_b;
    std::vector<double> dot_buf;
    std::vector<Eigen::MatrixXd> blk_jacobi; // n blocks of m_s x m_s for PCG

    // Derivatives & dispersion buffers
    std::vector<std::vector<double>> dv_dtheta, dv2_dtheta2, dtau_dtheta, d2tau_dtheta2;
    std::vector<std::vector<std::vector<double>>> deta_vec, dexp_vec, dlam_vec, dLam_vec, das_vec;
    std::vector<double> SigmaInv, G_theta, H_theta, theta_step;
    std::vector<std::vector<double>> S_dS_S, P1_neg, P2_pos;
    std::vector<double> step_bv, G_sc, step_sc, w_Qvn, qvn_eig;
    std::vector<double> eig_vals_curr, eig_vecs_curr, D_sig, D_sig_inv;
    std::vector<double> B_eig_list, C_B_mat, g_tilde_eig, H_tilde_eig;
    std::vector<int> pair_a_eig, pair_b_eig, ok_flags;
    std::vector<double> S_block_tr;
    std::vector<double> tmp_N1, tmp_N2, tmp_N3, d2exp_k, d2Lam_k;
    std::vector<double> tmp_Z1, tmp_Z2, tmp_H1, tmp_H2, dmu0_cl, d2mu0_cl;

    // Scratch matrices for Gram & Panel passes
    Eigen::MatrixXd F_buf, X_sc_buf, U_buf, R_buf, Tw_buf, Tdw_buf;
    std::vector<Eigen::MatrixXd> P_k_list, F0_k_list, FP0_k_list;
    std::vector<std::vector<Eigen::MatrixXd>> F1_uk_list;
    std::vector<std::vector<double>> bPb_k_list, c_ddw_k_list, dot_F0_FP0_k_list;
    std::vector<std::vector<std::vector<double>>> dot_F1_FP0_uk_list;

    void init_sizes(int N_in, int p_in, int n_in, int m_in, int cov_type, int order, bool exact_deriv) {
        N = N_in;
        p = p_in;
        n = n_in;
        m = m_in;
        if (cov_type == 0) s = 1;
        else if (cov_type == 1) s = m;
        else if (cov_type == 2) s = m + 1;
        else s = (m * (m + 1)) / 2;
        m_s = std::min(m, s);
        npairs = (s * (s + 1)) / 2;
        const std::size_t mp_sz = fhl::checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(p), "CRWorkspace::mp");
        const std::size_t dz_sz = fhl::checked_mul_size(static_cast<std::size_t>(m_s), static_cast<std::size_t>(n), "CRWorkspace::dim_Z");
        if (mp_sz > static_cast<std::size_t>(INT_MAX) || dz_sz > static_cast<std::size_t>(INT_MAX) ||
            mp_sz > static_cast<std::size_t>(INT_MAX) - dz_sz) {
            fhl::throw_error("Dimension overflow in fhl_fit_competing_risks");
        }
        mp = static_cast<int>(mp_sz);
        dim_Z = static_cast<int>(dz_sz);
        dim_H = mp + dim_Z;
        s_work = (cov_type >= 2) ? (m_s * (m_s + 1)) / 2 : s;
        npairs_work = (s_work * (s_work + 1)) / 2;
        nth = fhl::fhl_omp_threads();

        risk_pool.resize(static_cast<std::size_t>(nth));
        for (int tid = 0; tid < nth; ++tid) {
            risk_pool[static_cast<std::size_t>(tid)].ensure(N, max_ny);
        }
        tmp_N_pool.resize(fhl::checked_mul_size(static_cast<std::size_t>(nth), static_cast<std::size_t>(N), "CRWorkspace::tmp_N_pool"));

        beta_curr.resize(static_cast<std::size_t>(mp));
        beta_next.resize(static_cast<std::size_t>(mp));
        theta_curr.resize(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
        theta_next.resize(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
        v_curr.resize(static_cast<std::size_t>(dim_Z));
        v_next.resize(static_cast<std::size_t>(dim_Z));

        H0_bb.resize(mp, mp);
        H0_bz.resize(mp, dim_Z);
        if (cov_type >= 2) H_sc_bz.resize(mp, dim_Z);
        if (dim_Z <= 2000) {
            const int n_zz_blk = (cov_type == 0) ? 1 : m;
            H0_zz_blocks.resize(static_cast<std::size_t>(n_zz_blk));
            for (int b = 0; b < n_zz_blk; ++b) H0_zz_blocks[static_cast<std::size_t>(b)].resize(n, n);
        } else if (cov_type >= 2) {
            Gzz_scratch.resize(n, n);
        }
        d0_z.resize(static_cast<std::size_t>(dim_Z));
        G0_vec.resize(static_cast<std::size_t>(dim_H));
        G_vec.resize(static_cast<std::size_t>(dim_H));

        S_inv.resize(mp, mp);
        W_b.resize(dim_Z, mp);
        P_bz.resize(mp, dim_Z);
        if (cov_type >= 2) P_sc_bz.resize(mp, dim_Z);
        Wu_solve.resize(dim_Z, mp + 1);
        S_mat.resize(mp, mp);
        WbL_mat.resize(dim_Z, mp);
        pcg_step_b.resize(static_cast<std::size_t>(std::max(1, mp)));
        if (dim_Z > 2000) {
            blk_jacobi.resize(static_cast<std::size_t>(n), Eigen::MatrixXd(m_s, m_s));
        }

        if (exact_deriv) {
            dtau_dtheta.assign(static_cast<std::size_t>(s_work), std::vector<double>(static_cast<std::size_t>(dim_H)));
            d2tau_dtheta2.assign(static_cast<std::size_t>(npairs_work), std::vector<double>(static_cast<std::size_t>(dim_H)));
        } else {
            dv_dtheta.assign(static_cast<std::size_t>(s_work), std::vector<double>(static_cast<std::size_t>(dim_Z)));
            dv2_dtheta2.assign(static_cast<std::size_t>(npairs_work), std::vector<double>(static_cast<std::size_t>(dim_Z)));
        }

        SigmaInv.resize(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
        G_theta.resize(static_cast<std::size_t>(s));
        H_theta.resize(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
        theta_step.resize(static_cast<std::size_t>(s));
        S_dS_S.assign(static_cast<std::size_t>(s), std::vector<double>(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s)));
        P1_neg.assign(static_cast<std::size_t>(s), std::vector<double>(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s)));
        P2_pos.assign(static_cast<std::size_t>(npairs), std::vector<double>(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s)));

        step_bv.resize(static_cast<std::size_t>(dim_H));
        tmp_N1.resize(static_cast<std::size_t>(N));
        tmp_N2.resize(static_cast<std::size_t>(N));
        tmp_N3.resize(static_cast<std::size_t>(N));
        d2exp_k.resize(static_cast<std::size_t>(N));
        d2Lam_k.resize(static_cast<std::size_t>(N));
        tmp_Z1.resize(static_cast<std::size_t>(dim_Z));
        tmp_Z2.resize(static_cast<std::size_t>(dim_Z));
        if (exact_deriv) {
            tmp_H1.resize(static_cast<std::size_t>(dim_H));
            tmp_H2.resize(static_cast<std::size_t>(dim_H));
            if (order == 2) {
                dmu0_cl.resize(static_cast<std::size_t>(n));
                d2mu0_cl.resize(static_cast<std::size_t>(n));
            }
        }
        ok_flags.resize(static_cast<std::size_t>(std::max(1, n)));
        if (order == 0) {
            const std::size_t ms4 = fhl::checked_mul3_size(
                static_cast<std::size_t>(m_s), static_cast<std::size_t>(m_s),
                static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), "CRWorkspace::S_block_tr");
            S_block_tr.resize(ms4);
        }
        if (cov_type >= 2) {
            eig_vals_curr.resize(static_cast<std::size_t>(m_s));
            eig_vecs_curr.resize(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
            D_sig.resize(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
            D_sig_inv.resize(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
            G_sc.resize(static_cast<std::size_t>(dim_H));
            step_sc.resize(static_cast<std::size_t>(dim_H));
            w_Qvn.resize(static_cast<std::size_t>(dim_Z));
            qvn_eig.resize(static_cast<std::size_t>(dim_Z));
            B_eig_list.resize(static_cast<std::size_t>(s_work) * static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
            C_B_mat.resize(static_cast<std::size_t>(s_work) * static_cast<std::size_t>(s));
            g_tilde_eig.resize(static_cast<std::size_t>(s_work));
            H_tilde_eig.resize(static_cast<std::size_t>(s_work) * static_cast<std::size_t>(s_work));
            pair_a_eig.resize(static_cast<std::size_t>(s_work));
            pair_b_eig.resize(static_cast<std::size_t>(s_work));
        }
        if (order > 0) {
            if (exact_deriv) deta_vec.resize(static_cast<std::size_t>(s_work));
            dexp_vec.resize(static_cast<std::size_t>(s_work));
            dlam_vec.resize(static_cast<std::size_t>(s_work));
            dLam_vec.resize(static_cast<std::size_t>(s_work));
            das_vec.resize(static_cast<std::size_t>(s_work));
            F1_uk_list.resize(static_cast<std::size_t>(s_work));
            dot_F1_FP0_uk_list.resize(static_cast<std::size_t>(s_work));
            for (int q = 0; q < s_work; ++q) {
                if (exact_deriv) deta_vec[static_cast<std::size_t>(q)].resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
                dexp_vec[static_cast<std::size_t>(q)].resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
                dlam_vec[static_cast<std::size_t>(q)].resize(static_cast<std::size_t>(m));
                dLam_vec[static_cast<std::size_t>(q)].resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
                das_vec[static_cast<std::size_t>(q)].resize(static_cast<std::size_t>(m));
                F1_uk_list[static_cast<std::size_t>(q)].resize(static_cast<std::size_t>(m));
                dot_F1_FP0_uk_list[static_cast<std::size_t>(q)].resize(static_cast<std::size_t>(m));
                for (int k = 0; k < m; ++k) {
                    const std::size_t ny = static_cast<std::size_t>(num_ys[static_cast<std::size_t>(k)]);
                    dlam_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].resize(ny);
                    das_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].resize(ny);
                    dot_F1_FP0_uk_list[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].resize(ny);
                }
            }
            P_k_list.resize(static_cast<std::size_t>(m));
            F0_k_list.resize(static_cast<std::size_t>(m));
            FP0_k_list.resize(static_cast<std::size_t>(m));
            bPb_k_list.resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
            c_ddw_k_list.resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
            dot_F0_FP0_k_list.resize(static_cast<std::size_t>(m));
            for (int k = 0; k < m; ++k) {
                const int ny = num_ys[static_cast<std::size_t>(k)];
                P_k_list[static_cast<std::size_t>(k)].resize(p + n, p + n);
                F0_k_list[static_cast<std::size_t>(k)].resize(ny, p + n);
                FP0_k_list[static_cast<std::size_t>(k)].resize(ny, p + n);
                dot_F0_FP0_k_list[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(ny));
            }
        }
    }

    // Evaluate linear predictor, risk sets, H0 blocks, and (optionally) G0_vec at (beta, v).
    void eval_bv_state(
        const double *X, int cov_type, int subhazard, int order,
        const double *beta_eval, const double *v_eval,
        bool build_h0_zz_blocks, bool write_h0_zz_to_schur_buf, bool use_precond,
        bool need_G0, bool need_mu_sum
    ) {
        if (need_G0) std::fill(G0_vec.begin(), G0_vec.end(), 0.0);
        if (need_mu_sum && order == 2) std::fill(mu_sum_cl.begin(), mu_sum_cl.end(), 0.0);

        H0_bb.setZero();
        H0_bz.setZero();
        std::fill(d0_z.begin(), d0_z.end(), 0.0);

        Eigen::MatrixXd &sbuf = solver.schur_buffer(write_h0_zz_to_schur_buf ? dim_Z : 0);
        if (write_h0_zz_to_schur_buf) sbuf.setZero();

        Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
        for (int k = 0; k < m; ++k) {
            const int v_col = (k < s - 1) ? k : (s - 1);
            const double *beta_k = beta_eval + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
            const double *v_k = v_eval + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);

            if (p > 0) {
                Eigen::Map<const Eigen::VectorXd> bk(beta_k, p);
                Eigen::Map<Eigen::VectorXd>(tmp_N1.data(), N).noalias() = Xm * bk;
            } else {
                std::fill_n(tmp_N1.data(), N, 0.0);
            }
            if (need_mu_sum && order == 2) {
                for (int r = 0; r < N; ++r) {
                    const double exb = std::exp(tmp_N1[static_cast<std::size_t>(r)]);
                    if (!R_FINITE(exb)) fhl::throw_error("Overflow in competing risks exp(X*beta)");
                    exp_Xbeta[static_cast<std::size_t>(r)] = exb;
                }
            }
            double *ee_k = exp_eta[static_cast<std::size_t>(k)].data();
            for (int r = 0; r < N; ++r) {
                const double ev = std::exp(tmp_N1[static_cast<std::size_t>(r)] + v_k[group[static_cast<std::size_t>(r)]]);
                if (!R_FINITE(ev)) fhl::throw_error("Overflow in competing risks exp(eta)");
                ee_k[r] = ev;
            }

            const int ny = num_ys[static_cast<std::size_t>(k)];
            const int *hi_k = his[static_cast<std::size_t>(k)].data();
            const double *dk = ds[static_cast<std::size_t>(k)].data();
            double *den_k = denom_k[static_cast<std::size_t>(k)].data();
            double *lam_k = lambda_0[static_cast<std::size_t>(k)].data();
            double *ask = as_k[static_cast<std::size_t>(k)].data();
            double *Lam_k = Lambda_0[static_cast<std::size_t>(k)].data();

            cr_risk_backward(hi_k, N, ny, subhazard, u_ipcw.data(), g_y.data(), ee_k, den_k, risk_pool[0]);
            for (int j = 0; j < ny; ++j) {
                if (!R_FINITE(den_k[j]) || den_k[j] <= 0.0) {
                    fhl::throw_error("Degenerate risk-set denominator in fhl_fit_competing_risks");
                }
                lam_k[j] = dk[j] / den_k[j];
                ask[j] = (lam_k[j] * lam_k[j]) / dk[j];
            }
            cr_risk_forward(hi_k, N, ny, subhazard, u_ipcw.data(), g_y.data(), lam_k, Lam_k, risk_pool[0]);
            if (need_mu_sum && order == 2) {
                for (int r = 0; r < N; ++r) {
                    mu_sum_cl[static_cast<std::size_t>(group[static_cast<std::size_t>(r)])] +=
                        Lam_k[r] * exp_Xbeta[static_cast<std::size_t>(r)];
                }
            }

            const int x_off = k * p;
            const int z_off = (cov_type == 0) ? 0 : (k * n);
            if (build_h0_zz_blocks) {
                const int blk_idx = (cov_type == 0) ? 0 : k;
                const bool add_zz = (cov_type == 0 && k > 0);
                cr_gram_sweep_blocks(
                    X, group.data(), cl_idx, N, p, n, hi_k, ny, subhazard, u_ipcw.data(), g_y.data(),
                    ee_k, Lam_k, ask,
                    H0_bb.block(x_off, x_off, p, p),
                    H0_bz.block(x_off, z_off, p, n),
                    H0_zz_blocks[static_cast<std::size_t>(blk_idx)],
                    add_zz, F_buf, X_sc_buf, risk_pool, tmp_N_pool, nth
                );
            } else {
                // Assemble H0_bb, H0_bz (always needed), and optionally H0_zz into schur_buf (for Tier-L Step B).
                if (F_buf.rows() < ny || F_buf.cols() < p + n) F_buf.resize(ny, p + n);
                auto FX = F_buf.block(0, 0, ny, p);
                auto FZ = F_buf.block(0, p, ny, n);
                cr_build_FX(X, N, p, hi_k, ny, subhazard, u_ipcw.data(), g_y.data(), ee_k, FX, risk_pool, tmp_N_pool, nth);
                cr_build_FZ(cl_idx, hi_k, ny, subhazard, u_ipcw.data(), g_y.data(), ee_k, FZ, nth);
                for (int j = 0; j < p + n; ++j) {
                    double *col = F_buf.col(j).data();
                    for (int r = 0; r < ny; ++r) col[r] *= std::sqrt(ask[r]);
                }
                if (p > 0) {
                    if (X_sc_buf.rows() < N || X_sc_buf.cols() < p) X_sc_buf.resize(N, p);
                    auto X_sc = X_sc_buf.topLeftCorner(N, p);
                    for (int j = 0; j < p; ++j) {
                        const double *xj = X + static_cast<std::size_t>(j) * static_cast<std::size_t>(N);
                        double *xsj = X_sc.col(j).data();
                        for (int i = 0; i < N; ++i) xsj[i] = ee_k[i] * Lam_k[i] * xj[i];
                    }
                    H0_bb.block(x_off, x_off, p, p).noalias() = Xm.transpose() * X_sc - FX.transpose() * FX;
                    for (int j = 0; j < p; ++j) {
                        const double *xsj = X_sc.col(j).data();
                        for (int i = 0; i < N; ++i) {
                            H0_bz(x_off + j, z_off + group[static_cast<std::size_t>(i)]) += xsj[i];
                        }
                    }
                    H0_bz.block(x_off, z_off, p, n).noalias() -= FX.transpose() * FZ;
                }
                for (int i = 0; i < N; ++i) {
                    d0_z[static_cast<std::size_t>(z_off + group[static_cast<std::size_t>(i)])] +=
                        ee_k[i] * Lam_k[i];
                }
                if (write_h0_zz_to_schur_buf) {
                    if (cov_type >= 2 && use_precond) {
                        Gzz_scratch.setZero();
                        for (int i = 0; i < N; ++i) Gzz_scratch(group[static_cast<std::size_t>(i)], group[static_cast<std::size_t>(i)]) += ee_k[i] * Lam_k[i];
                        Gzz_scratch.selfadjointView<Eigen::Lower>().rankUpdate(FZ.transpose(), -1.0);
                        Gzz_scratch.triangularView<Eigen::StrictlyUpper>() =
                            Gzz_scratch.triangularView<Eigen::StrictlyLower>().transpose();
                        for (int c2 = 0; c2 < m_s; ++c2) {
                            const double d2 = D_sig[k + static_cast<std::size_t>(m_s) * c2];
                            if (d2 == 0.0) continue;
                            for (int c1 = 0; c1 < m_s; ++c1) {
                                const double d12 = D_sig[c1 + static_cast<std::size_t>(m_s) * k] * d2;
                                if (d12 != 0.0) {
                                    sbuf.block(c1 * n, c2 * n, n, n).noalias() += d12 * Gzz_scratch;
                                }
                            }
                        }
                    } else {
                        for (int i = 0; i < N; ++i) {
                            const int idx = z_off + group[static_cast<std::size_t>(i)];
                            sbuf(idx, idx) += ee_k[i] * Lam_k[i];
                        }
                        auto sblk = sbuf.block(z_off, z_off, n, n);
                        constexpr int kPan = 64;
                        if (n >= 128) {
                            const int n_pan = (n + kPan - 1) / kPan;
                            FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1))
                            for (int pan = 0; pan < n_pan; ++pan) {
                                const int j0 = pan * kPan;
                                const int len = std::min(kPan, n - j0);
                                const int rows = n - j0;
                                sblk.block(j0, j0, rows, len).noalias() -=
                                    FZ.rightCols(rows).transpose() * FZ.middleCols(j0, len);
                            }
                        } else {
                            sblk.selfadjointView<Eigen::Lower>().rankUpdate(FZ.transpose(), -1.0);
                        }
                        sblk.triangularView<Eigen::StrictlyUpper>() = sblk.triangularView<Eigen::StrictlyLower>().transpose();
                    }
                }
            }

            if (need_G0) {
                const double *del_k = deltas[static_cast<std::size_t>(k)].data();
                for (int r = 0; r < N; ++r) {
                    tmp_N2[static_cast<std::size_t>(r)] = del_k[r] - ee_k[r] * Lam_k[r];
                }
                if (p > 0) {
                    Eigen::Map<const Eigen::VectorXd> rvec(tmp_N2.data(), N);
                    Eigen::Map<Eigen::VectorXd>(G0_vec.data() + x_off, p).noalias() = Xm.transpose() * rvec;
                }
                for (int r = 0; r < N; ++r) {
                    G0_vec[static_cast<std::size_t>(mp + z_off + group[static_cast<std::size_t>(r)])] +=
                        tmp_N2[static_cast<std::size_t>(r)];
                }
            }
        }
    }

    // Matrix-free H0_zz * v_z using cached exp_eta, Lambda_0, as_k.
    void apply_h0zz_mv(int cov_type, int subhazard, const double *v_z, double *out_z) {
        std::fill_n(out_z, dim_Z, 0.0);
        for (int k = 0; k < m; ++k) {
            const int z_off = (cov_type == 0) ? 0 : (k * n);
            const double *vk = v_z + z_off;
            double *ok = out_z + z_off;
            const double *ee_k = exp_eta[static_cast<std::size_t>(k)].data();
            const double *Lam_k = Lambda_0[static_cast<std::size_t>(k)].data();
            const double *ask = as_k[static_cast<std::size_t>(k)].data();
            const int ny = num_ys[static_cast<std::size_t>(k)];
            const int *hi_k = his[static_cast<std::size_t>(k)].data();

            for (int i = 0; i < N; ++i) {
                tmp_N1[static_cast<std::size_t>(i)] = ee_k[i] * vk[group[static_cast<std::size_t>(i)]];
            }
            cr_risk_backward(hi_k, N, ny, subhazard, u_ipcw.data(), g_y.data(),
                             tmp_N1.data(), tmp_N2.data(), risk_pool[0]);
            for (int j = 0; j < ny; ++j) tmp_N2[static_cast<std::size_t>(j)] *= ask[j];
            cr_risk_forward(hi_k, N, ny, subhazard, u_ipcw.data(), g_y.data(),
                            tmp_N2.data(), tmp_N3.data(), risk_pool[0]);
            for (int i = 0; i < N; ++i) {
                const int g = group[static_cast<std::size_t>(i)];
                ok[g] += ee_k[i] * (Lam_k[i] * vk[g] - tmp_N3[static_cast<std::size_t>(i)]);
            }
        }
    }

    // Apply H0_zz * v_z using H0_zz_blocks when dim_Z <= 2000, or matrix-free when dim_Z > 2000.
    void h0zz_mv(int cov_type, int subhazard, const double *v_z, double *out_z) {
        if (dim_Z <= 2000) {
            if (cov_type == 0) {
                Eigen::Map<const Eigen::VectorXd> vz(v_z, n);
                Eigen::Map<Eigen::VectorXd>(out_z, n).noalias() = H0_zz_blocks[0] * vz;
            } else {
                for (int k = 0; k < m; ++k) {
                    Eigen::Map<const Eigen::VectorXd> vz(v_z + k * n, n);
                    Eigen::Map<Eigen::VectorXd>(out_z + k * n, n).noalias() =
                        H0_zz_blocks[static_cast<std::size_t>(k)] * vz;
                }
            }
        } else {
            apply_h0zz_mv(cov_type, subhazard, v_z, out_z);
        }
    }

    // Assemble H_zz (or H_sc_zz) into schur_buffer(dim_Z) and H_sc_bz when use_precond.
    void assemble_schur_buf_from_h0zz_blocks(int cov_type, bool use_precond) {
        Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        if (!use_precond) {
            if (cov_type == 0) {
                sbuf = H0_zz_blocks[0];
            } else {
                sbuf.setZero();
                for (int k = 0; k < m; ++k) {
                    sbuf.block(k * n, k * n, n, n) = H0_zz_blocks[static_cast<std::size_t>(k)];
                }
            }
            for (int c2 = 0; c2 < m_s; ++c2) {
                for (int c1 = 0; c1 < m_s; ++c1) {
                    const double sval = SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                    if (sval != 0.0) sbuf.block(c1 * n, c2 * n, n, n).diagonal().array() += sval;
                }
            }
        } else {
            // H_sc_zz = I + (D_sig kron I_n) * blkdiag(H0_zz_blocks) * (D_sig kron I_n)
            sbuf.setZero();
            for (int c2 = 0; c2 < m_s; ++c2) {
                for (int c1 = 0; c1 < m_s; ++c1) {
                    auto blk = sbuf.block(c1 * n, c2 * n, n, n);
                    for (int k = 0; k < m; ++k) {
                        const double d12 = D_sig[c1 + static_cast<std::size_t>(m_s) * k] *
                                           D_sig[k + static_cast<std::size_t>(m_s) * c2];
                        if (d12 != 0.0) blk.noalias() += d12 * H0_zz_blocks[static_cast<std::size_t>(k)];
                    }
                    if (c1 == c2) blk.diagonal().array() += 1.0;
                }
            }
        }
    }

    void update_h_sc_bz() {
        Eigen::Map<const Eigen::MatrixXd> Dm(D_sig.data(), m_s, m_s);
        for (int c = 0; c < m_s; ++c) {
            H_sc_bz.middleCols(c * n, n).setZero();
            for (int k = 0; k < m_s; ++k) {
                const double dkc = Dm(k, c);
                if (dkc != 0.0) H_sc_bz.middleCols(c * n, n).noalias() += dkc * H0_bz.middleCols(k * n, n);
            }
        }
    }

    // Solve-only 1-buf Schur (used in Step A for dim_Z <= 2000 or PCG fallback).
    bool solve_only_1buf(
        bool use_precond, const double *rhs_b, const double *rhs_z,
        double *out_b, double *out_z
    ) {
        Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        if (!fhl::SchurSolver::chol_inplace(sbuf)) return false;

        const Eigen::MatrixXd &B_eff = use_precond ? H_sc_bz : H0_bz;
        const bool have_z = (rhs_z != nullptr);
        const int ncols = mp + (have_z ? 1 : 0);
        if (ncols > 0) {
            if (mp > 0) Wu_solve.leftCols(mp).noalias() = B_eff.transpose();
            if (have_z) Wu_solve.col(mp) = Eigen::Map<const Eigen::VectorXd>(rhs_z, dim_Z);
            auto Wu_sub = Wu_solve.leftCols(ncols);
            fhl::SchurSolver::llt_solve_from_lower(sbuf, Wu_sub);
            if (!Wu_sub.allFinite()) return false;
        }
        if (mp > 0) {
            S_mat.noalias() = H0_bb - B_eff * Wu_solve.leftCols(mp);
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_mat);
            if (llt_s.info() != Eigen::Success) return false;
            for (int i = 0; i < mp; ++i) {
                if (!std::isfinite(S_mat(i, i)) || S_mat(i, i) <= 0.0) return false;
            }
            if (rhs_b && (out_b || out_z)) {
                Eigen::Map<Eigen::VectorXd> ob(out_b ? out_b : pcg_step_b.data(), mp);
                ob = Eigen::Map<const Eigen::VectorXd>(rhs_b, mp);
                if (have_z) ob.noalias() -= B_eff * Wu_solve.col(mp);
                llt_s.solveInPlace(ob);
                if (!ob.allFinite()) return false;
                if (out_z) {
                    Eigen::Map<Eigen::VectorXd> oz(out_z, dim_Z);
                    if (have_z) oz.noalias() = Wu_solve.col(mp) - Wu_solve.leftCols(mp) * ob;
                    else oz.noalias() = -(Wu_solve.leftCols(mp) * ob);
                }
            }
        } else if (out_z) {
            if (have_z) std::copy_n(Wu_solve.col(0).data(), dim_Z, out_z);
            else std::fill_n(out_z, dim_Z, 0.0);
        }
        return true;
    }

    // Factor + invert 1-buf Schur: schur_buf holds H^{ZZ} (or H_sc^{ZZ}),
    // saves S_inv, W_b, P_sc_bz, P_bz, and logdet(H or H_sc).
    bool factor_and_invert_1buf(bool use_precond, double &logdet_out) {
        Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        if (!fhl::SchurSolver::chol_inplace(sbuf)) return false;
        double logdet_zz = 0.0;
        for (int i = 0; i < dim_Z; ++i) logdet_zz += std::log(sbuf(i, i));
        logdet_zz *= 2.0;

        const Eigen::MatrixXd &B_eff = use_precond ? H_sc_bz : H0_bz;
        if (mp > 0) {
            W_b.noalias() = B_eff.transpose();
            fhl::SchurSolver::llt_solve_from_lower(sbuf, W_b);
            if (!W_b.allFinite()) return false;

            S_mat.noalias() = H0_bb - B_eff * W_b;
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_mat);
            if (llt_s.info() != Eigen::Success) return false;
            double logdet_s = 0.0;
            for (int i = 0; i < mp; ++i) {
                const double dii = S_mat(i, i);
                if (!std::isfinite(dii) || dii <= 0.0) return false;
                logdet_s += std::log(dii);
            }
            logdet_s *= 2.0;
            logdet_out = logdet_zz + logdet_s;

            S_inv.setIdentity();
            llt_s.solveInPlace(S_inv);
            if (!S_inv.allFinite()) return false;

            if (use_precond) {
                P_sc_bz.noalias() = -S_inv * W_b.transpose();
                for (int c = 0; c < m_s; ++c) {
                    P_bz.middleCols(c * n, n).setZero();
                    for (int a = 0; a < m_s; ++a) {
                        const double dca = D_sig[a + static_cast<std::size_t>(m_s) * c];
                        if (dca != 0.0) P_bz.middleCols(c * n, n).noalias() += dca * P_sc_bz.middleCols(a * n, n);
                    }
                }
            } else {
                P_bz.noalias() = -S_inv * W_b.transpose();
            }
        } else {
            logdet_out = logdet_zz;
        }

        if (!fhl::SchurSolver::invert_lower_chol_inplace(sbuf, dim_Z, chol_work)) return false;
        if (mp > 0) {
            Eigen::MatrixXd Sinv_chol = S_inv;
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_si(Sinv_chol);
            if (llt_si.info() != Eigen::Success) return false;
            WbL_mat.noalias() = W_b * Sinv_chol.triangularView<Eigen::Lower>();
            sbuf.selfadjointView<Eigen::Lower>().rankUpdate(WbL_mat, 1.0);
        }
        sbuf.triangularView<Eigen::StrictlyUpper>() = sbuf.triangularView<Eigen::StrictlyLower>().transpose();
        return sbuf.allFinite();
    }

    // Tier-L (dim_Z > 2000) Step A deterministic PCG with m_s x m_s cluster block-Jacobi precond.
    bool solve_step_pcg_tier_l(
        int cov_type, int subhazard, bool use_precond,
        const double *rhs_b, const double *rhs_z,
        double *out_b, double *out_z
    ) {
        if (use_precond) update_h_sc_bz();

        for (int j = 0; j < n; ++j) {
            Eigen::MatrixXd &Bj = blk_jacobi[static_cast<std::size_t>(j)];
            if (!use_precond) {
                for (int c2 = 0; c2 < m_s; ++c2) {
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        double val = SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                        if (c1 == c2) val += d0_z[static_cast<std::size_t>(c1 * n + j)];
                        Bj(c1, c2) = val;
                    }
                }
            } else {
                Bj.setIdentity();
                for (int c2 = 0; c2 < m_s; ++c2) {
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        double acc = 0.0;
                        for (int k = 0; k < m_s; ++k) {
                            acc += D_sig[c1 + static_cast<std::size_t>(m_s) * k] *
                                   d0_z[static_cast<std::size_t>(k * n + j)] *
                                   D_sig[k + static_cast<std::size_t>(m_s) * c2];
                        }
                        Bj(c1, c2) += acc;
                    }
                }
            }
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_j(Bj);
            if (llt_j.info() != Eigen::Success) {
                Bj.setIdentity();
                for (int c = 0; c < m_s; ++c) {
                    const double d = use_precond ? 1.0 : std::max(1.0, d0_z[static_cast<std::size_t>(c * n + j)] +
                                                                  SigmaInv[c + static_cast<std::size_t>(m_s) * c]);
                    Bj(c, c) = 1.0 / d;
                }
            } else {
                Eigen::MatrixXd inv_j = Eigen::MatrixXd::Identity(m_s, m_s);
                llt_j.solveInPlace(inv_j);
                Bj = inv_j;
            }
        }

        auto precond_fn = [&](const double *r_in, double *z_out) {
            for (int j = 0; j < n; ++j) {
                const Eigen::MatrixXd &Pj = blk_jacobi[static_cast<std::size_t>(j)];
                for (int c1 = 0; c1 < m_s; ++c1) {
                    double s_val = 0.0;
                    for (int c2 = 0; c2 < m_s; ++c2) s_val += Pj(c1, c2) * r_in[c2 * n + j];
                    z_out[c1 * n + j] = s_val;
                }
            }
        };

        auto hzz_mv_fn = [&](const double *x, double *y) {
            if (!use_precond) {
                apply_h0zz_mv(cov_type, subhazard, x, y);
                cr_kron_mv_add(SigmaInv.data(), m_s, n, x, y, 1.0);
            } else {
                cr_kron_mv(D_sig.data(), m_s, n, x, tmp_Z1.data(), 1.0);
                apply_h0zz_mv(cov_type, subhazard, tmp_Z1.data(), tmp_Z2.data());
                cr_kron_mv(D_sig.data(), m_s, n, tmp_Z2.data(), y, 1.0);
                for (int i = 0; i < dim_Z; ++i) y[i] += x[i];
            }
        };

        const double *B_eff = use_precond ? H_sc_bz.data() : H0_bz.data();
        const fhl::PcgConfig cfg{800, 1e-12, 1e-14};
        return solver.solve_schur_pcg(
            mp, dim_Z, H0_bb.data(), B_eff, rhs_b, rhs_z,
            hzz_mv_fn, precond_fn, out_b, out_z, nullptr, nullptr, cfg, nth
        );
    }

    // Apply H_zz^{-1} * z (or H_sc_zz^{-1} * z) using schur_buf (H^{ZZ}) + W_b * (P_bz * z):
    // H_zz^{-1} = H^{ZZ} - W_b S^{-1} W_b^T = H^{ZZ} + W_b * P_bz_eff.
    void apply_hzz_inv(bool use_precond, const double *z_in, double *z_out) {
        const Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        Eigen::Map<const Eigen::VectorXd> zin(z_in, dim_Z);
        Eigen::Map<Eigen::VectorXd> zout(z_out, dim_Z);
        zout.noalias() = sbuf * zin;
        if (mp > 0) {
            const Eigen::MatrixXd &P_eff = use_precond ? P_sc_bz : P_bz;
            Eigen::Map<Eigen::VectorXd> tmp_b(pcg_step_b.data(), mp);
            tmp_b.noalias() = P_eff * zin;
            zout.noalias() += W_b * tmp_b;
        }
    }

    // Apply H^{-1} * [x_b; x_z] -> [y_b; y_z] (in unscaled coordinates).
    void apply_h_inv_vec(bool use_precond, const double *x_in, double *y_out) {
        const Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        Eigen::Map<const Eigen::VectorXd> xz(x_in + mp, dim_Z);
        if (mp > 0) {
            Eigen::Map<const Eigen::VectorXd> xb(x_in, mp);
            Eigen::Map<Eigen::VectorXd> yb(y_out, mp);
            yb.noalias() = S_inv * xb + P_bz * xz;
        }
        Eigen::Map<Eigen::VectorXd> yz(y_out + mp, dim_Z);
        if (!use_precond) {
            yz.noalias() = sbuf * xz;
        } else {
            cr_kron_mv(D_sig.data(), m_s, n, x_in + mp, tmp_Z1.data(), 1.0);
            Eigen::Map<const Eigen::VectorXd> tz1(tmp_Z1.data(), dim_Z);
            Eigen::Map<Eigen::VectorXd> tz2(tmp_Z2.data(), dim_Z);
            tz2.noalias() = sbuf * tz1;
            cr_kron_mv(D_sig.data(), m_s, n, tmp_Z2.data(), y_out + mp, 1.0);
        }
        if (mp > 0) {
            Eigen::Map<const Eigen::VectorXd> xb(x_in, mp);
            yz.noalias() += P_bz.transpose() * xb;
        }
    }

    // Apply H^{-1} * Y_mat (dim_H x ncols) -> A_mat (dim_H x ncols) in unscaled coordinates.
    void apply_h_inv_mat(
        bool use_precond, int ncols,
        const Eigen::Ref<const Eigen::MatrixXd> &Y,
        Eigen::Ref<Eigen::MatrixXd> A,
        Eigen::MatrixXd &Z_tmp
    ) {
        const Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        auto Yb = Y.topRows(mp);
        auto Yz = Y.bottomRows(dim_Z);
        if (mp > 0) {
            A.topRows(mp).noalias() = S_inv * Yb + P_bz * Yz;
        }
        if (!use_precond) {
            A.bottomRows(dim_Z).noalias() = sbuf * Yz;
        } else {
            if (Z_tmp.rows() < dim_Z || Z_tmp.cols() < ncols) Z_tmp.resize(dim_Z, ncols);
            auto Zt = Z_tmp.topLeftCorner(dim_Z, ncols);
            for (int c = 0; c < m_s; ++c) {
                Zt.middleRows(c * n, n).setZero();
                for (int a = 0; a < m_s; ++a) {
                    const double dca = D_sig[c + static_cast<std::size_t>(m_s) * a];
                    if (dca != 0.0) Zt.middleRows(c * n, n).noalias() += dca * Yz.middleRows(a * n, n);
                }
            }
            A.bottomRows(dim_Z).noalias() = sbuf * Zt;
            for (int c = 0; c < m_s; ++c) {
                Zt.middleRows(c * n, n).setZero();
                for (int a = 0; a < m_s; ++a) {
                    const double dca = D_sig[c + static_cast<std::size_t>(m_s) * a];
                    if (dca != 0.0) Zt.middleRows(c * n, n).noalias() += dca * A.bottomRows(dim_Z).middleRows(a * n, n);
                }
            }
            A.bottomRows(dim_Z) = Zt;
        }
        if (mp > 0) {
            A.bottomRows(dim_Z).noalias() += P_bz.transpose() * Yb;
        }
    }

    // Extract b columns [j0 .. j0 + b - 1] of H^{-1} into W_pan (dim_H x b).
    void extract_h_inv_panel(bool use_precond, int j0, int b, Eigen::Ref<Eigen::MatrixXd> W_pan) {
        const Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        for (int t = 0; t < b; ++t) {
            const int col = j0 + t;
            if (col < mp) {
                W_pan.col(t).head(mp) = S_inv.col(col);
                W_pan.col(t).tail(dim_Z) = P_bz.row(col).transpose();
            } else {
                const int zc = col - mp;
                if (mp > 0) W_pan.col(t).head(mp) = P_bz.col(zc);
                if (!use_precond) {
                    W_pan.col(t).tail(dim_Z) = sbuf.col(zc);
                } else {
                    const int c_blk = zc / n;
                    const int j_cl = zc % n;
                    Eigen::Map<Eigen::VectorXd> tz1(tmp_Z1.data(), dim_Z);
                    tz1.setZero();
                    for (int a = 0; a < m_s; ++a) {
                        const double dac = D_sig[a + static_cast<std::size_t>(m_s) * c_blk];
                        if (dac != 0.0) tz1.noalias() += dac * sbuf.col(a * n + j_cl);
                    }
                    cr_kron_mv(D_sig.data(), m_s, n, tmp_Z1.data(), W_pan.col(t).data() + mp, 1.0);
                }
            }
        }
    }

    // Cancellation-free C_aa[a] via cluster panels when lam_a is tiny, else O(n m_s^2) from schur_buf.
    double compute_C_aa(int cov_type, int subhazard, int a) {
        const double lam_a = eig_vals_curr[static_cast<std::size_t>(a)];
        const Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        if (lam_a > 1e-4) {
            double tr_vv = 0.0;
            for (int j = 0; j < n; ++j) {
                double q_j = 0.0;
                for (int c1 = 0; c1 < m_s; ++c1) {
                    const double v1 = eig_vecs_curr[c1 + static_cast<std::size_t>(m_s) * a];
                    for (int c2 = 0; c2 < m_s; ++c2) {
                        q_j += v1 * sbuf(c1 * n + j, c2 * n + j) * eig_vecs_curr[c2 + static_cast<std::size_t>(m_s) * a];
                    }
                }
                tr_vv += (1.0 - q_j);
            }
            return -(1.0 / lam_a) * tr_vv;
        }

        // Cancellation-free panel computation for tiny lam_a:
        // C_aa[a] = -(1 / sqrt(lam_a)) * sum_j <W_a[:, j], Y_a[:, j]>
        const int b_max = std::min(64, n);
        Eigen::MatrixXd W_pan(dim_H, b_max), Y_pan(dim_H, b_max);
        Eigen::MatrixXd Ez_pan(n, b_max), H0Ez_pan(n, b_max);
        double dot_sum = 0.0;
        for (int j0 = 0; j0 < n; j0 += b_max) {
            const int b = std::min(b_max, n - j0);
            auto Wp = W_pan.leftCols(b);
            auto Yp = Y_pan.leftCols(b);
            for (int t = 0; t < b; ++t) {
                const int j = j0 + t;
                if (mp > 0) {
                    Wp.col(t).head(mp).setZero();
                    for (int c = 0; c < m_s; ++c) {
                        const double vca = eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                        Wp.col(t).head(mp).noalias() += vca * P_sc_bz.col(c * n + j);
                    }
                }
                Wp.col(t).tail(dim_Z).setZero();
                for (int c = 0; c < m_s; ++c) {
                    const double vca = eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                    Wp.col(t).tail(dim_Z).noalias() += vca * sbuf.col(c * n + j);
                }
            }
            Yp.setZero();
            for (int t = 0; t < b; ++t) {
                const int j = j0 + t;
                for (int c = 0; c < m_s; ++c) {
                    const double vca = eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                    if (mp > 0) Yp.col(t).head(mp).noalias() += vca * H0_bz.col(c * n + j);
                }
            }
            for (int k = 0; k < m; ++k) {
                const double vka = eig_vecs_curr[k + static_cast<std::size_t>(m_s) * a];
                if (vka == 0.0) continue;
                auto Ezk = Ez_pan.leftCols(b);
                auto H0k = H0Ez_pan.leftCols(b);
                Ezk.setZero();
                H0k.setZero();
                for (int t = 0; t < b; ++t) Ezk(j0 + t, t) = vka;
                cr_gram_apply_cols_accum(
                    nullptr, group.data(), N, 0,
                    his[static_cast<std::size_t>(k)].data(), num_ys[static_cast<std::size_t>(k)],
                    subhazard, u_ipcw.data(), g_y.data(),
                    exp_eta[static_cast<std::size_t>(k)].data(),
                    Lambda_0[static_cast<std::size_t>(k)].data(),
                    as_k[static_cast<std::size_t>(k)].data(),
                    nullptr, nullptr, nullptr, 0, b,
                    Ezk, H0k,
                    U_buf, R_buf, Tw_buf, Tdw_buf, risk_pool, nth
                );
                for (int c1 = 0; c1 < m_s; ++c1) {
                    const double d1k = D_sig[c1 + static_cast<std::size_t>(m_s) * k];
                    if (d1k != 0.0) {
                        Yp.middleRows(mp + c1 * n, n).noalias() += d1k * H0k;
                    }
                }
            }
            (void)cov_type;
            dot_sum += fhl::fast_det_dot(dim_H * b, Wp.data(), Yp.data(), dot_buf, nth);
        }
        return -(1.0 / std::sqrt(lam_a)) * dot_sum;
    }

    // Build m_s^4 tensor for T_pure when use_precond:
    // T_pure(u1, u2) = -sum_{a,b,c,d} Tensor[a,c,d,b] * M1[c,d] * M2[b,a]
    // where M_u = D_sig_inv * B_u * D_sig_inv (for T_sc) or B_u (for cancellation-free T_R).
    void compute_T_pure_tensor(
        const double *X, int cov_type, int subhazard, bool use_sc_fast,
        std::vector<double> &tensor_out
    ) {
        const std::size_t ms4 = static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s) *
                                static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s);
        tensor_out.assign(ms4, 0.0);
        const Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);

        if (use_sc_fast) {
            // T_sc[a, c, d, b] = sum_{i,j} (I - HZZ_sc_inv)[a*n+i, c*n+j] * (I - HZZ_sc_inv)[b*n+i, d*n+j]
            for (int a = 0; a < m_s; ++a) {
                for (int c = 0; c < m_s; ++c) {
                    for (int d = 0; d < m_s; ++d) {
                        for (int b = 0; b < m_s; ++b) {
                            double acc = 0.0;
                            for (int j = 0; j < n; ++j) {
                                const double *col1 = sbuf.col(c * n + j).data() + a * n;
                                const double *col2 = sbuf.col(d * n + j).data() + b * n;
                                for (int i = 0; i < n; ++i) {
                                    const double v1 = ((a == c && i == j) ? 1.0 : 0.0) - col1[i];
                                    const double v2 = ((b == d && i == j) ? 1.0 : 0.0) - col2[i];
                                    acc += v1 * v2;
                                }
                            }
                            tensor_out[cr_idx4(a, c, d, b, m_s)] = acc;
                        }
                    }
                }
            }
            return;
        }

        // Cancellation-free cluster-panel R_ZZ = H0_ZZ - H0_Z^T * H^{-1} * H0_Z (when lam_min <= 1e-4)
        const int b_cl_max = std::max(1, std::min(64 / std::max(1, m_s), n));
        const int w_max = b_cl_max * m_s;
        Eigen::MatrixXd Z0_pan(dim_H, w_max), HZ0_pan(dim_H, w_max), R_pan(dim_Z, w_max), Z_tmp;
        Eigen::MatrixXd E_k(p + n, w_max), Out_k(p + n, w_max);

        for (int j0 = 0; j0 < n; j0 += b_cl_max) {
            const int b_cl = std::min(b_cl_max, n - j0);
            const int w = b_cl * m_s;
            auto Z0 = Z0_pan.leftCols(w);
            auto HZ0 = HZ0_pan.leftCols(w);
            auto Rp = R_pan.leftCols(w);
            Z0.setZero();
            for (int c = 0; c < m_s; ++c) {
                for (int t = 0; t < b_cl; ++t) {
                    const int col_z = c * n + (j0 + t);
                    const int col_p = c * b_cl + t;
                    if (mp > 0) Z0.col(col_p).head(mp) = H0_bz.col(col_z);
                }
            }
            for (int k = 0; k < m; ++k) {
                const int z_off = (cov_type == 0) ? 0 : (k * n);
                auto Ek = E_k.leftCols(b_cl);
                auto Ok = Out_k.leftCols(b_cl);
                Ek.setZero();
                Ok.setZero();
                for (int t = 0; t < b_cl; ++t) Ek(p + j0 + t, t) = 1.0;
                cr_gram_apply_cols_accum(
                    X, group.data(), N, p,
                    his[static_cast<std::size_t>(k)].data(), num_ys[static_cast<std::size_t>(k)],
                    subhazard, u_ipcw.data(), g_y.data(),
                    exp_eta[static_cast<std::size_t>(k)].data(),
                    Lambda_0[static_cast<std::size_t>(k)].data(),
                    as_k[static_cast<std::size_t>(k)].data(),
                    nullptr, nullptr, nullptr, 0, b_cl, Ek, Ok,
                    U_buf, R_buf, Tw_buf, Tdw_buf, risk_pool, nth
                );
                Z0.block(mp + z_off, k * b_cl, n, b_cl) = Ok.bottomRows(n);
            }
            apply_h_inv_mat(true, w, Z0, HZ0, Z_tmp);
            Rp = Z0.bottomRows(dim_Z);
            if (mp > 0) Rp.noalias() -= H0_bz.transpose() * HZ0.topRows(mp);
            for (int k = 0; k < m; ++k) {
                const int z_off = (cov_type == 0) ? 0 : (k * n);
                auto Ek = E_k.leftCols(w);
                auto Ok = Out_k.leftCols(w);
                Ek.topRows(p).setZero();
                Ek.bottomRows(n) = HZ0.middleRows(mp + z_off, n);
                Ok.setZero();
                cr_gram_apply_cols_accum(
                    X, group.data(), N, p,
                    his[static_cast<std::size_t>(k)].data(), num_ys[static_cast<std::size_t>(k)],
                    subhazard, u_ipcw.data(), g_y.data(),
                    exp_eta[static_cast<std::size_t>(k)].data(),
                    Lambda_0[static_cast<std::size_t>(k)].data(),
                    as_k[static_cast<std::size_t>(k)].data(),
                    nullptr, nullptr, nullptr, 0, w, Ek, Ok,
                    U_buf, R_buf, Tw_buf, Tdw_buf, risk_pool, nth
                );
                Rp.middleRows(z_off, n).noalias() -= Ok.bottomRows(n);
            }
            for (int a = 0; a < m_s; ++a) {
                for (int c = 0; c < m_s; ++c) {
                    for (int d = 0; d < m_s; ++d) {
                        for (int b = 0; b < m_s; ++b) {
                            double acc = 0.0;
                            for (int t = 0; t < b_cl; ++t) {
                                const double *col1 = Rp.col(c * b_cl + t).data() + a * n;
                                const double *col2 = Rp.col(d * b_cl + t).data() + b * n;
                                for (int i = 0; i < n; ++i) acc += col1[i] * col2[i];
                            }
                            tensor_out[cr_idx4(a, c, d, b, m_s)] += acc;
                        }
                    }
                }
            }
        }
    }

    // Precompute P_k, bPb_k, F0_k, FP0_k, dot_F0_FP0_k, c_ddw_k once per event k (for order > 0).
    void precompute_order_gt0_k(const double *X, int cov_type, int subhazard, bool use_precond) {
        const Eigen::MatrixXd &sbuf = solver.schur_buffer(dim_Z);
        Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);

        for (int k = 0; k < m; ++k) {
            const int x_off = k * p;
            const int z_off = (cov_type == 0) ? 0 : (k * n);
            const int r_g = p + n;
            const int ny = num_ys[static_cast<std::size_t>(k)];
            Eigen::MatrixXd &Pk = P_k_list[static_cast<std::size_t>(k)];
            if (p > 0) {
                Pk.topLeftCorner(p, p) = S_inv.block(x_off, x_off, p, p);
                Pk.topRightCorner(p, n) = P_bz.block(x_off, z_off, p, n);
                Pk.bottomLeftCorner(n, p) = P_bz.block(x_off, z_off, p, n).transpose();
            }
            if (!use_precond) {
                Pk.bottomRightCorner(n, n) = sbuf.block(z_off, z_off, n, n);
            } else {
                auto Pzz = Pk.bottomRightCorner(n, n);
                Pzz.setZero();
                for (int c2 = 0; c2 < m_s; ++c2) {
                    const double dk2 = D_sig[k + static_cast<std::size_t>(m_s) * c2];
                    if (dk2 == 0.0) continue;
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        const double d12 = D_sig[c1 + static_cast<std::size_t>(m_s) * k] * dk2;
                        if (d12 != 0.0) Pzz.noalias() += d12 * sbuf.block(c1 * n, c2 * n, n, n);
                    }
                }
            }

            // bPb_k[i] = b_i^T P_k b_i
            double *bPb = bPb_k_list[static_cast<std::size_t>(k)].data();
            if (p > 0) {
                if (X_sc_buf.rows() < N || X_sc_buf.cols() < p) X_sc_buf.resize(N, p);
                auto XP = X_sc_buf.topLeftCorner(N, p);
                XP.noalias() = Xm * Pk.topLeftCorner(p, p);
                for (int i = 0; i < N; ++i) {
                    const int g = group[static_cast<std::size_t>(i)];
                    double v = Pk(p + g, p + g);
                    for (int j = 0; j < p; ++j) {
                        v += Xm(i, j) * (XP(i, j) + 2.0 * Pk(j, p + g));
                    }
                    bPb[i] = v;
                }
            } else {
                for (int i = 0; i < N; ++i) bPb[i] = Pk(group[static_cast<std::size_t>(i)], group[static_cast<std::size_t>(i)]);
            }

            // F0_k (ny x (p+n)), FP0_k = F0_k * P_k
            Eigen::MatrixXd &F0k = F0_k_list[static_cast<std::size_t>(k)];
            Eigen::MatrixXd &FP0k = FP0_k_list[static_cast<std::size_t>(k)];
            const int *hi_k = his[static_cast<std::size_t>(k)].data();
            const double *ee_k = exp_eta[static_cast<std::size_t>(k)].data();
            const double *ask = as_k[static_cast<std::size_t>(k)].data();

            cr_build_FX(X, N, p, hi_k, ny, subhazard, u_ipcw.data(), g_y.data(), ee_k,
                        F0k.leftCols(p), risk_pool, tmp_N_pool, nth);
            cr_build_FZ(cl_idx, hi_k, ny, subhazard, u_ipcw.data(), g_y.data(), ee_k,
                        F0k.rightCols(n), nth);
            FP0k.noalias() = F0k * Pk;

            double *df0 = dot_F0_FP0_k_list[static_cast<std::size_t>(k)].data();
            for (int j = 0; j < ny; ++j) {
                df0[j] = F0k.row(j).dot(FP0k.row(j));
            }

            // c_ddw_k[i] = 2 * sum_t B[i, t] * (M * (a .* FP0_k))[i, t]
            double *cddw = c_ddw_k_list[static_cast<std::size_t>(k)].data();
            std::fill_n(cddw, N, 0.0);
            std::vector<double> col_ny(static_cast<std::size_t>(ny)), col_N(static_cast<std::size_t>(N));
            for (int t = 0; t < p; ++t) {
                const double *fp_col = FP0k.col(t).data();
                for (int j = 0; j < ny; ++j) col_ny[static_cast<std::size_t>(j)] = ask[j] * fp_col[j];
                cr_risk_forward_d(hi_k, N, ny, subhazard, u_ipcw.data(), g_y.data(),
                                  col_ny.data(), col_N.data(), risk_pool[0]);
                const double *xt = Xm.col(t).data();
                for (int i = 0; i < N; ++i) cddw[i] += 2.0 * xt[i] * col_N[static_cast<std::size_t>(i)];
            }
            if (!subhazard) {
                std::vector<double> pref_g(static_cast<std::size_t>(ny + 1));
                for (int g_col = 0; g_col < n; ++g_col) {
                    const int beg = cl_idx.head[static_cast<std::size_t>(g_col)];
                    const int end = cl_idx.head[static_cast<std::size_t>(g_col + 1)];
                    if (beg >= end) continue;
                    int max_hi = 0;
                    for (int idx = beg; idx < end; ++idx) {
                        max_hi = std::max(max_hi, hi_k[cl_idx.obs[static_cast<std::size_t>(idx)]]);
                    }
                    const double *fp_col = FP0k.col(p + g_col).data();
                    pref_g[0] = 0.0;
                    double acc = 0.0;
                    for (int j = 0; j < max_hi; ++j) {
                        acc += ask[j] * fp_col[j];
                        pref_g[static_cast<std::size_t>(j + 1)] = acc;
                    }
                    for (int idx = beg; idx < end; ++idx) {
                        const int i = cl_idx.obs[static_cast<std::size_t>(idx)];
                        cddw[i] += 2.0 * pref_g[static_cast<std::size_t>(hi_k[i])];
                    }
                }
            } else {
                std::vector<double> pref_g(static_cast<std::size_t>(ny + 1)), suf_g(static_cast<std::size_t>(ny + 1));
                for (int g_col = 0; g_col < n; ++g_col) {
                    const int beg = cl_idx.head[static_cast<std::size_t>(g_col)];
                    const int end = cl_idx.head[static_cast<std::size_t>(g_col + 1)];
                    if (beg >= end) continue;
                    const double *fp_col = FP0k.col(p + g_col).data();
                    pref_g[0] = 0.0;
                    double ap = 0.0;
                    for (int j = 0; j < ny; ++j) {
                        ap += ask[j] * fp_col[j];
                        pref_g[static_cast<std::size_t>(j + 1)] = ap;
                    }
                    suf_g[static_cast<std::size_t>(ny)] = 0.0;
                    double asu = 0.0;
                    for (int j = ny - 1; j >= 0; --j) {
                        asu += g_y[j] * ask[j] * fp_col[j];
                        suf_g[static_cast<std::size_t>(j)] = asu;
                    }
                    for (int idx = beg; idx < end; ++idx) {
                        const int i = cl_idx.obs[static_cast<std::size_t>(idx)];
                        const int h = hi_k[i];
                        cddw[i] += 2.0 * (pref_g[static_cast<std::size_t>(h)] + u_ipcw[i] * suf_g[static_cast<std::size_t>(h)]);
                    }
                }
            }
            (void)r_g;
        }
    }
};

SEXP fhl_fit_competing_risks_impl(
    SEXP X_s, SEXP group_s, SEXP n_s, SEXP time_s, SEXP index_s,
    SEXP y_list, SEXP d_list, SEXP beta_init_s, SEXP theta_init_s,
    SEXP v_init_s, SEXP order_s, SEXP cov_type_s, SEXP subhazard_s,
    SEXP max_iter_s, SEXP tol_s, SEXP ipcw_left_s, SEXP exact_deriv_s
) {
    if (!Rf_isMatrix(X_s) || !Rf_isReal(X_s)) fhl::throw_error("X must be a numeric matrix in fhl_fit_competing_risks");
    if (!Rf_isInteger(group_s)) fhl::throw_error("group must be an integer vector in fhl_fit_competing_risks");
    if (!Rf_isReal(time_s) || !Rf_isInteger(index_s)) fhl::throw_error("Invalid time/index types in fhl_fit_competing_risks");
    if (TYPEOF(y_list) != VECSXP || TYPEOF(d_list) != VECSXP) fhl::throw_error("y_list and d_list must be lists");
    if (TYPEOF(beta_init_s) != REALSXP || TYPEOF(theta_init_s) != REALSXP || TYPEOF(v_init_s) != REALSXP) {
        fhl::throw_error("Initial values beta, theta, v must be numeric in fhl_fit_competing_risks");
    }
    if (Rf_length(n_s) != 1 || Rf_length(order_s) != 1 || Rf_length(cov_type_s) != 1 ||
        Rf_length(subhazard_s) != 1 || Rf_length(max_iter_s) != 1 || Rf_length(tol_s) != 1 ||
        Rf_length(ipcw_left_s) != 1 || Rf_length(exact_deriv_s) != 1) {
        fhl::throw_error("Scalar parameters must have length 1 in fhl_fit_competing_risks");
    }

    const int N = Rf_nrows(X_s);
    const int p = Rf_ncols(X_s);
    const int n = Rf_asInteger(n_s);
    const int m = LENGTH(y_list);
    const int order = Rf_asInteger(order_s);
    const int cov_type = Rf_asInteger(cov_type_s);
    const int subhazard_raw = Rf_asInteger(subhazard_s);
    if (subhazard_raw == NA_INTEGER) {
        fhl::throw_error("subhazard must be a non-NA logical or integer scalar in fhl_fit_competing_risks");
    }
    const int subhazard = (subhazard_raw != 0) ? 1 : 0;
    const int max_iter = Rf_asInteger(max_iter_s);
    const double tol = Rf_asReal(tol_s);
    const int ipcw_left_raw = Rf_asInteger(ipcw_left_s);
    if (ipcw_left_raw == NA_INTEGER) {
        fhl::throw_error("ipcw_left must be a non-NA logical or integer scalar in fhl_fit_competing_risks");
    }
    const int ipcw_left = (ipcw_left_raw != 0) ? 1 : 0;
    const int exact_deriv_raw = Rf_asInteger(exact_deriv_s);
    if (exact_deriv_raw == NA_INTEGER) {
        fhl::throw_error("exact_deriv must be a non-NA logical or integer scalar in fhl_fit_competing_risks");
    }
    const bool exact_deriv = (exact_deriv_raw != 0);

    if (N <= 0 || p <= 0 || n == NA_INTEGER || n <= 0 || m <= 0 ||
        max_iter == NA_INTEGER || max_iter <= 0) {
        fhl::throw_error("Invalid dimensions in fhl_fit_competing_risks");
    }
    if (!R_FINITE(tol) || tol <= 0.0) {
        fhl::throw_error("tol must be positive finite in fhl_fit_competing_risks");
    }
    if (LENGTH(group_s) != N || LENGTH(time_s) != N || LENGTH(index_s) != N || LENGTH(d_list) != m) {
        fhl::throw_error("Length mismatch in fhl_fit_competing_risks");
    }
    if (order == NA_INTEGER || order < 0 || order > 2 ||
        cov_type == NA_INTEGER || cov_type < 0 || cov_type > 3) {
        fhl::throw_error("Invalid order or cov_type in fhl_fit_competing_risks");
    }
    if (subhazard != 0 && (m != 1 || cov_type != 0)) {
        fhl::throw_error("subhazard = 1 requires m == 1 and cov_type == 0");
    }
    if (cov_type == 2 && m < 2) {
        fhl::throw_error("cov_type == 2 (exchangeable) requires at least 2 competing events (m >= 2)");
    }

    int s_chk = 1;
    if (cov_type == 1) s_chk = m;
    else if (cov_type == 2) s_chk = m + 1;
    else if (cov_type == 3) {
        if (m > 46340) fhl::throw_error("Too many competing events m in fhl_fit_competing_risks");
        s_chk = (m * (m + 1)) / 2;
    }
    if (order == 2 && cov_type != 0) {
        fhl::throw_error("order == 2 requires s == 1 (frailty.cov = 'none')");
    }
    const int m_s_chk = std::min(m, s_chk);
    const std::size_t exp_beta_len = fhl::checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(m), "beta_init");
    const std::size_t exp_theta_len = fhl::checked_mul_size(static_cast<std::size_t>(m_s_chk), static_cast<std::size_t>(m_s_chk), "theta_init");
    const std::size_t exp_v_len = fhl::checked_mul_size(static_cast<std::size_t>(n), static_cast<std::size_t>(m_s_chk), "v_init");
    if (!Rf_isMatrix(beta_init_s) || !Rf_isMatrix(theta_init_s) || !Rf_isMatrix(v_init_s) ||
        Rf_nrows(beta_init_s) != p || Rf_ncols(beta_init_s) != m ||
        Rf_nrows(theta_init_s) != m_s_chk || Rf_ncols(theta_init_s) != m_s_chk ||
        Rf_nrows(v_init_s) != n || Rf_ncols(v_init_s) != m_s_chk ||
        static_cast<std::size_t>(Rf_xlength(beta_init_s)) != exp_beta_len ||
        static_cast<std::size_t>(Rf_xlength(theta_init_s)) != exp_theta_len ||
        static_cast<std::size_t>(Rf_xlength(v_init_s)) != exp_v_len) {
        fhl::throw_error("Initial value matrix dimensions do not match in fhl_fit_competing_risks");
    }

    CRWorkspace ws;
    const double *X = REAL(X_s);
    const double *time_p = REAL(time_s);
    const int *index_p = INTEGER(index_s);
    const int *group_1b = INTEGER(group_s);
    const std::size_t np_sz = static_cast<std::size_t>(N) * static_cast<std::size_t>(p);
    for (std::size_t idx = 0; idx < np_sz; ++idx) {
        if (!R_FINITE(X[idx])) {
            fhl::throw_error("X contains non-finite values in fhl_fit_competing_risks");
        }
    }
    for (int i = 0; i < N; ++i) {
        if (!R_FINITE(time_p[i]) || time_p[i] < 0.0) {
            fhl::throw_error("time contains invalid or non-finite values in fhl_fit_competing_risks");
        }
        if (i > 0 && time_p[i] < time_p[i - 1]) {
            fhl::throw_error("time must be sorted in non-decreasing order in fhl_fit_competing_risks");
        }
        if (index_p[i] == NA_INTEGER || index_p[i] < 0) {
            fhl::throw_error("index contains invalid or negative values in fhl_fit_competing_risks");
        }
    }
    const double *beta_in_chk = REAL(beta_init_s);
    const double *theta_in_chk = REAL(theta_init_s);
    const double *v_in_chk = REAL(v_init_s);
    for (R_xlen_t idx = 0; idx < Rf_xlength(beta_init_s); ++idx) {
        if (!R_FINITE(beta_in_chk[idx])) fhl::throw_error("beta_init contains non-finite values in fhl_fit_competing_risks");
    }
    for (R_xlen_t idx = 0; idx < Rf_xlength(theta_init_s); ++idx) {
        if (!R_FINITE(theta_in_chk[idx])) fhl::throw_error("theta_init contains non-finite values in fhl_fit_competing_risks");
    }
    for (R_xlen_t idx = 0; idx < Rf_xlength(v_init_s); ++idx) {
        if (!R_FINITE(v_in_chk[idx])) fhl::throw_error("v_init contains non-finite values in fhl_fit_competing_risks");
    }
    ws.group.resize(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const int gi = group_1b[i];
        if (gi == NA_INTEGER || gi < 1 || gi > n) {
            fhl::throw_error("Cluster index out of bounds [1, %d] at observation %d", n, i + 1);
        }
        ws.group[static_cast<std::size_t>(i)] = gi - 1;
    }
    ws.cl_idx.init(ws.group.data(), N, n);

    ws.ys.resize(static_cast<std::size_t>(m));
    ws.ds.resize(static_cast<std::size_t>(m));
    ws.deltas.resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
    ws.his.resize(static_cast<std::size_t>(m), std::vector<int>(static_cast<std::size_t>(N)));
    ws.num_ys.resize(static_cast<std::size_t>(m));
    ws.exp_eta.resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
    ws.denom_k.resize(static_cast<std::size_t>(m));
    ws.lambda_0.resize(static_cast<std::size_t>(m));
    ws.Lambda_0.resize(static_cast<std::size_t>(m), std::vector<double>(static_cast<std::size_t>(N)));
    ws.as_k.resize(static_cast<std::size_t>(m));

    std::vector<double> coerce_buf;
    int max_ny = 1;
    for (int k = 0; k < m; ++k) {
        SEXP yk_s = VECTOR_ELT(y_list, k);
        SEXP dk_s = VECTOR_ELT(d_list, k);
        if ((TYPEOF(yk_s) != REALSXP && TYPEOF(yk_s) != INTSXP) ||
            (TYPEOF(dk_s) != REALSXP && TYPEOF(dk_s) != INTSXP)) {
            fhl::throw_error("y/d vectors must be numeric for event %d in fhl_fit_competing_risks", k + 1);
        }
        const int ny = LENGTH(yk_s);
        if (ny <= 0 || LENGTH(dk_s) != ny) {
            fhl::throw_error("Invalid y/d vectors for event %d in fhl_fit_competing_risks", k + 1);
        }
        ws.num_ys[static_cast<std::size_t>(k)] = ny;
        max_ny = std::max(max_ny, ny);
        const double *yp = cr_real_ptr(yk_s, coerce_buf);
        for (int j = 0; j < ny; ++j) {
            if (!R_FINITE(yp[j]) || yp[j] < 0.0 || (j > 0 && yp[j] < yp[j - 1])) {
                fhl::throw_error("Invalid event times y for event %d in fhl_fit_competing_risks", k + 1);
            }
        }
        ws.ys[static_cast<std::size_t>(k)].assign(yp, yp + ny);
        const double *dp = cr_real_ptr(dk_s, coerce_buf);
        for (int j = 0; j < ny; ++j) {
            if (!R_FINITE(dp[j]) || dp[j] <= 0.0) {
                fhl::throw_error("Invalid event counts d for event %d in fhl_fit_competing_risks", k + 1);
            }
        }
        ws.ds[static_cast<std::size_t>(k)].assign(dp, dp + ny);
        ws.denom_k[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(ny));
        ws.lambda_0[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(ny));
        ws.as_k[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(ny));

        const double *yk = ws.ys[static_cast<std::size_t>(k)].data();
        int ptr = 0;
        for (int i = 0; i < N; ++i) {
            ws.deltas[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = (index_p[i] == k + 1) ? 1.0 : 0.0;
            while (ptr < ny && yk[ptr] <= time_p[i]) ++ptr;
            ws.his[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = ptr;
        }
    }
    ws.max_ny = max_ny;
    ws.init_sizes(N, p, n, m, cov_type, order, exact_deriv);

    if (subhazard) {
        std::vector<double> G_obs(static_cast<std::size_t>(N));
        ws.g_y.resize(static_cast<std::size_t>(ws.num_ys[0]));
        ws.u_ipcw.resize(static_cast<std::size_t>(N));
        ws.risk_pool[0].ensure(N, max_ny);
        cr_compute_km_censoring(time_p, index_p, N, ws.ys[0].data(), ws.num_ys[0],
                                ipcw_left, G_obs.data(), ws.g_y.data(), ws.risk_pool[0]);
        for (int i = 0; i < N; ++i) {
            ws.u_ipcw[static_cast<std::size_t>(i)] =
                (index_p[i] != 0 && index_p[i] != 1 && G_obs[static_cast<std::size_t>(i)] > 0.0)
                ? (1.0 / G_obs[static_cast<std::size_t>(i)]) : 0.0;
        }
    }

    if (order == 2) {
        ws.delta_sum_cl.assign(static_cast<std::size_t>(n), 0.0);
        ws.mu_sum_cl.resize(static_cast<std::size_t>(n));
        ws.v_tilda.resize(static_cast<std::size_t>(n));
        ws.exp_Xbeta.resize(static_cast<std::size_t>(N));
        for (int k = 0; k < m; ++k) {
            for (int i = 0; i < N; ++i) {
                ws.delta_sum_cl[static_cast<std::size_t>(ws.group[static_cast<std::size_t>(i)])] +=
                    ws.deltas[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)];
            }
        }
    }

    ws.q1_idx.resize(static_cast<std::size_t>(ws.npairs));
    ws.q2_idx.resize(static_cast<std::size_t>(ws.npairs));
    {
        int idx = 0;
        for (int q1 = 0; q1 < ws.s; ++q1) {
            for (int q2 = q1; q2 < ws.s; ++q2) {
                ws.q1_idx[static_cast<std::size_t>(idx)] = q1;
                ws.q2_idx[static_cast<std::size_t>(idx)] = q2;
                ++idx;
            }
        }
    }

    ws.dSig_list.resize(static_cast<std::size_t>(ws.s),
                        std::vector<double>(static_cast<std::size_t>(ws.m_s) * static_cast<std::size_t>(ws.m_s)));
    std::vector<double *> dSig_ptrs(static_cast<std::size_t>(ws.s));
    for (int q = 0; q < ws.s; ++q) {
        cr_dSigma(cov_type, ws.m_s, ws.s, q, ws.dSig_list[static_cast<std::size_t>(q)].data());
        dSig_ptrs[static_cast<std::size_t>(q)] = ws.dSig_list[static_cast<std::size_t>(q)].data();
    }

    std::copy_n(REAL(beta_init_s), static_cast<std::size_t>(ws.mp), ws.beta_curr.data());
    std::copy_n(REAL(theta_init_s), static_cast<std::size_t>(ws.m_s) * static_cast<std::size_t>(ws.m_s), ws.theta_curr.data());
    cr_clamp_initial_theta(cov_type, ws.m_s, ws.theta_curr.data());
    std::copy_n(REAL(v_init_s), static_cast<std::size_t>(ws.dim_Z), ws.v_curr.data());

    const int s = ws.s;
    const int m_s = ws.m_s;
    const int mp = ws.mp;
    const int dim_Z = ws.dim_Z;
    const int dim_H = ws.dim_H;
    const int s_work = ws.s_work;
    const int npairs = ws.npairs;
    const bool is_tier_l = (dim_Z > 2000);
    const bool full_mat = fhl::fhl_option_full_matrix();
    const bool compact_ret = (!full_mat && dim_Z > 2000);

    std::vector<double> tmp_ms1(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
    std::vector<double> tmp_ms2(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
    std::vector<double> C_aa(static_cast<std::size_t>(m_s));
    std::vector<double> T_pure_tensor;
    std::vector<double> tr_dH0_Q(static_cast<std::size_t>(s_work) * static_cast<std::size_t>(s_work));
    std::vector<double> tr_HdH_mat(static_cast<std::size_t>(s_work) * static_cast<std::size_t>(s_work));
    std::vector<double> y_eig_flat(static_cast<std::size_t>(s_work) * static_cast<std::size_t>(dim_Z));
    std::vector<double> y1_eig(static_cast<std::size_t>(dim_Z)), y2_eig(static_cast<std::size_t>(dim_Z));

    int converge = 0;
    int final_iter = 1;
    bool last_used_precond = false;
    bool bv_state_valid = false;
    double logdet_H_curr = 0.0;
    double prev_dth_theta = DBL_MAX;
    int non_mono_theta_cnt = 0;

    for (int iter = 1; iter <= max_iter; ++iter) {
        fhl::check_interrupt();
        final_iter = iter;

        // 1. SigmaInv and eigen-preconditioning setup
        if (!ws.solver.solve_inv(ws.theta_curr.data(), ws.SigmaInv.data(), m_s)) {
            fhl::throw_error("Covariance matrix Sigma(theta) is not positive definite in hlike.frailty");
        }

        bool eig_ok_curr = false;
        bool use_precond = false;
        double lam_min_curr = 1.0;
        if (cov_type >= 2) {
            eig_ok_curr = cr_sigma_eig(m_s, ws.theta_curr.data(), true,
                                       ws.eig_vals_curr.data(), ws.eig_vecs_curr.data());
            if (eig_ok_curr) {
                lam_min_curr = ws.eig_vals_curr[0];
                if (lam_min_curr <= 1e-3 ||
                    (ws.eig_vals_curr[static_cast<std::size_t>(m_s - 1)] > 10.0 &&
                     (lam_min_curr <= 0.02 || ws.eig_vals_curr[static_cast<std::size_t>(m_s - 1)] > 500.0 * lam_min_curr))) {
                    use_precond = true;
                }
            }
        }
        last_used_precond = use_precond;

        if (use_precond) {
            for (int c = 0; c < m_s; ++c) {
                for (int r = c; r < m_s; ++r) {
                    double s_ds = 0.0, s_dsi = 0.0, s_si = 0.0;
                    for (int a = 0; a < m_s; ++a) {
                        const double va = ws.eig_vecs_curr[r + static_cast<std::size_t>(m_s) * a] *
                                          ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                        const double lam = ws.eig_vals_curr[static_cast<std::size_t>(a)];
                        const double slam = std::sqrt(lam);
                        s_ds += va * slam;
                        s_dsi += va / slam;
                        s_si += va / lam;
                    }
                    ws.D_sig[r + static_cast<std::size_t>(m_s) * c] = s_ds;
                    ws.D_sig[c + static_cast<std::size_t>(m_s) * r] = s_ds;
                    ws.D_sig_inv[r + static_cast<std::size_t>(m_s) * c] = s_dsi;
                    ws.D_sig_inv[c + static_cast<std::size_t>(m_s) * r] = s_dsi;
                    ws.SigmaInv[r + static_cast<std::size_t>(m_s) * c] = s_si;
                    ws.SigmaInv[c + static_cast<std::size_t>(m_s) * r] = s_si;
                }
            }
            cr_build_eig_basis(m_s, ws.eig_vecs_curr.data(), s, dSig_ptrs.data(),
                               ws.pair_a_eig.data(), ws.pair_b_eig.data(),
                               ws.B_eig_list.data(), ws.C_B_mat.data());
        } else {
            for (int q = 0; q < s; ++q) {
                cr_small_mm(ws.SigmaInv.data(), ws.dSig_list[static_cast<std::size_t>(q)].data(), tmp_ms1.data(), m_s);
                cr_small_mm(tmp_ms1.data(), ws.SigmaInv.data(), ws.S_dS_S[static_cast<std::size_t>(q)].data(), m_s);
                for (int t = 0; t < m_s * m_s; ++t) {
                    ws.P1_neg[static_cast<std::size_t>(q)][static_cast<std::size_t>(t)] =
                        -ws.S_dS_S[static_cast<std::size_t>(q)][static_cast<std::size_t>(t)];
                }
            }
            for (int q = 0; q < npairs; ++q) {
                const int q1 = ws.q1_idx[static_cast<std::size_t>(q)];
                const int q2 = ws.q2_idx[static_cast<std::size_t>(q)];
                cr_small_mm(ws.S_dS_S[static_cast<std::size_t>(q2)].data(),
                            ws.dSig_list[static_cast<std::size_t>(q1)].data(), tmp_ms1.data(), m_s);
                cr_small_mm(tmp_ms1.data(), ws.SigmaInv.data(), ws.P2_pos[static_cast<std::size_t>(q)].data(), m_s);
                cr_small_mm(ws.SigmaInv.data(), ws.dSig_list[static_cast<std::size_t>(q1)].data(), tmp_ms1.data(), m_s);
                cr_small_mm(tmp_ms1.data(), ws.S_dS_S[static_cast<std::size_t>(q2)].data(), tmp_ms2.data(), m_s);
                for (int t = 0; t < m_s * m_s; ++t) {
                    ws.P2_pos[static_cast<std::size_t>(q)][static_cast<std::size_t>(t)] += tmp_ms2[static_cast<std::size_t>(t)];
                }
            }
        }

        // 2. Step A (solve-only at cached (beta_curr, v_curr), zero full H inversion)
        if (!bv_state_valid) {
            ws.eval_bv_state(
                X, cov_type, subhazard, order,
                ws.beta_curr.data(), ws.v_curr.data(),
                !is_tier_l, false, use_precond,
                true, (order == 2)
            );
            bv_state_valid = true;
        }
        std::copy(ws.G0_vec.begin(), ws.G0_vec.end(), ws.G_vec.begin());
        if (use_precond) {
            std::copy_n(ws.G_vec.data() + mp, dim_Z, ws.w_Qvn.data());
            if (mp > 0) std::copy_n(ws.G_vec.data(), mp, ws.G_sc.data());
            cr_kron_mv(ws.D_sig.data(), m_s, n, ws.G_vec.data() + mp, ws.G_sc.data() + mp, 1.0);
            cr_kron_mv(ws.D_sig_inv.data(), m_s, n, ws.v_curr.data(), ws.tmp_Z1.data(), -1.0);
            for (int j = 0; j < dim_Z; ++j) ws.G_sc[static_cast<std::size_t>(mp + j)] += ws.tmp_Z1[static_cast<std::size_t>(j)];
        }
        cr_kron_mv(ws.SigmaInv.data(), m_s, n, ws.v_curr.data(), ws.tmp_Z1.data(), -1.0);
        for (int j = 0; j < dim_Z; ++j) ws.G_vec[static_cast<std::size_t>(mp + j)] += ws.tmp_Z1[static_cast<std::size_t>(j)];

        bool solve_a_ok = false;
        const double *rhs_a = use_precond ? ws.G_sc.data() : ws.G_vec.data();
        double *out_a = use_precond ? ws.step_sc.data() : ws.step_bv.data();
        if (is_tier_l) {
            solve_a_ok = ws.solve_step_pcg_tier_l(
                cov_type, subhazard, use_precond,
                rhs_a, rhs_a + mp, out_a, out_a + mp
            );
            if (!solve_a_ok) {
                ws.eval_bv_state(
                    X, cov_type, subhazard, order,
                    ws.beta_curr.data(), ws.v_curr.data(),
                    false, true, use_precond, false, false
                );
                Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
                if (!use_precond) {
                    for (int c2 = 0; c2 < m_s; ++c2) {
                        for (int c1 = 0; c1 < m_s; ++c1) {
                            const double sval = ws.SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                            if (sval != 0.0) sbuf.block(c1 * n, c2 * n, n, n).diagonal().array() += sval;
                        }
                    }
                } else {
                    sbuf.diagonal().array() += 1.0;
                    ws.update_h_sc_bz();
                }
                solve_a_ok = ws.solve_only_1buf(use_precond, rhs_a, rhs_a + mp, out_a, out_a + mp);
            }
        } else {
            ws.assemble_schur_buf_from_h0zz_blocks(cov_type, use_precond);
            if (use_precond) ws.update_h_sc_bz();
            solve_a_ok = ws.solve_only_1buf(use_precond, rhs_a, rhs_a + mp, out_a, out_a + mp);
        }
        if (!solve_a_ok) fhl::throw_error("Singular matrix in hlike.frailty (H)");

        if (use_precond) {
            if (mp > 0) std::copy_n(ws.step_sc.data(), mp, ws.step_bv.data());
            cr_kron_mv(ws.D_sig.data(), m_s, n, ws.step_sc.data() + mp, ws.step_bv.data() + mp, 1.0);
            // w_Qvn = G0_z - (H0 * step_bv)_Z
            if (mp > 0) {
                Eigen::Map<const Eigen::VectorXd> sb(ws.step_bv.data(), mp);
                Eigen::Map<Eigen::VectorXd>(ws.w_Qvn.data(), dim_Z).noalias() -= ws.H0_bz.transpose() * sb;
            }
            ws.h0zz_mv(cov_type, subhazard, ws.step_bv.data() + mp, ws.tmp_Z1.data());
            for (int r = 0; r < dim_Z; ++r) ws.w_Qvn[static_cast<std::size_t>(r)] -= ws.tmp_Z1[static_cast<std::size_t>(r)];
        }

        for (int r = 0; r < mp; ++r) ws.beta_next[static_cast<std::size_t>(r)] = ws.beta_curr[static_cast<std::size_t>(r)] + ws.step_bv[static_cast<std::size_t>(r)];
        for (int r = 0; r < dim_Z; ++r) ws.v_next[static_cast<std::size_t>(r)] = ws.v_curr[static_cast<std::size_t>(r)] + ws.step_bv[static_cast<std::size_t>(mp + r)];

        double max_step_bv = 0.0;
        bool step_bv_ok = true;
        for (int r = 0; r < dim_H; ++r) {
            if (!R_FINITE(ws.step_bv[static_cast<std::size_t>(r)])) { step_bv_ok = false; break; }
            max_step_bv = std::max(max_step_bv, std::abs(ws.step_bv[static_cast<std::size_t>(r)]));
        }
        double max_abs_eta_cand = 0.0;
        bool eta_cand_ok = step_bv_ok;
        if (eta_cand_ok) {
            for (int r = 0; r < mp; ++r) if (!R_FINITE(ws.beta_next[static_cast<std::size_t>(r)])) { eta_cand_ok = false; break; }
        }
        if (eta_cand_ok) {
            for (int r = 0; r < dim_Z; ++r) if (!R_FINITE(ws.v_next[static_cast<std::size_t>(r)])) { eta_cand_ok = false; break; }
        }
        Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
        if (eta_cand_ok) {
            for (int k = 0; k < m; ++k) {
                const int v_col = (k < s - 1) ? k : (s - 1);
                const double *beta_k = ws.beta_next.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
                const double *v_k = ws.v_next.data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                if (p > 0) {
                    Eigen::Map<const Eigen::VectorXd> bk(beta_k, p);
                    Eigen::Map<Eigen::VectorXd>(ws.tmp_N1.data(), N).noalias() = Xm * bk;
                } else {
                    std::fill_n(ws.tmp_N1.data(), N, 0.0);
                }
                for (int r = 0; r < N; ++r) {
                    const double et = ws.tmp_N1[static_cast<std::size_t>(r)] + v_k[ws.group[static_cast<std::size_t>(r)]];
                    if (!R_FINITE(et)) { eta_cand_ok = false; break; }
                    max_abs_eta_cand = std::max(max_abs_eta_cand, std::abs(et));
                }
                if (!eta_cand_ok) break;
            }
        }

        const bool use_r7_bv_guard = (use_precond && (order == 0 || order == 1) &&
                                      eig_ok_curr && ws.eig_vals_curr[static_cast<std::size_t>(m_s - 1)] > 10.0);
        bool vqv_spike = false;
        if (use_r7_bv_guard && eta_cand_ok && max_step_bv <= 2.0 && max_abs_eta_cand <= 50.0) {
            cr_kron_mv(ws.SigmaInv.data(), m_s, n, ws.v_curr.data(), ws.tmp_Z1.data(), 1.0);
            double vQv_c0 = 0.0;
            for (int j = 0; j < dim_Z; ++j) vQv_c0 += ws.v_curr[static_cast<std::size_t>(j)] * ws.tmp_Z1[static_cast<std::size_t>(j)];
            cr_kron_mv(ws.SigmaInv.data(), m_s, n, ws.v_next.data(), ws.tmp_Z1.data(), 1.0);
            double vQv_c1 = 0.0;
            for (int j = 0; j < dim_Z; ++j) vQv_c1 += ws.v_next[static_cast<std::size_t>(j)] * ws.tmp_Z1[static_cast<std::size_t>(j)];
            if (!R_FINITE(vQv_c1) || (vQv_c1 > 1e4 && vQv_c1 > 100.0 * (1.0 + vQv_c0))) vqv_spike = true;
        }

        bool bv_moved = (max_step_bv > 0.0);
        if (!eta_cand_ok || max_step_bv > 2.0 || max_abs_eta_cand > 50.0 || vqv_spike) {
            double h1_curr = 0.0;
            for (int k = 0; k < m; ++k) {
                for (int r = 0; r < N; ++r) {
                    if (ws.deltas[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] != 0.0) {
                        h1_curr += ws.deltas[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] *
                                   std::log(ws.exp_eta[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)]);
                    }
                }
                const int ny = ws.num_ys[static_cast<std::size_t>(k)];
                for (int j = 0; j < ny; ++j) {
                    h1_curr -= ws.ds[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)] *
                               std::log(ws.denom_k[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)]);
                }
            }
            cr_kron_mv(ws.SigmaInv.data(), m_s, n, ws.v_curr.data(), ws.tmp_Z1.data(), 1.0);
            double vQv_curr = 0.0;
            for (int j = 0; j < dim_Z; ++j) vQv_curr += ws.v_curr[static_cast<std::size_t>(j)] * ws.tmp_Z1[static_cast<std::size_t>(j)];
            const double hp_core_curr = h1_curr - 0.5 * vQv_curr;

            const double *dir_bv = step_bv_ok ? ws.step_bv.data() : ws.G_vec.data();
            double max_dir_bv = 0.0;
            for (int r = 0; r < dim_H; ++r) max_dir_bv = std::max(max_dir_bv, std::abs(dir_bv[r]));

            std::vector<double> beta_try(static_cast<std::size_t>(std::max(1, mp)));
            std::vector<double> v_try(static_cast<std::size_t>(std::max(1, dim_Z)));
            std::vector<double> ee_try(static_cast<std::size_t>(N));
            std::vector<double> den_try(static_cast<std::size_t>(max_ny));

            const bool allow_full_v_realign = (use_r7_bv_guard && vQv_curr > 1e4 &&
                                               step_bv_ok && eta_cand_ok && max_abs_eta_cand <= 250.0);
            const double bv_cap = (use_r7_bv_guard && step_bv_ok && eta_cand_ok &&
                                   (max_abs_eta_cand <= 50.0 || allow_full_v_realign)) ? 25.0 : 5.0;
            double step_scale = 1.0;
            bool bv_accepted = false;
            int hs_accept = 0;
            for (int hs = 0; hs < 48; ++hs) {
                if (!(hs == 0 && allow_full_v_realign) && max_dir_bv * step_scale > bv_cap) {
                    step_scale *= 0.5;
                    continue;
                }
                bool ok_try = true;
                for (int r = 0; r < mp; ++r) {
                    beta_try[static_cast<std::size_t>(r)] = ws.beta_curr[static_cast<std::size_t>(r)] + step_scale * dir_bv[r];
                    if (!R_FINITE(beta_try[static_cast<std::size_t>(r)])) { ok_try = false; break; }
                }
                if (ok_try) {
                    for (int r = 0; r < dim_Z; ++r) {
                        v_try[static_cast<std::size_t>(r)] = ws.v_curr[static_cast<std::size_t>(r)] + step_scale * dir_bv[mp + r];
                        if (!R_FINITE(v_try[static_cast<std::size_t>(r)])) { ok_try = false; break; }
                    }
                }
                double h1_try = 0.0;
                if (ok_try) {
                    for (int k = 0; k < m && ok_try; ++k) {
                        const int v_col = (k < s - 1) ? k : (s - 1);
                        const double *beta_k = beta_try.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
                        const double *v_k = v_try.data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                        if (p > 0) {
                            Eigen::Map<const Eigen::VectorXd> bk(beta_k, p);
                            Eigen::Map<Eigen::VectorXd>(ws.tmp_N1.data(), N).noalias() = Xm * bk;
                        } else {
                            std::fill_n(ws.tmp_N1.data(), N, 0.0);
                        }
                        const double et_cap = (hs == 0 && allow_full_v_realign) ? 250.0 : 50.0;
                        for (int r = 0; r < N; ++r) {
                            const double et = ws.tmp_N1[static_cast<std::size_t>(r)] + v_k[ws.group[static_cast<std::size_t>(r)]];
                            if (!R_FINITE(et) || std::abs(et) > et_cap) { ok_try = false; break; }
                            const double ee = std::exp(et);
                            if (!R_FINITE(ee) || ee <= 0.0) { ok_try = false; break; }
                            ee_try[static_cast<std::size_t>(r)] = ee;
                            h1_try += ws.deltas[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] * et;
                        }
                        if (!ok_try) break;
                        const int ny = ws.num_ys[static_cast<std::size_t>(k)];
                        cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard,
                                         ws.u_ipcw.data(), ws.g_y.data(), ee_try.data(), den_try.data(), ws.risk_pool[0]);
                        for (int j = 0; j < ny; ++j) {
                            if (!R_FINITE(den_try[static_cast<std::size_t>(j)]) || den_try[static_cast<std::size_t>(j)] <= 0.0) {
                                ok_try = false;
                                break;
                            }
                            h1_try -= ws.ds[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)] *
                                      std::log(den_try[static_cast<std::size_t>(j)]);
                        }
                    }
                }
                if (ok_try) {
                    cr_kron_mv(ws.SigmaInv.data(), m_s, n, v_try.data(), ws.tmp_Z1.data(), 1.0);
                    double vQv_try = 0.0;
                    for (int j = 0; j < dim_Z; ++j) vQv_try += v_try[static_cast<std::size_t>(j)] * ws.tmp_Z1[static_cast<std::size_t>(j)];
                    const double hp_core_try = h1_try - 0.5 * vQv_try;
                    const double req_hp = (hs == 0 && allow_full_v_realign) ? (hp_core_curr + 1e3) : (hp_core_curr - 1.0);
                    if (R_FINITE(hp_core_try) && hp_core_try >= req_hp) {
                        if (hs > 0 || !step_bv_ok) {
                            std::copy_n(beta_try.data(), mp, ws.beta_next.data());
                            std::copy_n(v_try.data(), dim_Z, ws.v_next.data());
                        }
                        bv_accepted = true;
                        hs_accept = hs;
                        break;
                    }
                }
                step_scale *= 0.5;
            }
            if (!bv_accepted) {
                std::copy_n(ws.beta_curr.data(), mp, ws.beta_next.data());
                std::copy_n(ws.v_curr.data(), dim_Z, ws.v_next.data());
                bv_moved = false;
            }
            if (use_precond) {
                if (bv_accepted && step_bv_ok) {
                    if (hs_accept > 0) {
                        cr_kron_mv(ws.SigmaInv.data(), m_s, n, ws.v_curr.data(), ws.tmp_Z1.data(), 1.0);
                        for (int j = 0; j < dim_Z; ++j) {
                            ws.w_Qvn[static_cast<std::size_t>(j)] =
                                (1.0 - step_scale) * ws.tmp_Z1[static_cast<std::size_t>(j)] +
                                step_scale * ws.w_Qvn[static_cast<std::size_t>(j)];
                        }
                    }
                } else {
                    cr_kron_mv(ws.SigmaInv.data(), m_s, n, ws.v_next.data(), ws.w_Qvn.data(), 1.0);
                }
            }
        }

        if (use_precond) {
            for (int a = 0; a < m_s; ++a) {
                for (int j = 0; j < n; ++j) {
                    double acc = 0.0;
                    for (int c = 0; c < m_s; ++c) {
                        acc += ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a] *
                               ws.w_Qvn[static_cast<std::size_t>(c * n + j)];
                    }
                    ws.qvn_eig[static_cast<std::size_t>(a * n + j)] = acc;
                }
            }
        }

        // Step B: Update cached state at (beta_next, v_next) and perform SINGLE Schur inversion
        if (bv_moved || !bv_state_valid || is_tier_l) {
            ws.eval_bv_state(
                X, cov_type, subhazard, order,
                ws.beta_next.data(), ws.v_next.data(),
                !is_tier_l, is_tier_l, use_precond,
                true, (order == 2)
            );
            bv_state_valid = true;
            if (is_tier_l) {
                Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
                if (!use_precond) {
                    for (int c2 = 0; c2 < m_s; ++c2) {
                        for (int c1 = 0; c1 < m_s; ++c1) {
                            const double sval = ws.SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                            if (sval != 0.0) sbuf.block(c1 * n, c2 * n, n, n).diagonal().array() += sval;
                        }
                    }
                } else {
                    sbuf.diagonal().array() += 1.0;
                }
            }
        }
        if (!is_tier_l) {
            ws.assemble_schur_buf_from_h0zz_blocks(cov_type, use_precond);
        }
        if (use_precond) ws.update_h_sc_bz();
        if (!ws.factor_and_invert_1buf(use_precond, logdet_H_curr)) {
            fhl::throw_error("Singular matrix in hlike.frailty (H)");
        }

        // 4 & 5. First and second derivatives w.r.t. theta
        if (use_precond) {
            const int s_eig = s_work;
            for (int a = 0; a < m_s; ++a) {
                C_aa[static_cast<std::size_t>(a)] = ws.compute_C_aa(cov_type, subhazard, a);
            }

            if (order > 0) ws.precompute_order_gt0_k(X, cov_type, subhazard, true);

            for (int u = 0; u < s_eig; ++u) {
                const int a = ws.pair_a_eig[static_cast<std::size_t>(u)];
                const int b = ws.pair_b_eig[static_cast<std::size_t>(u)];
                const double lam_a = ws.eig_vals_curr[static_cast<std::size_t>(a)];
                const double lam_b = ws.eig_vals_curr[static_cast<std::size_t>(b)];

                if (!exact_deriv) {
                    if (a == b) {
                        const double fac = -1.0 / std::sqrt(lam_a);
                        for (int c = 0; c < m_s; ++c) {
                            const double vca = fac * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                            for (int j = 0; j < n; ++j) ws.tmp_Z1[static_cast<std::size_t>(c * n + j)] = vca * ws.qvn_eig[static_cast<std::size_t>(a * n + j)];
                        }
                    } else {
                        const double fa = -kInvSqrt2 / std::sqrt(lam_a);
                        const double fb = -kInvSqrt2 / std::sqrt(lam_b);
                        for (int c = 0; c < m_s; ++c) {
                            const double vca = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                            const double vcb = fb * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * b];
                            for (int j = 0; j < n; ++j) {
                                ws.tmp_Z1[static_cast<std::size_t>(c * n + j)] =
                                    vca * ws.qvn_eig[static_cast<std::size_t>(b * n + j)] +
                                    vcb * ws.qvn_eig[static_cast<std::size_t>(a * n + j)];
                            }
                        }
                    }
                    for (int j = 0; j < dim_Z; ++j) ws.tmp_Z1[static_cast<std::size_t>(j)] = -ws.tmp_Z1[static_cast<std::size_t>(j)];
                    ws.apply_hzz_inv(true, ws.tmp_Z1.data(), ws.tmp_Z2.data());
                    cr_kron_mv(ws.D_sig.data(), m_s, n, ws.tmp_Z2.data(), ws.dv_dtheta[static_cast<std::size_t>(u)].data(), 1.0);
                    ws.h0zz_mv(cov_type, subhazard, ws.dv_dtheta[static_cast<std::size_t>(u)].data(),
                               y_eig_flat.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(dim_Z));
                } else {
                    std::fill_n(ws.tmp_H1.data(), dim_H, 0.0);
                    if (a == b) {
                        const double fac = -1.0 / std::sqrt(lam_a);
                        for (int c = 0; c < m_s; ++c) {
                            const double vca = fac * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                            for (int j = 0; j < n; ++j) ws.tmp_H1[static_cast<std::size_t>(mp + c * n + j)] = vca * ws.qvn_eig[static_cast<std::size_t>(a * n + j)];
                        }
                    } else {
                        const double fa = -kInvSqrt2 / std::sqrt(lam_a);
                        const double fb = -kInvSqrt2 / std::sqrt(lam_b);
                        for (int c = 0; c < m_s; ++c) {
                            const double vca = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                            const double vcb = fb * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * b];
                            for (int j = 0; j < n; ++j) {
                                ws.tmp_H1[static_cast<std::size_t>(mp + c * n + j)] =
                                    vca * ws.qvn_eig[static_cast<std::size_t>(b * n + j)] +
                                    vcb * ws.qvn_eig[static_cast<std::size_t>(a * n + j)];
                            }
                        }
                    }
                    // dtau = -H^{-1}_{sc} tmp_H1_sc -> in unscaled coords:
                    // dtau_b = -S_inv * P_sc_bz? No: H_sc_inv * (-tmp_H1_z) -> [ -P_sc_bz * tmp_H1_z ; -HZZ_sc_inv * tmp_H1_z ]
                    // then dtau_z = D_sig * dtau_sc_z.
                    const Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
                    Eigen::Map<const Eigen::VectorXd> hz(ws.tmp_H1.data() + mp, dim_Z);
                    if (mp > 0) {
                        Eigen::Map<Eigen::VectorXd>(ws.dtau_dtheta[static_cast<std::size_t>(u)].data(), mp).noalias() =
                            -(ws.P_sc_bz * hz);
                    }
                    Eigen::Map<Eigen::VectorXd>(ws.tmp_Z2.data(), dim_Z).noalias() = -(sbuf * hz);
                    cr_kron_mv(ws.D_sig.data(), m_s, n, ws.tmp_Z2.data(),
                               ws.dtau_dtheta[static_cast<std::size_t>(u)].data() + mp, 1.0);

                    double *ye = y_eig_flat.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(dim_Z);
                    ws.h0zz_mv(cov_type, subhazard, ws.dtau_dtheta[static_cast<std::size_t>(u)].data() + mp, ye);
                    if (mp > 0) {
                        Eigen::Map<const Eigen::VectorXd> db(ws.dtau_dtheta[static_cast<std::size_t>(u)].data(), mp);
                        Eigen::Map<Eigen::VectorXd>(ye, dim_Z).noalias() += ws.H0_bz.transpose() * db;
                    }
                }

                double tr_Hinv_dH0 = 0.0;
                if (order > 0) {
                    for (int k = 0; k < m; ++k) {
                        const int v_col = (k < s - 1) ? k : (s - 1);
                        const double *dv_qk = exact_deriv
                            ? ((ws.dtau_dtheta[static_cast<std::size_t>(u)].data() + mp) + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n))
                            : (ws.dv_dtheta[static_cast<std::size_t>(u)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n));
                        if (exact_deriv) {
                            const double *db_qk = ws.dtau_dtheta[static_cast<std::size_t>(u)].data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
                            if (p > 0) {
                                Eigen::Map<const Eigen::VectorXd> dbk(db_qk, p);
                                Eigen::Map<Eigen::VectorXd>(ws.tmp_N1.data(), N).noalias() = Xm * dbk;
                            } else {
                                std::fill_n(ws.tmp_N1.data(), N, 0.0);
                            }
                            for (int r = 0; r < N; ++r) {
                                const double dz = ws.tmp_N1[static_cast<std::size_t>(r)] + dv_qk[ws.group[static_cast<std::size_t>(r)]];
                                ws.deta_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] = dz;
                                ws.dexp_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] =
                                    ws.exp_eta[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] * dz;
                            }
                        } else {
                            for (int r = 0; r < N; ++r) {
                                ws.dexp_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] =
                                    ws.exp_eta[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] * dv_qk[ws.group[static_cast<std::size_t>(r)]];
                            }
                        }
                        const int ny = ws.num_ys[static_cast<std::size_t>(k)];
                        std::vector<double> rt_dexp(static_cast<std::size_t>(ny));
                        cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard,
                                         ws.u_ipcw.data(), ws.g_y.data(),
                                         ws.dexp_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data(),
                                         rt_dexp.data(), ws.risk_pool[0]);
                        const double *den_k = ws.denom_k[static_cast<std::size_t>(k)].data();
                        const double *dk = ws.ds[static_cast<std::size_t>(k)].data();
                        const double *lam_k = ws.lambda_0[static_cast<std::size_t>(k)].data();
                        double *dlam_uk = ws.dlam_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                        double *das_uk = ws.das_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                        for (int j = 0; j < ny; ++j) {
                            dlam_uk[j] = -(dk[j] / (den_k[j] * den_k[j])) * rt_dexp[static_cast<std::size_t>(j)];
                            das_uk[j] = 2.0 * lam_k[j] * dlam_uk[j] / dk[j];
                        }
                        cr_risk_forward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard,
                                        ws.u_ipcw.data(), ws.g_y.data(), dlam_uk,
                                        ws.dLam_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data(), ws.risk_pool[0]);

                        const double *dw_u = ws.dexp_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                        const double *db_u = ws.dLam_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                        const double *ee_k = ws.exp_eta[static_cast<std::size_t>(k)].data();
                        const double *Lam_k = ws.Lambda_0[static_cast<std::size_t>(k)].data();
                        const double *bPb = ws.bPb_k_list[static_cast<std::size_t>(k)].data();
                        const double *cddw = ws.c_ddw_k_list[static_cast<std::size_t>(k)].data();
                        const double *df0 = ws.dot_F0_FP0_k_list[static_cast<std::size_t>(k)].data();
                        for (int i = 0; i < N; ++i) {
                            tr_Hinv_dH0 += (dw_u[i] * Lam_k[i] + ee_k[i] * db_u[i]) * bPb[i] - dw_u[i] * cddw[i];
                        }
                        for (int j = 0; j < ny; ++j) tr_Hinv_dH0 -= das_uk[j] * df0[j];

                        // Build F1_{u, k} (ny x (p+n)) and dot_F1_FP0_{u, k}
                        Eigen::MatrixXd &F1uk = ws.F1_uk_list[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)];
                        F1uk.resize(ny, p + n);
                        cr_build_FX(X, N, p, ws.his[static_cast<std::size_t>(k)].data(), ny, subhazard,
                                    ws.u_ipcw.data(), ws.g_y.data(), dw_u, F1uk.leftCols(p), ws.risk_pool, ws.tmp_N_pool, ws.nth);
                        cr_build_FZ(ws.cl_idx, ws.his[static_cast<std::size_t>(k)].data(), ny, subhazard,
                                    ws.u_ipcw.data(), ws.g_y.data(), dw_u, F1uk.rightCols(n), ws.nth);
                        const Eigen::MatrixXd &FP0k = ws.FP0_k_list[static_cast<std::size_t>(k)];
                        double *df1 = ws.dot_F1_FP0_uk_list[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                        for (int j = 0; j < ny; ++j) df1[j] = F1uk.row(j).dot(FP0k.row(j));
                    }
                }

                double C_u = 0.0;
                if (a == b) {
                    C_u = C_aa[static_cast<std::size_t>(a)];
                } else {
                    const Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
                    double tr_ab = 0.0;
                    for (int j = 0; j < n; ++j) {
                        for (int c1 = 0; c1 < m_s; ++c1) {
                            const double vc1 = ws.eig_vecs_curr[c1 + static_cast<std::size_t>(m_s) * a];
                            for (int c2 = 0; c2 < m_s; ++c2) {
                                tr_ab += vc1 * sbuf(c1 * n + j, c2 * n + j) *
                                         ws.eig_vecs_curr[c2 + static_cast<std::size_t>(m_s) * b];
                            }
                        }
                    }
                    C_u = (kSqrt2 / std::sqrt(lam_a * lam_b)) * tr_ab;
                }

                double quad_u = 0.0;
                if (a == b) {
                    for (int j = 0; j < n; ++j) quad_u += ws.qvn_eig[static_cast<std::size_t>(a * n + j)] * ws.qvn_eig[static_cast<std::size_t>(a * n + j)];
                    quad_u *= 0.5;
                } else {
                    for (int j = 0; j < n; ++j) quad_u += ws.qvn_eig[static_cast<std::size_t>(a * n + j)] * ws.qvn_eig[static_cast<std::size_t>(b * n + j)];
                    quad_u *= 0.5 * kSqrt2;
                }
                ws.g_tilde_eig[static_cast<std::size_t>(u)] = quad_u - 0.5 * tr_Hinv_dH0 + 0.5 * C_u;
            }

            // Single panel-of-64 H^{-1} pass for tr_HdH0[u1, u2] and T_u -> tr_dH0_Q[u, u2]
            if (order > 0) {
                std::fill(tr_HdH_mat.begin(), tr_HdH_mat.end(), 0.0);
                std::vector<Eigen::MatrixXd> T_u_list(static_cast<std::size_t>(s_eig), Eigen::MatrixXd::Zero(m_s, m_s));
                const int b_max = 64;
                Eigen::MatrixXd W_pan(dim_H, b_max), Z_tmp;
                Eigen::MatrixXd E_k(p + n, b_max), W_k(p + n, b_max);
                std::vector<Eigen::MatrixXd> Out_E_u(static_cast<std::size_t>(s_eig), Eigen::MatrixXd(p + n, b_max));
                std::vector<Eigen::MatrixXd> Out_W_u(static_cast<std::size_t>(s_eig), Eigen::MatrixXd(p + n, b_max));
                std::vector<Eigen::MatrixXd> R_batch_pool(static_cast<std::size_t>(s_eig));
                std::vector<const double *> dw_ptrs(static_cast<std::size_t>(s_eig));
                std::vector<const double *> db_ptrs(static_cast<std::size_t>(s_eig));
                std::vector<const double *> da_ptrs(static_cast<std::size_t>(s_eig));
                Eigen::MatrixXd Y1_batch(dim_H, s_eig * b_max), A1_batch(dim_H, s_eig * b_max);
                std::vector<Eigen::MatrixXd> Y2_u(static_cast<std::size_t>(s_eig), Eigen::MatrixXd(dim_H, b_max));

                for (int j0 = 0; j0 < dim_H; j0 += b_max) {
                    const int b = std::min(b_max, dim_H - j0);
                    auto Wp = W_pan.leftCols(b);
                    ws.extract_h_inv_panel(true, j0, b, Wp);

                    auto Y1_b = Y1_batch.leftCols(s_eig * b);
                    auto A1_b = A1_batch.leftCols(s_eig * b);
                    Y1_b.setZero();
                    for (int u = 0; u < s_eig; ++u) Y2_u[static_cast<std::size_t>(u)].leftCols(b).setZero();

                    for (int k = 0; k < m; ++k) {
                        const int x_off = k * p;
                        const int z_off = mp + ((cov_type == 0) ? 0 : (k * n));
                        auto Ek = E_k.leftCols(b);
                        auto Wk = W_k.leftCols(b);
                        int b_e = 0;
                        int e_t_map[64];
                        for (int t = 0; t < b; ++t) {
                            const int col = j0 + t;
                            if (col >= x_off && col < x_off + p) {
                                Ek.col(b_e).setZero();
                                Ek(col - x_off, b_e) = 1.0;
                                e_t_map[b_e++] = t;
                            } else if (col >= z_off && col < z_off + n) {
                                Ek.col(b_e).setZero();
                                Ek(p + (col - z_off), b_e) = 1.0;
                                e_t_map[b_e++] = t;
                            }
                        }
                        if (p > 0) Wk.topRows(p) = Wp.middleRows(x_off, p);
                        Wk.bottomRows(n) = Wp.middleRows(z_off, n);

                        for (int u = 0; u < s_eig; ++u) {
                            dw_ptrs[static_cast<std::size_t>(u)] = ws.dexp_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                            db_ptrs[static_cast<std::size_t>(u)] = ws.dLam_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                            da_ptrs[static_cast<std::size_t>(u)] = ws.das_vec[static_cast<std::size_t>(u)][static_cast<std::size_t>(k)].data();
                        }
                        if (b_e > 0) {
                            for (int u = 0; u < s_eig; ++u) Out_E_u[static_cast<std::size_t>(u)].leftCols(b_e).setZero();
                            cr_gram_apply_cols_batch_s(
                                X, ws.group.data(), N, p,
                                ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                                subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                ws.exp_eta[static_cast<std::size_t>(k)].data(),
                                ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                                ws.as_k[static_cast<std::size_t>(k)].data(),
                                s_eig, dw_ptrs.data(), db_ptrs.data(), da_ptrs.data(),
                                b_e, Ek.leftCols(b_e), Out_E_u,
                                ws.U_buf, R_batch_pool, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                            );
                            for (int u = 0; u < s_eig; ++u) {
                                auto Y1 = Y1_b.middleCols(u * b, b);
                                auto OE = Out_E_u[static_cast<std::size_t>(u)].leftCols(b_e);
                                for (int re = 0; re < b_e; ++re) {
                                    const int t = e_t_map[re];
                                    if (p > 0) Y1.col(t).segment(x_off, p).noalias() += OE.col(re).head(p);
                                    Y1.col(t).segment(z_off, n).noalias() += OE.col(re).tail(n);
                                }
                            }
                        }
                        for (int u = 0; u < s_eig; ++u) Out_W_u[static_cast<std::size_t>(u)].leftCols(b).setZero();
                        cr_gram_apply_cols_batch_s(
                            X, ws.group.data(), N, p,
                            ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                            subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                            ws.exp_eta[static_cast<std::size_t>(k)].data(),
                            ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                            ws.as_k[static_cast<std::size_t>(k)].data(),
                            s_eig, dw_ptrs.data(), db_ptrs.data(), da_ptrs.data(),
                            b, Wk, Out_W_u,
                            ws.U_buf, R_batch_pool, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                        );
                        for (int u = 0; u < s_eig; ++u) {
                            auto Y2 = Y2_u[static_cast<std::size_t>(u)].leftCols(b);
                            auto OW = Out_W_u[static_cast<std::size_t>(u)].leftCols(b);
                            if (p > 0) Y2.middleRows(x_off, p).noalias() += OW.topRows(p);
                            Y2.middleRows(z_off, n).noalias() += OW.bottomRows(n);
                        }
                    }

                    ws.apply_h_inv_mat(true, s_eig * b, Y1_b, A1_b, Z_tmp);
                    for (int u = 0; u < s_eig; ++u) {
                        auto A1 = A1_b.middleCols(u * b, b);
                        for (int a_ms = 0; a_ms < m_s; ++a_ms) {
                            for (int b_ms = 0; b_ms < m_s; ++b_ms) {
                                double acc_t = 0.0;
                                for (int t = 0; t < b; ++t) {
                                    acc_t += A1.col(t).segment(mp + a_ms * n, n).dot(Wp.col(t).segment(mp + b_ms * n, n));
                                }
                                T_u_list[static_cast<std::size_t>(u)](a_ms, b_ms) += acc_t;
                            }
                        }
                    }
                    for (int u1 = 0; u1 < s_eig; ++u1) {
                        auto A1 = A1_b.middleCols(u1 * b, b);
                        for (int u2 = u1; u2 < s_eig; ++u2) {
                            auto Y2 = Y2_u[static_cast<std::size_t>(u2)].leftCols(b);
                            tr_HdH_mat[u1 + static_cast<std::size_t>(s_eig) * u2] +=
                                fhl::fast_det_dot(dim_H * b, A1.data(), Y2.data(), ws.dot_buf, ws.nth);
                        }
                    }
                }

                // Contract cluster m_s x m_s matrix T_u with P1_neg(B_{u2}) -> tr_dH0_Q[u, u2]
                Eigen::Map<const Eigen::MatrixXd> Vm(ws.eig_vecs_curr.data(), m_s, m_s);
                for (int u = 0; u < s_eig; ++u) {
                    const Eigen::MatrixXd VtTV = Vm.transpose() * T_u_list[static_cast<std::size_t>(u)] * Vm;
                    for (int u2 = 0; u2 < s_eig; ++u2) {
                        const int a2 = ws.pair_a_eig[static_cast<std::size_t>(u2)];
                        const int b2 = ws.pair_b_eig[static_cast<std::size_t>(u2)];
                        const double la2 = ws.eig_vals_curr[static_cast<std::size_t>(a2)];
                        const double lb2 = ws.eig_vals_curr[static_cast<std::size_t>(b2)];
                        if (a2 == b2) {
                            tr_dH0_Q[u * s_eig + u2] = -(1.0 / (la2 * la2)) * VtTV(a2, a2);
                        } else {
                            tr_dH0_Q[u * s_eig + u2] = -(kSqrt2 / (la2 * lb2)) * VtTV(a2, b2);
                        }
                    }
                }
            }

            // Precompute m_s^4 tensor for T_pure (0 dim_Z^2 buffers)
            const bool use_sc_fast = (ws.eig_vals_curr[0] > 1e-4);
            ws.compute_T_pure_tensor(X, cov_type, subhazard, use_sc_fast, T_pure_tensor);
            std::vector<Eigen::MatrixXd> M_pure_list(static_cast<std::size_t>(s_eig), Eigen::MatrixXd(m_s, m_s));
            Eigen::Map<const Eigen::MatrixXd> Dsim(ws.D_sig_inv.data(), m_s, m_s);
            for (int u = 0; u < s_eig; ++u) {
                Eigen::Map<const Eigen::MatrixXd> Bu(ws.B_eig_list.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), m_s, m_s);
                if (use_sc_fast) M_pure_list[static_cast<std::size_t>(u)].noalias() = Dsim * Bu * Dsim;
                else M_pure_list[static_cast<std::size_t>(u)] = Bu;
            }

            // Step 5 in {B_u} eigenbasis
            std::vector<Eigen::MatrixXd> FP1_u1_list;
            if (order > 0) {
                FP1_u1_list.resize(static_cast<std::size_t>(m));
                for (int k = 0; k < m; ++k) FP1_u1_list[static_cast<std::size_t>(k)].resize(ws.num_ys[static_cast<std::size_t>(k)], p + n);
            }
            Eigen::MatrixXd Ek_1col(p + n, 1), Ok_1col(p + n, 1);

            int w = 0;
            for (int u1 = 0; u1 < s_eig; ++u1) {
                const int a1 = ws.pair_a_eig[static_cast<std::size_t>(u1)];
                const int b1 = ws.pair_b_eig[static_cast<std::size_t>(u1)];
                const double lam_a1 = ws.eig_vals_curr[static_cast<std::size_t>(a1)];
                const double lam_b1 = ws.eig_vals_curr[static_cast<std::size_t>(b1)];

                if (order > 0) {
                    for (int k = 0; k < m; ++k) {
                        FP1_u1_list[static_cast<std::size_t>(k)].noalias() =
                            ws.F1_uk_list[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)] * ws.P_k_list[static_cast<std::size_t>(k)];
                    }
                }

                for (int u2 = u1; u2 < s_eig; ++u2) {
                    const int a2 = ws.pair_a_eig[static_cast<std::size_t>(u2)];
                    const int b2 = ws.pair_b_eig[static_cast<std::size_t>(u2)];
                    const double lam_a2 = ws.eig_vals_curr[static_cast<std::size_t>(a2)];
                    const double lam_b2 = ws.eig_vals_curr[static_cast<std::size_t>(b2)];

                    if (!exact_deriv) {
                        if (order > 0) {
                            std::fill_n(ws.tmp_Z2.data(), dim_Z, 0.0);
                            for (int k = 0; k < m; ++k) {
                                const int v_col = (k < s - 1) ? k : (s - 1);
                                const int z_off = (cov_type == 0) ? 0 : (k * n);
                                Ek_1col.topRows(p).setZero();
                                Ek_1col.bottomRows(n) = Eigen::Map<const Eigen::VectorXd>(
                                    ws.dv_dtheta[static_cast<std::size_t>(u2)].data() + v_col * n, n);
                                Ok_1col.setZero();
                                cr_gram_apply_cols_accum(
                                    X, ws.group.data(), N, p,
                                    ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                                    subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                    ws.exp_eta[static_cast<std::size_t>(k)].data(),
                                    ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                                    ws.as_k[static_cast<std::size_t>(k)].data(),
                                    ws.dexp_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data(),
                                    ws.dLam_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data(),
                                    ws.das_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data(),
                                    1, 1, Ek_1col, Ok_1col,
                                    ws.U_buf, ws.R_buf, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                                );
                                for (int i = 0; i < n; ++i) ws.tmp_Z2[static_cast<std::size_t>(z_off + i)] += Ok_1col(p + i, 0);
                            }
                            cr_kron_mv(ws.D_sig.data(), m_s, n, ws.tmp_Z2.data(), ws.tmp_Z1.data(), 1.0);
                        } else {
                            std::fill_n(ws.tmp_Z1.data(), dim_Z, 0.0);
                        }

                        const double *yu1 = y_eig_flat.data() + static_cast<std::size_t>(u1) * static_cast<std::size_t>(dim_Z);
                        const double *yu2 = y_eig_flat.data() + static_cast<std::size_t>(u2) * static_cast<std::size_t>(dim_Z);
                        for (int a = 0; a < m_s; ++a) {
                            for (int j = 0; j < n; ++j) {
                                double s1 = 0.0, s2 = 0.0;
                                for (int c = 0; c < m_s; ++c) {
                                    const double vca = ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                                    s1 += vca * yu1[c * n + j];
                                    s2 += vca * yu2[c * n + j];
                                }
                                y1_eig[static_cast<std::size_t>(a * n + j)] = s1;
                                y2_eig[static_cast<std::size_t>(a * n + j)] = s2;
                            }
                        }
                        if (a1 == b1) {
                            const double fa = 1.0 / std::sqrt(lam_a1);
                            for (int c = 0; c < m_s; ++c) {
                                const double vc = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a1];
                                for (int j = 0; j < n; ++j) ws.tmp_Z1[static_cast<std::size_t>(c * n + j)] += vc * y2_eig[static_cast<std::size_t>(a1 * n + j)];
                            }
                        } else {
                            const double fa = kInvSqrt2 / std::sqrt(lam_a1), fb = kInvSqrt2 / std::sqrt(lam_b1);
                            for (int c = 0; c < m_s; ++c) {
                                const double vca = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a1];
                                const double vcb = fb * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * b1];
                                for (int j = 0; j < n; ++j) {
                                    ws.tmp_Z1[static_cast<std::size_t>(c * n + j)] +=
                                        vca * y2_eig[static_cast<std::size_t>(b1 * n + j)] +
                                        vcb * y2_eig[static_cast<std::size_t>(a1 * n + j)];
                                }
                            }
                        }
                        if (a2 == b2) {
                            const double fa = 1.0 / std::sqrt(lam_a2);
                            for (int c = 0; c < m_s; ++c) {
                                const double vc = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a2];
                                for (int j = 0; j < n; ++j) ws.tmp_Z1[static_cast<std::size_t>(c * n + j)] += vc * y1_eig[static_cast<std::size_t>(a2 * n + j)];
                            }
                        } else {
                            const double fa = kInvSqrt2 / std::sqrt(lam_a2), fb = kInvSqrt2 / std::sqrt(lam_b2);
                            for (int c = 0; c < m_s; ++c) {
                                const double vca = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a2];
                                const double vcb = fb * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * b2];
                                for (int j = 0; j < n; ++j) {
                                    ws.tmp_Z1[static_cast<std::size_t>(c * n + j)] +=
                                        vca * y1_eig[static_cast<std::size_t>(b2 * n + j)] +
                                        vcb * y1_eig[static_cast<std::size_t>(a2 * n + j)];
                                }
                            }
                        }
                        for (int j = 0; j < dim_Z; ++j) ws.tmp_Z1[static_cast<std::size_t>(j)] = -ws.tmp_Z1[static_cast<std::size_t>(j)];
                        ws.apply_hzz_inv(true, ws.tmp_Z1.data(), ws.tmp_Z2.data());
                        cr_kron_mv(ws.D_sig.data(), m_s, n, ws.tmp_Z2.data(), ws.dv2_dtheta2[static_cast<std::size_t>(w)].data(), 1.0);
                    } else {
                        if (order > 0) {
                            std::fill_n(ws.tmp_H2.data(), dim_H, 0.0);
                            for (int k = 0; k < m; ++k) {
                                const int x_off = k * p;
                                const int v_col = (k < s - 1) ? k : (s - 1);
                                const int z_off = mp + ((cov_type == 0) ? 0 : (k * n));
                                if (p > 0) {
                                    Ek_1col.topRows(p) = Eigen::Map<const Eigen::VectorXd>(
                                        ws.dtau_dtheta[static_cast<std::size_t>(u2)].data() + x_off, p);
                                }
                                Ek_1col.bottomRows(n) = Eigen::Map<const Eigen::VectorXd>(
                                    ws.dtau_dtheta[static_cast<std::size_t>(u2)].data() + mp + v_col * n, n);
                                Ok_1col.setZero();
                                cr_gram_apply_cols_accum(
                                    X, ws.group.data(), N, p,
                                    ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                                    subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                    ws.exp_eta[static_cast<std::size_t>(k)].data(),
                                    ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                                    ws.as_k[static_cast<std::size_t>(k)].data(),
                                    ws.dexp_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data(),
                                    ws.dLam_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data(),
                                    ws.das_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data(),
                                    1, 1, Ek_1col, Ok_1col,
                                    ws.U_buf, ws.R_buf, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                                );
                                if (p > 0) {
                                    for (int i = 0; i < p; ++i) ws.tmp_H2[static_cast<std::size_t>(x_off + i)] += Ok_1col(i, 0);
                                }
                                for (int i = 0; i < n; ++i) ws.tmp_H2[static_cast<std::size_t>(z_off + i)] += Ok_1col(p + i, 0);
                            }
                            if (mp > 0) std::copy_n(ws.tmp_H2.data(), mp, ws.tmp_H1.data());
                            cr_kron_mv(ws.D_sig.data(), m_s, n, ws.tmp_H2.data() + mp, ws.tmp_H1.data() + mp, 1.0);
                        } else {
                            std::fill_n(ws.tmp_H1.data(), dim_H, 0.0);
                        }

                        const double *yu1 = y_eig_flat.data() + static_cast<std::size_t>(u1) * static_cast<std::size_t>(dim_Z);
                        const double *yu2 = y_eig_flat.data() + static_cast<std::size_t>(u2) * static_cast<std::size_t>(dim_Z);
                        for (int a = 0; a < m_s; ++a) {
                            for (int j = 0; j < n; ++j) {
                                double s1 = 0.0, s2 = 0.0;
                                for (int c = 0; c < m_s; ++c) {
                                    const double vca = ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                                    s1 += vca * yu1[c * n + j];
                                    s2 += vca * yu2[c * n + j];
                                }
                                y1_eig[static_cast<std::size_t>(a * n + j)] = s1;
                                y2_eig[static_cast<std::size_t>(a * n + j)] = s2;
                            }
                        }
                        if (a1 == b1) {
                            const double fa = 1.0 / std::sqrt(lam_a1);
                            for (int c = 0; c < m_s; ++c) {
                                const double vc = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a1];
                                for (int j = 0; j < n; ++j) ws.tmp_H1[static_cast<std::size_t>(mp + c * n + j)] += vc * y2_eig[static_cast<std::size_t>(a1 * n + j)];
                            }
                        } else {
                            const double fa = kInvSqrt2 / std::sqrt(lam_a1), fb = kInvSqrt2 / std::sqrt(lam_b1);
                            for (int c = 0; c < m_s; ++c) {
                                const double vca = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a1];
                                const double vcb = fb * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * b1];
                                for (int j = 0; j < n; ++j) {
                                    ws.tmp_H1[static_cast<std::size_t>(mp + c * n + j)] +=
                                        vca * y2_eig[static_cast<std::size_t>(b1 * n + j)] +
                                        vcb * y2_eig[static_cast<std::size_t>(a1 * n + j)];
                                }
                            }
                        }
                        if (a2 == b2) {
                            const double fa = 1.0 / std::sqrt(lam_a2);
                            for (int c = 0; c < m_s; ++c) {
                                const double vc = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a2];
                                for (int j = 0; j < n; ++j) ws.tmp_H1[static_cast<std::size_t>(mp + c * n + j)] += vc * y1_eig[static_cast<std::size_t>(a2 * n + j)];
                            }
                        } else {
                            const double fa = kInvSqrt2 / std::sqrt(lam_a2), fb = kInvSqrt2 / std::sqrt(lam_b2);
                            for (int c = 0; c < m_s; ++c) {
                                const double vca = fa * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a2];
                                const double vcb = fb * ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * b2];
                                for (int j = 0; j < n; ++j) {
                                    ws.tmp_H1[static_cast<std::size_t>(mp + c * n + j)] +=
                                        vca * y1_eig[static_cast<std::size_t>(b2 * n + j)] +
                                        vcb * y1_eig[static_cast<std::size_t>(a2 * n + j)];
                                }
                            }
                        }
                        // d2tau = -D_pre * H_sc_inv * tmp_H1
                        const Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
                        Eigen::Map<const Eigen::VectorXd> h1z(ws.tmp_H1.data() + mp, dim_Z);
                        if (mp > 0) {
                            Eigen::Map<const Eigen::VectorXd> h1b(ws.tmp_H1.data(), mp);
                            Eigen::Map<Eigen::VectorXd>(ws.d2tau_dtheta2[static_cast<std::size_t>(w)].data(), mp).noalias() =
                                -(ws.S_inv * h1b + ws.P_sc_bz * h1z);
                            Eigen::Map<Eigen::VectorXd>(ws.tmp_Z2.data(), dim_Z).noalias() =
                                -(ws.P_sc_bz.transpose() * h1b + sbuf * h1z);
                        } else {
                            Eigen::Map<Eigen::VectorXd>(ws.tmp_Z2.data(), dim_Z).noalias() = -(sbuf * h1z);
                        }
                        cr_kron_mv(ws.D_sig.data(), m_s, n, ws.tmp_Z2.data(),
                                   ws.d2tau_dtheta2[static_cast<std::size_t>(w)].data() + mp, 1.0);
                    }

                    double tr_HdH0 = 0.0, tr_Hd2H0 = 0.0;
                    if (order > 0) {
                        for (int k = 0; k < m; ++k) {
                            const int v_col = (k < s - 1) ? k : (s - 1);
                            const double *ee_k = ws.exp_eta[static_cast<std::size_t>(k)].data();
                            const double *Lam_k = ws.Lambda_0[static_cast<std::size_t>(k)].data();
                            const double *ask = ws.as_k[static_cast<std::size_t>(k)].data();
                            const double *dk = ws.ds[static_cast<std::size_t>(k)].data();
                            const double *lam_k = ws.lambda_0[static_cast<std::size_t>(k)].data();
                            const double *dw1 = ws.dexp_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data();
                            const double *db1 = ws.dLam_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data();
                            const double *da1 = ws.das_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data();
                            const double *dw2 = ws.dexp_vec[static_cast<std::size_t>(u2)][static_cast<std::size_t>(k)].data();
                            const double *db2 = ws.dLam_vec[static_cast<std::size_t>(u2)][static_cast<std::size_t>(k)].data();
                            const double *da2 = ws.das_vec[static_cast<std::size_t>(u2)][static_cast<std::size_t>(k)].data();
                            const double *dlam1 = ws.dlam_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data();
                            const double *dlam2 = ws.dlam_vec[static_cast<std::size_t>(u2)][static_cast<std::size_t>(k)].data();

                            if (!exact_deriv) {
                                const double *dv1_k = ws.dv_dtheta[static_cast<std::size_t>(u1)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                                const double *dv2_k = ws.dv_dtheta[static_cast<std::size_t>(u2)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                                const double *ddv_k = ws.dv2_dtheta2[static_cast<std::size_t>(w)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                                for (int r = 0; r < N; ++r) {
                                    const int gr = ws.group[static_cast<std::size_t>(r)];
                                    const double z1 = dv1_k[gr], z2 = dv2_k[gr], zdd = ddv_k[gr];
                                    const double ee = ee_k[r];
                                    ws.d2exp_k[static_cast<std::size_t>(r)] = (z1 * z2 + zdd) * ee;
                                    ws.tmp_N2[static_cast<std::size_t>(r)] = dw2[r] * z1;
                                    ws.tmp_N3[static_cast<std::size_t>(r)] = ee * zdd;
                                    ws.tmp_N1[static_cast<std::size_t>(r)] = ee * z1;
                                }
                            } else {
                                const double *d2b_k = ws.d2tau_dtheta2[static_cast<std::size_t>(w)].data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
                                const double *d2v_k = (ws.d2tau_dtheta2[static_cast<std::size_t>(w)].data() + mp) + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                                if (p > 0) {
                                    Eigen::Map<const Eigen::VectorXd> d2bk(d2b_k, p);
                                    Eigen::Map<Eigen::VectorXd>(ws.tmp_N1.data(), N).noalias() = Xm * d2bk;
                                } else {
                                    std::fill_n(ws.tmp_N1.data(), N, 0.0);
                                }
                                for (int r = 0; r < N; ++r) {
                                    const int gr = ws.group[static_cast<std::size_t>(r)];
                                    const double z1 = ws.deta_vec[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)];
                                    const double z2 = ws.deta_vec[static_cast<std::size_t>(u2)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)];
                                    const double zdd = ws.tmp_N1[static_cast<std::size_t>(r)] + d2v_k[gr];
                                    const double ee = ee_k[r];
                                    ws.d2exp_k[static_cast<std::size_t>(r)] = (z1 * z2 + zdd) * ee;
                                    ws.tmp_N2[static_cast<std::size_t>(r)] = dw2[r] * z1;
                                    ws.tmp_N3[static_cast<std::size_t>(r)] = ee * zdd;
                                    ws.tmp_N1[static_cast<std::size_t>(r)] = ee * z1;
                                }
                            }
                            const int ny = ws.num_ys[static_cast<std::size_t>(k)];
                            std::vector<double> c1(static_cast<std::size_t>(ny)), c2(static_cast<std::size_t>(ny)), c3(static_cast<std::size_t>(ny));
                            std::vector<double> d2lam_qk(static_cast<std::size_t>(ny)), d2as_qk(static_cast<std::size_t>(ny));
                            cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                             ws.tmp_N2.data(), c1.data(), ws.risk_pool[0]);
                            cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                             ws.tmp_N3.data(), c2.data(), ws.risk_pool[0]);
                            cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                             ws.tmp_N1.data(), c3.data(), ws.risk_pool[0]);
                            for (int j = 0; j < ny; ++j) {
                                d2lam_qk[static_cast<std::size_t>(j)] = -(ask[j] * c1[static_cast<std::size_t>(j)] +
                                                                          ask[j] * c2[static_cast<std::size_t>(j)] +
                                                                          da2[j] * c3[static_cast<std::size_t>(j)]);
                                d2as_qk[static_cast<std::size_t>(j)] = (2.0 * dlam1[j] * dlam2[j] +
                                                                        2.0 * lam_k[j] * d2lam_qk[static_cast<std::size_t>(j)]) / dk[j];
                            }
                            cr_risk_forward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                            d2lam_qk.data(), ws.d2Lam_k.data(), ws.risk_pool[0]);

                            // Exact tr(P_k * G_2) using precomputed bPb_k, c_ddw_k, dot_F0_FP0_k, dot_F1_FP0_uk, FP1_u1, F1_u2
                            const double *bPb = ws.bPb_k_list[static_cast<std::size_t>(k)].data();
                            const double *cddw = ws.c_ddw_k_list[static_cast<std::size_t>(k)].data();
                            const double *df0 = ws.dot_F0_FP0_k_list[static_cast<std::size_t>(k)].data();
                            const double *df1_u1 = ws.dot_F1_FP0_uk_list[static_cast<std::size_t>(u1)][static_cast<std::size_t>(k)].data();
                            const double *df1_u2 = ws.dot_F1_FP0_uk_list[static_cast<std::size_t>(u2)][static_cast<std::size_t>(k)].data();
                            double diag_tr = 0.0;
                            for (int i = 0; i < N; ++i) {
                                const double d2i = ws.d2exp_k[static_cast<std::size_t>(i)] * Lam_k[i] +
                                                   dw1[i] * db2[i] + dw2[i] * db1[i] +
                                                   ee_k[i] * ws.d2Lam_k[static_cast<std::size_t>(i)];
                                diag_tr += d2i * bPb[i] - ws.d2exp_k[static_cast<std::size_t>(i)] * cddw[i];
                            }
                            double cross_tr = 0.0;
                            for (int j = 0; j < ny; ++j) {
                                cross_tr += d2as_qk[static_cast<std::size_t>(j)] * df0[j] +
                                            2.0 * da1[j] * df1_u2[j] +
                                            2.0 * da2[j] * df1_u1[j];
                            }
                            double c12 = 0.0;
                            const Eigen::MatrixXd &FP1k = FP1_u1_list[static_cast<std::size_t>(k)];
                            const Eigen::MatrixXd &F1u2k = ws.F1_uk_list[static_cast<std::size_t>(u2)][static_cast<std::size_t>(k)];
                            for (int c = 0; c < p + n; ++c) {
                                const double *p1c = FP1k.col(c).data();
                                const double *p2c = F1u2k.col(c).data();
                                double sc = 0.0;
                                for (int j = 0; j < ny; ++j) sc += ask[j] * p1c[j] * p2c[j];
                                c12 += sc;
                            }
                            tr_Hd2H0 += diag_tr - (cross_tr + 2.0 * c12);
                        }
                        tr_HdH0 = tr_HdH_mat[u1 + static_cast<std::size_t>(s_eig) * u2];
                    }

                    double T_pure = 0.0;
                    {
                        const Eigen::MatrixXd &M1 = M_pure_list[static_cast<std::size_t>(u1)];
                        const Eigen::MatrixXd &M2 = M_pure_list[static_cast<std::size_t>(u2)];
                        double acc_tp = 0.0;
                        for (int a = 0; a < m_s; ++a) {
                            for (int c = 0; c < m_s; ++c) {
                                for (int d = 0; d < m_s; ++d) {
                                    const double m1cd = M1(c, d);
                                    if (m1cd == 0.0) continue;
                                    for (int b = 0; b < m_s; ++b) {
                                        const double m2ba = M2(b, a);
                                        if (m2ba != 0.0) {
                                            acc_tp += T_pure_tensor[cr_idx4(a, c, d, b, m_s)] * m1cd * m2ba;
                                        }
                                    }
                                }
                            }
                        }
                        T_pure = -acc_tp;
                    }

                    double sum_vq_plus_vQpdv = 0.0;
                    if (a1 == b1) {
                        for (int j = 0; j < n; ++j) sum_vq_plus_vQpdv += ws.qvn_eig[static_cast<std::size_t>(a1 * n + j)] * y2_eig[static_cast<std::size_t>(a1 * n + j)];
                    } else {
                        for (int j = 0; j < n; ++j) {
                            sum_vq_plus_vQpdv += ws.qvn_eig[static_cast<std::size_t>(a1 * n + j)] * y2_eig[static_cast<std::size_t>(b1 * n + j)] +
                                                 ws.qvn_eig[static_cast<std::size_t>(b1 * n + j)] * y2_eig[static_cast<std::size_t>(a1 * n + j)];
                        }
                        sum_vq_plus_vQpdv *= kInvSqrt2;
                    }

                    const double cross_dH0_Q = (order > 0) ? (tr_dH0_Q[u1 * s_eig + u2] + tr_dH0_Q[u2 * s_eig + u1]) : 0.0;
                    const double h_val = sum_vq_plus_vQpdv + 0.5 * (T_pure - tr_HdH0 - cross_dH0_Q + tr_Hd2H0);
                    ws.H_tilde_eig[u2 + static_cast<std::size_t>(s_eig) * u1] = h_val;
                    ws.H_tilde_eig[u1 + static_cast<std::size_t>(s_eig) * u2] = h_val;
                    ++w;
                }
            }

            // Reconstruct G_theta = C_B^T * g_tilde and H_theta = C_B^T * H_tilde * C_B
            Eigen::Map<const Eigen::MatrixXd> CBm(ws.C_B_mat.data(), s_eig, s);
            Eigen::Map<const Eigen::VectorXd> gtm(ws.g_tilde_eig.data(), s_eig);
            Eigen::Map<const Eigen::MatrixXd> Htm(ws.H_tilde_eig.data(), s_eig, s_eig);
            Eigen::Map<Eigen::VectorXd>(ws.G_theta.data(), s).noalias() = CBm.transpose() * gtm;
            Eigen::Map<Eigen::MatrixXd>(ws.H_theta.data(), s, s).noalias() = CBm.transpose() * Htm * CBm;
        } else {
            // !use_precond (cov_type == 0, 1, or well-conditioned cov_type >= 2)
            if (order == 0) {
                const Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
                for (int a = 0; a < m_s; ++a) {
                    for (int c = 0; c < m_s; ++c) {
                        for (int d = 0; d < m_s; ++d) {
                            for (int b = 0; b < m_s; ++b) {
                                double acc = 0.0;
                                for (int col_j = 0; col_j < n; ++col_j) {
                                    const double *col1 = sbuf.col(c * n + col_j).data() + a * n;
                                    const double *col2 = sbuf.col(b * n + col_j).data() + d * n;
                                    for (int row_i = 0; row_i < n; ++row_i) acc += col1[row_i] * col2[row_i];
                                }
                                ws.S_block_tr[cr_idx4(a, c, d, b, m_s)] = acc;
                            }
                        }
                    }
                }
            } else {
                ws.precompute_order_gt0_k(X, cov_type, subhazard, false);
            }

            const Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
            for (int q = 0; q < s; ++q) {
                if (!exact_deriv) {
                    cr_kron_mv(ws.P1_neg[static_cast<std::size_t>(q)].data(), m_s, n,
                               ws.v_next.data(), ws.tmp_Z1.data(), 1.0);
                    for (int j = 0; j < dim_Z; ++j) ws.tmp_Z1[static_cast<std::size_t>(j)] = -ws.tmp_Z1[static_cast<std::size_t>(j)];
                    ws.apply_hzz_inv(false, ws.tmp_Z1.data(), ws.dv_dtheta[static_cast<std::size_t>(q)].data());
                } else {
                    std::fill_n(ws.tmp_H1.data(), dim_H, 0.0);
                    cr_kron_mv(ws.P1_neg[static_cast<std::size_t>(q)].data(), m_s, n,
                               ws.v_next.data(), ws.tmp_H1.data() + mp, 1.0);
                    for (int j = 0; j < dim_Z; ++j) ws.tmp_H1[static_cast<std::size_t>(mp + j)] = -ws.tmp_H1[static_cast<std::size_t>(mp + j)];
                    ws.apply_h_inv_vec(false, ws.tmp_H1.data(), ws.dtau_dtheta[static_cast<std::size_t>(q)].data());
                }

                double tr_Hinv_dH = 0.0;
                if (order > 0) {
                    for (int k = 0; k < m; ++k) {
                        const int v_col = (k < s - 1) ? k : (s - 1);
                        const double *dv_qk = exact_deriv
                            ? ((ws.dtau_dtheta[static_cast<std::size_t>(q)].data() + mp) + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n))
                            : (ws.dv_dtheta[static_cast<std::size_t>(q)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n));
                        if (exact_deriv) {
                            const double *db_qk = ws.dtau_dtheta[static_cast<std::size_t>(q)].data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
                            if (p > 0) {
                                Eigen::Map<const Eigen::VectorXd> dbk(db_qk, p);
                                Eigen::Map<Eigen::VectorXd>(ws.tmp_N1.data(), N).noalias() = Xm * dbk;
                            } else {
                                std::fill_n(ws.tmp_N1.data(), N, 0.0);
                            }
                            for (int r = 0; r < N; ++r) {
                                const double dz = ws.tmp_N1[static_cast<std::size_t>(r)] + dv_qk[ws.group[static_cast<std::size_t>(r)]];
                                ws.deta_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] = dz;
                                ws.dexp_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] =
                                    ws.exp_eta[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] * dz;
                            }
                        } else {
                            for (int r = 0; r < N; ++r) {
                                ws.dexp_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] =
                                    ws.exp_eta[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] * dv_qk[ws.group[static_cast<std::size_t>(r)]];
                            }
                        }
                        const int ny = ws.num_ys[static_cast<std::size_t>(k)];
                        std::vector<double> rt_dexp(static_cast<std::size_t>(ny));
                        cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard,
                                         ws.u_ipcw.data(), ws.g_y.data(),
                                         ws.dexp_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data(),
                                         rt_dexp.data(), ws.risk_pool[0]);
                        const double *den_k = ws.denom_k[static_cast<std::size_t>(k)].data();
                        const double *dk = ws.ds[static_cast<std::size_t>(k)].data();
                        const double *lam_k = ws.lambda_0[static_cast<std::size_t>(k)].data();
                        double *dlam_qk = ws.dlam_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                        double *das_qk = ws.das_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                        for (int j = 0; j < ny; ++j) {
                            dlam_qk[j] = -(dk[j] / (den_k[j] * den_k[j])) * rt_dexp[static_cast<std::size_t>(j)];
                            das_qk[j] = 2.0 * lam_k[j] * dlam_qk[j] / dk[j];
                        }
                        cr_risk_forward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard,
                                        ws.u_ipcw.data(), ws.g_y.data(), dlam_qk,
                                        ws.dLam_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data(), ws.risk_pool[0]);

                        const double *dw_q = ws.dexp_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                        const double *db_q = ws.dLam_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                        const double *ee_k = ws.exp_eta[static_cast<std::size_t>(k)].data();
                        const double *Lam_k = ws.Lambda_0[static_cast<std::size_t>(k)].data();
                        const double *bPb = ws.bPb_k_list[static_cast<std::size_t>(k)].data();
                        const double *cddw = ws.c_ddw_k_list[static_cast<std::size_t>(k)].data();
                        const double *df0 = ws.dot_F0_FP0_k_list[static_cast<std::size_t>(k)].data();
                        for (int i = 0; i < N; ++i) {
                            tr_Hinv_dH += (dw_q[i] * Lam_k[i] + ee_k[i] * db_q[i]) * bPb[i] - dw_q[i] * cddw[i];
                        }
                        for (int j = 0; j < ny; ++j) tr_Hinv_dH -= das_qk[j] * df0[j];

                        Eigen::MatrixXd &F1qk = ws.F1_uk_list[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)];
                        F1qk.resize(ny, p + n);
                        cr_build_FX(X, N, p, ws.his[static_cast<std::size_t>(k)].data(), ny, subhazard,
                                    ws.u_ipcw.data(), ws.g_y.data(), dw_q, F1qk.leftCols(p), ws.risk_pool, ws.tmp_N_pool, ws.nth);
                        cr_build_FZ(ws.cl_idx, ws.his[static_cast<std::size_t>(k)].data(), ny, subhazard,
                                    ws.u_ipcw.data(), ws.g_y.data(), dw_q, F1qk.rightCols(n), ws.nth);
                        const Eigen::MatrixXd &FP0k = ws.FP0_k_list[static_cast<std::size_t>(k)];
                        double *df1 = ws.dot_F1_FP0_uk_list[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                        for (int j = 0; j < ny; ++j) df1[j] = F1qk.row(j).dot(FP0k.row(j));
                    }
                }
                // Add tr(H^{ZZ} * (P1_neg[q] kron I_n))
                for (int c2 = 0; c2 < m_s; ++c2) {
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        const double aval = ws.P1_neg[static_cast<std::size_t>(q)][c1 + static_cast<std::size_t>(m_s) * c2];
                        if (aval != 0.0) {
                            tr_Hinv_dH += aval * sbuf.block(c1 * n, c2 * n, n, n).diagonal().sum();
                        }
                    }
                }

                // G_theta[q]
                cr_small_mm(ws.SigmaInv.data(), ws.dSig_list[static_cast<std::size_t>(q)].data(), tmp_ms1.data(), m_s);
                double tr_SdS = 0.0;
                for (int c = 0; c < m_s; ++c) tr_SdS += tmp_ms1[c + static_cast<std::size_t>(m_s) * c];
                double sum_v = 0.0;
                for (int j = 0; j < n; ++j) {
                    double quad = 0.0;
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        const double vc1 = ws.v_next[static_cast<std::size_t>(j + n * c1)];
                        for (int c2 = 0; c2 < m_s; ++c2) {
                            quad += vc1 * ws.S_dS_S[static_cast<std::size_t>(q)][c1 + static_cast<std::size_t>(m_s) * c2] *
                                    ws.v_next[static_cast<std::size_t>(j + n * c2)];
                        }
                    }
                    sum_v += -0.5 * tr_SdS + 0.5 * quad;
                }
                ws.G_theta[static_cast<std::size_t>(q)] = sum_v - 0.5 * tr_Hinv_dH;
            }

            // Panel-of-64 pass for tr_HdH[q1, q2] when order > 0
            if (order > 0) {
                std::fill(tr_HdH_mat.begin(), tr_HdH_mat.end(), 0.0);
                const int b_max = 64;
                Eigen::MatrixXd W_pan(dim_H, b_max), Z_tmp;
                Eigen::MatrixXd E_k(p + n, b_max), W_k(p + n, b_max);
                std::vector<Eigen::MatrixXd> Out_E_u(static_cast<std::size_t>(s), Eigen::MatrixXd(p + n, b_max));
                std::vector<Eigen::MatrixXd> Out_W_u(static_cast<std::size_t>(s), Eigen::MatrixXd(p + n, b_max));
                std::vector<Eigen::MatrixXd> R_batch_pool(static_cast<std::size_t>(s));
                std::vector<const double *> dw_ptrs(static_cast<std::size_t>(s));
                std::vector<const double *> db_ptrs(static_cast<std::size_t>(s));
                std::vector<const double *> da_ptrs(static_cast<std::size_t>(s));
                Eigen::MatrixXd Y1_batch(dim_H, s * b_max), A1_batch(dim_H, s * b_max);
                std::vector<Eigen::MatrixXd> Y2_u(static_cast<std::size_t>(s), Eigen::MatrixXd(dim_H, b_max));

                for (int j0 = 0; j0 < dim_H; j0 += b_max) {
                    const int b = std::min(b_max, dim_H - j0);
                    auto Wp = W_pan.leftCols(b);
                    ws.extract_h_inv_panel(false, j0, b, Wp);

                    auto Y1_b = Y1_batch.leftCols(s * b);
                    auto A1_b = A1_batch.leftCols(s * b);
                    Y1_b.setZero();
                    for (int q = 0; q < s; ++q) Y2_u[static_cast<std::size_t>(q)].leftCols(b).setZero();

                    for (int k = 0; k < m; ++k) {
                        const int x_off = k * p;
                        const int z_off = mp + ((cov_type == 0) ? 0 : (k * n));
                        auto Ek = E_k.leftCols(b);
                        auto Wk = W_k.leftCols(b);
                        int b_e = 0;
                        int e_t_map[64];
                        for (int t = 0; t < b; ++t) {
                            const int col = j0 + t;
                            if (col >= x_off && col < x_off + p) {
                                Ek.col(b_e).setZero();
                                Ek(col - x_off, b_e) = 1.0;
                                e_t_map[b_e++] = t;
                            } else if (col >= z_off && col < z_off + n) {
                                Ek.col(b_e).setZero();
                                Ek(p + (col - z_off), b_e) = 1.0;
                                e_t_map[b_e++] = t;
                            }
                        }
                        if (p > 0) Wk.topRows(p) = Wp.middleRows(x_off, p);
                        Wk.bottomRows(n) = Wp.middleRows(z_off, n);

                        for (int q = 0; q < s; ++q) {
                            dw_ptrs[static_cast<std::size_t>(q)] = ws.dexp_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                            db_ptrs[static_cast<std::size_t>(q)] = ws.dLam_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                            da_ptrs[static_cast<std::size_t>(q)] = ws.das_vec[static_cast<std::size_t>(q)][static_cast<std::size_t>(k)].data();
                        }
                        if (b_e > 0) {
                            for (int q = 0; q < s; ++q) Out_E_u[static_cast<std::size_t>(q)].leftCols(b_e).setZero();
                            cr_gram_apply_cols_batch_s(
                                X, ws.group.data(), N, p,
                                ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                                subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                ws.exp_eta[static_cast<std::size_t>(k)].data(),
                                ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                                ws.as_k[static_cast<std::size_t>(k)].data(),
                                s, dw_ptrs.data(), db_ptrs.data(), da_ptrs.data(),
                                b_e, Ek.leftCols(b_e), Out_E_u,
                                ws.U_buf, R_batch_pool, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                            );
                            for (int q = 0; q < s; ++q) {
                                auto Y1 = Y1_b.middleCols(q * b, b);
                                auto OE = Out_E_u[static_cast<std::size_t>(q)].leftCols(b_e);
                                for (int re = 0; re < b_e; ++re) {
                                    const int t = e_t_map[re];
                                    if (p > 0) Y1.col(t).segment(x_off, p).noalias() += OE.col(re).head(p);
                                    Y1.col(t).segment(z_off, n).noalias() += OE.col(re).tail(n);
                                }
                            }
                        }
                        for (int q = 0; q < s; ++q) Out_W_u[static_cast<std::size_t>(q)].leftCols(b).setZero();
                        cr_gram_apply_cols_batch_s(
                            X, ws.group.data(), N, p,
                            ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                            subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                            ws.exp_eta[static_cast<std::size_t>(k)].data(),
                            ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                            ws.as_k[static_cast<std::size_t>(k)].data(),
                            s, dw_ptrs.data(), db_ptrs.data(), da_ptrs.data(),
                            b, Wk, Out_W_u,
                            ws.U_buf, R_batch_pool, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                        );
                        for (int q = 0; q < s; ++q) {
                            auto Y2 = Y2_u[static_cast<std::size_t>(q)].leftCols(b);
                            auto OW = Out_W_u[static_cast<std::size_t>(q)].leftCols(b);
                            if (p > 0) Y2.middleRows(x_off, p).noalias() += OW.topRows(p);
                            Y2.middleRows(z_off, n).noalias() += OW.bottomRows(n);
                        }
                    }

                    for (int q = 0; q < s; ++q) {
                        auto Y1 = Y1_b.middleCols(q * b, b);
                        auto Y2 = Y2_u[static_cast<std::size_t>(q)].leftCols(b);
                        const double *P1q = ws.P1_neg[static_cast<std::size_t>(q)].data();
                        for (int t = 0; t < b; ++t) {
                            const int col = j0 + t;
                            if (col >= mp) {
                                const int zc = col - mp;
                                const int c2 = zc / n;
                                const int j_cl = zc % n;
                                for (int c1 = 0; c1 < m_s; ++c1) {
                                    Y1(mp + c1 * n + j_cl, t) += P1q[c1 + static_cast<std::size_t>(m_s) * c2];
                                }
                            }
                        }
                        for (int c1 = 0; c1 < m_s; ++c1) {
                            for (int c2 = 0; c2 < m_s; ++c2) {
                                const double p12 = P1q[c1 + static_cast<std::size_t>(m_s) * c2];
                                if (p12 != 0.0) Y2.middleRows(mp + c1 * n, n).noalias() += p12 * Wp.middleRows(mp + c2 * n, n);
                            }
                        }
                    }
                    ws.apply_h_inv_mat(false, s * b, Y1_b, A1_b, Z_tmp);
                    for (int q1 = 0; q1 < s; ++q1) {
                        auto A1 = A1_b.middleCols(q1 * b, b);
                        for (int q2 = q1; q2 < s; ++q2) {
                            auto Y2 = Y2_u[static_cast<std::size_t>(q2)].leftCols(b);
                            tr_HdH_mat[q1 + static_cast<std::size_t>(s) * q2] +=
                                fhl::fast_det_dot(dim_H * b, A1.data(), Y2.data(), ws.dot_buf, ws.nth);
                        }
                    }
                }
            }

            // 5. Second derivatives w.r.t. theta (!use_precond)
            if (exact_deriv && order == 2) {
                std::fill(ws.dmu0_cl.begin(), ws.dmu0_cl.end(), 0.0);
                std::fill(ws.d2mu0_cl.begin(), ws.d2mu0_cl.end(), 0.0);
            }
            std::vector<Eigen::MatrixXd> FP1_q1_list;
            if (order > 0) {
                FP1_q1_list.resize(static_cast<std::size_t>(m));
                for (int k = 0; k < m; ++k) FP1_q1_list[static_cast<std::size_t>(k)].resize(ws.num_ys[static_cast<std::size_t>(k)], p + n);
            }
            Eigen::MatrixXd Ek_1col(p + n, 1), Ok_1col(p + n, 1);

            for (int q = 0; q < npairs; ++q) {
                const int q1 = ws.q1_idx[static_cast<std::size_t>(q)];
                const int q2 = ws.q2_idx[static_cast<std::size_t>(q)];
                if (order > 0 && (q == 0 || q1 != ws.q1_idx[static_cast<std::size_t>(q - 1)])) {
                    for (int k = 0; k < m; ++k) {
                        FP1_q1_list[static_cast<std::size_t>(k)].noalias() =
                            ws.F1_uk_list[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)] * ws.P_k_list[static_cast<std::size_t>(k)];
                    }
                }

                if (!exact_deriv) {
                    if (order > 0) {
                        std::fill_n(ws.tmp_Z1.data(), dim_Z, 0.0);
                        for (int k = 0; k < m; ++k) {
                            const int v_col = (k < s - 1) ? k : (s - 1);
                            const int z_off = (cov_type == 0) ? 0 : (k * n);
                            Ek_1col.topRows(p).setZero();
                            Ek_1col.bottomRows(n) = Eigen::Map<const Eigen::VectorXd>(
                                ws.dv_dtheta[static_cast<std::size_t>(q2)].data() + v_col * n, n);
                            Ok_1col.setZero();
                            cr_gram_apply_cols_accum(
                                X, ws.group.data(), N, p,
                                ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                                subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                ws.exp_eta[static_cast<std::size_t>(k)].data(),
                                ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                                ws.as_k[static_cast<std::size_t>(k)].data(),
                                ws.dexp_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data(),
                                ws.dLam_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data(),
                                ws.das_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data(),
                                1, 1, Ek_1col, Ok_1col,
                                ws.U_buf, ws.R_buf, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                            );
                            for (int i = 0; i < n; ++i) ws.tmp_Z1[static_cast<std::size_t>(z_off + i)] += Ok_1col(p + i, 0);
                        }
                    } else {
                        std::fill_n(ws.tmp_Z1.data(), dim_Z, 0.0);
                    }
                    cr_kron_mv_add(ws.P1_neg[static_cast<std::size_t>(q1)].data(), m_s, n,
                                   ws.dv_dtheta[static_cast<std::size_t>(q2)].data(), ws.tmp_Z1.data(), 1.0);
                    cr_kron_mv_add(ws.P1_neg[static_cast<std::size_t>(q2)].data(), m_s, n,
                                   ws.dv_dtheta[static_cast<std::size_t>(q1)].data(), ws.tmp_Z1.data(), 1.0);
                    cr_kron_mv_add(ws.P2_pos[static_cast<std::size_t>(q)].data(), m_s, n,
                                   ws.v_next.data(), ws.tmp_Z1.data(), 1.0);
                    for (int j = 0; j < dim_Z; ++j) ws.tmp_Z1[static_cast<std::size_t>(j)] = -ws.tmp_Z1[static_cast<std::size_t>(j)];
                    ws.apply_hzz_inv(false, ws.tmp_Z1.data(), ws.dv2_dtheta2[static_cast<std::size_t>(q)].data());
                } else {
                    std::fill_n(ws.tmp_H1.data(), dim_H, 0.0);
                    if (order > 0) {
                        for (int k = 0; k < m; ++k) {
                            const int x_off = k * p;
                            const int v_col = (k < s - 1) ? k : (s - 1);
                            const int z_off = mp + ((cov_type == 0) ? 0 : (k * n));
                            if (p > 0) {
                                Ek_1col.topRows(p) = Eigen::Map<const Eigen::VectorXd>(
                                    ws.dtau_dtheta[static_cast<std::size_t>(q2)].data() + x_off, p);
                            }
                            Ek_1col.bottomRows(n) = Eigen::Map<const Eigen::VectorXd>(
                                ws.dtau_dtheta[static_cast<std::size_t>(q2)].data() + mp + v_col * n, n);
                            Ok_1col.setZero();
                            cr_gram_apply_cols_accum(
                                X, ws.group.data(), N, p,
                                ws.his[static_cast<std::size_t>(k)].data(), ws.num_ys[static_cast<std::size_t>(k)],
                                subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                ws.exp_eta[static_cast<std::size_t>(k)].data(),
                                ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                                ws.as_k[static_cast<std::size_t>(k)].data(),
                                ws.dexp_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data(),
                                ws.dLam_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data(),
                                ws.das_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data(),
                                1, 1, Ek_1col, Ok_1col,
                                ws.U_buf, ws.R_buf, ws.Tw_buf, ws.Tdw_buf, ws.risk_pool, ws.nth
                            );
                            if (p > 0) {
                                for (int i = 0; i < p; ++i) ws.tmp_H1[static_cast<std::size_t>(x_off + i)] += Ok_1col(i, 0);
                            }
                            for (int i = 0; i < n; ++i) ws.tmp_H1[static_cast<std::size_t>(z_off + i)] += Ok_1col(p + i, 0);
                        }
                    }
                    cr_kron_mv_add(ws.P1_neg[static_cast<std::size_t>(q1)].data(), m_s, n,
                                   ws.dtau_dtheta[static_cast<std::size_t>(q2)].data() + mp, ws.tmp_H1.data() + mp, 1.0);
                    cr_kron_mv_add(ws.P1_neg[static_cast<std::size_t>(q2)].data(), m_s, n,
                                   ws.dtau_dtheta[static_cast<std::size_t>(q1)].data() + mp, ws.tmp_H1.data() + mp, 1.0);
                    cr_kron_mv_add(ws.P2_pos[static_cast<std::size_t>(q)].data(), m_s, n,
                                   ws.v_next.data(), ws.tmp_H1.data() + mp, 1.0);
                    for (int j = 0; j < dim_H; ++j) ws.tmp_H1[static_cast<std::size_t>(j)] = -ws.tmp_H1[static_cast<std::size_t>(j)];
                    ws.apply_h_inv_vec(false, ws.tmp_H1.data(), ws.d2tau_dtheta2[static_cast<std::size_t>(q)].data());
                }

                double tr_HdH = 0.0, tr_Hd2H = 0.0;
                if (order > 0) {
                    for (int k = 0; k < m; ++k) {
                        const int v_col = (k < s - 1) ? k : (s - 1);
                        const double *ee_k = ws.exp_eta[static_cast<std::size_t>(k)].data();
                        const double *Lam_k = ws.Lambda_0[static_cast<std::size_t>(k)].data();
                        const double *ask = ws.as_k[static_cast<std::size_t>(k)].data();
                        const double *dk = ws.ds[static_cast<std::size_t>(k)].data();
                        const double *lam_k = ws.lambda_0[static_cast<std::size_t>(k)].data();
                        const double *dw1 = ws.dexp_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data();
                        const double *db1 = ws.dLam_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data();
                        const double *da1 = ws.das_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data();
                        const double *dw2 = ws.dexp_vec[static_cast<std::size_t>(q2)][static_cast<std::size_t>(k)].data();
                        const double *db2 = ws.dLam_vec[static_cast<std::size_t>(q2)][static_cast<std::size_t>(k)].data();
                        const double *da2 = ws.das_vec[static_cast<std::size_t>(q2)][static_cast<std::size_t>(k)].data();
                        const double *dlam1 = ws.dlam_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data();
                        const double *dlam2 = ws.dlam_vec[static_cast<std::size_t>(q2)][static_cast<std::size_t>(k)].data();
                        const double *d2b_k = nullptr;

                        if (!exact_deriv) {
                            const double *dv1_k = ws.dv_dtheta[static_cast<std::size_t>(q1)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                            const double *dv2_k = ws.dv_dtheta[static_cast<std::size_t>(q2)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                            const double *ddv_k = ws.dv2_dtheta2[static_cast<std::size_t>(q)].data() + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                            for (int r = 0; r < N; ++r) {
                                const int gr = ws.group[static_cast<std::size_t>(r)];
                                const double z1 = dv1_k[gr], z2 = dv2_k[gr], zdd = ddv_k[gr];
                                const double ee = ee_k[r];
                                ws.d2exp_k[static_cast<std::size_t>(r)] = (z1 * z2 + zdd) * ee;
                                ws.tmp_N2[static_cast<std::size_t>(r)] = dw2[r] * z1;
                                ws.tmp_N3[static_cast<std::size_t>(r)] = ee * zdd;
                                ws.tmp_N1[static_cast<std::size_t>(r)] = ee * z1;
                            }
                        } else {
                            d2b_k = ws.d2tau_dtheta2[static_cast<std::size_t>(q)].data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
                            const double *d2v_k = (ws.d2tau_dtheta2[static_cast<std::size_t>(q)].data() + mp) + static_cast<std::size_t>(v_col) * static_cast<std::size_t>(n);
                            if (p > 0) {
                                Eigen::Map<const Eigen::VectorXd> d2bk(d2b_k, p);
                                Eigen::Map<Eigen::VectorXd>(ws.tmp_N1.data(), N).noalias() = Xm * d2bk;
                            } else {
                                std::fill_n(ws.tmp_N1.data(), N, 0.0);
                            }
                            for (int r = 0; r < N; ++r) {
                                const int gr = ws.group[static_cast<std::size_t>(r)];
                                const double z1 = ws.deta_vec[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)];
                                const double z2 = ws.deta_vec[static_cast<std::size_t>(q2)][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)];
                                const double zdd = ws.tmp_N1[static_cast<std::size_t>(r)] + d2v_k[gr];
                                const double ee = ee_k[r];
                                ws.d2exp_k[static_cast<std::size_t>(r)] = (z1 * z2 + zdd) * ee;
                                ws.tmp_N2[static_cast<std::size_t>(r)] = dw2[r] * z1;
                                ws.tmp_N3[static_cast<std::size_t>(r)] = ee * zdd;
                                ws.tmp_N1[static_cast<std::size_t>(r)] = ee * z1;
                            }
                        }
                        const int ny = ws.num_ys[static_cast<std::size_t>(k)];
                        std::vector<double> c1(static_cast<std::size_t>(ny)), c2(static_cast<std::size_t>(ny)), c3(static_cast<std::size_t>(ny));
                        std::vector<double> d2lam_qk(static_cast<std::size_t>(ny)), d2as_qk(static_cast<std::size_t>(ny));
                        cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                         ws.tmp_N2.data(), c1.data(), ws.risk_pool[0]);
                        cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                         ws.tmp_N3.data(), c2.data(), ws.risk_pool[0]);
                        cr_risk_backward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                         ws.tmp_N1.data(), c3.data(), ws.risk_pool[0]);
                        for (int j = 0; j < ny; ++j) {
                            d2lam_qk[static_cast<std::size_t>(j)] = -(ask[j] * c1[static_cast<std::size_t>(j)] +
                                                                      ask[j] * c2[static_cast<std::size_t>(j)] +
                                                                      da2[j] * c3[static_cast<std::size_t>(j)]);
                            d2as_qk[static_cast<std::size_t>(j)] = (2.0 * dlam1[j] * dlam2[j] +
                                                                    2.0 * lam_k[j] * d2lam_qk[static_cast<std::size_t>(j)]) / dk[j];
                        }
                        cr_risk_forward(ws.his[static_cast<std::size_t>(k)].data(), N, ny, subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                                        d2lam_qk.data(), ws.d2Lam_k.data(), ws.risk_pool[0]);

                        if (exact_deriv && order == 2) {
                            const double *db_k = ws.dtau_dtheta[0].data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(p);
                            const double *v_k = ws.v_next.data();
                            if (p > 0) {
                                Eigen::Map<const Eigen::VectorXd> dbk(db_k, p), d2bk(d2b_k, p);
                                Eigen::Map<Eigen::VectorXd>(ws.tmp_N2.data(), N).noalias() = Xm * dbk;
                                Eigen::Map<Eigen::VectorXd>(ws.tmp_N3.data(), N).noalias() = Xm * d2bk;
                            } else {
                                std::fill_n(ws.tmp_N2.data(), N, 0.0);
                                std::fill_n(ws.tmp_N3.data(), N, 0.0);
                            }
                            for (int r = 0; r < N; ++r) {
                                const int gr = ws.group[static_cast<std::size_t>(r)];
                                const double exb = ee_k[r] * std::exp(-v_k[gr]);
                                const double xb1 = ws.tmp_N2[static_cast<std::size_t>(r)];
                                const double xb2 = ws.tmp_N3[static_cast<std::size_t>(r)];
                                ws.dmu0_cl[static_cast<std::size_t>(gr)] +=
                                    (ws.dLam_vec[0][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] + Lam_k[r] * xb1) * exb;
                                ws.d2mu0_cl[static_cast<std::size_t>(gr)] +=
                                    (ws.d2Lam_k[static_cast<std::size_t>(r)] +
                                     2.0 * ws.dLam_vec[0][static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] * xb1 +
                                     Lam_k[r] * (xb1 * xb1 + xb2)) * exb;
                            }
                        }

                        const double *bPb = ws.bPb_k_list[static_cast<std::size_t>(k)].data();
                        const double *cddw = ws.c_ddw_k_list[static_cast<std::size_t>(k)].data();
                        const double *df0 = ws.dot_F0_FP0_k_list[static_cast<std::size_t>(k)].data();
                        const double *df1_q1 = ws.dot_F1_FP0_uk_list[static_cast<std::size_t>(q1)][static_cast<std::size_t>(k)].data();
                        const double *df1_q2 = ws.dot_F1_FP0_uk_list[static_cast<std::size_t>(q2)][static_cast<std::size_t>(k)].data();
                        double diag_tr = 0.0;
                        for (int i = 0; i < N; ++i) {
                            const double d2i = ws.d2exp_k[static_cast<std::size_t>(i)] * Lam_k[i] +
                                               dw1[i] * db2[i] + dw2[i] * db1[i] +
                                               ee_k[i] * ws.d2Lam_k[static_cast<std::size_t>(i)];
                            diag_tr += d2i * bPb[i] - ws.d2exp_k[static_cast<std::size_t>(i)] * cddw[i];
                        }
                        double cross_tr = 0.0;
                        for (int j = 0; j < ny; ++j) {
                            cross_tr += d2as_qk[static_cast<std::size_t>(j)] * df0[j] +
                                        2.0 * da1[j] * df1_q2[j] +
                                        2.0 * da2[j] * df1_q1[j];
                        }
                        double c12 = 0.0;
                        const Eigen::MatrixXd &FP1k = FP1_q1_list[static_cast<std::size_t>(k)];
                        const Eigen::MatrixXd &F1q2k = ws.F1_uk_list[static_cast<std::size_t>(q2)][static_cast<std::size_t>(k)];
                        for (int c = 0; c < p + n; ++c) {
                            const double *p1c = FP1k.col(c).data();
                            const double *p2c = F1q2k.col(c).data();
                            double sc = 0.0;
                            for (int j = 0; j < ny; ++j) sc += ask[j] * p1c[j] * p2c[j];
                            c12 += sc;
                        }
                        tr_Hd2H += diag_tr - (cross_tr + 2.0 * c12);
                    }
                    // Add tr(H^{ZZ} * (P2_pos[q] kron I_n))
                    for (int c2 = 0; c2 < m_s; ++c2) {
                        for (int c1 = 0; c1 < m_s; ++c1) {
                            const double aval = ws.P2_pos[static_cast<std::size_t>(q)][c1 + static_cast<std::size_t>(m_s) * c2];
                            if (aval != 0.0) tr_Hd2H += aval * sbuf.block(c1 * n, c2 * n, n, n).diagonal().sum();
                        }
                    }
                    tr_HdH = tr_HdH_mat[q1 + static_cast<std::size_t>(s) * q2];
                } else {
                    for (int c2 = 0; c2 < m_s; ++c2) {
                        for (int c1 = 0; c1 < m_s; ++c1) {
                            const double aval = ws.P2_pos[static_cast<std::size_t>(q)][c1 + static_cast<std::size_t>(m_s) * c2];
                            if (aval != 0.0) tr_Hd2H += aval * sbuf.block(c1 * n, c2 * n, n, n).diagonal().sum();
                        }
                    }
                    const double *A = ws.P1_neg[static_cast<std::size_t>(q1)].data();
                    const double *B = ws.P1_neg[static_cast<std::size_t>(q2)].data();
                    for (int a = 0; a < m_s; ++a) {
                        for (int b = 0; b < m_s; ++b) {
                            for (int c = 0; c < m_s; ++c) {
                                const double acb = A[c + static_cast<std::size_t>(m_s) * b];
                                if (acb == 0.0) continue;
                                for (int d = 0; d < m_s; ++d) {
                                    const double bda = B[d + static_cast<std::size_t>(m_s) * a];
                                    if (bda != 0.0) tr_HdH += acb * bda * ws.S_block_tr[cr_idx4(a, c, d, b, m_s)];
                                }
                            }
                        }
                    }
                }

                cr_small_mm(ws.S_dS_S[static_cast<std::size_t>(q2)].data(),
                            ws.dSig_list[static_cast<std::size_t>(q1)].data(), tmp_ms1.data(), m_s);
                double tr_part = 0.0;
                for (int c = 0; c < m_s; ++c) tr_part += tmp_ms1[c + static_cast<std::size_t>(m_s) * c];

                std::vector<double> M_v1(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
                std::vector<double> M_v2(static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s));
                cr_small_mm(ws.SigmaInv.data(), ws.dSig_list[static_cast<std::size_t>(q2)].data(), tmp_ms1.data(), m_s);
                cr_small_mm(tmp_ms1.data(), ws.S_dS_S[static_cast<std::size_t>(q1)].data(), M_v1.data(), m_s);
                cr_small_mm(ws.SigmaInv.data(), ws.dSig_list[static_cast<std::size_t>(q1)].data(), tmp_ms1.data(), m_s);
                cr_small_mm(tmp_ms1.data(), ws.S_dS_S[static_cast<std::size_t>(q2)].data(), M_v2.data(), m_s);

                double sum_v_h = 0.0;
                for (int j = 0; j < n; ++j) {
                    double q_v1 = 0.0, q_v2 = 0.0;
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        const double vc1 = ws.v_next[static_cast<std::size_t>(j + n * c1)];
                        for (int c2 = 0; c2 < m_s; ++c2) {
                            const double vc2 = ws.v_next[static_cast<std::size_t>(j + n * c2)];
                            q_v1 += vc1 * M_v1[c1 + static_cast<std::size_t>(m_s) * c2] * vc2;
                            q_v2 += vc1 * M_v2[c1 + static_cast<std::size_t>(m_s) * c2] * vc2;
                        }
                    }
                    sum_v_h += -0.5 * tr_part + 0.5 * q_v1 + 0.5 * q_v2;
                }

                const double *dv_q2_z = exact_deriv
                    ? (ws.dtau_dtheta[static_cast<std::size_t>(q2)].data() + mp)
                    : ws.dv_dtheta[static_cast<std::size_t>(q2)].data();
                cr_kron_mv(ws.P1_neg[static_cast<std::size_t>(q1)].data(), m_s, n, dv_q2_z, ws.tmp_Z1.data(), 1.0);
                double v_Qp_dv = 0.0;
                for (int j = 0; j < dim_Z; ++j) v_Qp_dv += ws.v_next[static_cast<std::size_t>(j)] * ws.tmp_Z1[static_cast<std::size_t>(j)];

                const double h_val = sum_v_h + v_Qp_dv + 0.5 * (-tr_HdH + tr_Hd2H);
                ws.H_theta[q2 + static_cast<std::size_t>(s) * q1] = h_val;
                ws.H_theta[q1 + static_cast<std::size_t>(s) * q2] = h_val;
            }
        }

        // 6. Update theta with boundary-aware step scaling, kCrThetaMin floor & KKT convergence
        int used_damped_step = 0;
        int boundary_kkt = 0;
        int kkt_cov23_ok = 0;
        double G_theta_ord2 = 0.0;
        if (order == 0 || order == 1) {
            int n_active = 0;
            std::vector<int> active_mask(static_cast<std::size_t>(std::max(1, s)), 0);
            if (cov_type == 1) {
                for (int r = 0; r < s; ++r) {
                    if (ws.theta_curr[r + static_cast<std::size_t>(m_s) * r] <= kCrThetaMin + 1e-12 &&
                        ws.G_theta[static_cast<std::size_t>(r)] <= 0.0) {
                        active_mask[static_cast<std::size_t>(r)] = 1;
                        ++n_active;
                    }
                }
            }

            if (cov_type == 1 && n_active > 0) {
                boundary_kkt = 1;
                std::fill(ws.theta_step.begin(), ws.theta_step.end(), 0.0);
                const int s_inact = s - n_active;
                if (s_inact > 0) {
                    std::vector<int> inact_idx(static_cast<std::size_t>(s_inact));
                    int p_i = 0;
                    for (int r = 0; r < s; ++r) {
                        if (!active_mask[static_cast<std::size_t>(r)]) inact_idx[static_cast<std::size_t>(p_i++)] = r;
                    }
                    std::vector<double> H_sub(static_cast<std::size_t>(s_inact) * static_cast<std::size_t>(s_inact));
                    std::vector<double> H_sub_inv(static_cast<std::size_t>(s_inact) * static_cast<std::size_t>(s_inact));
                    for (int c = 0; c < s_inact; ++c) {
                        for (int r = 0; r < s_inact; ++r) {
                            H_sub[r + static_cast<std::size_t>(s_inact) * c] =
                                ws.H_theta[inact_idx[static_cast<std::size_t>(r)] + static_cast<std::size_t>(s) * inact_idx[static_cast<std::size_t>(c)]];
                        }
                    }
                    if (!ws.solver.solve_inv(H_sub.data(), H_sub_inv.data(), s_inact)) {
                        used_damped_step = 1;
                        std::vector<double> diag_scale(static_cast<std::size_t>(s_inact)), th_sub(static_cast<std::size_t>(s_inact));
                        for (int r = 0; r < s_inact; ++r) {
                            const int idx_r = inact_idx[static_cast<std::size_t>(r)];
                            const double th_r = ws.theta_curr[idx_r + static_cast<std::size_t>(m_s) * idx_r];
                            th_sub[static_cast<std::size_t>(r)] = th_r;
                            const double dv = std::abs(H_sub[r + static_cast<std::size_t>(s_inact) * r]);
                            diag_scale[static_cast<std::size_t>(r)] = (th_r > 10.0)
                                ? (dv + std::abs(ws.G_theta[static_cast<std::size_t>(idx_r)]) / (0.5 * th_r) + 1e-12)
                                : std::max(dv, 1.0);
                        }
                        std::vector<double> H_reg(static_cast<std::size_t>(s_inact) * static_cast<std::size_t>(s_inact));
                        double mult = 1e-4;
                        bool reg_ok = false;
                        for (int attempt = 0; attempt < 16 && !reg_ok; ++attempt) {
                            std::copy_n(H_sub.data(), static_cast<std::size_t>(s_inact) * static_cast<std::size_t>(s_inact), H_reg.data());
                            for (int r = 0; r < s_inact; ++r) {
                                H_reg[r + static_cast<std::size_t>(s_inact) * r] += mult * diag_scale[static_cast<std::size_t>(r)];
                            }
                            if (ws.solver.solve_inv(H_reg.data(), H_sub_inv.data(), s_inact)) {
                                double asc = 0.0;
                                bool step_cap_ok = true;
                                for (int r = 0; r < s_inact; ++r) {
                                    double st = 0.0;
                                    for (int c = 0; c < s_inact; ++c) {
                                        st += H_sub_inv[r + static_cast<std::size_t>(s_inact) * c] *
                                              ws.G_theta[static_cast<std::size_t>(inact_idx[static_cast<std::size_t>(c)])];
                                    }
                                    ws.theta_step[static_cast<std::size_t>(inact_idx[static_cast<std::size_t>(r)])] = st;
                                    asc += ws.G_theta[static_cast<std::size_t>(inact_idx[static_cast<std::size_t>(r)])] * st;
                                    if (th_sub[static_cast<std::size_t>(r)] > 10.0 && std::abs(st) > 0.75 * th_sub[static_cast<std::size_t>(r)]) step_cap_ok = false;
                                }
                                if (asc > 0.0 && step_cap_ok) reg_ok = true;
                            }
                            mult *= 4.0;
                        }
                        if (!reg_ok) {
                            double gnorm = 0.0;
                            for (int r = 0; r < s_inact; ++r) {
                                const double gr = ws.G_theta[static_cast<std::size_t>(inact_idx[static_cast<std::size_t>(r)])];
                                gnorm += gr * gr;
                            }
                            gnorm = std::sqrt(gnorm);
                            const double gdiv = std::max(gnorm, 1.0);
                            for (int r = 0; r < s_inact; ++r) {
                                const int idx_r = inact_idx[static_cast<std::size_t>(r)];
                                const double gr = ws.G_theta[static_cast<std::size_t>(idx_r)];
                                ws.theta_step[static_cast<std::size_t>(idx_r)] = (th_sub[static_cast<std::size_t>(r)] > 10.0)
                                    ? (gr / (std::abs(gr) / (0.5 * th_sub[static_cast<std::size_t>(r)]) + 1e-12))
                                    : (gr / gdiv);
                            }
                        }
                    } else {
                        for (int r = 0; r < s_inact; ++r) {
                            double st = 0.0;
                            for (int c = 0; c < s_inact; ++c) {
                                st += H_sub_inv[r + static_cast<std::size_t>(s_inact) * c] *
                                      ws.G_theta[static_cast<std::size_t>(inact_idx[static_cast<std::size_t>(c)])];
                            }
                            ws.theta_step[static_cast<std::size_t>(inact_idx[static_cast<std::size_t>(r)])] = st;
                        }
                    }
                }
                std::fill(ws.theta_next.begin(), ws.theta_next.end(), 0.0);
                for (int c = 0; c < m_s; ++c) {
                    if (active_mask[static_cast<std::size_t>(c)]) {
                        ws.theta_next[c + static_cast<std::size_t>(m_s) * c] = kCrThetaMin;
                    } else {
                        const double tc = ws.theta_curr[c + static_cast<std::size_t>(m_s) * c];
                        double cand = tc + ws.theta_step[static_cast<std::size_t>(c)];
                        if (!R_FINITE(cand)) {
                            used_damped_step = 1;
                            cand = (ws.G_theta[static_cast<std::size_t>(c)] >= 0.0) ? (2.0 * tc) : (0.25 * tc);
                        }
                        if (used_damped_step && tc > 10.0 && cand < 0.25 * tc) cand = 0.25 * tc;
                        if (cand < kCrThetaMin) {
                            used_damped_step = 1;
                            boundary_kkt = 0;
                            cand = (tc > 10.0 * kCrThetaMin) ? (0.25 * tc) : kCrThetaMin;
                            if (cand < kCrThetaMin) cand = kCrThetaMin;
                        }
                        if (used_damped_step && cand > kCrThetaMax) cand = kCrThetaMax;
                        ws.theta_next[c + static_cast<std::size_t>(m_s) * c] = cand;
                    }
                }
            } else {
                const bool use_riem_main = (cov_type >= 2 && eig_ok_curr && ws.eig_vals_curr[static_cast<std::size_t>(m_s - 1)] > 10.0);
                std::vector<double> H_theta_inv(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
                bool h_pd_ok = ws.solver.solve_inv(ws.H_theta.data(), H_theta_inv.data(), s);
                if (use_riem_main && h_pd_ok) {
                    double asc_chk = 0.0;
                    bool fin_chk = true;
                    for (int r = 0; r < s; ++r) {
                        double st = 0.0;
                        for (int c = 0; c < s; ++c) st += H_theta_inv[r + static_cast<std::size_t>(s) * c] * ws.G_theta[static_cast<std::size_t>(c)];
                        if (!R_FINITE(st)) { fin_chk = false; break; }
                        ws.theta_step[static_cast<std::size_t>(r)] = st;
                        asc_chk += ws.G_theta[static_cast<std::size_t>(r)] * st;
                    }
                    if (!fin_chk || asc_chk <= 0.0) {
                        h_pd_ok = false;
                    } else {
                        const double act_band_mn = cr_compute_act_band(m_s, true, ws.eig_vals_curr.data());
                        int n_act_mn = 0;
                        for (int a = 0; a < m_s; ++a) if (ws.eig_vals_curr[static_cast<std::size_t>(a)] <= act_band_mn) ++n_act_mn;
                        const double r_norm = cr_riemann_step_norm(
                            cov_type, m_s, s, ws.eig_vals_curr.data(), ws.eig_vecs_curr.data(), 0.1, n_act_mn, ws.theta_step.data()
                        );
                        const double raw_lim_m = (m_s >= 5 && s > 6) ? (1.5 * std::sqrt(static_cast<double>(s) / 6.0)) : 1.5;
                        if (!R_FINITE(r_norm) || r_norm > raw_lim_m) {
                            h_pd_ok = false;
                        } else {
                            cr_build_theta_cand(cov_type, m_s, s, ws.theta_curr.data(), ws.theta_step.data(), 1.0, ws.theta_next.data());
                            std::vector<double> ev_chk(static_cast<std::size_t>(m_s));
                            if (!cr_sigma_eig(m_s, ws.theta_next.data(), false, ev_chk.data(), nullptr) ||
                                ev_chk[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax) {
                                h_pd_ok = false;
                            }
                        }
                    }
                }
                if (!h_pd_ok) {
                    used_damped_step = 1;
                    if (use_riem_main) {
                        int riem_reg = 0;
                        double riem_hscale_main = 1.0;
                        std::vector<double> riem_grad_main(static_cast<std::size_t>(s));
                        const double act_band_mlm = cr_compute_act_band(m_s, true, ws.eig_vals_curr.data());
                        int n_act_mlm = 0;
                        for (int a = 0; a < m_s; ++a) if (ws.eig_vals_curr[static_cast<std::size_t>(a)] <= act_band_mlm) ++n_act_mlm;
                        cr_solve_riemann_lm(
                            ws.solver, cov_type, m_s, s, s, nullptr,
                            ws.eig_vals_curr.data(), ws.eig_vecs_curr.data(), 0.1, n_act_mlm,
                            ws.H_theta.data(), ws.G_theta.data(), use_precond ? 1 : 0,
                            ws.g_tilde_eig.data(), ws.H_tilde_eig.data(),
                            ws.theta_step.data(), riem_grad_main.data(), &riem_hscale_main, &riem_reg
                        );
                    } else {
                        std::vector<double> th_scale(static_cast<std::size_t>(std::max(1, s)));
                        if (cov_type == 0) {
                            th_scale[0] = ws.theta_curr[0];
                        } else if (cov_type == 1) {
                            for (int r = 0; r < s; ++r) th_scale[static_cast<std::size_t>(r)] = ws.theta_curr[r + static_cast<std::size_t>(m_s) * r];
                        } else if (cov_type == 2) {
                            double d_min1 = DBL_MAX, d_min2 = DBL_MAX;
                            for (int r = 0; r < m_s; ++r) {
                                const double d = ws.theta_curr[r + static_cast<std::size_t>(m_s) * r];
                                th_scale[static_cast<std::size_t>(r)] = d;
                                if (d < d_min1) { d_min2 = d_min1; d_min1 = d; }
                                else if (d < d_min2) d_min2 = d;
                            }
                            if (s > m_s) {
                                th_scale[static_cast<std::size_t>(s - 1)] = (m_s >= 3 && d_min1 > 10.0)
                                    ? (d_min1 / static_cast<double>(m_s - 1))
                                    : ((m_s >= 2) ? std::sqrt(d_min1 * d_min2) : d_min1);
                            }
                        } else {
                            int idx = 0;
                            for (int c = 0; c < m_s; ++c) {
                                const double dc = ws.theta_curr[c + static_cast<std::size_t>(m_s) * c];
                                for (int r = c; r < m_s; ++r) {
                                    const double dr = ws.theta_curr[r + static_cast<std::size_t>(m_s) * r];
                                    th_scale[static_cast<std::size_t>(idx++)] = (r == c) ? dc : std::sqrt(dc * dr);
                                }
                            }
                        }
                        std::vector<double> diag_scale(static_cast<std::size_t>(s));
                        for (int r = 0; r < s; ++r) {
                            const double dv = std::abs(ws.H_theta[r + static_cast<std::size_t>(s) * r]);
                            const double th_r = th_scale[static_cast<std::size_t>(r)];
                            diag_scale[static_cast<std::size_t>(r)] = (th_r > 10.0)
                                ? (dv + std::abs(ws.G_theta[static_cast<std::size_t>(r)]) / (0.5 * th_r) + 1e-12)
                                : std::max(dv, 1.0);
                        }
                        std::vector<double> H_reg(static_cast<std::size_t>(s) * static_cast<std::size_t>(s));
                        double mult = 1e-4;
                        bool reg_ok = false;
                        for (int attempt = 0; attempt < 16 && !reg_ok; ++attempt) {
                            std::copy_n(ws.H_theta.data(), static_cast<std::size_t>(s) * static_cast<std::size_t>(s), H_reg.data());
                            for (int r = 0; r < s; ++r) H_reg[r + static_cast<std::size_t>(s) * r] += mult * diag_scale[static_cast<std::size_t>(r)];
                            if (ws.solver.solve_inv(H_reg.data(), H_theta_inv.data(), s)) {
                                double asc = 0.0;
                                bool step_cap_ok = true;
                                for (int r = 0; r < s; ++r) {
                                    double st = 0.0;
                                    for (int c = 0; c < s; ++c) st += H_theta_inv[r + static_cast<std::size_t>(s) * c] * ws.G_theta[static_cast<std::size_t>(c)];
                                    ws.theta_step[static_cast<std::size_t>(r)] = st;
                                    asc += ws.G_theta[static_cast<std::size_t>(r)] * st;
                                    if (th_scale[static_cast<std::size_t>(r)] > 10.0 && std::abs(st) > 0.75 * th_scale[static_cast<std::size_t>(r)]) step_cap_ok = false;
                                }
                                if (asc > 0.0 && step_cap_ok) reg_ok = true;
                            }
                            mult *= 4.0;
                        }
                        if (!reg_ok) {
                            double gnorm = 0.0;
                            for (int r = 0; r < s; ++r) gnorm += ws.G_theta[static_cast<std::size_t>(r)] * ws.G_theta[static_cast<std::size_t>(r)];
                            gnorm = std::sqrt(gnorm);
                            const double gdiv = std::max(gnorm, 1.0);
                            for (int r = 0; r < s; ++r) {
                                const double gr = ws.G_theta[static_cast<std::size_t>(r)];
                                ws.theta_step[static_cast<std::size_t>(r)] = (th_scale[static_cast<std::size_t>(r)] > 10.0)
                                    ? (gr / (std::abs(gr) / (0.5 * th_scale[static_cast<std::size_t>(r)]) + 1e-12))
                                    : (gr / gdiv);
                            }
                        }
                    }
                } else if (!use_riem_main) {
                    for (int r = 0; r < s; ++r) {
                        double st = 0.0;
                        for (int c = 0; c < s; ++c) st += H_theta_inv[r + static_cast<std::size_t>(s) * c] * ws.G_theta[static_cast<std::size_t>(c)];
                        ws.theta_step[static_cast<std::size_t>(r)] = st;
                    }
                }

                if (cov_type == 0) {
                    const double th = ws.theta_curr[0];
                    if (th <= kCrThetaMin + 1e-12 && ws.G_theta[0] <= 0.0) {
                        ws.theta_next[0] = kCrThetaMin;
                        boundary_kkt = 1;
                    } else {
                        double cand = th + ws.theta_step[0];
                        if (!R_FINITE(cand)) {
                            used_damped_step = 1;
                            cand = (ws.G_theta[0] >= 0.0) ? (2.0 * th) : (0.25 * th);
                        }
                        if (used_damped_step && th > 10.0 && cand < 0.25 * th) cand = 0.25 * th;
                        if (cand < kCrThetaMin) {
                            used_damped_step = 1;
                            cand = (th > 10.0 * kCrThetaMin) ? (0.25 * th) : kCrThetaMin;
                            if (cand < kCrThetaMin) cand = kCrThetaMin;
                        }
                        if (used_damped_step && cand > kCrThetaMax) cand = kCrThetaMax;
                        ws.theta_next[0] = cand;
                    }
                } else if (cov_type == 1) {
                    std::fill(ws.theta_next.begin(), ws.theta_next.end(), 0.0);
                    for (int c = 0; c < m_s; ++c) {
                        const double tc = ws.theta_curr[c + static_cast<std::size_t>(m_s) * c];
                        double cand = tc + ws.theta_step[static_cast<std::size_t>(c)];
                        if (!R_FINITE(cand)) {
                            used_damped_step = 1;
                            cand = (ws.G_theta[static_cast<std::size_t>(c)] >= 0.0) ? (2.0 * tc) : (0.25 * tc);
                        }
                        if (used_damped_step && tc > 10.0 && cand < 0.25 * tc) cand = 0.25 * tc;
                        if (cand < kCrThetaMin) {
                            used_damped_step = 1;
                            cand = (tc > 10.0 * kCrThetaMin) ? (0.25 * tc) : kCrThetaMin;
                            if (cand < kCrThetaMin) cand = kCrThetaMin;
                        }
                        if (used_damped_step && cand > kCrThetaMax) cand = kCrThetaMax;
                        ws.theta_next[c + static_cast<std::size_t>(m_s) * c] = cand;
                    }
                } else {
                    cr_build_theta_cand(cov_type, m_s, s, ws.theta_curr.data(), ws.theta_step.data(), 1.0, ws.theta_next.data());
                    double lam_min_cand = 0.0;
                    const bool pd_ok = (h_pd_ok &&
                                        !cr_theta_diag_below_min(m_s, ws.theta_next.data()) &&
                                        cr_sigma_min_eig(m_s, ws.theta_next.data(), lam_min_cand) &&
                                        lam_min_cand >= kCrThetaMin &&
                                        ws.solver.solve_inv(ws.theta_next.data(), tmp_ms1.data(), m_s));
                    const double act_band = cr_compute_act_band(m_s, eig_ok_curr, ws.eig_vals_curr.data());
                    if (!pd_ok || (eig_ok_curr && lam_min_curr <= act_band)) {
                        const int damp_case1b = (iter > 30 && non_mono_theta_cnt >= 2) ? 1 : 0;
                        cr_cov23_step(
                            ws.solver, cov_type, m_s, s, iter, damp_case1b, exact_deriv ? 1 : 0,
                            ws.theta_curr.data(), ws.G_theta.data(), ws.H_theta.data(),
                            ws.theta_step.data(), h_pd_ok ? 1 : 0, pd_ok ? 1 : 0, tol,
                            use_precond ? 1 : 0, ws.g_tilde_eig.data(), ws.H_tilde_eig.data(),
                            ws.eig_vals_curr.data(), ws.eig_vecs_curr.data(),
                            ws.theta_next.data(), &used_damped_step, &boundary_kkt, &kkt_cov23_ok
                        );
                    }
                    bool check_upper_cov23 = use_riem_main;
                    if (!check_upper_cov23) {
                        double sum_diag = 0.0;
                        for (int c = 0; c < m_s; ++c) sum_diag += ws.theta_next[c + static_cast<std::size_t>(m_s) * c];
                        for (std::size_t i = 0; i < static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s); ++i) {
                            if (!R_FINITE(ws.theta_next[i]) || std::abs(ws.theta_next[i]) > kCrThetaMax) {
                                check_upper_cov23 = true;
                                break;
                            }
                        }
                        if (!R_FINITE(sum_diag) || sum_diag > kCrThetaMax) check_upper_cov23 = true;
                    }
                    if (check_upper_cov23) {
                        std::vector<double> ev_next(static_cast<std::size_t>(m_s));
                        if (!cr_sigma_eig(m_s, ws.theta_next.data(), false, ev_next.data(), nullptr) ||
                            ev_next[static_cast<std::size_t>(m_s - 1)] > kCrThetaMax) {
                            if (!cr_project_cov23_box(cov_type, m_s, ws.theta_next.data(), kCrThetaMin, kCrThetaMax)) {
                                std::copy_n(ws.theta_curr.data(), static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), ws.theta_next.data());
                            }
                            used_damped_step = 1;
                        }
                    }
                }
            }
        } else {
            // order == 2: Laplace 2nd order correction using 1D Brent root finder
            double th = ws.theta_curr[0];
            if (!R_FINITE(th) || th < kCrThetaMin) th = kCrThetaMin;
            if (th > kCrThetaMax) th = kCrThetaMax;
            const double inv_th = 1.0 / th;
            const double th_m2 = inv_th * inv_th;
            const double th_m3 = th_m2 * inv_th;
            const int nth_br = (n >= 64) ? ws.nth : 1;
            (void)nth_br;

            FHL_OMP_FOR(num_threads(nth_br) schedule(static) if (nth_br > 1))
            for (int j = 0; j < n; ++j) {
                int ok_j = 0;
                ws.v_tilda[static_cast<std::size_t>(j)] = cr_uniroot_brent_dhdv(
                    -50.0, 50.0, 1e-10, 1000,
                    ws.delta_sum_cl[static_cast<std::size_t>(j)],
                    ws.mu_sum_cl[static_cast<std::size_t>(j)], inv_th, ok_j
                );
                ws.ok_flags[static_cast<std::size_t>(j)] = ok_j;
            }
            for (int j = 0; j < n; ++j) {
                if (!ws.ok_flags[static_cast<std::size_t>(j)]) {
                    fhl::throw_error("uniroot failed in hlike.frailty (order=2): endpoint values not of opposite sign");
                }
            }

            double trace_dS = 0.0, trace_d2S = 0.0;
            for (int j = 0; j < n; ++j) {
                const double evt = std::exp(ws.v_tilda[static_cast<std::size_t>(j)]);
                const double Aj = evt * ws.mu_sum_cl[static_cast<std::size_t>(j)];
                const double denom = Aj + inv_th;
                const double inv_d = 1.0 / denom;
                const double r = Aj * inv_d;
                const double r2 = r * r;
                const double d_m2 = inv_d * inv_d;
                const double d_m3 = d_m2 * inv_d;
                if (!exact_deriv) {
                    const double q_th = th_m2 * inv_d;
                    const double q_th2 = q_th * inv_d;
                    trace_dS += (6.0 * r - 15.0 * r2) * q_th2;
                    trace_d2S += (12.0 * r - 30.0 * r2) * (th_m3 * d_m2) +
                                 (-18.0 * r + 60.0 * r2) * (q_th * q_th * inv_d);
                } else {
                    const double edmu = evt * ws.dmu0_cl[static_cast<std::size_t>(j)];
                    const double dvt = (ws.v_tilda[static_cast<std::size_t>(j)] * th_m2 - edmu) * inv_d;
                    const double dAj = Aj * dvt + edmu;
                    const double dF_dAj = (3.0 - 16.0 * r + 15.0 * r2) * d_m2;
                    const double dF_dth_part = (6.0 * r - 15.0 * r2) * (th_m2 * d_m2);
                    trace_dS += dF_dth_part + dF_dAj * dAj;

                    const double ed2mu = evt * (dvt * ws.dmu0_cl[static_cast<std::size_t>(j)] + ws.d2mu0_cl[static_cast<std::size_t>(j)]);
                    const double d2vt = ((2.0 * dvt * th_m2 - 2.0 * ws.v_tilda[static_cast<std::size_t>(j)] * th_m3) - ed2mu - dvt * dAj) * inv_d;
                    const double d2Aj = dAj * dvt + Aj * d2vt + ed2mu;
                    const double d2F_dAj2 = (-22.0 + 78.0 * r - 60.0 * r2) * d_m3;
                    const double d2F_dAjdth = (6.0 - 48.0 * r + 60.0 * r2) * (th_m2 * d_m3);
                    const double d2F_dth2_part = -((12.0 * r - 30.0 * r2) * (th_m3 * d_m2) +
                                                   (-18.0 * r + 60.0 * r2) * (th_m2 * inv_d) * (th_m2 * d_m2));
                    const double d2F_tot = d2F_dth2_part + 2.0 * d2F_dAjdth * dAj + d2F_dAj2 * (dAj * dAj) + dF_dAj * d2Aj;
                    trace_d2S += -d2F_tot;
                }
            }
            G_theta_ord2 = ws.G_theta[0] - trace_dS / 24.0;
            const double H_theta_ord2 = ws.H_theta[0] - trace_d2S / 24.0;
            if (!R_FINITE(G_theta_ord2) || !R_FINITE(H_theta_ord2)) {
                fhl::throw_error("dispersion Newton step not ascent (Hessian not negative definite)");
            }
            if (th <= kCrThetaMin + 1e-12 && G_theta_ord2 <= 0.0) {
                ws.theta_next[0] = kCrThetaMin;
                boundary_kkt = 1;
            } else if (th > 100.0 && ws.G_theta[0] < 0.0 && G_theta_ord2 > 0.0) {
                used_damped_step = 1;
                const double h_reg = std::abs(ws.H_theta[0]) + std::abs(ws.G_theta[0]) / (0.5 * th) + 1e-12;
                double cand = th + ws.G_theta[0] / h_reg;
                if (!R_FINITE(cand) || cand > 0.5 * th) cand = 0.5 * th;
                if (cand < 0.25 * th) cand = 0.25 * th;
                if (cand < kCrThetaMin) cand = kCrThetaMin;
                ws.theta_next[0] = cand;
            } else {
                double step_th = 0.0;
                if (H_theta_ord2 > 0.0) {
                    step_th = G_theta_ord2 / H_theta_ord2;
                    if (step_th > 4.0 * th) { step_th = 4.0 * th; used_damped_step = 1; }
                } else {
                    used_damped_step = 1;
                    const double h_reg = std::abs(H_theta_ord2) + std::abs(G_theta_ord2) / (0.5 * th) + 1e-12;
                    step_th = G_theta_ord2 / h_reg;
                }
                double cand = th + step_th;
                if (!R_FINITE(cand)) {
                    used_damped_step = 1;
                    cand = (G_theta_ord2 >= 0.0) ? (2.0 * th) : (0.25 * th);
                }
                if (th > 10.0 * kCrThetaMin && cand < 0.25 * th) { used_damped_step = 1; cand = 0.25 * th; }
                if (cand < kCrThetaMin) { used_damped_step = 1; cand = kCrThetaMin; }
                if (cand > kCrThetaMax) { used_damped_step = 1; cand = kCrThetaMax; }
                ws.theta_next[0] = cand;
            }
        }

        // 7. Check convergence (including KKT boundary-zero optimality)
        double max_diff = 0.0;
        for (int j = 0; j < mp; ++j) max_diff = std::max(max_diff, std::abs(ws.beta_next[static_cast<std::size_t>(j)] - ws.beta_curr[static_cast<std::size_t>(j)]));
        for (int j = 0; j < m_s * m_s; ++j) max_diff = std::max(max_diff, std::abs(ws.theta_next[static_cast<std::size_t>(j)] - ws.theta_curr[static_cast<std::size_t>(j)]));

        int kkt_conv = 0;
        if (boundary_kkt && max_diff < tol) {
            if (order == 2) kkt_conv = (G_theta_ord2 <= tol) ? 1 : 0;
            else if (cov_type == 0) kkt_conv = (ws.G_theta[0] <= tol) ? 1 : 0;
            else if (cov_type == 1) {
                kkt_conv = 1;
                for (int c = 0; c < s; ++c) {
                    if (ws.theta_next[c + static_cast<std::size_t>(m_s) * c] <= kCrThetaMin + 1e-12 &&
                        ws.G_theta[static_cast<std::size_t>(c)] > tol) {
                        kkt_conv = 0;
                        break;
                    }
                }
            } else {
                kkt_conv = kkt_cov23_ok;
            }
        }
        const bool conv_now = (max_diff < tol && (!used_damped_step || kkt_conv));
        if (cov_type >= 2 && (order == 0 || order == 1) && eig_ok_curr &&
            ws.eig_vals_curr[static_cast<std::size_t>(m_s - 1)] > 10.0) {
            const double *theta_v_chk = (conv_now || iter < max_iter) ? ws.theta_next.data() : ws.theta_curr.data();
            if (cr_project_v_nullspace(m_s, n, theta_v_chk, ws.v_next.data())) {
                bv_state_valid = false;
                if (conv_now || iter == max_iter) {
                    ws.eval_bv_state(
                        X, cov_type, subhazard, order,
                        ws.beta_next.data(), ws.v_next.data(),
                        !is_tier_l, is_tier_l, use_precond,
                        true, (order == 2)
                    );
                    bv_state_valid = true;
                    if (is_tier_l) {
                        Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
                        if (!use_precond) {
                            for (int c2 = 0; c2 < m_s; ++c2) {
                                for (int c1 = 0; c1 < m_s; ++c1) {
                                    const double sval = ws.SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                                    if (sval != 0.0) sbuf.block(c1 * n, c2 * n, n, n).diagonal().array() += sval;
                                }
                            }
                        } else {
                            sbuf.diagonal().array() += 1.0;
                        }
                    } else {
                        ws.assemble_schur_buf_from_h0zz_blocks(cov_type, use_precond);
                    }
                    if (use_precond) ws.update_h_sc_bz();
                    if (!ws.factor_and_invert_1buf(use_precond, logdet_H_curr)) {
                        fhl::throw_error("Singular matrix in hlike.frailty (H)");
                    }
                }
            }
        }
        if (conv_now) {
            std::copy(ws.beta_next.begin(), ws.beta_next.end(), ws.beta_curr.begin());
            std::copy(ws.theta_next.begin(), ws.theta_next.end(), ws.theta_curr.begin());
            std::copy(ws.v_next.begin(), ws.v_next.end(), ws.v_curr.begin());
            converge = 1;
            break;
        }

        std::copy(ws.beta_next.begin(), ws.beta_next.end(), ws.beta_curr.begin());
        std::copy(ws.v_next.begin(), ws.v_next.end(), ws.v_curr.begin());
        double dth_theta = 0.0;
        for (int j = 0; j < m_s * m_s; ++j) dth_theta = std::max(dth_theta, std::abs(ws.theta_next[static_cast<std::size_t>(j)] - ws.theta_curr[static_cast<std::size_t>(j)]));
        if (iter > 30 && dth_theta > prev_dth_theta * 1.05) ++non_mono_theta_cnt;
        else if (dth_theta <= prev_dth_theta) non_mono_theta_cnt = 0;
        prev_dth_theta = dth_theta;
        if (iter < max_iter) {
            std::copy(ws.theta_next.begin(), ws.theta_next.end(), ws.theta_curr.begin());
        }
    }

    // 8. Post-processing: synchronize at final converged state and assemble compact or full outputs
    bool post_precond = false;
    if (converge) {
        if (!ws.solver.solve_inv(ws.theta_curr.data(), ws.SigmaInv.data(), m_s)) {
            fhl::throw_error("Covariance matrix Sigma(theta) is not positive definite in hlike.frailty");
        }
        if (cov_type >= 2 &&
            cr_sigma_eig(m_s, ws.theta_curr.data(), true, ws.eig_vals_curr.data(), ws.eig_vecs_curr.data()) &&
            (ws.eig_vals_curr[0] <= 1e-3 ||
             (ws.eig_vals_curr[static_cast<std::size_t>(m_s - 1)] > 10.0 &&
              (ws.eig_vals_curr[0] <= 0.02 || ws.eig_vals_curr[static_cast<std::size_t>(m_s - 1)] > 500.0 * ws.eig_vals_curr[0])))) {
            post_precond = true;
            for (int c = 0; c < m_s; ++c) {
                for (int r = c; r < m_s; ++r) {
                    double s_ds = 0.0, s_si = 0.0;
                    for (int a = 0; a < m_s; ++a) {
                        const double va = ws.eig_vecs_curr[r + static_cast<std::size_t>(m_s) * a] *
                                          ws.eig_vecs_curr[c + static_cast<std::size_t>(m_s) * a];
                        const double lam = ws.eig_vals_curr[static_cast<std::size_t>(a)];
                        s_ds += va * std::sqrt(lam);
                        s_si += va / lam;
                    }
                    ws.D_sig[r + static_cast<std::size_t>(m_s) * c] = s_ds;
                    ws.D_sig[c + static_cast<std::size_t>(m_s) * r] = s_ds;
                    ws.SigmaInv[r + static_cast<std::size_t>(m_s) * c] = s_si;
                    ws.SigmaInv[c + static_cast<std::size_t>(m_s) * r] = s_si;
                }
            }
        }
        if (is_tier_l) {
            ws.eval_bv_state(
                X, cov_type, subhazard, order,
                ws.beta_curr.data(), ws.v_curr.data(),
                false, true, post_precond, false, false
            );
            Eigen::MatrixXd &sbuf = ws.solver.schur_buffer(dim_Z);
            if (!post_precond) {
                for (int c2 = 0; c2 < m_s; ++c2) {
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        const double sval = ws.SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                        if (sval != 0.0) sbuf.block(c1 * n, c2 * n, n, n).diagonal().array() += sval;
                    }
                }
            } else {
                sbuf.diagonal().array() += 1.0;
            }
        } else {
            ws.assemble_schur_buf_from_h0zz_blocks(cov_type, post_precond);
        }
        if (post_precond) ws.update_h_sc_bz();
        if (!ws.factor_and_invert_1buf(post_precond, logdet_H_curr)) {
            fhl::throw_error("Singular matrix in hlike.frailty (H)");
        }
    } else if (last_used_precond) {
        post_precond = true;
    }

    fhl::ProtectGuard pg;
    SEXP H0_s = R_NilValue;
    SEXP H_s = R_NilValue;
    if (!compact_ret) {
        H0_s = pg.protect(Rf_allocMatrix(REALSXP, dim_H, dim_H));
        H_s = pg.protect(Rf_allocMatrix(REALSXP, dim_H, dim_H));
        Eigen::Map<Eigen::MatrixXd> H0m(REAL(H0_s), dim_H, dim_H);
        Eigen::Map<Eigen::MatrixXd> Hm(REAL(H_s), dim_H, dim_H);
        H0m.setZero();
        if (mp > 0) {
            H0m.topLeftCorner(mp, mp) = ws.H0_bb;
            H0m.topRightCorner(mp, dim_Z) = ws.H0_bz;
            H0m.bottomLeftCorner(dim_Z, mp) = ws.H0_bz.transpose();
        }
        if (!is_tier_l) {
            if (cov_type == 0) {
                H0m.bottomRightCorner(n, n) = ws.H0_zz_blocks[0];
            } else {
                for (int k = 0; k < m; ++k) {
                    H0m.block(mp + k * n, mp + k * n, n, n) = ws.H0_zz_blocks[static_cast<std::size_t>(k)];
                }
            }
        } else {
            for (int k = 0; k < m; ++k) {
                const int z_off = mp + ((cov_type == 0) ? 0 : (k * n));
                const int ny = ws.num_ys[static_cast<std::size_t>(k)];
                cr_gram_sweep_zz_only(
                    ws.group.data(), ws.cl_idx, N, n,
                    ws.his[static_cast<std::size_t>(k)].data(), ny,
                    subhazard, ws.u_ipcw.data(), ws.g_y.data(),
                    ws.exp_eta[static_cast<std::size_t>(k)].data(),
                    ws.Lambda_0[static_cast<std::size_t>(k)].data(),
                    ws.as_k[static_cast<std::size_t>(k)].data(),
                    H0m.block(z_off, z_off, n, n), (cov_type == 0 && k > 0), ws.F_buf, ws.nth
                );
            }
        }
        Hm = H0m;
        for (int c2 = 0; c2 < m_s; ++c2) {
            for (int c1 = 0; c1 < m_s; ++c1) {
                const double sval = ws.SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                if (sval != 0.0) Hm.block(mp + c1 * n, mp + c2 * n, n, n).diagonal().array() += sval;
            }
        }
    }

    double h1 = 0.0;
    for (int k = 0; k < m; ++k) {
        for (int r = 0; r < N; ++r) {
            if (ws.deltas[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] != 0.0) {
                h1 += ws.deltas[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)] *
                      std::log(ws.exp_eta[static_cast<std::size_t>(k)][static_cast<std::size_t>(r)]);
            }
        }
        const int ny = ws.num_ys[static_cast<std::size_t>(k)];
        for (int j = 0; j < ny; ++j) {
            h1 -= ws.ds[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)] *
                  std::log(ws.denom_k[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)]);
        }
    }

    const double logdet_theta = cr_logdet_spd(ws.solver, ws.theta_curr.data(), m_s);
    const double logdet_Q_2pi = static_cast<double>(n) * (-logdet_theta - static_cast<double>(m_s) * std::log(kTwoPi));
    cr_kron_mv(ws.SigmaInv.data(), m_s, n, ws.v_curr.data(), ws.tmp_Z1.data(), 1.0);
    double vQv = 0.0;
    for (int j = 0; j < dim_Z; ++j) vQv += ws.v_curr[static_cast<std::size_t>(j)] * ws.tmp_Z1[static_cast<std::size_t>(j)];

    const double hp = h1 + 0.5 * logdet_Q_2pi - 0.5 * vQv;
    const double logdet_H = post_precond
        ? (logdet_H_curr - static_cast<double>(n) * logdet_theta)
        : logdet_H_curr;
    const double Ahp = hp - 0.5 * logdet_H + 0.5 * static_cast<double>(dim_H) * std::log(kTwoPi);
    double rAIC = -2.0 * Ahp + 2.0 * static_cast<double>(s);

    // O(n m_s^2) cAIC trace: tr(H^{-1} H0) = mp + dim_Z - tr(H^{ZZ} Q_ZZ)
    // (using cancellation-free -lam_a * C_aa[a] when post_precond and lam_a <= 1e-4)
    double tr_Hinv_H0 = static_cast<double>(mp);
    const Eigen::MatrixXd &sbuf_fin = ws.solver.schur_buffer(dim_Z);
    if (!post_precond) {
        double tr_HQ = 0.0;
        for (int c2 = 0; c2 < m_s; ++c2) {
            for (int c1 = 0; c1 < m_s; ++c1) {
                const double s12 = ws.SigmaInv[c1 + static_cast<std::size_t>(m_s) * c2];
                if (s12 != 0.0) tr_HQ += s12 * sbuf_fin.block(c1 * n, c2 * n, n, n).diagonal().sum();
            }
        }
        tr_Hinv_H0 += static_cast<double>(dim_Z) - tr_HQ;
    } else {
        for (int a = 0; a < m_s; ++a) {
            const double lam_a = ws.eig_vals_curr[static_cast<std::size_t>(a)];
            if (lam_a > 1e-4) {
                double tr_vv = 0.0;
                for (int j = 0; j < n; ++j) {
                    double q_j = 0.0;
                    for (int c1 = 0; c1 < m_s; ++c1) {
                        const double v1 = ws.eig_vecs_curr[c1 + static_cast<std::size_t>(m_s) * a];
                        for (int c2 = 0; c2 < m_s; ++c2) {
                            q_j += v1 * sbuf_fin(c1 * n + j, c2 * n + j) *
                                   ws.eig_vecs_curr[c2 + static_cast<std::size_t>(m_s) * a];
                        }
                    }
                    tr_vv += (1.0 - q_j);
                }
                tr_Hinv_H0 += tr_vv;
            } else {
                const double caa = ws.compute_C_aa(cov_type, subhazard, a);
                tr_Hinv_H0 += -lam_a * caa;
            }
        }
    }
    const double cAIC = -2.0 * h1 + 2.0 * tr_Hinv_H0;

    double Fh_final = 0.0;
    if (order == 2) {
        const double inv_th_fin = 1.0 / ws.theta_curr[0];
        for (int j = 0; j < n; ++j) {
            int ok_j = 0;
            const double vt_j = cr_uniroot_brent_dhdv(
                -50.0, 50.0, 1e-10, 1000,
                ws.delta_sum_cl[static_cast<std::size_t>(j)],
                ws.mu_sum_cl[static_cast<std::size_t>(j)], inv_th_fin, ok_j
            );
            if (!ok_j) fhl::throw_error("uniroot failed in hlike.frailty (order=2 post-processing)");
            const double Aj = std::exp(vt_j) * ws.mu_sum_cl[static_cast<std::size_t>(j)];
            const double denom = Aj + inv_th_fin;
            const double inv_d = 1.0 / denom;
            const double r = Aj * inv_d;
            Fh_final += (3.0 * r - 5.0 * r * r) * inv_d;
        }
    }
    const double s_bv = Ahp - Fh_final / 24.0;
    if (exact_deriv && order == 2) rAIC = -2.0 * s_bv + 2.0 * static_cast<double>(s);

    SEXP out = pg.protect(Rf_allocVector(VECSXP, 16));
    SEXP beta_i_s = pg.protect(Rf_allocMatrix(REALSXP, p, m));
    std::copy_n(ws.beta_curr.data(), static_cast<std::size_t>(mp), REAL(beta_i_s));
    SET_VECTOR_ELT(out, 0, beta_i_s);

    SEXP theta_i_s = pg.protect(Rf_allocMatrix(REALSXP, m_s, m_s));
    std::copy_n(ws.theta_curr.data(), static_cast<std::size_t>(m_s) * static_cast<std::size_t>(m_s), REAL(theta_i_s));
    SET_VECTOR_ELT(out, 1, theta_i_s);

    SEXP v_i_s = pg.protect(Rf_allocMatrix(REALSXP, n, m_s));
    std::copy_n(ws.v_curr.data(), static_cast<std::size_t>(dim_Z), REAL(v_i_s));
    SET_VECTOR_ELT(out, 2, v_i_s);

    SET_VECTOR_ELT(out, 3, H_s);
    SET_VECTOR_ELT(out, 4, H0_s);

    SEXP beta_se_s = pg.protect(Rf_allocVector(REALSXP, mp));
    double *se_p = REAL(beta_se_s);
    for (int j = 0; j < mp; ++j) se_p[j] = std::sqrt(std::max(0.0, ws.S_inv(j, j)));
    SET_VECTOR_ELT(out, 5, beta_se_s);

    SEXP lam0_list_s = pg.protect(Rf_allocVector(VECSXP, m));
    for (int k = 0; k < m; ++k) {
        const int ny = ws.num_ys[static_cast<std::size_t>(k)];
        SEXP lk = PROTECT(Rf_allocVector(REALSXP, ny));
        std::copy_n(ws.lambda_0[static_cast<std::size_t>(k)].data(), ny, REAL(lk));
        SET_VECTOR_ELT(lam0_list_s, k, lk);
        UNPROTECT(1);
    }
    SET_VECTOR_ELT(out, 6, lam0_list_s);

    SET_VECTOR_ELT(out, 7, Rf_ScalarReal(h1));
    SET_VECTOR_ELT(out, 8, Rf_ScalarReal(hp));
    SET_VECTOR_ELT(out, 9, Rf_ScalarReal(Ahp));
    SET_VECTOR_ELT(out, 10, Rf_ScalarReal(rAIC));
    SET_VECTOR_ELT(out, 11, Rf_ScalarReal(cAIC));
    SET_VECTOR_ELT(out, 12, Rf_ScalarInteger(converge));
    SET_VECTOR_ELT(out, 13, Rf_ScalarInteger(final_iter));
    SET_VECTOR_ELT(out, 14, Rf_ScalarReal(s_bv));
    SET_VECTOR_ELT(out, 15, Rf_ScalarReal(Fh_final));

    pg.release();
    return out;
}

SEXP fhl_fit_subhazard_null_impl(
    SEXP X_s, SEXP time_s, SEXP index_s,
    SEXP y1_s, SEXP d1_s, SEXP ipcw_left_s
) {
    if (!Rf_isMatrix(X_s) || !Rf_isReal(X_s)) fhl::throw_error("X must be a numeric matrix in fhl_fit_subhazard_null");
    if (!Rf_isReal(time_s) || !Rf_isInteger(index_s)) fhl::throw_error("Invalid time/index in fhl_fit_subhazard_null");
    if ((TYPEOF(y1_s) != REALSXP && TYPEOF(y1_s) != INTSXP) ||
        (TYPEOF(d1_s) != REALSXP && TYPEOF(d1_s) != INTSXP)) {
        fhl::throw_error("y1 and d1 must be numeric vectors in fhl_fit_subhazard_null");
    }
    if (Rf_length(ipcw_left_s) != 1) fhl::throw_error("ipcw_left must be scalar in fhl_fit_subhazard_null");

    const int N = Rf_nrows(X_s);
    const int p = Rf_ncols(X_s);
    const int ny = LENGTH(y1_s);
    const int ipcw_left_raw = Rf_asInteger(ipcw_left_s);
    if (ipcw_left_raw == NA_INTEGER) {
        fhl::throw_error("ipcw_left must be a non-NA logical or integer scalar in fhl_fit_subhazard_null");
    }
    const int ipcw_left = (ipcw_left_raw != 0) ? 1 : 0;
    if (N <= 0 || p <= 0 || ny <= 0 || LENGTH(time_s) != N || LENGTH(index_s) != N || LENGTH(d1_s) != ny) {
        fhl::throw_error("Invalid dimensions in fhl_fit_subhazard_null");
    }

    const double *X = REAL(X_s);
    const double *time_p = REAL(time_s);
    const int *index_p = INTEGER(index_s);
    const std::size_t np_sz = static_cast<std::size_t>(N) * static_cast<std::size_t>(p);
    for (std::size_t idx = 0; idx < np_sz; ++idx) {
        if (!R_FINITE(X[idx])) {
            fhl::throw_error("X contains non-finite values in fhl_fit_subhazard_null");
        }
    }
    for (int i = 0; i < N; ++i) {
        if (!R_FINITE(time_p[i]) || time_p[i] < 0.0) {
            fhl::throw_error("time contains invalid or non-finite values in fhl_fit_subhazard_null");
        }
        if (i > 0 && time_p[i] < time_p[i - 1]) {
            fhl::throw_error("time must be sorted in non-decreasing order in fhl_fit_subhazard_null");
        }
        if (index_p[i] == NA_INTEGER || index_p[i] < 0) {
            fhl::throw_error("index contains invalid or negative values in fhl_fit_subhazard_null");
        }
    }
    std::vector<double> yk_buf, dk_buf;
    const double *yk = cr_real_ptr(y1_s, yk_buf);
    const double *dk = cr_real_ptr(d1_s, dk_buf);
    for (int j = 0; j < ny; ++j) {
        if (!R_FINITE(yk[j]) || yk[j] < 0.0 || (j > 0 && yk[j] < yk[j - 1])) {
            fhl::throw_error("Invalid event times y1 in fhl_fit_subhazard_null");
        }
        if (!R_FINITE(dk[j]) || dk[j] <= 0.0) {
            fhl::throw_error("Invalid event counts d1 in fhl_fit_subhazard_null");
        }
    }

    std::vector<double> deltas(static_cast<std::size_t>(N));
    std::vector<int> hi(static_cast<std::size_t>(N)), group_zero(static_cast<std::size_t>(N), 0);
    int ptr = 0;
    for (int i = 0; i < N; ++i) {
        deltas[static_cast<std::size_t>(i)] = (index_p[i] == 1) ? 1.0 : 0.0;
        while (ptr < ny && yk[ptr] <= time_p[i]) ++ptr;
        hi[static_cast<std::size_t>(i)] = ptr;
    }

    CRClusterIndex cl_idx;
    cl_idx.init(group_zero.data(), N, 1);

    const int nth = fhl::fhl_omp_threads();
    std::vector<CRRiskWorkspace> risk_pool(static_cast<std::size_t>(nth));
    std::vector<double> tmp_N_pool(fhl::checked_mul_size(static_cast<std::size_t>(nth), static_cast<std::size_t>(N), "subhazard_null::tmp_N_pool"));
    for (int tid = 0; tid < nth; ++tid) {
        risk_pool[static_cast<std::size_t>(tid)].ensure(N, ny);
    }

    std::vector<double> G_obs(static_cast<std::size_t>(N)), g_y(static_cast<std::size_t>(ny)), u_ipcw(static_cast<std::size_t>(N));
    cr_compute_km_censoring(time_p, index_p, N, yk, ny, ipcw_left, G_obs.data(), g_y.data(), risk_pool[0]);
    for (int i = 0; i < N; ++i) {
        u_ipcw[static_cast<std::size_t>(i)] = (index_p[i] != 0 && index_p[i] != 1 && G_obs[static_cast<std::size_t>(i)] > 0.0)
            ? (1.0 / G_obs[static_cast<std::size_t>(i)]) : 0.0;
    }

    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p), beta_try(p), grad(p), step(p);
    Eigen::MatrixXd H_XX(p, p), H_inv(p, p), G_bz_tmp(p, 1), G_zz_tmp(1, 1), F_buf, X_sc_buf;
    std::vector<double> eta(static_cast<std::size_t>(N)), exp_eta(static_cast<std::size_t>(N));
    std::vector<double> resid(static_cast<std::size_t>(N)), Lambda_0(static_cast<std::size_t>(N));
    std::vector<double> denom(static_cast<std::size_t>(ny)), lam0(static_cast<std::size_t>(ny)), as_k(static_cast<std::size_t>(ny));
    Eigen::Map<const Eigen::MatrixXd> Xm(X, N, p);
    fhl::SchurSolver solver;

    constexpr double kNullMonotoneCap = 25.0;
    int conv = 0;
    double ll_curr = 0.0;
    bool has_valid = false;
    bool use_valid_fallback = false;
    Eigen::VectorXd beta_valid = beta;
    double ll_valid = 0.0;
    Eigen::MatrixXd H_valid(p, p);

    for (int iter = 1; iter <= 50; ++iter) {
        fhl::check_interrupt();
        Eigen::Map<Eigen::VectorXd>(eta.data(), N).noalias() = Xm * beta;
        bool ok_state = true;
        for (int i = 0; i < N; ++i) {
            exp_eta[static_cast<std::size_t>(i)] = std::exp(eta[static_cast<std::size_t>(i)]);
            if (!R_FINITE(exp_eta[static_cast<std::size_t>(i)])) { ok_state = false; break; }
        }
        if (!ok_state) {
            if (has_valid) { use_valid_fallback = true; break; }
            fhl::throw_error("Non-finite exp(eta) in fhl_fit_subhazard_null");
        }
        cr_risk_backward(hi.data(), N, ny, 1, u_ipcw.data(), g_y.data(), exp_eta.data(), denom.data(), risk_pool[0]);

        ll_curr = 0.0;
        for (int i = 0; i < N; ++i) ll_curr += deltas[static_cast<std::size_t>(i)] * eta[static_cast<std::size_t>(i)];
        for (int j = 0; j < ny; ++j) {
            const double dj = denom[static_cast<std::size_t>(j)];
            if (!R_FINITE(dj) || dj <= 0.0) {
                if (has_valid) { ok_state = false; break; }
                fhl::throw_error("Non-positive risk-set denominator in fhl_fit_subhazard_null");
            }
            ll_curr -= dk[j] * std::log(dj);
            lam0[static_cast<std::size_t>(j)] = dk[j] / dj;
            as_k[static_cast<std::size_t>(j)] = (lam0[static_cast<std::size_t>(j)] * lam0[static_cast<std::size_t>(j)]) / dk[j];
        }
        if (!ok_state || !R_FINITE(ll_curr)) {
            if (has_valid) { use_valid_fallback = true; break; }
            fhl::throw_error("Non-finite likelihood in fhl_fit_subhazard_null");
        }
        cr_risk_forward(hi.data(), N, ny, 1, u_ipcw.data(), g_y.data(), lam0.data(), Lambda_0.data(), risk_pool[0]);

        for (int i = 0; i < N; ++i) {
            resid[static_cast<std::size_t>(i)] = deltas[static_cast<std::size_t>(i)] -
                                                 exp_eta[static_cast<std::size_t>(i)] * Lambda_0[static_cast<std::size_t>(i)];
        }
        grad.noalias() = Xm.transpose() * Eigen::Map<const Eigen::VectorXd>(resid.data(), N);

        cr_gram_sweep_blocks(
            X, group_zero.data(), cl_idx, N, p, 1, hi.data(), ny, 1, u_ipcw.data(), g_y.data(),
            exp_eta.data(), Lambda_0.data(), as_k.data(),
            H_XX, G_bz_tmp, G_zz_tmp, false, F_buf, X_sc_buf, risk_pool, tmp_N_pool, nth
        );
        if (!grad.allFinite() || !H_XX.allFinite() || !solver.solve_inv(H_XX.data(), H_inv.data(), p)) {
            if (has_valid) { use_valid_fallback = true; break; }
            fhl::throw_error("Singular matrix H in subHazard null fit");
        }
        has_valid = true;
        beta_valid = beta;
        ll_valid = ll_curr;
        H_valid = H_XX;

        step.noalias() = H_inv * grad;
        if (!step.allFinite()) {
            use_valid_fallback = true;
            break;
        }
        const double step_inf = step.cwiseAbs().maxCoeff();
        double step_scale = (step_inf > kNullMonotoneCap) ? (kNullMonotoneCap / step_inf) : 1.0;
        bool accept = false;
        for (int hs = 0; hs < 24; ++hs) {
            beta_try = beta + step_scale * step;
            Eigen::Map<Eigen::VectorXd>(eta.data(), N).noalias() = Xm * beta_try;
            bool ok_e = true;
            for (int i = 0; i < N; ++i) {
                exp_eta[static_cast<std::size_t>(i)] = std::exp(eta[static_cast<std::size_t>(i)]);
                if (!R_FINITE(exp_eta[static_cast<std::size_t>(i)])) { ok_e = false; break; }
            }
            if (ok_e) {
                cr_risk_backward(hi.data(), N, ny, 1, u_ipcw.data(), g_y.data(), exp_eta.data(), denom.data(), risk_pool[0]);
                double ll_try = 0.0;
                for (int i = 0; i < N; ++i) ll_try += deltas[static_cast<std::size_t>(i)] * eta[static_cast<std::size_t>(i)];
                for (int j = 0; j < ny; ++j) {
                    const double dj = denom[static_cast<std::size_t>(j)];
                    if (!R_FINITE(dj) || dj <= 0.0) { ok_e = false; break; }
                    ll_try -= dk[j] * std::log(dj);
                }
                if (ok_e && R_FINITE(ll_try) && ll_try >= ll_curr - 1e-12) {
                    accept = true;
                    break;
                }
            }
            step_scale *= 0.5;
        }
        if (!accept || beta_try.cwiseAbs().maxCoeff() > kNullMonotoneCap) {
            use_valid_fallback = true;
            break;
        }

        const double max_step = (beta_try - beta).cwiseAbs().maxCoeff();
        beta = beta_try;
        if (max_step < 1e-12) { conv = 1; break; }
    }

    double ll_0 = ll_valid;
    double logdet_H0 = 0.0;
    if (use_valid_fallback) {
        beta = beta_valid;
        H_XX = H_valid;
        conv = 0;
        logdet_H0 = cr_logdet_spd(solver, H_XX.data(), p);
    } else {
        Eigen::Map<Eigen::VectorXd>(eta.data(), N).noalias() = Xm * beta;
        bool ok_final = true;
        for (int i = 0; i < N; ++i) {
            exp_eta[static_cast<std::size_t>(i)] = std::exp(eta[static_cast<std::size_t>(i)]);
            if (!R_FINITE(exp_eta[static_cast<std::size_t>(i)])) { ok_final = false; break; }
        }
        if (ok_final) {
            cr_risk_backward(hi.data(), N, ny, 1, u_ipcw.data(), g_y.data(), exp_eta.data(), denom.data(), risk_pool[0]);
            ll_0 = 0.0;
            for (int i = 0; i < N; ++i) ll_0 += deltas[static_cast<std::size_t>(i)] * eta[static_cast<std::size_t>(i)];
            for (int j = 0; j < ny; ++j) {
                const double dj = denom[static_cast<std::size_t>(j)];
                if (!R_FINITE(dj) || dj <= 0.0) { ok_final = false; break; }
                ll_0 -= dk[j] * std::log(dj);
                lam0[static_cast<std::size_t>(j)] = dk[j] / dj;
                as_k[static_cast<std::size_t>(j)] = (lam0[static_cast<std::size_t>(j)] * lam0[static_cast<std::size_t>(j)]) / dk[j];
            }
        }
        if (ok_final && R_FINITE(ll_0)) {
            cr_risk_forward(hi.data(), N, ny, 1, u_ipcw.data(), g_y.data(), lam0.data(), Lambda_0.data(), risk_pool[0]);
            cr_gram_sweep_blocks(
                X, group_zero.data(), cl_idx, N, p, 1, hi.data(), ny, 1, u_ipcw.data(), g_y.data(),
                exp_eta.data(), Lambda_0.data(), as_k.data(),
                H_XX, G_bz_tmp, G_zz_tmp, false, F_buf, X_sc_buf, risk_pool, tmp_N_pool, nth
            );
            logdet_H0 = H_XX.allFinite() ? solver.logdet_spd(H_XX.data(), p) : NA_REAL;
            if (!R_FINITE(logdet_H0)) ok_final = false;
        }
        if (!ok_final) {
            if (!has_valid) fhl::throw_error("Non-positive-definite or asymmetric matrix in competing risks logdet");
            beta = beta_valid;
            ll_0 = ll_valid;
            H_XX = H_valid;
            conv = 0;
            logdet_H0 = cr_logdet_spd(solver, H_XX.data(), p);
        }
    }
    const double loglik_noFrailty = ll_0 - 0.5 * (logdet_H0 - static_cast<double>(p) * std::log(kTwoPi));

    fhl::ProtectGuard pg;
    SEXP out = pg.protect(Rf_allocVector(VECSXP, 5));
    SEXP beta_out = pg.protect(Rf_allocVector(REALSXP, p));
    std::copy_n(beta.data(), static_cast<std::size_t>(p), REAL(beta_out));
    SET_VECTOR_ELT(out, 0, beta_out);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(ll_0));
    SEXP H_out = pg.protect(Rf_allocMatrix(REALSXP, p, p));
    std::copy_n(H_XX.data(), fhl::checked_mul_size(static_cast<std::size_t>(p), static_cast<std::size_t>(p), "subhazard_null::H_out"), REAL(H_out));
    SET_VECTOR_ELT(out, 2, H_out);
    SET_VECTOR_ELT(out, 3, Rf_ScalarReal(loglik_noFrailty));
    SET_VECTOR_ELT(out, 4, Rf_ScalarInteger(conv));
    pg.release();
    return out;
}

} // namespace

extern "C" {

SEXP fhl_fit_competing_risks(
    SEXP X_s, SEXP group_s, SEXP n_s, SEXP time_s, SEXP index_s,
    SEXP y_list, SEXP d_list, SEXP beta_init_s, SEXP theta_init_s,
    SEXP v_init_s, SEXP order_s, SEXP cov_type_s, SEXP subhazard_s,
    SEXP max_iter_s, SEXP tol_s, SEXP ipcw_left_s, SEXP exact_deriv_s
) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        return fhl_fit_competing_risks_impl(
            X_s, group_s, n_s, time_s, index_s, y_list, d_list,
            beta_init_s, theta_init_s, v_init_s, order_s, cov_type_s,
            subhazard_s, max_iter_s, tol_s, ipcw_left_s, exact_deriv_s
        );
    });
}

SEXP fhl_fit_subhazard_null(
    SEXP X_s, SEXP time_s, SEXP index_s,
    SEXP y1_s, SEXP d1_s, SEXP ipcw_left_s
) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        return fhl_fit_subhazard_null_impl(X_s, time_s, index_s, y1_s, d1_s, ipcw_left_s);
    });
}

} // extern "C"
