#include "fhl_core_cpp.h"
#include "fhl_native_api_cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using fhl::DoubleDouble;

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kHalfLog2Pi = 0.9189385332046727417803297364056;
constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
constexpr int kObsBlockSize = 256;
constexpr int kClusterChunkSize = 32;
constexpr std::size_t kPairMapMaxPairs = 2000000;

inline std::size_t sz(int k) noexcept { return static_cast<std::size_t>(k); }
inline double log_surv_norm(double x) noexcept;

// Pure C++17 thread-safe inverse Mills ratio jet: V(x), xi(x), and xi'(x).
inline void mills_jet(double x, double &v_out, double &xi_out, double *dxi_out) noexcept {
    if (x <= 4.0) {
        if (x < -38.5) {
            v_out = 0.0;
            xi_out = 0.0;
            if (dxi_out) *dxi_out = 0.0;
            return;
        }
        const double log_phi = -kHalfLog2Pi - 0.5 * x * x;
        const double vm = std::exp(log_phi - log_surv_norm(x));
        if (vm == 0.0 || !std::isfinite(vm)) {
            v_out = 0.0;
            xi_out = 0.0;
            if (dxi_out) *dxi_out = 0.0;
            return;
        }
        const double xim = vm * (vm - x);
        v_out = vm;
        xi_out = xim;
        if (dxi_out) *dxi_out = (2.0 * vm - x) * xim - vm;
        return;
    }

    if (x <= 18.0) {
        double u_cf = 0.0;
        for (int k = 60; k >= 4; --k) u_cf = static_cast<double>(k) / (x + u_cf);
        const double c3 = 3.0 / (x + u_cf);
        const double c2 = 2.0 / (x + c3);
        const double r = 1.0 / (x + c2);
        const double vm = x + r;
        v_out = vm;
        xi_out = vm * r;
        if (dxi_out) *dxi_out = r * (c2 * c3 - 3.0 * r * c2 + 2.0 * r * r);
        return;
    }

    static constexpr double b_coef[12] = {
        1.0, -2.0, 10.0, -74.0, 706.0, -8162.0,
        110410.0, -1708394.0, 29752066.0, -576037442.0,
        12277827850.0, -285764591114.0
    };
    static constexpr double xi_coef[11] = {
        -1.0, 6.0, -50.0, 518.0, -6354.0, 89782.0,
        -1435330.0, 25625910.0, -505785122.0,
        10944711398.0, -257834384850.0
    };
    const double z = 1.0 / (x * x);
    double pv = b_coef[11];
    for (int k = 10; k >= 0; --k) pv = b_coef[k] + z * pv;
    v_out = x + pv / x;

    double pxi = xi_coef[10];
    for (int k = 9; k >= 0; --k) pxi = xi_coef[k] + z * pxi;
    xi_out = 1.0 + z * pxi;
    if (dxi_out) {
        double pxip = -22.0 * xi_coef[10];
        for (int k = 9; k >= 0; --k) pxip = (-2.0 * static_cast<double>(k + 1)) * xi_coef[k] + z * pxip;
        *dxi_out = pxip / (x * x * x);
    }
}

// Pure C++17 thread-safe log(1 - Phi(x)) = log(Phi(-x)) without underflow or negative-tail loss.
inline double log_surv_norm(double x) noexcept {
    if (x < -4.0) {
        double vm = 0.0, xim = 0.0;
        mills_jet(-x, vm, xim, nullptr);
        return std::log1p(-std::exp(-kHalfLog2Pi - 0.5 * x * x) / vm);
    }
    if (x <= 0.0) return std::log1p(-0.5 * std::erfc(-x * kInvSqrt2));
    if (x <= 4.0) return std::log(0.5 * std::erfc(x * kInvSqrt2));
    double vm = 0.0, xim = 0.0;
    mills_jet(x, vm, xim, nullptr);
    return -kHalfLog2Pi - 0.5 * x * x - std::log(vm);
}

inline void check_bound(double val, double min_val, const char *what, const char *fn, const char *kind) {
    if (!std::isfinite(val) || val <= min_val) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s: %s %s non-positive or non-finite (%g)", fn, what, kind, val);
        throw std::runtime_error(buf);
    }
}
inline void check_pos(double val, const char *what, const char *fn) {
    check_bound(val, 1e-10, what, fn, "component");
}
inline void check_denom(double val, const char *what, const char *fn) {
    check_bound(val, 0.0, what, fn, "denominator");
}

void parse_maxiter(SEXP maxiter_s, const char *fn_name, int &maxiter_out, int &mord_out) {
    if ((TYPEOF(maxiter_s) != INTSXP && TYPEOF(maxiter_s) != REALSXP) ||
        Rf_length(maxiter_s) < 1 || Rf_length(maxiter_s) > 2) {
        throw std::invalid_argument(
            std::string("maxiter must be a positive integer scalar or length-2 c(maxiter, mord) in ") + fn_name);
    }
    const int maxiter = Rf_asInteger(maxiter_s);
    if (maxiter == NA_INTEGER || maxiter < 1) {
        throw std::invalid_argument(std::string("maxiter must be >= 1 in ") + fn_name);
    }
    int mord = 0;
    if (Rf_length(maxiter_s) == 2) {
        if (TYPEOF(maxiter_s) == INTSXP) {
            mord = INTEGER(maxiter_s)[1];
        } else {
            const double mv = REAL(maxiter_s)[1];
            mord = (mv == 0.0) ? 0 : ((mv == 1.0) ? 1 : NA_INTEGER);
        }
        if (mord == NA_INTEGER || (mord != 0 && mord != 1)) {
            throw std::invalid_argument(std::string("mord in maxiter[2] must be 0 or 1 in ") + fn_name);
        }
    }
    maxiter_out = maxiter;
    mord_out = mord;
}

void check_finite_vec(const double *v, std::size_t len, const char *name, const char *fn_name) {
    for (std::size_t i = 0; i < len; ++i) {
        if (!std::isfinite(v[i])) {
            throw std::invalid_argument(std::string(name) + " contains non-finite values in " + fn_name);
        }
    }
}

bool need_precond(int nn, int pp, const double *x) noexcept {
    const std::size_t tot = sz(nn) * sz(pp);
    for (std::size_t idx = 0; idx < tot; ++idx) {
        if (std::fabs(x[idx]) > 100.0) return true;
    }
    return false;
}

bool precond_qr(
    int nn, int pp, const double *x,
    std::vector<double> &x_tilde, std::vector<DoubleDouble> &R_inv, double *beta_inout
) {
    const std::size_t n_sz = sz(nn), p_sz = sz(pp);
    std::vector<DoubleDouble> Q(n_sz * p_sz), R(p_sz * p_sz);
    x_tilde.resize(n_sz * p_sz);
    R_inv.assign(p_sz * p_sz, DoubleDouble{});

    const DoubleDouble dd_n{static_cast<double>(nn), 0.0};
    const DoubleDouble sqrt_n = DoubleDouble::sqrt(dd_n);

    for (int j = 0; j < pp; ++j) {
        const double *xcol = x + sz(j) * n_sz;
        DoubleDouble *qcol = Q.data() + sz(j) * n_sz;
        DoubleDouble raw_ss{};
        for (int r = 0; r < nn; ++r) {
            const DoubleDouble v{xcol[r], 0.0};
            qcol[r] = v;
            raw_ss = raw_ss + DoubleDouble::mul(v, v);
        }
        const DoubleDouble raw_norm = DoubleDouble::sqrt(raw_ss);
        if (!std::isfinite(raw_norm.hi) || raw_norm.hi <= 0.0) return false;

        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
                const DoubleDouble *qk = Q.data() + sz(k) * n_sz;
                DoubleDouble dot{};
                for (int r = 0; r < nn; ++r) dot = dot + DoubleDouble::mul(qk[r], qcol[r]);
                const DoubleDouble rk = DoubleDouble::div(dot, dd_n);
                const std::size_t ridx = sz(k) + p_sz * sz(j);
                R[ridx] = R[ridx] + rk;
                for (int r = 0; r < nn; ++r) qcol[r] = qcol[r] - DoubleDouble::mul(rk, qk[r]);
            }
        }

        DoubleDouble ss{};
        for (int r = 0; r < nn; ++r) ss = ss + DoubleDouble::mul(qcol[r], qcol[r]);
        const DoubleDouble qnorm = DoubleDouble::sqrt(ss);
        if (!std::isfinite(qnorm.hi) || qnorm.hi <= 1e-12 * raw_norm.hi) return false;

        const DoubleDouble diag_r = DoubleDouble::div(qnorm, sqrt_n);
        R[sz(j) + p_sz * sz(j)] = diag_r;
        const DoubleDouble inv_diag = DoubleDouble::div(DoubleDouble{1.0, 0.0}, diag_r);
        double *xt_col = x_tilde.data() + sz(j) * n_sz;
        for (int r = 0; r < nn; ++r) {
            qcol[r] = DoubleDouble::mul(qcol[r], inv_diag);
            xt_col[r] = qcol[r].to_double();
        }
    }

    if (beta_inout) {
        for (int i = 0; i < pp; ++i) {
            DoubleDouble s{};
            for (int j = i; j < pp; ++j) s = s + DoubleDouble::mul_d(R[sz(i) + p_sz * sz(j)], beta_inout[j]);
            beta_inout[i] = s.to_double();
        }
    }

    for (int j = 0; j < pp; ++j) {
        R_inv[sz(j) + p_sz * sz(j)] = DoubleDouble::div(DoubleDouble{1.0, 0.0}, R[sz(j) + p_sz * sz(j)]);
        for (int i = j - 1; i >= 0; --i) {
            DoubleDouble s{};
            for (int k = i + 1; k <= j; ++k) {
                s = s + DoubleDouble::mul(R[sz(i) + p_sz * sz(k)], R_inv[sz(k) + p_sz * sz(j)]);
            }
            R_inv[sz(i) + p_sz * sz(j)] = DoubleDouble::div(-s, R[sz(i) + p_sz * sz(i)]);
        }
    }
    return true;
}

void unprecond_beta_inplace(int pp, const std::vector<DoubleDouble> &R_inv, double *beta) {
    if (!beta || R_inv.empty()) return;
    const std::size_t p_sz = sz(pp);
    for (int i = 0; i < pp; ++i) {
        DoubleDouble s{};
        for (int j = i; j < pp; ++j) s = s + DoubleDouble::mul_d(R_inv[sz(i) + p_sz * sz(j)], beta[j]);
        beta[i] = s.to_double();
    }
}

bool eval_se_from_hinv(
    int pp, const std::vector<DoubleDouble> *R_inv, const double *Hinv, std::size_t ld_h, double *se_beh
) {
    bool ok = true;
    const std::size_t p_sz = sz(pp);
    for (int i = 0; i < pp; ++i) {
        double vdiag = 0.0;
        if (!R_inv || R_inv->empty()) {
            vdiag = Hinv[sz(i) + ld_h * sz(i)];
        } else {
            DoubleDouble acc{};
            for (int j = i; j < pp; ++j) {
                const DoubleDouble rij = (*R_inv)[sz(i) + p_sz * sz(j)];
                for (int k = i; k < pp; ++k) {
                    const DoubleDouble rik = (*R_inv)[sz(i) + p_sz * sz(k)];
                    acc = acc + DoubleDouble::mul(DoubleDouble::mul_d(rij, Hinv[sz(j) + ld_h * sz(k)]), rik);
                }
            }
            vdiag = acc.to_double();
        }
        if (!std::isfinite(vdiag) || vdiag <= 0.0) {
            se_beh[i] = NA_REAL;
            ok = false;
        } else {
            se_beh[i] = std::sqrt(vdiag);
        }
    }
    return ok;
}

void compute_col_scale(int nn, int pp, const double *x, std::vector<double> &col_scale) {
    col_scale.resize(sz(pp));
    for (int a = 0; a < pp; ++a) {
        const double *xcol = x + sz(a) * sz(nn);
        double max_abs = 0.0;
        for (int r = 0; r < nn; ++r) max_abs = std::fmax(max_abs, std::fabs(xcol[r]));
        col_scale[sz(a)] = std::fmax(1.0, max_abs);
    }
}

bool invert_spd_small(const Eigen::MatrixXd &S, Eigen::MatrixXd &S_inv) {
    const int p = static_cast<int>(S.rows());
    if (p <= 0 || !S.allFinite()) return false;
    for (int i = 0; i < p; ++i) if (S(i, i) <= 0.0) return false;
    Eigen::LLT<Eigen::MatrixXd> llt(S);
    if (llt.info() != Eigen::Success) return false;
    const auto &L = llt.matrixL();
    for (int i = 0; i < p; ++i) if (!std::isfinite(L(i, i)) || L(i, i) <= 0.0) return false;
    S_inv = llt.solve(Eigen::MatrixXd::Identity(p, p));
    return S_inv.allFinite();
}

SEXP pack_hl01_result(
    int pp, int qq, int nrand,
    const double *beta_in, const std::vector<DoubleDouble> *R_inv,
    const double *Hinv_XX, std::size_t ld_h, const double *v_out,
    const double *alpha, double phi, int i_count, double convergence
) {
    std::vector<double> beta_final(beta_in, beta_in + pp);
    if (R_inv && !R_inv->empty()) unprecond_beta_inplace(pp, *R_inv, beta_final.data());
    std::vector<double> se_beh(sz(pp));
    eval_se_from_hinv(pp, R_inv, Hinv_XX, ld_h, se_beh.data());

    const int n_elts = (nrand == 1) ? 7 : 8;
    SEXP out = PROTECT(Rf_allocVector(VECSXP, n_elts));
    SEXP beta_s = PROTECT(Rf_allocVector(REALSXP, pp));
    SEXP se_s = PROTECT(Rf_allocVector(REALSXP, pp));
    SEXP v_s = PROTECT(Rf_allocVector(REALSXP, qq));
    std::copy_n(beta_final.data(), pp, REAL(beta_s));
    std::copy_n(se_beh.data(), pp, REAL(se_s));
    std::copy_n(v_out, qq, REAL(v_s));

    SET_VECTOR_ELT(out, 0, beta_s);
    SET_VECTOR_ELT(out, 1, se_s);
    SET_VECTOR_ELT(out, 2, v_s);
    SET_VECTOR_ELT(out, 3, Rf_ScalarReal(alpha[0]));
    if (nrand == 2) SET_VECTOR_ELT(out, 4, Rf_ScalarReal(alpha[1]));
    SET_VECTOR_ELT(out, nrand + 3, Rf_ScalarReal(phi));
    SET_VECTOR_ELT(out, nrand + 4, Rf_ScalarInteger(i_count));
    SET_VECTOR_ELT(out, nrand + 5, Rf_ScalarReal(convergence));
    UNPROTECT(4);
    return out;
}

SEXP pack_hl11_result(
    int pp, int qq, int nrand,
    const double *beta, const double *se_beh, const double *v,
    const double *alpha, double phi, int iter_done, double last_pdiff,
    int converged_flag, const char *status_str, const char *reason_str,
    const std::vector<DoubleDouble> *R_inv
) {
    std::vector<double> beta_out(sz(pp), NA_REAL);
    if (beta) {
        std::copy_n(beta, pp, beta_out.data());
        if (R_inv && !R_inv->empty()) unprecond_beta_inplace(pp, *R_inv, beta_out.data());
    }

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 10));
    SEXP beta_s = PROTECT(Rf_allocVector(REALSXP, pp));
    SEXP se_s = PROTECT(Rf_allocVector(REALSXP, pp));
    SEXP v_s = PROTECT(Rf_allocVector(REALSXP, qq));
    SEXP alpha_s = PROTECT(Rf_allocVector(REALSXP, nrand));

    for (int j = 0; j < pp; ++j) {
        REAL(beta_s)[j] = beta_out[sz(j)];
        REAL(se_s)[j] = (converged_flag && se_beh) ? se_beh[j] : NA_REAL;
    }
    for (int j = 0; j < qq; ++j) REAL(v_s)[j] = v ? v[j] : NA_REAL;
    for (int r = 0; r < nrand; ++r) REAL(alpha_s)[r] = alpha ? alpha[r] : NA_REAL;

    SET_VECTOR_ELT(out, 0, beta_s);
    SET_VECTOR_ELT(out, 1, se_s);
    SET_VECTOR_ELT(out, 2, v_s);
    SET_VECTOR_ELT(out, 3, alpha_s);
    SET_VECTOR_ELT(out, 4, Rf_ScalarReal(phi));
    SET_VECTOR_ELT(out, 5, Rf_ScalarInteger(iter_done));
    SET_VECTOR_ELT(out, 6, Rf_ScalarReal(last_pdiff));
    SET_VECTOR_ELT(out, 7, Rf_ScalarLogical(converged_flag ? 1 : 0));
    SET_VECTOR_ELT(out, 8, Rf_mkString(status_str));
    SET_VECTOR_ELT(out, 9, Rf_mkString(reason_str));
    UNPROTECT(5);
    return out;
}

// ============================================================================
// Sparse Z validation and construction (INTSXP, dgCMatrix, dense REALSXP)
// ============================================================================

inline bool is_dgcmatrix(SEXP s) noexcept { return Rf_isS4(s) && Rf_inherits(s, "dgCMatrix"); }
inline bool is_real_matrix(SEXP s) noexcept { return TYPEOF(s) == REALSXP && Rf_isMatrix(s); }

struct AftSparseZ {
    int n = 0;
    int q = 0;
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> csc;
    Eigen::SparseMatrix<double, Eigen::RowMajor, int> csr;
};

void validate_dgcmatrix(SEXP s_z, int n_expected, int q_expected, const char *fn_name,
                        const int *&p_out, const int *&i_out, const double *&x_out) {
    SEXP s_dim = R_do_slot(s_z, Rf_install("Dim"));
    if (TYPEOF(s_dim) != INTSXP || Rf_length(s_dim) != 2 ||
        INTEGER(s_dim)[0] != n_expected || INTEGER(s_dim)[1] != q_expected) {
        throw std::invalid_argument(std::string("Invalid dgCMatrix dimensions in ") + fn_name);
    }
    SEXP s_p = R_do_slot(s_z, Rf_install("p"));
    SEXP s_i = R_do_slot(s_z, Rf_install("i"));
    SEXP s_x = R_do_slot(s_z, Rf_install("x"));
    if (TYPEOF(s_p) != INTSXP || q_expected > std::numeric_limits<int>::max() - 1 ||
        static_cast<R_xlen_t>(Rf_xlength(s_p)) != static_cast<R_xlen_t>(q_expected) + 1 ||
        TYPEOF(s_i) != INTSXP || TYPEOF(s_x) != REALSXP) {
        throw std::invalid_argument(std::string("Invalid dgCMatrix slot types or lengths in ") + fn_name);
    }
    const int *pp = INTEGER(s_p);
    if (pp[0] != 0) throw std::invalid_argument(std::string("Invalid dgCMatrix p[0] != 0 in ") + fn_name);
    for (int c = 0; c < q_expected; ++c) {
        if (pp[c] == NA_INTEGER || pp[c + 1] == NA_INTEGER || pp[c + 1] < pp[c] || pp[c] < 0) {
            throw std::invalid_argument(std::string("Invalid dgCMatrix column pointer in ") + fn_name);
        }
    }
    const int nnz = pp[q_expected];
    if (Rf_length(s_i) < nnz || Rf_length(s_x) < nnz) {
        throw std::invalid_argument(std::string("Truncated dgCMatrix @i or @x slot in ") + fn_name);
    }
    const int *ip = INTEGER(s_i);
    const double *xp = REAL(s_x);
    for (int c = 0; c < q_expected; ++c) {
        int prev_row = -1;
        for (int t = pp[c]; t < pp[c + 1]; ++t) {
            if (ip[t] == NA_INTEGER || ip[t] < 0 || ip[t] >= n_expected) {
                throw std::invalid_argument(std::string("dgCMatrix row index out of range in ") + fn_name);
            }
            if (ip[t] <= prev_row) {
                throw std::invalid_argument(std::string("dgCMatrix row indices must be strictly increasing within each column in ") + fn_name);
            }
            prev_row = ip[t];
            if (!std::isfinite(xp[t])) {
                throw std::invalid_argument(std::string("Z contains non-finite values in ") + fn_name);
            }
        }
    }
    p_out = pp;
    i_out = ip;
    x_out = xp;
}

AftSparseZ build_sparse_z_from_blocks(
    int nn, int nb, const SEXP *blocks, const int *q_blocks,
    const char *const *err_labels, const char *fn_name
) {
    int Q = 0;
    for (int b = 0; b < nb; ++b) Q += q_blocks[b];

    struct BlockRaw {
        int kind = 0, q = 0; // 0 = dense, 1 = dgC, 2 = INTSXP
        const int *p = nullptr, *i = nullptr, *g = nullptr;
        const double *x = nullptr;
    };
    BlockRaw raw[2];
    std::size_t total_nnz = 0;
    std::vector<int> col_counts(sz(Q), 0);

    int col_off = 0;
    for (int b = 0; b < nb; ++b) {
        SEXP s_b = blocks[b];
        const int qb = q_blocks[b];
        raw[b].q = qb;
        if (TYPEOF(s_b) == INTSXP) {
            if (Rf_length(s_b) != nn) throw std::invalid_argument(std::string("Invalid dimensions in ") + fn_name);
            const int *g = INTEGER(s_b);
            for (int r = 0; r < nn; ++r) {
                if (g[r] == NA_INTEGER || g[r] < 1 || g[r] > qb) throw std::invalid_argument(err_labels[b]);
                ++col_counts[sz(col_off + (g[r] - 1))];
            }
            raw[b].kind = 2;
            raw[b].g = g;
            total_nnz += sz(nn);
        } else if (is_dgcmatrix(s_b)) {
            validate_dgcmatrix(s_b, nn, qb, fn_name, raw[b].p, raw[b].i, raw[b].x);
            raw[b].kind = 1;
            for (int c = 0; c < qb; ++c) col_counts[sz(col_off + c)] = raw[b].p[c + 1] - raw[b].p[c];
            total_nnz += sz(raw[b].p[qb]);
        } else if (is_real_matrix(s_b)) {
            if (Rf_nrows(s_b) != nn || Rf_ncols(s_b) != qb) {
                throw std::invalid_argument(std::string("Invalid dimensions in ") + fn_name);
            }
            const double *zp = REAL(s_b);
            const std::size_t tot = fhl::checked_mul_size(sz(nn), sz(qb), fn_name);
            check_finite_vec(zp, tot, (nb == 1) ? "Z" : (b == 0 ? "Z1" : "Z2"), fn_name);
            for (int c = 0; c < qb; ++c) {
                const double *zcol = zp + sz(c) * sz(nn);
                int cnt = 0;
                for (int r = 0; r < nn; ++r) if (zcol[r] != 0.0) ++cnt;
                col_counts[sz(col_off + c)] = cnt;
                total_nnz += sz(cnt);
            }
            raw[b].kind = 0;
            raw[b].x = zp;
        } else {
            throw std::invalid_argument(std::string("Invalid Z input type in ") + fn_name);
        }
        col_off += qb;
    }

    if (total_nnz > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(std::string("Total sparse Z nonzeros overflow int in ") + fn_name);
    }

    AftSparseZ out;
    out.n = nn;
    out.q = Q;
    out.csc.resize(nn, Q);
    out.csc.reserve(Eigen::Map<const Eigen::VectorXi>(col_counts.data(), Q));

    col_off = 0;
    for (int b = 0; b < nb; ++b) {
        const auto &rb = raw[b];
        if (rb.kind == 1) {
            for (int c = 0; c < rb.q; ++c) {
                for (int t = rb.p[c]; t < rb.p[c + 1]; ++t) out.csc.insert(rb.i[t], col_off + c) = rb.x[t];
            }
        } else if (rb.kind == 2) {
            for (int r = 0; r < nn; ++r) out.csc.insert(r, col_off + (rb.g[r] - 1)) = 1.0;
        } else {
            for (int c = 0; c < rb.q; ++c) {
                const double *zcol = rb.x + sz(c) * sz(nn);
                for (int r = 0; r < nn; ++r) if (zcol[r] != 0.0) out.csc.insert(r, col_off + c) = zcol[r];
            }
        }
        col_off += rb.q;
    }
    out.csc.makeCompressed();
    out.csr = out.csc;
    out.csr.makeCompressed();
    return out;
}

// ============================================================================
// Deterministic fixed-row-block OpenMP helpers (0.0 ULP parity OMP=1,2,4)
// ============================================================================

void compute_mu_from_xz(
    int nn, int pp, const double *x, const double *beta,
    const AftSparseZ *Z, const double *v, const int *g, double *mu_out, int nth
) {
    (void)nth;
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        for (int r = r0; r < r1; ++r) {
            double mu = 0.0;
            for (int a = 0; a < pp; ++a) mu += x[sz(r) + sz(nn) * sz(a)] * beta[a];
            if (g && v) {
                mu += v[g[r]];
            } else if (Z && v) {
                const int *rp = Z->csr.outerIndexPtr(), *ci = Z->csr.innerIndexPtr();
                const double *rv = Z->csr.valuePtr();
                for (int t = rp[r]; t < rp[r + 1]; ++t) mu += rv[t] * v[ci[t]];
            }
            mu_out[r] = mu;
        }
    }
}

void add_sparse_zv(
    int nn, const double *base, const AftSparseZ &Z, const double *v, double *out, int nth
) {
    (void)nth;
    const int *rp = Z.csr.outerIndexPtr(), *ci = Z.csr.innerIndexPtr();
    const double *rv = Z.csr.valuePtr();
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        for (int r = r0; r < r1; ++r) {
            double acc = base ? base[r] : 0.0;
            for (int t = rp[r]; t < rp[r + 1]; ++t) acc += rv[t] * v[ci[t]];
            out[r] = acc;
        }
    }
}

struct ObsBlockBuf {
    std::vector<double> xx, rx, sw, rss, l1, tr_zz;

    void ensure(int n_blk, int pp) {
        const std::size_t nb = sz(std::max(1, n_blk)), p_sz = sz(pp);
        if (xx.size() < nb * p_sz * p_sz) xx.resize(nb * p_sz * p_sz);
        if (rx.size() < nb * p_sz) rx.resize(nb * p_sz);
        if (sw.size() < nb) sw.resize(nb);
        if (rss.size() < nb) rss.resize(nb);
        if (l1.size() < nb) l1.resize(nb);
        if (tr_zz.size() < nb) tr_zz.resize(nb);
    }
};

void reduce_obs_gram_sym(
    int n_blk, int pp, const double *block_xx, Eigen::MatrixXd &out,
    bool init_zero = true, double sign = 1.0
) {
    if (init_zero) out.setZero(pp, pp);
    const std::size_t p_sz = sz(pp), pp_sz = p_sz * p_sz;
    for (int blk = 0; blk < n_blk; ++blk) {
        const double *bxx = block_xx + sz(blk) * pp_sz;
        for (int c = 0; c < pp; ++c) {
            for (int a = 0; a <= c; ++a) out(a, c) += sign * bxx[sz(a) + p_sz * sz(c)];
        }
    }
    for (int c = 0; c < pp; ++c) {
        for (int a = 0; a < c; ++a) out(c, a) = out(a, c);
    }
}

void eval_obs_and_x_gram(
    int nn, int pp,
    const double *y, const double *x, const double *delta, const double *muij,
    double phi, bool need_w_adj,
    double *mij, double *V_mij, double *xi_mij, double *weight1,
    double *ystar, double *w1_vec, double *w_adj_yy, double *da_weight2, double *a_vec,
    Eigen::MatrixXd &xx_w, Eigen::VectorXd &rhs_or_gbeta,
    double &sum_w1_out, double &rss_y_out, ObsBlockBuf &buf, int nth
) {
    (void)nth;
    const double sqrt_phi = std::sqrt(phi), inv_sqrt_phi = 1.0 / sqrt_phi, inv_phi = 1.0 / phi;
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    buf.ensure(n_blk, pp);
    const std::size_t p_sz = sz(pp), pp_sz = p_sz * p_sz;

    int bad_mr = 0;
    FHL_OMP_FOR(num_threads(nth) schedule(static) reduction(+:bad_mr) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        double *bxx = buf.xx.data() + sz(blk) * pp_sz;
        double *brx = buf.rx.data() + sz(blk) * p_sz;
        std::fill_n(bxx, pp_sz, 0.0);
        std::fill_n(brx, p_sz, 0.0);
        double sw = 0.0, rss = 0.0;

        for (int r = r0; r < r1; ++r) {
            const double diff = y[r] - muij[r], mr = inv_sqrt_phi * diff;
            if (!std::isfinite(mr)) { ++bad_mr; continue; }
            double vr = 0.0, xir = 0.0, dxir = 0.0;
            mills_jet(mr, vr, xir, &dxir);
            const double ar = delta[r] * mr + (1.0 - delta[r]) * vr;
            const double w1r = delta[r] + (1.0 - delta[r]) * xir;
            const double resid_star = delta[r] * diff + (1.0 - delta[r]) * (sqrt_phi * vr);
            const double w1_scaled = w1r * inv_phi;

            if (mij) mij[r] = mr;
            if (V_mij) V_mij[r] = vr;
            if (xi_mij) xi_mij[r] = xir;
            if (weight1) weight1[r] = w1r;
            if (ystar) ystar[r] = resid_star;
            if (da_weight2) da_weight2[r] = dxir;
            if (a_vec) a_vec[r] = ar;
            w1_vec[r] = w1_scaled;

            const double rx_weight = need_w_adj ? (w1_scaled * muij[r] + resid_star * inv_phi) : (ar * inv_sqrt_phi);
            if (w_adj_yy && need_w_adj) w_adj_yy[r] = rx_weight;
            sw += w1r;
            rss += resid_star * resid_star;

            for (int c = 0; c < pp; ++c) {
                const double xc = x[sz(r) + sz(nn) * sz(c)];
                brx[c] += xc * rx_weight;
                const double wxc = w1_scaled * xc;
                for (int a = 0; a <= c; ++a) bxx[sz(a) + p_sz * sz(c)] += x[sz(r) + sz(nn) * sz(a)] * wxc;
            }
        }
        buf.sw[sz(blk)] = sw;
        buf.rss[sz(blk)] = rss;
    }

    if (bad_mr > 0) throw std::runtime_error("Non-finite standardized residual m_r in AFT observation pass");

    reduce_obs_gram_sym(n_blk, pp, buf.xx.data(), xx_w, true, 1.0);
    rhs_or_gbeta.setZero(pp);
    double sum_w1 = 0.0, rss_y = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        sum_w1 += buf.sw[sz(blk)];
        rss_y += buf.rss[sz(blk)];
        const double *brx = buf.rx.data() + sz(blk) * p_sz;
        for (int c = 0; c < pp; ++c) rhs_or_gbeta[c] += brx[c];
    }
    sum_w1_out = sum_w1;
    rss_y_out = rss_y;
}

void eval_l1_and_w_solve(
    int nn, const double *y, const double *delta, const double *mu_full,
    double phi_v, double *a_solve, double *w_solve, double *l1_out,
    ObsBlockBuf &buf, int nth
) {
    (void)nth;
    const double inv_sqrt_phi = 1.0 / std::sqrt(phi_v), inv_phi = 1.0 / phi_v;
    const double c_norm = -0.5 * std::log(kTwoPi * phi_v);
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    if (l1_out) buf.ensure(n_blk, 1);

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        double l1_b = 0.0;
        for (int r = r0; r < r1; ++r) {
            const double mr = (y[r] - mu_full[r]) * inv_sqrt_phi;
            if (a_solve || w_solve) {
                double vr = 0.0, xir = 0.0;
                mills_jet(mr, vr, xir, nullptr);
                if (a_solve) a_solve[r] = (delta[r] * mr + (1.0 - delta[r]) * vr) * inv_sqrt_phi;
                if (w_solve) w_solve[r] = (delta[r] + (1.0 - delta[r]) * xir) * inv_phi;
            }
            if (l1_out) l1_b += (delta[r] > 0.5) ? (c_norm - 0.5 * mr * mr) : log_surv_norm(mr);
        }
        if (l1_out) buf.l1[sz(blk)] = l1_b;
    }

    if (l1_out) {
        double l1 = 0.0;
        for (int blk = 0; blk < n_blk; ++blk) l1 += buf.l1[sz(blk)];
        *l1_out = l1;
    }
}

void build_reml_alpha_dw(
    int nn, const double *delta, const double *z_dva, const double *xip_or_da2,
    double inv_phi, double inv_sqrt_phi, double *dw_vec, int nth
) {
    (void)nth;
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        for (int r = r0; r < r1; ++r) {
            dw_vec[r] = -inv_phi * inv_sqrt_phi * (1.0 - delta[r]) * z_dva[r] * xip_or_da2[r];
        }
    }
}

void build_reml_phi_dw(
    int nn, const double *delta, const double *mij, const double *z_dva,
    const double *w_vec, const double *xip_or_da2,
    double inv_phi, double inv_sqrt_phi, double *dw_vec, int nth
) {
    (void)nth;
    const double inv_phi2 = inv_phi * inv_phi;
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        for (int r = r0; r < r1; ++r) {
            const double dp_m = -0.5 * mij[r] * inv_phi - inv_sqrt_phi * z_dva[r];
            dw_vec[r] = -w_vec[r] * inv_phi2 + inv_phi * (1.0 - delta[r]) * (dp_m * xip_or_da2[r]);
        }
    }
}

void sum_w1_rss_and_phi_rhs(
    int nn, const double *a_vec, const double *w_vec, const double *mij, const double *resid_star,
    double *dw_vec, double &sum_w1_out, double &rss_out, ObsBlockBuf &buf, int nth
) {
    (void)nth;
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    buf.ensure(n_blk, 1);
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        double sw_b = 0.0, rss_b = 0.0;
        for (int r = r0; r < r1; ++r) {
            dw_vec[r] = a_vec[r] + w_vec[r] * mij[r];
            sw_b += w_vec[r];
            rss_b += resid_star[r] * resid_star[r];
        }
        buf.sw[sz(blk)] = sw_b;
        buf.rss[sz(blk)] = rss_b;
    }
    double sum_w1 = 0.0, rss = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        sum_w1 += buf.sw[sz(blk)];
        rss += buf.rss[sz(blk)];
    }
    sum_w1_out = sum_w1;
    rss_out = rss;
}

inline double trace_sinv_ktk(
    const Eigen::MatrixXd &K_ZX, int row_start, int row_len,
    const Eigen::MatrixXd &S_inv, Eigen::MatrixXd &ktk_buf
) {
    ktk_buf.noalias() = K_ZX.middleRows(row_start, row_len).transpose() *
                        K_ZX.middleRows(row_start, row_len);
    const int pp = static_cast<int>(S_inv.rows());
    double tr = 0.0;
    for (int c = 0; c < pp; ++c) {
        for (int a = 0; a < pp; ++a) tr += S_inv(a, c) * ktk_buf(a, c);
    }
    return tr;
}

double schur_xtilde_weighted_trace(
    int nn, int pp, const double *xt, const double *hzz_quad,
    const double *dw, const Eigen::MatrixXd &S_inv, ObsBlockBuf &buf, int nth
) {
    (void)nth;
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    buf.ensure(n_blk, pp);
    const std::size_t p_sz = sz(pp), pp_sz = p_sz * p_sz;

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        double *bxx = buf.xx.data() + sz(blk) * pp_sz;
        std::fill_n(bxx, pp_sz, 0.0);
        double tr_zz_b = 0.0;
        for (int r = r0; r < r1; ++r) {
            const double dwr = dw[r];
            if (hzz_quad) tr_zz_b += dwr * hzz_quad[r];
            for (int c = 0; c < pp; ++c) {
                const double wxc = dwr * xt[sz(r) + sz(nn) * sz(c)];
                for (int a = 0; a <= c; ++a) bxx[sz(a) + p_sz * sz(c)] += xt[sz(r) + sz(nn) * sz(a)] * wxc;
            }
        }
        buf.tr_zz[sz(blk)] = tr_zz_b;
    }

    double tr = 0.0;
    if (hzz_quad) {
        for (int blk = 0; blk < n_blk; ++blk) tr += buf.tr_zz[sz(blk)];
    }
    Eigen::MatrixXd xt_w_xt(pp, pp);
    reduce_obs_gram_sym(n_blk, pp, buf.xx.data(), xt_w_xt, true, 1.0);
    for (int c = 0; c < pp; ++c) {
        for (int a = 0; a < pp; ++a) tr += S_inv(a, c) * xt_w_xt(a, c);
    }
    return tr;
}

void compute_xtilde_parallel(
    int nn, int pp, const double *x, const AftSparseZ &Z,
    const Eigen::MatrixXd &K_ZX, Eigen::MatrixXd &X_tilde, int nth
) {
    (void)nth;
    X_tilde.resize(nn, pp);
    const int *rp = Z.csr.outerIndexPtr(), *ci = Z.csr.innerIndexPtr();
    const double *rv = Z.csr.valuePtr();
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        for (int r = r0; r < r1; ++r) {
            for (int a = 0; a < pp; ++a) {
                double acc = 0.0;
                for (int t = rp[r]; t < rp[r + 1]; ++t) acc += rv[t] * K_ZX(ci[t], a);
                X_tilde(r, a) = x[sz(r) + sz(nn) * sz(a)] - acc;
            }
        }
    }
}

void compute_xtilde_t_c_parallel(
    int nn, int pp, const Eigen::MatrixXd &X_tilde, const double *c_vec,
    Eigen::VectorXd &out, ObsBlockBuf &buf, int nth
) {
    (void)nth;
    const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
    buf.ensure(n_blk, pp);
    const std::size_t p_sz = sz(pp);
    const double *xt = X_tilde.data();

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
    for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
        double *brx = buf.rx.data() + sz(blk) * p_sz;
        std::fill_n(brx, p_sz, 0.0);
        for (int r = r0; r < r1; ++r) {
            const double cr = c_vec[r];
            for (int a = 0; a < pp; ++a) brx[a] += xt[sz(r) + sz(nn) * sz(a)] * cr;
        }
    }

    out.setZero(pp);
    for (int blk = 0; blk < n_blk; ++blk) {
        const double *brx = buf.rx.data() + sz(blk) * p_sz;
        for (int a = 0; a < pp; ++a) out[a] += brx[a];
    }
}

// ============================================================================
// Path A: 1-RE Intercept-Only O(n + q) Fast Path (INTSXP)
// ============================================================================

struct ClusterIndex1RE {
    int n = 0, q = 0;
    std::vector<int> g, row_ptr, rows;

    void init(int nn, int qq, const int *g1) {
        n = nn;
        q = qq;
        g.resize(sz(nn));
        std::vector<int> counts(sz(qq), 0);
        for (int r = 0; r < nn; ++r) {
            if (g1[r] == NA_INTEGER || g1[r] < 1 || g1[r] > qq) {
                throw std::invalid_argument("Invalid cluster index in fhl_fit_aft_1re");
            }
            const int gi = g1[r] - 1;
            g[sz(r)] = gi;
            ++counts[sz(gi)];
        }
        row_ptr.resize(sz(qq) + 1);
        row_ptr[0] = 0;
        for (int j = 0; j < qq; ++j) row_ptr[sz(j) + 1] = row_ptr[sz(j)] + counts[sz(j)];
        rows.resize(sz(nn));
        std::vector<int> write_pos = row_ptr;
        for (int r = 0; r < nn; ++r) rows[sz(write_pos[sz(g[sz(r)])]++)] = r;
    }
};

struct Cluster1REBackend {
    int nn = 0, pp = 0, qq = 0;
    const ClusterIndex1RE &ci;
    std::vector<double> zz_w, inv_D, hinv_ZZ_diag, rhs_Z, c_grp, c_vec, chunk_S, chunk_rS, chunk_ld;
    Eigen::MatrixXd xz_w, K_xz, hinv_XZ, schur_S;
    Eigen::VectorXd rhs_schur;

    Cluster1REBackend(int n_in, int p_in, int q_in, const ClusterIndex1RE &ci_in)
        : nn(n_in), pp(p_in), qq(q_in), ci(ci_in),
          zz_w(q_in), inv_D(q_in), hinv_ZZ_diag(q_in), rhs_Z(q_in), c_grp(q_in), c_vec(n_in),
          chunk_S(sz((q_in + kClusterChunkSize - 1) / kClusterChunkSize) * sz(p_in) * sz(p_in)),
          chunk_rS(sz((q_in + kClusterChunkSize - 1) / kClusterChunkSize) * sz(p_in)),
          chunk_ld(sz((q_in + kClusterChunkSize - 1) / kClusterChunkSize)),
          xz_w(p_in, q_in), K_xz(p_in, q_in), hinv_XZ(p_in, q_in), schur_S(p_in, p_in), rhs_schur(p_in) {}

    int n() const noexcept { return nn; }
    int p() const noexcept { return pp; }
    int nrand() const noexcept { return 1; }
    int q_total() const noexcept { return qq; }
    int q_start(int) const noexcept { return 0; }
    int q_len(int) const noexcept { return qq; }
    const char *fn_label() const noexcept { return "mlmfit1"; }

    void compute_mu_full(const double *x, const double *beta, const double *v, double *mu_out, int nth) const {
        compute_mu_from_xz(nn, pp, x, beta, nullptr, v, ci.g.data(), mu_out, nth);
    }

    void add_cluster_vec(const double *base, const double *v, double *out, int nth) const {
        (void)nth;
        const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
        for (int blk = 0; blk < n_blk; ++blk) {
            const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
            for (int r = r0; r < r1; ++r) out[r] = (base ? base[r] : 0.0) + v[ci.g[sz(r)]];
        }
    }
    void add_zv(const double *mu_base, const double *v, double *mu_out, int nth) const { add_cluster_vec(mu_base, v, mu_out, nth); }
    void z_dva(const double *dva, double *z_dva_out, int nth) const { add_cluster_vec(nullptr, dva, z_dva_out, nth); }

    void zt_mul(const double *vec_n, double *out_q, int nth) const {
        (void)nth;
        const int n_chunks = (qq + kClusterChunkSize - 1) / kClusterChunkSize;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_chunks >= 2 && nn >= 256))
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int j0 = ch * kClusterChunkSize, j1 = std::min(j0 + kClusterChunkSize, qq);
            for (int j = j0; j < j1; ++j) {
                double s = 0.0;
                for (int t = ci.row_ptr[sz(j)]; t < ci.row_ptr[sz(j) + 1]; ++t) s += vec_n[ci.rows[sz(t)]];
                out_q[j] = s;
            }
        }
    }

    bool eval_hzz_only(
        const double *w1_scaled, const double *rhs_z, const double *alpha,
        double *sol, double *half_logdet_M, int nth
    ) {
        (void)nth;
        const double a0 = alpha[0], inv_alpha = 1.0 / a0;
        const int n_chunks = (qq + kClusterChunkSize - 1) / kClusterChunkSize;
        int bad = 0;

        FHL_OMP_FOR(num_threads(nth) schedule(static) reduction(+:bad) if (nth > 1 && n_chunks >= 2 && nn >= 256))
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int j0 = ch * kClusterChunkSize, j1 = std::min(j0 + kClusterChunkSize, qq);
            double hld = 0.0;
            for (int j = j0; j < j1; ++j) {
                double zw = 0.0;
                for (int t = ci.row_ptr[sz(j)]; t < ci.row_ptr[sz(j) + 1]; ++t) zw += w1_scaled[ci.rows[sz(t)]];
                const double dj = zw + inv_alpha;
                if (!std::isfinite(dj) || dj <= 0.0) { ++bad; continue; }
                if (sol && rhs_z) sol[j] = rhs_z[j] / dj;
                if (half_logdet_M) hld += 0.5 * std::log(dj * a0);
            }
            chunk_ld[sz(ch)] = hld;
        }
        if (bad > 0) return false;
        if (half_logdet_M) {
            double ld = 0.0;
            for (int ch = 0; ch < n_chunks; ++ch) ld += chunk_ld[sz(ch)];
            *half_logdet_M = ld;
        }
        return true;
    }

    bool factor_and_schur(
        const double *x, const double *w1_scaled, const double *rhs_obs, const double *alpha,
        const Eigen::MatrixXd &xx_w, const Eigen::VectorXd *rhs_X,
        Eigen::MatrixXd &S_inv, double *beta_next, double *v_next,
        double *tr_hinv_zz, bool need_post, bool throw_on_err, int nth
    ) {
        (void)nth;
        const double inv_alpha = 1.0 / alpha[0];
        const int n_chunks = (qq + kClusterChunkSize - 1) / kClusterChunkSize;
        const std::size_t p_sz = sz(pp), pp_sz = p_sz * p_sz;

        int bad_diag = 0, bad_j = 0;
        double bad_val = 0.0;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_chunks >= 2 && nn >= 256))
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int j0 = ch * kClusterChunkSize, j1 = std::min(j0 + kClusterChunkSize, qq);
            double *cS = chunk_S.data() + sz(ch) * pp_sz;
            double *crS = chunk_rS.data() + sz(ch) * p_sz;
            std::fill_n(cS, pp_sz, 0.0);
            if (rhs_obs) std::fill_n(crS, p_sz, 0.0);

            for (int j = j0; j < j1; ++j) {
                double zw = 0.0, rz = 0.0;
                for (int a = 0; a < pp; ++a) xz_w(a, j) = 0.0;
                for (int t = ci.row_ptr[sz(j)]; t < ci.row_ptr[sz(j) + 1]; ++t) {
                    const int r = ci.rows[sz(t)];
                    const double w1r = w1_scaled[r];
                    zw += w1r;
                    if (rhs_obs) rz += rhs_obs[r];
                    for (int a = 0; a < pp; ++a) xz_w(a, j) += w1r * x[sz(r) + sz(nn) * sz(a)];
                }
                zz_w[sz(j)] = zw;
                if (rhs_obs) rhs_Z[sz(j)] = rz;
                const double dj = zw + inv_alpha;
                if (!std::isfinite(dj) || dj <= 0.0) {
                    #ifdef _OPENMP
                    #pragma omp critical
                    #endif
                    { if (!bad_diag) { bad_diag = 1; bad_j = j + 1; bad_val = dj; } }
                    inv_D[sz(j)] = 0.0;
                    continue;
                }
                const double d_inv = 1.0 / dj;
                inv_D[sz(j)] = d_inv;
                for (int a = 0; a < pp; ++a) {
                    const double ka = xz_w(a, j) * d_inv;
                    K_xz(a, j) = ka;
                    if (rhs_obs) crS[a] += ka * rz;
                }
                for (int c = 0; c < pp; ++c) {
                    const double kc = K_xz(c, j);
                    for (int a = 0; a <= c; ++a) cS[sz(a) + p_sz * sz(c)] += xz_w(a, j) * kc;
                }
            }
        }
        if (bad_diag) {
            if (throw_on_err) {
                char msg[256];
                std::snprintf(msg, sizeof(msg), "mlmfit1: diagonal entry D[%d] non-positive or non-finite (%g)", bad_j, bad_val);
                throw std::runtime_error(msg);
            }
            return false;
        }

        schur_S = xx_w;
        if (rhs_X) rhs_schur = *rhs_X;
        if (rhs_obs && rhs_X) {
            for (int ch = 0; ch < n_chunks; ++ch) {
                const double *crS = chunk_rS.data() + sz(ch) * p_sz;
                for (int c = 0; c < pp; ++c) rhs_schur[c] -= crS[c];
            }
        }
        reduce_obs_gram_sym(n_chunks, pp, chunk_S.data(), schur_S, false, -1.0);

        if (!invert_spd_small(schur_S, S_inv)) {
            if (throw_on_err) throw std::runtime_error("Singular Schur complement in mlmfit1 (not positive definite)");
            return false;
        }
        if (rhs_obs && beta_next && v_next) {
            Eigen::VectorXd bn = S_inv * rhs_schur;
            std::copy_n(bn.data(), pp, beta_next);
            for (int j = 0; j < qq; ++j) {
                double bt_beta = 0.0;
                for (int a = 0; a < pp; ++a) bt_beta += xz_w(a, j) * beta_next[a];
                v_next[j] = inv_D[sz(j)] * (rhs_Z[sz(j)] - bt_beta);
            }
        }
        if (need_post) {
            hinv_XZ.noalias() = -S_inv * K_xz;
            double sum_zz_diag = 0.0;
            for (int j = 0; j < qq; ++j) {
                double quad = 0.0;
                for (int a = 0; a < pp; ++a) quad += hinv_XZ(a, j) * K_xz(a, j);
                hinv_ZZ_diag[sz(j)] = inv_D[sz(j)] - quad;
                sum_zz_diag += hinv_ZZ_diag[sz(j)];
            }
            tr_hinv_zz[0] = sum_zz_diag;
        }
        return true;
    }

    void compute_grad_pv(
        const double *x, double phi_v, const double *delta, const double *xip_vec,
        const Eigen::VectorXd &g_beta, Eigen::VectorXd &grad_pv, ObsBlockBuf &buf, int nth
    ) {
        (void)nth;
        const double inv_phi = 1.0 / phi_v, inv_sqrt_phi = 1.0 / std::sqrt(phi_v);
        const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
        const std::size_t p_sz = sz(pp);
        buf.ensure(n_blk, pp);

        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
        for (int blk = 0; blk < n_blk; ++blk) {
            const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
            double *brx = buf.rx.data() + sz(blk) * p_sz;
            std::fill_n(brx, p_sz, 0.0);
            for (int r = r0; r < r1; ++r) {
                const double cr = -(inv_phi * inv_D[sz(ci.g[sz(r)])]) * ((1.0 - delta[r]) * inv_sqrt_phi) * xip_vec[r];
                c_vec[sz(r)] = cr;
                for (int a = 0; a < pp; ++a) brx[a] += x[sz(r) + sz(nn) * sz(a)] * cr;
            }
        }
        grad_pv.setZero(pp);
        for (int blk = 0; blk < n_blk; ++blk) {
            const double *brx = buf.rx.data() + sz(blk) * p_sz;
            for (int a = 0; a < pp; ++a) grad_pv[a] += brx[a];
        }
        zt_mul(c_vec.data(), c_grp.data(), nth);
        for (int j = 0; j < qq; ++j) {
            const double cg = c_grp[sz(j)];
            for (int a = 0; a < pp; ++a) grad_pv[a] -= K_xz(a, j) * cg;
        }
        for (int a = 0; a < pp; ++a) grad_pv[a] = g_beta[a] - 0.5 * grad_pv[a];
    }

    bool solve_z_cached(const double *rhs_z, double *sol, int) const {
        for (int j = 0; j < qq; ++j) sol[j] = inv_D[sz(j)] * rhs_z[j];
        return true;
    }

    double weighted_trace(
        const double *x, const double *dw, const Eigen::MatrixXd &S_inv, ObsBlockBuf &buf, int nth
    ) {
        (void)nth;
        const int n_chunks = (qq + kClusterChunkSize - 1) / kClusterChunkSize;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_chunks >= 2 && nn >= 256))
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int j0 = ch * kClusterChunkSize, j1 = std::min(j0 + kClusterChunkSize, qq);
            for (int j = j0; j < j1; ++j) {
                double zw = 0.0;
                for (int a = 0; a < pp; ++a) xz_w(a, j) = 0.0;
                for (int t = ci.row_ptr[sz(j)]; t < ci.row_ptr[sz(j) + 1]; ++t) {
                    const int r = ci.rows[sz(t)];
                    const double wr = dw[r];
                    zw += wr;
                    for (int a = 0; a < pp; ++a) xz_w(a, j) += wr * x[sz(r) + sz(nn) * sz(a)];
                }
                zz_w[sz(j)] = zw;
            }
        }

        double tr = schur_xtilde_weighted_trace(nn, pp, x, nullptr, dw, S_inv, buf, nth);
        for (int j = 0; j < qq; ++j) {
            for (int a = 0; a < pp; ++a) tr += 2.0 * hinv_XZ(a, j) * xz_w(a, j);
            tr += hinv_ZZ_diag[sz(j)] * zz_w[sz(j)];
        }
        return tr;
    }
};

// ============================================================================
// Path B: 1-RE Random Slopes Block-Diagonal b_k x b_k Schur (Union-Find + OpenMP)
// ============================================================================

struct BlockPartition1RE {
    int n = 0, q = 0, M = 0;
    std::vector<int> blk_col_ptr, blk_cols, col_to_blk, col_local_idx, blk_of_row, blk_row_ptr, blk_rows;

    void build(const AftSparseZ &Z) {
        n = Z.n;
        q = Z.q;
        std::vector<int> parent(sz(q));
        for (int c = 0; c < q; ++c) parent[sz(c)] = c;
        auto find_root = [&](int x) {
            while (parent[sz(x)] != x) {
                parent[sz(x)] = parent[sz(parent[sz(x)])];
                x = parent[sz(x)];
            }
            return x;
        };
        const int *rp = Z.csr.outerIndexPtr(), *ci = Z.csr.innerIndexPtr();
        for (int r = 0; r < n; ++r) {
            const int s = rp[r], e = rp[r + 1];
            if (e - s >= 2) {
                const int c0 = ci[s];
                for (int t = s + 1; t < e; ++t) {
                    const int ra = find_root(c0), rb = find_root(ci[t]);
                    if (ra != rb) parent[sz(std::max(ra, rb))] = std::min(ra, rb);
                }
            }
        }

        std::vector<int> root_to_blk(sz(q), -1);
        M = 0;
        col_to_blk.resize(sz(q));
        for (int c = 0; c < q; ++c) {
            const int rt = find_root(c);
            if (root_to_blk[sz(rt)] < 0) root_to_blk[sz(rt)] = M++;
            col_to_blk[sz(c)] = root_to_blk[sz(rt)];
        }

        std::vector<int> col_cnt(sz(M), 0), row_cnt(sz(M), 0);
        for (int c = 0; c < q; ++c) ++col_cnt[sz(col_to_blk[sz(c)])];
        blk_col_ptr.resize(sz(M) + 1);
        blk_col_ptr[0] = 0;
        for (int k = 0; k < M; ++k) blk_col_ptr[sz(k) + 1] = blk_col_ptr[sz(k)] + col_cnt[sz(k)];

        blk_cols.resize(sz(q));
        col_local_idx.resize(sz(q));
        std::vector<int> cwrite = blk_col_ptr;
        for (int c = 0; c < q; ++c) {
            const int k = col_to_blk[sz(c)], pos = cwrite[sz(k)]++;
            blk_cols[sz(pos)] = c;
            col_local_idx[sz(c)] = pos - blk_col_ptr[sz(k)];
        }

        blk_of_row.assign(sz(n), -1);
        int active_rows = 0;
        for (int r = 0; r < n; ++r) {
            if (rp[r + 1] > rp[r]) {
                const int k = col_to_blk[sz(ci[rp[r]])];
                blk_of_row[sz(r)] = k;
                ++row_cnt[sz(k)];
                ++active_rows;
            }
        }
        blk_row_ptr.resize(sz(M) + 1);
        blk_row_ptr[0] = 0;
        for (int k = 0; k < M; ++k) blk_row_ptr[sz(k) + 1] = blk_row_ptr[sz(k)] + row_cnt[sz(k)];
        blk_rows.resize(sz(active_rows));
        std::vector<int> rwrite = blk_row_ptr;
        for (int r = 0; r < n; ++r) {
            const int k = blk_of_row[sz(r)];
            if (k >= 0) blk_rows[sz(rwrite[sz(k)]++)] = r;
        }
    }
};

struct BlockSchurWorkspace {
    std::vector<double> chunk_S, chunk_rS, chunk_sum_hzz_diag, chunk_half_logdet;

    void ensure(int M, int pp) {
        const std::size_t nc = sz(std::max(1, (M + kClusterChunkSize - 1) / kClusterChunkSize));
        const std::size_t p_sz = sz(pp);
        if (chunk_S.size() < nc * p_sz * p_sz) chunk_S.resize(nc * p_sz * p_sz);
        if (chunk_rS.size() < nc * p_sz) chunk_rS.resize(nc * p_sz);
        if (chunk_sum_hzz_diag.size() < nc) chunk_sum_hzz_diag.resize(nc);
        if (chunk_half_logdet.size() < nc) chunk_half_logdet.resize(nc);
    }
};

// Unified block solver: when S_inv != nullptr computes full Schur + K_ZX + hzz_quad;
// when S_inv == nullptr solves H_ZZ * x_z = rhs_z and/or half_logdet_M only.
bool solve_1re_blocks(
    int nn, int pp, int qq,
    const double *x, const AftSparseZ &Z, const BlockPartition1RE &bp,
    const double *w1_scaled, const double *rhs_obs_or_z, double alpha,
    const Eigen::MatrixXd *xx_w, const Eigen::VectorXd *rhs_X,
    Eigen::MatrixXd *K_ZX, Eigen::VectorXd *u_z,
    Eigen::MatrixXd *S_inv, Eigen::VectorXd *rhs_schur_out,
    double *hzz_quad, double *sum_hzz_inv_diag_out,
    double *x_z_only_out, double *half_logdet_M_out,
    BlockSchurWorkspace &ws, int nth
) {
    (void)nth;
    const bool do_schur = (S_inv != nullptr);
    const int M = bp.M;
    ws.ensure(M, do_schur ? pp : 1);
    if (K_ZX) K_ZX->resize(qq, pp);
    if (u_z) u_z->resize(qq);
    if (hzz_quad) std::fill_n(hzz_quad, nn, 0.0);

    const double inv_alpha = 1.0 / alpha, sqrt_alpha = std::sqrt(alpha);
    const int *rp = Z.csr.outerIndexPtr(), *ci = Z.csr.innerIndexPtr();
    const double *rv = Z.csr.valuePtr();
    const int n_chunks = (M + kClusterChunkSize - 1) / kClusterChunkSize;
    const std::size_t p_sz = sz(do_schur ? pp : 1), pp_sz = p_sz * p_sz;

    int bad = 0;
    FHL_OMP_FOR(num_threads(nth) schedule(static) reduction(+:bad) if (nth > 1 && n_chunks >= 2 && M >= 32))
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int k0 = ch * kClusterChunkSize, k1 = std::min(k0 + kClusterChunkSize, M);
        double *cS = do_schur ? (ws.chunk_S.data() + sz(ch) * pp_sz) : nullptr;
        double *crS = do_schur ? (ws.chunk_rS.data() + sz(ch) * p_sz) : nullptr;
        if (do_schur) {
            std::fill_n(cS, pp_sz, 0.0);
            std::fill_n(crS, p_sz, 0.0);
        }
        double c_tr = 0.0, c_ld = 0.0;
        std::vector<double> hxz_loc;
        Eigen::MatrixXd D_k, D_inv, K_k, H_zx_k;
        Eigen::VectorXd u_k, rhs_k;

        for (int k = k0; k < k1; ++k) {
            const int cb = bp.blk_col_ptr[sz(k)], ce = bp.blk_col_ptr[sz(k) + 1], b = ce - cb;
            const int rb = bp.blk_row_ptr[sz(k)], re = bp.blk_row_ptr[sz(k) + 1];

            if (b == 1) {
                const int col = bp.blk_cols[sz(cb)];
                double d_val = inv_alpha, rz = 0.0;
                if (do_schur) hxz_loc.assign(p_sz, 0.0);
                for (int t_r = rb; t_r < re; ++t_r) {
                    const int r = bp.blk_rows[sz(t_r)];
                    double zrc = 0.0;
                    for (int t = rp[r]; t < rp[r + 1]; ++t) zrc += rv[t];
                    const double wz = w1_scaled[r] * zrc;
                    d_val += wz * zrc;
                    if (do_schur) {
                        if (rhs_obs_or_z) rz += zrc * rhs_obs_or_z[r];
                        for (int a = 0; a < pp; ++a) hxz_loc[sz(a)] += wz * x[sz(r) + sz(nn) * sz(a)];
                    }
                }
                if (!std::isfinite(d_val) || d_val <= 0.0) { ++bad; continue; }
                const double inv_d = 1.0 / d_val;
                if (half_logdet_M_out) c_ld += 0.5 * std::log(d_val * alpha);
                if (!do_schur) {
                    if (x_z_only_out && rhs_obs_or_z) x_z_only_out[col] = rhs_obs_or_z[col] * inv_d;
                    continue;
                }
                c_tr += inv_d;
                if (u_z) (*u_z)[col] = inv_d * rz;
                for (int a = 0; a < pp; ++a) {
                    const double ka = hxz_loc[sz(a)] * inv_d;
                    (*K_ZX)(col, a) = ka;
                    crS[a] += ka * rz;
                }
                for (int c = 0; c < pp; ++c) {
                    const double kc = (*K_ZX)(col, c);
                    for (int a = 0; a <= c; ++a) cS[sz(a) + p_sz * sz(c)] += hxz_loc[sz(a)] * kc;
                }
                if (hzz_quad) {
                    for (int t_r = rb; t_r < re; ++t_r) {
                        const int r = bp.blk_rows[sz(t_r)];
                        double zrc = 0.0;
                        for (int t = rp[r]; t < rp[r + 1]; ++t) zrc += rv[t];
                        hzz_quad[r] = zrc * zrc * inv_d;
                    }
                }
            } else {
                D_k.setZero(b, b);
                for (int i = 0; i < b; ++i) D_k(i, i) = inv_alpha;
                if (do_schur) {
                    H_zx_k.setZero(b, pp);
                    rhs_k.setZero(b);
                }
                for (int t_r = rb; t_r < re; ++t_r) {
                    const int r = bp.blk_rows[sz(t_r)];
                    const double w1r = w1_scaled[r], ro = (do_schur && rhs_obs_or_z) ? rhs_obs_or_z[r] : 0.0;
                    for (int t1 = rp[r]; t1 < rp[r + 1]; ++t1) {
                        const int l1 = bp.col_local_idx[sz(ci[t1])];
                        const double v1 = rv[t1], wv1 = w1r * v1;
                        if (do_schur) {
                            if (rhs_obs_or_z) rhs_k[l1] += v1 * ro;
                            for (int a = 0; a < pp; ++a) H_zx_k(l1, a) += wv1 * x[sz(r) + sz(nn) * sz(a)];
                        }
                        for (int t2 = rp[r]; t2 <= t1; ++t2) {
                            const int l2 = bp.col_local_idx[sz(ci[t2])];
                            D_k(std::max(l1, l2), std::min(l1, l2)) += wv1 * rv[t2];
                        }
                    }
                }
                for (int c = 0; c < b; ++c) {
                    for (int r_i = 0; r_i < c; ++r_i) D_k(r_i, c) = D_k(c, r_i);
                }
                Eigen::LLT<Eigen::MatrixXd> llt_k(D_k);
                if (llt_k.info() != Eigen::Success) { ++bad; continue; }
                const auto &L_k = llt_k.matrixL();
                bool spd_ok = true;
                for (int i = 0; i < b; ++i) {
                    if (!std::isfinite(L_k(i, i)) || L_k(i, i) <= 0.0) { spd_ok = false; break; }
                    if (half_logdet_M_out) c_ld += std::log(L_k(i, i) * sqrt_alpha);
                }
                if (!spd_ok) { ++bad; continue; }

                if (!do_schur) {
                    if (x_z_only_out && rhs_obs_or_z) {
                        rhs_k.resize(b);
                        for (int i = 0; i < b; ++i) rhs_k[i] = rhs_obs_or_z[bp.blk_cols[sz(cb + i)]];
                        u_k = llt_k.solve(rhs_k);
                        if (!u_k.allFinite()) { ++bad; continue; }
                        for (int i = 0; i < b; ++i) x_z_only_out[bp.blk_cols[sz(cb + i)]] = u_k[i];
                    }
                    continue;
                }

                K_k = llt_k.solve(H_zx_k);
                if (!K_k.allFinite()) { ++bad; continue; }
                for (int i = 0; i < b; ++i) {
                    const int col = bp.blk_cols[sz(cb + i)];
                    for (int a = 0; a < pp; ++a) (*K_ZX)(col, a) = K_k(i, a);
                }
                if (u_z && rhs_obs_or_z) {
                    u_k = llt_k.solve(rhs_k);
                    if (!u_k.allFinite()) { ++bad; continue; }
                    for (int i = 0; i < b; ++i) (*u_z)[bp.blk_cols[sz(cb + i)]] = u_k[i];
                    for (int a = 0; a < pp; ++a) {
                        double acc = 0.0;
                        for (int i = 0; i < b; ++i) acc += K_k(i, a) * rhs_k[i];
                        crS[a] += acc;
                    }
                }
                for (int c = 0; c < pp; ++c) {
                    for (int a = 0; a <= c; ++a) {
                        double acc = 0.0;
                        for (int i = 0; i < b; ++i) acc += H_zx_k(i, a) * K_k(i, c);
                        cS[sz(a) + p_sz * sz(c)] += acc;
                    }
                }
                if (hzz_quad || sum_hzz_inv_diag_out) {
                    D_inv = llt_k.solve(Eigen::MatrixXd::Identity(b, b));
                    if (!D_inv.allFinite()) { ++bad; continue; }
                    for (int i = 0; i < b; ++i) c_tr += D_inv(i, i);
                    if (hzz_quad) {
                        for (int t_r = rb; t_r < re; ++t_r) {
                            const int r = bp.blk_rows[sz(t_r)];
                            double qval = 0.0;
                            for (int t1 = rp[r]; t1 < rp[r + 1]; ++t1) {
                                const int l1 = bp.col_local_idx[sz(ci[t1])];
                                const double v1 = rv[t1];
                                qval += v1 * v1 * D_inv(l1, l1);
                                for (int t2 = rp[r]; t2 < t1; ++t2) {
                                    qval += 2.0 * v1 * rv[t2] * D_inv(l1, bp.col_local_idx[sz(ci[t2])]);
                                }
                            }
                            hzz_quad[r] = qval;
                        }
                    }
                }
            }
        }
        ws.chunk_sum_hzz_diag[sz(ch)] = c_tr;
        ws.chunk_half_logdet[sz(ch)] = c_ld;
    }

    if (bad > 0) return false;
    if (half_logdet_M_out) {
        double ld = 0.0;
        for (int ch = 0; ch < n_chunks; ++ch) ld += ws.chunk_half_logdet[sz(ch)];
        *half_logdet_M_out = ld;
    }
    if (!do_schur) return true;

    Eigen::MatrixXd S = *xx_w;
    if (rhs_schur_out && rhs_X) *rhs_schur_out = *rhs_X;
    double sum_tr = 0.0;
    for (int ch = 0; ch < n_chunks; ++ch) {
        sum_tr += ws.chunk_sum_hzz_diag[sz(ch)];
        if (rhs_schur_out && rhs_X) {
            const double *crS = ws.chunk_rS.data() + sz(ch) * p_sz;
            for (int c = 0; c < pp; ++c) (*rhs_schur_out)[c] -= crS[c];
        }
    }
    reduce_obs_gram_sym(n_chunks, pp, ws.chunk_S.data(), S, false, -1.0);
    if (sum_hzz_inv_diag_out) *sum_hzz_inv_diag_out = sum_tr;
    return invert_spd_small(S, *S_inv);
}

struct SparseZMixin {
    int nn = 0, pp = 0, Q = 0;
    const AftSparseZ &Z;
    Eigen::MatrixXd K_ZX, X_tilde, ktk_buf;
    std::vector<double> hzz_quad, c_vec;
    Eigen::VectorXd xt_c;

    SparseZMixin(int n_in, int p_in, int q_tot, const AftSparseZ &z_in)
        : nn(n_in), pp(p_in), Q(q_tot), Z(z_in),
          K_ZX(q_tot, p_in), X_tilde(n_in, p_in), ktk_buf(p_in, p_in),
          hzz_quad(n_in), c_vec(n_in), xt_c(p_in) {}

    int n() const noexcept { return nn; }
    int p() const noexcept { return pp; }
    int q_total() const noexcept { return Q; }

    void compute_mu_full(const double *x, const double *beta, const double *v, double *mu_out, int nth) const {
        compute_mu_from_xz(nn, pp, x, beta, &Z, v, nullptr, mu_out, nth);
    }
    void add_zv(const double *mu_base, const double *v, double *mu_out, int nth) const {
        add_sparse_zv(nn, mu_base, Z, v, mu_out, nth);
    }
    void z_dva(const double *dva, double *z_dva_out, int nth) const {
        add_sparse_zv(nn, nullptr, Z, dva, z_dva_out, nth);
    }
    void zt_mul(const double *vec_n, double *out_q, int) const {
        Eigen::Map<Eigen::VectorXd>(out_q, Q).noalias() =
            Z.csc.transpose() * Eigen::Map<const Eigen::VectorXd>(vec_n, nn);
    }

    void compute_grad_pv(
        const double *, double phi_v, const double *delta, const double *xip_vec,
        const Eigen::VectorXd &g_beta, Eigen::VectorXd &grad_pv, ObsBlockBuf &buf, int nth
    ) {
        (void)nth;
        const double inv_phi = 1.0 / phi_v, inv_sqrt_phi = 1.0 / std::sqrt(phi_v);
        const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
        for (int blk = 0; blk < n_blk; ++blk) {
            const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
            for (int r = r0; r < r1; ++r) {
                c_vec[sz(r)] = -(inv_phi * hzz_quad[sz(r)]) * ((1.0 - delta[r]) * inv_sqrt_phi) * xip_vec[r];
            }
        }
        compute_xtilde_t_c_parallel(nn, pp, X_tilde, c_vec.data(), xt_c, buf, nth);
        for (int a = 0; a < pp; ++a) grad_pv[a] = g_beta[a] - 0.5 * xt_c[a];
    }

    double weighted_trace(const double *, const double *dw, const Eigen::MatrixXd &S_inv, ObsBlockBuf &buf, int nth) {
        return schur_xtilde_weighted_trace(nn, pp, X_tilde.data(), hzz_quad.data(), dw, S_inv, buf, nth);
    }
};

struct Block1REBackend : SparseZMixin {
    const BlockPartition1RE &bp;
    Eigen::VectorXd u_z, rhs_schur;
    BlockSchurWorkspace bws;
    const double *cur_w1 = nullptr;
    double cur_alpha = 0.05;

    Block1REBackend(int n_in, int p_in, int q_in, const AftSparseZ &z_in, const BlockPartition1RE &bp_in)
        : SparseZMixin(n_in, p_in, q_in, z_in), bp(bp_in), u_z(q_in), rhs_schur(p_in) {}

    int nrand() const noexcept { return 1; }
    int q_start(int) const noexcept { return 0; }
    int q_len(int) const noexcept { return Q; }
    const char *fn_label() const noexcept { return "mlmfit1"; }

    bool eval_hzz_only(const double *w1_scaled, const double *rhs_z, const double *alpha,
                       double *sol, double *half_logdet_M, int nth) {
        return solve_1re_blocks(nn, pp, Q, nullptr, Z, bp, w1_scaled, rhs_z, alpha[0],
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, sol, half_logdet_M, bws, nth);
    }

    bool factor_and_schur(
        const double *x, const double *w1_scaled, const double *rhs_obs, const double *alpha,
        const Eigen::MatrixXd &xx_w, const Eigen::VectorXd *rhs_X,
        Eigen::MatrixXd &S_inv, double *beta_next, double *v_next,
        double *tr_hinv_zz, bool need_post, bool throw_on_err, int nth
    ) {
        cur_w1 = w1_scaled;
        cur_alpha = alpha[0];
        double sum_hzz_diag = 0.0;
        const bool ok = solve_1re_blocks(
            nn, pp, Q, x, Z, bp, w1_scaled, rhs_obs, alpha[0], &xx_w, rhs_X, &K_ZX,
            rhs_obs ? &u_z : nullptr, &S_inv, rhs_obs ? &rhs_schur : nullptr,
            need_post ? hzz_quad.data() : nullptr, need_post ? &sum_hzz_diag : nullptr,
            nullptr, nullptr, bws, nth
        );
        if (!ok) {
            if (throw_on_err) throw std::runtime_error("Singular matrix in mlmfit1 (not positive definite)");
            return false;
        }
        if (rhs_obs && beta_next && v_next) {
            Eigen::VectorXd bn = S_inv * rhs_schur;
            std::copy_n(bn.data(), pp, beta_next);
            Eigen::VectorXd vn = u_z - K_ZX * bn;
            std::copy_n(vn.data(), Q, v_next);
        }
        if (need_post) {
            compute_xtilde_parallel(nn, pp, x, Z, K_ZX, X_tilde, nth);
            tr_hinv_zz[0] = sum_hzz_diag + trace_sinv_ktk(K_ZX, 0, Q, S_inv, ktk_buf);
        }
        return true;
    }

    bool solve_z_cached(const double *rhs_z, double *sol, int nth) {
        return eval_hzz_only(cur_w1, rhs_z, &cur_alpha, sol, nullptr, nth);
    }
};

// ============================================================================
// Path C: 2-RE Sparse SimplicialLDLT + Takahashi Selected Inverse
// ============================================================================

struct Sparse2REEngine {
    using SpMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
    using LdltType = Eigen::SimplicialLDLT<SpMat, Eigen::Lower, Eigen::AMDOrdering<int>>;

    int nn = 0, qq1 = 0, qq2 = 0, Q = 0;
    const AftSparseZ &Z;
    SpMat H_zz_sp;
    LdltType ldlt_zz;
    std::vector<int> diag_off, perm_p, perm_pinv, mark;
    std::vector<double> col_w, zinv_diag, zinv_lx;

    bool use_pair_map = false, h_map_ready = false;
    std::vector<int> pair_dst, pair_row, obs_pair_ptr, obs_pair_dst, h_to_zinv_off, h_to_diag_p;
    std::vector<double> pair_prod, obs_pair_w, h_inv_vals;

    Sparse2REEngine(int n_in, int q1_in, int q2_in, const AftSparseZ &z_in)
        : nn(n_in), qq1(q1_in), qq2(q2_in), Q(q1_in + q2_in), Z(z_in),
          diag_off(sz(q1_in + q2_in)), perm_p(sz(q1_in + q2_in)),
          perm_pinv(sz(q1_in + q2_in)), mark(sz(q1_in + q2_in), -1), zinv_diag(sz(q1_in + q2_in)) {
        const int *rp = Z.csr.outerIndexPtr(), *ci = Z.csr.innerIndexPtr();
        const double *rv = Z.csr.valuePtr();
        std::size_t n_pairs = 0;
        for (int r = 0; r < nn; ++r) {
            const std::size_t k = sz(rp[r + 1] - rp[r]);
            n_pairs += (k * (k + 1)) / 2;
        }

        std::vector<Eigen::Triplet<double>> trips;
        if (n_pairs <= kPairMapMaxPairs) {
            trips.reserve(sz(Q) + n_pairs);
            for (int j = 0; j < Q; ++j) trips.emplace_back(j, j, 1.0);
            for (int r = 0; r < nn; ++r) {
                for (int b = rp[r]; b < rp[r + 1]; ++b) {
                    for (int a = rp[r]; a <= b; ++a) trips.emplace_back(std::max(ci[a], ci[b]), std::min(ci[a], ci[b]), 1.0);
                }
            }
        } else {
            SpMat ZtZ = (Z.csc.transpose() * Z.csc).pruned();
            trips.reserve(sz(Q) + sz(ZtZ.nonZeros()));
            for (int j = 0; j < Q; ++j) trips.emplace_back(j, j, 1.0);
            for (int c = 0; c < Q; ++c) {
                for (SpMat::InnerIterator it(ZtZ, c); it; ++it) if (it.row() >= c) trips.emplace_back(it.row(), c, 1.0);
            }
            col_w.assign(sz(nn), 0.0);
        }
        H_zz_sp.resize(Q, Q);
        H_zz_sp.setFromTriplets(trips.begin(), trips.end());
        H_zz_sp.makeCompressed();

        const int *hp = H_zz_sp.outerIndexPtr(), *hi_ptr = H_zz_sp.innerIndexPtr();
        auto find_h_off = [&](int row, int col) -> int {
            const int *begin = hi_ptr + hp[col], *end = hi_ptr + hp[col + 1];
            const int *it = std::lower_bound(begin, end, row);
            if (it == end || *it != row) throw std::runtime_error("Internal sparsity mismatch in Sparse2REEngine");
            return static_cast<int>(it - hi_ptr);
        };
        for (int j = 0; j < Q; ++j) diag_off[sz(j)] = find_h_off(j, j);

        if (n_pairs <= kPairMapMaxPairs) {
            use_pair_map = true;
            struct RawPair { int dst; int row; double prod; };
            std::vector<RawPair> rp_vec;
            rp_vec.reserve(n_pairs);
            obs_pair_ptr.resize(sz(nn) + 1);
            obs_pair_dst.reserve(n_pairs);
            obs_pair_w.reserve(n_pairs);
            obs_pair_ptr[0] = 0;
            for (int r = 0; r < nn; ++r) {
                for (int b = rp[r]; b < rp[r + 1]; ++b) {
                    for (int a = rp[r]; a <= b; ++a) {
                        const int dst = find_h_off(std::max(ci[a], ci[b]), std::min(ci[a], ci[b]));
                        const double pr = rv[a] * rv[b];
                        rp_vec.push_back(RawPair{dst, r, pr});
                        obs_pair_dst.push_back(dst);
                        obs_pair_w.push_back((a == b) ? pr : (2.0 * pr));
                    }
                }
                obs_pair_ptr[sz(r) + 1] = static_cast<int>(obs_pair_dst.size());
            }
            std::sort(rp_vec.begin(), rp_vec.end(), [](const RawPair &x, const RawPair &y) {
                return (x.dst != y.dst) ? (x.dst < y.dst) : (x.row < y.row);
            });
            pair_dst.resize(rp_vec.size());
            pair_row.resize(rp_vec.size());
            pair_prod.resize(rp_vec.size());
            for (std::size_t idx = 0; idx < rp_vec.size(); ++idx) {
                pair_dst[idx] = rp_vec[idx].dst;
                pair_row[idx] = rp_vec[idx].row;
                pair_prod[idx] = rp_vec[idx].prod;
            }
        }

        ldlt_zz.analyzePattern(H_zz_sp);
        if (ldlt_zz.info() != Eigen::Success) throw std::runtime_error("Symbolic AMD/LDLT pattern analysis failed in 2-RE AFT");
        const bool has_perm = (ldlt_zz.permutationP().size() == Q);
        for (int orig = 0; orig < Q; ++orig) {
            const int p_idx = has_perm ? ldlt_zz.permutationP().indices()[orig] : orig;
            perm_p[sz(orig)] = p_idx;
            perm_pinv[sz(p_idx)] = orig;
        }
    }

    bool factorize_hzz(const double *w1_scaled, double alpha1, double alpha2) {
        double *vals = H_zz_sp.valuePtr();
        std::fill_n(vals, H_zz_sp.nonZeros(), 0.0);

        if (use_pair_map) {
            for (std::size_t e = 0; e < pair_dst.size(); ++e) vals[pair_dst[e]] += w1_scaled[pair_row[e]] * pair_prod[e];
        } else {
            const int *cp = Z.csc.outerIndexPtr(), *ri = Z.csc.innerIndexPtr();
            const double *cv = Z.csc.valuePtr();
            const int *hp = H_zz_sp.outerIndexPtr(), *hi_ptr = H_zz_sp.innerIndexPtr();
            for (int c = 0; c < Q; ++c) {
                for (int t = cp[c]; t < cp[c + 1]; ++t) col_w[sz(ri[t])] = w1_scaled[ri[t]] * cv[t];
                for (int h_off = hp[c]; h_off < hp[c + 1]; ++h_off) {
                    const int r_col = hi_ptr[h_off];
                    double dot = 0.0;
                    for (int t = cp[r_col]; t < cp[r_col + 1]; ++t) dot += col_w[sz(ri[t])] * cv[t];
                    vals[h_off] = dot;
                }
                for (int t = cp[c]; t < cp[c + 1]; ++t) col_w[sz(ri[t])] = 0.0;
            }
        }

        const double inv_a1 = 1.0 / alpha1, inv_a2 = 1.0 / alpha2;
        for (int j = 0; j < qq1; ++j) vals[diag_off[sz(j)]] += inv_a1;
        for (int j = qq1; j < Q; ++j) vals[diag_off[sz(j)]] += inv_a2;

        ldlt_zz.factorize(H_zz_sp);
        if (ldlt_zz.info() != Eigen::Success) return false;
        const auto &D = ldlt_zz.vectorD();
        for (int j = 0; j < Q; ++j) if (!std::isfinite(D[j]) || D[j] <= 0.0) return false;
        return true;
    }

    double half_logdet_M(double alpha1, double alpha2) const {
        const auto &D = ldlt_zz.vectorD();
        double s = 0.0;
        for (int j = 0; j < Q; ++j) s += 0.5 * std::log(D[j] * ((perm_pinv[sz(j)] < qq1) ? alpha1 : alpha2));
        return s;
    }

    void compute_takahashi_and_hzz_quad(double *hzz_quad, int nth) {
        (void)nth;
        const auto &L_mat = ldlt_zz.matrixL().nestedExpression();
        const int *Lp = L_mat.outerIndexPtr(), *Li = L_mat.innerIndexPtr();
        const double *Lx = L_mat.valuePtr();
        const auto &D = ldlt_zz.vectorD();
        const int nnz_L = L_mat.nonZeros();
        if (static_cast<int>(zinv_lx.size()) < nnz_L) zinv_lx.resize(sz(nnz_L));
        std::fill_n(zinv_lx.data(), nnz_L, 0.0);

        for (int j = Q - 1; j >= 0; --j) {
            const int cs = Lp[j], ce = Lp[j + 1];
            for (int p_i = cs; p_i < ce; ++p_i) mark[sz(Li[p_i])] = p_i;
            for (int p_k = cs; p_k < ce; ++p_k) {
                const int k = Li[p_k];
                const double l_kj = Lx[p_k];
                zinv_lx[sz(p_k)] -= l_kj * zinv_diag[sz(k)];
                for (int p_rk = Lp[k]; p_rk < Lp[k + 1]; ++p_rk) {
                    const int p_rj = mark[sz(Li[p_rk])];
                    if (p_rj >= 0) {
                        const double z_rk = zinv_lx[sz(p_rk)];
                        zinv_lx[sz(p_rj)] -= l_kj * z_rk;
                        zinv_lx[sz(p_k)] -= Lx[p_rj] * z_rk;
                    }
                }
            }
            double dj_inv = 1.0 / D[j];
            for (int p_k = cs; p_k < ce; ++p_k) dj_inv -= Lx[p_k] * zinv_lx[sz(p_k)];
            zinv_diag[sz(j)] = dj_inv;
            for (int p_i = cs; p_i < ce; ++p_i) mark[sz(Li[p_i])] = -1;
        }

        if (use_pair_map) {
            const int nnz_h = H_zz_sp.nonZeros();
            if (!h_map_ready) {
                h_to_zinv_off.resize(sz(nnz_h));
                h_to_diag_p.resize(sz(nnz_h));
                h_inv_vals.resize(sz(nnz_h));
                const int *hp = H_zz_sp.outerIndexPtr(), *hi_ptr = H_zz_sp.innerIndexPtr();
                for (int c = 0; c < Q; ++c) {
                    const int pc = perm_p[sz(c)];
                    for (int h_off = hp[c]; h_off < hp[c + 1]; ++h_off) {
                        const int pr = perm_p[sz(hi_ptr[h_off])];
                        if (pr == pc) {
                            h_to_zinv_off[sz(h_off)] = -1;
                            h_to_diag_p[sz(h_off)] = pr;
                        } else {
                            const int hi_p = std::max(pr, pc), lo_p = std::min(pr, pc);
                            int found = -1;
                            for (int p_l = Lp[lo_p]; p_l < Lp[lo_p + 1]; ++p_l) if (Li[p_l] == hi_p) { found = p_l; break; }
                            if (found < 0) throw std::runtime_error("Takahashi L-pattern lookup failed in 2-RE AFT");
                            h_to_zinv_off[sz(h_off)] = found;
                            h_to_diag_p[sz(h_off)] = -1;
                        }
                    }
                }
                h_map_ready = true;
            }
            for (int h_off = 0; h_off < nnz_h; ++h_off) {
                const int loff = h_to_zinv_off[sz(h_off)];
                h_inv_vals[sz(h_off)] = (loff < 0) ? zinv_diag[sz(h_to_diag_p[sz(h_off)])] : zinv_lx[sz(loff)];
            }
            const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
            FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
            for (int blk = 0; blk < n_blk; ++blk) {
                const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
                for (int r = r0; r < r1; ++r) {
                    double qval = 0.0;
                    for (int e = obs_pair_ptr[sz(r)]; e < obs_pair_ptr[sz(r) + 1]; ++e) {
                        qval += obs_pair_w[sz(e)] * h_inv_vals[sz(obs_pair_dst[sz(e)])];
                    }
                    hzz_quad[r] = qval;
                }
            }
        } else {
            const int *rp = Z.csr.outerIndexPtr(), *ci = Z.csr.innerIndexPtr();
            const double *rv = Z.csr.valuePtr();
            const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
            FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
            for (int blk = 0; blk < n_blk; ++blk) {
                const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
                for (int r = r0; r < r1; ++r) {
                    double qval = 0.0;
                    for (int a = rp[r]; a < rp[r + 1]; ++a) {
                        const int pa = perm_p[sz(ci[a])];
                        const double va = rv[a];
                        qval += va * va * zinv_diag[sz(pa)];
                        for (int b = rp[r]; b < a; ++b) {
                            const int pb = perm_p[sz(ci[b])], hi_p = std::max(pa, pb), lo_p = std::min(pa, pb);
                            double z_ab = 0.0;
                            for (int p_l = Lp[lo_p]; p_l < Lp[lo_p + 1]; ++p_l) if (Li[p_l] == hi_p) { z_ab = zinv_lx[sz(p_l)]; break; }
                            qval += 2.0 * va * rv[b] * z_ab;
                        }
                    }
                    hzz_quad[r] = qval;
                }
            }
        }
    }
};

struct Sparse2REBackend : SparseZMixin {
    int qq1 = 0, qq2 = 0;
    Sparse2REEngine eng;
    Eigen::MatrixXd wx_buf, rhs_mat, sol_mat, H_zx, S;
    Eigen::VectorXd u_z, rhs_schur;

    Sparse2REBackend(int n_in, int p_in, int q1_in, int q2_in, const AftSparseZ &z_in)
        : SparseZMixin(n_in, p_in, q1_in + q2_in, z_in), qq1(q1_in), qq2(q2_in), eng(n_in, q1_in, q2_in, z_in),
          wx_buf(n_in, p_in), rhs_mat(q1_in + q2_in, p_in + 1), sol_mat(q1_in + q2_in, p_in + 1),
          H_zx(q1_in + q2_in, p_in), S(p_in, p_in), u_z(q1_in + q2_in), rhs_schur(p_in) {}

    int nrand() const noexcept { return 2; }
    int q_start(int rc) const noexcept { return (rc == 0) ? 0 : qq1; }
    int q_len(int rc) const noexcept { return (rc == 0) ? qq1 : qq2; }
    const char *fn_label() const noexcept { return "mlmfit2"; }

    bool eval_hzz_only(const double *w1_scaled, const double *rhs_z, const double *alpha,
                       double *sol, double *half_logdet_M, int) {
        if (!eng.factorize_hzz(w1_scaled, alpha[0], alpha[1])) return false;
        if (half_logdet_M) *half_logdet_M = eng.half_logdet_M(alpha[0], alpha[1]);
        if (sol && rhs_z) {
            Eigen::Map<Eigen::VectorXd> sol_map(sol, Q);
            sol_map = eng.ldlt_zz.solve(Eigen::Map<const Eigen::VectorXd>(rhs_z, Q));
            if (eng.ldlt_zz.info() != Eigen::Success || !sol_map.allFinite()) return false;
        }
        return true;
    }

    bool factor_and_schur(
        const double *x, const double *w1_scaled, const double *rhs_obs, const double *alpha,
        const Eigen::MatrixXd &xx_w, const Eigen::VectorXd *rhs_X,
        Eigen::MatrixXd &S_inv, double *beta_next, double *v_next,
        double *tr_hinv_zz, bool need_post, bool throw_on_err, int nth
    ) {
        (void)nth;
        if (!eng.factorize_hzz(w1_scaled, alpha[0], alpha[1])) {
            if (throw_on_err) throw std::runtime_error("Singular matrix in mlmfit2 (H_zz) (not positive definite)");
            return false;
        }
        const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
        for (int blk = 0; blk < n_blk; ++blk) {
            const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
            for (int a = 0; a < pp; ++a) {
                for (int r = r0; r < r1; ++r) wx_buf(r, a) = w1_scaled[r] * x[sz(r) + sz(nn) * sz(a)];
            }
        }

        if (rhs_obs && rhs_X) {
            rhs_mat.leftCols(pp).noalias() = Z.csc.transpose() * wx_buf;
            rhs_mat.col(pp).noalias() = Z.csc.transpose() * Eigen::Map<const Eigen::VectorXd>(rhs_obs, nn);
            sol_mat = eng.ldlt_zz.solve(rhs_mat);
            if (eng.ldlt_zz.info() != Eigen::Success || !sol_mat.allFinite()) {
                if (throw_on_err) throw std::runtime_error("Sparse LDLT solve failed in mlmfit2");
                return false;
            }
            K_ZX = sol_mat.leftCols(pp);
            u_z = sol_mat.col(pp);
            S.noalias() = xx_w - rhs_mat.leftCols(pp).transpose() * K_ZX;
        } else {
            H_zx.noalias() = Z.csc.transpose() * wx_buf;
            K_ZX = eng.ldlt_zz.solve(H_zx);
            if (eng.ldlt_zz.info() != Eigen::Success || !K_ZX.allFinite()) {
                if (throw_on_err) throw std::runtime_error("Sparse LDLT solve failed in mlmfit2");
                return false;
            }
            S.noalias() = xx_w - H_zx.transpose() * K_ZX;
        }
        if (!invert_spd_small(S, S_inv)) {
            if (throw_on_err) throw std::runtime_error("Singular matrix in mlmfit2 (Schur S) (not positive definite)");
            return false;
        }
        if (rhs_obs && rhs_X && beta_next && v_next) {
            rhs_schur.noalias() = *rhs_X - K_ZX.transpose() * rhs_mat.col(pp);
            Eigen::VectorXd bn = S_inv * rhs_schur;
            std::copy_n(bn.data(), pp, beta_next);
            Eigen::VectorXd vn = u_z - K_ZX * bn;
            std::copy_n(vn.data(), Q, v_next);
        }

        if (need_post) {
            eng.compute_takahashi_and_hzz_quad(hzz_quad.data(), nth);
            compute_xtilde_parallel(nn, pp, x, Z, K_ZX, X_tilde, nth);
            for (int rc = 0; rc < 2; ++rc) {
                const int qs = q_start(rc), ql = q_len(rc);
                double tr = 0.0;
                for (int j = qs; j < qs + ql; ++j) tr += eng.zinv_diag[sz(eng.perm_p[sz(j)])];
                tr += trace_sinv_ktk(K_ZX, qs, ql, S_inv, ktk_buf);
                tr_hinv_zz[rc] = tr;
            }
        }
        return true;
    }

    bool solve_z_cached(const double *rhs_z, double *sol, int) {
        Eigen::Map<Eigen::VectorXd> sol_map(sol, Q);
        sol_map = eng.ldlt_zz.solve(Eigen::Map<const Eigen::VectorXd>(rhs_z, Q));
        return (eng.ldlt_zz.info() == Eigen::Success) && sol_map.allFinite();
    }
};

// ============================================================================
// Unified HL(0,1) and HL(1,1) Solvers (/ponytail full, zero virtual dispatch)
// ============================================================================

template <typename Backend>
SEXP run_aft_hl01(
    Backend &be, const double *y, const double *x_in, const double *delta,
    const double *beta_init, const double *v_init, int maxiter
) {
    const int nth = fhl::fhl_omp_threads();
    const int nn = be.n(), pp = be.p(), Q = be.q_total(), nrand = be.nrand();
    const char *fn = be.fn_label();

    std::vector<double> beta_h0(beta_init, beta_init + pp), old_beta(sz(pp)), v_h0(v_init, v_init + Q);
    std::vector<double> x_tilde;
    std::vector<DoubleDouble> R_inv;
    const bool use_precond = need_precond(nn, pp, x_in);
    const double *x = x_in;
    if (use_precond) {
        if (!precond_qr(nn, pp, x_in, x_tilde, R_inv, beta_h0.data())) {
            throw std::runtime_error("Fixed-effect design matrix X is rank-deficient.");
        }
        x = x_tilde.data();
    }

    double phi = 1.0, convergence = 1.0;
    std::array<double, 2> alpha = {0.05, (nrand == 2) ? 0.1 : 0.0};
    int iteration = 1, i_count = 0;

    std::vector<double> muij(nn), mij(nn), V_mij(nn), xi_mij(nn), weight1(nn);
    std::vector<double> ystar(nn), w1_vec(nn), w_adj_yy(nn), da_weight2(nn), dw_vec(nn), z_dva(nn);
    Eigen::MatrixXd xx_w(pp, pp), S_inv(pp, pp);
    Eigen::VectorXd rhs_X(pp), rhs_dva(Q), dva(Q), term_q(Q);
    ObsBlockBuf obs_buf;

    while (convergence > 1e-6 && iteration <= maxiter) {
        fhl::check_interrupt();
        ++iteration;
        be.compute_mu_full(x, beta_h0.data(), v_h0.data(), muij.data(), nth);

        double sum_w1 = 0.0, rss_y = 0.0;
        eval_obs_and_x_gram(
            nn, pp, y, x, delta, muij.data(), phi, true,
            mij.data(), V_mij.data(), xi_mij.data(), weight1.data(),
            ystar.data(), w1_vec.data(), w_adj_yy.data(), da_weight2.data(),
            nullptr, xx_w, rhs_X, sum_w1, rss_y, obs_buf, nth
        );

        std::copy_n(beta_h0.data(), pp, old_beta.data());
        std::array<double, 2> tr_hinv_zz = {0.0, 0.0};
        be.factor_and_schur(x, w1_vec.data(), w_adj_yy.data(), alpha.data(), xx_w, &rhs_X,
                            S_inv, beta_h0.data(), v_h0.data(), tr_hinv_zz.data(), true, true, nth);

        const double inv_phi = 1.0 / phi, inv_sqrt_phi = 1.0 / std::sqrt(phi);
        const std::array<double, 2> old_alpha = alpha;

        for (int rc = 0; rc < nrand; ++rc) {
            const int qs = be.q_start(rc), ql = be.q_len(rc);
            const char *a_label = (nrand == 1) ? "alpha_h" : (rc == 0 ? "alpha1_h" : "alpha2_h");
            const double inv_a2 = 1.0 / (alpha[rc] * alpha[rc]);
            rhs_dva.setZero(Q);
            for (int j = qs; j < qs + ql; ++j) rhs_dva[j] = inv_a2 * v_h0[sz(j)];
            if (!be.solve_z_cached(rhs_dva.data(), dva.data(), nth)) {
                throw std::runtime_error(std::string("Singular matrix in ") + fn + " (H_zz) (not positive definite)");
            }
            be.z_dva(dva.data(), z_dva.data(), nth);
            build_reml_alpha_dw(nn, delta, z_dva.data(), da_weight2.data(), inv_phi, inv_sqrt_phi, dw_vec.data(), nth);
            const double tr_r = be.weighted_trace(x, dw_vec.data(), S_inv, obs_buf, nth) - inv_a2 * tr_hinv_zz[rc];
            double ss_v = 0.0;
            for (int j = qs; j < qs + ql; ++j) ss_v += v_h0[sz(j)] * v_h0[sz(j)];
            const double denom_a = static_cast<double>(ql) + alpha[rc] * tr_r;
            check_denom(denom_a, a_label, fn);
            alpha[rc] = ss_v / denom_a;
            check_pos(alpha[rc], a_label, fn);
        }

        const double old_phi = phi;
        const int n_blk = (nn + kObsBlockSize - 1) / kObsBlockSize;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (nth > 1 && n_blk >= 2))
        for (int blk = 0; blk < n_blk; ++blk) {
            const int r0 = blk * kObsBlockSize, r1 = std::min(r0 + kObsBlockSize, nn);
            for (int r = r0; r < r1; ++r) {
                dw_vec[r] = delta[r] * mij[r] + (1.0 - delta[r]) * V_mij[r] + weight1[r] * mij[r];
            }
        }
        be.zt_mul(dw_vec.data(), term_q.data(), nth);
        const double sc_dvp = -0.5 * inv_phi * inv_sqrt_phi;
        for (int j = 0; j < Q; ++j) rhs_dva[j] = sc_dvp * term_q[j];
        if (!be.solve_z_cached(rhs_dva.data(), dva.data(), nth)) {
            throw std::runtime_error(std::string("Singular matrix in ") + fn + " (H_zz) (not positive definite)");
        }
        be.z_dva(dva.data(), z_dva.data(), nth);
        build_reml_phi_dw(nn, delta, mij.data(), z_dva.data(), weight1.data(), da_weight2.data(),
                          inv_phi, inv_sqrt_phi, dw_vec.data(), nth);
        const double denom_p = sum_w1 + phi * be.weighted_trace(x, dw_vec.data(), S_inv, obs_buf, nth);
        check_denom(denom_p, "phi_h", fn);
        phi = rss_y / denom_p;
        check_pos(phi, "phi_h", fn);

        double diff = std::fabs(old_phi - phi);
        for (int a = 0; a < pp; ++a) diff += std::fabs(old_beta[sz(a)] - beta_h0[sz(a)]);
        for (int rc = 0; rc < nrand; ++rc) diff += std::fabs(old_alpha[rc] - alpha[rc]);
        if (!std::isfinite(diff)) {
            throw std::runtime_error(std::string(fn) + ": non-finite convergence metric");
        }
        convergence = diff;
        ++i_count;
    }

    be.compute_mu_full(x, beta_h0.data(), v_h0.data(), muij.data(), nth);
    double dummy_sw = 0.0, dummy_rss = 0.0;
    eval_obs_and_x_gram(
        nn, pp, y, x, delta, muij.data(), phi, false,
        nullptr, nullptr, nullptr, nullptr, nullptr, w1_vec.data(), nullptr, nullptr, nullptr,
        xx_w, rhs_X, dummy_sw, dummy_rss, obs_buf, nth
    );
    std::array<double, 2> dummy_tr = {0.0, 0.0};
    be.factor_and_schur(x, w1_vec.data(), nullptr, alpha.data(), xx_w, nullptr,
                        S_inv, nullptr, nullptr, dummy_tr.data(), false, true, nth);
    return pack_hl01_result(pp, Q, nrand, beta_h0.data(), use_precond ? &R_inv : nullptr,
                            S_inv.data(), sz(pp), v_h0.data(), alpha.data(), phi, i_count, convergence);
}

template <typename Backend>
SEXP run_aft_hl11(
    Backend &be, const double *y, const double *x_in, const double *delta, int maxiter
) {
    const int nth = fhl::fhl_omp_threads();
    const int nn = be.n(), pp = be.p(), Q = be.q_total(), nrand = be.nrand();
    constexpr double tol_param = 1e-6, tol_gv = 1e-7, tol_gpv = 1e-5, tol_reml_sc = 1e-5;
    constexpr double min_alpha = 1e-6, min_phi = 1e-8;

    std::vector<double> beta(pp, 0.0), beta_new(pp), b_try(pp), dbeta(pp), col_scale(pp), se_beh(pp);
    std::vector<double> x_tilde;
    std::vector<DoubleDouble> R_inv;
    const bool use_precond = need_precond(nn, pp, x_in);
    const double *x = x_in;
    if (use_precond) {
        if (!precond_qr(nn, pp, x_in, x_tilde, R_inv, nullptr)) {
            const double a0[2] = {0.05, 0.1};
            return pack_hl11_result(pp, Q, nrand, beta.data(), nullptr, nullptr, a0, 1.0, 0, R_PosInf, 0,
                                    "NOT_CONVERGED", "Fixed-effect design matrix X is rank-deficient.", nullptr);
        }
        x = x_tilde.data();
    }
    compute_col_scale(nn, pp, x, col_scale);

    std::vector<double> v(Q, 0.0), v_new(Q), v_after(Q), vt_try(Q), v_try_inner(Q);
    std::vector<double> mu_base(nn), mu_try(nn), mu_full(nn);
    std::vector<double> mij(nn), a_vec(nn), w_vec(nn), xip_vec(nn), resid_star(nn), w1_vec(nn), dw_vec(nn);
    std::vector<double> a_solve(nn), w_solve(nn), z_dva(nn);
    Eigen::MatrixXd xx_w(pp, pp), S_inv(pp, pp);
    Eigen::VectorXd g_beta(pp), grad_pv(pp), gv(Q), step_v(Q), rhs_dva(Q), dva(Q), term_q(Q);
    ObsBlockBuf obs_buf;

    auto fail_ret = [&](const double *bp, const double *vp, const double *ap, double pv,
                        int it_d, double pd, const char *msg) -> SEXP {
        return pack_hl11_result(pp, Q, nrand, bp, nullptr, vp, ap, pv, it_d, pd, 0,
                                "NOT_CONVERGED", msg, use_precond ? &R_inv : nullptr);
    };

    auto compute_gv = [&](const double *a_n, double a_scale, const double *vp, double &max_gv, const double *a_v) -> bool {
        be.zt_mul(a_n, gv.data(), nth);
        double mgv = 0.0;
        for (int rc = 0; rc < nrand; ++rc) {
            const int qs = be.q_start(rc), ql = be.q_len(rc);
            const double inv_a = 1.0 / a_v[rc];
            for (int j = qs; j < qs + ql; ++j) {
                gv[j] = gv[j] * a_scale - inv_a * vp[j];
                if (!std::isfinite(gv[j])) return false;
                mgv = std::fmax(mgv, std::fabs(gv[j]));
            }
        }
        max_gv = mgv;
        return true;
    };

    auto eval_h = [&](const double *vp, double phi_v, const double *a_v) -> double {
        be.add_zv(mu_base.data(), vp, mu_full.data(), nth);
        double res = 0.0;
        eval_l1_and_w_solve(nn, y, delta, mu_full.data(), phi_v, nullptr, nullptr, &res, obs_buf, nth);
        for (int rc = 0; rc < nrand; ++rc) {
            const int qs = be.q_start(rc), ql = be.q_len(rc);
            double ss = 0.0;
            for (int j = qs; j < qs + ql; ++j) ss += vp[j] * vp[j];
            res -= 0.5 * static_cast<double>(ql) * std::log(kTwoPi * a_v[rc]) + 0.5 * ss / a_v[rc];
        }
        return res;
    };

    auto eval_pv = [&](const double *vp, double phi_v, const double *a_v, double &pv_out) -> bool {
        be.add_zv(mu_base.data(), vp, mu_full.data(), nth);
        double l1 = 0.0, half_logdet_M = 0.0;
        eval_l1_and_w_solve(nn, y, delta, mu_full.data(), phi_v, nullptr, w_solve.data(), &l1, obs_buf, nth);
        if (!be.eval_hzz_only(w_solve.data(), nullptr, a_v, nullptr, &half_logdet_M, nth)) return false;
        double quad = 0.0;
        for (int rc = 0; rc < nrand; ++rc) {
            const int qs = be.q_start(rc), ql = be.q_len(rc);
            double ss = 0.0;
            for (int j = qs; j < qs + ql; ++j) ss += vp[j] * vp[j];
            quad += ss / a_v[rc];
        }
        const double pv = l1 - 0.5 * quad - half_logdet_M;
        if (!std::isfinite(pv)) return false;
        pv_out = pv;
        return true;
    };

    auto solve_v = [&](double phi_v, const double *a_v, double *vp, double tol_v, int maxit) -> bool {
        for (int it = 1; it <= maxit; ++it) {
            be.add_zv(mu_base.data(), vp, mu_full.data(), nth);
            eval_l1_and_w_solve(nn, y, delta, mu_full.data(), phi_v, a_solve.data(), w_solve.data(), nullptr, obs_buf, nth);
            double max_gv = 0.0;
            if (!compute_gv(a_solve.data(), 1.0, vp, max_gv, a_v)) return false;
            if (max_gv < tol_v) return true;
            if (!be.eval_hzz_only(w_solve.data(), gv.data(), a_v, step_v.data(), nullptr, nth)) return false;
            const double h_cur = eval_h(vp, phi_v, a_v);
            double lam = 1.0;
            bool moved = false;
            while (lam > 1e-12) {
                for (int j = 0; j < Q; ++j) v_try_inner[sz(j)] = vp[j] + lam * step_v[j];
                const double h_try = eval_h(v_try_inner.data(), phi_v, a_v);
                if (std::isfinite(h_try) && h_try >= h_cur - 1e-13 * std::fmax(1.0, std::fabs(h_cur))) {
                    std::copy_n(v_try_inner.data(), Q, vp);
                    moved = true;
                    break;
                }
                lam *= 0.5;
            }
            if (!moved) {
                be.add_zv(mu_base.data(), vp, mu_full.data(), nth);
                eval_l1_and_w_solve(nn, y, delta, mu_full.data(), phi_v, a_solve.data(), nullptr, nullptr, obs_buf, nth);
                double mgv = 0.0;
                return compute_gv(a_solve.data(), 1.0, vp, mgv, a_v) && (mgv <= 1e-7);
            }
        }
        return true;
    };

    auto eval_state = [&](const double *vp, double phi_v, const double *a_v,
                          double &max_gv_out, std::array<double, 2> &tr_hinv_zz_out) -> bool {
        be.add_zv(mu_base.data(), vp, mu_full.data(), nth);
        double dummy_sw = 0.0, dummy_rss = 0.0;
        eval_obs_and_x_gram(
            nn, pp, y, x, delta, mu_full.data(), phi_v, false,
            mij.data(), nullptr, nullptr, w_vec.data(),
            resid_star.data(), w1_vec.data(), nullptr, xip_vec.data(),
            a_vec.data(), xx_w, g_beta, dummy_sw, dummy_rss, obs_buf, nth
        );
        if (!compute_gv(a_vec.data(), 1.0 / std::sqrt(phi_v), vp, max_gv_out, a_v)) return false;
        if (!be.factor_and_schur(x, w1_vec.data(), nullptr, a_v, xx_w, nullptr,
                                 S_inv, nullptr, nullptr, tr_hinv_zz_out.data(), true, false, nth)) {
            return false;
        }
        be.compute_grad_pv(x, phi_v, delta, xip_vec.data(), g_beta, grad_pv, obs_buf, nth);
        return true;
    };

    struct RemlStep {
        double a_new[2], a_unc[2], sc_a[2], rel_a[2], den_a[2];
        double phi_new, phi_unc, sc_p, rel_p, den_p;
    };

    auto eval_reml = [&](const double *vp, double phi_v, const double *a_v,
                         const std::array<double, 2> &tr_zz, RemlStep &out) -> bool {
        const double inv_sqrt_phi = 1.0 / std::sqrt(phi_v), inv_phi = 1.0 / phi_v;
        auto finish_comp = [](double num, double den, double cur, double min_v, double floor_v,
                              double &unc, double &sc, double &rel, double &next) {
            sc = num / cur - den;
            if (std::isfinite(den) && den > 1e-12) {
                unc = num / den;
                rel = sc / den;
                next = std::fmax(min_v, unc);
            } else {
                unc = rel = NA_REAL;
                next = floor_v;
            }
        };
        for (int rc = 0; rc < nrand; ++rc) {
            const int qs = be.q_start(rc), ql = be.q_len(rc);
            const double inv_a2 = 1.0 / (a_v[rc] * a_v[rc]);
            rhs_dva.setZero(Q);
            for (int j = qs; j < qs + ql; ++j) rhs_dva[j] = inv_a2 * vp[j];
            if (!be.solve_z_cached(rhs_dva.data(), dva.data(), nth)) return false;
            be.z_dva(dva.data(), z_dva.data(), nth);
            build_reml_alpha_dw(nn, delta, z_dva.data(), xip_vec.data(), inv_phi, inv_sqrt_phi, dw_vec.data(), nth);
            const double tr_r = be.weighted_trace(x, dw_vec.data(), S_inv, obs_buf, nth) - inv_a2 * tr_zz[rc];
            double ss_vr = 0.0;
            for (int j = qs; j < qs + ql; ++j) ss_vr += vp[j] * vp[j];
            out.den_a[rc] = static_cast<double>(ql) + a_v[rc] * tr_r;
            finish_comp(ss_vr, out.den_a[rc], a_v[rc], min_alpha, min_alpha,
                        out.a_unc[rc], out.sc_a[rc], out.rel_a[rc], out.a_new[rc]);
        }

        double sum_w1 = 0.0, rss = 0.0;
        sum_w1_rss_and_phi_rhs(nn, a_vec.data(), w_vec.data(), mij.data(), resid_star.data(),
                               dw_vec.data(), sum_w1, rss, obs_buf, nth);
        be.zt_mul(dw_vec.data(), term_q.data(), nth);
        const double sc_dvp = -0.5 * inv_phi * inv_sqrt_phi;
        for (int j = 0; j < Q; ++j) rhs_dva[j] = sc_dvp * term_q[j];
        if (!be.solve_z_cached(rhs_dva.data(), dva.data(), nth)) return false;
        be.z_dva(dva.data(), z_dva.data(), nth);
        build_reml_phi_dw(nn, delta, mij.data(), z_dva.data(), w_vec.data(), xip_vec.data(),
                          inv_phi, inv_sqrt_phi, dw_vec.data(), nth);
        out.den_p = sum_w1 + phi_v * be.weighted_trace(x, dw_vec.data(), S_inv, obs_buf, nth);
        finish_comp(rss, out.den_p, phi_v, min_phi, std::fmax(min_phi, phi_v),
                    out.phi_unc, out.sc_p, out.rel_p, out.phi_new);
        return true;
    };

    std::array<double, 2> alpha = {0.05, (nrand == 2) ? 0.1 : 0.0}, cached_tr = {0.0, 0.0};
    double phi = 1.0, pv_prev = NA_REAL, last_pdiff = R_PosInf, cached_pv = 0.0;
    int converged_flag = 0, ls_rejects = 0, iter_done = 0;
    bool has_cached_state = false;
    const char *status_str = "NOT_CONVERGED", *reason_str = "Did not converge within Maxiter";

    for (int it = 1; it <= maxiter; ++it) {
        fhl::check_interrupt();
        iter_done = it;
        for (int rc = 0; rc < nrand; ++rc) alpha[rc] = std::fmax(alpha[rc], min_alpha);
        phi = std::fmax(phi, min_phi);

        double max_gv = 0.0, pv_cur = 0.0;
        std::array<double, 2> tr_hzz = {0.0, 0.0};
        if (has_cached_state) {
            pv_cur = cached_pv;
            tr_hzz = cached_tr;
        } else {
            compute_mu_from_xz(nn, pp, x, beta.data(), nullptr, nullptr, nullptr, mu_base.data(), nth);
            if (!solve_v(phi, alpha.data(), v.data(), 1e-11, 50))
                return fail_ret(beta.data(), v.data(), alpha.data(), phi, it - 1, last_pdiff, "Inner v solver failed");
            if (!eval_state(v.data(), phi, alpha.data(), max_gv, tr_hzz))
                return fail_ret(beta.data(), v.data(), alpha.data(), phi, it - 1, last_pdiff, "Cholesky failed on H or H_vv");
            if (!eval_pv(v.data(), phi, alpha.data(), pv_cur))
                return fail_ret(beta.data(), v.data(), alpha.data(), phi, it - 1, last_pdiff, "Cholesky of M failed evaluating p_v");
        }

        Eigen::VectorXd db_vec = S_inv * grad_pv;
        std::copy_n(db_vec.data(), pp, dbeta.data());
        double max_gpv = 0.0, slope = 0.0;
        for (int a = 0; a < pp; ++a) {
            max_gpv = std::fmax(max_gpv, std::fabs(grad_pv[a]) / col_scale[sz(a)]);
            slope += grad_pv[a] * dbeta[sz(a)];
        }

        std::copy_n(beta.data(), pp, beta_new.data());
        std::copy_n(v.data(), Q, v_new.data());
        bool accepted = false;
        if (max_gpv == 0.0 || (std::isfinite(slope) && slope <= 0.0 && max_gpv <= tol_gpv)) {
            accepted = true;
        } else if (!std::isfinite(slope) || slope <= 0.0) {
            return fail_ret(beta.data(), v.data(), alpha.data(), phi, it - 1, last_pdiff, "Non-ascent Schur direction");
        } else {
            double lam = 1.0;
            while (lam > 1e-10) {
                for (int a = 0; a < pp; ++a) b_try[sz(a)] = beta[sz(a)] + lam * dbeta[sz(a)];
                compute_mu_from_xz(nn, pp, x, b_try.data(), nullptr, nullptr, nullptr, mu_try.data(), nth);
                std::swap(mu_base, mu_try);
                std::copy_n(v.data(), Q, vt_try.data());
                const bool ok_v = solve_v(phi, alpha.data(), vt_try.data(), 1e-11, 50);
                double pv_try = 0.0;
                const bool ok_pv = ok_v && eval_pv(vt_try.data(), phi, alpha.data(), pv_try);
                std::swap(mu_base, mu_try);
                if (ok_pv && pv_try >= pv_cur + 1e-4 * lam * slope) {
                    std::copy_n(b_try.data(), pp, beta_new.data());
                    std::copy_n(vt_try.data(), Q, v_new.data());
                    accepted = true;
                    break;
                }
                lam *= 0.5;
            }
            if (!accepted) ++ls_rejects;
        }

        compute_mu_from_xz(nn, pp, x, beta_new.data(), nullptr, nullptr, nullptr, mu_base.data(), nth);
        if ((accepted || !has_cached_state) && !eval_state(v_new.data(), phi, alpha.data(), max_gv, tr_hzz))
            return fail_ret(beta_new.data(), v_new.data(), alpha.data(), phi, it, last_pdiff, "Cholesky failed before REML step");

        RemlStep reml_step{};
        if (!eval_reml(v_new.data(), phi, alpha.data(), tr_hzz, reml_step))
            return fail_ret(beta_new.data(), v_new.data(), alpha.data(), phi, it, last_pdiff, "REML Hessian solve failed");
        const std::array<double, 2> alpha_new = {reml_step.a_new[0], reml_step.a_new[1]};
        const double phi_new = reml_step.phi_new;

        std::copy_n(v_new.data(), Q, v_after.data());
        if (!solve_v(phi_new, alpha_new.data(), v_after.data(), 1e-11, 50))
            return fail_ret(beta_new.data(), v_new.data(), alpha_new.data(), phi_new, it, last_pdiff, "Inner v solve failed after REML update");

        double pdiff = std::fabs(phi_new - phi);
        for (int rc = 0; rc < nrand; ++rc) pdiff += std::fabs(alpha_new[rc] - alpha[rc]);
        for (int a = 0; a < pp; ++a) pdiff += std::fabs(beta_new[sz(a)] - beta[sz(a)]);
        for (int j = 0; j < Q; ++j) pdiff += std::fabs(v_after[sz(j)] - v[sz(j)]);

        double max_gv3 = 0.0;
        std::array<double, 2> tr_hzz3 = {0.0, 0.0};
        if (!eval_state(v_after.data(), phi_new, alpha_new.data(), max_gv3, tr_hzz3))
            return fail_ret(beta_new.data(), v_after.data(), alpha_new.data(), phi_new, it, pdiff, "Cholesky failed at post-update check");
        Eigen::VectorXd ndec3 = S_inv * grad_pv;
        double pv3 = 0.0;
        const bool pv3_ok = eval_pv(v_after.data(), phi_new, alpha_new.data(), pv3);
        const double odiff = (!std::isnan(pv_prev) && pv3_ok) ? std::fabs(pv3 - pv_prev) : R_PosInf;

        RemlStep reml3{};
        if (!eval_reml(v_after.data(), phi_new, alpha_new.data(), tr_hzz3, reml3))
            return fail_ret(beta_new.data(), v_after.data(), alpha_new.data(), phi_new, it, pdiff, "REML check failed");

        bool any_a_bound = false, all_a_ok = true;
        for (int rc = 0; rc < nrand; ++rc) {
            const bool ab = (alpha_new[rc] <= min_alpha + 1e-12);
            if (ab) any_a_bound = true;
            bool ok_r = false;
            if (std::isfinite(reml3.den_a[rc]) && reml3.den_a[rc] > 1e-12 &&
                std::isfinite(reml3.sc_a[rc]) && std::isfinite(reml3.rel_a[rc])) {
                ok_r = ab ? ((reml3.sc_a[rc] <= 1e-13) && (reml3.rel_a[rc] <= tol_reml_sc))
                          : ((std::fabs(reml3.sc_a[rc]) <= tol_reml_sc) && (std::fabs(reml3.rel_a[rc]) <= tol_reml_sc));
            }
            if (!ok_r) all_a_ok = false;
        }
        const bool phi_bound = (phi_new <= min_phi + 1e-14) || (!std::isnan(reml_step.phi_unc) && reml_step.phi_unc <= min_phi);
        const bool phi_ok = (!phi_bound) && std::isfinite(reml3.den_p) && (reml3.den_p > 1e-12) &&
                            std::isfinite(reml3.sc_p) && std::isfinite(reml3.rel_p) &&
                            (std::fabs(reml3.sc_p) <= tol_reml_sc) && (std::fabs(reml3.rel_p) <= tol_reml_sc);

        double max_ndec = 0.0, max_gpv3 = 0.0;
        for (int a = 0; a < pp; ++a) {
            max_ndec = std::fmax(max_ndec, std::fabs(ndec3[a]));
            max_gpv3 = std::fmax(max_gpv3, std::fabs(grad_pv[a]) / col_scale[sz(a)]);
        }

        std::copy_n(beta_new.data(), pp, beta.data());
        std::copy_n(v_after.data(), Q, v.data());
        alpha = alpha_new;
        phi = phi_new;
        last_pdiff = pdiff;
        if (pv3_ok) pv_prev = pv3;
        bool alpha_min_ok = true;
        for (int rc = 0; rc < nrand; ++rc) if (alpha[rc] < min_alpha) alpha_min_ok = false;
        has_cached_state = (pv3_ok && alpha_min_ok && phi >= min_phi);
        cached_pv = pv3;
        cached_tr = tr_hzz3;

        if ((accepted || max_gpv3 <= tol_gpv) && std::isfinite(pdiff) && pdiff <= tol_param &&
            std::isfinite(odiff) && odiff <= std::fmax(1e-6, 1e-8 * (1.0 + std::fabs(pv_prev))) &&
            max_gv3 <= tol_gv && max_ndec <= tol_param && max_gpv3 <= tol_gpv && all_a_ok && phi_ok) {
            converged_flag = 1;
            status_str = any_a_bound ? "BOUNDARY_SOLUTION" : "CONVERGED_INTERIOR";
            reason_str = any_a_bound ? "Converged at lower variance-component boundary" : "Converged in interior";
            break;
        }
    }

    compute_mu_from_xz(nn, pp, x, beta.data(), nullptr, nullptr, nullptr, mu_base.data(), nth);
    if (!solve_v(phi, alpha.data(), v.data(), 1e-12, 50))
        return fail_ret(beta.data(), v.data(), alpha.data(), phi, iter_done, last_pdiff, "Final v_tilde solve failed");
    double max_gv_f = 0.0;
    std::array<double, 2> tr_hzz_f = {0.0, 0.0};
    if (!eval_state(v.data(), phi, alpha.data(), max_gv_f, tr_hzz_f))
        return fail_ret(beta.data(), v.data(), alpha.data(), phi, iter_done, last_pdiff, "Final Hessian Cholesky failed");
    if (!eval_se_from_hinv(pp, use_precond ? &R_inv : nullptr, S_inv.data(), sz(pp), se_beh.data())) {
        converged_flag = 0;
        status_str = "NOT_CONVERGED";
        reason_str = "Non-positive variance in terminal Hessian";
    }
    if (!converged_flag && ls_rejects > 0) reason_str = "Armijo line search stalled before stationarity";
    return pack_hl11_result(pp, Q, nrand, beta.data(), se_beh.data(), v.data(), alpha.data(), phi, iter_done, last_pdiff,
                            converged_flag, status_str, reason_str, use_precond ? &R_inv : nullptr);
}

void validate_aft_common(
    SEXP y_s, SEXP x_s, SEXP delta_s, SEXP beta_h0_s, SEXP v_h0_s, SEXP maxiter_s,
    int qq_total, const char *fn_name, int &nn, int &pp, int &maxiter, int &mord
) {
    if (TYPEOF(y_s) != REALSXP || TYPEOF(x_s) != REALSXP || !Rf_isMatrix(x_s) ||
        TYPEOF(delta_s) != REALSXP || TYPEOF(beta_h0_s) != REALSXP || TYPEOF(v_h0_s) != REALSXP) {
        throw std::invalid_argument(std::string("Invalid SEXP types in ") + fn_name);
    }
    parse_maxiter(maxiter_s, fn_name, maxiter, mord);
    nn = Rf_nrows(x_s);
    pp = Rf_ncols(x_s);
    if (nn <= 0 || pp <= 0 || Rf_length(y_s) != nn || Rf_length(delta_s) != nn ||
        Rf_length(beta_h0_s) != pp || Rf_length(v_h0_s) != qq_total) {
        throw std::invalid_argument(std::string("Invalid dimensions in ") + fn_name);
    }
    check_finite_vec(REAL(y_s), sz(nn), "y", fn_name);
    check_finite_vec(REAL(x_s), fhl::checked_mul_size(sz(nn), sz(pp), fn_name), "x", fn_name);
    check_finite_vec(REAL(delta_s), sz(nn), "delta", fn_name);
    check_finite_vec(REAL(beta_h0_s), sz(pp), "beta_h0", fn_name);
    check_finite_vec(REAL(v_h0_s), sz(qq_total), "v_h0", fn_name);
}

} // namespace

// ============================================================================
// Exported C ABI Entrypoints (wrapped in fhl::fhl_guard_call)
// ============================================================================

extern "C" {

SEXP fhl_fit_aft_1re(
    SEXP y_s, SEXP x_s, SEXP z_or_group_s, SEXP qq_s,
    SEXP delta_s, SEXP beta_h0_s, SEXP v_h0_s, SEXP maxiter_s
) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        if (Rf_length(qq_s) != 1) throw std::invalid_argument("qq_s must be scalar in fhl_fit_aft_1re");
        const int qq = Rf_asInteger(qq_s);
        if (qq == NA_INTEGER || qq <= 0) throw std::invalid_argument("Invalid qq in fhl_fit_aft_1re");

        int nn = 0, pp = 0, maxiter = 0, mord = 0;
        validate_aft_common(y_s, x_s, delta_s, beta_h0_s, v_h0_s, maxiter_s, qq, "fhl_fit_aft_1re", nn, pp, maxiter, mord);

        const bool is_int = (TYPEOF(z_or_group_s) == INTSXP);
        if (!is_int && !is_dgcmatrix(z_or_group_s) && !is_real_matrix(z_or_group_s)) {
            throw std::invalid_argument("group_s must be an integer cluster vector or numeric Z matrix in fhl_fit_aft_1re");
        }
        const double *y = REAL(y_s), *x = REAL(x_s), *delta = REAL(delta_s);
        const double *beta_h0 = REAL(beta_h0_s), *v_h0 = REAL(v_h0_s);

        if (is_int) {
            if (Rf_length(z_or_group_s) != nn) throw std::invalid_argument("Invalid dimensions in fhl_fit_aft_1re");
            ClusterIndex1RE ci;
            ci.init(nn, qq, INTEGER(z_or_group_s));
            Cluster1REBackend be(nn, pp, qq, ci);
            return (mord == 1) ? run_aft_hl11(be, y, x, delta, maxiter) : run_aft_hl01(be, y, x, delta, beta_h0, v_h0, maxiter);
        }

        const SEXP blocks[1] = {z_or_group_s};
        const int q_blocks[1] = {qq};
        const char *const err_labels[1] = {"Invalid cluster index in fhl_fit_aft_1re"};
        AftSparseZ Z = build_sparse_z_from_blocks(nn, 1, blocks, q_blocks, err_labels, "fhl_fit_aft_1re");
        BlockPartition1RE bp;
        bp.build(Z);
        Block1REBackend be(nn, pp, qq, Z, bp);
        return (mord == 1) ? run_aft_hl11(be, y, x, delta, maxiter) : run_aft_hl01(be, y, x, delta, beta_h0, v_h0, maxiter);
    });
}

SEXP fhl_fit_aft_2re(
    SEXP y_s, SEXP x_s,
    SEXP z1_or_group1_s, SEXP qq1_s, SEXP z2_or_group2_s, SEXP qq2_s,
    SEXP delta_s, SEXP beta_h0_s, SEXP v_h0_s, SEXP maxiter_s
) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        if (Rf_length(qq1_s) != 1 || Rf_length(qq2_s) != 1) {
            throw std::invalid_argument("qq1_s and qq2_s must be scalars in fhl_fit_aft_2re");
        }
        const int qq1 = Rf_asInteger(qq1_s), qq2 = Rf_asInteger(qq2_s);
        if (qq1 == NA_INTEGER || qq2 == NA_INTEGER || qq1 <= 0 || qq2 <= 0) {
            throw std::invalid_argument("Invalid dimensions in fhl_fit_aft_2re");
        }
        if (qq1 > std::numeric_limits<int>::max() - qq2) {
            throw std::overflow_error("Random-effect dimension qq1 + qq2 overflows int in fhl_fit_aft_2re");
        }

        int nn = 0, pp = 0, maxiter = 0, mord = 0;
        validate_aft_common(y_s, x_s, delta_s, beta_h0_s, v_h0_s, maxiter_s, qq1 + qq2, "fhl_fit_aft_2re", nn, pp, maxiter, mord);

        const auto valid_re = [](SEXP s) { return (TYPEOF(s) == INTSXP) || is_dgcmatrix(s) || is_real_matrix(s); };
        if (!valid_re(z1_or_group1_s) || !valid_re(z2_or_group2_s)) {
            throw std::invalid_argument("group1_s and group2_s must both be integer cluster vectors or numeric Z matrices in fhl_fit_aft_2re");
        }
        const double *y = REAL(y_s), *x = REAL(x_s), *delta = REAL(delta_s);
        const double *beta_h0 = REAL(beta_h0_s), *v_h0 = REAL(v_h0_s);

        const SEXP blocks[2] = {z1_or_group1_s, z2_or_group2_s};
        const int q_blocks[2] = {qq1, qq2};
        const char *const err_labels[2] = {"Invalid group1 index in fhl_fit_aft_2re", "Invalid group2 index in fhl_fit_aft_2re"};
        AftSparseZ Z = build_sparse_z_from_blocks(nn, 2, blocks, q_blocks, err_labels, "fhl_fit_aft_2re");
        Sparse2REBackend be(nn, pp, qq1, qq2, Z);
        return (mord == 1) ? run_aft_hl11(be, y, x, delta, maxiter) : run_aft_hl01(be, y, x, delta, beta_h0, v_h0, maxiter);
    });
}

} // extern "C"
