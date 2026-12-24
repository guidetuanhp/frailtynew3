#pragma once
#define FHL_LINALG_CPP_H

#include "fhl_core_cpp.h"
#include "fhl_pcg.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace fhl {

struct RiskSetView {
    int n = 0;
    int m = 0;
    bool nested = false;
    const int *lo = nullptr;   // length n, values in 0..m
    const int *hi = nullptr;   // length n, values in 0..m
    const int *ord = nullptr;  // length m, 1-based
    const int *inv = nullptr;  // length m, 1-based
    const int *obs = nullptr;  // length n, 1-based (when nested)
};

void unpack_risk(SEXP s_Mi, RiskSetView &out);
void risk_forward(const RiskSetView &risk, const double *b, double *out, RiskWorkspace &ws);
void risk_backward(const RiskSetView &risk, const double *b, double *out, RiskWorkspace &ws);
void risk_backward_sparse(
    const RiskSetView &risk,
    int start,
    int end,
    const int *r_idx,
    const double *r_val,
    const double *w_vec,
    double *out,
    RiskWorkspace &ws
);

struct XZDesignView {
    int n = 0;
    int p = 0;
    int Q = 0;
    int k_tot = 0;
    int nnz = 0;
    const double *X = nullptr;        // n x p col-major dense (nullptr if p == 0)
    const int *row_ptr = nullptr;     // CSR length n + 1
    const int *col_idx = nullptr;     // CSR length nnz
    const double *row_val = nullptr;  // CSR length nnz
    const int *col_ptr = nullptr;     // CSC length Q + 1
    const int *row_idx = nullptr;     // CSC length nnz
    const double *col_val = nullptr;  // CSC length nnz
};

struct XZDesign {
    int n = 0;
    int p = 0;
    int Q = 0;
    const double *X_ext = nullptr;
    Eigen::MatrixXd X_own;
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> Z_csc;
    Eigen::SparseMatrix<double, Eigen::RowMajor, int> Z_csr;
    std::vector<int> q_blocks;
    std::vector<int> qcum;

    void init_from_sexp(SEXP s_x, SEXP s_z_input, int n_expected);
    void init_identity(const double *X, int n_in, int p_in);
    XZDesignView view() const noexcept;
};

void z_mv(const XZDesignView &xz, const double *v, double *out);
void z_tmv(const XZDesignView &xz, const double *r, double *out);
void z_diag_quad(const XZDesignView &xz, const double *w, double *out);

struct GramWorkspace {
    struct StripBuf {
        std::vector<double> S_loc;
        std::vector<double> D_loc;
        std::vector<double> E_loc;
        std::vector<double> cr_loc;
        std::vector<int> nz_i;
        std::vector<double> nz_v;
    };

    std::vector<double> h;
    std::vector<double> col;
    std::vector<double> Mmat;
    std::vector<double> F;
    std::vector<double> D;
    std::vector<double> D1;
    std::vector<double> D2;
    std::vector<double> E;
    std::vector<double> M1;
    std::vector<double> M2;
    std::vector<double> M3;
    std::vector<double> M4;
    std::vector<double> FP;
    std::vector<double> fP_row;
    std::vector<double> bPb;
    std::vector<double> p_row;
    std::vector<double> dot_D;
    std::vector<double> cross;
    std::vector<double> S;
    std::vector<double> D_all;
    std::vector<double> dot_S_vec;
    std::vector<double> a_sqrt;

    std::vector<DoubleDouble> ca;
    std::vector<DoubleDouble> cd;
    std::vector<DoubleDouble> cd1;
    std::vector<DoubleDouble> cd2;
    std::vector<DoubleDouble> ce;
    std::vector<DoubleDouble> cd_all;
    std::vector<DoubleDouble> acc;

    std::vector<int> nz_idx;
    std::vector<double> nz_val;
    std::vector<RiskWorkspace> risk_pool;
    std::vector<StripBuf> strip_pool;
};

void gram0(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    double *out, GramWorkspace &ws
);

void gram0_zz_accum(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    double scale,
    double *out, GramWorkspace &ws
);

void gram1(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    const double *dw, const double *db, const double *da,
    double *out, GramWorkspace &ws
);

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
);

void gram2(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    const double *dw, const double *db, const double *da,
    const double *ddw, const double *ddb, const double *dda,
    double *out, GramWorkspace &ws
);

void gram2_cross(
    const XZDesignView &xz, bool include_x,
    const RiskSetView &risk,
    const double *w, const double *b, const double *a,
    const double *dw1, const double *db1, const double *da1,
    const double *dw2, const double *db2, const double *da2,
    const double *ddw12, const double *ddb12, const double *dda12,
    double *out, GramWorkspace &ws
);

void build_x_blocks(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *expeta,
    const double *clam0,
    const double *as_vec,
    double *H_bb,
    double *H_bz,
    GramWorkspace &ws
);

void h0zz_mv(
    const XZDesignView &xz,
    const RiskSetView &risk,
    const double *expeta,
    const double *clam0,
    const double *as_vec,
    const double *v,
    double *out,
    GramWorkspace &ws
);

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
);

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
);

// Panel-of-64 matrix-free Gram apply on V (k_tot x ncols): out = G(w, b, a; dw, db, da; ddw, ddb, dda) * V.
// Supports lev=0 (G0), lev=1 (G1), lev=2 (G2), and cross (G2_cross).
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
);

class SchurSolver {
public:
    bool solve_inv(const double *A, double *inv, int n);
    bool solve_spd(const double *A, const double *B, double *X, int n, int nrhs);
    bool solve_gesv(const double *A, const double *B, double *X, int n, int nrhs);
    bool solve_gesv_inv(const double *A, double *inv, int n);

    bool lognormal_inverse(
        const double *H, int p, int Q,
        const double *Dinv_in,
        double *Hinv_out,
        double *Dinv_out
    );

    bool lognormal_inverse_logdet(
        const double *H, int p, int Q,
        const double *Dinv_in,
        double *Hinv_out,
        double *Dinv_out,
        double *logdet_out
    );

    bool schur_solve_step(
        const double *H, int p, int Q,
        const double *Dinv_in,
        const double *rhs,
        double *step_out
    );

    bool scaled_eval(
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
    );

    bool scaled_eval_winv(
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
    );

    double trace_hinv_hd_prod(
        const double *Hinv,
        const double *Hd1,
        const double *Hd2,
        int k
    );

    static double trace_ab(const double *A, const double *B, int n);

    double logdet_spd(
        const double *M, int n,
        int has_lower = 0, double lower_clip = 0.0,
        int has_upper = 0, double upper_clip = 0.0
    );

    static void symm_left(int r, const double *A, const double *B, double *C, int nth = 1);

    // Tier-L (Q > 2000) matrix-free deterministic PCG + p x p exact Schur solver (0 Q x Q buffers).
    template <typename MatVecFn, typename PrecondFn>
    bool solve_schur_pcg(
        int p, int Q,
        const double *H_bb,
        const double *H_bz,
        const double *rhs_b,
        const double *rhs_z,
        MatVecFn &&hzz_mv,
        PrecondFn &&hzz_precond,
        double *step_b_out,
        double *step_z_out,
        double *S_inv_out = nullptr,
        double *Wb_out = nullptr,
        const PcgConfig &cfg = PcgConfig{},
        int nth = 1
    );

    // Tier-L scaled W = I + D^{1/2} H0_zz D^{1/2} Schur-PCG solver (handles d_diag <= 0 inactive rows).
    template <typename MatVecFn, typename PrecondFn>
    bool solve_schur_pcg_scaled(
        int p, int Q,
        const double *H0_bb,
        const double *H0_bz,
        const double *d_diag,
        const double *rhs_b,
        const double *rhs_z,
        MatVecFn &&h0zz_mv,
        PrecondFn &&w_precond,
        double *step_b_out,
        double *step_z_out,
        double *S_inv_out = nullptr,
        double *Wb_out = nullptr,
        const PcgConfig &cfg = PcgConfig{},
        int nth = 1
    );

    // In-place exact Schur inversion using at most 1 dense Q x Q buffer (`schur_buf` holds H_zz on input, H^{ZZ} on output).
    bool eval_exact_schur_inplace(
        int p, int Q,
        Eigen::MatrixXd &schur_buf,
        const double *H_bb,
        const double *H_bz,
        const double *rhs_b,
        const double *rhs_z,
        double *step_b_out,
        double *step_z_out,
        double *S_inv_out = nullptr,
        double *logdet_out = nullptr
    );

    Eigen::MatrixXd &schur_buffer(int Q) {
        if (schur_buf_.rows() != Q || schur_buf_.cols() != Q) {
            schur_buf_.resize(Q, Q);
        }
        return schur_buf_;
    }

    static bool chol_inplace(Eigen::Ref<Eigen::MatrixXd> A);
    static bool invert_lower_chol_inplace(Eigen::MatrixXd &A, int Q, std::vector<double> &work_buf);

    template <typename Derived>
    static inline void llt_solve_from_lower(const Eigen::Ref<const Eigen::MatrixXd> &L, Eigen::MatrixBase<Derived> &rhs) {
        L.triangularView<Eigen::Lower>().solveInPlace(rhs);
        L.triangularView<Eigen::Lower>().transpose().solveInPlace(rhs);
    }

private:
    static void ensure_vec(std::vector<double> &v, std::size_t n) {
        if (v.size() < n) v.resize(n);
    }
    static void ensure_ivec(std::vector<int> &v, std::size_t n) {
        if (v.size() < n) v.resize(n);
    }
    static bool check_spd_raw(const double *A, int n);
    static bool symmetrize_pcg_schur(double *S, const double *H_bb, int p, double rtol);

    std::vector<double> buf_Hxx_, buf_Hxz_, buf_Hzz_, buf_Dinv_;
    std::vector<double> buf_BD_, buf_S_, buf_Sinv_, buf_S2pi_, buf_BtW_;
    std::vector<double> buf_top_, buf_bot_, buf_Wu_, buf_Wsol_;
    std::vector<double> buf_rs_, buf_sx_, buf_H0sc_, buf_W_, buf_Winv_;
    std::vector<double> buf_Bsc_, buf_WBsc_, buf_Kbp_, buf_Adj_;
    std::vector<double> buf_rhs_sc_, buf_vtmp_, buf_rhs_b_, buf_step_b_;
    std::vector<double> buf_sd_, buf_P1_, buf_P2_, buf_H21_, buf_Hd1s_, buf_H12_, buf_Hd2s_;
    std::vector<double> buf_col_sums_, buf_svals_;
    std::vector<double> buf_pcg_rhs_, buf_pcg_uz_, buf_pcg_Wb_, buf_pcg_in_, buf_pcg_out_;
    std::vector<int> buf_act_, buf_mask1_, buf_mask2_, buf_idx1_, buf_idx2_;
    Eigen::MatrixXd lu_mat_;
    Eigen::PartialPivLU<Eigen::MatrixXd> lu_work_;
    Eigen::MatrixXd schur_buf_;
    PcgWorkspace pcg_ws_;
};

template <typename MatVecFn, typename PrecondFn>
bool SchurSolver::solve_schur_pcg(
    int p, int Q,
    const double *H_bb,
    const double *H_bz,
    const double *rhs_b,
    const double *rhs_z,
    MatVecFn &&hzz_mv,
    PrecondFn &&hzz_precond,
    double *step_b_out,
    double *step_z_out,
    double *S_inv_out,
    double *Wb_out,
    const PcgConfig &cfg,
    int nth
) {
    if (p < 0 || Q < 0) return false;
    if (Q == 0) {
        if (p == 0) return true;
        if (!H_bb) return false;
        if (S_inv_out && !solve_inv(H_bb, S_inv_out, p)) return false;
        if (rhs_b && step_b_out && !solve_spd(H_bb, rhs_b, step_b_out, p, 1)) return false;
        return true;
    }

    ensure_vec(buf_pcg_uz_, static_cast<std::size_t>(Q));
    double *u_z = buf_pcg_uz_.data();
    if (rhs_z) {
        PcgResult rz = pcg_solve(Q, rhs_z, u_z, hzz_mv, hzz_precond, pcg_ws_, cfg, nth, true);
        if (!rz.converged) return false;
    } else {
        std::fill_n(u_z, Q, 0.0);
    }

    if (p == 0) {
        if (step_z_out) std::copy_n(u_z, Q, step_z_out);
        return true;
    }

    if (!H_bb || !H_bz) return false;
    const std::size_t qp = static_cast<std::size_t>(Q) * static_cast<std::size_t>(p);
    const std::size_t pp = static_cast<std::size_t>(p) * static_cast<std::size_t>(p);
    ensure_vec(buf_pcg_rhs_, qp);
    double *Wb = Wb_out;
    if (!Wb) {
        ensure_vec(buf_pcg_Wb_, qp);
        Wb = buf_pcg_Wb_.data();
    }

    // Transpose H_bz (p x Q) -> H_zb (Q x p) into buf_pcg_rhs_
    Eigen::Map<const Eigen::MatrixXd> Hbz_map(H_bz, p, Q);
    Eigen::Map<Eigen::MatrixXd> Hzb_map(buf_pcg_rhs_.data(), Q, p);
    Hzb_map.noalias() = Hbz_map.transpose();

    PcgResult rwb = block_pcg_solve(Q, p, buf_pcg_rhs_.data(), Wb, hzz_mv, hzz_precond, pcg_ws_, cfg, nth, true);
    if (!rwb.converged) return false;

    ensure_vec(buf_S_, pp);
    ensure_vec(buf_Sinv_, pp);
    Eigen::Map<const Eigen::MatrixXd> Hbb_map(H_bb, p, p);
    Eigen::Map<const Eigen::MatrixXd> Wb_map(Wb, Q, p);
    Eigen::Map<Eigen::MatrixXd> S_map(buf_S_.data(), p, p);
    S_map.noalias() = Hbb_map - Hbz_map * Wb_map;

    if (!symmetrize_pcg_schur(buf_S_.data(), H_bb, p, cfg.rtol)) return false;
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
    if (llt_s.info() != Eigen::Success) return false;
    for (int i = 0; i < p; ++i) {
        const double dii = S_map(i, i);
        if (!std::isfinite(dii) || dii <= 0.0) return false;
    }

    if (S_inv_out) {
        Eigen::Map<Eigen::MatrixXd> Sinv_map(S_inv_out, p, p);
        Sinv_map.setIdentity();
        llt_s.solveInPlace(Sinv_map);
        for (std::size_t idx = 0; idx < pp; ++idx) {
            if (!std::isfinite(S_inv_out[idx])) return false;
        }
    }

    if ((rhs_b || rhs_z) && (step_b_out || step_z_out)) {
        ensure_vec(buf_rs_, static_cast<std::size_t>(p));
        ensure_vec(buf_sx_, static_cast<std::size_t>(p));
        Eigen::Map<const Eigen::VectorXd> uz_map(u_z, Q);
        Eigen::Map<Eigen::VectorXd> rs_map(buf_rs_.data(), p);
        Eigen::Map<Eigen::VectorXd> sb_map(step_b_out ? step_b_out : buf_sx_.data(), p);

        if (rhs_b) {
            rs_map.noalias() = Eigen::Map<const Eigen::VectorXd>(rhs_b, p) - Hbz_map * uz_map;
        } else {
            rs_map.noalias() = -(Hbz_map * uz_map);
        }
        sb_map = rs_map;
        llt_s.solveInPlace(sb_map);
        for (int i = 0; i < p; ++i) {
            if (!std::isfinite(sb_map[i])) return false;
        }
        if (step_z_out) {
            Eigen::Map<Eigen::VectorXd> sz_map(step_z_out, Q);
            sz_map.noalias() = uz_map - Wb_map * sb_map;
            if (!sz_map.allFinite()) return false;
        }
    }
    if (Wb_out) {
        for (std::size_t idx = 0; idx < qp; ++idx) {
            if (!std::isfinite(Wb_out[idx])) return false;
        }
    }
    return true;
}

template <typename MatVecFn, typename PrecondFn>
bool SchurSolver::solve_schur_pcg_scaled(
    int p, int Q,
    const double *H0_bb,
    const double *H0_bz,
    const double *d_diag,
    const double *rhs_b,
    const double *rhs_z,
    MatVecFn &&h0zz_mv,
    PrecondFn &&w_precond,
    double *step_b_out,
    double *step_z_out,
    double *S_inv_out,
    double *Wb_out,
    const PcgConfig &cfg,
    int nth
) {
    if (p < 0 || Q < 0 || (Q > 0 && !d_diag)) return false;
    if (step_z_out && Q > 0) std::fill_n(step_z_out, Q, 0.0);
    if (Wb_out && p > 0 && Q > 0) std::fill_n(Wb_out, static_cast<std::size_t>(Q) * static_cast<std::size_t>(p), 0.0);

    ensure_vec(buf_sd_, static_cast<std::size_t>(Q));
    int q_act = 0;
    for (int r = 0; r < Q; ++r) {
        if (!std::isfinite(d_diag[r])) return false;
        if (d_diag[r] > 0.0) {
            buf_sd_[static_cast<std::size_t>(r)] = std::sqrt(d_diag[r]);
            ++q_act;
        } else {
            buf_sd_[static_cast<std::size_t>(r)] = 0.0;
        }
    }
    if (q_act == 0) {
        if (p == 0) return true;
        if (!H0_bb) return false;
        if (S_inv_out && !solve_inv(H0_bb, S_inv_out, p)) return false;
        if (rhs_b && step_b_out && !solve_spd(H0_bb, rhs_b, step_b_out, p, 1)) return false;
        return true;
    }

    const double *sd = buf_sd_.data();
    ensure_vec(buf_pcg_in_, static_cast<std::size_t>(Q));
    ensure_vec(buf_pcg_out_, static_cast<std::size_t>(Q));
    double *tmp_in = buf_pcg_in_.data();
    double *tmp_out = buf_pcg_out_.data();

    auto w_mv = [&](const double *x, double *y) {
        for (int i = 0; i < Q; ++i) tmp_in[i] = sd[i] * x[i];
        h0zz_mv(tmp_in, tmp_out);
        for (int i = 0; i < Q; ++i) {
            y[i] = (sd[i] > 0.0) ? (x[i] + sd[i] * tmp_out[i]) : x[i];
        }
    };
    auto w_prec_masked = [&](const double *r_in, double *z_out) {
        w_precond(r_in, z_out);
        for (int i = 0; i < Q; ++i) {
            if (sd[i] <= 0.0) z_out[i] = 0.0;
        }
    };

    ensure_vec(buf_rhs_sc_, static_cast<std::size_t>(Q));
    ensure_vec(buf_pcg_uz_, static_cast<std::size_t>(Q));
    double *u_z = buf_pcg_uz_.data();
    if (rhs_z) {
        for (int i = 0; i < Q; ++i) buf_rhs_sc_[static_cast<std::size_t>(i)] = sd[i] * rhs_z[i];
        PcgResult rz = pcg_solve(Q, buf_rhs_sc_.data(), u_z, w_mv, w_prec_masked, pcg_ws_, cfg, nth, true);
        if (!rz.converged) return false;
    } else {
        std::fill_n(u_z, Q, 0.0);
    }

    if (p == 0) {
        if (step_z_out) {
            for (int i = 0; i < Q; ++i) step_z_out[i] = sd[i] * u_z[i];
        }
        return true;
    }

    if (!H0_bb || !H0_bz) return false;
    const std::size_t qp = static_cast<std::size_t>(Q) * static_cast<std::size_t>(p);
    const std::size_t pp = static_cast<std::size_t>(p) * static_cast<std::size_t>(p);
    ensure_vec(buf_Bsc_, qp);
    double *Wb_sc = Wb_out;
    if (!Wb_sc) {
        ensure_vec(buf_WBsc_, qp);
        Wb_sc = buf_WBsc_.data();
    }

    // B_sc (Q x p) = D^{1/2} * H0_zb
    for (int j = 0; j < p; ++j) {
        for (int i = 0; i < Q; ++i) {
            buf_Bsc_[static_cast<std::size_t>(i) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(j)] =
                sd[i] * H0_bz[static_cast<std::size_t>(j) + static_cast<std::size_t>(p) * static_cast<std::size_t>(i)];
        }
    }

    PcgResult rwb = block_pcg_solve(Q, p, buf_Bsc_.data(), Wb_sc, w_mv, w_prec_masked, pcg_ws_, cfg, nth, true);
    if (!rwb.converged) return false;

    ensure_vec(buf_S_, pp);
    ensure_vec(buf_Sinv_, pp);
    Eigen::Map<const Eigen::MatrixXd> Hbb_map(H0_bb, p, p);
    Eigen::Map<const Eigen::MatrixXd> Bsc_map(buf_Bsc_.data(), Q, p);
    Eigen::Map<const Eigen::MatrixXd> Wb_map(Wb_sc, Q, p);
    Eigen::Map<Eigen::MatrixXd> S_map(buf_S_.data(), p, p);
    S_map.noalias() = Hbb_map - Bsc_map.transpose() * Wb_map;

    if (!symmetrize_pcg_schur(buf_S_.data(), H0_bb, p, cfg.rtol)) return false;
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
    if (llt_s.info() != Eigen::Success) return false;
    for (int i = 0; i < p; ++i) {
        const double dii = S_map(i, i);
        if (!std::isfinite(dii) || dii <= 0.0) return false;
    }

    if (S_inv_out) {
        Eigen::Map<Eigen::MatrixXd> Sinv_map(S_inv_out, p, p);
        Sinv_map.setIdentity();
        llt_s.solveInPlace(Sinv_map);
        for (std::size_t idx = 0; idx < pp; ++idx) {
            if (!std::isfinite(S_inv_out[idx])) return false;
        }
    }

    if ((rhs_b || rhs_z) && (step_b_out || step_z_out)) {
        ensure_vec(buf_rs_, static_cast<std::size_t>(p));
        ensure_vec(buf_sx_, static_cast<std::size_t>(p));
        Eigen::Map<const Eigen::VectorXd> uz_map(u_z, Q);
        Eigen::Map<Eigen::VectorXd> rs_map(buf_rs_.data(), p);
        Eigen::Map<Eigen::VectorXd> sb_map(step_b_out ? step_b_out : buf_sx_.data(), p);

        if (rhs_b) {
            rs_map.noalias() = Eigen::Map<const Eigen::VectorXd>(rhs_b, p) - Bsc_map.transpose() * uz_map;
        } else {
            rs_map.noalias() = -(Bsc_map.transpose() * uz_map);
        }
        sb_map = rs_map;
        llt_s.solveInPlace(sb_map);
        for (int i = 0; i < p; ++i) {
            if (!std::isfinite(sb_map[i])) return false;
        }
        if (step_z_out) {
            for (int i = 0; i < Q; ++i) {
                double acc_z = u_z[i];
                for (int j = 0; j < p; ++j) {
                    acc_z -= Wb_sc[static_cast<std::size_t>(i) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(j)] * sb_map[j];
                }
                const double vz = sd[i] * acc_z;
                if (!std::isfinite(vz)) return false;
                step_z_out[i] = vz;
            }
        }
    }
    if (Wb_out) {
        // Convert Wb_sc (D^{1/2} H_zz^{-1} H_zb) -> Wb = D^{1/2} * Wb_sc = H_zz^{-1} H_zb
        for (int j = 0; j < p; ++j) {
            for (int i = 0; i < Q; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(j);
                Wb_out[idx] *= sd[i];
                if (!std::isfinite(Wb_out[idx])) return false;
            }
        }
    }
    return true;
}

} // namespace fhl
