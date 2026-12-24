#include "fhl_linalg_cpp.h"
#include "fhl_native_api_cpp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

inline void jm_check_pos(double val, const char *what, const char *fn) {
    if (!R_FINITE(val) || val <= 1e-10) {
        fhl::throw_error("%s: %s non-positive or non-finite (%g); variance component at boundary/degenerate", fn, what, val);
    }
}

inline void jm_check_denom(double val, const char *what, const char *fn) {
    if (!R_FINITE(val) || val <= 0.0) {
        fhl::throw_error("%s: %s denominator non-positive or non-finite (%g); REML/dispersion step degenerate", fn, what, val);
    }
}

struct JmLongBlock {
    int n1 = 0;
    int p1 = 0;
    int qq = 0;
    const double *y1 = nullptr;
    fhl::XZDesign xz1;
    bool is_diag_zz = true;
    Eigen::MatrixXd G_xx;       // p1 x p1
    Eigen::MatrixXd G_xz;       // p1 x qq
    std::vector<double> g_zz;   // length qq (when is_diag_zz)
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> G_zz_sp; // fallback when !is_diag_zz
    std::vector<double> rhs_x;  // p1
    std::vector<double> rhs_z;  // qq
    std::vector<double> mu1;    // n1
    std::vector<double> res1;   // n1

    void init(SEXP y1_s, SEXP X1_s, SEXP Z1_s, const char *fn) {
        if (!Rf_isMatrix(X1_s) || TYPEOF(X1_s) != REALSXP) {
            fhl::throw_error("X1 must be a numeric matrix in %s", fn);
        }
        n1 = Rf_nrows(X1_s);
        p1 = Rf_ncols(X1_s);
        if (n1 <= 0) {
            fhl::throw_error("X1 must have at least 1 row in %s", fn);
        }
        if (TYPEOF(y1_s) != REALSXP || Rf_length(y1_s) != n1) {
            fhl::throw_error("y1 length mismatch in %s (expected %d)", fn, n1);
        }
        y1 = REAL(y1_s);
        for (int r = 0; r < n1; ++r) {
            if (!R_FINITE(y1[r])) fhl::throw_error("y1 contains non-finite values in %s", fn);
        }
        xz1.init_from_sexp(X1_s, Z1_s, n1);
        qq = xz1.Q;
        if (qq <= 0) {
            fhl::throw_error("Random-effect dimension must be positive in %s", fn);
        }

        const fhl::XZDesignView v1 = xz1.view();
        is_diag_zz = true;
        for (int r = 0; r < n1; ++r) {
            if (v1.row_ptr[r + 1] - v1.row_ptr[r] > 1) {
                is_diag_zz = false;
                break;
            }
        }
        if (is_diag_zz) {
            g_zz.assign(static_cast<std::size_t>(qq), 0.0);
            for (int cz = 0; cz < qq; ++cz) {
                double s = 0.0;
                for (int t = v1.col_ptr[cz]; t < v1.col_ptr[cz + 1]; ++t) {
                    const double zv = v1.col_val[t];
                    s += zv * zv;
                }
                g_zz[static_cast<std::size_t>(cz)] = s;
            }
        } else {
            G_zz_sp = xz1.Z_csc.transpose() * xz1.Z_csc;
        }

        rhs_x.assign(static_cast<std::size_t>(std::max(1, p1)), 0.0);
        rhs_z.assign(static_cast<std::size_t>(qq), 0.0);
        mu1.assign(static_cast<std::size_t>(n1), 0.0);
        res1.assign(static_cast<std::size_t>(n1), 0.0);

        if (p1 > 0) {
            Eigen::Map<const Eigen::MatrixXd> X1_map(v1.X, n1, p1);
            Eigen::Map<const Eigen::VectorXd> y1_map(y1, n1);
            G_xx.resize(p1, p1);
            G_xx.setZero();
            G_xx.selfadjointView<Eigen::Lower>().rankUpdate(X1_map.transpose());
            G_xx.triangularView<Eigen::StrictlyUpper>() = G_xx.triangularView<Eigen::StrictlyLower>().transpose();

            G_xz.resize(p1, qq);
            G_xz.setZero();
            for (int cz = 0; cz < qq; ++cz) {
                for (int t = v1.col_ptr[cz]; t < v1.col_ptr[cz + 1]; ++t) {
                    const int r = v1.row_idx[t];
                    const double zv = v1.col_val[t];
                    for (int j = 0; j < p1; ++j) {
                        G_xz(j, cz) += v1.X[r + static_cast<std::size_t>(n1) * static_cast<std::size_t>(j)] * zv;
                    }
                }
            }
            Eigen::Map<Eigen::VectorXd>(rhs_x.data(), p1).noalias() = X1_map.transpose() * y1_map;
        } else {
            G_xx.resize(0, 0);
            G_xz.resize(0, qq);
        }
        fhl::z_tmv(v1, y1, rhs_z.data());
    }

    void z_mv_add_x(const double *beta_1, const double *v_h0, double *out_mu1) const {
        const fhl::XZDesignView v1 = xz1.view();
        fhl::z_mv(v1, v_h0, out_mu1);
        if (p1 > 0) {
            Eigen::Map<const Eigen::MatrixXd> X1_map(v1.X, n1, p1);
            Eigen::Map<const Eigen::VectorXd> b1_map(beta_1, p1);
            Eigen::Map<Eigen::VectorXd>(out_mu1, n1).noalias() += X1_map * b1_map;
        }
    }
};

struct JmSurvBlock {
    fhl::XZDesign xz;
    fhl::RiskSetView risk{};
    int n = 0;
    int p = 0;
    int qq = 0;
    int idx2 = 0;
    const double *del = nullptr;
    const double *di = nullptr;

    std::vector<double> beta_h;
    std::vector<double> zv_vec;
    std::vector<double> muh;
    std::vector<double> Wi_vec;
    std::vector<double> denom;
    std::vector<double> cla0;
    std::vector<double> Adi_vec;
    std::vector<double> Bi_vec;
    std::vector<double> adj_zz;
    std::vector<double> w_muh;
    std::vector<double> tmp_m;
    std::vector<double> tmp_n;
    std::vector<double> rhs_z_tmp;
    std::vector<double> d_eta_buf;
    std::vector<double> dw_buf;
    std::vector<double> db_buf;
    std::vector<double> da_buf;
    std::vector<double> dR_buf;
    std::vector<double> d_eta_2;
    std::vector<double> dw_2;
    std::vector<double> db_2;
    std::vector<double> da_2;
    std::vector<double> Wzv_buf;
    std::vector<double> d0_z;
    std::vector<double> da_zero;

    Eigen::MatrixXd H_bb; // p x p
    Eigen::MatrixXd H_bz; // p x qq
    Eigen::MatrixXd Pbb_buf; // p x p
    Eigen::MatrixXd Pbz_buf; // p x qq

    void init(
        SEXP del_s, SEXP X_s, SEXP Z_s,
        SEXP di_s, SEXP Mi_s, SEXP idx2_s,
        SEXP beta_h0_s, int qq_expected,
        const char *label
    ) {
        if (!Rf_isMatrix(X_s) || TYPEOF(X_s) != REALSXP) {
            fhl::throw_error("X must be a numeric matrix in %s", label);
        }
        n = Rf_nrows(X_s);
        p = Rf_ncols(X_s);
        if (n <= 0 || p < 0) {
            fhl::throw_error("Invalid X dimensions in %s", label);
        }
        if (TYPEOF(del_s) != REALSXP || Rf_length(del_s) != n) {
            fhl::throw_error("del length mismatch in %s (expected %d)", label, n);
        }
        if (Rf_length(idx2_s) != 1) {
            fhl::throw_error("idx2 must be a positive integer in %s", label);
        }
        idx2 = Rf_asInteger(idx2_s);
        if (idx2 == NA_INTEGER || idx2 <= 0) {
            fhl::throw_error("idx2 must be a positive integer in %s", label);
        }
        if (TYPEOF(di_s) != REALSXP || Rf_length(di_s) != idx2) {
            fhl::throw_error("di length mismatch in %s (expected %d)", label, idx2);
        }
        if (TYPEOF(beta_h0_s) != REALSXP || Rf_length(beta_h0_s) != p) {
            fhl::throw_error("beta_h0 length mismatch in %s (expected %d)", label, p);
        }

        xz.init_from_sexp(X_s, Z_s, n);
        qq = xz.Q;
        if (qq <= 0) {
            fhl::throw_error("Random-effect dimension must be positive in %s", label);
        }
        if (qq_expected >= 0 && qq != qq_expected) {
            fhl::throw_error("Random-effect dimension mismatch in %s (%d vs %d)", label, qq, qq_expected);
        }
        fhl::unpack_risk(Mi_s, risk);
        if (risk.n != n || risk.m != idx2) {
            fhl::throw_error("Risk-set dimensions (%d x %d) mismatch (%d x %d) in %s",
                     risk.n, risk.m, n, idx2, label);
        }

        del = REAL(del_s);
        di = REAL(di_s);
        for (int r = 0; r < n; ++r) {
            if (!R_FINITE(del[r])) fhl::throw_error("del contains non-finite values in %s", label);
        }
        for (int k = 0; k < idx2; ++k) {
            if (!R_FINITE(di[k]) || di[k] <= 0.0) fhl::throw_error("di must be positive finite in %s", label);
        }
        beta_h.assign(static_cast<std::size_t>(std::max(1, p)), 0.0);
        if (p > 0) {
            const double *bp = REAL(beta_h0_s);
            for (int j = 0; j < p; ++j) {
                if (!R_FINITE(bp[j])) fhl::throw_error("beta_h0 contains non-finite values in %s", label);
            }
            std::copy_n(bp, p, beta_h.data());
        }

        zv_vec.resize(static_cast<std::size_t>(n));
        muh.resize(static_cast<std::size_t>(n));
        Wi_vec.resize(static_cast<std::size_t>(n));
        denom.resize(static_cast<std::size_t>(idx2));
        cla0.resize(static_cast<std::size_t>(idx2));
        Adi_vec.resize(static_cast<std::size_t>(idx2));
        Bi_vec.resize(static_cast<std::size_t>(n));
        adj_zz.resize(static_cast<std::size_t>(n));
        w_muh.resize(static_cast<std::size_t>(n));
        tmp_m.resize(static_cast<std::size_t>(idx2));
        tmp_n.resize(static_cast<std::size_t>(n));
        rhs_z_tmp.resize(static_cast<std::size_t>(qq));
        d_eta_buf.resize(static_cast<std::size_t>(n));
        dw_buf.resize(static_cast<std::size_t>(n));
        db_buf.resize(static_cast<std::size_t>(n));
        da_buf.resize(static_cast<std::size_t>(idx2));
        dR_buf.resize(static_cast<std::size_t>(idx2));
        d_eta_2.resize(static_cast<std::size_t>(n));
        dw_2.resize(static_cast<std::size_t>(n));
        db_2.resize(static_cast<std::size_t>(n));
        da_2.resize(static_cast<std::size_t>(idx2));
        Wzv_buf.resize(static_cast<std::size_t>(n));
        d0_z.resize(static_cast<std::size_t>(qq));
        da_zero.assign(static_cast<std::size_t>(idx2), 0.0);

        H_bb.resize(p, p);
        H_bz.resize(p, qq);
        Pbb_buf.resize(p, p);
        Pbz_buf.resize(p, qq);
    }

    void prepare_step(
        const double *v_h0,
        double rho,
        double *rhs_x_out,
        double *rhs_z_accum,
        bool need_d0_z,
        fhl::RiskWorkspace &risk_ws,
        fhl::GramWorkspace &gram_ws
    ) {
        const fhl::XZDesignView xzv = xz.view();
        fhl::z_mv(xzv, v_h0, zv_vec.data());

        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(xzv.X, n, p);
            Eigen::Map<const Eigen::VectorXd> bh_map(beta_h.data(), p);
            Eigen::Map<Eigen::VectorXd>(muh.data(), n).noalias() = X_map * bh_map;
        } else {
            std::fill_n(muh.data(), n, 0.0);
        }
        for (int r = 0; r < n; ++r) {
            muh[static_cast<std::size_t>(r)] += rho * zv_vec[static_cast<std::size_t>(r)];
            const double wi = std::exp(muh[static_cast<std::size_t>(r)]);
            if (!R_FINITE(wi)) {
                fhl::throw_error("survival linear predictor overflowed (non-finite exp(eta) in joint model)");
            }
            Wi_vec[static_cast<std::size_t>(r)] = wi;
        }

        fhl::risk_backward(risk, Wi_vec.data(), denom.data(), risk_ws);
        for (int k = 0; k < idx2; ++k) {
            const double dk = denom[static_cast<std::size_t>(k)];
            if (!R_FINITE(dk) || dk <= 0.0) {
                fhl::throw_error("risk-set denominator degenerate in joint model");
            }
            const double c_k = di[k] / dk;
            cla0[static_cast<std::size_t>(k)] = c_k;
            Adi_vec[static_cast<std::size_t>(k)] = (c_k * c_k) / di[k];
        }
        fhl::risk_forward(risk, cla0.data(), Bi_vec.data(), risk_ws);

        if (p > 0) {
            fhl::build_x_blocks(xzv, risk, Wi_vec.data(), Bi_vec.data(), Adi_vec.data(),
                                H_bb.data(), H_bz.data(), gram_ws);
        }

        if (need_d0_z) {
            for (int r = 0; r < n; ++r) {
                tmp_n[static_cast<std::size_t>(r)] = Wi_vec[static_cast<std::size_t>(r)] * Bi_vec[static_cast<std::size_t>(r)];
            }
            for (int cz = 0; cz < qq; ++cz) {
                double s = 0.0;
                for (int t = xzv.col_ptr[cz]; t < xzv.col_ptr[cz + 1]; ++t) {
                    const double zv = xzv.col_val[t];
                    s += tmp_n[static_cast<std::size_t>(xzv.row_idx[t])] * (zv * zv);
                }
                d0_z[static_cast<std::size_t>(cz)] = s;
            }
        }

        for (int r = 0; r < n; ++r) w_muh[static_cast<std::size_t>(r)] = Wi_vec[static_cast<std::size_t>(r)] * muh[static_cast<std::size_t>(r)];
        fhl::risk_backward(risk, w_muh.data(), tmp_m.data(), risk_ws);
        for (int k = 0; k < idx2; ++k) tmp_m[static_cast<std::size_t>(k)] *= Adi_vec[static_cast<std::size_t>(k)];
        fhl::risk_forward(risk, tmp_m.data(), tmp_n.data(), risk_ws);
        for (int r = 0; r < n; ++r) {
            const double wb = Wi_vec[static_cast<std::size_t>(r)] * Bi_vec[static_cast<std::size_t>(r)];
            const double w2_muh = wb * muh[static_cast<std::size_t>(r)] - Wi_vec[static_cast<std::size_t>(r)] * tmp_n[static_cast<std::size_t>(r)];
            adj_zz[static_cast<std::size_t>(r)] = w2_muh + (del[r] - wb);
        }

        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(xzv.X, n, p);
            Eigen::Map<const Eigen::VectorXd> adj_map(adj_zz.data(), n);
            Eigen::Map<Eigen::VectorXd>(rhs_x_out, p).noalias() = X_map.transpose() * adj_map;
        }
        fhl::z_tmv(xzv, adj_zz.data(), rhs_z_tmp.data());
        for (int j = 0; j < qq; ++j) {
            rhs_z_accum[j] += rho * rhs_z_tmp[static_cast<std::size_t>(j)];
        }
    }

    void W_mv(const double *vec_n, double *out_n, fhl::RiskWorkspace &risk_ws) {
        for (int r = 0; r < n; ++r) w_muh[static_cast<std::size_t>(r)] = Wi_vec[static_cast<std::size_t>(r)] * vec_n[r];
        fhl::risk_backward(risk, w_muh.data(), tmp_m.data(), risk_ws);
        for (int k = 0; k < idx2; ++k) tmp_m[static_cast<std::size_t>(k)] *= Adi_vec[static_cast<std::size_t>(k)];
        fhl::risk_forward(risk, tmp_m.data(), tmp_n.data(), risk_ws);
        for (int r = 0; r < n; ++r) {
            out_n[r] = Wi_vec[static_cast<std::size_t>(r)] * (Bi_vec[static_cast<std::size_t>(r)] * vec_n[r] - tmp_n[static_cast<std::size_t>(r)]);
        }
    }

    void build_deta_derivs(
        const double *d_eta, double *dw_out, double *db_out, double *da_out,
        fhl::RiskWorkspace &risk_ws
    ) {
        for (int r = 0; r < n; ++r) dw_out[r] = Wi_vec[static_cast<std::size_t>(r)] * d_eta[r];
        fhl::risk_backward(risk, dw_out, dR_buf.data(), risk_ws);
        for (int k = 0; k < idx2; ++k) {
            const double dc = -cla0[static_cast<std::size_t>(k)] * (dR_buf[static_cast<std::size_t>(k)] / denom[static_cast<std::size_t>(k)]);
            dR_buf[static_cast<std::size_t>(k)] = dc;
            da_out[k] = (2.0 * cla0[static_cast<std::size_t>(k)] / di[k]) * dc;
        }
        fhl::risk_forward(risk, dR_buf.data(), db_out, risk_ws);
    }

    void build_deta_from_dtau(
        const double *dtau_b, const double *dtau_z, double rho_s,
        double *d_eta_out, const double *extra_n = nullptr
    ) const {
        const fhl::XZDesignView xzv = xz.view();
        fhl::z_mv(xzv, dtau_z, d_eta_out);
        for (int r = 0; r < n; ++r) d_eta_out[r] *= rho_s;
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(xzv.X, n, p);
            Eigen::Map<const Eigen::VectorXd> db_map(dtau_b, p);
            Eigen::Map<Eigen::VectorXd>(d_eta_out, n).noalias() += X_map * db_map;
        }
        if (extra_n) {
            for (int r = 0; r < n; ++r) d_eta_out[r] += extra_n[r];
        }
    }
};

struct JmWorkspace {
    fhl::RiskWorkspace risk_ws;
    fhl::GramWorkspace gram_ws;
    fhl::SchurSolver solver;

    Eigen::MatrixXd H_bb;  // pp x pp
    Eigen::MatrixXd H_bz;  // pp x qq
    Eigen::MatrixXd S_inv; // pp x pp
    Eigen::MatrixXd P_bz;  // pp x qq
    Eigen::MatrixXd Wu;    // qq x (pp + 1)
    Eigen::MatrixXd S_mat; // pp x pp
    Eigen::MatrixXd WbL;   // qq x pp

    std::vector<double> rhs_jm;
    std::vector<double> beta_vv;
    std::vector<double> old_beta_vv;
    std::vector<double> old_v_h0;
    std::vector<double> old_beta_h;
    std::vector<double> v_h0;
    std::vector<double> d2h_buf;
    std::vector<double> dtau_buf;
    std::vector<double> d2h_a_buf;
    std::vector<double> dtau_a_buf;
    std::vector<double> d_prec;
    std::vector<double> mv_tmp;
    std::vector<double> work_inv;
    std::vector<double> pcg_S_inv;
    std::vector<double> step_b_tmp;
    std::vector<double> dot_block_buf;

    void init(int pp, int qq, bool exact_deriv) {
        const int r_tot = pp + qq;
        H_bb.resize(pp, pp);
        H_bz.resize(pp, qq);
        S_inv.resize(pp, pp);
        P_bz.resize(pp, qq);
        Wu.resize(qq, pp + 1);
        S_mat.resize(pp, pp);
        WbL.resize(qq, pp);

        rhs_jm.resize(static_cast<std::size_t>(r_tot));
        beta_vv.resize(static_cast<std::size_t>(r_tot));
        old_beta_vv.assign(static_cast<std::size_t>(r_tot), 0.0);
        old_v_h0.resize(static_cast<std::size_t>(qq));
        old_beta_h.resize(static_cast<std::size_t>(std::max(1, pp)));
        v_h0.resize(static_cast<std::size_t>(qq));
        d_prec.resize(static_cast<std::size_t>(qq));
        mv_tmp.resize(static_cast<std::size_t>(qq));
        const std::size_t sp_max = static_cast<std::size_t>(std::max(1, pp));
        pcg_S_inv.resize(fhl::checked_mul_size(sp_max, sp_max, "JmWorkspace::init"));
        step_b_tmp.resize(static_cast<std::size_t>(std::max(1, pp)));
        if (exact_deriv) {
            d2h_buf.resize(static_cast<std::size_t>(r_tot));
            dtau_buf.resize(static_cast<std::size_t>(r_tot));
            d2h_a_buf.resize(static_cast<std::size_t>(r_tot));
            dtau_a_buf.resize(static_cast<std::size_t>(r_tot));
        }
    }

    void assemble_x_blocks(
        const JmLongBlock *long_blk,
        JmSurvBlock *const *surv_list,
        const int *p_offs,
        const double *rhos,
        int n_surv,
        double inv_phi,
        int pp
    ) {
        H_bb.setZero();
        H_bz.setZero();
        if (long_blk && long_blk->p1 > 0) {
            const int p1 = long_blk->p1;
            H_bb.topLeftCorner(p1, p1).noalias() += inv_phi * long_blk->G_xx;
            H_bz.topRows(p1).noalias() += inv_phi * long_blk->G_xz;
        }
        for (int s = 0; s < n_surv; ++s) {
            const JmSurvBlock *sb = surv_list[s];
            const int ps = sb->p;
            const int po = p_offs[s];
            if (ps > 0) {
                H_bb.block(po, po, ps, ps).noalias() += sb->H_bb;
                H_bz.block(po, 0, ps, sb->qq).noalias() += rhos[s] * sb->H_bz;
            }
        }
        (void)pp;
    }

    void assemble_hzz_1buf(
        const JmLongBlock *long_blk,
        JmSurvBlock *const *surv_list,
        const double *rhos,
        int n_surv,
        double inv_phi,
        double inv_alpha,
        int qq
    ) {
        Eigen::MatrixXd &buf = solver.schur_buffer(qq);
        const fhl::XZDesignView xz0 = surv_list[0]->xz.view();
        fhl::gram0(xz0, false, surv_list[0]->risk,
                   surv_list[0]->Wi_vec.data(), surv_list[0]->Bi_vec.data(),
                   surv_list[0]->Adi_vec.data(), buf.data(), gram_ws);
        const double r0_sq = rhos[0] * rhos[0];
        if (r0_sq != 1.0) buf *= r0_sq;

        if (n_surv >= 2) {
            const fhl::XZDesignView xz1 = surv_list[1]->xz.view();
            fhl::gram0_zz_accum(xz1, surv_list[1]->risk,
                                surv_list[1]->Wi_vec.data(), surv_list[1]->Bi_vec.data(),
                                surv_list[1]->Adi_vec.data(), rhos[1] * rhos[1],
                                buf.data(), gram_ws);
        }
        if (long_blk) {
            if (long_blk->is_diag_zz) {
                for (int j = 0; j < qq; ++j) {
                    buf(j, j) += inv_phi * long_blk->g_zz[static_cast<std::size_t>(j)];
                }
            } else {
                for (int c = 0; c < long_blk->G_zz_sp.outerSize(); ++c) {
                    for (Eigen::SparseMatrix<double, Eigen::ColMajor, int>::InnerIterator it(long_blk->G_zz_sp, c); it; ++it) {
                        buf(it.row(), it.col()) += inv_phi * it.value();
                    }
                }
            }
        }
        for (int j = 0; j < qq; ++j) {
            buf(j, j) += inv_alpha;
        }
    }

    bool solve_step_schur_1buf(
        const JmLongBlock *long_blk,
        JmSurvBlock *const *surv_list,
        const double *rhos,
        int n_surv,
        double inv_phi,
        double inv_alpha,
        int pp, int qq,
        const double *rhs_b,
        const double *rhs_z,
        double *out_b,
        double *out_z,
        double *S_inv_out = nullptr
    ) {
        assemble_hzz_1buf(long_blk, surv_list, rhos, n_surv, inv_phi, inv_alpha, qq);
        Eigen::MatrixXd &buf = solver.schur_buffer(qq);
        if (!fhl::SchurSolver::chol_inplace(buf)) return false;

        const bool have_rhs_z = (rhs_z != nullptr);
        const int ncols = pp + (have_rhs_z ? 1 : 0);
        if (ncols > 0) {
            if (pp > 0) {
                Wu.leftCols(pp).noalias() = H_bz.transpose();
            }
            if (have_rhs_z) {
                Wu.col(pp) = Eigen::Map<const Eigen::VectorXd>(rhs_z, qq);
            }
            auto Wu_sub = Wu.leftCols(ncols);
            fhl::SchurSolver::llt_solve_from_lower(buf, Wu_sub);
            if (!Wu_sub.allFinite()) return false;
        }

        if (pp > 0) {
            S_mat.noalias() = H_bb - H_bz * Wu.leftCols(pp);
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_mat);
            if (llt_s.info() != Eigen::Success) return false;
            for (int i = 0; i < pp; ++i) {
                if (!std::isfinite(S_mat(i, i)) || S_mat(i, i) <= 0.0) return false;
            }
            if (S_inv_out) {
                Eigen::Map<Eigen::MatrixXd> Si_map(S_inv_out, pp, pp);
                Si_map.setIdentity();
                llt_s.solveInPlace(Si_map);
                if (!Si_map.allFinite()) return false;
            }
            if (rhs_b && (out_b || out_z)) {
                Eigen::Map<Eigen::VectorXd> ob_map(out_b ? out_b : step_b_tmp.data(), pp);
                ob_map = Eigen::Map<const Eigen::VectorXd>(rhs_b, pp);
                if (have_rhs_z) {
                    ob_map.noalias() -= H_bz * Wu.col(pp);
                }
                llt_s.solveInPlace(ob_map);
                if (!ob_map.allFinite()) return false;
                if (out_z) {
                    Eigen::Map<Eigen::VectorXd> oz_map(out_z, qq);
                    if (have_rhs_z) {
                        oz_map.noalias() = Wu.col(pp) - Wu.leftCols(pp) * ob_map;
                    } else {
                        oz_map.noalias() = -(Wu.leftCols(pp) * ob_map);
                    }
                }
            }
        } else if (out_z) {
            if (have_rhs_z) {
                std::copy_n(Wu.col(0).data(), qq, out_z);
            } else {
                std::fill_n(out_z, qq, 0.0);
            }
        }
        return true;
    }

    bool solve_step_dispatch(
        const JmLongBlock *long_blk,
        JmSurvBlock *const *surv_list,
        const double *rhos,
        int n_surv,
        double inv_phi,
        double inv_alpha,
        int pp, int qq,
        const double *rhs_b,
        const double *rhs_z,
        double *out_b,
        double *out_z,
        double *S_inv_out = nullptr
    ) {
        if (qq <= 2000) {
            return solve_step_schur_1buf(long_blk, surv_list, rhos, n_surv, inv_phi, inv_alpha,
                                         pp, qq, rhs_b, rhs_z, out_b, out_z, S_inv_out);
        }

        // Tier-L (qq > 2000): matrix-free deterministic PCG with diagonal preconditioner
        for (int j = 0; j < qq; ++j) {
            double d = inv_alpha;
            if (long_blk) {
                d += inv_phi * (long_blk->is_diag_zz
                    ? long_blk->g_zz[static_cast<std::size_t>(j)]
                    : long_blk->G_zz_sp.coeff(j, j));
            }
            for (int s = 0; s < n_surv; ++s) {
                d += (rhos[s] * rhos[s]) * surv_list[s]->d0_z[static_cast<std::size_t>(j)];
            }
            d_prec[static_cast<std::size_t>(j)] = (d > 1e-14) ? (1.0 / d) : 1.0;
        }

        auto hzz_mv = [&](const double *v_in, double *y_out) {
            const fhl::XZDesignView xz0 = surv_list[0]->xz.view();
            fhl::h0zz_mv(xz0, surv_list[0]->risk,
                         surv_list[0]->Wi_vec.data(), surv_list[0]->Bi_vec.data(),
                         surv_list[0]->Adi_vec.data(), v_in, y_out, gram_ws);
            const double r0_sq = rhos[0] * rhos[0];
            if (r0_sq != 1.0) {
                for (int j = 0; j < qq; ++j) y_out[j] *= r0_sq;
            }
            if (n_surv >= 2) {
                const fhl::XZDesignView xz1 = surv_list[1]->xz.view();
                fhl::h0zz_mv(xz1, surv_list[1]->risk,
                             surv_list[1]->Wi_vec.data(), surv_list[1]->Bi_vec.data(),
                             surv_list[1]->Adi_vec.data(), v_in, mv_tmp.data(), gram_ws);
                const double r1_sq = rhos[1] * rhos[1];
                for (int j = 0; j < qq; ++j) y_out[j] += r1_sq * mv_tmp[static_cast<std::size_t>(j)];
            }
            if (long_blk) {
                if (long_blk->is_diag_zz) {
                    for (int j = 0; j < qq; ++j) {
                        y_out[j] += inv_phi * long_blk->g_zz[static_cast<std::size_t>(j)] * v_in[j];
                    }
                } else {
                    Eigen::Map<const Eigen::VectorXd> vm(v_in, qq);
                    Eigen::Map<Eigen::VectorXd>(y_out, qq).noalias() += inv_phi * (long_blk->G_zz_sp * vm);
                }
            }
            for (int j = 0; j < qq; ++j) y_out[j] += inv_alpha * v_in[j];
        };

        auto hzz_prec = [&](const double *r_in, double *z_out) {
            for (int j = 0; j < qq; ++j) {
                z_out[j] = d_prec[static_cast<std::size_t>(j)] * r_in[j];
            }
        };

        const int nth = fhl::fhl_omp_threads();
        const fhl::PcgConfig cfg{800, 1e-12, 1e-14};
        const bool ok = solver.solve_schur_pcg(
            pp, qq, H_bb.data(), H_bz.data(), rhs_b, rhs_z,
            hzz_mv, hzz_prec, out_b, out_z, S_inv_out, nullptr, cfg, nth
        );
        if (ok) return true;
        return solve_step_schur_1buf(long_blk, surv_list, rhos, n_surv, inv_phi, inv_alpha,
                                     pp, qq, rhs_b, rhs_z, out_b, out_z, S_inv_out);
    }

    bool factor_outer(
        const JmLongBlock *long_blk,
        JmSurvBlock *const *surv_list,
        const double *rhos,
        int n_surv,
        double inv_phi,
        double inv_alpha,
        int pp, int qq,
        const double *rhs_b,
        const double *rhs_z,
        double *out_b,
        double *out_z,
        double *logdet_out
    ) {
        assemble_hzz_1buf(long_blk, surv_list, rhos, n_surv, inv_phi, inv_alpha, qq);
        Eigen::MatrixXd &buf = solver.schur_buffer(qq);
        if (!fhl::SchurSolver::chol_inplace(buf)) return false;

        double logdet_zz = 0.0;
        for (int i = 0; i < qq; ++i) {
            logdet_zz += std::log(buf(i, i));
        }
        logdet_zz *= 2.0;

        const bool have_rhs = (rhs_z != nullptr && (out_b != nullptr || out_z != nullptr));
        const int ncols_wu = pp + (have_rhs ? 1 : 0);
        if (ncols_wu > 0) {
            if (pp > 0) Wu.leftCols(pp).noalias() = H_bz.transpose();
            if (have_rhs) Wu.col(pp) = Eigen::Map<const Eigen::VectorXd>(rhs_z, qq);
            auto Wu_sub = Wu.leftCols(ncols_wu);
            fhl::SchurSolver::llt_solve_from_lower(buf, Wu_sub);
            if (!Wu_sub.allFinite()) return false;
        }

        double logdet_S = 0.0;
        if (pp > 0) {
            S_mat.noalias() = H_bb - H_bz * Wu.leftCols(pp);
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_mat);
            if (llt_s.info() != Eigen::Success) return false;
            for (int i = 0; i < pp; ++i) {
                const double dii = S_mat(i, i);
                if (!std::isfinite(dii) || dii <= 0.0) return false;
                logdet_S += std::log(dii);
            }
            logdet_S *= 2.0;

            S_inv.setIdentity();
            llt_s.solveInPlace(S_inv);
            if (!S_inv.allFinite()) return false;

            if (have_rhs && out_b) {
                Eigen::Map<Eigen::VectorXd> ob_map(out_b, pp);
                ob_map = Eigen::Map<const Eigen::VectorXd>(rhs_b, pp) - H_bz * Wu.col(pp);
                ob_map = S_inv * ob_map;
                if (out_z) {
                    Eigen::Map<Eigen::VectorXd>(out_z, qq).noalias() = Wu.col(pp) - Wu.leftCols(pp) * ob_map;
                }
            }
            P_bz.noalias() = -S_inv * Wu.leftCols(pp).transpose();
        } else {
            if (have_rhs && out_z) std::copy_n(Wu.col(0).data(), qq, out_z);
        }

        if (logdet_out) {
            const double ld = logdet_zz + logdet_S;
            if (!std::isfinite(ld)) return false;
            *logdet_out = ld;
        }

        if (!fhl::SchurSolver::invert_lower_chol_inplace(buf, qq, work_inv)) return false;

        if (pp > 0) {
            S_mat = S_inv;
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_sinv(S_mat);
            if (llt_sinv.info() != Eigen::Success) return false;
            WbL.noalias() = Wu.leftCols(pp) * S_mat.triangularView<Eigen::Lower>();
            buf.selfadjointView<Eigen::Lower>().rankUpdate(WbL, 1.0);
        }
        buf.triangularView<Eigen::StrictlyUpper>() = buf.triangularView<Eigen::StrictlyLower>().transpose();
        return buf.allFinite();
    }

    void solve_factored(int pp, int qq, const double *rhs_in, double *out) {
        const Eigen::MatrixXd &Hzz_inv = solver.schur_buffer(qq);
        Eigen::Map<const Eigen::VectorXd> rz_map(rhs_in + pp, qq);
        Eigen::Map<Eigen::VectorXd> oz_map(out + pp, qq);
        oz_map.noalias() = Hzz_inv * rz_map;
        if (pp > 0) {
            Eigen::Map<const Eigen::VectorXd> rb_map(rhs_in, pp);
            Eigen::Map<Eigen::VectorXd> ob_map(out, pp);
            ob_map.noalias() = S_inv * rb_map + P_bz * rz_map;
            oz_map.noalias() += P_bz.transpose() * rb_map;
        }
    }

    double surv_rho_update(
        JmSurvBlock *blk,
        const double *v_h0_ptr,
        int p_off,
        int pp,
        double rho
    ) {
        const fhl::XZDesignView xzv = blk->xz.view();
        const int n = blk->n;
        const int p = blk->p;
        const int qq = blk->qq;

        fhl::z_mv(xzv, v_h0_ptr, blk->zv_vec.data());

        // tr_Hda = 2 * tr(H_inv_{zp} * H_pz_raw) + 2 * rho * tr(H^{ZZ} * G_{s, zz})
        fhl::DoubleDouble tr_hda{};
        if (p > 0) {
            // tr(P_bz_s * blk->H_bz^T) = sum(P_bz_s .* blk->H_bz)
            for (int c = 0; c < qq; ++c) {
                for (int r = 0; r < p; ++r) {
                    tr_hda.add(2.0 * P_bz(p_off + r, c) * blk->H_bz(r, c));
                }
            }
        }

        // tr(H^{ZZ} * G_{s, zz}) via exact gram1 identity G1(0.5w, 0.5b, 0) == G0(w, b, a)
        for (int r = 0; r < n; ++r) {
            blk->dw_buf[static_cast<std::size_t>(r)] = 0.5 * blk->Wi_vec[static_cast<std::size_t>(r)];
            blk->db_buf[static_cast<std::size_t>(r)] = 0.5 * blk->Bi_vec[static_cast<std::size_t>(r)];
        }
        const double *dw_p = blk->dw_buf.data();
        const double *db_p = blk->db_buf.data();
        const double *da_p = blk->da_zero.data();
        double tr_zz = 0.0;
        const Eigen::MatrixXd &Hzz_inv = solver.schur_buffer(qq);
        fhl::gram1_trace_batch(xzv, false, blk->risk, Hzz_inv.data(),
                               blk->Wi_vec.data(), blk->Bi_vec.data(), blk->Adi_vec.data(),
                               1, &dw_p, &db_p, &da_p, &tr_zz, gram_ws);
        tr_hda.add(2.0 * rho * tr_zz);

        fhl::DoubleDouble dhdrho{}, d2hdrho2{};
        for (int r = 0; r < n; ++r) {
            const double zv = blk->zv_vec[static_cast<std::size_t>(r)];
            const double wb = blk->Wi_vec[static_cast<std::size_t>(r)] * blk->Bi_vec[static_cast<std::size_t>(r)];
            dhdrho.add((blk->del[r] - wb) * zv);
            d2hdrho2.add((zv * zv) * wb);
        }
        const double dh_val = dhdrho.to_double() - 0.5 * tr_hda.to_double();
        const double d2h_val = d2hdrho2.to_double();
        if (!R_FINITE(d2h_val) || d2h_val <= 0.0) {
            fhl::throw_error("association update degenerate: d2h/drho2 = %g (zero frailty variance / identical clusters)", d2h_val);
        }
        const double rho_new = rho + dh_val / d2h_val;
        if (!R_FINITE(rho_new) || std::abs(rho_new) > 1e3) {
            fhl::throw_error("association parameter diverged (rho = %g); joint model not identifiable on these data", rho_new);
        }
        (void)pp;
        return rho_new;
    }

    double surv_deta_trace_k(
        JmSurvBlock *const *surv_list,
        const int *p_offs,
        const double *rhos,
        int n_surv,
        int pp, int qq,
        const double *const *dtau_list, // K entries of length r_tot
        int K,
        int extra_k_idx,
        const double *extra_k_vec,
        double *tr_out
    ) {
        std::fill_n(tr_out, K, 0.0);
        const Eigen::MatrixXd &Hzz_inv = solver.schur_buffer(qq);

        for (int s = 0; s < n_surv; ++s) {
            JmSurvBlock *bs = surv_list[s];
            const fhl::XZDesignView xzv = bs->xz.view();
            const int ps = bs->p;
            const int po = p_offs[s];

            const double *dw_ptrs[2] = {nullptr, nullptr};
            const double *db_ptrs[2] = {nullptr, nullptr};
            const double *da_ptrs[2] = {nullptr, nullptr};

            for (int kk = 0; kk < K; ++kk) {
                double *d_eta = (kk == 0) ? bs->d_eta_buf.data() : bs->d_eta_2.data();
                double *dw = (kk == 0) ? bs->dw_buf.data() : bs->dw_2.data();
                double *db = (kk == 0) ? bs->db_buf.data() : bs->db_2.data();
                double *da = (kk == 0) ? bs->da_buf.data() : bs->da_2.data();
                const double *extra = (s == extra_k_idx && kk == 0) ? extra_k_vec : nullptr;
                bs->build_deta_from_dtau(dtau_list[kk] + po, dtau_list[kk] + pp, rhos[s], d_eta, extra);
                bs->build_deta_derivs(d_eta, dw, db, da, risk_ws);
                dw_ptrs[kk] = dw;
                db_ptrs[kk] = db;
                da_ptrs[kk] = da;
            }

            double tr_zz[2] = {0.0, 0.0};
            fhl::gram1_trace_batch(xzv, false, bs->risk, Hzz_inv.data(),
                                   bs->Wi_vec.data(), bs->Bi_vec.data(), bs->Adi_vec.data(),
                                   K, dw_ptrs, db_ptrs, da_ptrs, tr_zz, gram_ws);
            const double rho2 = rhos[s] * rhos[s];
            for (int kk = 0; kk < K; ++kk) {
                tr_out[kk] += rho2 * tr_zz[kk];
            }

            if (ps > 0) {
                bs->Pbb_buf.noalias() = S_inv.block(po, po, ps, ps);
                bs->Pbz_buf.noalias() = rhos[s] * P_bz.block(po, 0, ps, qq);
                double tr_x[2] = {0.0, 0.0};
                fhl::add_x_border_trace_batch(xzv, bs->risk, bs->Pbb_buf.data(), bs->Pbz_buf.data(),
                                              bs->Wi_vec.data(), bs->Bi_vec.data(), bs->Adi_vec.data(),
                                              K, dw_ptrs, db_ptrs, da_ptrs, tr_x, gram_ws);
                for (int kk = 0; kk < K; ++kk) {
                    tr_out[kk] += tr_x[kk];
                }
            }
        }
        return tr_out[0];
    }

    double surv_rho_exact_update(
        JmSurvBlock *const *surv_list,
        const int *p_offs,
        const double *rhos,
        int n_surv,
        int k_idx,
        const double *v_h0_ptr,
        int pp, int qq
    ) {
        JmSurvBlock *blk = surv_list[k_idx];
        const fhl::XZDesignView xzv = blk->xz.view();
        const int n = blk->n;
        const int p = blk->p;
        const int p_off = p_offs[k_idx];
        const double rho = rhos[k_idx];
        const int r_tot = pp + qq;

        fhl::z_mv(xzv, v_h0_ptr, blk->zv_vec.data());

        // 1. Direct P_k(rho) derivative + tr_vv_Gzz via single gram1_trace_batch call
        for (int r = 0; r < n; ++r) {
            blk->dw_buf[static_cast<std::size_t>(r)] = 0.5 * blk->Wi_vec[static_cast<std::size_t>(r)];
            blk->db_buf[static_cast<std::size_t>(r)] = 0.5 * blk->Bi_vec[static_cast<std::size_t>(r)];
        }
        const double *dw_05 = blk->dw_buf.data();
        const double *db_05 = blk->db_buf.data();
        const double *da_0 = blk->da_zero.data();
        double tr_vv_Gzz = 0.0;
        const Eigen::MatrixXd &Hzz_inv = solver.schur_buffer(qq);
        fhl::gram1_trace_batch(xzv, false, blk->risk, Hzz_inv.data(),
                               blk->Wi_vec.data(), blk->Bi_vec.data(), blk->Adi_vec.data(),
                               1, &dw_05, &db_05, &da_0, &tr_vv_Gzz, gram_ws);

        fhl::DoubleDouble tr_hda{};
        if (p > 0) {
            for (int c = 0; c < qq; ++c) {
                for (int r = 0; r < p; ++r) {
                    tr_hda.add(2.0 * P_bz(p_off + r, c) * blk->H_bz(r, c));
                }
            }
        }
        tr_hda.add(2.0 * rho * tr_vv_Gzz);

        // 2. Exact W*_k * zv and d^2 h_p / (d tau d rho_k)
        blk->W_mv(blk->zv_vec.data(), blk->Wzv_buf.data(), risk_ws);
        std::fill_n(d2h_buf.data(), r_tot, 0.0);
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(xzv.X, n, p);
            Eigen::Map<const Eigen::VectorXd> Wzv_map(blk->Wzv_buf.data(), n);
            Eigen::Map<Eigen::VectorXd>(d2h_buf.data() + p_off, p).noalias() = -(X_map.transpose() * Wzv_map);
        }
        fhl::DoubleDouble dhdrho{}, curv_fixed{};
        for (int r = 0; r < n; ++r) {
            const double zv = blk->zv_vec[static_cast<std::size_t>(r)];
            const double res_r = blk->del[r] - blk->Wi_vec[static_cast<std::size_t>(r)] * blk->Bi_vec[static_cast<std::size_t>(r)];
            dhdrho.add(res_r * zv);
            curv_fixed.add(zv * blk->Wzv_buf[static_cast<std::size_t>(r)]);
            blk->tmp_n[static_cast<std::size_t>(r)] = res_r - rho * blk->Wzv_buf[static_cast<std::size_t>(r)];
        }
        fhl::z_tmv(xzv, blk->tmp_n.data(), d2h_buf.data() + pp);

        solve_factored(pp, qq, d2h_buf.data(), dtau_buf.data());

        // 3. Combined direct + implicit trace across all survival blocks
        const double *dtau_ptr = dtau_buf.data();
        double tr_W_tot = 0.0;
        surv_deta_trace_k(surv_list, p_offs, rhos, n_surv, pp, qq, &dtau_ptr, 1, k_idx, blk->zv_vec.data(), &tr_W_tot);

        const double score = dhdrho.to_double() - 0.5 * (tr_hda.to_double() + tr_W_tot);
        fhl::DoubleDouble schur_adj{};
        for (int j = 0; j < r_tot; ++j) {
            schur_adj.add(d2h_buf[static_cast<std::size_t>(j)] * dtau_buf[static_cast<std::size_t>(j)]);
        }
        const double cf_val = curv_fixed.to_double();
        double curv_prof = cf_val - schur_adj.to_double();
        if (!R_FINITE(curv_prof) || curv_prof <= 0.25 * cf_val) curv_prof = cf_val;
        const double curv = curv_prof + std::max(0.0, tr_vv_Gzz);
        if (!R_FINITE(curv) || curv <= 0.0) {
            fhl::throw_error("association update degenerate: d2h/drho2 = %g (zero frailty variance / identical clusters)", curv);
        }

        double step = 0.85 * (score / curv);
        if (step > 5.0) step = 5.0;
        if (step < -5.0) step = -5.0;
        const double rho_new = rho + step;
        if (!R_FINITE(rho_new) || std::abs(rho_new) > 1e3) {
            fhl::throw_error("association parameter diverged (rho = %g); joint model not identifiable on these data", rho_new);
        }
        return rho_new;
    }

    double compute_tr_long(const JmLongBlock &lb, int pp, int qq) {
        const Eigen::MatrixXd &Hzz_inv = solver.schur_buffer(qq);
        fhl::DoubleDouble tr{};
        if (lb.p1 > 0) {
            const int p1 = lb.p1;
            for (int c = 0; c < p1; ++c) {
                for (int r = 0; r < p1; ++r) {
                    tr.add(S_inv(r, c) * lb.G_xx(r, c));
                }
            }
            for (int c = 0; c < qq; ++c) {
                for (int r = 0; r < p1; ++r) {
                    tr.add(2.0 * P_bz(r, c) * lb.G_xz(r, c));
                }
            }
        }
        if (lb.is_diag_zz) {
            for (int j = 0; j < qq; ++j) {
                tr.add(Hzz_inv(j, j) * lb.g_zz[static_cast<std::size_t>(j)]);
            }
        } else {
            for (int c = 0; c < lb.G_zz_sp.outerSize(); ++c) {
                for (Eigen::SparseMatrix<double, Eigen::ColMajor, int>::InnerIterator it(lb.G_zz_sp, c); it; ++it) {
                    tr.add(Hzz_inv(it.row(), it.col()) * it.value());
                }
            }
        }
        (void)pp;
        return tr.to_double();
    }

    double compute_tr_iz(int qq) {
        const Eigen::MatrixXd &Hzz_inv = solver.schur_buffer(qq);
        fhl::DoubleDouble tr{};
        for (int j = 0; j < qq; ++j) tr.add(Hzz_inv(j, j));
        return tr.to_double();
    }
};

void build_jm_rhs(
    const JmLongBlock *long_blk,
    JmSurvBlock *const *surv_list,
    const int *p_offs,
    const double *rhos,
    int n_surv,
    double inv_phi,
    const double *v_h0,
    int pp, int qq,
    bool need_d0_z,
    JmWorkspace &ws
) {
    std::fill_n(ws.rhs_jm.data(), pp + qq, 0.0);
    if (long_blk) {
        for (int r = 0; r < long_blk->p1; ++r) {
            ws.rhs_jm[static_cast<std::size_t>(r)] = long_blk->rhs_x[static_cast<std::size_t>(r)] * inv_phi;
        }
        for (int j = 0; j < qq; ++j) {
            ws.rhs_jm[static_cast<std::size_t>(pp + j)] = long_blk->rhs_z[static_cast<std::size_t>(j)] * inv_phi;
        }
    }
    for (int s = 0; s < n_surv; ++s) {
        surv_list[s]->prepare_step(
            v_h0, rhos[s],
            ws.rhs_jm.data() + p_offs[s],
            ws.rhs_jm.data() + pp,
            need_d0_z,
            ws.risk_ws, ws.gram_ws
        );
    }
}

void parse_jm_scalars(SEXP maxiter_s, SEXP exact_deriv_s, const char *fn, int &maxiter_out, int &exact_deriv_out) {
    if (Rf_length(maxiter_s) != 1) {
        fhl::throw_error("Maxiter must be a positive integer (>= 1) in %s", fn);
    }
    maxiter_out = Rf_asInteger(maxiter_s);
    if (maxiter_out == NA_INTEGER || maxiter_out < 1) {
        fhl::throw_error("Maxiter must be a positive integer (>= 1) in %s", fn);
    }
    if (Rf_length(exact_deriv_s) != 1) {
        fhl::throw_error("exact_deriv must be a non-NA logical or integer scalar in %s", fn);
    }
    const int ed_raw = Rf_asInteger(exact_deriv_s);
    if (ed_raw == NA_INTEGER) {
        fhl::throw_error("exact_deriv must be a non-NA logical or integer scalar in %s", fn);
    }
    exact_deriv_out = (ed_raw != 0) ? 1 : 0;
}

} // namespace

extern "C" {

SEXP fhl_fit_jm_cox1(SEXP y1_s, SEXP X1_s, SEXP Z1_s,
                      SEXP del2_s, SEXP X2_s, SEXP Z2_s,
                      SEXP di_s, SEXP Mi_s, SEXP idx2_s,
                      SEXP beta_h0_s, SEXP v_h0_s, SEXP maxiter_s,
                      SEXP exact_deriv_s) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        int maxiter = 0, exact_deriv = 0;
        parse_jm_scalars(maxiter_s, exact_deriv_s, "jmfit2", maxiter, exact_deriv);

        JmLongBlock long1;
        long1.init(y1_s, X1_s, Z1_s, "jmfit2");
        const int qq = long1.qq;

        JmSurvBlock surv2;
        surv2.init(del2_s, X2_s, Z2_s, di_s, Mi_s, idx2_s, beta_h0_s, qq, "jmfit2");
        if (TYPEOF(v_h0_s) != REALSXP || Rf_length(v_h0_s) != qq) {
            fhl::throw_error("v_h0 length mismatch in jmfit2 (expected %d)", qq);
        }
        for (int j = 0; j < qq; ++j) {
            if (!R_FINITE(REAL(v_h0_s)[j])) fhl::throw_error("v_h0 contains non-finite values in jmfit2");
        }

        const int p1 = long1.p1;
        const int p2 = surv2.p;
        const int pp = p1 + p2;
        const int r_tot = pp + qq;

        JmWorkspace ws;
        ws.init(pp, qq, exact_deriv != 0);
        std::copy_n(REAL(v_h0_s), qq, ws.v_h0.data());
        if (p2 > 0) std::copy_n(surv2.beta_h.data(), p2, ws.old_beta_vv.data() + p1);
        std::copy_n(ws.v_h0.data(), qq, ws.old_beta_vv.data() + pp);

        double rho = 0.0, phi = 1.0, alpha = 0.1;
        double convergence = 1.0;
        int iteration = 1, i_count = 0;

        JmSurvBlock *surv_list[1] = { &surv2 };
        const int p_offs[1] = { p1 };
        const double conv_tol = exact_deriv ? 1e-10 : 0.0001;
        const bool is_tier_l = (qq > 2000);

        while (convergence > conv_tol && iteration <= maxiter) {
            fhl::check_interrupt();
            iteration++;

            const double inv_phi = 1.0 / phi;
            const double inv_alpha = 1.0 / alpha;

            if (exact_deriv) {
                for (int in_it = 0; in_it < 6; ++in_it) {
                    build_jm_rhs(&long1, surv_list, p_offs, &rho, 1, inv_phi, ws.v_h0.data(), pp, qq, is_tier_l, ws);
                    ws.assemble_x_blocks(&long1, surv_list, p_offs, &rho, 1, inv_phi, pp);
                    if (!ws.solve_step_dispatch(&long1, surv_list, &rho, 1, inv_phi, inv_alpha,
                                                pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                                ws.beta_vv.data(), ws.beta_vv.data() + pp)) {
                        fhl::throw_error("jmfit2: joint Hessian H_jm is not positive definite");
                    }
                    double step_inf = 0.0;
                    if (p2 > 0) {
                        for (int j = 0; j < p2; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + j)] - surv2.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                    }
                    for (int j = 0; j < qq; ++j) {
                        step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(pp + j)] - ws.v_h0[static_cast<std::size_t>(j)]));
                    }
                    std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
                    if (in_it > 0 && step_inf < 1e-12) break;
                }
                build_jm_rhs(&long1, surv_list, p_offs, &rho, 1, inv_phi, ws.v_h0.data(), pp, qq, false, ws);
                ws.assemble_x_blocks(&long1, surv_list, p_offs, &rho, 1, inv_phi, pp);
                if (!ws.factor_outer(&long1, surv_list, &rho, 1, inv_phi, inv_alpha,
                                     pp, qq, nullptr, nullptr, nullptr, nullptr, nullptr)) {
                    fhl::throw_error("jmfit2: joint Hessian H_jm is not positive definite");
                }
            } else {
                build_jm_rhs(&long1, surv_list, p_offs, &rho, 1, inv_phi, ws.v_h0.data(), pp, qq, false, ws);
                ws.assemble_x_blocks(&long1, surv_list, p_offs, &rho, 1, inv_phi, pp);
                if (!ws.factor_outer(&long1, surv_list, &rho, 1, inv_phi, inv_alpha,
                                     pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                     ws.beta_vv.data(), ws.beta_vv.data() + pp, nullptr)) {
                    fhl::throw_error("jmfit2: joint Hessian H_jm is not positive definite");
                }
                if (p2 > 0) std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
            }

            const double old_phi = phi;
            const double old_alpha = alpha;

            long1.z_mv_add_x(ws.beta_vv.data(), ws.v_h0.data(), long1.mu1.data());
            const double tr_long = ws.compute_tr_long(long1, pp, qq);
            const double gamma0 = -(1.0 / phi) * tr_long;
            fhl::DoubleDouble rss1{};
            for (int r = 0; r < long1.n1; ++r) {
                const double diff = long1.y1[r] - long1.mu1[static_cast<std::size_t>(r)];
                if (exact_deriv) long1.res1[static_cast<std::size_t>(r)] = diff;
                rss1.add(diff * diff);
            }

            const double tr_iz = ws.compute_tr_iz(qq);
            fhl::DoubleDouble ss_v{};
            for (int j = 0; j < qq; ++j) {
                const double vj = ws.v_h0[static_cast<std::size_t>(j)];
                ss_v.add(vj * vj);
            }

            double tr_surv_dphi = 0.0, tr_surv_dalpha = 0.0;
            if (exact_deriv) {
                std::fill_n(ws.d2h_buf.data(), r_tot, 0.0);
                std::fill_n(ws.d2h_a_buf.data(), r_tot, 0.0);
                const double neg_inv_phi2 = -1.0 / (phi * phi);
                if (p1 > 0) {
                    const fhl::XZDesignView v1 = long1.xz1.view();
                    Eigen::Map<const Eigen::MatrixXd> X1_map(v1.X, long1.n1, p1);
                    Eigen::Map<const Eigen::VectorXd> res_map(long1.res1.data(), long1.n1);
                    Eigen::Map<Eigen::VectorXd>(ws.d2h_buf.data(), p1).noalias() = neg_inv_phi2 * (X1_map.transpose() * res_map);
                }
                fhl::z_tmv(long1.xz1.view(), long1.res1.data(), ws.d2h_buf.data() + pp);
                for (int j = 0; j < qq; ++j) ws.d2h_buf[static_cast<std::size_t>(pp + j)] *= neg_inv_phi2;

                const double inv_alpha2 = 1.0 / (alpha * alpha);
                for (int j = 0; j < qq; ++j) {
                    ws.d2h_a_buf[static_cast<std::size_t>(pp + j)] = ws.v_h0[static_cast<std::size_t>(j)] * inv_alpha2;
                }

                ws.solve_factored(pp, qq, ws.d2h_buf.data(), ws.dtau_buf.data());
                ws.solve_factored(pp, qq, ws.d2h_a_buf.data(), ws.dtau_a_buf.data());
                const double *dt_ptrs[2] = { ws.dtau_buf.data(), ws.dtau_a_buf.data() };
                double tr_pair[2] = {0.0, 0.0};
                ws.surv_deta_trace_k(surv_list, p_offs, &rho, 1, pp, qq, dt_ptrs, 2, -1, nullptr, tr_pair);
                tr_surv_dphi = tr_pair[0];
                tr_surv_dalpha = tr_pair[1];
            }

            const double denom_phi = static_cast<double>(long1.n1) + gamma0 + (exact_deriv ? (phi * tr_surv_dphi) : 0.0);
            jm_check_denom(denom_phi, "phi_h", "jmfit2");
            phi = rss1.to_double() / denom_phi;
            jm_check_pos(phi, "phi_h", "jmfit2");

            const double gamma1 = tr_iz / alpha;
            const double denom_alpha = static_cast<double>(qq) - gamma1 + (exact_deriv ? (alpha * tr_surv_dalpha) : 0.0);
            jm_check_denom(denom_alpha, "alpha_h", "jmfit2");
            alpha = ss_v.to_double() / denom_alpha;
            jm_check_pos(alpha, "alpha_h", "jmfit2");

            const double old_rho = rho;
            rho = exact_deriv
                ? ws.surv_rho_exact_update(surv_list, p_offs, &rho, 1, 0, ws.v_h0.data(), pp, qq)
                : ws.surv_rho_update(&surv2, ws.v_h0.data(), p1, pp, rho);

            double max_bv = 0.0;
            for (int j = 0; j < r_tot; ++j) {
                const double dj = std::abs(ws.beta_vv[static_cast<std::size_t>(j)] - ws.old_beta_vv[static_cast<std::size_t>(j)]);
                if (!std::isfinite(dj)) fhl::throw_error("jmfit2: non-finite parameter update");
                if (dj > max_bv) max_bv = dj;
            }
            std::copy_n(ws.beta_vv.data(), r_tot, ws.old_beta_vv.data());
            const double conv_disp = std::abs(old_phi - phi) + std::abs(old_alpha - alpha) + std::abs(old_rho - rho);
            if (!std::isfinite(conv_disp)) fhl::throw_error("jmfit2: non-finite dispersion update");
            convergence = (max_bv > conv_disp) ? max_bv : conv_disp;
            i_count++;
        }

        // Post-fit synchronization for se_beh at final converged parameters
        {
            const double inv_phi_fin = 1.0 / phi;
            const double inv_alpha_fin = 1.0 / alpha;
            if (exact_deriv) {
                const int n_sync = (maxiter > 1) ? ((convergence <= conv_tol) ? 1 : 4) : 0;
                for (int s_it = 0; s_it < n_sync; ++s_it) {
                    build_jm_rhs(&long1, surv_list, p_offs, &rho, 1, inv_phi_fin, ws.v_h0.data(), pp, qq, is_tier_l, ws);
                    ws.assemble_x_blocks(&long1, surv_list, p_offs, &rho, 1, inv_phi_fin, pp);
                    if (!ws.solve_step_dispatch(&long1, surv_list, &rho, 1, inv_phi_fin, inv_alpha_fin,
                                                pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                                ws.beta_vv.data(), ws.beta_vv.data() + pp)) {
                        fhl::throw_error("jmfit2: final joint Hessian H_jm is not positive definite");
                    }
                    double step_inf = 0.0;
                    if (p2 > 0) {
                        for (int j = 0; j < p2; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + j)] - surv2.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                    }
                    for (int j = 0; j < qq; ++j) {
                        step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(pp + j)] - ws.v_h0[static_cast<std::size_t>(j)]));
                    }
                    std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
                    if (step_inf < 1e-12) break;
                }
            }
            build_jm_rhs(&long1, surv_list, p_offs, &rho, 1, inv_phi_fin, ws.v_h0.data(), pp, qq, is_tier_l, ws);
            ws.assemble_x_blocks(&long1, surv_list, p_offs, &rho, 1, inv_phi_fin, pp);
            if (!ws.solve_step_dispatch(&long1, surv_list, &rho, 1, inv_phi_fin, inv_alpha_fin,
                                        pp, qq, nullptr, nullptr, nullptr, nullptr, ws.pcg_S_inv.data())) {
                fhl::throw_error("jmfit2: final joint Hessian H_jm is not positive definite");
            }
        }

        SEXP out = PROTECT(Rf_allocVector(VECSXP, 8));
        SEXP beta_h_s = PROTECT(Rf_allocVector(REALSXP, pp));
        SEXP se_beh_s = PROTECT(Rf_allocVector(REALSXP, pp));
        for (int j = 0; j < pp; ++j) {
            REAL(beta_h_s)[j] = ws.beta_vv[static_cast<std::size_t>(j)];
            REAL(se_beh_s)[j] = std::sqrt(std::max(0.0, ws.pcg_S_inv[static_cast<std::size_t>(j) + static_cast<std::size_t>(pp) * static_cast<std::size_t>(j)]));
        }
        SEXP v_out_s = PROTECT(Rf_allocVector(REALSXP, qq));
        std::copy_n(ws.v_h0.data(), qq, REAL(v_out_s));

        SET_VECTOR_ELT(out, 0, beta_h_s);
        SET_VECTOR_ELT(out, 1, se_beh_s);
        SET_VECTOR_ELT(out, 2, v_out_s);
        SET_VECTOR_ELT(out, 3, Rf_ScalarReal(phi));
        SET_VECTOR_ELT(out, 4, Rf_ScalarReal(alpha));
        SET_VECTOR_ELT(out, 5, Rf_ScalarReal(rho));
        SET_VECTOR_ELT(out, 6, Rf_ScalarInteger(i_count));
        SET_VECTOR_ELT(out, 7, Rf_ScalarReal(convergence));

        UNPROTECT(4);
        return out;
    });
}

SEXP fhl_fit_jm_cox2(SEXP y1_s, SEXP X1_s, SEXP Z1_s,
                      SEXP del2_s, SEXP X2_s, SEXP Z2_s,
                      SEXP di2_s, SEXP Mi2_s, SEXP idx2_2_s, SEXP beta_h0_s,
                      SEXP del3_s, SEXP X3_s, SEXP Z3_s,
                      SEXP di3_s, SEXP Mi3_s, SEXP idx2_3_s, SEXP beta_h02_s,
                      SEXP v_h0_s, SEXP maxiter_s, SEXP exact_deriv_s) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        int maxiter = 0, exact_deriv = 0;
        parse_jm_scalars(maxiter_s, exact_deriv_s, "jmfit3", maxiter, exact_deriv);

        JmLongBlock long1;
        long1.init(y1_s, X1_s, Z1_s, "jmfit3");
        const int qq = long1.qq;

        JmSurvBlock surv2, surv3;
        surv2.init(del2_s, X2_s, Z2_s, di2_s, Mi2_s, idx2_2_s, beta_h0_s, qq, "jmfit3(surv1)");
        surv3.init(del3_s, X3_s, Z3_s, di3_s, Mi3_s, idx2_3_s, beta_h02_s, qq, "jmfit3(surv2)");
        if (TYPEOF(v_h0_s) != REALSXP || Rf_length(v_h0_s) != qq) {
            fhl::throw_error("v_h0 length mismatch in jmfit3 (expected %d)", qq);
        }
        for (int j = 0; j < qq; ++j) {
            if (!R_FINITE(REAL(v_h0_s)[j])) fhl::throw_error("v_h0 contains non-finite values in jmfit3");
        }

        const int p1 = long1.p1;
        const int p2 = surv2.p;
        const int p3 = surv3.p;
        const int pp = p1 + p2 + p3;
        const int r_tot = pp + qq;

        JmWorkspace ws;
        ws.init(pp, qq, exact_deriv != 0);
        std::copy_n(REAL(v_h0_s), qq, ws.v_h0.data());
        if (p2 > 0) std::copy_n(surv2.beta_h.data(), p2, ws.old_beta_vv.data() + p1);
        if (p3 > 0) std::copy_n(surv3.beta_h.data(), p3, ws.old_beta_vv.data() + p1 + p2);
        std::copy_n(ws.v_h0.data(), qq, ws.old_beta_vv.data() + pp);

        double rho = 1.0, rho2 = 1.0, phi = 1.0, alpha = 0.1;
        double convergence = 1.0;
        int iteration = 1, i_count = 0;

        JmSurvBlock *surv_list[2] = { &surv2, &surv3 };
        const int p_offs[2] = { p1, p1 + p2 };
        const double conv_tol = exact_deriv ? 1e-10 : 0.0001;
        const bool is_tier_l = (qq > 2000);

        while (convergence > conv_tol && iteration <= maxiter) {
            fhl::check_interrupt();
            iteration++;

            const double inv_phi = 1.0 / phi;
            const double inv_alpha = 1.0 / alpha;
            double rhos_curr[2] = { rho, rho2 };

            if (exact_deriv) {
                for (int in_it = 0; in_it < 6; ++in_it) {
                    build_jm_rhs(&long1, surv_list, p_offs, rhos_curr, 2, inv_phi, ws.v_h0.data(), pp, qq, is_tier_l, ws);
                    ws.assemble_x_blocks(&long1, surv_list, p_offs, rhos_curr, 2, inv_phi, pp);
                    if (!ws.solve_step_dispatch(&long1, surv_list, rhos_curr, 2, inv_phi, inv_alpha,
                                                pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                                ws.beta_vv.data(), ws.beta_vv.data() + pp)) {
                        fhl::throw_error("jmfit3: joint Hessian H_jm is not positive definite");
                    }
                    double step_inf = 0.0;
                    if (p2 > 0) {
                        for (int j = 0; j < p2; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + j)] - surv2.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                    }
                    if (p3 > 0) {
                        for (int j = 0; j < p3; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + p2 + j)] - surv3.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1 + p2, p3, surv3.beta_h.data());
                    }
                    for (int j = 0; j < qq; ++j) {
                        step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(pp + j)] - ws.v_h0[static_cast<std::size_t>(j)]));
                    }
                    std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
                    if (in_it > 0 && step_inf < 1e-12) break;
                }
                build_jm_rhs(&long1, surv_list, p_offs, rhos_curr, 2, inv_phi, ws.v_h0.data(), pp, qq, false, ws);
                ws.assemble_x_blocks(&long1, surv_list, p_offs, rhos_curr, 2, inv_phi, pp);
                if (!ws.factor_outer(&long1, surv_list, rhos_curr, 2, inv_phi, inv_alpha,
                                     pp, qq, nullptr, nullptr, nullptr, nullptr, nullptr)) {
                    fhl::throw_error("jmfit3: joint Hessian H_jm is not positive definite");
                }
            } else {
                build_jm_rhs(&long1, surv_list, p_offs, rhos_curr, 2, inv_phi, ws.v_h0.data(), pp, qq, false, ws);
                ws.assemble_x_blocks(&long1, surv_list, p_offs, rhos_curr, 2, inv_phi, pp);
                if (!ws.factor_outer(&long1, surv_list, rhos_curr, 2, inv_phi, inv_alpha,
                                     pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                     ws.beta_vv.data(), ws.beta_vv.data() + pp, nullptr)) {
                    fhl::throw_error("jmfit3: joint Hessian H_jm is not positive definite");
                }
                if (p2 > 0) std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                if (p3 > 0) std::copy_n(ws.beta_vv.data() + p1 + p2, p3, surv3.beta_h.data());
                std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
            }

            const double old_phi = phi;
            const double old_alpha = alpha;

            long1.z_mv_add_x(ws.beta_vv.data(), ws.v_h0.data(), long1.mu1.data());
            const double tr_long = ws.compute_tr_long(long1, pp, qq);
            const double gamma0 = -(1.0 / phi) * tr_long;
            fhl::DoubleDouble rss1{};
            for (int r = 0; r < long1.n1; ++r) {
                const double diff = long1.y1[r] - long1.mu1[static_cast<std::size_t>(r)];
                if (exact_deriv) long1.res1[static_cast<std::size_t>(r)] = diff;
                rss1.add(diff * diff);
            }

            const double tr_iz = ws.compute_tr_iz(qq);
            fhl::DoubleDouble ss_v{};
            for (int j = 0; j < qq; ++j) {
                const double vj = ws.v_h0[static_cast<std::size_t>(j)];
                ss_v.add(vj * vj);
            }

            double tr_surv_dphi = 0.0, tr_surv_dalpha = 0.0;
            if (exact_deriv) {
                std::fill_n(ws.d2h_buf.data(), r_tot, 0.0);
                std::fill_n(ws.d2h_a_buf.data(), r_tot, 0.0);
                const double neg_inv_phi2 = -1.0 / (phi * phi);
                if (p1 > 0) {
                    const fhl::XZDesignView v1 = long1.xz1.view();
                    Eigen::Map<const Eigen::MatrixXd> X1_map(v1.X, long1.n1, p1);
                    Eigen::Map<const Eigen::VectorXd> res_map(long1.res1.data(), long1.n1);
                    Eigen::Map<Eigen::VectorXd>(ws.d2h_buf.data(), p1).noalias() = neg_inv_phi2 * (X1_map.transpose() * res_map);
                }
                fhl::z_tmv(long1.xz1.view(), long1.res1.data(), ws.d2h_buf.data() + pp);
                for (int j = 0; j < qq; ++j) ws.d2h_buf[static_cast<std::size_t>(pp + j)] *= neg_inv_phi2;

                const double inv_alpha2 = 1.0 / (alpha * alpha);
                for (int j = 0; j < qq; ++j) {
                    ws.d2h_a_buf[static_cast<std::size_t>(pp + j)] = ws.v_h0[static_cast<std::size_t>(j)] * inv_alpha2;
                }

                ws.solve_factored(pp, qq, ws.d2h_buf.data(), ws.dtau_buf.data());
                ws.solve_factored(pp, qq, ws.d2h_a_buf.data(), ws.dtau_a_buf.data());
                const double *dt_ptrs[2] = { ws.dtau_buf.data(), ws.dtau_a_buf.data() };
                double tr_pair[2] = {0.0, 0.0};
                ws.surv_deta_trace_k(surv_list, p_offs, rhos_curr, 2, pp, qq, dt_ptrs, 2, -1, nullptr, tr_pair);
                tr_surv_dphi = tr_pair[0];
                tr_surv_dalpha = tr_pair[1];
            }

            const double denom_phi = static_cast<double>(long1.n1) + gamma0 + (exact_deriv ? (phi * tr_surv_dphi) : 0.0);
            jm_check_denom(denom_phi, "phi_h", "jmfit3");
            phi = rss1.to_double() / denom_phi;
            jm_check_pos(phi, "phi_h", "jmfit3");

            const double gamma1 = tr_iz / alpha;
            const double denom_alpha = static_cast<double>(qq) - gamma1 + (exact_deriv ? (alpha * tr_surv_dalpha) : 0.0);
            jm_check_denom(denom_alpha, "alpha_h", "jmfit3");
            alpha = ss_v.to_double() / denom_alpha;
            jm_check_pos(alpha, "alpha_h", "jmfit3");

            const double old_rho = rho;
            const double old_rho2 = rho2;
            if (exact_deriv) {
                rho = ws.surv_rho_exact_update(surv_list, p_offs, rhos_curr, 2, 0, ws.v_h0.data(), pp, qq);
                rhos_curr[0] = rho;
                rho2 = ws.surv_rho_exact_update(surv_list, p_offs, rhos_curr, 2, 1, ws.v_h0.data(), pp, qq);
            } else {
                rho = ws.surv_rho_update(&surv2, ws.v_h0.data(), p1, pp, rho);
                rho2 = ws.surv_rho_update(&surv3, ws.v_h0.data(), p1 + p2, pp, rho2);
            }

            double max_bv = 0.0;
            for (int j = 0; j < r_tot; ++j) {
                const double dj = std::abs(ws.beta_vv[static_cast<std::size_t>(j)] - ws.old_beta_vv[static_cast<std::size_t>(j)]);
                if (!std::isfinite(dj)) fhl::throw_error("jmfit3: non-finite parameter update");
                if (dj > max_bv) max_bv = dj;
            }
            std::copy_n(ws.beta_vv.data(), r_tot, ws.old_beta_vv.data());
            const double conv_disp = std::abs(old_phi - phi) + std::abs(old_alpha - alpha) +
                                     std::abs(old_rho - rho) + std::abs(old_rho2 - rho2);
            if (!std::isfinite(conv_disp)) fhl::throw_error("jmfit3: non-finite dispersion update");
            convergence = (max_bv > conv_disp) ? max_bv : conv_disp;
            i_count++;
        }

        {
            const double inv_phi_fin = 1.0 / phi;
            const double inv_alpha_fin = 1.0 / alpha;
            const double rhos_fin[2] = { rho, rho2 };
            if (exact_deriv) {
                const int n_sync = (maxiter > 1) ? ((convergence <= conv_tol) ? 1 : 4) : 0;
                for (int s_it = 0; s_it < n_sync; ++s_it) {
                    build_jm_rhs(&long1, surv_list, p_offs, rhos_fin, 2, inv_phi_fin, ws.v_h0.data(), pp, qq, is_tier_l, ws);
                    ws.assemble_x_blocks(&long1, surv_list, p_offs, rhos_fin, 2, inv_phi_fin, pp);
                    if (!ws.solve_step_dispatch(&long1, surv_list, rhos_fin, 2, inv_phi_fin, inv_alpha_fin,
                                                pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                                ws.beta_vv.data(), ws.beta_vv.data() + pp)) {
                        fhl::throw_error("jmfit3: final joint Hessian H_jm is not positive definite");
                    }
                    double step_inf = 0.0;
                    if (p2 > 0) {
                        for (int j = 0; j < p2; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + j)] - surv2.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                    }
                    if (p3 > 0) {
                        for (int j = 0; j < p3; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + p2 + j)] - surv3.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1 + p2, p3, surv3.beta_h.data());
                    }
                    for (int j = 0; j < qq; ++j) {
                        step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(pp + j)] - ws.v_h0[static_cast<std::size_t>(j)]));
                    }
                    std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
                    if (step_inf < 1e-12) break;
                }
            }
            build_jm_rhs(&long1, surv_list, p_offs, rhos_fin, 2, inv_phi_fin, ws.v_h0.data(), pp, qq, is_tier_l, ws);
            ws.assemble_x_blocks(&long1, surv_list, p_offs, rhos_fin, 2, inv_phi_fin, pp);
            if (!ws.solve_step_dispatch(&long1, surv_list, rhos_fin, 2, inv_phi_fin, inv_alpha_fin,
                                        pp, qq, nullptr, nullptr, nullptr, nullptr, ws.pcg_S_inv.data())) {
                fhl::throw_error("jmfit3: final joint Hessian H_jm is not positive definite");
            }
        }

        SEXP out = PROTECT(Rf_allocVector(VECSXP, 9));
        SEXP beta_h_s = PROTECT(Rf_allocVector(REALSXP, pp));
        SEXP se_beh_s = PROTECT(Rf_allocVector(REALSXP, pp));
        for (int j = 0; j < pp; ++j) {
            REAL(beta_h_s)[j] = ws.beta_vv[static_cast<std::size_t>(j)];
            REAL(se_beh_s)[j] = std::sqrt(std::max(0.0, ws.pcg_S_inv[static_cast<std::size_t>(j) + static_cast<std::size_t>(pp) * static_cast<std::size_t>(j)]));
        }
        SEXP v_out_s = PROTECT(Rf_allocVector(REALSXP, qq));
        std::copy_n(ws.v_h0.data(), qq, REAL(v_out_s));

        SET_VECTOR_ELT(out, 0, beta_h_s);
        SET_VECTOR_ELT(out, 1, se_beh_s);
        SET_VECTOR_ELT(out, 2, v_out_s);
        SET_VECTOR_ELT(out, 3, Rf_ScalarReal(phi));
        SET_VECTOR_ELT(out, 4, Rf_ScalarReal(alpha));
        SET_VECTOR_ELT(out, 5, Rf_ScalarReal(rho));
        SET_VECTOR_ELT(out, 6, Rf_ScalarReal(rho2));
        SET_VECTOR_ELT(out, 7, Rf_ScalarInteger(i_count));
        SET_VECTOR_ELT(out, 8, Rf_ScalarReal(convergence));

        UNPROTECT(4);
        return out;
    });
}

SEXP fhl_fit_jm_frailty(SEXP del1_s, SEXP X1_s, SEXP Z1_s,
                        SEXP di1_s, SEXP Mi1_s, SEXP idx2_1_s, SEXP beta_h01_s,
                        SEXP del2_s, SEXP X2_s, SEXP Z2_s,
                        SEXP di2_s, SEXP Mi2_s, SEXP idx2_2_s, SEXP beta_h02_s,
                        SEXP v_h0_s, SEXP maxiter_s, SEXP exact_deriv_s) {
    return fhl::fhl_guard_call([&]() -> SEXP {
        int maxiter = 0, exact_deriv = 0;
        parse_jm_scalars(maxiter_s, exact_deriv_s, "jmfit_FM", maxiter, exact_deriv);

        JmSurvBlock surv1, surv2;
        surv1.init(del1_s, X1_s, Z1_s, di1_s, Mi1_s, idx2_1_s, beta_h01_s, -1, "jmfit_FM(surv1)");
        const int qq = surv1.qq;
        surv2.init(del2_s, X2_s, Z2_s, di2_s, Mi2_s, idx2_2_s, beta_h02_s, qq, "jmfit_FM(surv2)");
        if (surv1.n != surv2.n) {
            fhl::throw_error("Observation counts (%d vs %d) must match in jmfit_FM", surv1.n, surv2.n);
        }
        if (TYPEOF(v_h0_s) != REALSXP || Rf_length(v_h0_s) != qq) {
            fhl::throw_error("v_h0 length mismatch in jmfit_FM (expected %d)", qq);
        }
        for (int j = 0; j < qq; ++j) {
            if (!R_FINITE(REAL(v_h0_s)[j])) fhl::throw_error("v_h0 contains non-finite values in jmfit_FM");
        }

        const int n = surv1.n;
        const int p1 = surv1.p;
        const int p2 = surv2.p;
        const int pp = p1 + p2;
        const int r_tot = pp + qq;

        JmWorkspace ws;
        ws.init(pp, qq, exact_deriv != 0);
        std::copy_n(REAL(v_h0_s), qq, ws.v_h0.data());

        double rho = 0.0, alpha = 1.0;
        double convergence = 1.0;
        int iteration = 1, i_count = 0;

        double last_gamma1 = 0.0, last_ss_v = 0.0, last_logdet_H = 0.0;
        JmSurvBlock *surv_list[2] = { &surv1, &surv2 };
        const int p_offs[2] = { 0, p1 };
        const double conv_tol = exact_deriv ? 1e-10 : 0.000001;
        const bool is_tier_l = (qq > 2000);

        while (convergence > conv_tol && iteration <= maxiter) {
            fhl::check_interrupt();
            iteration++;
            std::copy_n(ws.v_h0.data(), qq, ws.old_v_h0.data());

            const double inv_alpha = 1.0 / alpha;
            double rhos_curr[2] = { 1.0, rho };

            if (exact_deriv) {
                if (p1 > 0) std::copy_n(surv1.beta_h.data(), p1, ws.old_beta_h.data());
                if (p2 > 0) std::copy_n(surv2.beta_h.data(), p2, ws.old_beta_h.data() + p1);

                for (int in_it = 0; in_it < 6; ++in_it) {
                    build_jm_rhs(nullptr, surv_list, p_offs, rhos_curr, 2, 0.0, ws.v_h0.data(), pp, qq, is_tier_l, ws);
                    ws.assemble_x_blocks(nullptr, surv_list, p_offs, rhos_curr, 2, 0.0, pp);
                    if (!ws.solve_step_dispatch(nullptr, surv_list, rhos_curr, 2, 0.0, inv_alpha,
                                                pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                                ws.beta_vv.data(), ws.beta_vv.data() + pp)) {
                        fhl::throw_error("jmfit_FM: joint Hessian H_jm is not positive definite");
                    }
                    double step_inf = 0.0;
                    if (p1 > 0) {
                        for (int j = 0; j < p1; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(j)] - surv1.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data(), p1, surv1.beta_h.data());
                    }
                    if (p2 > 0) {
                        for (int j = 0; j < p2; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + j)] - surv2.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                    }
                    for (int j = 0; j < qq; ++j) {
                        step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(pp + j)] - ws.v_h0[static_cast<std::size_t>(j)]));
                    }
                    std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
                    if (in_it > 0 && step_inf < 1e-12) break;
                }
                build_jm_rhs(nullptr, surv_list, p_offs, rhos_curr, 2, 0.0, ws.v_h0.data(), pp, qq, false, ws);
                ws.assemble_x_blocks(nullptr, surv_list, p_offs, rhos_curr, 2, 0.0, pp);
                if (!ws.factor_outer(nullptr, surv_list, rhos_curr, 2, 0.0, inv_alpha,
                                     pp, qq, nullptr, nullptr, nullptr, nullptr, &last_logdet_H)) {
                    fhl::throw_error("jmfit_FM: joint Hessian H_jm is not positive definite");
                }
            } else {
                build_jm_rhs(nullptr, surv_list, p_offs, rhos_curr, 2, 0.0, ws.v_h0.data(), pp, qq, false, ws);
                ws.assemble_x_blocks(nullptr, surv_list, p_offs, rhos_curr, 2, 0.0, pp);
                if (p1 > 0) std::copy_n(surv1.beta_h.data(), p1, ws.old_beta_h.data());
                if (p2 > 0) std::copy_n(surv2.beta_h.data(), p2, ws.old_beta_h.data() + p1);
                if (!ws.factor_outer(nullptr, surv_list, rhos_curr, 2, 0.0, inv_alpha,
                                     pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                     ws.beta_vv.data(), ws.beta_vv.data() + pp, &last_logdet_H)) {
                    fhl::throw_error("jmfit_FM: joint Hessian H_jm is not positive definite");
                }
                if (p1 > 0) std::copy_n(ws.beta_vv.data(), p1, surv1.beta_h.data());
                if (p2 > 0) std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
            }

            const double old_alpha = alpha;
            const double tr_iz = ws.compute_tr_iz(qq);
            fhl::DoubleDouble ss_v{};
            for (int j = 0; j < qq; ++j) {
                const double vj = ws.v_h0[static_cast<std::size_t>(j)];
                ss_v.add(vj * vj);
            }

            double tr_surv_dalpha = 0.0;
            if (exact_deriv) {
                std::fill_n(ws.d2h_buf.data(), r_tot, 0.0);
                const double inv_alpha2 = 1.0 / (alpha * alpha);
                for (int j = 0; j < qq; ++j) {
                    ws.d2h_buf[static_cast<std::size_t>(pp + j)] = ws.v_h0[static_cast<std::size_t>(j)] * inv_alpha2;
                }
                ws.solve_factored(pp, qq, ws.d2h_buf.data(), ws.dtau_buf.data());
                const double *dt_ptr = ws.dtau_buf.data();
                ws.surv_deta_trace_k(surv_list, p_offs, rhos_curr, 2, pp, qq, &dt_ptr, 1, -1, nullptr, &tr_surv_dalpha);
            }
            const double gamma1 = tr_iz / alpha;
            const double denom_alpha = static_cast<double>(qq) - gamma1 + (exact_deriv ? (alpha * tr_surv_dalpha) : 0.0);
            jm_check_denom(denom_alpha, "alpha_h", "jmfit_FM");
            alpha = ss_v.to_double() / denom_alpha;
            jm_check_pos(alpha, "alpha_h", "jmfit_FM");
            last_gamma1 = gamma1;
            last_ss_v = ss_v.to_double();

            const double old_rho = rho;
            rho = exact_deriv
                ? ws.surv_rho_exact_update(surv_list, p_offs, rhos_curr, 2, 1, ws.v_h0.data(), pp, qq)
                : ws.surv_rho_update(&surv2, ws.v_h0.data(), p1, pp, rho);

            double diff_beta = 0.0, max_bv = 0.0;
            for (int j = 0; j < pp; ++j) {
                const double d = std::abs(ws.old_beta_h[static_cast<std::size_t>(j)] - ws.beta_vv[static_cast<std::size_t>(j)]);
                if (!std::isfinite(d)) fhl::throw_error("jmfit_FM: non-finite parameter update");
                diff_beta += d;
                if (d > max_bv) max_bv = d;
            }
            for (int j = 0; j < qq; ++j) {
                const double d = std::abs(ws.v_h0[static_cast<std::size_t>(j)] - ws.old_v_h0[static_cast<std::size_t>(j)]);
                if (!std::isfinite(d)) fhl::throw_error("jmfit_FM: non-finite random-effect update");
                if (d > max_bv) max_bv = d;
            }
            const double conv_disp = std::abs(old_alpha - alpha) + std::abs(old_rho - rho) + diff_beta;
            if (!std::isfinite(conv_disp)) fhl::throw_error("jmfit_FM: non-finite dispersion update");
            convergence = (max_bv > conv_disp) ? max_bv : conv_disp;
            i_count++;
        }

        {
            const double inv_alpha_fin = 1.0 / alpha;
            const double rhos_fin[2] = { 1.0, rho };
            if (exact_deriv) {
                const int n_sync = (maxiter > 1) ? ((convergence <= conv_tol) ? 1 : 4) : 0;
                for (int s_it = 0; s_it < n_sync; ++s_it) {
                    build_jm_rhs(nullptr, surv_list, p_offs, rhos_fin, 2, 0.0, ws.v_h0.data(), pp, qq, is_tier_l, ws);
                    ws.assemble_x_blocks(nullptr, surv_list, p_offs, rhos_fin, 2, 0.0, pp);
                    if (!ws.solve_step_dispatch(nullptr, surv_list, rhos_fin, 2, 0.0, inv_alpha_fin,
                                                pp, qq, ws.rhs_jm.data(), ws.rhs_jm.data() + pp,
                                                ws.beta_vv.data(), ws.beta_vv.data() + pp)) {
                        fhl::throw_error("jmfit_FM: final joint Hessian H_jm is not positive definite");
                    }
                    double step_inf = 0.0;
                    if (p1 > 0) {
                        for (int j = 0; j < p1; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(j)] - surv1.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data(), p1, surv1.beta_h.data());
                    }
                    if (p2 > 0) {
                        for (int j = 0; j < p2; ++j) {
                            step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(p1 + j)] - surv2.beta_h[static_cast<std::size_t>(j)]));
                        }
                        std::copy_n(ws.beta_vv.data() + p1, p2, surv2.beta_h.data());
                    }
                    for (int j = 0; j < qq; ++j) {
                        step_inf = std::max(step_inf, std::abs(ws.beta_vv[static_cast<std::size_t>(pp + j)] - ws.v_h0[static_cast<std::size_t>(j)]));
                    }
                    std::copy_n(ws.beta_vv.data() + pp, qq, ws.v_h0.data());
                    if (step_inf < 1e-12) break;
                }
            }
            build_jm_rhs(nullptr, surv_list, p_offs, rhos_fin, 2, 0.0, ws.v_h0.data(), pp, qq, false, ws);
            ws.assemble_x_blocks(nullptr, surv_list, p_offs, rhos_fin, 2, 0.0, pp);
            if (!ws.factor_outer(nullptr, surv_list, rhos_fin, 2, 0.0, inv_alpha_fin,
                                 pp, qq, nullptr, nullptr, nullptr, nullptr, &last_logdet_H)) {
                fhl::throw_error("jmfit_FM: final joint Hessian H_jm is not positive definite");
            }
            const double tr_iz_fin = ws.compute_tr_iz(qq);
            fhl::DoubleDouble ss_v_fin{};
            for (int j = 0; j < qq; ++j) {
                const double vj = ws.v_h0[static_cast<std::size_t>(j)];
                ss_v_fin.add(vj * vj);
            }
            last_ss_v = ss_v_fin.to_double();
            last_gamma1 = tr_iz_fin / alpha;
        }

        fhl::DoubleDouble hlike01{}, hlike02{};
        for (int r = 0; r < n; ++r) {
            hlike01.add(surv1.del[r] * surv1.muh[static_cast<std::size_t>(r)]);
            hlike02.add(surv2.del[r] * surv2.muh[static_cast<std::size_t>(r)]);
        }
        for (int k = 0; k < surv1.idx2; ++k) {
            hlike01.add(-surv1.di[k] * std::log(surv1.denom[static_cast<std::size_t>(k)]));
        }
        for (int k = 0; k < surv2.idx2; ++k) {
            hlike02.add(-surv2.di[k] * std::log(surv2.denom[static_cast<std::size_t>(k)]));
        }
        const double h0 = hlike01.to_double() + hlike02.to_double();
        const double log_2pi = std::log(2.0 * M_PI);
        const double hlike2 = -0.5 * static_cast<double>(qq) * log_2pi - 0.5 * static_cast<double>(qq) * std::log(alpha);
        const double hlike3 = -last_ss_v / (2.0 * alpha);
        const double hp = h0 + hlike2 + hlike3;
        const double log_det_hinv = -last_logdet_H;
        const double p_bvh = hp + 0.5 * log_det_hinv + 0.5 * static_cast<double>(r_tot) * log_2pi;
        const double dfc = static_cast<double>(r_tot) - last_gamma1;
        const double cAIC = -2.0 * h0 + 2.0 * dfc;
        const double rAIC = -2.0 * p_bvh + 4.0;

        SEXP out = PROTECT(Rf_allocVector(VECSXP, 12));
        SEXP beta_h_s = PROTECT(Rf_allocVector(REALSXP, pp));
        SEXP se_beh_s = PROTECT(Rf_allocVector(REALSXP, pp));
        for (int j = 0; j < pp; ++j) {
            REAL(beta_h_s)[j] = ws.beta_vv[static_cast<std::size_t>(j)];
            REAL(se_beh_s)[j] = std::sqrt(std::max(0.0, ws.S_inv(j, j)));
        }
        SEXP v_out_s = PROTECT(Rf_allocVector(REALSXP, qq));
        std::copy_n(ws.v_h0.data(), qq, REAL(v_out_s));

        SET_VECTOR_ELT(out, 0, beta_h_s);
        SET_VECTOR_ELT(out, 1, se_beh_s);
        SET_VECTOR_ELT(out, 2, v_out_s);
        SET_VECTOR_ELT(out, 3, Rf_ScalarReal(alpha));
        SET_VECTOR_ELT(out, 4, Rf_ScalarReal(rho));
        SET_VECTOR_ELT(out, 5, Rf_ScalarInteger(i_count));
        SET_VECTOR_ELT(out, 6, Rf_ScalarReal(h0));
        SET_VECTOR_ELT(out, 7, Rf_ScalarReal(hp));
        SET_VECTOR_ELT(out, 8, Rf_ScalarReal(p_bvh));
        SET_VECTOR_ELT(out, 9, Rf_ScalarReal(cAIC));
        SET_VECTOR_ELT(out, 10, Rf_ScalarReal(rAIC));
        SET_VECTOR_ELT(out, 11, Rf_ScalarReal(convergence));

        UNPROTECT(4);
        return out;
    });
}

} // extern "C"
