// Cox Gamma Frailty Model Engine (C++17 + Eigen + OpenMP, pure .Call ABI)

#include "fhl_linalg_cpp.h"
#include "fhl_native_api_cpp.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

inline const double *gamma_real_ptr(SEXP s, std::vector<double> &scratch) {
    if (TYPEOF(s) == REALSXP) return REAL(s);
    const R_xlen_t len = Rf_xlength(s);
    scratch.resize(static_cast<std::size_t>(len));
    if (TYPEOF(s) == INTSXP || TYPEOF(s) == LGLSXP) {
        const int *ip = INTEGER(s);
        for (R_xlen_t i = 0; i < len; ++i) {
            scratch[static_cast<std::size_t>(i)] =
                (ip[i] == NA_INTEGER) ? NA_REAL : static_cast<double>(ip[i]);
        }
    } else {
        fhl::ProtectGuard pg;
        SEXP s_r = pg.protect(Rf_coerceVector(s, REALSXP));
        if (len > 0) std::memcpy(scratch.data(), REAL(s_r), static_cast<std::size_t>(len) * sizeof(double));
    }
    return scratch.data();
}

inline double gamma_v_minus_expm1(double v) noexcept {
    if (std::abs(v) <= 1e-2) {
        return -v * v * (0.5 + v * ((1.0 / 6.0) + v * ((1.0 / 24.0) +
               v * ((1.0 / 120.0) + v * (1.0 / 720.0)))));
    }
    return v - std::expm1(v);
}

inline double gamma_pair1_over_a3(double v, double a) noexcept {
    if (std::abs(v) <= 5e-2) {
        const double r = v / a;
        const double poly = (1.0 / 3.0) + v * ((1.0 / 3.0) + v * ((11.0 / 60.0) +
                            v * ((13.0 / 180.0) + v * ((19.0 / 840.0) + v * (1.0 / 168.0)))));
        return (r * r * r) * poly;
    }
    return (std::expm1(2.0 * v) - 2.0 * v * std::exp(v)) / (a * a * a);
}

inline void gamma_small_alpha_k2_k21(
    int q_i, double alpha_i, int varnonneg,
    const double *v_seg,
    double *k2_base_ex_out, double *k2_base_out,
    double *k21_rem_out, double *k21_out
) {
    const double nonneg_adj = varnonneg ? alpha_i : 0.0;
    const double ial = 1.0 / alpha_i;
    const double ial2 = ial * ial;
    const double ial3 = ial2 * ial;

    if (alpha_i <= 1e-3) {
        fhl::DoubleDouble sum_vv_ex{};
        for (int r = 0; r < q_i; ++r) sum_vv_ex.add(gamma_v_minus_expm1(v_seg[r]));
        const double sum_ex = sum_vv_ex.to_double();
        const double a2 = alpha_i * alpha_i;
        const double a4 = a2 * a2;
        const double a6 = a4 * a2;
        const double a8 = a4 * a4;
        const double k2_base_ex = sum_ex + static_cast<double>(q_i) * (a2 / 12.0 - a4 / 120.0 + a6 / 252.0 - a8 / 240.0) - nonneg_adj;
        const double k2_base = k2_base_ex + 0.5 * static_cast<double>(q_i) * alpha_i;
        const double k21_rem = ial3 * (2.0 * sum_ex + static_cast<double>(q_i) * (a4 / 60.0 - a6 / 63.0 + a8 / 40.0));
        const double k21 = 0.5 * static_cast<double>(q_i) * ial2 + k21_rem;
        if (k2_base_ex_out) *k2_base_ex_out = k2_base_ex;
        if (k2_base_out) *k2_base_out = k2_base;
        if (k21_rem_out) *k21_rem_out = k21_rem;
        if (k21_out) *k21_out = k21;
    } else {
        const double dp = Rf_digamma(ial);
        const double ddp = Rf_trigamma(ial);
        fhl::DoubleDouble sum_vv_minus_uu{};
        for (int r = 0; r < q_i; ++r) sum_vv_minus_uu.add(v_seg[r] - std::exp(v_seg[r]));
        const double sum_vu = sum_vv_minus_uu.to_double();
        const double k2_base = sum_vu + (static_cast<double>(q_i) * (-std::log(alpha_i) + 1.0 - dp)) - nonneg_adj;
        const double k21 = ial3 * (2.0 * sum_vu + (static_cast<double>(q_i) * ((-2.0 * std::log(alpha_i)) + 3.0 - (2.0 * dp) - (ial * ddp))));
        if (k2_base_ex_out) *k2_base_ex_out = k2_base - 0.5 * static_cast<double>(q_i) * alpha_i;
        if (k2_base_out) *k2_base_out = k2_base;
        if (k21_rem_out) *k21_rem_out = k21 - 0.5 * static_cast<double>(q_i) * ial2;
        if (k21_out) *k21_out = k21;
    }
}

inline double gamma_se_hlike2_comp(
    double a1, int s1, int s2,
    const double *v_h1, const double *u_h1, double pi_const
) {
    fhl::DoubleDouble acc{};
    if (a1 <= 1e-3) {
        const double a2 = a1 * a1, a3 = a2 * a1, a5 = a3 * a2, a7 = a5 * a2;
        const double c_rem = -0.5 * std::log(2.0 * pi_const * a1) - a1 / 12.0 + a3 / 360.0 - a5 / 1260.0 + a7 / 1680.0;
        for (int r = s1; r < s2; ++r) acc.add((gamma_v_minus_expm1(v_h1[r]) / a1) + c_rem);
    } else {
        const double i_alp1 = 1.0 / a1;
        const double c_alp1 = -Rf_lgammafn(i_alp1) - (i_alp1 * std::log(a1));
        for (int r = s1; r < s2; ++r) acc.add(((v_h1[r] - u_h1[r]) / a1) + c_alp1);
    }
    return acc.to_double();
}

inline double gamma_se_hlike2_cancel_comp(
    double a1, int s1, int s2,
    const double *v_h1, const double *u_h1, double pi_const
) {
    fhl::DoubleDouble acc{};
    if (a1 <= 1e-3) {
        const double a2 = a1 * a1, a3 = a2 * a1, a5 = a3 * a2, a7 = a5 * a2;
        const double stir_rem = -a1 / 12.0 + a3 / 360.0 - a5 / 1260.0 + a7 / 1680.0;
        for (int r = s1; r < s2; ++r) acc.add((gamma_v_minus_expm1(v_h1[r]) / a1) - 0.5 * v_h1[r] + stir_rem);
    } else {
        const double i_alp1 = 1.0 / a1;
        const double c_alp1 = -Rf_lgammafn(i_alp1) - (i_alp1 * std::log(a1)) + 0.5 * std::log(2.0 * pi_const * a1);
        for (int r = s1; r < s2; ++r) acc.add(((v_h1[r] - u_h1[r]) / a1) - 0.5 * v_h1[r] + c_alp1);
    }
    return acc.to_double();
}

inline bool invert_lower_chol_inplace(Eigen::MatrixXd &A, int Q, std::vector<double> &p1_buf) {
    if (Q <= 0) return true;
    constexpr int kInvBlock = 48;
    const int n_blk = (Q + kInvBlock - 1) / kInvBlock;
    const std::size_t need = static_cast<std::size_t>(Q) * static_cast<std::size_t>(kInvBlock);
    if (p1_buf.size() < need) p1_buf.resize(need);

    for (int b = n_blk - 1; b >= 0; --b) {
        const int j0 = b * kInvBlock;
        const int bs = std::min(kInvBlock, Q - j0);
        const int rem = Q - (j0 + bs);
        for (int j = j0; j < j0 + bs; ++j) {
            const double inv_jj = 1.0 / A(j, j);
            A(j, j) = inv_jj;
            const int tail_len = (j0 + bs) - 1 - j;
            if (tail_len > 0) {
                A.col(j).segment(j + 1, tail_len) *= -inv_jj;
                for (int k_col = j + 1; k_col < j0 + bs; ++k_col) {
                    const double x_kj = A(k_col, j) / A(k_col, k_col);
                    A(k_col, j) = x_kj;
                    if (x_kj != 0.0) {
                        const int rem_in = (j0 + bs) - 1 - k_col;
                        if (rem_in > 0) {
                            A.col(j).segment(k_col + 1, rem_in).noalias() -=
                                x_kj * A.col(k_col).segment(k_col + 1, rem_in);
                        }
                    }
                }
            }
        }
        if (rem > 0) {
            Eigen::Map<Eigen::MatrixXd> P_map(p1_buf.data(), rem, bs);
            auto L21 = A.block(j0 + bs, j0, rem, bs);
            auto L22_inv = A.block(j0 + bs, j0 + bs, rem, rem);
            auto L11_inv = A.block(j0, j0, bs, bs);
            P_map.noalias() = L22_inv.triangularView<Eigen::Lower>() * L21;
            P_map *= -1.0;
            L21.noalias() = P_map * L11_inv.triangularView<Eigen::Lower>();
        }
    }

    double d11_buf[kInvBlock * kInvBlock];
    for (int j0 = 0; j0 < Q; j0 += kInvBlock) {
        const int bs = std::min(kInvBlock, Q - j0);
        const int rem = Q - (j0 + bs);
        auto L11 = A.block(j0, j0, bs, bs);
        Eigen::Map<Eigen::MatrixXd> L11_tr(p1_buf.data(), bs, bs);
        L11_tr.setZero();
        L11_tr.triangularView<Eigen::Lower>() = L11;
        Eigen::Map<Eigen::MatrixXd> P11(d11_buf, bs, bs);
        P11.noalias() = L11_tr.transpose() * L11_tr;
        if (rem > 0) {
            auto L21 = A.block(j0 + bs, j0, rem, bs);
            auto L22 = A.block(j0 + bs, j0 + bs, rem, rem);
            P11.noalias() += L21.transpose() * L21;
            Eigen::Map<Eigen::MatrixXd> P21(p1_buf.data(), rem, bs);
            P21.noalias() = L22.triangularView<Eigen::Lower>().transpose() * L21;
            L21 = P21;
        }
        L11 = P11;
    }
    A.triangularView<Eigen::StrictlyUpper>() = A.triangularView<Eigen::StrictlyLower>().transpose();
    for (std::size_t idx = 0; idx < static_cast<std::size_t>(Q) * static_cast<std::size_t>(Q); ++idx) {
        if (!std::isfinite(A.data()[idx])) return false;
    }
    return true;
}

inline void extract_hinv_panel(
    int p, int Q,
    const double *S_inv,
    const double *P_bz,
    const Eigen::MatrixXd &H_zz_inv_full,
    int j0, int ncols,
    double *W_out
) {
    const int k_tot = p + Q;
    std::fill_n(W_out, static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(ncols), 0.0);
    for (int c = 0; c < ncols; ++c) {
        const int j = j0 + c;
        double *wcol = W_out + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
        if (j < p) {
            for (int r = 0; r < p; ++r) wcol[r] = S_inv[r + static_cast<std::size_t>(j) * static_cast<std::size_t>(p)];
            for (int r = 0; r < Q; ++r) wcol[p + r] = P_bz[j + static_cast<std::size_t>(r) * static_cast<std::size_t>(p)];
        } else {
            const int cz = j - p;
            for (int r = 0; r < p; ++r) wcol[r] = P_bz[r + static_cast<std::size_t>(cz) * static_cast<std::size_t>(p)];
            std::copy_n(H_zz_inv_full.col(cz).data(), Q, wcol + p);
        }
    }
}

inline void apply_hinv_cols(
    int p, int Q,
    const double *S_inv,
    const double *P_bz,
    const Eigen::MatrixXd &H_zz_inv_full,
    int ncols,
    const double *Y_in,
    double *A_out,
    std::vector<double> &tmp_buf
) {
    const int k_tot = p + Q;
    if (ncols <= 0 || k_tot <= 0) return;
    Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Yb(Y_in, p, ncols, Eigen::OuterStride<>(k_tot));
    Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Yz(Y_in + p, Q, ncols, Eigen::OuterStride<>(k_tot));
    Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> Ab(A_out, p, ncols, Eigen::OuterStride<>(k_tot));
    Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> Az(A_out + p, Q, ncols, Eigen::OuterStride<>(k_tot));

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> Si_map(S_inv, p, p);
        Ab.noalias() = Si_map * Yb;
        if (Q > 0) {
            Eigen::Map<const Eigen::MatrixXd> Pbz_map(P_bz, p, Q);
            Ab.noalias() += Pbz_map * Yz;
        }
    }
    if (Q > 0) {
        Az.noalias() = H_zz_inv_full * Yz;
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> Pbz_map(P_bz, p, Q);
            const std::size_t need = static_cast<std::size_t>(Q) * static_cast<std::size_t>(ncols);
            if (tmp_buf.size() < need) tmp_buf.resize(need);
            Eigen::Map<Eigen::MatrixXd> T_map(tmp_buf.data(), Q, ncols);
            T_map.noalias() = Pbz_map.transpose() * Yb;
            Az.noalias() += T_map;
        }
    }
}

struct GammaWorkspace {
    fhl::XZDesign xz;
    fhl::RiskSetView risk;
    fhl::RiskWorkspace risk_ws;
    fhl::GramWorkspace gram_ws;
    fhl::SchurSolver solver;

    std::vector<double> del_buf, di_buf, beta_init_buf, v_init_buf, alpha_init_buf;
    std::vector<int> act_comp, act_q_flag, act_idx, comp_of_r, is_small, cap_curr, free_idx;
    std::vector<double> beta_curr, v_curr, alpha_curr, alpha_fin;
    std::vector<double> iD_diag, d_diag0, d_diag1, v_h0_eff, iu_h0, U_diag0, U_diag, R_diag, sd;
    std::vector<double> xb, zv, eta, expeta, tM_exp, cla0, as_vec, clam0, res_v;
    std::vector<double> expeta_cache, tM_exp_cache, cla0_cache;
    std::vector<double> dft, step, u_h_vec, zd;
    std::vector<double> k2_curr, k22_curr, k2_vec, Hess_a, H_free, k2_free, step_free, Hess_inv;

    // mord == 1
    std::vector<double> dv_db, xz_k, dmu0_k, tM_dmu0, dcla0b_k, dc_k, da_k;
    std::vector<double> ad1_vec, dQ_tr_vec;
    std::vector<const double *> dw_ptrs, db_ptrs, da_ptrs;

    // Dense Q <= 2000
    std::vector<double> H0, H, Hinv, invt, T_zz, dinv, W_inv_cache, Hu;

    // Tier-L (Q > 2000) & panel-of-64
    std::vector<double> H0_bb, H0_bz, S_bb, S_inv, Wb, P_bz, B_sc, Wb_sc;
    std::vector<double> u_z, rhs_sc, c_sc, dv_sc, W_inv_diag, K_bp;
    std::vector<double> mu_vec, mu_z, precond_diag;
    std::vector<double> W_pan, Y1_pan, A1_pan, Y2_pan, Y11_pan, E_pan, tmp_pan, chol_inv_buf;

    // multire_derivs buffers
    std::vector<double> k2_base_arr, k2_base_ex_arr, k21_arr;
    std::vector<double> c_vh_all, dv_all, z_dv_all, dexpeta_all, tM_dexp_all, dcla0_all, dBi_all, dAs_all;
    std::vector<double> G1_all, G2_ij;
    std::vector<double> H0_zz_dv_all, R_over_a, Q_mat, QG1_tmp, diag_QQ_all, diag_HQ_all;
    std::vector<double> G1_j_zz_dvi, rhs_total, ddv, z_ddv, dWi_zdv, Wi_zddv, tM_dWi_zdv, tM_Wi_zddv;
    std::vector<double> ddcla0, ddBi, ddWi, ddAs, d0_B_j, d0_M_jr;

    // se_core
    std::vector<double> a_se, u_h1, d_diag_se, iA_diag, se_lam_num;

    bool have_cache = false;

    void init_sizes(int n, int p, int Q, int m, int nrand, bool is_tier_l, int mord, int dord, bool varfixed, bool exact_deriv) {
        const int k_tot = p + Q;
        const std::size_t sn = static_cast<std::size_t>(std::max(1, n));
        const std::size_t sp = static_cast<std::size_t>(std::max(1, p));
        const std::size_t sq = static_cast<std::size_t>(std::max(1, Q));
        const std::size_t sm = static_cast<std::size_t>(std::max(1, m));
        const std::size_t sk = static_cast<std::size_t>(std::max(1, k_tot));
        const std::size_t sr = static_cast<std::size_t>(std::max(1, nrand));

        act_comp.resize(sr);
        act_q_flag.resize(sq);
        act_idx.resize(sq);
        comp_of_r.resize(sq);
        is_small.resize(sr);
        cap_curr.resize(sr);
        free_idx.resize(sr);

        beta_curr.resize(sp);
        v_curr.resize(sq);
        alpha_curr.resize(sr);
        alpha_fin.resize(sr);
        iD_diag.resize(sq);
        d_diag0.resize(sq);
        d_diag1.resize(sq);
        v_h0_eff.resize(sq);
        iu_h0.resize(sq);
        U_diag0.resize(sq);
        U_diag.resize(sq);
        R_diag.resize(sq);
        sd.resize(sq);

        xb.resize(sn);
        zv.resize(sn);
        eta.resize(sn);
        expeta.resize(sn);
        tM_exp.resize(sm);
        cla0.resize(sm);
        as_vec.resize(sm);
        clam0.resize(sn);
        res_v.resize(sn);
        expeta_cache.resize(sn);
        tM_exp_cache.resize(sm);
        cla0_cache.resize(sm);
        dft.resize(sk);
        step.resize(sk);
        u_h_vec.resize(sq);
        if (dord == 2) zd.resize(sq);

        k2_curr.resize(sr);
        k22_curr.resize(sr);
        k2_vec.resize(sr);
        Hess_a.resize(sr * sr);
        H_free.resize(sr * sr);
        k2_free.resize(sr);
        step_free.resize(sr);
        Hess_inv.resize(sr * sr);

        if (mord == 1 && p > 0) {
            dv_db.resize(sq);
            xz_k.resize(sn);
            dmu0_k.resize(sp * sn);
            tM_dmu0.resize(sm);
            dcla0b_k.resize(sm);
            dc_k.resize(sp * sn);
            da_k.resize(sp * sm);
            ad1_vec.resize(sp);
            if (exact_deriv) dQ_tr_vec.resize(sp);
            dw_ptrs.resize(sp);
            db_ptrs.resize(sp);
            da_ptrs.resize(sp);
        }

        if (!is_tier_l) {
            const std::size_t kk = sk * sk;
            const std::size_t qq = sq * sq;
            H0.resize(kk);
            H.resize(kk);
            Hinv.resize(kk);
            invt.resize(qq);
            if (mord == 1 && p > 0) {
                T_zz.resize(qq);
                dinv.resize(qq);
                W_inv_cache.resize(qq);
            }
        } else {
            H0_bb.resize(sp * sp);
            H0_bz.resize(sp * sq);
            S_bb.resize(sp * sp);
            S_inv.resize(sp * sp);
            Wb.resize(sq * sp);
            P_bz.resize(sp * sq);
            B_sc.resize(sq * sp);
            Wb_sc.resize(sq * sp);
            u_z.resize(sq);
            rhs_sc.resize(sq);
            c_sc.resize(sq);
            dv_sc.resize(sq);
            W_inv_diag.resize(sq);
            K_bp.resize(sp * sq);
            mu_vec.resize(sn);
            mu_z.resize(sq);
            precond_diag.resize(sq);
        }

        k2_base_arr.resize(sr);
        k2_base_ex_arr.resize(sr);
        k21_arr.resize(sr);
        if (!varfixed) {
            c_vh_all.resize(sr * sq);
            dv_all.resize(sr * sq);
            z_dv_all.resize(sr * sn);
            dexpeta_all.resize(sr * sn);
            tM_dexp_all.resize(sr * sm);
            dcla0_all.resize(sr * sm);
            dBi_all.resize(sr * sn);
            dAs_all.resize(sr * sm);
            G1_j_zz_dvi.resize(sq);
            rhs_total.resize(sq);
            ddv.resize(sq);
            z_ddv.resize(sn);
            dWi_zdv.resize(sn);
            Wi_zddv.resize(sn);
            tM_dWi_zdv.resize(sm);
            tM_Wi_zddv.resize(sm);
            ddcla0.resize(sm);
            ddBi.resize(sn);
            ddWi.resize(sn);
            ddAs.resize(sm);
        }

        a_se.resize(sr);
        u_h1.resize(sq);
        d_diag_se.resize(sq);
        iA_diag.resize(sq);
        se_lam_num.resize(sr);
        risk_ws.ensure(m, n);
    }
};

bool gamma_1buf_phase1(
    GammaWorkspace &ws,
    int p, int Q,
    bool use_scaled,
    const double *d_diag,
    const double *iD_diag,
    const double *H0_bb,
    const double *H0_bz,
    const double *rhs_b,
    const double *rhs_z,
    int *Q_act_out,
    double *logdet_1_out,
    double *logdet_S_out,
    double *step_b_out,
    double *step_z_out
) {
    Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
    if (Q == 0) {
        if (Q_act_out) *Q_act_out = 0;
        if (logdet_1_out) *logdet_1_out = 0.0;
        if (p == 0) {
            if (logdet_S_out) *logdet_S_out = 0.0;
            return true;
        }
        std::copy_n(H0_bb, static_cast<std::size_t>(p) * static_cast<std::size_t>(p), ws.S_bb.data());
        Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
        if (llt_s.info() != Eigen::Success) return false;
        double lds = 0.0;
        for (int i = 0; i < p; ++i) {
            if (!std::isfinite(S_map(i, i)) || S_map(i, i) <= 0.0) return false;
            lds += std::log(S_map(i, i));
        }
        if (logdet_S_out) *logdet_S_out = 2.0 * lds;
        Eigen::Map<Eigen::MatrixXd> Si_map(ws.S_inv.data(), p, p);
        Si_map.setIdentity();
        llt_s.solveInPlace(Si_map);
        if (rhs_b && step_b_out) {
            Eigen::Map<Eigen::VectorXd>(step_b_out, p).noalias() =
                Si_map * Eigen::Map<const Eigen::VectorXd>(rhs_b, p);
        }
        return true;
    }

    if (!use_scaled) {
        if (Q_act_out) *Q_act_out = Q;
        for (int r = 0; r < Q; ++r) {
            buf(r, r) += iD_diag[r];
            if (!std::isfinite(buf(r, r)) || buf(r, r) <= 0.0) return false;
        }
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_zz(buf);
        if (llt_zz.info() != Eigen::Success) return false;
        double ld_zz = 0.0;
        for (int i = 0; i < Q; ++i) {
            const double dii = buf(i, i);
            if (!std::isfinite(dii) || dii <= 0.0) return false;
            ld_zz += std::log(dii);
        }
        if (logdet_1_out) *logdet_1_out = 2.0 * ld_zz;

        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> Hbz_map(H0_bz, p, Q);
            Eigen::Map<Eigen::MatrixXd> Wb_map(ws.Wb.data(), Q, p);
            Wb_map = Hbz_map.transpose();
            llt_zz.solveInPlace(Wb_map);
        }
        if (rhs_z) {
            Eigen::Map<Eigen::VectorXd> uz_map(ws.u_z.data(), Q);
            uz_map = Eigen::Map<const Eigen::VectorXd>(rhs_z, Q);
            llt_zz.solveInPlace(uz_map);
        }

        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> Hbb_map(H0_bb, p, p);
            Eigen::Map<const Eigen::MatrixXd> Hbz_map(H0_bz, p, Q);
            Eigen::Map<const Eigen::MatrixXd> Wb_map(ws.Wb.data(), Q, p);
            Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
            S_map.noalias() = Hbb_map - Hbz_map * Wb_map;
            for (int j = 0; j < p; ++j) {
                for (int i = j + 1; i < p; ++i) {
                    const double avg = 0.5 * (S_map(i, j) + S_map(j, i));
                    S_map(i, j) = avg;
                    S_map(j, i) = avg;
                }
            }
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
            if (llt_s.info() != Eigen::Success) return false;
            double lds = 0.0;
            for (int i = 0; i < p; ++i) {
                if (!std::isfinite(S_map(i, i)) || S_map(i, i) <= 0.0) return false;
                lds += std::log(S_map(i, i));
            }
            if (logdet_S_out) *logdet_S_out = 2.0 * lds;
            Eigen::Map<Eigen::MatrixXd> Si_map(ws.S_inv.data(), p, p);
            Si_map.setIdentity();
            llt_s.solveInPlace(Si_map);
            Eigen::Map<Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, Q);
            Pbz_map.noalias() = -Si_map * Wb_map.transpose();

            if (rhs_b && (step_b_out || step_z_out)) {
                Eigen::VectorXd rs = Eigen::Map<const Eigen::VectorXd>(rhs_b, p);
                if (rhs_z) {
                    rs.noalias() -= Hbz_map * Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), Q);
                }
                Eigen::VectorXd sb = Si_map * rs;
                if (step_b_out) std::copy_n(sb.data(), p, step_b_out);
                if (step_z_out) {
                    Eigen::Map<Eigen::VectorXd> sz(step_z_out, Q);
                    if (rhs_z) sz.noalias() = Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), Q) - Wb_map * sb;
                    else sz.noalias() = -(Wb_map * sb);
                }
            }
        } else {
            if (logdet_S_out) *logdet_S_out = 0.0;
            if (rhs_z && step_z_out) std::copy_n(ws.u_z.data(), Q, step_z_out);
        }

        return invert_lower_chol_inplace(buf, Q, ws.chol_inv_buf);
    }

    // Scaled path
    int Q_act = 0;
    for (int r = 0; r < Q; ++r) {
        if (d_diag[r] > 0.0) {
            ws.act_idx[static_cast<std::size_t>(Q_act)] = r;
            ws.sd[static_cast<std::size_t>(Q_act)] = std::sqrt(d_diag[r]);
            ++Q_act;
        }
    }
    if (Q_act_out) *Q_act_out = Q_act;
    std::fill_n(ws.R_diag.data(), Q, 0.0);
    if (p > 0) {
        std::fill_n(ws.Wb.data(), static_cast<std::size_t>(Q) * static_cast<std::size_t>(p), 0.0);
        std::fill_n(ws.P_bz.data(), static_cast<std::size_t>(p) * static_cast<std::size_t>(Q), 0.0);
    }
    if (step_z_out) std::fill_n(step_z_out, Q, 0.0);

    if (Q_act == 0) {
        if (logdet_1_out) *logdet_1_out = 0.0;
        if (p == 0) {
            if (logdet_S_out) *logdet_S_out = 0.0;
            return true;
        }
        std::copy_n(H0_bb, static_cast<std::size_t>(p) * static_cast<std::size_t>(p), ws.S_bb.data());
        Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
        if (llt_s.info() != Eigen::Success) return false;
        double lds = 0.0;
        for (int i = 0; i < p; ++i) {
            if (!std::isfinite(S_map(i, i)) || S_map(i, i) <= 0.0) return false;
            lds += std::log(S_map(i, i));
        }
        if (logdet_S_out) *logdet_S_out = 2.0 * lds;
        Eigen::Map<Eigen::MatrixXd> Si_map(ws.S_inv.data(), p, p);
        Si_map.setIdentity();
        llt_s.solveInPlace(Si_map);
        if (rhs_b && step_b_out) {
            Eigen::Map<Eigen::VectorXd>(step_b_out, p).noalias() =
                Si_map * Eigen::Map<const Eigen::VectorXd>(rhs_b, p);
        }
        return true;
    }

    for (int b = 0; b < Q_act; ++b) {
        const int cb = ws.act_idx[static_cast<std::size_t>(b)];
        const double sdb = ws.sd[static_cast<std::size_t>(b)];
        for (int a = 0; a < Q_act; ++a) {
            const int ca = ws.act_idx[static_cast<std::size_t>(a)];
            buf(a, b) = ((a == b) ? 1.0 : 0.0) + ws.sd[static_cast<std::size_t>(a)] * buf(ca, cb) * sdb;
        }
    }

    auto W_block = buf.topLeftCorner(Q_act, Q_act);
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_w(W_block);
    if (llt_w.info() != Eigen::Success) return false;
    double ldw = 0.0;
    for (int i = 0; i < Q_act; ++i) {
        const double dii = W_block(i, i);
        if (!std::isfinite(dii) || dii <= 0.0) return false;
        ldw += std::log(dii);
    }
    if (logdet_1_out) *logdet_1_out = 2.0 * ldw;

    if (p > 0) {
        for (int j = 0; j < p; ++j) {
            for (int a = 0; a < Q_act; ++a) {
                ws.B_sc[static_cast<std::size_t>(a) + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q_act)] =
                    ws.sd[static_cast<std::size_t>(a)] * H0_bz[static_cast<std::size_t>(j) + static_cast<std::size_t>(p) * static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)])];
            }
        }
        Eigen::Map<const Eigen::MatrixXd> Bsc_map(ws.B_sc.data(), Q_act, p);
        Eigen::Map<Eigen::MatrixXd> Wbsc_map(ws.Wb_sc.data(), Q_act, p);
        Wbsc_map = Bsc_map;
        llt_w.solveInPlace(Wbsc_map);
    }
    if (rhs_z) {
        for (int a = 0; a < Q_act; ++a) {
            ws.rhs_sc[static_cast<std::size_t>(a)] =
                ws.sd[static_cast<std::size_t>(a)] * rhs_z[ws.act_idx[static_cast<std::size_t>(a)]];
        }
        Eigen::Map<Eigen::VectorXd> uz_sc(ws.u_z.data(), Q_act);
        uz_sc = Eigen::Map<const Eigen::VectorXd>(ws.rhs_sc.data(), Q_act);
        llt_w.solveInPlace(uz_sc);
    }

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> Hbb_map(H0_bb, p, p);
        Eigen::Map<const Eigen::MatrixXd> Bsc_map(ws.B_sc.data(), Q_act, p);
        Eigen::Map<const Eigen::MatrixXd> Wbsc_map(ws.Wb_sc.data(), Q_act, p);
        Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
        S_map.noalias() = Hbb_map - Bsc_map.transpose() * Wbsc_map;
        for (int j = 0; j < p; ++j) {
            for (int i = j + 1; i < p; ++i) {
                const double avg = 0.5 * (S_map(i, j) + S_map(j, i));
                S_map(i, j) = avg;
                S_map(j, i) = avg;
            }
        }
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
        if (llt_s.info() != Eigen::Success) return false;
        double lds = 0.0;
        for (int i = 0; i < p; ++i) {
            if (!std::isfinite(S_map(i, i)) || S_map(i, i) <= 0.0) return false;
            lds += std::log(S_map(i, i));
        }
        if (logdet_S_out) *logdet_S_out = 2.0 * lds;
        Eigen::Map<Eigen::MatrixXd> Si_map(ws.S_inv.data(), p, p);
        Si_map.setIdentity();
        llt_s.solveInPlace(Si_map);

        for (int j = 0; j < p; ++j) {
            for (int a = 0; a < Q_act; ++a) {
                ws.Wb[static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)]) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(j)] =
                    ws.sd[static_cast<std::size_t>(a)] * Wbsc_map(a, j);
            }
        }
        Eigen::Map<const Eigen::MatrixXd> Wb_map(ws.Wb.data(), Q, p);
        Eigen::Map<Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, Q);
        Pbz_map.noalias() = -Si_map * Wb_map.transpose();

        if (rhs_b && (step_b_out || step_z_out)) {
            Eigen::VectorXd rs = Eigen::Map<const Eigen::VectorXd>(rhs_b, p);
            if (rhs_z) rs.noalias() -= Bsc_map.transpose() * Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), Q_act);
            Eigen::VectorXd sb = Si_map * rs;
            if (step_b_out) std::copy_n(sb.data(), p, step_b_out);
            if (step_z_out) {
                Eigen::VectorXd tmp_sc = -(Wbsc_map * sb);
                if (rhs_z) tmp_sc.noalias() += Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), Q_act);
                for (int a = 0; a < Q_act; ++a) {
                    step_z_out[ws.act_idx[static_cast<std::size_t>(a)]] = ws.sd[static_cast<std::size_t>(a)] * tmp_sc[a];
                }
            }
        }
    } else {
        if (logdet_S_out) *logdet_S_out = 0.0;
        if (rhs_z && step_z_out) {
            for (int a = 0; a < Q_act; ++a) {
                step_z_out[ws.act_idx[static_cast<std::size_t>(a)]] =
                    ws.sd[static_cast<std::size_t>(a)] * ws.u_z[static_cast<std::size_t>(a)];
            }
        }
    }

    if (Q_act < Q) {
        Eigen::MatrixXd W_tmp = buf.topLeftCorner(Q_act, Q_act);
        if (!invert_lower_chol_inplace(W_tmp, Q_act, ws.chol_inv_buf)) return false;
        buf.topLeftCorner(Q_act, Q_act) = W_tmp;
    } else {
        if (!invert_lower_chol_inplace(buf, Q, ws.chol_inv_buf)) return false;
    }

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> Si_map(ws.S_inv.data(), p, p);
        Eigen::Map<const Eigen::MatrixXd> Wbsc_map(ws.Wb_sc.data(), Q_act, p);
        Eigen::Map<Eigen::MatrixXd> Kbp_map(ws.K_bp.data(), p, Q_act);
        Kbp_map.noalias() = Si_map * Wbsc_map.transpose();
        for (int a = 0; a < Q_act; ++a) {
            double adj_aa = 0.0;
            for (int j = 0; j < p; ++j) adj_aa += Wbsc_map(a, j) * Kbp_map(j, a);
            ws.W_inv_diag[static_cast<std::size_t>(a)] = buf(a, a);
            ws.R_diag[static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)])] = (1.0 - buf(a, a)) - adj_aa;
        }
    } else {
        for (int a = 0; a < Q_act; ++a) {
            ws.W_inv_diag[static_cast<std::size_t>(a)] = buf(a, a);
            ws.R_diag[static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)])] = 1.0 - buf(a, a);
        }
    }
    return true;
}

inline void gamma_scatter_winv(GammaWorkspace &ws, int Q, int Q_act, bool use_scaled) {
    if (!use_scaled || Q == 0) return;
    Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
    if (Q_act == 0) {
        buf.setZero();
        return;
    }
    for (int b = Q_act - 1; b >= 0; --b) {
        const int cb = ws.act_idx[static_cast<std::size_t>(b)];
        const double sdb = ws.sd[static_cast<std::size_t>(b)];
        for (int a = Q_act - 1; a >= 0; --a) {
            const int ca = ws.act_idx[static_cast<std::size_t>(a)];
            buf(ca, cb) = ws.sd[static_cast<std::size_t>(a)] * buf(a, b) * sdb;
        }
    }
    if (Q_act < Q) {
        std::fill_n(ws.act_q_flag.data(), Q, 0);
        for (int a = 0; a < Q_act; ++a) ws.act_q_flag[static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)])] = 1;
        for (int c = 0; c < Q; ++c) {
            if (!ws.act_q_flag[static_cast<std::size_t>(c)]) {
                buf.col(c).setZero();
            } else {
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) buf(r, c) = 0.0;
                }
            }
        }
    }
}

inline bool gamma_1buf_phase2_to_hzz(GammaWorkspace &ws, int p, int Q) {
    if (p <= 0 || Q <= 0) return true;
    Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
    const std::size_t pp = static_cast<std::size_t>(p) * static_cast<std::size_t>(p);
    Eigen::MatrixXd Sinv_chol(p, p);
    std::copy_n(ws.S_inv.data(), pp, Sinv_chol.data());
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_si(Sinv_chol);
    if (llt_si.info() != Eigen::Success) return false;
    Eigen::Map<const Eigen::MatrixXd> Wb_map(ws.Wb.data(), Q, p);
    Eigen::MatrixXd WbL(Q, p);
    WbL.noalias() = Wb_map * Sinv_chol.triangularView<Eigen::Lower>();
    buf.selfadjointView<Eigen::Lower>().rankUpdate(WbL, 1.0);
    buf.triangularView<Eigen::StrictlyUpper>() = buf.triangularView<Eigen::StrictlyLower>().transpose();
    return true;
}

// Compute dispersion score k2_out and optionally nrand x nrand Hessian Hess_out.
// For Q <= 2000: uses dense H0, Hinv, invt (with zero Hd_all bloat and zero G1_all if !Hess_out).
// For Q > 2000: uses 1 schur_buffer(Q) (already holding H^{ZZ} on entry when Hess_out or dord>=1),
//               S_inv, P_bz, R_diag, and panel-of-64 matrix-free operators (zero k_tot^2 matrices).
int gamma_eval_multire_derivs(
    GammaWorkspace &ws,
    int n, int p, int nrand, const int *q, const int *qcum, int Q,
    const double *di,
    const double *expeta, const double *tM_exp, const double *cla0, const double *as_vec,
    const double *clam0, const double *v_h, const double *u_h,
    const double *alpha_h, const double *iD_diag, const int *act_comp,
    const double *H0, const double *Hinv, const double *invt, const double *zd,
    int dord, int varnonneg, bool is_tier_l,
    double *k2_out, double *Hess_out
) {
    const int k_tot = p + Q;
    const int m = ws.risk.m;
    const fhl::XZDesignView xzv = ws.xz.view();
    if (k2_out) std::fill_n(k2_out, nrand, 0.0);
    if (Hess_out) std::fill_n(Hess_out, static_cast<std::size_t>(nrand) * static_cast<std::size_t>(nrand), 0.0);
    if (nrand <= 0 || Q <= 0) return 1;

    double min_act_a = R_PosInf;
    for (int i = 0; i < nrand; ++i) {
        ws.is_small[static_cast<std::size_t>(i)] = (act_comp[i] && alpha_h[i] <= 1e-3) ? 1 : 0;
        if (act_comp[i] && alpha_h[i] < min_act_a) min_act_a = alpha_h[i];
        for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
            ws.comp_of_r[static_cast<std::size_t>(r)] = i;
            ws.act_q_flag[static_cast<std::size_t>(r)] = act_comp[i] ? 1 : 0;
        }
    }
    const bool use_small_path = (min_act_a <= 1e-3);

    // Dense Q <= 2000 precomputations for small-alpha path
    if (!is_tier_l && use_small_path) {
        const std::size_t qq_len = static_cast<std::size_t>(Q) * static_cast<std::size_t>(Q);
        const std::size_t qk_len = static_cast<std::size_t>(Q) * static_cast<std::size_t>(k_tot);
        ws.H0_zz_dv_all.resize(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(Q));
        ws.R_over_a.resize(qq_len);
        std::fill_n(ws.R_over_a.data(), qq_len, 0.0);
        if (Q > 0 && k_tot > 0) {
            Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> H0_bot(H0 + p, Q, k_tot, Eigen::OuterStride<>(k_tot));
            Eigen::Map<const Eigen::MatrixXd> Hi_cols(Hinv + static_cast<std::size_t>(p) * static_cast<std::size_t>(k_tot), k_tot, Q);
            Eigen::Map<Eigen::MatrixXd>(ws.R_over_a.data(), Q, Q).noalias() = H0_bot * Hi_cols;
            for (int c = 0; c < Q; ++c) {
                double *rcol = ws.R_over_a.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q);
                if (!ws.act_q_flag[static_cast<std::size_t>(c)]) {
                    std::fill_n(rcol, Q, 0.0);
                    continue;
                }
                const double ic = iD_diag[c];
                for (int r = 0; r < Q; ++r) rcol[r] = ws.act_q_flag[static_cast<std::size_t>(r)] ? (rcol[r] * ic) : 0.0;
            }
        }
        if (Hess_out) {
            ws.Q_mat.resize(qk_len);
            ws.QG1_tmp.resize(qk_len);
            ws.diag_QQ_all.resize(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(Q));
            ws.diag_HQ_all.resize(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(Q));
            for (int k = 0; k < k_tot; ++k) {
                for (int r = 0; r < Q; ++r) {
                    ws.Q_mat[static_cast<std::size_t>(r) + static_cast<std::size_t>(k) * static_cast<std::size_t>(Q)] =
                        ws.act_q_flag[static_cast<std::size_t>(r)]
                            ? ((u_h[r] * iD_diag[r]) * Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(k) * static_cast<std::size_t>(k_tot)])
                            : 0.0;
                }
            }
        }
    } else if (is_tier_l && Hess_out && use_small_path) {
        ws.H0_zz_dv_all.resize(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(Q));
        ws.diag_QQ_all.resize(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(Q));
        ws.diag_HQ_all.resize(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(Q));
    }

    // Fast exit for dord == 0 && !Hess_out (0 G1/Hd matrices needed!)
    if (dord == 0 && !Hess_out) {
        for (int i = 0; i < nrand; ++i) {
            if (!act_comp[i]) continue;
            const int s1 = qcum[i], s2 = qcum[i + 1];
            const double alpha_i = alpha_h[i], ial = 1.0 / alpha_i, ial2 = ial * ial;
            double k2_b_ex = 0.0, k2_b = 0.0;
            gamma_small_alpha_k2_k21(q[i], alpha_i, varnonneg, v_h + s1, &k2_b_ex, &k2_b, nullptr, nullptr);
            if (k2_out) {
                if (use_small_path && ws.is_small[static_cast<std::size_t>(i)]) {
                    fhl::DoubleDouble r_sum_ial{};
                    for (int r = s1; r < s2; ++r) {
                        r_sum_ial.add(is_tier_l
                            ? (ws.R_diag[static_cast<std::size_t>(r)] * ial)
                            : ws.R_over_a[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)]);
                    }
                    k2_out[i] = -(ial2 * k2_b_ex) - 0.5 * r_sum_ial.to_double();
                } else {
                    fhl::DoubleDouble sum_hu{};
                    const Eigen::MatrixXd *H_buf_ptr = is_tier_l ? &ws.solver.schur_buffer(Q) : nullptr;
                    for (int r = s1; r < s2; ++r) {
                        const double hrr = is_tier_l
                            ? (*H_buf_ptr)(r, r)
                            : Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                        sum_hu.add((u_h[r] * ial2) * hrr);
                    }
                    k2_out[i] = -(ial2 * k2_b) + 0.5 * sum_hu.to_double();
                }
            }
        }
        return 1;
    }

    // Pass 1: 1st-order vectors for all active components
    const std::size_t kk_len = static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot);
    const bool need_dense_G1 = (!is_tier_l && Hess_out != nullptr);
    if (need_dense_G1) {
        ws.G1_all.resize(static_cast<std::size_t>(nrand) * kk_len);
    }

    std::vector<int> act_list;
    std::vector<const double *> dw_batch, db_batch, da_batch;
    std::vector<double> dk3_arr(static_cast<std::size_t>(nrand), 0.0);

    for (int i = 0; i < nrand; ++i) {
        if (!act_comp[i]) continue;
        const int s1 = qcum[i], s2 = qcum[i + 1];
        const double alpha_i = alpha_h[i], ial = 1.0 / alpha_i, ial2 = ial * ial;
        double k2_b_ex = 0.0, k2_b = 0.0, k21_v = 0.0;
        gamma_small_alpha_k2_k21(q[i], alpha_i, varnonneg, v_h + s1, &k2_b_ex, &k2_b, nullptr, &k21_v);
        ws.k2_base_ex_arr[static_cast<std::size_t>(i)] = k2_b_ex;
        ws.k2_base_arr[static_cast<std::size_t>(i)] = k2_b;
        ws.k21_arr[static_cast<std::size_t>(i)] = k21_v;

        double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
        double *dv_i = ws.dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
        double *z_dv_i = ws.z_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        double *dexpeta_i = ws.dexpeta_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        double *tM_dexp_i = ws.tM_dexp_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
        double *dcla0_i = ws.dcla0_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
        double *dBi_i = ws.dBi_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        double *dAs_i = ws.dAs_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);

        std::fill_n(c_vh_i, Q, 0.0);
        for (int r = s1; r < s2; ++r) c_vh_i[r] = ial2 * std::expm1(v_h[r]);
        if (!is_tier_l) {
            Eigen::Map<const Eigen::MatrixXd> invt_map(invt, Q, Q);
            Eigen::Map<Eigen::VectorXd>(dv_i, Q).noalias() = invt_map * Eigen::Map<const Eigen::VectorXd>(c_vh_i, Q);
        }
        // For is_tier_l, dv_all was already populated by caller before rank-p update!

        fhl::z_mv(xzv, dv_i, z_dv_i);
        for (int j = 0; j < n; ++j) dexpeta_i[j] = expeta[j] * z_dv_i[j];
        fhl::risk_backward(ws.risk, dexpeta_i, tM_dexp_i, ws.risk_ws);
        for (int r = 0; r < m; ++r) {
            dcla0_i[r] = -(di[r] / (tM_exp[r] * tM_exp[r])) * tM_dexp_i[r];
            dAs_i[r] = (2.0 * (cla0[r] * dcla0_i[r])) / di[r];
        }
        fhl::risk_forward(ws.risk, dcla0_i, dBi_i, ws.risk_ws);

        if (dord == 2) {
            fhl::DoubleDouble sum_cor1{};
            for (int r = s1; r < s2; ++r) {
                const double base_r = 1.0 + alpha_i * zd[r];
                if (base_r <= 0.0) return -2;
                sum_cor1.add(1.0 / (base_r * base_r));
            }
            dk3_arr[static_cast<std::size_t>(i)] = sum_cor1.to_double() / 12.0;
        }

        act_list.push_back(i);
        dw_batch.push_back(dexpeta_i);
        db_batch.push_back(dBi_i);
        da_batch.push_back(dAs_i);

        if (need_dense_G1) {
            double *G1_i = ws.G1_all.data() + static_cast<std::size_t>(i) * kk_len;
            fhl::gram1(xzv, true, ws.risk, expeta, clam0, as_vec, dexpeta_i, dBi_i, dAs_i, G1_i, ws.gram_ws);
            if (use_small_path) {
                double *h0_dv = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) { h0_dv[r] = 0.0; continue; }
                    fhl::DoubleDouble hdv{};
                    for (int c = 0; c < Q; ++c) hdv.add(H0[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] * dv_i[c]);
                    h0_dv[r] = hdv.to_double();
                }
                Eigen::Map<const Eigen::MatrixXd> Q_m(ws.Q_mat.data(), Q, k_tot);
                Eigen::Map<const Eigen::MatrixXd> G1_m(G1_i, k_tot, k_tot);
                Eigen::Map<Eigen::MatrixXd> QG_m(ws.QG1_tmp.data(), Q, k_tot);
                QG_m.noalias() = Q_m * G1_m;
                double *diag_QQ_i = ws.diag_QQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                double *diag_HQ_i = ws.diag_HQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) { diag_QQ_i[r] = 0.0; diag_HQ_i[r] = 0.0; continue; }
                    fhl::DoubleDouble sqq{}, shq{};
                    for (int k = 0; k < k_tot; ++k) {
                        const double qg = ws.QG1_tmp[static_cast<std::size_t>(r) + static_cast<std::size_t>(k) * static_cast<std::size_t>(Q)];
                        sqq.add(qg * ws.Q_mat[static_cast<std::size_t>(r) + static_cast<std::size_t>(k) * static_cast<std::size_t>(Q)]);
                        shq.add(qg * Hinv[static_cast<std::size_t>(k) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)]);
                    }
                    diag_QQ_i[r] = sqq.to_double();
                    diag_HQ_i[r] = shq.to_double();
                }
            }
        }
    }

    // Batched trace(Hinv * G1_i) when k2_out is needed for dord >= 1
    if (k2_out && !act_list.empty()) {
        std::vector<double> tr_g1_batch(act_list.size(), 0.0);
        if (dord != 0) {
            if (is_tier_l) {
                Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(Q);
                fhl::gram1_trace_batch(
                    xzv, false, ws.risk, H_buf.data(),
                    expeta, clam0, as_vec,
                    static_cast<int>(act_list.size()), dw_batch.data(), db_batch.data(), da_batch.data(),
                    tr_g1_batch.data(), ws.gram_ws
                );
                if (p > 0) {
                    fhl::add_x_border_trace_batch(
                        xzv, ws.risk, ws.S_inv.data(), ws.P_bz.data(),
                        expeta, clam0, as_vec,
                        static_cast<int>(act_list.size()), dw_batch.data(), db_batch.data(), da_batch.data(),
                        tr_g1_batch.data(), ws.gram_ws
                    );
                }
            } else if (Hess_out == nullptr) {
                fhl::gram1_trace_batch(
                    xzv, true, ws.risk, Hinv,
                    expeta, clam0, as_vec,
                    static_cast<int>(act_list.size()), dw_batch.data(), db_batch.data(), da_batch.data(),
                    tr_g1_batch.data(), ws.gram_ws
                );
            } else {
                for (std::size_t idx = 0; idx < act_list.size(); ++idx) {
                    const int i = act_list[idx];
                    const double *G1_i = ws.G1_all.data() + static_cast<std::size_t>(i) * kk_len;
                    tr_g1_batch[idx] = fhl::SchurSolver::trace_ab(Hinv, G1_i, k_tot);
                }
            }
        }

        const Eigen::MatrixXd *H_buf_ptr = is_tier_l ? &ws.solver.schur_buffer(Q) : nullptr;
        for (std::size_t idx = 0; idx < act_list.size(); ++idx) {
            const int i = act_list[idx];
            const int s1 = qcum[i], s2 = qcum[i + 1];
            const double alpha_i = alpha_h[i], ial = 1.0 / alpha_i, ial2 = ial * ial;
            const double *dv_i = ws.dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
            const double k2_b = ws.k2_base_arr[static_cast<std::size_t>(i)];
            const double k2_b_ex = ws.k2_base_ex_arr[static_cast<std::size_t>(i)];

            if (!use_small_path) {
                fhl::DoubleDouble d_tr{};
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                    double d1 = iD_diag[r] * (u_h[r] * dv_i[r]);
                    if (ws.comp_of_r[static_cast<std::size_t>(r)] == i) d1 -= ial2 * u_h[r];
                    const double hrr = is_tier_l
                        ? (*H_buf_ptr)(r, r)
                        : Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                    d_tr.add(hrr * d1);
                }
                if (dord == 0) {
                    fhl::DoubleDouble sum_hu{};
                    for (int r = s1; r < s2; ++r) {
                        const double hrr = is_tier_l
                            ? (*H_buf_ptr)(r, r)
                            : Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                        sum_hu.add((u_h[r] * ial2) * hrr);
                    }
                    k2_out[i] = -(ial2 * k2_b) + 0.5 * sum_hu.to_double();
                } else {
                    const double dk2 = -0.5 * (tr_g1_batch[idx] + d_tr.to_double());
                    k2_out[i] = -(ial2 * k2_b) + dk2 + dk3_arr[static_cast<std::size_t>(i)];
                }
            } else {
                double lead_term = 0.0;
                if (ws.is_small[static_cast<std::size_t>(i)]) {
                    fhl::DoubleDouble r_sum_ial{};
                    for (int r = s1; r < s2; ++r) {
                        r_sum_ial.add(is_tier_l
                            ? (ws.R_diag[static_cast<std::size_t>(r)] * ial)
                            : ws.R_over_a[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)]);
                    }
                    lead_term = -(ial2 * k2_b_ex) - 0.5 * r_sum_ial.to_double();
                } else {
                    fhl::DoubleDouble sum_hu{};
                    for (int r = s1; r < s2; ++r) {
                        const double hrr = is_tier_l
                            ? (*H_buf_ptr)(r, r)
                            : Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                        sum_hu.add((u_h[r] * ial2) * hrr);
                    }
                    lead_term = -(ial2 * k2_b) + 0.5 * sum_hu.to_double();
                }
                if (dord == 0) {
                    k2_out[i] = lead_term;
                } else {
                    fhl::DoubleDouble dv_r_adj{};
                    for (int r = 0; r < Q; ++r) {
                        if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                        const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                        double one_m_r = 0.0;
                        if (ws.is_small[static_cast<std::size_t>(cr)]) {
                            one_m_r = is_tier_l
                                ? (1.0 - ws.R_diag[static_cast<std::size_t>(r)])
                                : (1.0 - alpha_h[cr] * ws.R_over_a[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)]);
                        } else {
                            const double hrr = is_tier_l
                                ? (*H_buf_ptr)(r, r)
                                : Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                            one_m_r = (u_h[r] * iD_diag[r]) * hrr;
                        }
                        dv_r_adj.add(one_m_r * dv_i[r]);
                    }
                    k2_out[i] = lead_term - 0.5 * tr_g1_batch[idx] - 0.5 * dv_r_adj.to_double() + dk3_arr[static_cast<std::size_t>(i)];
                }
            }
        }
    }

    if (!Hess_out) return 1;

    // Tier-L (Q > 2000) matrix-free panel-of-64 Hessian evaluation
    if (is_tier_l) {
        Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(Q);
        constexpr int B_PAN = 64;
        ws.W_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
        ws.Y1_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
        ws.A1_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
        ws.Y2_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
        ws.Y11_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
        ws.E_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);

        if (use_small_path) {
            for (int i = 0; i < nrand; ++i) {
                if (!act_comp[i]) continue;
                const double *dv_i = ws.dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                double *h0_dv = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                fhl::h0zz_mv(xzv, ws.risk, expeta, clam0, as_vec, dv_i, h0_dv, ws.gram_ws);

                const double *dw_i = ws.dexpeta_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                const double *db_i = ws.dBi_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                const double *da_i = ws.dAs_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
                double *diag_QQ_i = ws.diag_QQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                double *diag_HQ_i = ws.diag_HQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                std::fill_n(diag_QQ_i, Q, 0.0);
                std::fill_n(diag_HQ_i, Q, 0.0);

                for (int r0 = 0; r0 < Q; r0 += B_PAN) {
                    const int ncols = std::min(B_PAN, Q - r0);
                    extract_hinv_panel(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, p + r0, ncols, ws.W_pan.data());
                    fhl::gram_apply_cols(
                        xzv, ws.risk, expeta, clam0, as_vec,
                        dw_i, db_i, da_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        1, ncols, ws.W_pan.data(), ws.Y2_pan.data(), ws.gram_ws
                    );
                    for (int c = 0; c < ncols; ++c) {
                        const int r = r0 + c;
                        if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                        fhl::DoubleDouble s{};
                        const double *wc = ws.W_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                        const double *yc = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                        for (int k = 0; k < k_tot; ++k) s.add(wc[k] * yc[k]);
                        const double ui_a = u_h[r] * iD_diag[r];
                        const double hq = ui_a * s.to_double();
                        diag_HQ_i[r] = hq;
                        diag_QQ_i[r] = ui_a * hq;
                    }
                }
            }
        }

        if (dord == 0) {
            if (!use_small_path) {
                ws.d0_M_jr.resize(static_cast<std::size_t>(Q));
                for (int j = 0; j < nrand; ++j) {
                    if (!act_comp[j]) continue;
                    const double *dv_j = ws.dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    const double *dw_j = ws.dexpeta_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
                    const double *db_j = ws.dBi_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
                    const double *da_j = ws.dAs_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);

                    for (int r0 = 0; r0 < Q; r0 += B_PAN) {
                        const int ncols = std::min(B_PAN, Q - r0);
                        extract_hinv_panel(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, p + r0, ncols, ws.W_pan.data());
                        fhl::gram_apply_cols(
                            xzv, ws.risk, expeta, clam0, as_vec,
                            dw_j, db_j, da_j, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            1, ncols, ws.W_pan.data(), ws.Y2_pan.data(), ws.gram_ws
                        );
                        for (int c = 0; c < ncols; ++c) {
                            const int r = r0 + c;
                            if (!ws.act_q_flag[static_cast<std::size_t>(r)]) { ws.d0_M_jr[static_cast<std::size_t>(r)] = 0.0; continue; }
                            fhl::DoubleDouble mr{};
                            const double *wc = ws.W_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                            const double *yc = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                            for (int k = 0; k < k_tot; ++k) mr.add(wc[k] * yc[k]);
                            double d_dot = 0.0;
                            for (int q_r = 0; q_r < Q; ++q_r) {
                                if (!ws.act_q_flag[static_cast<std::size_t>(q_r)]) continue;
                                const double d1_q = iD_diag[q_r] * (u_h[q_r] * dv_j[q_r]) - ((ws.comp_of_r[static_cast<std::size_t>(q_r)] == j) ? (1.0 / (alpha_h[j] * alpha_h[j])) * u_h[q_r] : 0.0);
                                d_dot += H_buf(q_r, r) * d1_q * H_buf(q_r, r);
                            }
                            ws.d0_M_jr[static_cast<std::size_t>(r)] = mr.to_double() + d_dot;
                        }
                    }

                    for (int i = 0; i < nrand; ++i) {
                        if (!act_comp[i]) continue;
                        const int s1 = qcum[i], s2 = qcum[i + 1];
                        const double alpha_i = alpha_h[i], ial2_i = 1.0 / (alpha_i * alpha_i), ial3_i = ial2_i / alpha_i;
                        const double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                        fhl::DoubleDouble cvh_dv{}, tr_hk{}, tr_prod{};
                        for (int r = s1; r < s2; ++r) {
                            const double h_rr = H_buf(r, r);
                            cvh_dv.add(c_vh_i[r] * dv_j[r]);
                            tr_hk.add(h_rr * (((i == j) ? (2.0 * ial3_i * u_h[r]) : 0.0) - ial2_i * u_h[r] * dv_j[r]));
                            tr_prod.add((ial2_i * u_h[r]) * ws.d0_M_jr[static_cast<std::size_t>(r)]);
                        }
                        Hess_out[i + static_cast<std::size_t>(j) * static_cast<std::size_t>(nrand)] =
                            ((i == j) ? (-ws.k21_arr[static_cast<std::size_t>(i)] + (varnonneg ? ial2_i : 0.0)) : 0.0) -
                            cvh_dv.to_double() + 0.5 * tr_hk.to_double() + 0.5 * tr_prod.to_double();
                    }
                }
            } else {
                for (int j = 0; j < nrand; ++j) {
                    if (!act_comp[j]) continue;
                    const double *dv_j = ws.dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    const double *h0_j = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    const double *diag_QQ_j = ws.diag_QQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    const double *diag_HQ_j = ws.diag_HQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    for (int i = 0; i < nrand; ++i) {
                        if (!act_comp[i]) continue;
                        const int s1 = qcum[i], s2 = qcum[i + 1];
                        const double alpha_i = alpha_h[i], ial2_i = 1.0 / (alpha_i * alpha_i);
                        const double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                        fhl::DoubleDouble hess_val{};
                        if (i == j) {
                            if (ws.is_small[static_cast<std::size_t>(i)]) {
                                const double a2 = alpha_i * alpha_i, a3 = a2 * alpha_i, a5 = a3 * a2;
                                hess_val.add(-static_cast<double>(q[i]) * (alpha_i / 60.0 - a3 / 63.0 + a5 / 40.0));
                            } else {
                                hess_val.add(-ws.k21_arr[static_cast<std::size_t>(i)]);
                            }
                            if (varnonneg) hess_val.add(ial2_i);
                        }
                        for (int r = s1; r < s2; ++r) {
                            const double ik = iD_diag[r];
                            if (ws.is_small[static_cast<std::size_t>(i)]) {
                                const double ra = ws.R_diag[static_cast<std::size_t>(r)] / alpha_i;
                                const double one_m_r = 1.0 - ws.R_diag[static_cast<std::size_t>(r)];
                                hess_val.add(0.5 * (diag_QQ_j[r] / u_h[r]));
                                hess_val.add((std::expm1(v_h[r]) * ik) * (h0_j[r] / u_h[r]) - 0.5 * ra * one_m_r * dv_j[r]);
                                if (i == j) hess_val.add(gamma_pair1_over_a3(v_h[r], alpha_i) / u_h[r] - 0.5 * ra * ra);
                            } else {
                                const double h_rr = H_buf(r, r);
                                hess_val.add(0.5 * (diag_HQ_j[r] / alpha_i));
                                hess_val.add(-c_vh_i[r] * dv_j[r]);
                                hess_val.add(((i == j) ? ((ik * ik * ik) * u_h[r] * h_rr) : 0.0) -
                                             0.5 * (ik * ik) * u_h[r] * h_rr * dv_j[r]);
                                hess_val.add(0.5 * (ik * ik * ik) * u_h[r] * u_h[r] * h_rr * h_rr *
                                             (((i == j) ? -ik : 0.0) + dv_j[r]));
                            }
                            for (int c = 0; c < Q; ++c) {
                                if (c == r || !ws.act_q_flag[static_cast<std::size_t>(c)]) continue;
                                const int cc = ws.comp_of_r[static_cast<std::size_t>(c)];
                                const double fac_jc = ((cc == j) ? -1.0 : 0.0) + alpha_h[cc] * dv_j[c];
                                const double r_cr = -iD_diag[c] * u_h[c] * H_buf(c, r) * ik;
                                const double r_rc = -ik * u_h[r] * H_buf(r, c) * iD_diag[c];
                                hess_val.add(0.5 * r_cr * r_rc * fac_jc);
                            }
                        }
                        Hess_out[i + static_cast<std::size_t>(j) * static_cast<std::size_t>(nrand)] = hess_val.to_double();
                    }
                }
            }
            return 1;
        }

        // Tier-L dord in {1, 2}
        for (int i = 0; i < nrand; ++i) {
            if (!act_comp[i]) continue;
            const int s1 = qcum[i], s2 = qcum[i + 1];
            const double alpha_i = alpha_h[i], ial2_i = 1.0 / (alpha_i * alpha_i);
            const double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
            const double *dv_i = ws.dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
            const double *z_dv_i = ws.z_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            const double *dexpeta_i = ws.dexpeta_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            const double *tM_dexp_i = ws.tM_dexp_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
            const double *dcla0_i = ws.dcla0_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
            const double *dBi_i = ws.dBi_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
            const double *dAs_i = ws.dAs_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);

            for (int j = i; j < nrand; ++j) {
                if (!act_comp[j]) continue;
                const double *dv_j = ws.dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                const double *dexpeta_j = ws.dexpeta_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
                const double *dcla0_j = ws.dcla0_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
                const double *dBi_j = ws.dBi_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
                const double *dAs_j = ws.dAs_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);

                std::fill_n(ws.E_pan.data(), k_tot, 0.0);
                std::copy_n(dv_i, Q, ws.E_pan.data() + p);
                fhl::gram_apply_cols(
                    xzv, ws.risk, expeta, clam0, as_vec,
                    dexpeta_j, dBi_j, dAs_j, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    1, 1, ws.E_pan.data(), ws.Y1_pan.data(), ws.gram_ws
                );
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) { ws.rhs_total[static_cast<std::size_t>(r)] = 0.0; continue; }
                    const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                    const double ik = iD_diag[r];
                    double w_r = 0.0;
                    if (!ws.is_small[static_cast<std::size_t>(cr)]) {
                        w_r = -(ik * u_h[r] * dv_j[r]) * dv_i[r];
                        if (cr == j) w_r += (ik * ik) * u_h[r] * dv_i[r];
                        if (cr == i) {
                            if (i == j) w_r += -2.0 * (ik * ik * ik) * std::expm1(v_h[r]) + (ik * ik) * u_h[r] * dv_j[r];
                            else w_r += (ik * ik) * u_h[r] * dv_j[r];
                        }
                    } else {
                        const double *h0_i = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                        const double *h0_j = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                        if (cr == i && i == j) w_r = -(2.0 * ik) * h0_i[r] - (u_h[r] * ik) * dv_i[r] * dv_i[r];
                        else if (cr == i) w_r = -(h0_j[r] * ik) / u_h[r] + h0_i[r] * dv_j[r];
                        else if (cr == j) w_r = -(h0_i[r] * ik) / u_h[r] + h0_j[r] * dv_i[r];
                        else w_r = h0_i[r] * dv_j[r];
                    }
                    ws.rhs_total[static_cast<std::size_t>(r)] = -ws.Y1_pan[static_cast<std::size_t>(p + r)] + w_r;
                }

                Eigen::Map<const Eigen::VectorXd> rt_m(ws.rhs_total.data(), Q);
                Eigen::Map<Eigen::VectorXd> ddv_m(ws.ddv.data(), Q);
                ddv_m.noalias() = H_buf * rt_m;
                if (p > 0) {
                    Eigen::Map<const Eigen::MatrixXd> Wb_m(ws.Wb.data(), Q, p);
                    Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                    ddv_m.noalias() += Wb_m * (Pbz_m * rt_m);
                }

                fhl::z_mv(xzv, ws.ddv.data(), ws.z_ddv.data());
                for (int row = 0; row < n; ++row) {
                    ws.dWi_zdv[static_cast<std::size_t>(row)] = dexpeta_j[row] * z_dv_i[row];
                    ws.Wi_zddv[static_cast<std::size_t>(row)] = expeta[row] * ws.z_ddv[static_cast<std::size_t>(row)];
                    ws.ddWi[static_cast<std::size_t>(row)] = ws.dWi_zdv[static_cast<std::size_t>(row)] + ws.Wi_zddv[static_cast<std::size_t>(row)];
                }
                fhl::risk_backward(ws.risk, ws.dWi_zdv.data(), ws.tM_dWi_zdv.data(), ws.risk_ws);
                fhl::risk_backward(ws.risk, ws.Wi_zddv.data(), ws.tM_Wi_zddv.data(), ws.risk_ws);
                for (int r = 0; r < m; ++r) {
                    ws.ddcla0[static_cast<std::size_t>(r)] = -dAs_j[r] * tM_dexp_i[r] - as_vec[r] * ws.tM_dWi_zdv[static_cast<std::size_t>(r)] - as_vec[r] * ws.tM_Wi_zddv[static_cast<std::size_t>(r)];
                    ws.ddAs[static_cast<std::size_t>(r)] = (2.0 * (dcla0_i[r] * dcla0_j[r]) + 2.0 * (cla0[r] * ws.ddcla0[static_cast<std::size_t>(r)])) / di[r];
                }
                fhl::risk_forward(ws.risk, ws.ddcla0.data(), ws.ddBi.data(), ws.risk_ws);

                double kcor = 0.0;
                if (dord == 2 && i == j) {
                    fhl::DoubleDouble sum_cor22{};
                    for (int r = s1; r < s2; ++r) {
                        const double base_r = 1.0 + alpha_i * zd[r];
                        if (base_r <= 0.0) return -2;
                        sum_cor22.add(zd[r] / (base_r * base_r * base_r));
                    }
                    kcor = sum_cor22.to_double() / 6.0;
                }

                // Panel-of-64 trace evaluation for (i, j)
                fhl::DoubleDouble tr_hg2{}, tr_prod{};
                for (int j0 = 0; j0 < k_tot; j0 += B_PAN) {
                    const int ncols = std::min(B_PAN, k_tot - j0);
                    std::fill_n(ws.E_pan.data(), static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(ncols), 0.0);
                    for (int c = 0; c < ncols; ++c) {
                        ws.E_pan[static_cast<std::size_t>(j0 + c) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] = 1.0;
                    }
                    extract_hinv_panel(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, j0, ncols, ws.W_pan.data());
                    fhl::gram_apply_cols(
                        xzv, ws.risk, expeta, clam0, as_vec,
                        dexpeta_i, dBi_i, dAs_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        1, ncols, ws.E_pan.data(), ws.Y1_pan.data(), ws.gram_ws
                    );
                    fhl::gram_apply_cols(
                        xzv, ws.risk, expeta, clam0, as_vec,
                        dexpeta_j, dBi_j, dAs_j, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        1, ncols, ws.W_pan.data(), ws.Y2_pan.data(), ws.gram_ws
                    );
                    fhl::gram_apply_cols(
                        xzv, ws.risk, expeta, clam0, as_vec,
                        dexpeta_i, dBi_i, dAs_i, dexpeta_j, dBi_j, dAs_j, ws.ddWi.data(), ws.ddBi.data(), ws.ddAs.data(),
                        2, ncols, ws.W_pan.data(), ws.Y11_pan.data(), ws.gram_ws
                    );
                    if (!use_small_path) {
                        for (int c = 0; c < ncols; ++c) {
                            const int j_col = j0 + c;
                            if (j_col >= p) {
                                const int qr = j_col - p;
                                if (ws.act_q_flag[static_cast<std::size_t>(qr)]) {
                                    const double d1_i = iD_diag[qr] * (u_h[qr] * dv_i[qr]) - ((ws.comp_of_r[static_cast<std::size_t>(qr)] == i) ? ial2_i * u_h[qr] : 0.0);
                                    ws.Y1_pan[static_cast<std::size_t>(j_col) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] += d1_i;
                                }
                            }
                            double *y2c = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                            const double *wc = ws.W_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                            const double ial2_j = 1.0 / (alpha_h[j] * alpha_h[j]);
                            for (int r = 0; r < Q; ++r) {
                                if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                                const double d1_j = iD_diag[r] * (u_h[r] * dv_j[r]) - ((ws.comp_of_r[static_cast<std::size_t>(r)] == j) ? ial2_j * u_h[r] : 0.0);
                                y2c[p + r] += d1_j * wc[p + r];
                            }
                        }
                    }
                    apply_hinv_cols(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, ncols, ws.Y1_pan.data(), ws.A1_pan.data(), ws.tmp_pan);
                    for (int c = 0; c < ncols; ++c) {
                        const int j_col = j0 + c;
                        const double *a1c = ws.A1_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                        const double *y2c = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                        const double *y11c = ws.Y11_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                        for (int r = 0; r < k_tot; ++r) tr_prod.add(a1c[r] * y2c[r]);
                        tr_hg2.add(y11c[j_col]);
                    }
                }

                double hess_val = 0.0;
                if (!use_small_path) {
                    fhl::DoubleDouble d2_tr{}, cvh_dv{};
                    for (int r = 0; r < Q; ++r) {
                        if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                        const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                        const double ik = iD_diag[r];
                        double d2 = ik * (u_h[r] * (dv_i[r] * dv_j[r] + ws.ddv[static_cast<std::size_t>(r)]));
                        if (cr == i) d2 -= (ik * ik) * u_h[r] * dv_j[r];
                        if (cr == j) d2 -= (ik * ik) * u_h[r] * dv_i[r];
                        if (i == j && cr == i) d2 += 2.0 * (ik * ik * ik) * u_h[r];
                        d2_tr.add(H_buf(r, r) * d2);
                    }
                    for (int r = s1; r < s2; ++r) cvh_dv.add(c_vh_i[r] * dv_j[r]);
                    hess_val = ((i == j) ? -ws.k21_arr[static_cast<std::size_t>(i)] : 0.0) - cvh_dv.to_double() +
                               0.5 * (tr_hg2.to_double() + d2_tr.to_double() - tr_prod.to_double()) + kcor +
                               ((varnonneg && i == j) ? ial2_i : 0.0);
                } else {
                    const double *h0_i = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    const double *h0_j = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    const double *diag_QQ_i = ws.diag_QQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    const double *diag_QQ_j = ws.diag_QQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    const double *diag_HQ_i = ws.diag_HQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    const double *diag_HQ_j = ws.diag_HQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);

                    fhl::DoubleDouble cross_G1_D1{}, diag_sum{};
                    if (i == j && ws.is_small[static_cast<std::size_t>(i)]) {
                        const double a2 = alpha_i * alpha_i, a3 = a2 * alpha_i, a5 = a3 * a2;
                        diag_sum.add(-static_cast<double>(q[i]) * (alpha_i / 60.0 - a3 / 63.0 + a5 / 40.0));
                    } else if (i == j) {
                        diag_sum.add(-ws.k21_arr[static_cast<std::size_t>(i)]);
                    }
                    for (int r = 0; r < Q; ++r) {
                        if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                        const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                        const double ik = iD_diag[r];
                        const double cj = (cr == j && ws.is_small[static_cast<std::size_t>(cr)])
                            ? (diag_QQ_i[r] / u_h[r]) * (-1.0 + alpha_h[cr] * dv_j[r])
                            : diag_HQ_i[r] * ((cr == j ? -ik : 0.0) + dv_j[r]);
                        const double ci = (cr == i && ws.is_small[static_cast<std::size_t>(cr)])
                            ? (diag_QQ_j[r] / u_h[r]) * (-1.0 + alpha_h[cr] * dv_i[r])
                            : diag_HQ_j[r] * ((cr == i ? -ik : 0.0) + dv_i[r]);
                        cross_G1_D1.add(-0.5 * (cj + ci));
                        if (ws.is_small[static_cast<std::size_t>(cr)]) {
                            const double r_diag = ws.R_diag[static_cast<std::size_t>(r)];
                            const double ra = r_diag / alpha_h[cr];
                            const double one_m_r = 1.0 - r_diag;
                            diag_sum.add(0.5 * one_m_r * ws.ddv[static_cast<std::size_t>(r)] + 0.5 * r_diag * one_m_r * dv_i[r] * dv_j[r]);
                            if (cr == i && i == j) {
                                diag_sum.add(gamma_pair1_over_a3(v_h[r], alpha_i) / u_h[r] +
                                             (std::expm1(v_h[r]) * ik) * (h0_i[r] / u_h[r]) -
                                             0.5 * ra * ra - ra * one_m_r * dv_i[r]);
                            } else if (cr == i) {
                                diag_sum.add((std::expm1(v_h[r]) * ik) * (h0_j[r] / u_h[r]) - 0.5 * ra * one_m_r * dv_j[r]);
                            } else if (cr == j) {
                                diag_sum.add(-0.5 * ra * one_m_r * dv_i[r]);
                            }
                        } else {
                            const double h_rr = H_buf(r, r);
                            const double d_ir = ((cr == i) ? -(ik * ik) * u_h[r] : 0.0) + ik * u_h[r] * dv_i[r];
                            const double d_jr = ((cr == j) ? -(ik * ik) * u_h[r] : 0.0) + ik * u_h[r] * dv_j[r];
                            const double uad2_r = u_h[r] * (dv_i[r] * dv_j[r] + ws.ddv[static_cast<std::size_t>(r)]);
                            const double d_ijr = ik * uad2_r - ((cr == i) ? (ik * ik) * u_h[r] * dv_j[r] : 0.0)
                                                           - ((cr == j) ? (ik * ik) * u_h[r] * dv_i[r] : 0.0)
                                                           + ((i == j && cr == i) ? 2.0 * (ik * ik * ik) * u_h[r] : 0.0);
                            diag_sum.add(0.5 * h_rr * d_ijr - 0.5 * h_rr * h_rr * d_ir * d_jr -
                                         ((cr == i) ? (c_vh_i[r] * dv_j[r]) : 0.0));
                        }
                    }
                    fhl::DoubleDouble off_D1sq{};
                    for (int c = 0; c < Q; ++c) {
                        if (!ws.act_q_flag[static_cast<std::size_t>(c)]) continue;
                        const int cc = ws.comp_of_r[static_cast<std::size_t>(c)];
                        const double fac_ic = ((cc == i) ? -1.0 : 0.0) + alpha_h[cc] * dv_i[c];
                        const double u_c_ic = u_h[c] * iD_diag[c];
                        for (int r = 0; r < Q; ++r) {
                            if (r == c || !ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                            const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                            const double fac_jr = ((cr == j) ? -1.0 : 0.0) + alpha_h[cr] * dv_j[r];
                            const double r_rc = -iD_diag[r] * u_h[r] * H_buf(r, c) * iD_diag[c];
                            const double r_cr = -u_c_ic * H_buf(c, r) * iD_diag[r];
                            off_D1sq.add(-0.5 * r_rc * r_cr * fac_jr * fac_ic);
                        }
                    }
                    hess_val = 0.5 * (tr_hg2.to_double() - tr_prod.to_double()) +
                               cross_G1_D1.to_double() + diag_sum.to_double() + off_D1sq.to_double() +
                               kcor + ((varnonneg && i == j) ? ial2_i : 0.0);
                }
                Hess_out[i + static_cast<std::size_t>(j) * static_cast<std::size_t>(nrand)] = hess_val;
                Hess_out[j + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] = hess_val;
            }
        }
        return 1;
    }

    // Dense Q <= 2000 Hessian evaluation (without Hd_all bloat!)
    if (dord == 0) {
        if (!use_small_path) {
            ws.d0_B_j.resize(std::max<std::size_t>(1, static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(Q)));
            ws.d0_M_jr.resize(static_cast<std::size_t>(Q));
            for (int j = 0; j < nrand; ++j) {
                if (!act_comp[j]) continue;
                const double *dv_j = ws.dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                double *G1_j = ws.G1_all.data() + static_cast<std::size_t>(j) * kk_len;
                const double ial2_j = 1.0 / (alpha_h[j] * alpha_h[j]);
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                    double d1 = iD_diag[r] * (u_h[r] * dv_j[r]);
                    if (ws.comp_of_r[static_cast<std::size_t>(r)] == j) d1 -= ial2_j * u_h[r];
                    G1_j[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] += d1;
                }
                if (Q > 0 && k_tot > 0) {
                    Eigen::Map<const Eigen::MatrixXd> Hd_m(G1_j, k_tot, k_tot);
                    Eigen::Map<const Eigen::MatrixXd> Hi_cols(Hinv + static_cast<std::size_t>(p) * static_cast<std::size_t>(k_tot), k_tot, Q);
                    Eigen::Map<Eigen::MatrixXd>(ws.d0_B_j.data(), k_tot, Q).noalias() = Hd_m * Hi_cols;
                }
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                    double d1 = iD_diag[r] * (u_h[r] * dv_j[r]);
                    if (ws.comp_of_r[static_cast<std::size_t>(r)] == j) d1 -= ial2_j * u_h[r];
                    G1_j[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] -= d1;
                }
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) { ws.d0_M_jr[static_cast<std::size_t>(r)] = 0.0; continue; }
                    fhl::DoubleDouble mr{};
                    for (int k = 0; k < k_tot; ++k) {
                        mr.add(Hinv[static_cast<std::size_t>(k) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] *
                               ws.d0_B_j[static_cast<std::size_t>(k) + static_cast<std::size_t>(r) * static_cast<std::size_t>(k_tot)]);
                    }
                    ws.d0_M_jr[static_cast<std::size_t>(r)] = mr.to_double();
                }
                for (int i = 0; i < nrand; ++i) {
                    if (!act_comp[i]) continue;
                    const int s1 = qcum[i], s2 = qcum[i + 1];
                    const double alpha_i = alpha_h[i], ial2_i = 1.0 / (alpha_i * alpha_i), ial3_i = ial2_i / alpha_i;
                    const double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    fhl::DoubleDouble cvh_dv{}, tr_hk{}, tr_prod{};
                    for (int r = s1; r < s2; ++r) {
                        const double h_rr = Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                        cvh_dv.add(c_vh_i[r] * dv_j[r]);
                        tr_hk.add(h_rr * (((i == j) ? (2.0 * ial3_i * u_h[r]) : 0.0) - ial2_i * u_h[r] * dv_j[r]));
                        tr_prod.add((ial2_i * u_h[r]) * ws.d0_M_jr[static_cast<std::size_t>(r)]);
                    }
                    Hess_out[i + static_cast<std::size_t>(j) * static_cast<std::size_t>(nrand)] =
                        ((i == j) ? (-ws.k21_arr[static_cast<std::size_t>(i)] + (varnonneg ? ial2_i : 0.0)) : 0.0) -
                        cvh_dv.to_double() + 0.5 * tr_hk.to_double() + 0.5 * tr_prod.to_double();
                }
            }
        } else {
            for (int j = 0; j < nrand; ++j) {
                if (!act_comp[j]) continue;
                const double *dv_j = ws.dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                const double *h0_j = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                const double *diag_QQ_j = ws.diag_QQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                const double *diag_HQ_j = ws.diag_HQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                for (int i = 0; i < nrand; ++i) {
                    if (!act_comp[i]) continue;
                    const int s1 = qcum[i], s2 = qcum[i + 1];
                    const double alpha_i = alpha_h[i], ial2_i = 1.0 / (alpha_i * alpha_i);
                    const double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    fhl::DoubleDouble hess_val{};
                    if (i == j) {
                        if (ws.is_small[static_cast<std::size_t>(i)]) {
                            const double a2 = alpha_i * alpha_i, a3 = a2 * alpha_i, a5 = a3 * a2;
                            hess_val.add(-static_cast<double>(q[i]) * (alpha_i / 60.0 - a3 / 63.0 + a5 / 40.0));
                        } else {
                            hess_val.add(-ws.k21_arr[static_cast<std::size_t>(i)]);
                        }
                        if (varnonneg) hess_val.add(ial2_i);
                    }
                    for (int r = s1; r < s2; ++r) {
                        const double ik = iD_diag[r];
                        if (ws.is_small[static_cast<std::size_t>(i)]) {
                            const double ra = ws.R_over_a[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)];
                            const double one_m_r = 1.0 - alpha_i * ra;
                            hess_val.add(0.5 * (diag_QQ_j[r] / u_h[r]));
                            hess_val.add((std::expm1(v_h[r]) * ik) * (h0_j[r] / u_h[r]) - 0.5 * ra * one_m_r * dv_j[r]);
                            if (i == j) hess_val.add(gamma_pair1_over_a3(v_h[r], alpha_i) / u_h[r] - 0.5 * ra * ra);
                        } else {
                            const double h_rr = Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                            hess_val.add(0.5 * (diag_HQ_j[r] / alpha_i));
                            hess_val.add(-c_vh_i[r] * dv_j[r]);
                            hess_val.add(((i == j) ? ((ik * ik * ik) * u_h[r] * h_rr) : 0.0) -
                                         0.5 * (ik * ik) * u_h[r] * h_rr * dv_j[r]);
                            hess_val.add(0.5 * (ik * ik * ik) * u_h[r] * u_h[r] * h_rr * h_rr *
                                         (((i == j) ? -ik : 0.0) + dv_j[r]));
                        }
                        for (int c = 0; c < Q; ++c) {
                            if (c == r || !ws.act_q_flag[static_cast<std::size_t>(c)]) continue;
                            const int cc = ws.comp_of_r[static_cast<std::size_t>(c)];
                            const double fac_jc = ((cc == j) ? -1.0 : 0.0) + alpha_h[cc] * dv_j[c];
                            hess_val.add(0.5 * ws.R_over_a[static_cast<std::size_t>(c) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)] *
                                         ws.R_over_a[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q)] * fac_jc);
                        }
                    }
                    Hess_out[i + static_cast<std::size_t>(j) * static_cast<std::size_t>(nrand)] = hess_val.to_double();
                }
            }
        }
        return 1;
    }

    // Dense Q <= 2000 dord in {1, 2}
    ws.G2_ij.resize(kk_len);
    for (int i = 0; i < nrand; ++i) {
        if (!act_comp[i]) continue;
        const int s1 = qcum[i], s2 = qcum[i + 1];
        const double alpha_i = alpha_h[i], ial2_i = 1.0 / (alpha_i * alpha_i);
        const double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
        const double *dv_i = ws.dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
        const double *z_dv_i = ws.z_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        const double *dexpeta_i = ws.dexpeta_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        const double *tM_dexp_i = ws.tM_dexp_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
        const double *dcla0_i = ws.dcla0_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
        const double *dBi_i = ws.dBi_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
        const double *dAs_i = ws.dAs_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
        double *G1_i = ws.G1_all.data() + static_cast<std::size_t>(i) * kk_len;

        for (int j = i; j < nrand; ++j) {
            if (!act_comp[j]) continue;
            const double *dv_j = ws.dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
            const double *dexpeta_j = ws.dexpeta_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
            const double *dcla0_j = ws.dcla0_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
            const double *dBi_j = ws.dBi_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(n);
            const double *dAs_j = ws.dAs_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(m);
            double *G1_j = ws.G1_all.data() + static_cast<std::size_t>(j) * kk_len;

            for (int r = 0; r < Q; ++r) {
                if (!ws.act_q_flag[static_cast<std::size_t>(r)]) { ws.rhs_total[static_cast<std::size_t>(r)] = 0.0; continue; }
                fhl::DoubleDouble gv{};
                for (int c = 0; c < Q; ++c) gv.add(G1_j[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] * dv_i[c]);
                const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                const double ik = iD_diag[r];
                double w_r = 0.0;
                if (!ws.is_small[static_cast<std::size_t>(cr)]) {
                    w_r = -(ik * u_h[r] * dv_j[r]) * dv_i[r];
                    if (cr == j) w_r += (ik * ik) * u_h[r] * dv_i[r];
                    if (cr == i) {
                        if (i == j) w_r += -2.0 * (ik * ik * ik) * std::expm1(v_h[r]) + (ik * ik) * u_h[r] * dv_j[r];
                        else w_r += (ik * ik) * u_h[r] * dv_j[r];
                    }
                } else {
                    const double *h0_i = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    const double *h0_j = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                    if (cr == i && i == j) w_r = -(2.0 * ik) * h0_i[r] - (u_h[r] * ik) * dv_i[r] * dv_i[r];
                    else if (cr == i) w_r = -(h0_j[r] * ik) / u_h[r] + h0_i[r] * dv_j[r];
                    else if (cr == j) w_r = -(h0_i[r] * ik) / u_h[r] + h0_j[r] * dv_i[r];
                    else w_r = h0_i[r] * dv_j[r];
                }
                ws.rhs_total[static_cast<std::size_t>(r)] = -gv.to_double() + w_r;
            }
            Eigen::Map<const Eigen::MatrixXd> invt_m(invt, Q, Q);
            Eigen::Map<Eigen::VectorXd>(ws.ddv.data(), Q).noalias() = invt_m * Eigen::Map<const Eigen::VectorXd>(ws.rhs_total.data(), Q);

            fhl::z_mv(xzv, ws.ddv.data(), ws.z_ddv.data());
            for (int row = 0; row < n; ++row) {
                ws.dWi_zdv[static_cast<std::size_t>(row)] = dexpeta_j[row] * z_dv_i[row];
                ws.Wi_zddv[static_cast<std::size_t>(row)] = expeta[row] * ws.z_ddv[static_cast<std::size_t>(row)];
                ws.ddWi[static_cast<std::size_t>(row)] = ws.dWi_zdv[static_cast<std::size_t>(row)] + ws.Wi_zddv[static_cast<std::size_t>(row)];
            }
            fhl::risk_backward(ws.risk, ws.dWi_zdv.data(), ws.tM_dWi_zdv.data(), ws.risk_ws);
            fhl::risk_backward(ws.risk, ws.Wi_zddv.data(), ws.tM_Wi_zddv.data(), ws.risk_ws);
            for (int r = 0; r < m; ++r) {
                ws.ddcla0[static_cast<std::size_t>(r)] = -dAs_j[r] * tM_dexp_i[r] - as_vec[r] * ws.tM_dWi_zdv[static_cast<std::size_t>(r)] - as_vec[r] * ws.tM_Wi_zddv[static_cast<std::size_t>(r)];
                ws.ddAs[static_cast<std::size_t>(r)] = (2.0 * (dcla0_i[r] * dcla0_j[r]) + 2.0 * (cla0[r] * ws.ddcla0[static_cast<std::size_t>(r)])) / di[r];
            }
            fhl::risk_forward(ws.risk, ws.ddcla0.data(), ws.ddBi.data(), ws.risk_ws);

            if (i == j) {
                fhl::gram2(xzv, true, ws.risk, expeta, clam0, as_vec,
                           dexpeta_i, dBi_i, dAs_i, ws.ddWi.data(), ws.ddBi.data(), ws.ddAs.data(), ws.G2_ij.data(), ws.gram_ws);
            } else {
                fhl::gram2_cross(xzv, true, ws.risk, expeta, clam0, as_vec,
                                 dexpeta_i, dBi_i, dAs_i, dexpeta_j, dBi_j, dAs_j,
                                 ws.ddWi.data(), ws.ddBi.data(), ws.ddAs.data(), ws.G2_ij.data(), ws.gram_ws);
            }

            double kcor = 0.0;
            if (dord == 2 && i == j) {
                fhl::DoubleDouble sum_cor22{};
                for (int r = s1; r < s2; ++r) {
                    const double base_r = 1.0 + alpha_i * zd[r];
                    if (base_r <= 0.0) return -2;
                    sum_cor22.add(zd[r] / (base_r * base_r * base_r));
                }
                kcor = sum_cor22.to_double() / 6.0;
            }

            double hess_val = 0.0;
            if (!use_small_path) {
                const double ial2_j = 1.0 / (alpha_h[j] * alpha_h[j]);
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                    const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                    const double ik = iD_diag[r];
                    double d2 = ik * (u_h[r] * (dv_i[r] * dv_j[r] + ws.ddv[static_cast<std::size_t>(r)]));
                    if (cr == i) d2 -= (ik * ik) * u_h[r] * dv_j[r];
                    if (cr == j) d2 -= (ik * ik) * u_h[r] * dv_i[r];
                    if (i == j && cr == i) d2 += 2.0 * (ik * ik * ik) * u_h[r];
                    ws.G2_ij[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] += d2;

                    const double d1_i = iD_diag[r] * (u_h[r] * dv_i[r]) - ((cr == i) ? ial2_i * u_h[r] : 0.0);
                    G1_i[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] += d1_i;
                    if (j != i) {
                        const double d1_j = iD_diag[r] * (u_h[r] * dv_j[r]) - ((cr == j) ? ial2_j * u_h[r] : 0.0);
                        G1_j[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] += d1_j;
                    }
                }
                const double tr_hg2 = fhl::SchurSolver::trace_ab(Hinv, ws.G2_ij.data(), k_tot);
                const double tr_hd = ws.solver.trace_hinv_hd_prod(Hinv, G1_i, G1_j, k_tot);
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                    const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                    const double d1_i = iD_diag[r] * (u_h[r] * dv_i[r]) - ((cr == i) ? ial2_i * u_h[r] : 0.0);
                    G1_i[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] -= d1_i;
                    if (j != i) {
                        const double d1_j = iD_diag[r] * (u_h[r] * dv_j[r]) - ((cr == j) ? ial2_j * u_h[r] : 0.0);
                        G1_j[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] -= d1_j;
                    }
                }
                fhl::DoubleDouble cvh_dv{};
                for (int r = s1; r < s2; ++r) cvh_dv.add(c_vh_i[r] * dv_j[r]);
                hess_val = ((i == j) ? -ws.k21_arr[static_cast<std::size_t>(i)] : 0.0) - cvh_dv.to_double() +
                           0.5 * (tr_hg2 - tr_hd) + kcor + ((varnonneg && i == j) ? ial2_i : 0.0);
            } else {
                const double *h0_i = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                const double *h0_j = ws.H0_zz_dv_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                const double *diag_QQ_i = ws.diag_QQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                const double *diag_QQ_j = ws.diag_QQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);
                const double *diag_HQ_i = ws.diag_HQ_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                const double *diag_HQ_j = ws.diag_HQ_all.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(Q);

                const double tr_hg2 = fhl::SchurSolver::trace_ab(Hinv, ws.G2_ij.data(), k_tot);
                const double tr_s2 = ws.solver.trace_hinv_hd_prod(Hinv, G1_i, G1_j, k_tot);

                fhl::DoubleDouble cross_G1_D1{}, diag_sum{};
                if (i == j && ws.is_small[static_cast<std::size_t>(i)]) {
                    const double a2 = alpha_i * alpha_i, a3 = a2 * alpha_i, a5 = a3 * a2;
                    diag_sum.add(-static_cast<double>(q[i]) * (alpha_i / 60.0 - a3 / 63.0 + a5 / 40.0));
                } else if (i == j) {
                    diag_sum.add(-ws.k21_arr[static_cast<std::size_t>(i)]);
                }
                for (int r = 0; r < Q; ++r) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                    const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                    const double ik = iD_diag[r];
                    const double cj = (cr == j && ws.is_small[static_cast<std::size_t>(cr)])
                        ? (diag_QQ_i[r] / u_h[r]) * (-1.0 + alpha_h[cr] * dv_j[r])
                        : diag_HQ_i[r] * ((cr == j ? -ik : 0.0) + dv_j[r]);
                    const double ci = (cr == i && ws.is_small[static_cast<std::size_t>(cr)])
                        ? (diag_QQ_j[r] / u_h[r]) * (-1.0 + alpha_h[cr] * dv_i[r])
                        : diag_HQ_j[r] * ((cr == i ? -ik : 0.0) + dv_i[r]);
                    cross_G1_D1.add(-0.5 * (cj + ci));
                    if (ws.is_small[static_cast<std::size_t>(cr)]) {
                        const double ra = ws.R_over_a[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)];
                        const double r_diag = alpha_h[cr] * ra, one_m_r = 1.0 - r_diag;
                        diag_sum.add(0.5 * one_m_r * ws.ddv[static_cast<std::size_t>(r)] + 0.5 * r_diag * one_m_r * dv_i[r] * dv_j[r]);
                        if (cr == i && i == j) {
                            diag_sum.add(gamma_pair1_over_a3(v_h[r], alpha_i) / u_h[r] +
                                         (std::expm1(v_h[r]) * ik) * (h0_i[r] / u_h[r]) -
                                         0.5 * ra * ra - ra * one_m_r * dv_i[r]);
                        } else if (cr == i) {
                            diag_sum.add((std::expm1(v_h[r]) * ik) * (h0_j[r] / u_h[r]) - 0.5 * ra * one_m_r * dv_j[r]);
                        } else if (cr == j) {
                            diag_sum.add(-0.5 * ra * one_m_r * dv_i[r]);
                        }
                    } else {
                        const double h_rr = Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)];
                        const double d_ir = ((cr == i) ? -(ik * ik) * u_h[r] : 0.0) + ik * u_h[r] * dv_i[r];
                        const double d_jr = ((cr == j) ? -(ik * ik) * u_h[r] : 0.0) + ik * u_h[r] * dv_j[r];
                        const double uad2_r = u_h[r] * (dv_i[r] * dv_j[r] + ws.ddv[static_cast<std::size_t>(r)]);
                        const double d_ijr = ik * uad2_r - ((cr == i) ? (ik * ik) * u_h[r] * dv_j[r] : 0.0)
                                                       - ((cr == j) ? (ik * ik) * u_h[r] * dv_i[r] : 0.0)
                                                       + ((i == j && cr == i) ? 2.0 * (ik * ik * ik) * u_h[r] : 0.0);
                        diag_sum.add(0.5 * h_rr * d_ijr - 0.5 * h_rr * h_rr * d_ir * d_jr -
                                     ((cr == i) ? (c_vh_i[r] * dv_j[r]) : 0.0));
                    }
                }
                fhl::DoubleDouble off_D1sq{};
                for (int c = 0; c < Q; ++c) {
                    if (!ws.act_q_flag[static_cast<std::size_t>(c)]) continue;
                    const int cc = ws.comp_of_r[static_cast<std::size_t>(c)];
                    const double fac_ic = ((cc == i) ? -1.0 : 0.0) + alpha_h[cc] * dv_i[c];
                    for (int r = 0; r < Q; ++r) {
                        if (r == c || !ws.act_q_flag[static_cast<std::size_t>(r)]) continue;
                        const int cr = ws.comp_of_r[static_cast<std::size_t>(r)];
                        const double fac_jr = ((cr == j) ? -1.0 : 0.0) + alpha_h[cr] * dv_j[r];
                        off_D1sq.add(-0.5 * ws.R_over_a[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q)] *
                                     ws.R_over_a[static_cast<std::size_t>(c) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)] * fac_jr * fac_ic);
                    }
                }
                hess_val = 0.5 * (tr_hg2 - tr_s2) + cross_G1_D1.to_double() + diag_sum.to_double() +
                           off_D1sq.to_double() + kcor + ((varnonneg && i == j) ? ial2_i : 0.0);
            }
            Hess_out[i + static_cast<std::size_t>(j) * static_cast<std::size_t>(nrand)] = hess_val;
            Hess_out[j + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] = hess_val;
        }
    }
    return 1;
}

int gamma_finalize_u_core(
    GammaWorkspace &ws,
    int n, int p, int nrand, const int *qcum, int Q,
    const double *v_h, const double *alpha_h,
    bool is_tier_l, double *Hinv_u_out
) {
    (void)n;
    const int k_tot = p + Q;
    const std::size_t kk_len = static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot);

    std::vector<double> ialp_vec(static_cast<std::size_t>(std::max(1, Q)));
    std::vector<double> u_vec(static_cast<std::size_t>(std::max(1, Q)));
    std::vector<double> inv_u(static_cast<std::size_t>(std::max(1, Q)));

    double min_a = R_PosInf;
    int any_inact = 0;
    for (int i = 0; i < nrand; ++i) {
        const double a_i = alpha_h[i];
        if (!std::isfinite(a_i) || a_i <= 0.0) {
            any_inact = 1;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ialp_vec[static_cast<std::size_t>(r)] = 0.0;
                u_vec[static_cast<std::size_t>(r)] = 1.0;
                inv_u[static_cast<std::size_t>(r)] = 1.0;
            }
        } else {
            if (a_i < min_a) min_a = a_i;
            const double ialp_i = 1.0 / a_i;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ialp_vec[static_cast<std::size_t>(r)] = ialp_i;
                u_vec[static_cast<std::size_t>(r)] = std::exp(v_h[r]);
                inv_u[static_cast<std::size_t>(r)] = 1.0 / u_vec[static_cast<std::size_t>(r)];
            }
        }
    }
    const bool use_scaled_u = (any_inact != 0 || min_a <= 1e-3);

    if (is_tier_l) {
        // full_matrix == TRUE with Q > 2000: compute H0_zz into schur_buf, rescale in-place by inv_u, solve via 1-buf Schur
        fhl::build_x_blocks(ws.xz.view(), ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);
        Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
        fhl::gram0(ws.xz.view(), false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
        for (int c = 0; c < Q; ++c) {
            const double iuc = inv_u[static_cast<std::size_t>(c)];
            for (int j = 0; j < p; ++j) ws.H0_bz[static_cast<std::size_t>(j) + static_cast<std::size_t>(p) * static_cast<std::size_t>(c)] *= iuc;
            for (int r = 0; r < Q; ++r) buf(r, c) *= inv_u[static_cast<std::size_t>(r)] * iuc;
        }
        std::vector<double> d_u(static_cast<std::size_t>(std::max(1, Q)), 0.0), ia_u(static_cast<std::size_t>(std::max(1, Q)), 0.0);
        for (int i = 0; i < nrand; ++i) {
            const double a_i = alpha_h[i];
            const bool act_i = (std::isfinite(a_i) && a_i > 0.0);
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                d_u[static_cast<std::size_t>(r)] = act_i ? (a_i * u_vec[static_cast<std::size_t>(r)]) : 0.0;
                ia_u[static_cast<std::size_t>(r)] = act_i ? (ialp_vec[static_cast<std::size_t>(r)] * inv_u[static_cast<std::size_t>(r)]) : 0.0;
            }
        }
        int Q_act = Q;
        bool ok = gamma_1buf_phase1(ws, p, Q, use_scaled_u, d_u.data(), ia_u.data(), ws.H0_bb.data(), ws.H0_bz.data(), nullptr, nullptr, &Q_act, nullptr, nullptr, nullptr, nullptr);
        if (ok) {
            gamma_scatter_winv(ws, Q, Q_act, use_scaled_u);
            ok = gamma_1buf_phase2_to_hzz(ws, p, Q);
        }
        if (ok) {
            Eigen::Map<Eigen::MatrixXd> Hiu(Hinv_u_out, k_tot, k_tot);
            if (p > 0) {
                Hiu.topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                Hiu.topRightCorner(p, Q) = Pbz_m;
                Hiu.bottomLeftCorner(Q, p) = Pbz_m.transpose();
            }
            Hiu.bottomRightCorner(Q, Q) = buf;
            return 1;
        }
        // Indefinite fallback on active submatrix using Eigen::PartialPivLU
        Eigen::Map<Eigen::MatrixXd> Hiu(Hinv_u_out, k_tot, k_tot);
        Hiu.setZero();
        fhl::gram0(ws.xz.view(), true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), Hinv_u_out, ws.gram_ws);
        for (int c = 0; c < p; ++c) {
            for (int r = 0; r < Q; ++r) Hiu(p + r, c) *= inv_u[static_cast<std::size_t>(r)];
        }
        for (int c = 0; c < Q; ++c) {
            const double iuc = inv_u[static_cast<std::size_t>(c)];
            for (int r = 0; r < p; ++r) Hiu(r, p + c) *= iuc;
            for (int r = 0; r < Q; ++r) Hiu(p + r, p + c) *= inv_u[static_cast<std::size_t>(r)] * iuc;
            Hiu(p + c, p + c) += ia_u[static_cast<std::size_t>(c)];
        }
        if (!ws.solver.solve_gesv_inv(Hinv_u_out, Hinv_u_out, k_tot)) return 0;
        return 1;
    }

    // Dense Q <= 2000 finalize_u_core
    ws.Hu.resize(kk_len);
    for (int c = 0; c < p; ++c) {
        std::copy_n(ws.H0.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot), p,
                    ws.Hu.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot));
        for (int r = 0; r < Q; ++r) {
            ws.Hu[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] =
                inv_u[static_cast<std::size_t>(r)] * ws.H0[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)];
        }
    }
    for (int c = 0; c < Q; ++c) {
        const double iuc = inv_u[static_cast<std::size_t>(c)];
        for (int r = 0; r < p; ++r) {
            ws.Hu[static_cast<std::size_t>(r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] =
                ws.H0[static_cast<std::size_t>(r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] * iuc;
        }
        for (int r = 0; r < Q; ++r) {
            ws.Hu[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] =
                inv_u[static_cast<std::size_t>(r)] * ws.H0[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] * iuc;
        }
    }

    if (use_scaled_u) {
        std::vector<double> d_u_diag(static_cast<std::size_t>(std::max(1, Q)), 0.0);
        for (int i = 0; i < nrand; ++i) {
            const double a_i = alpha_h[i];
            const bool act_i = (std::isfinite(a_i) && a_i > 0.0);
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                d_u_diag[static_cast<std::size_t>(r)] = act_i ? (a_i * u_vec[static_cast<std::size_t>(r)]) : 0.0;
            }
        }
        if (ws.solver.scaled_eval(p, Q, ws.Hu.data(), d_u_diag.data(), nullptr, M_PI, Hinv_u_out, nullptr, nullptr, nullptr, nullptr, nullptr)) {
            return 1;
        }
        int Q_act = 0;
        for (int r = 0; r < Q; ++r) if (d_u_diag[static_cast<std::size_t>(r)] > 0.0) ++Q_act;
        const int m_sc = p + Q_act;
        if (m_sc == 0) {
            std::fill_n(Hinv_u_out, kk_len, 0.0);
            return 1;
        }
        std::vector<int> act_i(static_cast<std::size_t>(std::max(1, Q_act)));
        std::vector<double> sd_u(static_cast<std::size_t>(std::max(1, Q_act)));
        std::vector<double> M_sc(static_cast<std::size_t>(m_sc) * static_cast<std::size_t>(m_sc));
        std::vector<double> M_inv(static_cast<std::size_t>(m_sc) * static_cast<std::size_t>(m_sc));
        int ai = 0;
        for (int r = 0; r < Q; ++r) {
            if (d_u_diag[static_cast<std::size_t>(r)] > 0.0) {
                act_i[static_cast<std::size_t>(ai)] = r;
                sd_u[static_cast<std::size_t>(ai)] = std::sqrt(d_u_diag[static_cast<std::size_t>(r)]);
                ++ai;
            }
        }
        for (int c = 0; c < p; ++c) {
            std::copy_n(ws.Hu.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot), p, M_sc.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(m_sc));
            for (int a = 0; a < Q_act; ++a) {
                M_sc[static_cast<std::size_t>(p + a) + static_cast<std::size_t>(c) * static_cast<std::size_t>(m_sc)] =
                    sd_u[static_cast<std::size_t>(a)] * ws.Hu[static_cast<std::size_t>(p + act_i[static_cast<std::size_t>(a)]) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)];
            }
        }
        for (int b = 0; b < Q_act; ++b) {
            const int cb = p + act_i[static_cast<std::size_t>(b)];
            const double sdb = sd_u[static_cast<std::size_t>(b)];
            for (int r = 0; r < p; ++r) {
                M_sc[static_cast<std::size_t>(r) + static_cast<std::size_t>(p + b) * static_cast<std::size_t>(m_sc)] =
                    ws.Hu[static_cast<std::size_t>(r) + static_cast<std::size_t>(cb) * static_cast<std::size_t>(k_tot)] * sdb;
            }
            for (int a = 0; a < Q_act; ++a) {
                M_sc[static_cast<std::size_t>(p + a) + static_cast<std::size_t>(p + b) * static_cast<std::size_t>(m_sc)] =
                    ((a == b) ? 1.0 : 0.0) + sd_u[static_cast<std::size_t>(a)] * ws.Hu[static_cast<std::size_t>(p + act_i[static_cast<std::size_t>(a)]) + static_cast<std::size_t>(cb) * static_cast<std::size_t>(k_tot)] * sdb;
            }
        }
        if (!ws.solver.solve_gesv_inv(M_sc.data(), M_inv.data(), m_sc)) return 0;
        std::fill_n(Hinv_u_out, kk_len, 0.0);
        for (int c = 0; c < p; ++c) {
            std::copy_n(M_inv.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(m_sc), p, Hinv_u_out + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot));
            for (int a = 0; a < Q_act; ++a) {
                Hinv_u_out[static_cast<std::size_t>(p + act_i[static_cast<std::size_t>(a)]) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] =
                    sd_u[static_cast<std::size_t>(a)] * M_inv[static_cast<std::size_t>(p + a) + static_cast<std::size_t>(c) * static_cast<std::size_t>(m_sc)];
            }
        }
        for (int b = 0; b < Q_act; ++b) {
            const int cb = p + act_i[static_cast<std::size_t>(b)];
            const double sdb = sd_u[static_cast<std::size_t>(b)];
            for (int r = 0; r < p; ++r) {
                Hinv_u_out[static_cast<std::size_t>(r) + static_cast<std::size_t>(cb) * static_cast<std::size_t>(k_tot)] =
                    M_inv[static_cast<std::size_t>(r) + static_cast<std::size_t>(p + b) * static_cast<std::size_t>(m_sc)] * sdb;
            }
            for (int a = 0; a < Q_act; ++a) {
                Hinv_u_out[static_cast<std::size_t>(p + act_i[static_cast<std::size_t>(a)]) + static_cast<std::size_t>(cb) * static_cast<std::size_t>(k_tot)] =
                    sd_u[static_cast<std::size_t>(a)] * M_inv[static_cast<std::size_t>(p + a) + static_cast<std::size_t>(p + b) * static_cast<std::size_t>(m_sc)] * sdb;
            }
        }
        return 1;
    }

    for (int r = 0; r < Q; ++r) {
        ws.Hu[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] +=
            ialp_vec[static_cast<std::size_t>(r)] * inv_u[static_cast<std::size_t>(r)];
    }
    const bool ok = (p > 0 && Q > 0)
        ? ws.solver.lognormal_inverse(ws.Hu.data(), p, Q, nullptr, Hinv_u_out, nullptr)
        : ws.solver.solve_inv(ws.Hu.data(), Hinv_u_out, k_tot);
    if (ok) return 1;
    return ws.solver.solve_gesv_inv(ws.Hu.data(), Hinv_u_out, k_tot) ? 1 : 0;
}

int gamma_pg_core(
    GammaWorkspace &ws,
    int n, int p, int nrand, const int *q, const int *qcum, int Q,
    const double *x, const double *del, const double *di,
    const double *beta_h0, const double *v_h0, const double *alpha_h0_in,
    int mord, int dord, int varfixed, int varnonneg, int exact_deriv,
    bool is_tier_l, bool need_full_hinv_out,
    double *alpha_h0_out, double *beta_h, double *v_h, double *alpha_h,
    double *dft, double *Hinv_out, double *clam0_out, double *se_beta_h,
    double *U_diag_out, double *u_h_out,
    double *k2_out, double *k22_out, int *capped_out, int *hess_pd_out
) {
    for (int i = 0; i < nrand; ++i) {
        if (k2_out) k2_out[i] = 0.0;
        if (k22_out) k22_out[i] = 0.0;
        if (capped_out) capped_out[i] = 0;
    }
    if (hess_pd_out) *hess_pd_out = 1;

    const int m = ws.risk.m;
    const int k_tot = p + Q;
    const fhl::XZDesignView xzv = ws.xz.view();
    const int nth = (Q >= 128) ? fhl::fhl_omp_threads() : 1;

    double min_act_a0 = R_PosInf;
    int any_inact = 0;
    for (int i = 0; i < nrand; ++i) {
        double a0 = alpha_h0_in[i];
        if (!std::isfinite(a0)) return 0;
        if (varfixed && a0 <= 0.0) {
            ws.act_comp[static_cast<std::size_t>(i)] = 0;
            any_inact = 1;
            alpha_h0_out[i] = 0.0;
            alpha_h[i] = 0.0;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ws.act_q_flag[static_cast<std::size_t>(r)] = 0;
                ws.iD_diag[static_cast<std::size_t>(r)] = 0.0;
                ws.v_h0_eff[static_cast<std::size_t>(r)] = 0.0;
                ws.iu_h0[static_cast<std::size_t>(r)] = 1.0;
                ws.U_diag0[static_cast<std::size_t>(r)] = 0.0;
                ws.d_diag0[static_cast<std::size_t>(r)] = 0.0;
            }
        } else {
            ws.act_comp[static_cast<std::size_t>(i)] = 1;
            if (!varfixed && a0 < 1e-6) a0 = 1e-6;
            else if (a0 < 1e-30) a0 = 1e-30;
            if (a0 < min_act_a0) min_act_a0 = a0;
            alpha_h0_out[i] = a0;
            alpha_h[i] = a0;
            const double ia0 = 1.0 / a0;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ws.act_q_flag[static_cast<std::size_t>(r)] = 1;
                ws.iD_diag[static_cast<std::size_t>(r)] = ia0;
                ws.v_h0_eff[static_cast<std::size_t>(r)] = v_h0[r];
                const double iu = std::exp(v_h0[r]);
                if (!std::isfinite(iu) || iu <= 0.0) return 0;
                ws.iu_h0[static_cast<std::size_t>(r)] = iu;
                ws.U_diag0[static_cast<std::size_t>(r)] = ia0 * iu;
                ws.d_diag0[static_cast<std::size_t>(r)] = a0 / iu;
            }
        }
    }
    const bool use_scaled = (any_inact != 0 || min_act_a0 <= 1e-3);

    if (ws.have_cache) {
        std::copy_n(ws.expeta_cache.data(), n, ws.expeta.data());
        std::copy_n(ws.tM_exp_cache.data(), m, ws.tM_exp.data());
        std::copy_n(ws.cla0_cache.data(), m, ws.cla0.data());
    } else {
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
            Eigen::Map<const Eigen::VectorXd> b_map(beta_h0, p);
            Eigen::Map<Eigen::VectorXd>(ws.xb.data(), n).noalias() = X_map * b_map;
        } else {
            std::fill_n(ws.xb.data(), n, 0.0);
        }
        fhl::z_mv(xzv, ws.v_h0_eff.data(), ws.zv.data());
        for (int i = 0; i < n; ++i) {
            const double ev = std::exp(ws.xb[static_cast<std::size_t>(i)] + ws.zv[static_cast<std::size_t>(i)]);
            if (!std::isfinite(ev)) return 0;
            ws.expeta[static_cast<std::size_t>(i)] = ev;
        }
        fhl::risk_backward(ws.risk, ws.expeta.data(), ws.tM_exp.data(), ws.risk_ws);
        for (int r = 0; r < m; ++r) {
            const double den = ws.tM_exp[static_cast<std::size_t>(r)];
            if (!std::isfinite(den) || den <= 0.0) return 0;
            const double c0 = di[r] / den;
            ws.cla0[static_cast<std::size_t>(r)] = c0;
            ws.as_vec[static_cast<std::size_t>(r)] = (c0 * c0) / di[r];
        }
        fhl::risk_forward(ws.risk, ws.cla0.data(), ws.clam0.data(), ws.risk_ws);
        if (!is_tier_l) {
            fhl::gram0(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0.data(), ws.gram_ws);
        } else {
            fhl::build_x_blocks(xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);
            if (mord == 1 && p > 0 && Q > 0) {
                Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
                fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        ws.res_v[static_cast<std::size_t>(i)] = del[i] - ws.expeta[static_cast<std::size_t>(i)] * ws.clam0[static_cast<std::size_t>(i)];
    }
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
        Eigen::Map<const Eigen::VectorXd> rv_map(ws.res_v.data(), n);
        Eigen::Map<Eigen::VectorXd>(dft, p).noalias() = X_map.transpose() * rv_map;
    }
    fhl::z_tmv(xzv, ws.res_v.data(), dft + p);
    for (int r = 0; r < Q; ++r) {
        dft[p + r] = ws.act_q_flag[static_cast<std::size_t>(r)]
            ? ((dft[p + r] + ws.iD_diag[static_cast<std::size_t>(r)]) - (ws.iD_diag[static_cast<std::size_t>(r)] * ws.iu_h0[static_cast<std::size_t>(r)]))
            : 0.0;
    }

    if (!is_tier_l) {
        // Dense Q <= 2000 pre-step
        const std::size_t kk_len = static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot);
        const std::size_t qq_len = static_cast<std::size_t>(Q) * static_cast<std::size_t>(Q);

        bool W_inv_valid = false;
        if (mord == 1 && p > 0) {
            bool dinv_ok = true;
            if (use_scaled) {
                for (int c = 0; c < Q; ++c) {
                    std::copy_n(ws.H0.data() + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot) + p,
                                Q, ws.T_zz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q));
                }
                dinv_ok = ws.solver.scaled_eval_winv(
                    0, Q, ws.T_zz.data(), ws.d_diag0.data(), nullptr, M_PI,
                    ws.dinv.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, ws.W_inv_cache.data()
                );
                if (dinv_ok) W_inv_valid = true;
            } else {
                for (int c = 0; c < Q; ++c) {
                    std::copy_n(ws.H0.data() + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot) + p,
                                Q, ws.T_zz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q));
                    ws.T_zz[static_cast<std::size_t>(c) + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q)] +=
                        ws.U_diag0[static_cast<std::size_t>(c)];
                }
                dinv_ok = ws.solver.solve_inv(ws.T_zz.data(), ws.dinv.data(), Q);
            }
            if (!dinv_ok) return 0;

            Eigen::Map<const Eigen::MatrixXd> dinv_map(ws.dinv.data(), Q, Q);
            for (int k = 0; k < p; ++k) {
                double *dmu0_col = ws.dmu0_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *dc_col = ws.dc_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *da_col = ws.da_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
                ws.dw_ptrs[static_cast<std::size_t>(k)] = dmu0_col;
                ws.db_ptrs[static_cast<std::size_t>(k)] = dc_col;
                ws.da_ptrs[static_cast<std::size_t>(k)] = da_col;

                Eigen::Map<const Eigen::VectorXd> g_zk(ws.H0.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(k_tot) + p, Q);
                Eigen::Map<Eigen::VectorXd> dv_k(ws.dv_db.data(), Q);
                dv_k.noalias() = -(dinv_map * g_zk);

                if (exact_deriv) {
                    fhl::DoubleDouble dq{};
                    for (int r = 0; r < Q; ++r) {
                        dq.add(ws.dinv[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(Q)] *
                               ws.U_diag0[static_cast<std::size_t>(r)] * dv_k[r]);
                    }
                    ws.dQ_tr_vec[static_cast<std::size_t>(k)] = dq.to_double();
                }

                fhl::z_mv(xzv, dv_k.data(), ws.xz_k.data());
                const double *x_col = x + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                for (int i = 0; i < n; ++i) {
                    dmu0_col[i] = ws.expeta[static_cast<std::size_t>(i)] * (x_col[i] + ws.xz_k[static_cast<std::size_t>(i)]);
                }
                fhl::risk_backward(ws.risk, dmu0_col, ws.tM_dmu0.data(), ws.risk_ws);
                for (int r = 0; r < m; ++r) {
                    const double dcl = -ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_dmu0[static_cast<std::size_t>(r)];
                    ws.dcla0b_k[static_cast<std::size_t>(r)] = dcl;
                    da_col[r] = (2.0 * ws.cla0[static_cast<std::size_t>(r)] / di[r]) * dcl;
                }
                fhl::risk_forward(ws.risk, ws.dcla0b_k.data(), dc_col, ws.risk_ws);
            }

            fhl::gram1_trace_batch(
                xzv, false, ws.risk, ws.dinv.data(),
                ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                p, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                ws.ad1_vec.data(), ws.gram_ws
            );
            for (int k = 0; k < p; ++k) {
                dft[k] -= 0.5 * (exact_deriv ? (ws.ad1_vec[static_cast<std::size_t>(k)] + ws.dQ_tr_vec[static_cast<std::size_t>(k)])
                                             : ws.ad1_vec[static_cast<std::size_t>(k)]);
            }
        }

        std::copy_n(ws.H0.data(), kk_len, ws.H.data());
        for (int r = 0; r < Q; ++r) {
            ws.H[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] +=
                ws.U_diag0[static_cast<std::size_t>(r)];
        }
        bool step_ok = true;
        if (use_scaled) {
            step_ok = ws.solver.scaled_eval_winv(
                p, Q, ws.H0.data(), ws.d_diag0.data(), dft, M_PI,
                nullptr, nullptr, ws.step.data(), nullptr, nullptr, nullptr,
                W_inv_valid ? ws.W_inv_cache.data() : nullptr, nullptr
            );
        } else {
            step_ok = ws.solver.schur_solve_step(ws.H.data(), p, Q, (mord == 1 && p > 0) ? ws.dinv.data() : nullptr, dft, ws.step.data());
        }
        if (!step_ok) return 0;

        // Update beta_h, v_h, u_h
        for (int j = 0; j < p; ++j) beta_h[j] = beta_h0[j] + ws.step[static_cast<std::size_t>(j)];
        for (int r = 0; r < Q; ++r) {
            if (ws.act_q_flag[static_cast<std::size_t>(r)]) {
                v_h[r] = ws.v_h0_eff[static_cast<std::size_t>(r)] + ws.step[static_cast<std::size_t>(p + r)];
                const double uh = std::exp(v_h[r]);
                if (!std::isfinite(uh) || uh <= 0.0) return 0;
                u_h_out[r] = uh;
                U_diag_out[r] = ws.iD_diag[static_cast<std::size_t>(r)] * uh;
            } else {
                v_h[r] = 0.0;
                u_h_out[r] = 1.0;
                U_diag_out[r] = 0.0;
            }
        }
        for (int i = 0; i < nrand; ++i) {
            const double a0 = alpha_h0_out[i];
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ws.d_diag1[static_cast<std::size_t>(r)] = ws.act_comp[static_cast<std::size_t>(i)] ? (a0 / u_h_out[r]) : 0.0;
            }
        }

        // Post-step recomputation
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
            Eigen::Map<const Eigen::VectorXd> bh_map(beta_h, p);
            Eigen::Map<Eigen::VectorXd>(ws.xb.data(), n).noalias() = X_map * bh_map;
        } else {
            std::fill_n(ws.xb.data(), n, 0.0);
        }
        fhl::z_mv(xzv, v_h, ws.zv.data());
        for (int i = 0; i < n; ++i) {
            const double ev = std::exp(ws.xb[static_cast<std::size_t>(i)] + ws.zv[static_cast<std::size_t>(i)]);
            if (!std::isfinite(ev)) return 0;
            ws.expeta[static_cast<std::size_t>(i)] = ev;
        }
        fhl::risk_backward(ws.risk, ws.expeta.data(), ws.tM_exp.data(), ws.risk_ws);
        for (int r = 0; r < m; ++r) {
            const double den = ws.tM_exp[static_cast<std::size_t>(r)];
            if (!std::isfinite(den) || den <= 0.0) return 0;
            const double c0 = di[r] / den;
            ws.cla0[static_cast<std::size_t>(r)] = c0;
            ws.as_vec[static_cast<std::size_t>(r)] = (c0 * c0) / di[r];
        }
        fhl::risk_forward(ws.risk, ws.cla0.data(), clam0_out, ws.risk_ws);
        std::copy_n(clam0_out, n, ws.clam0.data());
        fhl::gram0(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0.data(), ws.gram_ws);
        std::copy_n(ws.expeta.data(), n, ws.expeta_cache.data());
        std::copy_n(ws.tM_exp.data(), m, ws.tM_exp_cache.data());
        std::copy_n(ws.cla0.data(), m, ws.cla0_cache.data());
        ws.have_cache = true;

        std::copy_n(ws.H0.data(), kk_len, ws.H.data());
        for (int r = 0; r < Q; ++r) {
            ws.H[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] += U_diag_out[r];
        }
        bool inv_ok = true;
        if (use_scaled) {
            inv_ok = ws.solver.scaled_eval(p, Q, ws.H0.data(), ws.d_diag1.data(), nullptr, M_PI, ws.Hinv.data(), ws.invt.data(), nullptr, nullptr, nullptr, nullptr);
        } else {
            inv_ok = (p > 0)
                ? ws.solver.lognormal_inverse(ws.H.data(), p, Q, nullptr, ws.Hinv.data(), ws.invt.data())
                : ws.solver.solve_inv(ws.H.data(), ws.Hinv.data(), k_tot);
            if (inv_ok && p == 0) std::copy_n(ws.Hinv.data(), qq_len, ws.invt.data());
        }
        if (!inv_ok) return 0;
        for (int j = 0; j < p; ++j) {
            se_beta_h[j] = std::sqrt(std::max(0.0, ws.Hinv[static_cast<std::size_t>(j) + static_cast<std::size_t>(j) * static_cast<std::size_t>(k_tot)]));
        }
        if (Hinv_out) std::copy_n(ws.Hinv.data(), kk_len, Hinv_out);

        if (!varfixed) {
            if (dord == 2) fhl::z_tmv(xzv, del, ws.zd.data());
            const int eval_ok = gamma_eval_multire_derivs(
                ws, n, p, nrand, q, qcum, Q, di,
                ws.expeta.data(), ws.tM_exp.data(), ws.cla0.data(), ws.as_vec.data(), ws.clam0.data(),
                v_h, u_h_out, alpha_h0_out, ws.iD_diag.data(), ws.act_comp.data(),
                ws.H0.data(), ws.Hinv.data(), ws.invt.data(), (dord == 2) ? ws.zd.data() : nullptr,
                dord, varnonneg, false, ws.k2_vec.data(), ws.Hess_a.data()
            );
            if (eval_ok < 0) return eval_ok;
        }
    } else {
        // Tier-L (Q > 2000)
        if (ws.have_cache && mord == 1 && p > 0 && Q > 0) {
            Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
            fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
        }

        if (mord == 1 && p > 0) {
            int Q_act0 = Q;
            if (!gamma_1buf_phase1(ws, p, Q, use_scaled, ws.d_diag0.data(), ws.U_diag0.data(),
                                   ws.H0_bb.data(), ws.H0_bz.data(), nullptr, nullptr, &Q_act0,
                                   nullptr, nullptr, nullptr, nullptr)) {
                return 0;
            }
            gamma_scatter_winv(ws, Q, Q_act0, use_scaled);
            Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
            for (int k = 0; k < p; ++k) {
                double *dmu0_col = ws.dmu0_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *dc_col = ws.dc_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                double *da_col = ws.da_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
                ws.dw_ptrs[static_cast<std::size_t>(k)] = dmu0_col;
                ws.db_ptrs[static_cast<std::size_t>(k)] = dc_col;
                ws.da_ptrs[static_cast<std::size_t>(k)] = da_col;

                for (int r = 0; r < Q; ++r) {
                    ws.dv_db[static_cast<std::size_t>(r)] = -ws.Wb[static_cast<std::size_t>(r) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(k)];
                }
                if (exact_deriv) {
                    fhl::DoubleDouble dq{};
                    for (int r = 0; r < Q; ++r) dq.add(buf(r, r) * ws.U_diag0[static_cast<std::size_t>(r)] * ws.dv_db[static_cast<std::size_t>(r)]);
                    ws.dQ_tr_vec[static_cast<std::size_t>(k)] = dq.to_double();
                }
                fhl::z_mv(xzv, ws.dv_db.data(), ws.xz_k.data());
                const double *x_col = x + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
                for (int i = 0; i < n; ++i) dmu0_col[i] = ws.expeta[static_cast<std::size_t>(i)] * (x_col[i] + ws.xz_k[static_cast<std::size_t>(i)]);
                fhl::risk_backward(ws.risk, dmu0_col, ws.tM_dmu0.data(), ws.risk_ws);
                for (int r = 0; r < m; ++r) {
                    const double dcl = -ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_dmu0[static_cast<std::size_t>(r)];
                    ws.dcla0b_k[static_cast<std::size_t>(r)] = dcl;
                    da_col[r] = (2.0 * ws.cla0[static_cast<std::size_t>(r)] / di[r]) * dcl;
                }
                fhl::risk_forward(ws.risk, ws.dcla0b_k.data(), dc_col, ws.risk_ws);
            }
            fhl::gram1_trace_batch(
                xzv, false, ws.risk, buf.data(),
                ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                p, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
                ws.ad1_vec.data(), ws.gram_ws
            );
            for (int k = 0; k < p; ++k) {
                dft[k] -= 0.5 * (exact_deriv ? (ws.ad1_vec[static_cast<std::size_t>(k)] + ws.dQ_tr_vec[static_cast<std::size_t>(k)])
                                             : ws.ad1_vec[static_cast<std::size_t>(k)]);
            }
            Eigen::Map<const Eigen::VectorXd> rz(dft + p, Q);
            Eigen::Map<Eigen::VectorXd> uz(ws.u_z.data(), Q);
            uz.noalias() = buf * rz;
            Eigen::Map<const Eigen::MatrixXd> Wb_map(ws.Wb.data(), Q, p);
            Eigen::Map<const Eigen::MatrixXd> Hbz_map(ws.H0_bz.data(), p, Q);
            Eigen::Map<const Eigen::MatrixXd> Si_map(ws.S_inv.data(), p, p);
            Eigen::VectorXd rs = Eigen::Map<const Eigen::VectorXd>(dft, p) - Hbz_map * uz;
            Eigen::Map<Eigen::VectorXd> sb(ws.step.data(), p);
            sb.noalias() = Si_map * rs;
            Eigen::Map<Eigen::VectorXd>(ws.step.data() + p, Q).noalias() = uz - Wb_map * sb;
        } else {
            // mord == 0: solve pre-step via 0-Q^2 PCG!
            for (int r = 0; r < n; ++r) ws.mu_vec[static_cast<std::size_t>(r)] = ws.expeta[static_cast<std::size_t>(r)] * ws.clam0[static_cast<std::size_t>(r)];
            for (int cz = 0; cz < Q; ++cz) {
                double s = 0.0;
                for (int t = xzv.col_ptr[cz]; t < xzv.col_ptr[cz + 1]; ++t) {
                    const double zv = xzv.col_val[t];
                    s += ws.mu_vec[static_cast<std::size_t>(xzv.row_idx[t])] * (zv * zv);
                }
                ws.mu_z[static_cast<std::size_t>(cz)] = s;
            }
            auto mv_fn = [&](const double *v_in, double *y_out) {
                fhl::h0zz_mv(xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), v_in, y_out, ws.gram_ws);
            };
            bool pcg_ok = false;
            const fhl::PcgConfig cfg{800, 1e-12, 1e-14};
            if (use_scaled) {
                for (int r = 0; r < Q; ++r) ws.precond_diag[static_cast<std::size_t>(r)] = 1.0 / (1.0 + ws.d_diag0[static_cast<std::size_t>(r)] * ws.mu_z[static_cast<std::size_t>(r)]);
                auto w_prec = [&](const double *r_in, double *z_out) {
                    for (int r = 0; r < Q; ++r) z_out[r] = ws.precond_diag[static_cast<std::size_t>(r)] * r_in[r];
                };
                pcg_ok = ws.solver.solve_schur_pcg_scaled(p, Q, ws.H0_bb.data(), ws.H0_bz.data(), ws.d_diag0.data(), dft, dft + p, mv_fn, w_prec, ws.step.data(), ws.step.data() + p, nullptr, nullptr, cfg, nth);
            } else {
                for (int r = 0; r < Q; ++r) ws.precond_diag[static_cast<std::size_t>(r)] = 1.0 / (ws.U_diag0[static_cast<std::size_t>(r)] + ws.mu_z[static_cast<std::size_t>(r)]);
                auto hzz_mv = [&](const double *v_in, double *y_out) {
                    mv_fn(v_in, y_out);
                    for (int r = 0; r < Q; ++r) y_out[r] += ws.U_diag0[static_cast<std::size_t>(r)] * v_in[r];
                };
                auto hzz_prec = [&](const double *r_in, double *z_out) {
                    for (int r = 0; r < Q; ++r) z_out[r] = ws.precond_diag[static_cast<std::size_t>(r)] * r_in[r];
                };
                pcg_ok = ws.solver.solve_schur_pcg(p, Q, ws.H0_bb.data(), ws.H0_bz.data(), dft, dft + p, hzz_mv, hzz_prec, ws.step.data(), ws.step.data() + p, nullptr, nullptr, cfg, nth);
            }
            if (!pcg_ok) {
                Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
                fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
                int Q_act0 = Q;
                if (!gamma_1buf_phase1(ws, p, Q, use_scaled, ws.d_diag0.data(), ws.U_diag0.data(),
                                       ws.H0_bb.data(), ws.H0_bz.data(), dft, dft + p, &Q_act0,
                                       nullptr, nullptr, ws.step.data(), ws.step.data() + p)) {
                    return 0;
                }
            }
        }

        for (int j = 0; j < p; ++j) beta_h[j] = beta_h0[j] + ws.step[static_cast<std::size_t>(j)];
        for (int r = 0; r < Q; ++r) {
            if (ws.act_q_flag[static_cast<std::size_t>(r)]) {
                v_h[r] = ws.v_h0_eff[static_cast<std::size_t>(r)] + ws.step[static_cast<std::size_t>(p + r)];
                const double uh = std::exp(v_h[r]);
                if (!std::isfinite(uh) || uh <= 0.0) return 0;
                u_h_out[r] = uh;
                U_diag_out[r] = ws.iD_diag[static_cast<std::size_t>(r)] * uh;
            } else {
                v_h[r] = 0.0;
                u_h_out[r] = 1.0;
                U_diag_out[r] = 0.0;
            }
        }
        for (int i = 0; i < nrand; ++i) {
            const double a0 = alpha_h0_out[i];
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ws.d_diag1[static_cast<std::size_t>(r)] = ws.act_comp[static_cast<std::size_t>(i)] ? (a0 / u_h_out[r]) : 0.0;
            }
        }

        // Post-step recomputation + cache update
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
            Eigen::Map<const Eigen::VectorXd> bh_map(beta_h, p);
            Eigen::Map<Eigen::VectorXd>(ws.xb.data(), n).noalias() = X_map * bh_map;
        } else {
            std::fill_n(ws.xb.data(), n, 0.0);
        }
        fhl::z_mv(xzv, v_h, ws.zv.data());
        for (int i = 0; i < n; ++i) {
            const double ev = std::exp(ws.xb[static_cast<std::size_t>(i)] + ws.zv[static_cast<std::size_t>(i)]);
            if (!std::isfinite(ev)) return 0;
            ws.expeta[static_cast<std::size_t>(i)] = ev;
        }
        fhl::risk_backward(ws.risk, ws.expeta.data(), ws.tM_exp.data(), ws.risk_ws);
        for (int r = 0; r < m; ++r) {
            const double den = ws.tM_exp[static_cast<std::size_t>(r)];
            if (!std::isfinite(den) || den <= 0.0) return 0;
            const double c0 = di[r] / den;
            ws.cla0[static_cast<std::size_t>(r)] = c0;
            ws.as_vec[static_cast<std::size_t>(r)] = (c0 * c0) / di[r];
        }
        fhl::risk_forward(ws.risk, ws.cla0.data(), clam0_out, ws.risk_ws);
        std::copy_n(clam0_out, n, ws.clam0.data());
        std::copy_n(ws.expeta.data(), n, ws.expeta_cache.data());
        std::copy_n(ws.tM_exp.data(), m, ws.tM_exp_cache.data());
        std::copy_n(ws.cla0.data(), m, ws.cla0_cache.data());
        ws.have_cache = true;

        fhl::build_x_blocks(xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);

        const bool fast_post_pcg = (dord == 0 && varfixed && !need_full_hinv_out);
        if (fast_post_pcg) {
            if (p > 0) {
                for (int r = 0; r < n; ++r) ws.mu_vec[static_cast<std::size_t>(r)] = ws.expeta[static_cast<std::size_t>(r)] * ws.clam0[static_cast<std::size_t>(r)];
                for (int cz = 0; cz < Q; ++cz) {
                    double s = 0.0;
                    for (int t = xzv.col_ptr[cz]; t < xzv.col_ptr[cz + 1]; ++t) {
                        const double zv = xzv.col_val[t];
                        s += ws.mu_vec[static_cast<std::size_t>(xzv.row_idx[t])] * (zv * zv);
                    }
                    ws.mu_z[static_cast<std::size_t>(cz)] = s;
                }
                auto mv_fn = [&](const double *v_in, double *y_out) {
                    fhl::h0zz_mv(xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), v_in, y_out, ws.gram_ws);
                };
                bool pcg_ok = false;
                const fhl::PcgConfig cfg{800, 1e-12, 1e-14};
                if (use_scaled) {
                    for (int r = 0; r < Q; ++r) ws.precond_diag[static_cast<std::size_t>(r)] = 1.0 / (1.0 + ws.d_diag1[static_cast<std::size_t>(r)] * ws.mu_z[static_cast<std::size_t>(r)]);
                    auto w_prec = [&](const double *r_in, double *z_out) {
                        for (int r = 0; r < Q; ++r) z_out[r] = ws.precond_diag[static_cast<std::size_t>(r)] * r_in[r];
                    };
                    pcg_ok = ws.solver.solve_schur_pcg_scaled(p, Q, ws.H0_bb.data(), ws.H0_bz.data(), ws.d_diag1.data(), nullptr, nullptr, mv_fn, w_prec, nullptr, nullptr, ws.S_inv.data(), nullptr, cfg, nth);
                } else {
                    for (int r = 0; r < Q; ++r) ws.precond_diag[static_cast<std::size_t>(r)] = 1.0 / (U_diag_out[r] + ws.mu_z[static_cast<std::size_t>(r)]);
                    auto hzz_mv = [&](const double *v_in, double *y_out) {
                        mv_fn(v_in, y_out);
                        for (int r = 0; r < Q; ++r) y_out[r] += U_diag_out[r] * v_in[r];
                    };
                    auto hzz_prec = [&](const double *r_in, double *z_out) {
                        for (int r = 0; r < Q; ++r) z_out[r] = ws.precond_diag[static_cast<std::size_t>(r)] * r_in[r];
                    };
                    pcg_ok = ws.solver.solve_schur_pcg(p, Q, ws.H0_bb.data(), ws.H0_bz.data(), nullptr, nullptr, hzz_mv, hzz_prec, nullptr, nullptr, ws.S_inv.data(), nullptr, cfg, nth);
                }
                if (pcg_ok) {
                    for (int j = 0; j < p; ++j) se_beta_h[j] = std::sqrt(std::max(0.0, ws.S_inv[static_cast<std::size_t>(j) + static_cast<std::size_t>(j) * static_cast<std::size_t>(p)]));
                    return 1;
                }
            } else {
                return 1;
            }
        }

        Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
        fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
        int Q_act1 = Q;
        if (!gamma_1buf_phase1(ws, p, Q, use_scaled, ws.d_diag1.data(), U_diag_out,
                               ws.H0_bb.data(), ws.H0_bz.data(), nullptr, nullptr, &Q_act1,
                               nullptr, nullptr, nullptr, nullptr)) {
            return 0;
        }
        for (int j = 0; j < p; ++j) se_beta_h[j] = std::sqrt(std::max(0.0, ws.S_inv[static_cast<std::size_t>(j) + static_cast<std::size_t>(j) * static_cast<std::size_t>(p)]));

        if (!varfixed) {
            // Compute dv_all from H_{zz}^{-1} (or W^{-1} when use_scaled && nrand==1) BEFORE rank-p update
            if (use_scaled && nrand == 1 && ws.act_comp[0]) {
                const double ial2 = 1.0 / (alpha_h0_out[0] * alpha_h0_out[0]);
                std::fill_n(ws.dv_all.data(), Q, 0.0);
                for (int a = 0; a < Q_act1; ++a) {
                    const int r = ws.act_idx[static_cast<std::size_t>(a)];
                    ws.c_sc[static_cast<std::size_t>(a)] = ws.sd[static_cast<std::size_t>(a)] * (ial2 * std::expm1(v_h[r]));
                }
                Eigen::Map<Eigen::VectorXd>(ws.dv_sc.data(), Q_act1).noalias() =
                    buf.topLeftCorner(Q_act1, Q_act1) * Eigen::Map<const Eigen::VectorXd>(ws.c_sc.data(), Q_act1);
                for (int a = 0; a < Q_act1; ++a) {
                    ws.dv_all[static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)])] =
                        ws.sd[static_cast<std::size_t>(a)] * ws.dv_sc[static_cast<std::size_t>(a)];
                }
                gamma_scatter_winv(ws, Q, Q_act1, true);
            } else {
                gamma_scatter_winv(ws, Q, Q_act1, use_scaled);
                for (int i = 0; i < nrand; ++i) {
                    if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
                    const int s1 = qcum[i], s2 = qcum[i + 1];
                    const double ial2 = 1.0 / (alpha_h0_out[i] * alpha_h0_out[i]);
                    double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    double *dv_i = ws.dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    std::fill_n(c_vh_i, Q, 0.0);
                    for (int r = s1; r < s2; ++r) c_vh_i[r] = ial2 * std::expm1(v_h[r]);
                    Eigen::Map<Eigen::VectorXd>(dv_i, Q).noalias() = buf * Eigen::Map<const Eigen::VectorXd>(c_vh_i, Q);
                }
            }
        } else {
            gamma_scatter_winv(ws, Q, Q_act1, use_scaled);
        }

        if (!gamma_1buf_phase2_to_hzz(ws, p, Q)) return 0;
        if (need_full_hinv_out && Hinv_out) {
            Eigen::Map<Eigen::MatrixXd> Hinv_map(Hinv_out, k_tot, k_tot);
            if (p > 0) {
                Hinv_map.topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                Hinv_map.topRightCorner(p, Q) = Pbz_m;
                Hinv_map.bottomLeftCorner(Q, p) = Pbz_m.transpose();
            }
            Hinv_map.bottomRightCorner(Q, Q) = buf;
        }

        if (!varfixed) {
            if (dord == 2) fhl::z_tmv(xzv, del, ws.zd.data());
            const int eval_ok = gamma_eval_multire_derivs(
                ws, n, p, nrand, q, qcum, Q, di,
                ws.expeta.data(), ws.tM_exp.data(), ws.cla0.data(), ws.as_vec.data(), ws.clam0.data(),
                v_h, u_h_out, alpha_h0_out, ws.iD_diag.data(), ws.act_comp.data(),
                nullptr, nullptr, nullptr, (dord == 2) ? ws.zd.data() : nullptr,
                dord, varnonneg, true, ws.k2_vec.data(), ws.Hess_a.data()
            );
            if (eval_ok < 0) return eval_ok;
        }
    }

    // 8. Dispersion parameter updates (shared across Q <= 2000 and Q > 2000)
    if (!varfixed) {
        for (int i = 0; i < nrand; ++i) {
            if (ws.act_comp[static_cast<std::size_t>(i)] && !std::isfinite(ws.k2_vec[static_cast<std::size_t>(i)])) return 0;
            if (k2_out) k2_out[i] = ws.k2_vec[static_cast<std::size_t>(i)];
            if (k22_out) k22_out[i] = ws.Hess_a[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)];
        }
        if (nrand == 1) {
            const double alpha_i = alpha_h0_out[0];
            const double k2 = ws.k2_vec[0], k22 = ws.Hess_a[0];
            const int spd_ok = (std::isfinite(k22) && k22 > 0.0) ? 1 : 0;
            if (hess_pd_out) *hess_pd_out = spd_ok;
            int capped = 0;
            double a_new = alpha_i;
            if (spd_ok) {
                const double step_a = k2 / k22;
                const double max_up = (alpha_i < 0.25) ? 0.5 : (4.0 * alpha_i);
                a_new = alpha_i + step_a;
                if (a_new <= 0.0) { a_new = alpha_i * 0.5; capped = 1; }
                else if (step_a > max_up) { a_new = alpha_i + max_up; capped = 1; }
            } else {
                capped = 1;
                if (k2 > 0.0) a_new = alpha_i + ((alpha_i < 1e-4) ? std::max(9.0 * alpha_i, 1e-4) : std::min(0.5 * alpha_i, 0.25));
                else if (k2 < 0.0) a_new = alpha_i * 0.5;
            }
            alpha_h[0] = a_new;
            if (capped_out) capped_out[0] = capped;
        } else {
            int n_free = 0;
            for (int i = 0; i < nrand; ++i) {
                if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
                const double a0 = alpha_h0_out[i];
                if (!varnonneg && a0 <= 1.0000001e-06 && ws.k2_vec[static_cast<std::size_t>(i)] <= 0.0) {
                    alpha_h[i] = a0 * 0.5;
                    if (capped_out) capped_out[i] = 0;
                } else {
                    ws.free_idx[static_cast<std::size_t>(n_free++)] = i;
                }
            }
            for (int c = 0; c < n_free; ++c) {
                const int fc = ws.free_idx[static_cast<std::size_t>(c)];
                ws.k2_free[static_cast<std::size_t>(c)] = ws.k2_vec[static_cast<std::size_t>(fc)];
                for (int r = 0; r < n_free; ++r) {
                    ws.H_free[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_free)] =
                        ws.Hess_a[static_cast<std::size_t>(ws.free_idx[static_cast<std::size_t>(r)]) + static_cast<std::size_t>(fc) * static_cast<std::size_t>(nrand)];
                }
            }
            int spd_ok = 1;
            if (n_free > 0) {
                if (dord == 0) {
                    std::vector<double> H_sym(static_cast<std::size_t>(n_free) * static_cast<std::size_t>(n_free));
                    for (int c = 0; c < n_free; ++c) {
                        for (int r = 0; r < n_free; ++r) {
                            H_sym[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_free)] =
                                0.5 * (ws.H_free[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * static_cast<std::size_t>(n_free)] +
                                       ws.H_free[static_cast<std::size_t>(c) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_free)]);
                        }
                    }
                    spd_ok = ws.solver.solve_spd(H_sym.data(), ws.k2_free.data(), ws.step_free.data(), n_free, 1) ? 1 : 0;
                    if (spd_ok) {
                        if (!ws.solver.solve_gesv(ws.H_free.data(), ws.k2_free.data(), ws.step_free.data(), n_free, 1)) spd_ok = 0;
                    }
                } else {
                    spd_ok = ws.solver.solve_spd(ws.H_free.data(), ws.k2_free.data(), ws.step_free.data(), n_free, 1) ? 1 : 0;
                }
            }
            if (hess_pd_out) *hess_pd_out = spd_ok;
            if (spd_ok && n_free > 0) {
                double scale = 1.0;
                for (int f = 0; f < n_free; ++f) {
                    const int idx = ws.free_idx[static_cast<std::size_t>(f)];
                    const double ai = alpha_h0_out[idx], sa = ws.step_free[static_cast<std::size_t>(f)];
                    const double max_up = (ai < 0.25) ? 0.5 : (4.0 * ai);
                    if (sa > max_up) {
                        const double sc = max_up / sa;
                        if (sc < scale) scale = sc;
                        if (capped_out) capped_out[idx] = 1;
                    }
                }
                for (int f = 0; f < n_free; ++f) {
                    const int idx = ws.free_idx[static_cast<std::size_t>(f)];
                    const double ai = alpha_h0_out[idx];
                    double a_new = ai + scale * ws.step_free[static_cast<std::size_t>(f)];
                    if (!std::isfinite(a_new) || a_new <= 0.0) {
                        a_new = ai * 0.5;
                        if (capped_out) capped_out[idx] = 1;
                    }
                    alpha_h[idx] = a_new;
                }
            } else if (n_free > 0) {
                for (int f = 0; f < n_free; ++f) {
                    const int idx = ws.free_idx[static_cast<std::size_t>(f)];
                    const double ai = alpha_h0_out[idx], ki = ws.k2_vec[static_cast<std::size_t>(idx)];
                    const double hii = ws.Hess_a[static_cast<std::size_t>(idx) + static_cast<std::size_t>(idx) * static_cast<std::size_t>(nrand)];
                    double a_new = ai;
                    if (capped_out) capped_out[idx] = 1;
                    if (std::isfinite(hii) && hii > 0.0) {
                        double sa = ki / hii;
                        const double max_up = (ai < 0.25) ? 0.5 : (4.0 * ai);
                        if (sa > max_up) sa = max_up;
                        a_new = ai + sa;
                        if (a_new <= 0.0) a_new = ai * 0.5;
                    } else {
                        if (ki > 0.0) a_new = ai + ((ai < 1e-4) ? std::max(9.0 * ai, 1e-4) : std::min(0.5 * ai, 0.25));
                        else if (ki < 0.0) a_new = ai * 0.5;
                    }
                    alpha_h[idx] = a_new;
                }
            }
        }
    }
    return 1;
}

int gamma_se_core(
    GammaWorkspace &ws,
    int n, int p, int nrand, const int *q, const int *qcum, int Q,
    const double *x, const double *del, const double *di,
    const double *beta_h1, const double *v_h1,
    const double *alpha_h, const double *alpha_h1,
    int dord, int varfixed, int varnonneg, bool is_tier_l,
    double *se_lam_out, double *scalars_out
) {
    const double pi_const = M_PI;
    const int m = ws.risk.m;
    const int k_tot = p + Q;
    const fhl::XZDesignView xzv = ws.xz.view();

    double min_act_a = R_PosInf;
    int any_inact = 0;
    int Q_act = 0;
    for (int i = 0; i < nrand; ++i) {
        const double a1_cand = alpha_h1[i];
        const double a0_cand = (alpha_h != nullptr) ? alpha_h[i] : a1_cand;
        const bool boundary_zero = (!varfixed && alpha_h != nullptr &&
            !varnonneg && a0_cand <= 1.0000001e-06 && a1_cand <= 1.0000001e-06);
        const double a_orig = boundary_zero ? a0_cand : a1_cand;
        if (varfixed && (!std::isfinite(a_orig) || a_orig <= 0.0)) {
            ws.act_comp[static_cast<std::size_t>(i)] = 0;
            any_inact = 1;
            ws.a_se[static_cast<std::size_t>(i)] = 0.0;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ws.u_h1[static_cast<std::size_t>(r)] = 1.0;
                ws.iA_diag[static_cast<std::size_t>(r)] = 0.0;
                ws.U_diag[static_cast<std::size_t>(r)] = 0.0;
                ws.d_diag_se[static_cast<std::size_t>(r)] = 0.0;
            }
        } else {
            ws.act_comp[static_cast<std::size_t>(i)] = 1;
            const double a1 = (std::isfinite(a_orig) && a_orig > 1e-30) ? a_orig : 1e-30;
            if (a1 < min_act_a) min_act_a = a1;
            ws.a_se[static_cast<std::size_t>(i)] = a1;
            const double ia = 1.0 / a1;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                const double uh = std::exp(v_h1[r]);
                if (!std::isfinite(uh) || uh <= 0.0) return 0;
                ws.u_h1[static_cast<std::size_t>(r)] = uh;
                ws.iA_diag[static_cast<std::size_t>(r)] = ia;
                ws.U_diag[static_cast<std::size_t>(r)] = ia * uh;
                ws.d_diag_se[static_cast<std::size_t>(r)] = a1 / uh;
                ++Q_act;
            }
        }
    }
    const bool use_scaled_se = (any_inact != 0 || min_act_a <= 1e-3);
    const bool is_cox_limit = (varfixed && Q_act == 0);

    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
        Eigen::Map<const Eigen::VectorXd> b_map(beta_h1, p);
        Eigen::Map<Eigen::VectorXd>(ws.xb.data(), n).noalias() = X_map * b_map;
    } else {
        std::fill_n(ws.xb.data(), n, 0.0);
    }
    fhl::z_mv(xzv, v_h1, ws.zv.data());
    for (int i = 0; i < n; ++i) ws.eta[static_cast<std::size_t>(i)] = ws.xb[static_cast<std::size_t>(i)] + ws.zv[static_cast<std::size_t>(i)];

    if (ws.have_cache) {
        std::copy_n(ws.expeta_cache.data(), n, ws.expeta.data());
        std::copy_n(ws.tM_exp_cache.data(), m, ws.tM_exp.data());
        std::copy_n(ws.cla0_cache.data(), m, ws.cla0.data());
    } else {
        for (int i = 0; i < n; ++i) ws.expeta[static_cast<std::size_t>(i)] = std::exp(ws.eta[static_cast<std::size_t>(i)]);
        fhl::risk_backward(ws.risk, ws.expeta.data(), ws.tM_exp.data(), ws.risk_ws);
        for (int r = 0; r < m; ++r) {
            const double c0 = di[r] / ws.tM_exp[static_cast<std::size_t>(r)];
            ws.cla0[static_cast<std::size_t>(r)] = c0;
            ws.as_vec[static_cast<std::size_t>(r)] = (c0 * c0) / di[r];
        }
        fhl::risk_forward(ws.risk, ws.cla0.data(), ws.clam0.data(), ws.risk_ws);
        if (!is_tier_l) fhl::gram0(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0.data(), ws.gram_ws);
    }

    if (dord == 2) {
        ws.zd.resize(static_cast<std::size_t>(std::max(1, Q)));
        fhl::z_tmv(xzv, del, ws.zd.data());
    }

    double logdet_W = 0.0, logdet_S2pi = 0.0, logdet_zz = 0.0, logdet_S = 0.0, df1 = 0.0;

    if (!is_tier_l) {
        const std::size_t kk_len = static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot);
        const std::size_t qq_len = static_cast<std::size_t>(Q) * static_cast<std::size_t>(Q);
        if (use_scaled_se) {
            if (!ws.solver.scaled_eval(p, Q, ws.H0.data(), ws.d_diag_se.data(), nullptr, pi_const,
                                       ws.Hinv.data(), ws.invt.data(), nullptr, &logdet_W, &logdet_S2pi, nullptr)) {
                return 0;
            }
        } else {
            std::copy_n(ws.H0.data(), kk_len, ws.H.data());
            for (int r = 0; r < Q; ++r) {
                ws.H[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] += ws.U_diag[static_cast<std::size_t>(r)];
            }
            if (p > 0 && Q > 0) {
                double logdet_tot = 0.0;
                if (!ws.solver.lognormal_inverse_logdet(ws.H.data(), p, Q, nullptr, ws.Hinv.data(), ws.invt.data(), &logdet_tot)) return 0;
                Eigen::MatrixXd S_inv_copy = Eigen::Map<const Eigen::MatrixXd>(ws.Hinv.data(), k_tot, k_tot).topLeftCorner(p, p);
                const double ld_Sinv = ws.solver.logdet_spd(S_inv_copy.data(), p);
                if (!std::isfinite(ld_Sinv)) return 0;
                logdet_S = -ld_Sinv;
                logdet_zz = logdet_tot - logdet_S;
            } else if (p == 0) {
                if (!ws.solver.solve_inv(ws.H.data(), ws.Hinv.data(), k_tot)) return 0;
                if (Q > 0) std::copy_n(ws.Hinv.data(), qq_len, ws.invt.data());
                logdet_zz = ws.solver.logdet_spd(ws.H.data(), Q);
                if (!std::isfinite(logdet_zz)) return 0;
                logdet_S = 0.0;
            } else {
                if (!ws.solver.solve_inv(ws.H.data(), ws.Hinv.data(), k_tot)) return 0;
                logdet_S = ws.solver.logdet_spd(ws.H.data(), p);
                if (!std::isfinite(logdet_S)) return 0;
                logdet_zz = 0.0;
            }
        }

        if (!varfixed) {
            const int eval_se_ok = gamma_eval_multire_derivs(
                ws, n, p, nrand, q, qcum, Q, di,
                ws.expeta.data(), ws.tM_exp.data(), ws.cla0.data(), ws.as_vec.data(), ws.clam0.data(),
                v_h1, ws.u_h1.data(), ws.a_se.data(), ws.iA_diag.data(), ws.act_comp.data(),
                ws.H0.data(), ws.Hinv.data(), ws.invt.data(), (dord == 2) ? ws.zd.data() : nullptr,
                dord, varnonneg, false, nullptr, ws.Hess_a.data()
            );
            if (eval_se_ok < 0) return eval_se_ok;
            if (nrand == 1) {
                const double dalp_2 = ws.Hess_a[0];
                se_lam_out[0] = (ws.act_comp[0] && dalp_2 > 0.0 && std::isfinite(dalp_2)) ? std::sqrt(1.0 / dalp_2) : NA_REAL;
            } else {
                const bool inv_h = ws.solver.solve_gesv_inv(ws.Hess_a.data(), ws.Hess_inv.data(), nrand);
                for (int i = 0; i < nrand; ++i) {
                    const double hii = inv_h ? ws.Hess_inv[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] : NA_REAL;
                    se_lam_out[i] = (ws.act_comp[static_cast<std::size_t>(i)] && inv_h && std::isfinite(hii) && hii > 0.0) ? std::sqrt(hii) : NA_REAL;
                }
            }
        }
        df1 = fhl::SchurSolver::trace_ab(ws.Hinv.data(), ws.H0.data(), k_tot);
    } else {
        // Tier-L (Q > 2000) se_core with at most 1 schur_buffer(Q)
        fhl::build_x_blocks(xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);
        if (!is_cox_limit) {
            Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
            fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
            int Q_act_se = Q;
            double ld1 = 0.0, lds = 0.0;
            if (!gamma_1buf_phase1(ws, p, Q, use_scaled_se, ws.d_diag_se.data(), ws.U_diag.data(),
                                   ws.H0_bb.data(), ws.H0_bz.data(), nullptr, nullptr,
                                   &Q_act_se, &ld1, &lds, nullptr, nullptr)) {
                return 0;
            }
            if (use_scaled_se) {
                logdet_W = ld1;
                logdet_S2pi = lds - static_cast<double>(p) * std::log(2.0 * pi_const);
                fhl::DoubleDouble rdf{};
                for (int r = 0; r < Q; ++r) rdf.add(ws.R_diag[static_cast<std::size_t>(r)]);
                df1 = static_cast<double>(p) + rdf.to_double();
            } else {
                logdet_zz = ld1;
                logdet_S = lds;
            }

            if (!varfixed) {
                if (use_scaled_se && nrand == 1 && ws.act_comp[0]) {
                    const double ial2 = 1.0 / (ws.a_se[0] * ws.a_se[0]);
                    std::fill_n(ws.dv_all.data(), Q, 0.0);
                    for (int a = 0; a < Q_act_se; ++a) {
                        const int r = ws.act_idx[static_cast<std::size_t>(a)];
                        ws.c_sc[static_cast<std::size_t>(a)] = ws.sd[static_cast<std::size_t>(a)] * (ial2 * std::expm1(v_h1[r]));
                    }
                    Eigen::Map<Eigen::VectorXd>(ws.dv_sc.data(), Q_act_se).noalias() =
                        buf.topLeftCorner(Q_act_se, Q_act_se) * Eigen::Map<const Eigen::VectorXd>(ws.c_sc.data(), Q_act_se);
                    for (int a = 0; a < Q_act_se; ++a) {
                        ws.dv_all[static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)])] =
                            ws.sd[static_cast<std::size_t>(a)] * ws.dv_sc[static_cast<std::size_t>(a)];
                    }
                    gamma_scatter_winv(ws, Q, Q_act_se, true);
                } else {
                    gamma_scatter_winv(ws, Q, Q_act_se, use_scaled_se);
                    for (int i = 0; i < nrand; ++i) {
                        if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
                        const int s1 = qcum[i], s2 = qcum[i + 1];
                        const double ial2 = 1.0 / (ws.a_se[static_cast<std::size_t>(i)] * ws.a_se[static_cast<std::size_t>(i)]);
                        double *c_vh_i = ws.c_vh_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                        double *dv_i = ws.dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                        std::fill_n(c_vh_i, Q, 0.0);
                        for (int r = s1; r < s2; ++r) c_vh_i[r] = ial2 * std::expm1(v_h1[r]);
                        Eigen::Map<Eigen::VectorXd>(dv_i, Q).noalias() = buf * Eigen::Map<const Eigen::VectorXd>(c_vh_i, Q);
                    }
                }
            } else {
                gamma_scatter_winv(ws, Q, Q_act_se, use_scaled_se);
            }

            if (!gamma_1buf_phase2_to_hzz(ws, p, Q)) return 0;
            if (!use_scaled_se) {
                fhl::DoubleDouble tr_hi_u{};
                for (int r = 0; r < Q; ++r) tr_hi_u.add(buf(r, r) * ws.U_diag[static_cast<std::size_t>(r)]);
                df1 = static_cast<double>(p + Q) - tr_hi_u.to_double();
            }

            if (!varfixed) {
                const int eval_se_ok = gamma_eval_multire_derivs(
                    ws, n, p, nrand, q, qcum, Q, di,
                    ws.expeta.data(), ws.tM_exp.data(), ws.cla0.data(), ws.as_vec.data(), ws.clam0.data(),
                    v_h1, ws.u_h1.data(), ws.a_se.data(), ws.iA_diag.data(), ws.act_comp.data(),
                    nullptr, nullptr, nullptr, (dord == 2) ? ws.zd.data() : nullptr,
                    dord, varnonneg, true, nullptr, ws.Hess_a.data()
                );
                if (eval_se_ok < 0) return eval_se_ok;
                if (nrand == 1) {
                    const double dalp_2 = ws.Hess_a[0];
                    se_lam_out[0] = (ws.act_comp[0] && dalp_2 > 0.0 && std::isfinite(dalp_2)) ? std::sqrt(1.0 / dalp_2) : NA_REAL;
                } else {
                    const bool inv_h = ws.solver.solve_gesv_inv(ws.Hess_a.data(), ws.Hess_inv.data(), nrand);
                    for (int i = 0; i < nrand; ++i) {
                        const double hii = inv_h ? ws.Hess_inv[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] : NA_REAL;
                        se_lam_out[i] = (ws.act_comp[static_cast<std::size_t>(i)] && inv_h && std::isfinite(hii) && hii > 0.0) ? std::sqrt(hii) : NA_REAL;
                    }
                }
            }
        } else {
            if (p > 0) {
                std::copy_n(ws.H0_bb.data(), static_cast<std::size_t>(p) * static_cast<std::size_t>(p), ws.S_bb.data());
                Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
                Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
                if (llt_s.info() != Eigen::Success) return 0;
                double lds = 0.0;
                for (int i = 0; i < p; ++i) lds += std::log(S_map(i, i));
                logdet_S = 2.0 * lds;
                logdet_S2pi = logdet_S - static_cast<double>(p) * std::log(2.0 * pi_const);
            }
            logdet_W = 0.0;
            df1 = static_cast<double>(p);
        }
    }

    fhl::DoubleDouble hlike1_p1{}, hlike1_p2{};
    for (int i = 0; i < n; ++i) hlike1_p1.add(del[i] * ws.eta[static_cast<std::size_t>(i)]);
    for (int r = 0; r < m; ++r) hlike1_p2.add(di[r] * std::log(ws.tM_exp[static_cast<std::size_t>(r)]));
    const double hlike1 = hlike1_p1.to_double() - hlike1_p2.to_double();

    double hlike2 = 0.0, hlike2_cancel = 0.0;
    for (int i = 0; i < nrand; ++i) {
        if (ws.act_comp[static_cast<std::size_t>(i)]) {
            hlike2 += gamma_se_hlike2_comp(ws.a_se[static_cast<std::size_t>(i)], qcum[i], qcum[i + 1], v_h1, ws.u_h1.data(), pi_const);
            if (use_scaled_se) {
                hlike2_cancel += gamma_se_hlike2_cancel_comp(ws.a_se[static_cast<std::size_t>(i)], qcum[i], qcum[i + 1], v_h1, ws.u_h1.data(), pi_const);
            }
        }
    }
    const double hlike = hlike1 + hlike2;

    double second = 0.0;
    if (dord == 2) {
        fhl::DoubleDouble sum_t4{};
        for (int i = 0; i < nrand; ++i) {
            if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
            const double a1 = ws.a_se[static_cast<std::size_t>(i)];
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                const double base_r = 1.0 + a1 * ws.zd[static_cast<std::size_t>(r)];
                if (base_r <= 0.0) return -2;
                sum_t4.add(a1 / base_r);
            }
        }
        second = sum_t4.to_double() / 12.0;
    }

    double hpn1 = hlike1, hpn2 = hlike1;
    if (use_scaled_se) {
        hpn2 = hlike1 + hlike2_cancel - 0.5 * logdet_W;
        hpn1 = hpn2 - 0.5 * logdet_S2pi;
    } else {
        const double logdet_h22 = logdet_zz - static_cast<double>(Q) * std::log(2.0 * pi_const);
        const double logdet_hinv = static_cast<double>(k_tot) * std::log(2.0 * pi_const) - (logdet_zz + logdet_S);
        hpn2 = hlike - 0.5 * logdet_h22;
        hpn1 = hlike + 0.5 * logdet_hinv;
    }
    const double hpn3 = hpn1 + second;

    scalars_out[0] = hlike;
    scalars_out[1] = hpn1;
    scalars_out[2] = hpn2;
    scalars_out[3] = hpn3;
    scalars_out[4] = hlike1;
    scalars_out[5] = df1;
    return 1;
}

} // namespace

extern "C" SEXP fhl_fit_cox_gamma(
    SEXP s_x, SEXP s_z_list, SEXP s_y, SEXP s_del, SEXP s_Mi,
    SEXP s_idx2, SEXP s_t2, SEXP s_di,
    SEXP s_beta_init, SEXP s_v_init, SEXP s_alpha_init,
    SEXP s_mord, SEXP s_dord, SEXP s_varfixed, SEXP s_varnonneg,
    SEXP s_max_iter, SEXP s_convergence, SEXP s_exact_deriv
) {
    (void)s_y;
    (void)s_t2;
    return fhl::fhl_guard_call([&]() -> SEXP {
        if (!Rf_isMatrix(s_x) ||
            (TYPEOF(s_x) != REALSXP && TYPEOF(s_x) != INTSXP && TYPEOF(s_x) != LGLSXP)) {
            fhl::throw_error("s_x must be a numeric matrix in fhl_fit_cox_gamma");
        }
        const int n = Rf_nrows(s_x);
        const int p = Rf_ncols(s_x);
        if (n <= 0 || p < 0) {
            fhl::throw_error("Invalid X dimensions (%d x %d) in fhl_fit_cox_gamma", n, p);
        }
        if (Rf_isNull(s_z_list)) {
            fhl::throw_error("s_z_list must not be NULL in fhl_fit_cox_gamma");
        }
        const int is_z_list = (TYPEOF(s_z_list) == VECSXP && !Rf_isS4(s_z_list));
        const int nrand = is_z_list ? Rf_length(s_z_list) : 1;
        if (nrand <= 0) {
            fhl::throw_error("s_z_list must contain at least one random-effect block in fhl_fit_cox_gamma");
        }

        if (Rf_length(s_mord) != 1) fhl::throw_error("s_mord must be scalar in fhl_fit_cox_gamma");
        const int mord = Rf_asInteger(s_mord);
        if (mord == NA_INTEGER || (mord != 0 && mord != 1)) {
            fhl::throw_error("s_mord must be 0 or 1 in fhl_fit_cox_gamma");
        }
        if (Rf_length(s_dord) != 1) fhl::throw_error("s_dord must be scalar in fhl_fit_cox_gamma");
        const int dord = Rf_asInteger(s_dord);
        if (dord == NA_INTEGER || (dord != 0 && dord != 1 && dord != 2)) {
            fhl::throw_error("s_dord must be 0, 1, or 2 in fhl_fit_cox_gamma");
        }
        if (Rf_length(s_varfixed) != 1) fhl::throw_error("s_varfixed must be scalar in fhl_fit_cox_gamma");
        const int varfixed = Rf_asLogical(s_varfixed);
        if (varfixed == NA_LOGICAL) {
            fhl::throw_error("s_varfixed must be non-NA logical in fhl_fit_cox_gamma");
        }
        if (Rf_length(s_varnonneg) != 1) fhl::throw_error("s_varnonneg must be scalar in fhl_fit_cox_gamma");
        const int varnonneg = Rf_asLogical(s_varnonneg);
        if (varnonneg == NA_LOGICAL) {
            fhl::throw_error("s_varnonneg must be non-NA logical in fhl_fit_cox_gamma");
        }
        if (Rf_length(s_max_iter) != 1) fhl::throw_error("s_max_iter must be scalar in fhl_fit_cox_gamma");
        const int max_iter = Rf_asInteger(s_max_iter);
        if (max_iter == NA_INTEGER || max_iter < 1) {
            fhl::throw_error("s_max_iter must be >= 1 in fhl_fit_cox_gamma");
        }
        if (Rf_length(s_convergence) != 1) fhl::throw_error("s_convergence must be scalar in fhl_fit_cox_gamma");
        const double convergence = Rf_asReal(s_convergence);
        if (!R_FINITE(convergence) || convergence <= 0.0) {
            fhl::throw_error("s_convergence must be positive finite in fhl_fit_cox_gamma");
        }
        if (Rf_length(s_exact_deriv) != 1) fhl::throw_error("s_exact_deriv must be scalar in fhl_fit_cox_gamma");
        const int exact_deriv_raw = Rf_asInteger(s_exact_deriv);
        if (exact_deriv_raw == NA_INTEGER) {
            fhl::throw_error("s_exact_deriv must be a non-NA logical or integer scalar in fhl_fit_cox_gamma");
        }
        const int exact_deriv = (exact_deriv_raw != 0) ? 1 : 0;

        GammaWorkspace ws;
        fhl::unpack_risk(s_Mi, ws.risk);
        if (ws.risk.n != n) {
            fhl::throw_error("Risk-set row count (%d) does not match n (%d) in fhl_fit_cox_gamma", ws.risk.n, n);
        }
        if (Rf_length(s_idx2) != 1 || Rf_asInteger(s_idx2) == NA_INTEGER || Rf_asInteger(s_idx2) != ws.risk.m) {
            fhl::throw_error("s_idx2 must equal risk.m (%d) in fhl_fit_cox_gamma", ws.risk.m);
        }
        if ((TYPEOF(s_del) != REALSXP && TYPEOF(s_del) != INTSXP && TYPEOF(s_del) != LGLSXP) || Rf_length(s_del) != n) {
            fhl::throw_error("s_del length mismatch in fhl_fit_cox_gamma (expected %d)", n);
        }
        if ((TYPEOF(s_di) != REALSXP && TYPEOF(s_di) != INTSXP && TYPEOF(s_di) != LGLSXP) || Rf_length(s_di) != ws.risk.m) {
            fhl::throw_error("s_di length mismatch in fhl_fit_cox_gamma (expected %d)", ws.risk.m);
        }

        ws.xz.init_from_sexp(s_x, s_z_list, n);
        for (int i = 0; i < nrand; ++i) {
            if (ws.xz.q_blocks[static_cast<std::size_t>(i)] <= 0) {
                fhl::throw_error("Random-effect dimension must be positive in fhl_fit_cox_gamma");
            }
        }
        const int Q = ws.xz.Q;
        const int k_tot = p + Q;
        const int *q = ws.xz.q_blocks.data();
        const int *qcum = ws.xz.qcum.data();

        if ((TYPEOF(s_beta_init) != REALSXP && TYPEOF(s_beta_init) != INTSXP && TYPEOF(s_beta_init) != LGLSXP) ||
            Rf_length(s_beta_init) != p) {
            fhl::throw_error("s_beta_init length mismatch in fhl_fit_cox_gamma (expected %d)", p);
        }
        if ((TYPEOF(s_v_init) != REALSXP && TYPEOF(s_v_init) != INTSXP && TYPEOF(s_v_init) != LGLSXP) ||
            Rf_length(s_v_init) != Q) {
            fhl::throw_error("s_v_init length mismatch in fhl_fit_cox_gamma (expected %d)", Q);
        }
        if ((TYPEOF(s_alpha_init) != REALSXP && TYPEOF(s_alpha_init) != INTSXP && TYPEOF(s_alpha_init) != LGLSXP) ||
            Rf_length(s_alpha_init) != nrand) {
            fhl::throw_error("s_alpha_init length mismatch in fhl_fit_cox_gamma (expected %d)", nrand);
        }

        const double *x_ptr = ws.xz.X_ext;
        const double *del_ptr = gamma_real_ptr(s_del, ws.del_buf);
        const double *di_ptr = gamma_real_ptr(s_di, ws.di_buf);
        const double *beta_in_ptr = (p > 0) ? gamma_real_ptr(s_beta_init, ws.beta_init_buf) : nullptr;
        const double *v_in_ptr = (Q > 0) ? gamma_real_ptr(s_v_init, ws.v_init_buf) : nullptr;
        const double *alpha_in_ptr = gamma_real_ptr(s_alpha_init, ws.alpha_init_buf);

        for (int i = 0; i < n; ++i) {
            if (!R_FINITE(del_ptr[i])) fhl::throw_error("s_del contains non-finite values in fhl_fit_cox_gamma");
        }
        for (int r = 0; r < ws.risk.m; ++r) {
            if (!R_FINITE(di_ptr[r]) || di_ptr[r] <= 0.0) fhl::throw_error("s_di must be positive finite in fhl_fit_cox_gamma");
        }
        for (int j = 0; j < p; ++j) {
            if (!R_FINITE(beta_in_ptr[j])) fhl::throw_error("s_beta_init contains non-finite values in fhl_fit_cox_gamma");
        }
        for (int r = 0; r < Q; ++r) {
            if (!R_FINITE(v_in_ptr[r])) fhl::throw_error("s_v_init contains non-finite values in fhl_fit_cox_gamma");
        }
        for (int i = 0; i < nrand; ++i) {
            if (!R_FINITE(alpha_in_ptr[i]) || alpha_in_ptr[i] < 0.0) {
                fhl::throw_error("s_alpha_init must be finite and non-negative in fhl_fit_cox_gamma");
            }
        }

        const bool full_mat = fhl::fhl_option_full_matrix();
        const bool compact_ret = (!full_mat && Q > 2000);
        const bool is_tier_l = (Q > 2000);

        ws.init_sizes(n, p, Q, ws.risk.m, nrand, is_tier_l, mord, dord, varfixed != 0, exact_deriv != 0);

        fhl::ProtectGuard pg;
        SEXP s_beta_h0 = pg.protect(Rf_allocMatrix(REALSXP, p, 1));
        SEXP s_v_h0 = pg.protect(Rf_allocMatrix(REALSXP, Q, 1));
        SEXP s_alpha_h0_out = pg.protect(Rf_allocVector(REALSXP, nrand));
        SEXP s_beta_h = pg.protect(Rf_allocMatrix(REALSXP, p, 1));
        SEXP s_v_h = pg.protect(Rf_allocMatrix(REALSXP, Q, 1));
        SEXP s_alpha_h = pg.protect(Rf_allocVector(REALSXP, nrand));
        SEXP s_dft = pg.protect(Rf_allocMatrix(REALSXP, k_tot, 1));
        SEXP s_Hinv = compact_ret ? R_NilValue : pg.protect(Rf_allocMatrix(REALSXP, k_tot, k_tot));
        SEXP s_clam0 = pg.protect(Rf_allocMatrix(REALSXP, n, 1));
        SEXP s_se_beta_h = pg.protect(Rf_allocMatrix(REALSXP, p, 1));
        SEXP s_u_h = pg.protect(Rf_allocMatrix(REALSXP, Q, 1));
        SEXP s_Hinv_u = compact_ret ? R_NilValue : pg.protect(Rf_allocMatrix(REALSXP, k_tot, k_tot));

        if (p > 0) std::copy_n(beta_in_ptr, p, ws.beta_curr.data());
        if (Q > 0) std::copy_n(v_in_ptr, Q, ws.v_curr.data());
        std::copy_n(alpha_in_ptr, nrand, ws.alpha_curr.data());

        double err = 1.0;
        double print_err = 1.0;
        int print_i = 1;
        int hess_pd_curr = 1;

        for (int ii = 1; ii <= max_iter; ++ii) {
            if (ii > 1 && err < convergence) break;
            fhl::check_interrupt();
            if (p > 0) std::copy_n(ws.beta_curr.data(), p, REAL(s_beta_h0));
            if (Q > 0) std::copy_n(ws.v_curr.data(), Q, REAL(s_v_h0));

            const bool need_hinv_now = (!compact_ret && (!is_tier_l || !(mord == 0 && dord == 0 && varfixed)));
            const int ok = gamma_pg_core(
                ws, n, p, nrand, q, qcum, Q,
                x_ptr, del_ptr, di_ptr,
                REAL(s_beta_h0), REAL(s_v_h0), ws.alpha_curr.data(),
                mord, dord, varfixed, varnonneg, exact_deriv,
                is_tier_l, need_hinv_now,
                REAL(s_alpha_h0_out), REAL(s_beta_h), REAL(s_v_h), REAL(s_alpha_h),
                REAL(s_dft), compact_ret ? nullptr : REAL(s_Hinv), REAL(s_clam0),
                REAL(s_se_beta_h), ws.U_diag.data(), REAL(s_u_h),
                ws.k2_curr.data(), ws.k22_curr.data(), ws.cap_curr.data(), &hess_pd_curr
            );
            if (ok == -2) {
                fhl::throw_error("Gamma dord = 2 Stirling correction requires 1 + alpha * (Z^T delta) > 0 (got base_r <= 0; non-binary Z is unsupported)");
            }
            if (ok < 0) {
                fhl::throw_error("Out of memory in fhl_fit_cox_gamma at iteration %d", ii);
            }
            if (!ok) {
                fhl::throw_error("Singular matrix in fhl_fit_cox_gamma at iteration %d", ii);
            }

            double step_bv = 0.0;
            for (int r = 0; r < Q; ++r) step_bv += std::abs(REAL(s_v_h)[r] - REAL(s_v_h0)[r]);
            for (int j = 0; j < p; ++j) step_bv += std::abs(REAL(s_beta_h)[j] - REAL(s_beta_h0)[j]);

            double step_err = step_bv;
            if (!varfixed) {
                bool all_kkt_ok = true;
                double kkt_viol = 0.0;
                for (int i = 0; i < nrand; ++i) {
                    const double a0 = REAL(s_alpha_h0_out)[i];
                    const double a1 = REAL(s_alpha_h)[i];
                    const double k2i = ws.k2_curr[static_cast<std::size_t>(i)];
                    const double k22i = ws.k22_curr[static_cast<std::size_t>(i)];
                    const bool boundary_opt = (!varnonneg && a0 <= 1.0000001e-06 && std::isfinite(k2i) && k2i <= convergence && step_bv < convergence);
                    if (boundary_opt) continue;
                    step_err += std::abs(a0 - a1);
                    const bool interior_ok = (!ws.cap_curr[static_cast<std::size_t>(i)] && hess_pd_curr && std::isfinite(k22i) && k22i > 0.0 &&
                                              std::isfinite(k2i) && std::abs(k2i) <= std::max(1e-4, convergence * std::max(1.0, 10.0 * k22i)));
                    if (!interior_ok) {
                        all_kkt_ok = false;
                        const double v_i = std::isfinite(k2i) ? std::abs(k2i) : 1.0;
                        if (v_i > kkt_viol) kkt_viol = v_i;
                    }
                }
                if (!all_kkt_ok && step_err < convergence) step_err = std::max(convergence, kkt_viol);
            }

            if (p > 0) std::copy_n(REAL(s_beta_h), p, ws.beta_curr.data());
            if (Q > 0) std::copy_n(REAL(s_v_h), Q, ws.v_curr.data());
            std::copy_n(REAL(s_alpha_h), nrand, ws.alpha_curr.data());

            if (!R_FINITE(step_err)) {
                err = NA_REAL;
                print_err = NA_REAL;
                print_i = ii;
                break;
            }
            err = step_err;
            print_err = err;
            print_i = ii;
        }

        if (!compact_ret && is_tier_l && mord == 0 && dord == 0 && varfixed) {
            fhl::build_x_blocks(ws.xz.view(), ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws);
            Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
            fhl::gram0(ws.xz.view(), false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
            bool use_sc = false;
            for (int r = 0; r < Q; ++r) {
                if (ws.d_diag1[static_cast<std::size_t>(r)] <= 0.0 || ws.d_diag1[static_cast<std::size_t>(r)] <= 1e-3) {
                    use_sc = true;
                    break;
                }
            }
            int Q_act_f = Q;
            if (!gamma_1buf_phase1(ws, p, Q, use_sc, ws.d_diag1.data(), ws.U_diag.data(), ws.H0_bb.data(), ws.H0_bz.data(), nullptr, nullptr, &Q_act_f, nullptr, nullptr, nullptr, nullptr)) {
                fhl::throw_error("Singular matrix in fhl_fit_cox_gamma full_matrix Hinv");
            }
            gamma_scatter_winv(ws, Q, Q_act_f, use_sc);
            if (!gamma_1buf_phase2_to_hzz(ws, p, Q)) {
                fhl::throw_error("Singular matrix in fhl_fit_cox_gamma full_matrix Hinv");
            }
            Eigen::Map<Eigen::MatrixXd> Hinv_map(REAL(s_Hinv), k_tot, k_tot);
            if (p > 0) {
                Hinv_map.topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                Hinv_map.topRightCorner(p, Q) = Pbz_m;
                Hinv_map.bottomLeftCorner(Q, p) = Pbz_m.transpose();
            }
            Hinv_map.bottomRightCorner(Q, Q) = buf;
        }

        if (!compact_ret) {
            for (int i = 0; i < nrand; ++i) {
                const double a1_c = REAL(s_alpha_h)[i];
                const double a0_c = REAL(s_alpha_h0_out)[i];
                const bool bnd = (!varfixed && !varnonneg && a0_c <= 1.0000001e-06 && a1_c <= 1.0000001e-06);
                ws.alpha_fin[static_cast<std::size_t>(i)] = bnd ? a0_c : a1_c;
            }
            const int ok_fin = gamma_finalize_u_core(
                ws, n, p, nrand, qcum, Q,
                REAL(s_v_h), ws.alpha_fin.data(), is_tier_l, REAL(s_Hinv_u)
            );
            if (ok_fin < 0) {
                fhl::throw_error("Out of memory in fhl_fit_cox_gamma finalize_u");
            }
            if (!ok_fin) {
                fhl::throw_error("Singular matrix in fhl_fit_cox_gamma finalize_u");
            }
        }

        SEXP res2 = pg.protect(Rf_allocVector(VECSXP, 24));
        SET_VECTOR_ELT(res2, 0, s_x);
        SET_VECTOR_ELT(res2, 1, s_z_list);
        SET_VECTOR_ELT(res2, 2, s_y);
        SET_VECTOR_ELT(res2, 3, s_del);
        SET_VECTOR_ELT(res2, 4, s_Mi);
        SET_VECTOR_ELT(res2, 5, s_idx2);
        SET_VECTOR_ELT(res2, 6, s_t2);
        SET_VECTOR_ELT(res2, 7, s_di);
        SET_VECTOR_ELT(res2, 8, s_beta_h0);
        SET_VECTOR_ELT(res2, 9, s_v_h0);
        SET_VECTOR_ELT(res2, 10, s_beta_h);
        SET_VECTOR_ELT(res2, 11, s_v_h);
        SET_VECTOR_ELT(res2, 12, s_alpha_h0_out);
        SET_VECTOR_ELT(res2, 13, s_alpha_h);
        SET_VECTOR_ELT(res2, 14, s_dft);
        SET_VECTOR_ELT(res2, 15, s_Hinv);
        SET_VECTOR_ELT(res2, 16, s_clam0);
        SET_VECTOR_ELT(res2, 17, R_NilValue);
        SET_VECTOR_ELT(res2, 18, R_NilValue);
        SET_VECTOR_ELT(res2, 19, s_se_beta_h);
        SET_VECTOR_ELT(res2, 20, R_NilValue);
        SET_VECTOR_ELT(res2, 21, R_NilValue);
        SET_VECTOR_ELT(res2, 22, s_u_h);
        SET_VECTOR_ELT(res2, 23, s_Hinv_u);

        double scalars[6]{};
        const int ok_se = gamma_se_core(
            ws, n, p, nrand, q, qcum, Q,
            x_ptr, del_ptr, di_ptr,
            REAL(s_beta_h), REAL(s_v_h), REAL(s_alpha_h0_out), REAL(s_alpha_h),
            dord, varfixed, varnonneg, is_tier_l,
            ws.se_lam_num.data(), scalars
        );
        if (ok_se == -2) {
            fhl::throw_error("Gamma dord = 2 Stirling correction requires 1 + alpha * (Z^T delta) > 0 (got base_r <= 0; non-binary Z is unsupported)");
        }
        if (ok_se < 0) {
            fhl::throw_error("Out of memory in fhl_fit_cox_gamma post-fit SE");
        }
        if (!ok_se) {
            fhl::throw_error("Singular matrix in fhl_fit_cox_gamma post-fit SE");
        }

        SEXP s_se_lam = pg.protect(Rf_allocMatrix(REALSXP, nrand, 1));
        if (varfixed) {
            for (int i = 0; i < nrand; ++i) REAL(s_se_lam)[i] = NA_REAL;
        } else {
            std::copy_n(ws.se_lam_num.data(), nrand, REAL(s_se_lam));
        }

        SEXP res3 = pg.protect(Rf_allocVector(VECSXP, 7));
        SET_VECTOR_ELT(res3, 0, s_se_lam);
        for (int j = 0; j < 5; ++j) {
            SEXP s_val = PROTECT(Rf_allocMatrix(REALSXP, 1, 1));
            REAL(s_val)[0] = scalars[j];
            SET_VECTOR_ELT(res3, j + 1, s_val);
            UNPROTECT(1);
        }
        SET_VECTOR_ELT(res3, 6, Rf_ScalarReal(scalars[5]));

        SEXP out = pg.protect(Rf_allocVector(VECSXP, 4));
        SET_VECTOR_ELT(out, 0, res2);
        SET_VECTOR_ELT(out, 1, res3);
        SET_VECTOR_ELT(out, 2, Rf_ScalarInteger(print_i));
        SET_VECTOR_ELT(out, 3, Rf_ScalarReal(print_err));

        pg.release();
        return out;
    });
}
