// Cox Log-Normal Frailty Model Engine (C++17 + Eigen + OpenMP, pure .Call ABI)

#include "fhl_linalg_cpp.h"
#include "fhl_native_api_cpp.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

inline const double *cox_real_ptr(SEXP s, std::vector<double> &scratch) {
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

struct NormalWorkspace {
    fhl::XZDesign xz;
    fhl::RiskSetView risk;
    fhl::RiskWorkspace risk_ws;
    fhl::GramWorkspace gram_ws;
    fhl::SchurSolver solver;

    std::vector<double> del_buf, di_buf, beta_init_buf, v_init_buf, alpha_init_buf;
    std::vector<int> act_comp, act_q_flag, act_idx;
    std::vector<double> beta_curr, v_curr, alpha_curr;
    std::vector<double> iD_diag, d_diag, v_h0_eff, R_diag, sd;
    std::vector<double> xb, zv, eta, expeta, tM_exp, cla0, as_vec, clam0, res_v;
    std::vector<double> dft, step;

    // mord == 1 buffers
    std::vector<double> dv_db, xz_k, dmu0_k, tM_dmu0, dcla0b_k, dc_k, da_k;
    std::vector<double> ad1_vec;
    std::vector<const double *> dw_ptrs, db_ptrs, da_ptrs;

    // dord >= 1 buffers
    std::vector<double> c_vh1, dv1, z_dv1, dexpeta1, tM_dexp1, dcla01, dBi1, dAs1;
    std::vector<double> muu, zmuu;

    // Dense Q <= 2000 buffers
    std::vector<double> H0, H, Hinv, H22, dinv, T_zz, W_inv_cache;
    std::vector<double> G_dmat1, Hd1, Hd11;

    // Tier-L (Q > 2000) and se_core panel buffers
    std::vector<double> H0_bb, H0_bz, S_bb, S_inv, Wb, P_bz, B_sc, Wb_sc;
    std::vector<double> u_z, rhs_sc, c_sc, dv_sc, W_inv_diag, K_bp;
    std::vector<double> mu_vec, mu_z, precond_diag, p_inv_tmp, p_mv_tmp;
    std::vector<double> W_pan, Y1_pan, A1_pan, Y2_pan, Y11_pan, E_pan, tmp_pan;
    std::vector<double> chol_inv_buf;

    // se_core buffers
    std::vector<double> a_se, d_diag_se, iA_diag, Hessian, iAp;
    std::vector<double> H0_zz_dv1, G1_zz_dv1, rhs11, dv11, z_dv11;
    std::vector<double> ddW11, w_zdv11, dw1_zdv1, tM_w_zdv11, tM_dw1_zdv1, ddcla011, ddB11, ddAs11;
    std::vector<double> R_block, P_i, P_i_G1, se_lam_num;

    bool have_h0_cache = false;

    void init_sizes(int n, int p, int Q, int m, int nrand, bool is_tier_l, int mord, int dord, bool varfixed) {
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
        beta_curr.resize(sp);
        v_curr.resize(sq);
        alpha_curr.resize(sr);
        iD_diag.resize(sq);
        d_diag.resize(sq);
        v_h0_eff.resize(sq);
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
        dft.resize(sk);
        step.resize(sk);

        if (mord == 1 && p > 0) {
            dv_db.resize(sq * sp);
            xz_k.resize(sn);
            dmu0_k.resize(sp * sn);
            tM_dmu0.resize(sm);
            dcla0b_k.resize(sm);
            dc_k.resize(sp * sn);
            da_k.resize(sp * sm);
            ad1_vec.resize(sp);
            dw_ptrs.resize(sp);
            db_ptrs.resize(sp);
            da_ptrs.resize(sp);
        }
        if (dord >= 1 || !varfixed) {
            c_vh1.resize(sq);
            dv1.resize(sq);
            z_dv1.resize(sn);
            dexpeta1.resize(sn);
            tM_dexp1.resize(sm);
            dcla01.resize(sm);
            dBi1.resize(sn);
            dAs1.resize(sm);
        }
        if (dord == 2) {
            muu.resize(sn);
            zmuu.resize(sq);
        }

        if (!is_tier_l && Q <= 500) {
            const std::size_t kk = sk * sk;
            const std::size_t qq = sq * sq;
            H0.resize(kk);
            H.resize(kk);
            Hinv.resize(kk);
            H22.resize(qq);
            if (mord == 1 && p > 0) {
                dinv.resize(qq);
                T_zz.resize(qq);
            }
            W_inv_cache.resize(qq);
        }
        if (is_tier_l || Q > 500) {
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
            p_inv_tmp.resize(sq);
            p_mv_tmp.resize(sq);
            E_pan.resize(sk * sp);
            Y1_pan.resize(sk * sp);
        }

        a_se.resize(sr);
        d_diag_se.resize(sq);
        iA_diag.resize(sq);
        se_lam_num.resize(sr);
        if (!varfixed) {
            Hessian.resize(sr * sr);
            iAp.resize(sr * sr);
            H0_zz_dv1.resize(sq);
            G1_zz_dv1.resize(sq);
            rhs11.resize(sq);
            dv11.resize(sq);
            z_dv11.resize(sn);
            ddW11.resize(sn);
            w_zdv11.resize(sn);
            dw1_zdv1.resize(sn);
            tM_w_zdv11.resize(sm);
            tM_dw1_zdv1.resize(sm);
            ddcla011.resize(sm);
            ddB11.resize(sn);
            ddAs11.resize(sm);
        }
        risk_ws.ensure(m, n);
    }
};

// Phase 1 of 1-buffer in-place Schur factorization:
// Input: H0_zz stored in solver.schur_buffer(Q).
// Output:
//   - If !use_scaled: schur_buf holds H_{zz}^{-1}; logdet_zz = log|H_{zz}|; logdet_S = log|S|.
//   - If use_scaled:  schur_buf holds W^{-1} (top-left Q_act x Q_act); W_inv_diag holds diag(W^{-1});
//                     R_diag holds 1 - W_inv_diag - Adj_diag; logdet_W = log|W|; logdet_S = log|S|.
//   - Also fills Wb (Q x p), u_z (Q), S_inv (p x p), P_bz = -S_inv * Wb^T (p x Q), step_b, step_z.
bool schur_1buf_phase1(
    NormalWorkspace &ws,
    int p, int Q,
    bool use_scaled,
    const double *d_diag,
    const double *iD_diag,
    const double *H0_bb,
    const double *H0_bz,
    const double *rhs_b,
    const double *rhs_z,
    int *Q_act_out,
    double *logdet_1_out, // logdet_zz (unscaled) or logdet_W (scaled)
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
            Eigen::Map<const Eigen::VectorXd> rb(rhs_b, p);
            Eigen::Map<Eigen::VectorXd> sb(step_b_out, p);
            sb.noalias() = Si_map * rb;
        }
        return true;
    }

    if (!use_scaled) {
        if (Q_act_out) *Q_act_out = Q;
        for (int r = 0; r < Q; ++r) {
            buf(r, r) += iD_diag[r];
            if (!std::isfinite(buf(r, r)) || buf(r, r) <= 0.0) return false;
        }
        if (!fhl::SchurSolver::chol_inplace(buf)) return false;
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
            fhl::SchurSolver::llt_solve_from_lower(buf, Wb_map);
        }
        if (rhs_z) {
            Eigen::Map<Eigen::VectorXd> uz_map(ws.u_z.data(), Q);
            uz_map = Eigen::Map<const Eigen::VectorXd>(rhs_z, Q);
            fhl::SchurSolver::llt_solve_from_lower(buf, uz_map);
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
                    Eigen::Map<const Eigen::VectorXd> uz_map(ws.u_z.data(), Q);
                    rs.noalias() -= Hbz_map * uz_map;
                }
                Eigen::VectorXd sb = Si_map * rs;
                if (step_b_out) std::copy_n(sb.data(), p, step_b_out);
                if (step_z_out) {
                    Eigen::Map<Eigen::VectorXd> sz(step_z_out, Q);
                    if (rhs_z) {
                        sz.noalias() = Eigen::Map<const Eigen::VectorXd>(ws.u_z.data(), Q) - Wb_map * sb;
                    } else {
                        sz.noalias() = -(Wb_map * sb);
                    }
                }
            }
        } else {
            if (logdet_S_out) *logdet_S_out = 0.0;
            if (rhs_z && step_z_out) std::copy_n(ws.u_z.data(), Q, step_z_out);
        }

        return fhl::SchurSolver::invert_lower_chol_inplace(buf, Q, ws.chol_inv_buf);
    }

    // Scaled path: W = I + D^{1/2} H0_zz D^{1/2} on active coordinates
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

    // Pack W in-place into top-left Q_act x Q_act (safe since act_idx[a] >= a, act_idx[b] >= b)
    for (int b = 0; b < Q_act; ++b) {
        const int cb = ws.act_idx[static_cast<std::size_t>(b)];
        const double sdb = ws.sd[static_cast<std::size_t>(b)];
        for (int a = 0; a < Q_act; ++a) {
            const int ca = ws.act_idx[static_cast<std::size_t>(a)];
            const double val = ws.sd[static_cast<std::size_t>(a)] * buf(ca, cb) * sdb;
            buf(a, b) = ((a == b) ? 1.0 : 0.0) + val;
        }
    }

    auto W_block = buf.topLeftCorner(Q_act, Q_act);
    if (!fhl::SchurSolver::chol_inplace(W_block)) return false;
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
        fhl::SchurSolver::llt_solve_from_lower(W_block, Wbsc_map);
    }
    if (rhs_z) {
        for (int a = 0; a < Q_act; ++a) {
            ws.rhs_sc[static_cast<std::size_t>(a)] =
                ws.sd[static_cast<std::size_t>(a)] * rhs_z[ws.act_idx[static_cast<std::size_t>(a)]];
        }
        Eigen::Map<Eigen::VectorXd> uz_sc(ws.u_z.data(), Q_act);
        uz_sc = Eigen::Map<const Eigen::VectorXd>(ws.rhs_sc.data(), Q_act);
        fhl::SchurSolver::llt_solve_from_lower(W_block, uz_sc);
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
            if (rhs_z) {
                Eigen::Map<const Eigen::VectorXd> uz_sc(ws.u_z.data(), Q_act);
                rs.noalias() -= Bsc_map.transpose() * uz_sc;
            }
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

    // Invert L_W in-place in top-left Q_act x Q_act
    if (Q_act < Q) {
        Eigen::MatrixXd W_tmp = buf.topLeftCorner(Q_act, Q_act);
        if (!fhl::SchurSolver::invert_lower_chol_inplace(W_tmp, Q_act, ws.chol_inv_buf)) return false;
        buf.topLeftCorner(Q_act, Q_act) = W_tmp;
    } else {
        if (!fhl::SchurSolver::invert_lower_chol_inplace(buf, Q, ws.chol_inv_buf)) return false;
    }

    // Compute R_diag[act[a]] = 1 - W_inv(a,a) - Adj(a,a)
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> Si_map(ws.S_inv.data(), p, p);
        Eigen::Map<const Eigen::MatrixXd> Wbsc_map(ws.Wb_sc.data(), Q_act, p);
        Eigen::Map<Eigen::MatrixXd> Kbp_map(ws.K_bp.data(), p, Q_act);
        Kbp_map.noalias() = Si_map * Wbsc_map.transpose();
        for (int a = 0; a < Q_act; ++a) {
            double adj_aa = 0.0;
            for (int j = 0; j < p; ++j) adj_aa += Wbsc_map(a, j) * Kbp_map(j, a);
            ws.W_inv_diag[static_cast<std::size_t>(a)] = buf(a, a);
            ws.R_diag[ws.act_idx[static_cast<std::size_t>(a)]] = (1.0 - buf(a, a)) - adj_aa;
        }
    } else {
        for (int a = 0; a < Q_act; ++a) {
            ws.W_inv_diag[static_cast<std::size_t>(a)] = buf(a, a);
            ws.R_diag[ws.act_idx[static_cast<std::size_t>(a)]] = 1.0 - buf(a, a);
        }
    }
    return true;
}

// Scatter W^{-1} (Q_act x Q_act in top-left of schur_buf) in-place to H_{zz}^{-1} (Q x Q).
inline void scatter_winv_to_hzz_inv(NormalWorkspace &ws, int Q, int Q_act, bool use_scaled) {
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

// Phase 2: rank-p update schur_buf (currently holding H_{zz}^{-1}) <- H^{ZZ} = H_{zz}^{-1} + Wb * S_inv * Wb^T.
inline bool schur_1buf_phase2_to_hzz(NormalWorkspace &ws, int p, int Q) {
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

inline void build_h0_blocks(
    NormalWorkspace &ws,
    int p, int Q,
    bool need_zz
) {
    (void)p;
    fhl::build_x_blocks(
        ws.xz.view(), ws.risk,
        ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
        ws.H0_bb.data(), ws.H0_bz.data(), ws.gram_ws
    );
    if (need_zz && Q > 0) {
        Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
        fhl::gram0(
            ws.xz.view(), false, ws.risk,
            ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
            buf.data(), ws.gram_ws
        );
    }
}

int lognormal_pn_core(
    NormalWorkspace &ws,
    int n, int p, int nrand, const int *q, const int *qcum, int Q,
    const double *x, const double *del, const double *di,
    const double *beta_h0, const double *v_h0, const double *alpha_h0_in,
    int mord, int dord, int varfixed, int varnonneg,
    bool is_tier_l, bool need_full_hinv_out,
    double *alpha_h0_out, double *beta_h, double *v_h, double *alpha_h,
    double *dft, double *Hinv_out, double *clam0_out, double *se_beta_h,
    double *iD_diag_out
) {
    const int m = ws.risk.m;
    const int k_tot = p + Q;
    const fhl::XZDesignView xzv = ws.xz.view();
    const int nth = (Q >= 128) ? fhl::fhl_omp_threads() : 1;

    double min_act_a = R_PosInf;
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
                ws.d_diag[static_cast<std::size_t>(r)] = 0.0;
                ws.v_h0_eff[static_cast<std::size_t>(r)] = 0.0;
            }
        } else {
            ws.act_comp[static_cast<std::size_t>(i)] = 1;
            if (!varfixed && a0 < 1e-6) a0 = 1e-6;
            else if (a0 < 1e-30) a0 = 1e-30;
            if (a0 < min_act_a) min_act_a = a0;
            alpha_h0_out[i] = a0;
            alpha_h[i] = a0;
            const double ia0 = 1.0 / a0;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ws.act_q_flag[static_cast<std::size_t>(r)] = 1;
                ws.iD_diag[static_cast<std::size_t>(r)] = ia0;
                ws.d_diag[static_cast<std::size_t>(r)] = a0;
                ws.v_h0_eff[static_cast<std::size_t>(r)] = v_h0[r];
            }
        }
    }
    std::copy_n(ws.iD_diag.data(), Q, iD_diag_out);
    const bool use_scaled = (any_inact != 0 || min_act_a <= 1e-3);

    const bool use_panel_pn = (is_tier_l || Q > 500);
    const bool fast_pcg_only = (is_tier_l && mord == 0 && dord == 0 && varfixed && !need_full_hinv_out);

    // 2. Cacheable forward/backward pass + H0 when (beta, v) changed
    if (!ws.have_h0_cache) {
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
        if (p > 0) {
            for (int i = 0; i < n; ++i) ws.res_v[static_cast<std::size_t>(i)] = del[i] - ws.expeta[static_cast<std::size_t>(i)] * ws.clam0[static_cast<std::size_t>(i)];
        } else {
            for (int i = 0; i < n; ++i) ws.res_v[static_cast<std::size_t>(i)] = del[i] - ws.expeta[static_cast<std::size_t>(i)] * ws.clam0[static_cast<std::size_t>(i)];
        }
        if (!use_panel_pn) {
            fhl::gram0(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0.data(), ws.gram_ws);
        } else {
            build_h0_blocks(ws, p, Q, !fast_pcg_only);
        }
        ws.have_h0_cache = true;
    } else if (use_panel_pn && !fast_pcg_only && Q > 0) {
        // H0_bb/H0_bz were cached; ensure schur_buffer(Q) has H0_zz
        Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
        fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
    }
    std::copy_n(ws.clam0.data(), n, clam0_out);

    // 3. Score dft
    if (p > 0) {
        Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
        Eigen::Map<const Eigen::VectorXd> rv_map(ws.res_v.data(), n);
        Eigen::Map<Eigen::VectorXd>(dft, p).noalias() = X_map.transpose() * rv_map;
    }
    fhl::z_tmv(xzv, ws.res_v.data(), dft + p);
    for (int r = 0; r < Q; ++r) {
        dft[p + r] = ws.act_q_flag[static_cast<std::size_t>(r)]
            ? (dft[p + r] - ws.iD_diag[static_cast<std::size_t>(r)] * ws.v_h0_eff[static_cast<std::size_t>(r)])
            : 0.0;
    }

    if (!use_panel_pn) {
        // Dense Q <= 2000 path
        const std::size_t kk_len = static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot);
        const std::size_t qq_len = static_cast<std::size_t>(Q) * static_cast<std::size_t>(Q);

        double *W_inv_ptr = nullptr;
        int Q_act = Q;
        if (mord == 1 && p > 0) {
            bool dinv_ok = true;
            if (use_scaled) {
                Q_act = 0;
                for (int r = 0; r < Q; ++r) {
                    if (ws.d_diag[static_cast<std::size_t>(r)] > 0.0) ++Q_act;
                }
                for (int c = 0; c < Q; ++c) {
                    std::copy_n(ws.H0.data() + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot) + p,
                                Q, ws.T_zz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q));
                }
                dinv_ok = ws.solver.scaled_eval_winv(
                    0, Q, ws.T_zz.data(), ws.d_diag.data(), nullptr, M_PI,
                    ws.dinv.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, (Q_act > 0) ? ws.W_inv_cache.data() : nullptr
                );
                if (dinv_ok && Q_act > 0) W_inv_ptr = ws.W_inv_cache.data();
            } else {
                for (int c = 0; c < Q; ++c) {
                    std::copy_n(ws.H0.data() + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot) + p,
                                Q, ws.T_zz.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q));
                    ws.T_zz[static_cast<std::size_t>(c) + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q)] +=
                        ws.iD_diag[static_cast<std::size_t>(c)];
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
            for (int k = 0; k < p; ++k) dft[k] -= 0.5 * ws.ad1_vec[static_cast<std::size_t>(k)];
        }

        std::copy_n(ws.H0.data(), kk_len, ws.H.data());
        for (int r = 0; r < Q; ++r) {
            ws.H[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] +=
                ws.iD_diag[static_cast<std::size_t>(r)];
        }

        bool inv_ok = true;
        if (use_scaled) {
            inv_ok = ws.solver.scaled_eval_winv(
                p, Q, ws.H0.data(), ws.d_diag.data(), dft, M_PI,
                ws.Hinv.data(), ws.H22.data(), ws.step.data(), nullptr, nullptr, ws.R_diag.data(),
                W_inv_ptr, nullptr
            );
        } else {
            inv_ok = (p > 0)
                ? ws.solver.lognormal_inverse(ws.H.data(), p, Q, (mord == 1) ? ws.dinv.data() : nullptr, ws.Hinv.data(), ws.H22.data())
                : ws.solver.solve_inv(ws.H.data(), ws.Hinv.data(), k_tot);
            if (inv_ok && p == 0) std::copy_n(ws.Hinv.data(), qq_len, ws.H22.data());
            if (inv_ok) {
                Eigen::Map<const Eigen::MatrixXd> Hi_map(ws.Hinv.data(), k_tot, k_tot);
                Eigen::Map<const Eigen::VectorXd> dft_map(dft, k_tot);
                Eigen::Map<Eigen::VectorXd>(ws.step.data(), k_tot).noalias() = Hi_map * dft_map;
            }
        }
        if (!inv_ok) return 0;

        for (int j = 0; j < p; ++j) {
            beta_h[j] = beta_h0[j] + ws.step[static_cast<std::size_t>(j)];
            se_beta_h[j] = std::sqrt(std::max(0.0, ws.Hinv[static_cast<std::size_t>(j) + static_cast<std::size_t>(j) * static_cast<std::size_t>(k_tot)]));
        }
        for (int r = 0; r < Q; ++r) {
            v_h[r] = ws.act_q_flag[static_cast<std::size_t>(r)]
                ? (ws.v_h0_eff[static_cast<std::size_t>(r)] + ws.step[static_cast<std::size_t>(p + r)])
                : 0.0;
        }
        if (Hinv_out) std::copy_n(ws.Hinv.data(), kk_len, Hinv_out);

        const double nonneg_adj = varnonneg ? 2.0 : 0.0;
        if (dord == 0) {
            for (int i = 0; i < nrand; ++i) {
                if (!ws.act_comp[static_cast<std::size_t>(i)]) { alpha_h[i] = 0.0; continue; }
                double q_minus_gamma = 0.0;
                if (use_scaled) {
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) q_minus_gamma += ws.R_diag[static_cast<std::size_t>(r)];
                } else {
                    fhl::DoubleDouble tr_hinv{};
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                        tr_hinv.add(ws.Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)]);
                    }
                    q_minus_gamma = static_cast<double>(q[i]) - (tr_hinv.to_double() / alpha_h[i]);
                }
                if (!varfixed) {
                    fhl::DoubleDouble ss_v{};
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) ss_v.add(v_h[r] * v_h[r]);
                    const double ssv = ss_v.to_double();
                    const double denom = q_minus_gamma - nonneg_adj;
                    const double a_old = alpha_h[i];
                    if (!std::isfinite(ssv) || !std::isfinite(denom)) return 0;
                    if (denom <= 0.0) {
                        alpha_h[i] = (ssv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
                    } else {
                        const double a_raw = ssv / denom;
                        const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                        alpha_h[i] = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
                    }
                }
            }
        } else {
            for (int i = 0; i < nrand; ++i) {
                if (!ws.act_comp[static_cast<std::size_t>(i)]) { alpha_h[i] = 0.0; continue; }
                std::fill_n(ws.c_vh1.data(), Q, 0.0);
                for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                    const double ia_r = ws.iD_diag[static_cast<std::size_t>(r)];
                    ws.c_vh1[static_cast<std::size_t>(r)] = (ia_r * ia_r) * v_h[r];
                }
                Eigen::Map<const Eigen::MatrixXd> H22_map(ws.H22.data(), Q, Q);
                Eigen::Map<const Eigen::VectorXd> c_map(ws.c_vh1.data(), Q);
                Eigen::Map<Eigen::VectorXd>(ws.dv1.data(), Q).noalias() = H22_map * c_map;

                fhl::z_mv(xzv, ws.dv1.data(), ws.z_dv1.data());
                for (int j = 0; j < n; ++j) ws.dexpeta1[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.z_dv1[static_cast<std::size_t>(j)];
                fhl::risk_backward(ws.risk, ws.dexpeta1.data(), ws.tM_dexp1.data(), ws.risk_ws);
                for (int r = 0; r < m; ++r) {
                    const double dc1 = -(di[r] / (ws.tM_exp[static_cast<std::size_t>(r)] * ws.tM_exp[static_cast<std::size_t>(r)])) * ws.tM_dexp1[static_cast<std::size_t>(r)];
                    ws.dcla01[static_cast<std::size_t>(r)] = dc1;
                    ws.dAs1[static_cast<std::size_t>(r)] = (2.0 * (ws.cla0[static_cast<std::size_t>(r)] * dc1)) / di[r];
                }
                fhl::risk_forward(ws.risk, ws.dcla01.data(), ws.dBi1.data(), ws.risk_ws);
                const double *dw_p = ws.dexpeta1.data(), *db_p = ws.dBi1.data(), *da_p = ws.dAs1.data();
                double tr_g1 = 0.0;
                fhl::gram1_trace_batch(
                    xzv, true, ws.risk, ws.Hinv.data(),
                    ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                    1, &dw_p, &db_p, &da_p, &tr_g1, ws.gram_ws
                );
                double q_minus_gamma1 = 0.0;
                if (use_scaled) {
                    fhl::DoubleDouble sum_r{};
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) sum_r.add(ws.R_diag[static_cast<std::size_t>(r)]);
                    q_minus_gamma1 = sum_r.to_double() + alpha_h[i] * tr_g1;
                } else {
                    fhl::DoubleDouble diag_sub{};
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                        const double ia_r = ws.iD_diag[static_cast<std::size_t>(r)];
                        diag_sub.add((ia_r * ia_r) * ws.Hinv[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)]);
                    }
                    const double gamma1 = -alpha_h[i] * (tr_g1 - diag_sub.to_double());
                    q_minus_gamma1 = static_cast<double>(q[i]) - gamma1;
                }

                double gamma21 = 0.0;
                if (dord == 2) {
                    if (p > 0) {
                        Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
                        Eigen::Map<const Eigen::VectorXd> bh_map(beta_h, p);
                        Eigen::Map<Eigen::VectorXd>(ws.xb.data(), n).noalias() = X_map * bh_map;
                    } else {
                        std::fill_n(ws.xb.data(), n, 0.0);
                    }
                    fhl::z_mv(xzv, v_h, ws.zv.data());
                    for (int j = 0; j < n; ++j) {
                        ws.muu[static_cast<std::size_t>(j)] = std::exp(ws.xb[static_cast<std::size_t>(j)] + ws.zv[static_cast<std::size_t>(j)]) * ws.clam0[static_cast<std::size_t>(j)];
                    }
                    fhl::z_tmv(xzv, ws.muu.data(), ws.zmuu.data());
                    const double a_i = alpha_h[i], a2_i = a_i * a_i, a3_i = a2_i * a_i;
                    fhl::DoubleDouble sum_term1{};
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                        const double zm_u = ws.zmuu[static_cast<std::size_t>(r)];
                        const double dv1_r = ws.dv1[static_cast<std::size_t>(r)];
                        const double a_tilde = a_i * zm_u + 1.0;
                        const double b_tilde = a2_i * zm_u * dv1_r - 1.0;
                        const double at3 = a_tilde * a_tilde * a_tilde;
                        const double at4 = at3 * a_tilde;
                        const double term11 = ((a2_i * a_tilde * zm_u * dv1_r) - (2.0 * a_i * zm_u * b_tilde)) / at3;
                        const double term21 = ((2.0 * a3_i * a_tilde * (zm_u * zm_u) * dv1_r) - (3.0 * a2_i * (zm_u * zm_u) * b_tilde)) / at4;
                        sum_term1.add((3.0 * term11) - (5.0 * term21));
                    }
                    gamma21 = -(a_i / 12.0) * sum_term1.to_double();
                }

                if (!varfixed) {
                    fhl::DoubleDouble ss_v{};
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) ss_v.add(v_h[r] * v_h[r]);
                    const double ssv = ss_v.to_double();
                    const double denom = q_minus_gamma1 - gamma21 - nonneg_adj;
                    const double a_old = alpha_h[i];
                    if (!std::isfinite(ssv) || !std::isfinite(denom)) return 0;
                    if (denom <= 0.0) {
                        alpha_h[i] = (ssv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
                    } else {
                        const double a_raw = ssv / denom;
                        const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                        alpha_h[i] = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
                    }
                }
            }
        }
        return 1;
    }

    // Tier-L (Q > 2000) path
    if (fast_pcg_only) {
        // 0 Q^2 buffers!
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
            for (int r = 0; r < Q; ++r) {
                ws.precond_diag[static_cast<std::size_t>(r)] = 1.0 / (1.0 + ws.d_diag[static_cast<std::size_t>(r)] * ws.mu_z[static_cast<std::size_t>(r)]);
            }
            auto w_mv_prec = [&](const double *r_in, double *z_out) {
                for (int r = 0; r < Q; ++r) z_out[r] = ws.precond_diag[static_cast<std::size_t>(r)] * r_in[r];
            };
            pcg_ok = ws.solver.solve_schur_pcg_scaled(
                p, Q, ws.H0_bb.data(), ws.H0_bz.data(), ws.d_diag.data(),
                dft, dft + p, mv_fn, w_mv_prec,
                ws.step.data(), ws.step.data() + p, ws.S_inv.data(), nullptr, cfg, nth
            );
        } else {
            for (int r = 0; r < Q; ++r) {
                ws.precond_diag[static_cast<std::size_t>(r)] = 1.0 / (ws.iD_diag[static_cast<std::size_t>(r)] + ws.mu_z[static_cast<std::size_t>(r)]);
            }
            auto hzz_mv = [&](const double *v_in, double *y_out) {
                mv_fn(v_in, y_out);
                for (int r = 0; r < Q; ++r) y_out[r] += ws.iD_diag[static_cast<std::size_t>(r)] * v_in[r];
            };
            auto hzz_prec = [&](const double *r_in, double *z_out) {
                for (int r = 0; r < Q; ++r) z_out[r] = ws.precond_diag[static_cast<std::size_t>(r)] * r_in[r];
            };
            pcg_ok = ws.solver.solve_schur_pcg(
                p, Q, ws.H0_bb.data(), ws.H0_bz.data(),
                dft, dft + p, hzz_mv, hzz_prec,
                ws.step.data(), ws.step.data() + p, ws.S_inv.data(), nullptr, cfg, nth
            );
        }
        if (pcg_ok) {
            for (int j = 0; j < p; ++j) {
                beta_h[j] = beta_h0[j] + ws.step[static_cast<std::size_t>(j)];
                se_beta_h[j] = std::sqrt(std::max(0.0, ws.S_inv[static_cast<std::size_t>(j) + static_cast<std::size_t>(j) * static_cast<std::size_t>(p)]));
            }
            for (int r = 0; r < Q; ++r) {
                v_h[r] = ws.act_q_flag[static_cast<std::size_t>(r)]
                    ? (ws.v_h0_eff[static_cast<std::size_t>(r)] + ws.step[static_cast<std::size_t>(p + r)])
                    : 0.0;
            }
            return 1;
        }
        // Fallback to 1-buffer exact Schur if PCG did not converge
        Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
        fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
    }

    // 1-buffer in-place Schur path for Q > 2000
    int Q_act = Q;
    if (!schur_1buf_phase1(
            ws, p, Q, use_scaled, ws.d_diag.data(), ws.iD_diag.data(),
            ws.H0_bb.data(), ws.H0_bz.data(),
            (mord == 1) ? nullptr : dft,
            (mord == 1) ? nullptr : (dft + p),
            &Q_act, nullptr, nullptr,
            (mord == 1) ? nullptr : ws.step.data(),
            (mord == 1) ? nullptr : (ws.step.data() + p))) {
        return 0;
    }

    Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
    if (mord == 1 && p > 0) {
        if (use_scaled) scatter_winv_to_hzz_inv(ws, Q, Q_act, true);
        // Now buf holds H_{zz}^{-1} (Q x Q), and ws.Wb holds H_{zz}^{-1} * H0_{zb}
        for (int k = 0; k < p; ++k) {
            double *dmu0_col = ws.dmu0_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
            double *dc_col = ws.dc_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
            double *da_col = ws.da_k.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
            ws.dw_ptrs[static_cast<std::size_t>(k)] = dmu0_col;
            ws.db_ptrs[static_cast<std::size_t>(k)] = dc_col;
            ws.da_ptrs[static_cast<std::size_t>(k)] = da_col;

            for (int r = 0; r < Q; ++r) ws.dv_db[static_cast<std::size_t>(r)] = -ws.Wb[static_cast<std::size_t>(r) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(k)];
            fhl::z_mv(xzv, ws.dv_db.data(), ws.xz_k.data());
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
            xzv, false, ws.risk, buf.data(),
            ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
            p, ws.dw_ptrs.data(), ws.db_ptrs.data(), ws.da_ptrs.data(),
            ws.ad1_vec.data(), ws.gram_ws
        );
        for (int k = 0; k < p; ++k) dft[k] -= 0.5 * ws.ad1_vec[static_cast<std::size_t>(k)];

        // Solve step using buf = H_{zz}^{-1}, Wb, S_inv (avoiding second factorization)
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
    }

    for (int j = 0; j < p; ++j) {
        beta_h[j] = beta_h0[j] + ws.step[static_cast<std::size_t>(j)];
        se_beta_h[j] = std::sqrt(std::max(0.0, ws.S_inv[static_cast<std::size_t>(j) + static_cast<std::size_t>(j) * static_cast<std::size_t>(p)]));
    }
    for (int r = 0; r < Q; ++r) {
        v_h[r] = ws.act_q_flag[static_cast<std::size_t>(r)]
            ? (ws.v_h0_eff[static_cast<std::size_t>(r)] + ws.step[static_cast<std::size_t>(p + r)])
            : 0.0;
    }

    if (dord == 0) {
        if (need_full_hinv_out && Hinv_out) {
            if (use_scaled && !(mord == 1 && p > 0)) scatter_winv_to_hzz_inv(ws, Q, Q_act, true);
            if (!schur_1buf_phase2_to_hzz(ws, p, Q)) return 0;
            Eigen::Map<Eigen::MatrixXd> Hinv_map(Hinv_out, k_tot, k_tot);
            if (p > 0) {
                Hinv_map.topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                Eigen::Map<const Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, Q);
                Hinv_map.topRightCorner(p, Q) = Pbz_map;
                Hinv_map.bottomLeftCorner(Q, p) = Pbz_map.transpose();
            }
            Hinv_map.bottomRightCorner(Q, Q) = buf;
        }
        const double nonneg_adj = varnonneg ? 2.0 : 0.0;
        for (int i = 0; i < nrand; ++i) {
            if (!ws.act_comp[static_cast<std::size_t>(i)]) { alpha_h[i] = 0.0; continue; }
            double q_minus_gamma = 0.0;
            if (use_scaled) {
                for (int r = qcum[i]; r < qcum[i + 1]; ++r) q_minus_gamma += ws.R_diag[static_cast<std::size_t>(r)];
            } else {
                // Note: if need_full_hinv_out was false, buf currently holds H_{zz}^{-1}; if true, buf holds H^{ZZ}
                fhl::DoubleDouble tr_hinv{};
                if (need_full_hinv_out) {
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) tr_hinv.add(buf(r, r));
                } else {
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                        double adj = 0.0;
                        for (int k = 0; k < p; ++k) adj -= ws.Wb[static_cast<std::size_t>(r) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(k)] * ws.P_bz[static_cast<std::size_t>(k) + static_cast<std::size_t>(r) * static_cast<std::size_t>(p)];
                        tr_hinv.add(buf(r, r) + adj);
                    }
                }
                q_minus_gamma = static_cast<double>(q[i]) - (tr_hinv.to_double() / alpha_h[i]);
            }
            if (!varfixed) {
                fhl::DoubleDouble ss_v{};
                for (int r = qcum[i]; r < qcum[i + 1]; ++r) ss_v.add(v_h[r] * v_h[r]);
                const double ssv = ss_v.to_double();
                const double denom = q_minus_gamma - nonneg_adj;
                const double a_old = alpha_h[i];
                if (!std::isfinite(ssv) || !std::isfinite(denom)) return 0;
                if (denom <= 0.0) {
                    alpha_h[i] = (ssv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
                } else {
                    const double a_raw = ssv / denom;
                    const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                    alpha_h[i] = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
                }
            }
        }
        return 1;
    }

    // dord == 1 || dord == 2 for Q > 2000:
    // Compute dv1 for all active components BEFORE rank-p updating buf to H^{ZZ}
    const bool already_scattered = (mord == 1 && p > 0);
    if (use_scaled && !already_scattered) {
        // Compute dv1 via W^{-1} when nrand == 1 (cancellation-free for tiny d_diag) before scattering to H_{zz}^{-1}.
        if (nrand == 1 && ws.act_comp[0]) {
            std::fill_n(ws.dv1.data(), Q, 0.0);
            for (int a = 0; a < Q_act; ++a) {
                const int r = ws.act_idx[static_cast<std::size_t>(a)];
                ws.c_sc[static_cast<std::size_t>(a)] = (v_h[r] / ws.d_diag[static_cast<std::size_t>(r)]) / ws.sd[static_cast<std::size_t>(a)];
            }
            Eigen::Map<const Eigen::VectorXd> csc(ws.c_sc.data(), Q_act);
            Eigen::Map<Eigen::VectorXd> dvsc(ws.dv_sc.data(), Q_act);
            dvsc.noalias() = buf.topLeftCorner(Q_act, Q_act) * csc;
            for (int a = 0; a < Q_act; ++a) {
                ws.dv1[static_cast<std::size_t>(ws.act_idx[static_cast<std::size_t>(a)])] =
                    ws.sd[static_cast<std::size_t>(a)] * dvsc[a];
            }
        }
        scatter_winv_to_hzz_inv(ws, Q, Q_act, true);
    }

    // Compute dv1 = H_{zz}^{-1} * c_vh1 for each active component before rank-p updating buf to H^{ZZ}.
    const int n_dv_store = (nrand > 1) ? nrand : 1;
    const bool use_ws_dv1 = (n_dv_store == 1);
    std::vector<double> dv1_heap;
    if (!use_ws_dv1) dv1_heap.assign(static_cast<std::size_t>(n_dv_store) * static_cast<std::size_t>(Q), 0.0);
    double *dv1_store_ptr = use_ws_dv1 ? ws.dv1.data() : dv1_heap.data();
    for (int i = 0; i < nrand; ++i) {
        if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
        double *dst = dv1_store_ptr + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
        if (nrand == 1 && use_scaled && !already_scattered) {
            // Already stored in ws.dv1
        } else {
            std::fill_n(ws.c_vh1.data(), Q, 0.0);
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                const double ia_r = ws.iD_diag[static_cast<std::size_t>(r)];
                ws.c_vh1[static_cast<std::size_t>(r)] = (ia_r * ia_r) * v_h[r];
            }
            Eigen::Map<Eigen::VectorXd>(dst, Q).noalias() = buf * Eigen::Map<const Eigen::VectorXd>(ws.c_vh1.data(), Q);
        }
    }

    bool buf_is_hzz_inv = true;
    if (need_full_hinv_out) {
        if (!schur_1buf_phase2_to_hzz(ws, p, Q)) return 0;
        buf_is_hzz_inv = false;
        if (Hinv_out) {
            Eigen::Map<Eigen::MatrixXd> Hinv_map(Hinv_out, k_tot, k_tot);
            if (p > 0) {
                Hinv_map.topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                Eigen::Map<const Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, Q);
                Hinv_map.topRightCorner(p, Q) = Pbz_map;
                Hinv_map.bottomLeftCorner(Q, p) = Pbz_map.transpose();
            }
            Hinv_map.bottomRightCorner(Q, Q) = buf;
        }
    }

    // Precompute (xb, zv, zmuu) at post-step (beta_h, v_h) once if dord == 2
    if (dord == 2) {
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
            Eigen::Map<const Eigen::VectorXd> bh_map(beta_h, p);
            Eigen::Map<Eigen::VectorXd>(ws.xb.data(), n).noalias() = X_map * bh_map;
        } else {
            std::fill_n(ws.xb.data(), n, 0.0);
        }
        fhl::z_mv(xzv, v_h, ws.zv.data());
        for (int j = 0; j < n; ++j) {
            ws.muu[static_cast<std::size_t>(j)] =
                std::exp(ws.xb[static_cast<std::size_t>(j)] + ws.zv[static_cast<std::size_t>(j)]) * ws.clam0[static_cast<std::size_t>(j)];
        }
        fhl::z_tmv(xzv, ws.muu.data(), ws.zmuu.data());
    }

    const double nonneg_adj = varnonneg ? 2.0 : 0.0;
    for (int i = 0; i < nrand; ++i) {
        if (!ws.act_comp[static_cast<std::size_t>(i)]) { alpha_h[i] = 0.0; continue; }
        const double *dv1_i = dv1_store_ptr + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);

        fhl::z_mv(xzv, dv1_i, ws.z_dv1.data());
        for (int j = 0; j < n; ++j) ws.dexpeta1[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.z_dv1[static_cast<std::size_t>(j)];
        fhl::risk_backward(ws.risk, ws.dexpeta1.data(), ws.tM_dexp1.data(), ws.risk_ws);
        for (int r = 0; r < m; ++r) {
            const double dc1 = -(di[r] / (ws.tM_exp[static_cast<std::size_t>(r)] * ws.tM_exp[static_cast<std::size_t>(r)])) * ws.tM_dexp1[static_cast<std::size_t>(r)];
            ws.dcla01[static_cast<std::size_t>(r)] = dc1;
            ws.dAs1[static_cast<std::size_t>(r)] = (2.0 * (ws.cla0[static_cast<std::size_t>(r)] * dc1)) / di[r];
        }
        fhl::risk_forward(ws.risk, ws.dcla01.data(), ws.dBi1.data(), ws.risk_ws);
        const double *dw_p = ws.dexpeta1.data(), *db_p = ws.dBi1.data(), *da_p = ws.dAs1.data();
        double tr_g1 = 0.0;
        fhl::gram1_trace_batch(
            xzv, false, ws.risk, buf.data(),
            ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
            1, &dw_p, &db_p, &da_p, &tr_g1, ws.gram_ws
        );
        if (p > 0) {
            fhl::add_x_border_trace_batch(
                xzv, ws.risk, ws.S_inv.data(), ws.P_bz.data(),
                ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                1, &dw_p, &db_p, &da_p, &tr_g1, ws.gram_ws
            );
            if (buf_is_hzz_inv) {
                std::fill_n(ws.E_pan.data(), static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(p), 0.0);
                for (int c = 0; c < p; ++c) {
                    std::copy_n(ws.Wb.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(Q), Q,
                                ws.E_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot) + p);
                }
                fhl::gram_apply_cols(
                    xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                    dw_p, db_p, da_p, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    1, p, ws.E_pan.data(), ws.Y1_pan.data(), ws.gram_ws
                );
                Eigen::Map<const Eigen::MatrixXd> Wb_m(ws.Wb.data(), Q, p);
                Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Gz_m(
                    ws.Y1_pan.data() + p, Q, p, Eigen::OuterStride<>(k_tot)
                );
                Eigen::MatrixXd WtGW = Wb_m.transpose() * Gz_m;
                tr_g1 += fhl::SchurSolver::trace_ab(ws.S_inv.data(), WtGW.data(), p);
            }
        }

        double q_minus_gamma1 = 0.0;
        if (use_scaled) {
            fhl::DoubleDouble sum_r{};
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) sum_r.add(ws.R_diag[static_cast<std::size_t>(r)]);
            q_minus_gamma1 = sum_r.to_double() + alpha_h[i] * tr_g1;
        } else {
            fhl::DoubleDouble diag_sub{};
            if (buf_is_hzz_inv && p > 0) {
                for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                    const double ia_r = ws.iD_diag[static_cast<std::size_t>(r)];
                    double adj = 0.0;
                    for (int k = 0; k < p; ++k) {
                        adj -= ws.Wb[static_cast<std::size_t>(r) + static_cast<std::size_t>(Q) * static_cast<std::size_t>(k)] *
                               ws.P_bz[static_cast<std::size_t>(k) + static_cast<std::size_t>(r) * static_cast<std::size_t>(p)];
                    }
                    diag_sub.add((ia_r * ia_r) * (buf(r, r) + adj));
                }
            } else {
                for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                    const double ia_r = ws.iD_diag[static_cast<std::size_t>(r)];
                    diag_sub.add((ia_r * ia_r) * buf(r, r));
                }
            }
            const double gamma1 = -alpha_h[i] * (tr_g1 - diag_sub.to_double());
            q_minus_gamma1 = static_cast<double>(q[i]) - gamma1;
        }

        double gamma21 = 0.0;
        if (dord == 2) {
            const double a_i = alpha_h[i], a2_i = a_i * a_i, a3_i = a2_i * a_i;
            fhl::DoubleDouble sum_term1{};
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                const double zm_u = ws.zmuu[static_cast<std::size_t>(r)];
                const double dv1_r = dv1_i[r];
                const double a_tilde = a_i * zm_u + 1.0;
                const double b_tilde = a2_i * zm_u * dv1_r - 1.0;
                const double at3 = a_tilde * a_tilde * a_tilde;
                const double at4 = at3 * a_tilde;
                const double term11 = ((a2_i * a_tilde * zm_u * dv1_r) - (2.0 * a_i * zm_u * b_tilde)) / at3;
                const double term21 = ((2.0 * a3_i * a_tilde * (zm_u * zm_u) * dv1_r) - (3.0 * a2_i * (zm_u * zm_u) * b_tilde)) / at4;
                sum_term1.add((3.0 * term11) - (5.0 * term21));
            }
            gamma21 = -(a_i / 12.0) * sum_term1.to_double();
        }

        if (!varfixed) {
            fhl::DoubleDouble ss_v{};
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) ss_v.add(v_h[r] * v_h[r]);
            const double ssv = ss_v.to_double();
            const double denom = q_minus_gamma1 - gamma21 - nonneg_adj;
            const double a_old = alpha_h[i];
            if (!std::isfinite(ssv) || !std::isfinite(denom)) return 0;
            if (denom <= 0.0) {
                alpha_h[i] = (ssv > 0.0) ? std::min(a_old * 2.0, a_old + 5.0) : (0.5 * a_old);
            } else {
                const double a_raw = ssv / denom;
                const double max_up = (a_old < 0.25) ? 1.0 : (5.0 * a_old);
                alpha_h[i] = (a_raw - a_old > max_up) ? (a_old + max_up) : a_raw;
            }
        }
    }
    return 1;
}

int lognormal_se_core(
    NormalWorkspace &ws,
    int n, int p, int nrand, const int *q, const int *qcum, int Q,
    const double *x, const double *del, const double *di,
    const double *beta_h1, const double *v_h1,
    const double *alpha_h, const double *alpha_h1,
    int varfixed, int varnonneg,
    bool is_tier_l, bool use_panel_se,
    double *se_lam_out, double *scalars_out
) {
    const double pi_const = M_PI;
    const int m = ws.risk.m;
    const int k_tot = p + Q;
    const fhl::XZDesignView xzv = ws.xz.view();

    double min_act_a = R_PosInf;
    int any_inact = 0;
    int Q_act_tot = 0;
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
                ws.iA_diag[static_cast<std::size_t>(r)] = 0.0;
                ws.d_diag_se[static_cast<std::size_t>(r)] = 0.0;
            }
        } else {
            ws.act_comp[static_cast<std::size_t>(i)] = 1;
            const double a1 = (std::isfinite(a_orig) && a_orig > 1e-30) ? a_orig : 1e-30;
            if (a1 < min_act_a) min_act_a = a1;
            ws.a_se[static_cast<std::size_t>(i)] = a1;
            const double ia = 1.0 / a1;
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
                ws.iA_diag[static_cast<std::size_t>(r)] = ia;
                ws.d_diag_se[static_cast<std::size_t>(r)] = a1;
                ++Q_act_tot;
            }
        }
    }
    const bool use_scaled_se = (any_inact != 0 || min_act_a <= 1e-3);
    const bool is_cox_limit = (varfixed && Q_act_tot == 0);

    if (!ws.have_h0_cache) {
        if (p > 0) {
            Eigen::Map<const Eigen::MatrixXd> X_map(x, n, p);
            Eigen::Map<const Eigen::VectorXd> b_map(beta_h1, p);
            Eigen::Map<Eigen::VectorXd>(ws.xb.data(), n).noalias() = X_map * b_map;
        } else {
            std::fill_n(ws.xb.data(), n, 0.0);
        }
        fhl::z_mv(xzv, v_h1, ws.zv.data());
        for (int i = 0; i < n; ++i) {
            const double eta_i = ws.xb[static_cast<std::size_t>(i)] + ws.zv[static_cast<std::size_t>(i)];
            ws.eta[static_cast<std::size_t>(i)] = eta_i;
            const double ev = std::exp(eta_i);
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
        if (!is_tier_l && !use_panel_se) {
            fhl::gram0(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), ws.H0.data(), ws.gram_ws);
        } else {
            build_h0_blocks(ws, p, Q, !is_cox_limit);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            ws.eta[static_cast<std::size_t>(i)] = ws.xb[static_cast<std::size_t>(i)] + ws.zv[static_cast<std::size_t>(i)];
        }
        if (use_panel_se && !is_cox_limit && Q > 0) {
            Eigen::MatrixXd &buf = ws.solver.schur_buffer(Q);
            fhl::gram0(xzv, false, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(), buf.data(), ws.gram_ws);
        }
    }

    double logdet_W = 0.0, logdet_S2pi = 0.0;
    double logdet_zz = 0.0, logdet_S = 0.0;
    double df1 = 0.0;

    if (!use_panel_se) {
        // Small/medium Q path (exact dense matrices, zero redundant logdet_spd)
        const std::size_t kk_len = static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot);
        const std::size_t qq_len = static_cast<std::size_t>(Q) * static_cast<std::size_t>(Q);

        if (use_scaled_se) {
            if (!ws.solver.scaled_eval(
                    p, Q, ws.H0.data(), ws.d_diag_se.data(), nullptr, pi_const,
                    ws.Hinv.data(), ws.H22.data(), nullptr, &logdet_W, &logdet_S2pi, nullptr)) {
                return 0;
            }
        } else {
            std::copy_n(ws.H0.data(), kk_len, ws.H.data());
            for (int c = 0; c < Q; ++c) {
                ws.H[static_cast<std::size_t>(p + c) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] +=
                    ws.iA_diag[static_cast<std::size_t>(c)];
            }
            if (p > 0 && Q > 0) {
                double logdet_tot = 0.0;
                if (!ws.solver.lognormal_inverse_logdet(ws.H.data(), p, Q, nullptr, ws.Hinv.data(), ws.H22.data(), &logdet_tot)) {
                    return 0;
                }
                Eigen::MatrixXd S_inv_copy = Eigen::Map<const Eigen::MatrixXd>(ws.Hinv.data(), k_tot, k_tot).topLeftCorner(p, p);
                const double ld_Sinv = ws.solver.logdet_spd(S_inv_copy.data(), p);
                if (!std::isfinite(ld_Sinv)) return 0;
                logdet_S = -ld_Sinv;
                logdet_zz = logdet_tot - logdet_S;
            } else if (p == 0) {
                if (!ws.solver.solve_inv(ws.H.data(), ws.Hinv.data(), k_tot)) return 0;
                if (Q > 0) std::copy_n(ws.Hinv.data(), qq_len, ws.H22.data());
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
            ws.G_dmat1.resize(kk_len);
            ws.Hd1.resize(kk_len);
            ws.Hd11.resize(kk_len);
            std::fill_n(ws.Hessian.data(), static_cast<std::size_t>(nrand) * static_cast<std::size_t>(nrand), 0.0);

            for (int i = 0; i < nrand; ++i) {
                if (!ws.act_comp[static_cast<std::size_t>(i)]) {
                    se_lam_out[i] = NA_REAL;
                    continue;
                }
                const int s1 = qcum[i], s2 = qcum[i + 1], q_i = s2 - s1;
                const double alpha_i = ws.a_se[static_cast<std::size_t>(i)];
                const double ia_i = 1.0 / alpha_i;
                const double ib1_i = ia_i * ia_i;
                const double dia11_i = 2.0 * ib1_i * ia_i;
                const bool use_small_ddk = (alpha_i <= 1e-3);

                std::fill_n(ws.c_vh1.data(), Q, 0.0);
                for (int r = s1; r < s2; ++r) ws.c_vh1[static_cast<std::size_t>(r)] = ib1_i * v_h1[r];

                Eigen::Map<const Eigen::MatrixXd> H22_map(ws.H22.data(), Q, Q);
                Eigen::Map<Eigen::VectorXd>(ws.dv1.data(), Q).noalias() =
                    H22_map * Eigen::Map<const Eigen::VectorXd>(ws.c_vh1.data(), Q);

                fhl::z_mv(xzv, ws.dv1.data(), ws.z_dv1.data());
                for (int j = 0; j < n; ++j) ws.dexpeta1[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.z_dv1[static_cast<std::size_t>(j)];
                fhl::risk_backward(ws.risk, ws.dexpeta1.data(), ws.tM_dexp1.data(), ws.risk_ws);
                for (int r = 0; r < m; ++r) {
                    const double dc1 = -(di[r] / (ws.tM_exp[static_cast<std::size_t>(r)] * ws.tM_exp[static_cast<std::size_t>(r)])) * ws.tM_dexp1[static_cast<std::size_t>(r)];
                    ws.dcla01[static_cast<std::size_t>(r)] = dc1;
                    ws.dAs1[static_cast<std::size_t>(r)] = (2.0 * (ws.cla0[static_cast<std::size_t>(r)] * dc1)) / di[r];
                }
                fhl::risk_forward(ws.risk, ws.dcla01.data(), ws.dBi1.data(), ws.risk_ws);
                fhl::gram1(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                           ws.dexpeta1.data(), ws.dBi1.data(), ws.dAs1.data(), ws.G_dmat1.data(), ws.gram_ws);

                std::copy_n(ws.G_dmat1.data(), kk_len, ws.Hd1.data());
                for (int r = s1; r < s2; ++r) {
                    ws.Hd1[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] -= ib1_i;
                }

                if (use_small_ddk) {
                    for (int r = 0; r < Q; ++r) {
                        fhl::DoubleDouble hdv{};
                        for (int c = 0; c < Q; ++c) {
                            hdv.add(ws.H0[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] * ws.dv1[static_cast<std::size_t>(c)]);
                        }
                        ws.H0_zz_dv1[static_cast<std::size_t>(r)] = hdv.to_double();
                    }
                    for (int r = 0; r < Q; ++r) {
                        fhl::DoubleDouble acc{};
                        for (int c = 0; c < Q; ++c) {
                            acc.add(ws.G_dmat1[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)] * ws.dv1[static_cast<std::size_t>(c)]);
                        }
                        if (r >= s1 && r < s2) acc.add(2.0 * ia_i * ws.H0_zz_dv1[static_cast<std::size_t>(r)]);
                        ws.rhs11[static_cast<std::size_t>(r)] = -acc.to_double();
                    }
                } else {
                    for (int r = 0; r < Q; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < Q; ++c) {
                            double g_rc = ws.G_dmat1[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)];
                            if (r == c && r >= s1 && r < s2) g_rc -= ib1_i;
                            acc += g_rc * ws.dv1[static_cast<std::size_t>(c)];
                        }
                        if (r >= s1 && r < s2) acc = acc - ib1_i * ws.dv1[static_cast<std::size_t>(r)] + dia11_i * v_h1[r];
                        ws.rhs11[static_cast<std::size_t>(r)] = -acc;
                    }
                }
                Eigen::Map<Eigen::VectorXd>(ws.dv11.data(), Q).noalias() =
                    H22_map * Eigen::Map<const Eigen::VectorXd>(ws.rhs11.data(), Q);

                fhl::z_mv(xzv, ws.dv11.data(), ws.z_dv11.data());
                for (int j = 0; j < n; ++j) {
                    ws.dw1_zdv1[static_cast<std::size_t>(j)] = ws.dexpeta1[static_cast<std::size_t>(j)] * ws.z_dv1[static_cast<std::size_t>(j)];
                    ws.w_zdv11[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.z_dv11[static_cast<std::size_t>(j)];
                    ws.ddW11[static_cast<std::size_t>(j)] = ws.dw1_zdv1[static_cast<std::size_t>(j)] + ws.w_zdv11[static_cast<std::size_t>(j)];
                }
                fhl::risk_backward(ws.risk, ws.dw1_zdv1.data(), ws.tM_dw1_zdv1.data(), ws.risk_ws);
                fhl::risk_backward(ws.risk, ws.w_zdv11.data(), ws.tM_w_zdv11.data(), ws.risk_ws);
                for (int r = 0; r < m; ++r) {
                    const double ddc = -(ws.dAs1[static_cast<std::size_t>(r)] * ws.tM_dexp1[static_cast<std::size_t>(r)] +
                        ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_dw1_zdv1[static_cast<std::size_t>(r)] +
                        ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_w_zdv11[static_cast<std::size_t>(r)]);
                    ws.ddcla011[static_cast<std::size_t>(r)] = ddc;
                    ws.ddAs11[static_cast<std::size_t>(r)] = (2.0 * (ws.dcla01[static_cast<std::size_t>(r)] * ws.dcla01[static_cast<std::size_t>(r)]) +
                        2.0 * (ws.cla0[static_cast<std::size_t>(r)] * ddc)) / di[r];
                }
                fhl::risk_forward(ws.risk, ws.ddcla011.data(), ws.ddB11.data(), ws.risk_ws);
                fhl::gram2(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                           ws.dexpeta1.data(), ws.dBi1.data(), ws.dAs1.data(),
                           ws.ddW11.data(), ws.ddB11.data(), ws.ddAs11.data(), ws.Hd11.data(), ws.gram_ws);

                double ddk1 = 0.0;
                if (use_small_ddk) {
                    const std::size_t qi2 = static_cast<std::size_t>(q_i) * static_cast<std::size_t>(q_i);
                    const std::size_t qik = static_cast<std::size_t>(q_i) * static_cast<std::size_t>(k_tot);
                    ws.R_block.resize(std::max<std::size_t>(1, qi2));
                    ws.P_i.resize(std::max<std::size_t>(1, qik));
                    ws.P_i_G1.resize(std::max<std::size_t>(1, qik));

                    for (int b = 0; b < q_i; ++b) {
                        const int col_c = p + s1 + b;
                        for (int a = 0; a < q_i; ++a) {
                            fhl::DoubleDouble rr{};
                            for (int k = 0; k < k_tot; ++k) {
                                rr.add(ws.H0[static_cast<std::size_t>(p + s1 + a) + static_cast<std::size_t>(k) * static_cast<std::size_t>(k_tot)] *
                                       (ws.Hinv[static_cast<std::size_t>(k) + static_cast<std::size_t>(col_c) * static_cast<std::size_t>(k_tot)] * ia_i));
                            }
                            ws.R_block[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * static_cast<std::size_t>(q_i)] = rr.to_double();
                        }
                    }
                    for (int k = 0; k < k_tot; ++k) {
                        for (int a = 0; a < q_i; ++a) {
                            ws.P_i[static_cast<std::size_t>(a) + static_cast<std::size_t>(k) * static_cast<std::size_t>(q_i)] =
                                ws.Hinv[static_cast<std::size_t>(p + s1 + a) + static_cast<std::size_t>(k) * static_cast<std::size_t>(k_tot)] * ia_i;
                        }
                    }
                    if (q_i > 0 && k_tot > 0) {
                        Eigen::Map<const Eigen::MatrixXd> Pi_m(ws.P_i.data(), q_i, k_tot);
                        Eigen::Map<const Eigen::MatrixXd> G1_m(ws.G_dmat1.data(), k_tot, k_tot);
                        Eigen::Map<Eigen::MatrixXd>(ws.P_i_G1.data(), q_i, k_tot).noalias() = Pi_m * G1_m;
                    }
                    const double tr_r2 = fhl::SchurSolver::trace_ab(ws.R_block.data(), ws.R_block.data(), q_i);
                    fhl::DoubleDouble tr_pg1p{};
                    for (std::size_t idx = 0; idx < qik; ++idx) tr_pg1p.add(ws.P_i_G1[idx] * ws.P_i[idx]);
                    const double tr_sg1 = ws.solver.trace_hinv_hd_prod(ws.Hinv.data(), ws.G_dmat1.data(), ws.G_dmat1.data(), k_tot);
                    const double tr_hg2 = fhl::SchurSolver::trace_ab(ws.Hinv.data(), ws.Hd11.data(), k_tot);
                    fhl::DoubleDouble vh_h0dv{};
                    for (int r = s1; r < s2; ++r) vh_h0dv.add((v_h1[r] * ia_i) * ws.H0_zz_dv1[static_cast<std::size_t>(r)]);
                    ddk1 = -0.5 * tr_r2 + tr_pg1p.to_double() - 0.5 * tr_sg1 + 0.5 * tr_hg2 +
                           vh_h0dv.to_double() + (varnonneg ? ib1_i : 0.0);
                } else {
                    fhl::DoubleDouble ss_v_i{}, dv1_v_i{};
                    for (int r = s1; r < s2; ++r) {
                        ss_v_i.add(v_h1[r] * v_h1[r]);
                        dv1_v_i.add(ws.dv1[static_cast<std::size_t>(r)] * v_h1[r]);
                    }
                    ddk1 = -0.5 * static_cast<double>(q_i) * ib1_i + (ia_i * ib1_i) * ss_v_i.to_double() - ib1_i * dv1_v_i.to_double();
                    for (int r = s1; r < s2; ++r) {
                        ws.Hd11[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] += dia11_i;
                    }
                    const double trp1 = ws.solver.trace_hinv_hd_prod(ws.Hinv.data(), ws.Hd1.data(), ws.Hd1.data(), k_tot);
                    ddk1 += 0.5 * (-trp1 + fhl::SchurSolver::trace_ab(ws.Hinv.data(), ws.Hd11.data(), k_tot));
                    if (varnonneg) ddk1 += ib1_i;
                }
                ws.Hessian[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] = ddk1;

                for (int kk = i + 1; kk < nrand; ++kk) {
                    if (!ws.act_comp[static_cast<std::size_t>(kk)]) continue;
                    const int k1 = qcum[kk], k2 = qcum[kk + 1];
                    const double ia_k = 1.0 / ws.a_se[static_cast<std::size_t>(kk)], ib2_k = ia_k * ia_k;
                    std::fill_n(ws.c_vh1.data(), Q, 0.0);
                    for (int r = k1; r < k2; ++r) ws.c_vh1[static_cast<std::size_t>(r)] = ib2_k * v_h1[r];
                    std::vector<double> dv2(Q), z_dv2(n), dexpeta2(n), tM_dexp2(m), dcla02(m), dBi2(n), dAs2(m);
                    Eigen::Map<Eigen::VectorXd>(dv2.data(), Q).noalias() = H22_map * Eigen::Map<const Eigen::VectorXd>(ws.c_vh1.data(), Q);
                    fhl::z_mv(xzv, dv2.data(), z_dv2.data());
                    for (int j = 0; j < n; ++j) dexpeta2[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * z_dv2[static_cast<std::size_t>(j)];
                    fhl::risk_backward(ws.risk, dexpeta2.data(), tM_dexp2.data(), ws.risk_ws);
                    for (int r = 0; r < m; ++r) {
                        const double dc2 = -(di[r] / (ws.tM_exp[static_cast<std::size_t>(r)] * ws.tM_exp[static_cast<std::size_t>(r)])) * tM_dexp2[static_cast<std::size_t>(r)];
                        dcla02[static_cast<std::size_t>(r)] = dc2;
                        dAs2[static_cast<std::size_t>(r)] = (2.0 * (ws.cla0[static_cast<std::size_t>(r)] * dc2)) / di[r];
                    }
                    fhl::risk_forward(ws.risk, dcla02.data(), dBi2.data(), ws.risk_ws);

                    double dv1_ib2_v = 0.0;
                    for (int r = k1; r < k2; ++r) dv1_ib2_v += ws.dv1[static_cast<std::size_t>(r)] * ib2_k * v_h1[r];
                    double dd12 = -dv1_ib2_v;

                    for (int r = 0; r < Q; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < Q; ++c) {
                            double g_rc = ws.G_dmat1[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + c) * static_cast<std::size_t>(k_tot)];
                            if (r == c && r >= s1 && r < s2) g_rc -= ib1_i;
                            acc += g_rc * dv2[static_cast<std::size_t>(c)];
                        }
                        if (r >= k1 && r < k2) acc -= ib2_k * ws.dv1[static_cast<std::size_t>(r)];
                        ws.rhs11[static_cast<std::size_t>(r)] = -acc;
                    }
                    Eigen::Map<Eigen::VectorXd>(ws.dv11.data(), Q).noalias() = H22_map * Eigen::Map<const Eigen::VectorXd>(ws.rhs11.data(), Q);
                    fhl::z_mv(xzv, ws.dv11.data(), ws.z_dv11.data());
                    for (int j = 0; j < n; ++j) {
                        ws.dw1_zdv1[static_cast<std::size_t>(j)] = dexpeta2[static_cast<std::size_t>(j)] * ws.z_dv1[static_cast<std::size_t>(j)];
                        ws.w_zdv11[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.z_dv11[static_cast<std::size_t>(j)];
                        ws.ddW11[static_cast<std::size_t>(j)] = ws.dw1_zdv1[static_cast<std::size_t>(j)] + ws.w_zdv11[static_cast<std::size_t>(j)];
                    }
                    fhl::risk_backward(ws.risk, ws.dw1_zdv1.data(), ws.tM_dw1_zdv1.data(), ws.risk_ws);
                    fhl::risk_backward(ws.risk, ws.w_zdv11.data(), ws.tM_w_zdv11.data(), ws.risk_ws);
                    for (int r = 0; r < m; ++r) {
                        const double ddc = -(dAs2[static_cast<std::size_t>(r)] * ws.tM_dexp1[static_cast<std::size_t>(r)] +
                            ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_dw1_zdv1[static_cast<std::size_t>(r)] +
                            ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_w_zdv11[static_cast<std::size_t>(r)]);
                        ws.ddcla011[static_cast<std::size_t>(r)] = ddc;
                        ws.ddAs11[static_cast<std::size_t>(r)] = (2.0 * (dcla02[static_cast<std::size_t>(r)] * ws.dcla01[static_cast<std::size_t>(r)]) +
                            2.0 * (ws.cla0[static_cast<std::size_t>(r)] * ddc)) / di[r];
                    }
                    fhl::risk_forward(ws.risk, ws.ddcla011.data(), ws.ddB11.data(), ws.risk_ws);
                    std::vector<double> Hd2(kk_len);
                    fhl::gram1(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                               dexpeta2.data(), dBi2.data(), dAs2.data(), Hd2.data(), ws.gram_ws);
                    for (int r = k1; r < k2; ++r) {
                        Hd2[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] -= ib2_k;
                    }
                    fhl::gram2_cross(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                     ws.dexpeta1.data(), ws.dBi1.data(), ws.dAs1.data(),
                                     dexpeta2.data(), dBi2.data(), dAs2.data(),
                                     ws.ddW11.data(), ws.ddB11.data(), ws.ddAs11.data(), ws.Hd11.data(), ws.gram_ws);
                    const double trp2 = ws.solver.trace_hinv_hd_prod(ws.Hinv.data(), ws.Hd1.data(), Hd2.data(), k_tot);
                    dd12 += 0.5 * (-trp2 + fhl::SchurSolver::trace_ab(ws.Hinv.data(), ws.Hd11.data(), k_tot));
                    ws.Hessian[static_cast<std::size_t>(i) + static_cast<std::size_t>(kk) * static_cast<std::size_t>(nrand)] = dd12;
                    ws.Hessian[static_cast<std::size_t>(kk) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] = dd12;
                }
            }
            if (!ws.solver.solve_gesv_inv(ws.Hessian.data(), ws.iAp.data(), nrand)) {
                for (int i = 0; i < nrand; ++i) se_lam_out[i] = NA_REAL;
            } else {
                for (int i = 0; i < nrand; ++i) {
                    const double d_ii = ws.iAp[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)];
                    se_lam_out[i] = (d_ii < 0.0) ? R_NaN : (std::isfinite(d_ii) ? std::sqrt(d_ii) : NA_REAL);
                }
            }
        }
        df1 = fhl::SchurSolver::trace_ab(ws.Hinv.data(), ws.H0.data(), k_tot);
    } else {
        // Panel-of-64 matrix-free se_core (zero extra Q^2 / k_tot^2 matrices)
        int Q_act = Q;
        double ld1 = 0.0, lds = 0.0;
        if (!is_cox_limit) {
            if (!schur_1buf_phase1(
                    ws, p, Q, use_scaled_se, ws.d_diag_se.data(), ws.iA_diag.data(),
                    ws.H0_bb.data(), ws.H0_bz.data(), nullptr, nullptr,
                    &Q_act, &ld1, &lds, nullptr, nullptr)) {
                return 0;
            }
            if (use_scaled_se) {
                logdet_W = ld1;
                logdet_S2pi = lds - static_cast<double>(p) * std::log(2.0 * pi_const);
            } else {
                logdet_zz = ld1;
                logdet_S = lds;
            }
        } else {
            // Exact Cox limit (Q_act == 0)
            if (p > 0) {
                std::copy_n(ws.H0_bb.data(), static_cast<std::size_t>(p) * static_cast<std::size_t>(p), ws.S_bb.data());
                Eigen::Map<Eigen::MatrixXd> S_map(ws.S_bb.data(), p, p);
                Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt_s(S_map);
                if (llt_s.info() != Eigen::Success) return 0;
                double ld_s = 0.0;
                for (int i = 0; i < p; ++i) ld_s += std::log(S_map(i, i));
                logdet_S = 2.0 * ld_s;
                logdet_S2pi = logdet_S - static_cast<double>(p) * std::log(2.0 * pi_const);
            }
            logdet_W = 0.0;
        }

        if (!is_cox_limit && (use_scaled_se || !varfixed)) {
            if (use_scaled_se) {
                // Compute df1 = p + sum(R_diag) before scattering
                fhl::DoubleDouble rdf{};
                for (int r = 0; r < Q; ++r) rdf.add(ws.R_diag[static_cast<std::size_t>(r)]);
                df1 = static_cast<double>(p) + rdf.to_double();
                if (!varfixed) scatter_winv_to_hzz_inv(ws, Q, Q_act, true);
            }
            if (!varfixed) {
                Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(Q);
                // Store H_{zz}^{-1} products dv1_i before rank-p update to H^{ZZ}
                std::vector<double> dv1_all(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(Q), 0.0);
                for (int i = 0; i < nrand; ++i) {
                    if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
                    const double ia_i = 1.0 / ws.a_se[static_cast<std::size_t>(i)];
                    const double ib1_i = ia_i * ia_i;
                    std::fill_n(ws.c_vh1.data(), Q, 0.0);
                    for (int r = qcum[i]; r < qcum[i + 1]; ++r) ws.c_vh1[static_cast<std::size_t>(r)] = ib1_i * v_h1[r];
                    Eigen::Map<Eigen::VectorXd>(dv1_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q), Q).noalias() =
                        H_buf * Eigen::Map<const Eigen::VectorXd>(ws.c_vh1.data(), Q);
                }
                if (!schur_1buf_phase2_to_hzz(ws, p, Q)) return 0;
                if (!use_scaled_se) {
                    fhl::DoubleDouble tr_hi_d{};
                    for (int r = 0; r < Q; ++r) tr_hi_d.add(H_buf(r, r) * ws.iA_diag[static_cast<std::size_t>(r)]);
                    df1 = static_cast<double>(p + Q) - tr_hi_d.to_double();
                }

                // Panel-of-64 dispersion Hessian evaluation
                constexpr int B_PAN = 64;
                ws.W_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
                ws.Y1_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
                ws.A1_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
                ws.Y2_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
                ws.Y11_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
                ws.E_pan.resize(static_cast<std::size_t>(k_tot) * B_PAN);
                std::fill_n(ws.Hessian.data(), static_cast<std::size_t>(nrand) * static_cast<std::size_t>(nrand), 0.0);

                // Precompute 1st-order vectors for all components i
                std::vector<double> dexpeta_all(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(n));
                std::vector<double> z_dv_all(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(n));
                std::vector<double> tM_dexp_all(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(m));
                std::vector<double> dcla0_all(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(m));
                std::vector<double> dBi_all(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(n));
                std::vector<double> dAs_all(static_cast<std::size_t>(nrand) * static_cast<std::size_t>(m));

                for (int i = 0; i < nrand; ++i) {
                    if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
                    const double *dvi = dv1_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    double *zdv_i = z_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                    double *dw_i = dexpeta_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                    double *tm_i = tM_dexp_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
                    double *dc_i = dcla0_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
                    double *db_i = dBi_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                    double *da_i = dAs_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);

                    fhl::z_mv(xzv, dvi, zdv_i);
                    for (int j = 0; j < n; ++j) dw_i[j] = ws.expeta[static_cast<std::size_t>(j)] * zdv_i[j];
                    fhl::risk_backward(ws.risk, dw_i, tm_i, ws.risk_ws);
                    for (int r = 0; r < m; ++r) {
                        dc_i[r] = -(di[r] / (ws.tM_exp[static_cast<std::size_t>(r)] * ws.tM_exp[static_cast<std::size_t>(r)])) * tm_i[r];
                        da_i[r] = (2.0 * (ws.cla0[static_cast<std::size_t>(r)] * dc_i[r])) / di[r];
                    }
                    fhl::risk_forward(ws.risk, dc_i, db_i, ws.risk_ws);
                }

                for (int i = 0; i < nrand; ++i) {
                    if (!ws.act_comp[static_cast<std::size_t>(i)]) { se_lam_out[i] = NA_REAL; continue; }
                    const int s1 = qcum[i], s2 = qcum[i + 1], q_i = s2 - s1;
                    const double alpha_i = ws.a_se[static_cast<std::size_t>(i)];
                    const double ia_i = 1.0 / alpha_i, ib1_i = ia_i * ia_i, dia11_i = 2.0 * ib1_i * ia_i;
                    const bool use_small_ddk = (alpha_i <= 1e-3);

                    const double *dvi = dv1_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(Q);
                    const double *zdv_i = z_dv_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                    const double *dw_i = dexpeta_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                    const double *tm_i = tM_dexp_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
                    const double *dc_i = dcla0_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
                    const double *db_i = dBi_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
                    const double *da_i = dAs_all.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);

                    // Compute G1_zz * dvi via gram_apply_cols (ncols = 1)
                    std::fill_n(ws.E_pan.data(), k_tot, 0.0);
                    std::copy_n(dvi, Q, ws.E_pan.data() + p);
                    fhl::gram_apply_cols(
                        xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                        dw_i, db_i, da_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        1, 1, ws.E_pan.data(), ws.Y1_pan.data(), ws.gram_ws
                    );
                    std::copy_n(ws.Y1_pan.data() + p, Q, ws.G1_zz_dv1.data());

                    if (use_small_ddk) {
                        fhl::h0zz_mv(xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                     dvi, ws.H0_zz_dv1.data(), ws.gram_ws);
                        for (int r = 0; r < Q; ++r) {
                            double acc = ws.G1_zz_dv1[static_cast<std::size_t>(r)];
                            if (r >= s1 && r < s2) acc += 2.0 * ia_i * ws.H0_zz_dv1[static_cast<std::size_t>(r)];
                            ws.rhs11[static_cast<std::size_t>(r)] = -acc;
                        }
                    } else {
                        for (int r = 0; r < Q; ++r) {
                            double acc = ws.G1_zz_dv1[static_cast<std::size_t>(r)];
                            if (r >= s1 && r < s2) acc = acc - 2.0 * ib1_i * dvi[r] + dia11_i * v_h1[r];
                            ws.rhs11[static_cast<std::size_t>(r)] = -acc;
                        }
                    }

                    // Solve dv11 = H22^{-1} * rhs11 = H^{ZZ} * rhs11 - Wb * S^{-1} * Wb^T * rhs11
                    Eigen::Map<const Eigen::VectorXd> r11_m(ws.rhs11.data(), Q);
                    Eigen::Map<Eigen::VectorXd> dv11_m(ws.dv11.data(), Q);
                    dv11_m.noalias() = H_buf * r11_m;
                    if (p > 0) {
                        Eigen::Map<const Eigen::MatrixXd> Wb_m(ws.Wb.data(), Q, p);
                        Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                        dv11_m.noalias() += Wb_m * (Pbz_m * r11_m);
                    }

                    fhl::z_mv(xzv, ws.dv11.data(), ws.z_dv11.data());
                    for (int j = 0; j < n; ++j) {
                        ws.dw1_zdv1[static_cast<std::size_t>(j)] = dw_i[j] * zdv_i[j];
                        ws.w_zdv11[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.z_dv11[static_cast<std::size_t>(j)];
                        ws.ddW11[static_cast<std::size_t>(j)] = ws.dw1_zdv1[static_cast<std::size_t>(j)] + ws.w_zdv11[static_cast<std::size_t>(j)];
                    }
                    fhl::risk_backward(ws.risk, ws.dw1_zdv1.data(), ws.tM_dw1_zdv1.data(), ws.risk_ws);
                    fhl::risk_backward(ws.risk, ws.w_zdv11.data(), ws.tM_w_zdv11.data(), ws.risk_ws);
                    for (int r = 0; r < m; ++r) {
                        const double ddc = -(da_i[r] * tm_i[r] +
                            ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_dw1_zdv1[static_cast<std::size_t>(r)] +
                            ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_w_zdv11[static_cast<std::size_t>(r)]);
                        ws.ddcla011[static_cast<std::size_t>(r)] = ddc;
                        ws.ddAs11[static_cast<std::size_t>(r)] = (2.0 * (dc_i[r] * dc_i[r]) + 2.0 * (ws.cla0[static_cast<std::size_t>(r)] * ddc)) / di[r];
                    }
                    fhl::risk_forward(ws.risk, ws.ddcla011.data(), ws.ddB11.data(), ws.risk_ws);

                    // Exact single-pass tr(H^{-1} * Hd11) via gram2_trace
                    const double tr_hg2_val = fhl::gram2_trace(
                        xzv, ws.risk,
                        (p > 0) ? ws.S_inv.data() : nullptr,
                        (p > 0) ? ws.P_bz.data() : nullptr,
                        H_buf.data(),
                        ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                        dw_i, db_i, da_i,
                        ws.ddW11.data(), ws.ddB11.data(), ws.ddAs11.data(),
                        ws.gram_ws
                    );
                    fhl::DoubleDouble tr_prod{}, tr_pg1p{};
                    if (!is_tier_l) {
                        std::vector<double> G1_mat(static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot));
                        fhl::gram1(xzv, true, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                   dw_i, db_i, da_i, G1_mat.data(), ws.gram_ws);
                        if (!use_small_ddk) {
                            for (int r = s1; r < s2; ++r) {
                                G1_mat[static_cast<std::size_t>(p + r) + static_cast<std::size_t>(p + r) * static_cast<std::size_t>(k_tot)] -= ib1_i;
                            }
                        }
                        Eigen::Map<const Eigen::MatrixXd> G1_map(G1_mat.data(), k_tot, k_tot);
                        std::vector<double> M_mat(static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(k_tot));
                        Eigen::Map<Eigen::MatrixXd> M_map(M_mat.data(), k_tot, k_tot);
                        if (p > 0 && Q > 0) {
                            Eigen::Map<const Eigen::MatrixXd> Si_m(ws.S_inv.data(), p, p);
                            Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                            auto G_bb = G1_map.topLeftCorner(p, p);
                            auto G_bz = G1_map.topRightCorner(p, Q);
                            auto G_zb = G1_map.bottomLeftCorner(Q, p);
                            auto G_zz = G1_map.bottomRightCorner(Q, Q);
                            M_map.topLeftCorner(p, p).noalias() = G_bb * Si_m + G_bz * Pbz_m.transpose();
                            M_map.topRightCorner(p, Q).noalias() = G_bb * Pbz_m + G_bz * H_buf;
                            M_map.bottomLeftCorner(Q, p).noalias() = G_zb * Si_m + G_zz * Pbz_m.transpose();
                            M_map.bottomRightCorner(Q, Q).noalias() = G_zz * H_buf;
                            M_map.bottomRightCorner(Q, Q).noalias() += G_zb * Pbz_m;
                        } else if (Q > 0) {
                            M_map.noalias() = G1_map * H_buf;
                        } else if (p > 0) {
                            M_map.noalias() = G1_map * Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                        }
                        if (use_small_ddk) {
                            Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                            for (int j_z = s1; j_z < s2; ++j_z) {
                                const int j = p + j_z;
                                fhl::DoubleDouble s_p{};
                                const double *mc = M_mat.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(k_tot);
                                for (int r = 0; r < p; ++r) s_p.add(Pbz_m(r, j_z) * mc[r]);
                                const double *hc = H_buf.data() + static_cast<std::size_t>(j_z) * static_cast<std::size_t>(Q);
                                for (int r = 0; r < Q; ++r) s_p.add(hc[r] * mc[p + r]);
                                tr_pg1p.add(ib1_i * s_p.to_double());
                            }
                        }
                        constexpr int kTrTile = 32;
                        for (int jb = 0; jb < k_tot; jb += kTrTile) {
                            const int j1 = std::min(k_tot, jb + kTrTile);
                            for (int rb = 0; rb <= jb; rb += kTrTile) {
                                const int r1 = std::min(k_tot, rb + kTrTile);
                                double tile_s = 0.0;
                                for (int j = jb; j < j1; ++j) {
                                    const double *mj = M_mat.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(k_tot);
                                    const int r_end = (rb == jb) ? j : r1;
                                    for (int r = rb; r < r_end; ++r) {
                                        tile_s += 2.0 * mj[r] * M_mat[static_cast<std::size_t>(j) + static_cast<std::size_t>(r) * static_cast<std::size_t>(k_tot)];
                                    }
                                    if (rb == jb) tile_s += mj[j] * mj[j];
                                }
                                tr_prod.add(tile_s);
                            }
                        }
                    } else {
                        for (int j0 = 0; j0 < k_tot; j0 += B_PAN) {
                            const int ncols = std::min(B_PAN, k_tot - j0);
                            std::fill_n(ws.E_pan.data(), static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(ncols), 0.0);
                            for (int c = 0; c < ncols; ++c) {
                                ws.E_pan[static_cast<std::size_t>(j0 + c) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] = 1.0;
                            }
                            extract_hinv_panel(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, j0, ncols, ws.W_pan.data());

                            fhl::gram_apply_cols(
                                xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                dw_i, db_i, da_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                1, ncols, ws.E_pan.data(), ws.Y1_pan.data(), ws.gram_ws
                            );
                            fhl::gram_apply_cols(
                                xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                dw_i, db_i, da_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                1, ncols, ws.W_pan.data(), ws.Y2_pan.data(), ws.gram_ws
                            );

                            if (use_small_ddk) {
                                for (int c = 0; c < ncols; ++c) {
                                    const int j = j0 + c;
                                    if (j >= p + s1 && j < p + s2) {
                                        fhl::DoubleDouble s_p{};
                                        const double *wc = ws.W_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                        const double *yc = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                        for (int r = 0; r < k_tot; ++r) s_p.add(wc[r] * yc[r]);
                                        tr_pg1p.add(ib1_i * s_p.to_double());
                                    }
                                }
                            } else {
                                for (int c = 0; c < ncols; ++c) {
                                    const int j = j0 + c;
                                    if (j >= p + s1 && j < p + s2) {
                                        ws.Y1_pan[static_cast<std::size_t>(j) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] -= ib1_i;
                                    }
                                    double *y2c = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                    const double *wc = ws.W_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                    for (int r = s1; r < s2; ++r) y2c[p + r] -= ib1_i * wc[p + r];
                                }
                            }

                            apply_hinv_cols(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, ncols, ws.Y1_pan.data(), ws.A1_pan.data(), ws.tmp_pan);

                            for (int c = 0; c < ncols; ++c) {
                                const double *a1c = ws.A1_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                const double *y2c = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                for (int r = 0; r < k_tot; ++r) tr_prod.add(a1c[r] * y2c[r]);
                            }
                        }
                    }

                    double ddk1 = 0.0;
                    if (use_small_ddk) {
                        fhl::DoubleDouble tr_r2{};
                        for (int b = 0; b < q_i; ++b) {
                            const int cb = s1 + b;
                            for (int a = 0; a < q_i; ++a) {
                                const int ca = s1 + a;
                                const double val = (a == b)
                                    ? (ws.R_diag[static_cast<std::size_t>(ca)] * ia_i)
                                    : (-ib1_i * H_buf(ca, cb));
                                tr_r2.add(val * val);
                            }
                        }
                        fhl::DoubleDouble vh_h0dv{};
                        for (int r = s1; r < s2; ++r) vh_h0dv.add((v_h1[r] * ia_i) * ws.H0_zz_dv1[static_cast<std::size_t>(r)]);
                        ddk1 = -0.5 * tr_r2.to_double() + tr_pg1p.to_double() - 0.5 * tr_prod.to_double() +
                               0.5 * tr_hg2_val + vh_h0dv.to_double() + (varnonneg ? ib1_i : 0.0);
                    } else {
                        fhl::DoubleDouble ss_v_i{}, dv1_v_i{}, tr_hinv_d2{};
                        for (int r = s1; r < s2; ++r) {
                            ss_v_i.add(v_h1[r] * v_h1[r]);
                            dv1_v_i.add(dvi[r] * v_h1[r]);
                            tr_hinv_d2.add(H_buf(r, r) * dia11_i);
                        }
                        ddk1 = -0.5 * static_cast<double>(q_i) * ib1_i + (ia_i * ib1_i) * ss_v_i.to_double() -
                               ib1_i * dv1_v_i.to_double() +
                               0.5 * (-tr_prod.to_double() + tr_hg2_val + tr_hinv_d2.to_double()) +
                               (varnonneg ? ib1_i : 0.0);
                    }
                    ws.Hessian[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] = ddk1;

                    // Off-diagonal (i < kk) via panel-of-64
                    for (int kk = i + 1; kk < nrand; ++kk) {
                        if (!ws.act_comp[static_cast<std::size_t>(kk)]) continue;
                        const int k1 = qcum[kk], k2 = qcum[kk + 1];
                        const double ia_k = 1.0 / ws.a_se[static_cast<std::size_t>(kk)], ib2_k = ia_k * ia_k;
                        const double *dvk = dv1_all.data() + static_cast<std::size_t>(kk) * static_cast<std::size_t>(Q);
                        const double *dw_k = dexpeta_all.data() + static_cast<std::size_t>(kk) * static_cast<std::size_t>(n);
                        const double *dc_k = dcla0_all.data() + static_cast<std::size_t>(kk) * static_cast<std::size_t>(m);
                        const double *db_k = dBi_all.data() + static_cast<std::size_t>(kk) * static_cast<std::size_t>(n);
                        const double *da_k = dAs_all.data() + static_cast<std::size_t>(kk) * static_cast<std::size_t>(m);

                        double dv1_ib2_v = 0.0;
                        for (int r = k1; r < k2; ++r) dv1_ib2_v += dvi[r] * ib2_k * v_h1[r];
                        double dd12 = -dv1_ib2_v;

                        std::fill_n(ws.E_pan.data(), k_tot, 0.0);
                        std::copy_n(dvk, Q, ws.E_pan.data() + p);
                        fhl::gram_apply_cols(
                            xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                            dw_i, db_i, da_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            1, 1, ws.E_pan.data(), ws.Y1_pan.data(), ws.gram_ws
                        );
                        for (int r = 0; r < Q; ++r) {
                            double acc = ws.Y1_pan[static_cast<std::size_t>(p + r)];
                            if (r >= s1 && r < s2) acc -= ib1_i * dvk[r];
                            if (r >= k1 && r < k2) acc -= ib2_k * dvi[r];
                            ws.rhs11[static_cast<std::size_t>(r)] = -acc;
                        }
                        Eigen::Map<const Eigen::VectorXd> r12_m(ws.rhs11.data(), Q);
                        Eigen::Map<Eigen::VectorXd> dv12_m(ws.dv11.data(), Q);
                        dv12_m.noalias() = H_buf * r12_m;
                        if (p > 0) {
                            Eigen::Map<const Eigen::MatrixXd> Wb_m(ws.Wb.data(), Q, p);
                            Eigen::Map<const Eigen::MatrixXd> Pbz_m(ws.P_bz.data(), p, Q);
                            dv12_m.noalias() += Wb_m * (Pbz_m * r12_m);
                        }
                        fhl::z_mv(xzv, ws.dv11.data(), ws.z_dv11.data());
                        for (int j = 0; j < n; ++j) {
                            ws.dw1_zdv1[static_cast<std::size_t>(j)] = dw_k[j] * zdv_i[j];
                            ws.w_zdv11[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.z_dv11[static_cast<std::size_t>(j)];
                            ws.ddW11[static_cast<std::size_t>(j)] = ws.dw1_zdv1[static_cast<std::size_t>(j)] + ws.w_zdv11[static_cast<std::size_t>(j)];
                        }
                        fhl::risk_backward(ws.risk, ws.dw1_zdv1.data(), ws.tM_dw1_zdv1.data(), ws.risk_ws);
                        fhl::risk_backward(ws.risk, ws.w_zdv11.data(), ws.tM_w_zdv11.data(), ws.risk_ws);
                        for (int r = 0; r < m; ++r) {
                            const double ddc = -(da_k[r] * tm_i[r] +
                                ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_dw1_zdv1[static_cast<std::size_t>(r)] +
                                ws.as_vec[static_cast<std::size_t>(r)] * ws.tM_w_zdv11[static_cast<std::size_t>(r)]);
                            ws.ddcla011[static_cast<std::size_t>(r)] = ddc;
                            ws.ddAs11[static_cast<std::size_t>(r)] = (2.0 * (dc_k[r] * dc_i[r]) + 2.0 * (ws.cla0[static_cast<std::size_t>(r)] * ddc)) / di[r];
                        }
                        fhl::risk_forward(ws.risk, ws.ddcla011.data(), ws.ddB11.data(), ws.risk_ws);

                        fhl::DoubleDouble tr_hg12{}, tr_p12{};
                        for (int j0 = 0; j0 < k_tot; j0 += B_PAN) {
                            const int ncols = std::min(B_PAN, k_tot - j0);
                            std::fill_n(ws.E_pan.data(), static_cast<std::size_t>(k_tot) * static_cast<std::size_t>(ncols), 0.0);
                            for (int c = 0; c < ncols; ++c) {
                                ws.E_pan[static_cast<std::size_t>(j0 + c) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] = 1.0;
                            }
                            extract_hinv_panel(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, j0, ncols, ws.W_pan.data());
                            fhl::gram_apply_cols(
                                xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                dw_i, db_i, da_i, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                1, ncols, ws.E_pan.data(), ws.Y1_pan.data(), ws.gram_ws
                            );
                            fhl::gram_apply_cols(
                                xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                dw_k, db_k, da_k, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                1, ncols, ws.W_pan.data(), ws.Y2_pan.data(), ws.gram_ws
                            );
                            fhl::gram_apply_cols(
                                xzv, ws.risk, ws.expeta.data(), ws.clam0.data(), ws.as_vec.data(),
                                dw_i, db_i, da_i, dw_k, db_k, da_k, ws.ddW11.data(), ws.ddB11.data(), ws.ddAs11.data(),
                                2, ncols, ws.W_pan.data(), ws.Y11_pan.data(), ws.gram_ws
                            );
                            for (int c = 0; c < ncols; ++c) {
                                const int j = j0 + c;
                                if (j >= p + s1 && j < p + s2) {
                                    ws.Y1_pan[static_cast<std::size_t>(j) + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot)] -= ib1_i;
                                }
                                double *y2c = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                const double *wc = ws.W_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                for (int r = k1; r < k2; ++r) y2c[p + r] -= ib2_k * wc[p + r];
                            }
                            apply_hinv_cols(p, Q, ws.S_inv.data(), ws.P_bz.data(), H_buf, ncols, ws.Y1_pan.data(), ws.A1_pan.data(), ws.tmp_pan);
                            for (int c = 0; c < ncols; ++c) {
                                const int j = j0 + c;
                                const double *a1c = ws.A1_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                const double *y2c = ws.Y2_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                const double *y11c = ws.Y11_pan.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k_tot);
                                for (int r = 0; r < k_tot; ++r) tr_p12.add(a1c[r] * y2c[r]);
                                tr_hg12.add(y11c[j]);
                            }
                        }
                        dd12 += 0.5 * (-tr_p12.to_double() + tr_hg12.to_double());
                        ws.Hessian[static_cast<std::size_t>(i) + static_cast<std::size_t>(kk) * static_cast<std::size_t>(nrand)] = dd12;
                        ws.Hessian[static_cast<std::size_t>(kk) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)] = dd12;
                    }
                }
                if (!ws.solver.solve_gesv_inv(ws.Hessian.data(), ws.iAp.data(), nrand)) {
                    for (int i = 0; i < nrand; ++i) se_lam_out[i] = NA_REAL;
                } else {
                    for (int i = 0; i < nrand; ++i) {
                        const double d_ii = ws.iAp[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nrand)];
                        se_lam_out[i] = (d_ii < 0.0) ? R_NaN : (std::isfinite(d_ii) ? std::sqrt(d_ii) : NA_REAL);
                    }
                }
            } else {
                if (!use_scaled_se) {
                    Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(Q);
                    if (!schur_1buf_phase2_to_hzz(ws, p, Q)) return 0;
                    fhl::DoubleDouble tr_hi_d{};
                    for (int r = 0; r < Q; ++r) tr_hi_d.add(H_buf(r, r) * ws.iA_diag[static_cast<std::size_t>(r)]);
                    df1 = static_cast<double>(p + Q) - tr_hi_d.to_double();
                }
            }
        } else {
            if (is_cox_limit) {
                df1 = static_cast<double>(p);
            } else {
                Eigen::MatrixXd &H_buf = ws.solver.schur_buffer(Q);
                if (!schur_1buf_phase2_to_hzz(ws, p, Q)) return 0;
                fhl::DoubleDouble tr_hi_d{};
                for (int r = 0; r < Q; ++r) tr_hi_d.add(H_buf(r, r) * ws.iA_diag[static_cast<std::size_t>(r)]);
                df1 = static_cast<double>(p + Q) - tr_hi_d.to_double();
            }
        }
    }

    fhl::DoubleDouble hlike1_p1{}, hlike1_p2{};
    for (int i = 0; i < n; ++i) hlike1_p1.add(del[i] * ws.eta[static_cast<std::size_t>(i)]);
    for (int r = 0; r < m; ++r) hlike1_p2.add(di[r] * std::log(ws.tM_exp[static_cast<std::size_t>(r)]));
    const double hlike1 = hlike1_p1.to_double() - hlike1_p2.to_double();

    double hlike2 = 0.0, hlike3 = 0.0;
    for (int i = 0; i < nrand; ++i) {
        if (ws.act_comp[static_cast<std::size_t>(i)]) {
            hlike2 -= (static_cast<double>(q[i]) / 2.0) * std::log(2.0 * pi_const) +
                      (static_cast<double>(q[i]) / 2.0) * std::log(ws.a_se[static_cast<std::size_t>(i)]);
            fhl::DoubleDouble ss_v{};
            for (int r = qcum[i]; r < qcum[i + 1]; ++r) ss_v.add(v_h1[r] * v_h1[r]);
            hlike3 -= ss_v.to_double() / (2.0 * ws.a_se[static_cast<std::size_t>(i)]);
        }
    }
    const double hliken = hlike1 + hlike2 + hlike3;

    // Note: if dord < 2, ws.muu and ws.zmuu might not have been resized in init_sizes; resize safely here
    ws.muu.resize(static_cast<std::size_t>(std::max(1, n)));
    ws.zmuu.resize(static_cast<std::size_t>(std::max(1, Q)));
    for (int j = 0; j < n; ++j) ws.muu[static_cast<std::size_t>(j)] = ws.expeta[static_cast<std::size_t>(j)] * ws.clam0[static_cast<std::size_t>(j)];
    fhl::z_tmv(xzv, ws.muu.data(), ws.zmuu.data());

    fhl::DoubleDouble second_dd{};
    for (int i = 0; i < nrand; ++i) {
        if (!ws.act_comp[static_cast<std::size_t>(i)]) continue;
        const double a1 = ws.a_se[static_cast<std::size_t>(i)];
        fhl::DoubleDouble sum_t4{};
        for (int r = qcum[i]; r < qcum[i + 1]; ++r) {
            const double b31 = ws.zmuu[static_cast<std::size_t>(r)];
            const double inv_d = a1 / (1.0 + a1 * b31);
            const double S11 = 3.0 * (b31 * (inv_d * inv_d));
            const double S21 = 5.0 * ((b31 * b31) * (inv_d * inv_d * inv_d));
            sum_t4.add(S11 - S21);
        }
        second_dd.add(-sum_t4.to_double() / 24.0);
    }
    const double second = second_dd.to_double();

    double hpn1 = hlike1, hpn2 = hlike1;
    if (use_scaled_se) {
        hpn2 = hlike1 + hlike3 - 0.5 * logdet_W;
        hpn1 = hpn2 - 0.5 * logdet_S2pi;
    } else {
        const double logdet1 = static_cast<double>(p + Q) * std::log(2.0 * pi_const) - (logdet_zz + logdet_S);
        const double logdet2 = logdet_zz - static_cast<double>(Q) * std::log(2.0 * pi_const);
        hpn1 = hliken + 0.5 * logdet1;
        hpn2 = hliken - 0.5 * logdet2;
    }
    const double hpn3 = hpn1 + second;

    scalars_out[0] = hliken;
    scalars_out[1] = hpn1;
    scalars_out[2] = hpn2;
    scalars_out[3] = hpn3;
    scalars_out[4] = hlike1;
    scalars_out[5] = df1;
    return 1;
}

} // namespace

extern "C" SEXP fhl_fit_cox_normal(
    SEXP s_x, SEXP s_z_list, SEXP s_y, SEXP s_del, SEXP s_Mi,
    SEXP s_idx2, SEXP s_t2, SEXP s_di,
    SEXP s_beta_init, SEXP s_v_init, SEXP s_alpha_init,
    SEXP s_mord, SEXP s_dord, SEXP s_varfixed, SEXP s_varnonneg,
    SEXP s_max_iter, SEXP s_convergence
) {
    (void)s_y;
    (void)s_t2;
    return fhl::fhl_guard_call([&]() -> SEXP {
        if (!Rf_isMatrix(s_x) ||
            (TYPEOF(s_x) != REALSXP && TYPEOF(s_x) != INTSXP && TYPEOF(s_x) != LGLSXP)) {
            fhl::throw_error("s_x must be a numeric matrix in fhl_fit_cox_normal");
        }
        const int n = Rf_nrows(s_x);
        const int p = Rf_ncols(s_x);
        if (n <= 0 || p < 0) {
            fhl::throw_error("Invalid X dimensions (%d x %d) in fhl_fit_cox_normal", n, p);
        }
        if (Rf_isNull(s_z_list)) {
            fhl::throw_error("s_z_list must not be NULL in fhl_fit_cox_normal");
        }
        const int is_z_list = (TYPEOF(s_z_list) == VECSXP && !Rf_isS4(s_z_list));
        const int nrand = is_z_list ? Rf_length(s_z_list) : 1;
        if (nrand <= 0) {
            fhl::throw_error("s_z_list must contain at least one random-effect block in fhl_fit_cox_normal");
        }

        if (Rf_length(s_mord) != 1) fhl::throw_error("s_mord must be scalar in fhl_fit_cox_normal");
        const int mord = Rf_asInteger(s_mord);
        if (mord == NA_INTEGER || (mord != 0 && mord != 1)) {
            fhl::throw_error("s_mord must be 0 or 1 in fhl_fit_cox_normal");
        }
        if (Rf_length(s_dord) != 1) fhl::throw_error("s_dord must be scalar in fhl_fit_cox_normal");
        const int dord = Rf_asInteger(s_dord);
        if (dord == NA_INTEGER || (dord != 0 && dord != 1 && dord != 2)) {
            fhl::throw_error("s_dord must be 0, 1, or 2 in fhl_fit_cox_normal");
        }
        if (Rf_length(s_varfixed) != 1) fhl::throw_error("s_varfixed must be scalar in fhl_fit_cox_normal");
        const int varfixed = Rf_asLogical(s_varfixed);
        if (varfixed == NA_LOGICAL) {
            fhl::throw_error("s_varfixed must be non-NA logical in fhl_fit_cox_normal");
        }
        if (Rf_length(s_varnonneg) != 1) fhl::throw_error("s_varnonneg must be scalar in fhl_fit_cox_normal");
        const int varnonneg = Rf_asLogical(s_varnonneg);
        if (varnonneg == NA_LOGICAL) {
            fhl::throw_error("s_varnonneg must be non-NA logical in fhl_fit_cox_normal");
        }
        if (Rf_length(s_max_iter) != 1) fhl::throw_error("s_max_iter must be scalar in fhl_fit_cox_normal");
        const int max_iter = Rf_asInteger(s_max_iter);
        if (max_iter == NA_INTEGER || max_iter < 1) {
            fhl::throw_error("s_max_iter must be >= 1 in fhl_fit_cox_normal");
        }
        if (Rf_length(s_convergence) != 1) fhl::throw_error("s_convergence must be scalar in fhl_fit_cox_normal");
        const double convergence = Rf_asReal(s_convergence);
        if (!R_FINITE(convergence) || convergence <= 0.0) {
            fhl::throw_error("s_convergence must be positive finite in fhl_fit_cox_normal");
        }

        NormalWorkspace ws;
        fhl::unpack_risk(s_Mi, ws.risk);
        if (ws.risk.n != n) {
            fhl::throw_error("Risk-set row count (%d) does not match n (%d) in fhl_fit_cox_normal", ws.risk.n, n);
        }
        if (Rf_length(s_idx2) != 1 || Rf_asInteger(s_idx2) == NA_INTEGER || Rf_asInteger(s_idx2) != ws.risk.m) {
            fhl::throw_error("s_idx2 must equal risk.m (%d) in fhl_fit_cox_normal", ws.risk.m);
        }
        if ((TYPEOF(s_del) != REALSXP && TYPEOF(s_del) != INTSXP && TYPEOF(s_del) != LGLSXP) || Rf_length(s_del) != n) {
            fhl::throw_error("s_del length mismatch in fhl_fit_cox_normal (expected %d)", n);
        }
        if ((TYPEOF(s_di) != REALSXP && TYPEOF(s_di) != INTSXP && TYPEOF(s_di) != LGLSXP) || Rf_length(s_di) != ws.risk.m) {
            fhl::throw_error("s_di length mismatch in fhl_fit_cox_normal (expected %d)", ws.risk.m);
        }

        ws.xz.init_from_sexp(s_x, s_z_list, n);
        for (int i = 0; i < nrand; ++i) {
            if (ws.xz.q_blocks[static_cast<std::size_t>(i)] <= 0) {
                fhl::throw_error("Random-effect dimension must be positive in fhl_fit_cox_normal");
            }
        }
        const int Q = ws.xz.Q;
        const int k_tot = p + Q;
        const int *q = ws.xz.q_blocks.data();
        const int *qcum = ws.xz.qcum.data();

        if ((TYPEOF(s_beta_init) != REALSXP && TYPEOF(s_beta_init) != INTSXP && TYPEOF(s_beta_init) != LGLSXP) ||
            Rf_length(s_beta_init) != p) {
            fhl::throw_error("s_beta_init length mismatch in fhl_fit_cox_normal (expected %d)", p);
        }
        if ((TYPEOF(s_v_init) != REALSXP && TYPEOF(s_v_init) != INTSXP && TYPEOF(s_v_init) != LGLSXP) ||
            Rf_length(s_v_init) != Q) {
            fhl::throw_error("s_v_init length mismatch in fhl_fit_cox_normal (expected %d)", Q);
        }
        if ((TYPEOF(s_alpha_init) != REALSXP && TYPEOF(s_alpha_init) != INTSXP && TYPEOF(s_alpha_init) != LGLSXP) ||
            Rf_length(s_alpha_init) != nrand) {
            fhl::throw_error("s_alpha_init length mismatch in fhl_fit_cox_normal (expected %d)", nrand);
        }

        const double *x_ptr = ws.xz.X_ext;
        const double *del_ptr = cox_real_ptr(s_del, ws.del_buf);
        const double *di_ptr = cox_real_ptr(s_di, ws.di_buf);
        const double *beta_in_ptr = (p > 0) ? cox_real_ptr(s_beta_init, ws.beta_init_buf) : nullptr;
        const double *v_in_ptr = (Q > 0) ? cox_real_ptr(s_v_init, ws.v_init_buf) : nullptr;
        const double *alpha_in_ptr = cox_real_ptr(s_alpha_init, ws.alpha_init_buf);

        for (int i = 0; i < n; ++i) {
            if (!R_FINITE(del_ptr[i])) fhl::throw_error("s_del contains non-finite values in fhl_fit_cox_normal");
        }
        for (int r = 0; r < ws.risk.m; ++r) {
            if (!R_FINITE(di_ptr[r]) || di_ptr[r] <= 0.0) fhl::throw_error("s_di must be positive finite in fhl_fit_cox_normal");
        }
        for (int j = 0; j < p; ++j) {
            if (!R_FINITE(beta_in_ptr[j])) fhl::throw_error("s_beta_init contains non-finite values in fhl_fit_cox_normal");
        }
        for (int r = 0; r < Q; ++r) {
            if (!R_FINITE(v_in_ptr[r])) fhl::throw_error("s_v_init contains non-finite values in fhl_fit_cox_normal");
        }
        for (int i = 0; i < nrand; ++i) {
            if (!R_FINITE(alpha_in_ptr[i]) || alpha_in_ptr[i] < 0.0) {
                fhl::throw_error("s_alpha_init must be finite and non-negative in fhl_fit_cox_normal");
            }
        }

        const bool full_mat = fhl::fhl_option_full_matrix();
        const bool compact_ret = (!full_mat && Q > 2000);
        const bool is_tier_l = (Q > 2000);
        const bool use_panel_se = (Q > 500);

        ws.init_sizes(n, p, Q, ws.risk.m, nrand, is_tier_l, mord, dord, varfixed != 0);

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

        if (p > 0) std::copy_n(beta_in_ptr, p, ws.beta_curr.data());
        if (Q > 0) std::copy_n(v_in_ptr, Q, ws.v_curr.data());
        std::copy_n(alpha_in_ptr, nrand, ws.alpha_curr.data());

        double err = 1.0;
        double print_err = 1.0;
        int print_i = 1;
        bool panel_hzz_ready = false;

        for (int ii = 1; ii <= max_iter; ++ii) {
            if (ii > 1 && err < convergence) break;
            fhl::check_interrupt();
            if (p > 0) std::copy_n(ws.beta_curr.data(), p, REAL(s_beta_h0));
            if (Q > 0) std::copy_n(ws.v_curr.data(), Q, REAL(s_v_h0));

            const bool need_hinv_now = false;

            const int ok = lognormal_pn_core(
                ws, n, p, nrand, q, qcum, Q,
                x_ptr, del_ptr, di_ptr,
                REAL(s_beta_h0), REAL(s_v_h0), ws.alpha_curr.data(),
                mord, dord, varfixed, varnonneg,
                is_tier_l, need_hinv_now,
                REAL(s_alpha_h0_out), REAL(s_beta_h), REAL(s_v_h), REAL(s_alpha_h),
                REAL(s_dft), compact_ret ? nullptr : REAL(s_Hinv), REAL(s_clam0),
                REAL(s_se_beta_h), ws.iD_diag.data()
            );
            if (ok < 0) {
                fhl::throw_error("Out of memory in fhl_fit_cox_normal at iteration %d", ii);
            }
            if (!ok) {
                fhl::throw_error("Singular matrix in fhl_fit_cox_normal at iteration %d", ii);
            }
            panel_hzz_ready = ((is_tier_l || Q > 500) && dord >= 1);

            double step_bv = 0.0;
            for (int r = 0; r < Q; ++r) step_bv += std::abs(REAL(s_v_h)[r] - REAL(s_v_h0)[r]);
            for (int j = 0; j < p; ++j) step_bv += std::abs(REAL(s_beta_h)[j] - REAL(s_beta_h0)[j]);

            double step_err = step_bv;
            for (int i = 0; i < nrand; ++i) {
                step_err += std::abs(REAL(s_alpha_h0_out)[i] - REAL(s_alpha_h)[i]);
            }

            if (step_bv > 0.0) ws.have_h0_cache = false;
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

        // If !compact_ret && (is_tier_l || Q > 500), populate Hinv once at converged point
        if (!compact_ret && (is_tier_l || Q > 500)) {
            if (panel_hzz_ready) {
                if (!schur_1buf_phase2_to_hzz(ws, p, Q)) {
                    fhl::throw_error("Singular matrix in fhl_fit_cox_normal full_matrix Hinv");
                }
                Eigen::Map<Eigen::MatrixXd> Hinv_map(REAL(s_Hinv), k_tot, k_tot);
                if (p > 0) {
                    Hinv_map.topLeftCorner(p, p) = Eigen::Map<const Eigen::MatrixXd>(ws.S_inv.data(), p, p);
                    Eigen::Map<const Eigen::MatrixXd> Pbz_map(ws.P_bz.data(), p, Q);
                    Hinv_map.topRightCorner(p, Q) = Pbz_map;
                    Hinv_map.bottomLeftCorner(Q, p) = Pbz_map.transpose();
                }
                Hinv_map.bottomRightCorner(Q, Q) = ws.solver.schur_buffer(Q);
            } else {
                const int ok_h = lognormal_pn_core(
                    ws, n, p, nrand, q, qcum, Q,
                    x_ptr, del_ptr, di_ptr,
                    REAL(s_beta_h0), REAL(s_v_h0), REAL(s_alpha_h0_out),
                    mord, dord, varfixed, varnonneg,
                    is_tier_l, true,
                    REAL(s_alpha_h0_out), ws.beta_curr.data(), ws.v_curr.data(), ws.alpha_curr.data(),
                    REAL(s_dft), REAL(s_Hinv), REAL(s_clam0), REAL(s_se_beta_h), ws.iD_diag.data()
                );
                if (!ok_h) {
                    fhl::throw_error("Singular matrix in fhl_fit_cox_normal full_matrix Hinv");
                }
                ws.have_h0_cache = false;
            }
        }

        SEXP res2 = pg.protect(Rf_allocVector(VECSXP, 22));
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

        double scalars[6]{};
        const int ok_se = lognormal_se_core(
            ws, n, p, nrand, q, qcum, Q,
            x_ptr, del_ptr, di_ptr,
            REAL(s_beta_h), REAL(s_v_h), REAL(s_alpha_h0_out), REAL(s_alpha_h),
            varfixed, varnonneg, is_tier_l, use_panel_se,
            ws.se_lam_num.data(), scalars
        );
        if (ok_se < 0) {
            fhl::throw_error("Out of memory in fhl_fit_cox_normal post-fit SE");
        }
        if (!ok_se) {
            fhl::throw_error("Singular matrix in fhl_fit_cox_normal post-fit SE");
        }

        SEXP s_se_lam = pg.protect(Rf_allocVector(REALSXP, nrand));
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
