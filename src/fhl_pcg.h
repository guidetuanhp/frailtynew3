#pragma once
#define FHL_PCG_H

#include "fhl_core_cpp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace fhl {

struct PcgConfig {
    int max_iter = 500;
    double rtol = 1e-11;
    double atol = 1e-13;
};

struct PcgResult {
    int iters = 0;
    double rel_res = 0.0;
    bool converged = false;
};

struct PcgWorkspace {
    std::vector<double> r;
    std::vector<double> z;
    std::vector<double> p;
    std::vector<double> Ap;
    std::vector<double> block_buf;

    static constexpr int kDotBlockSize = 256;

    void ensure(int n) {
        const std::size_t sn = static_cast<std::size_t>(std::max(0, n));
        if (r.size() < sn) r.resize(sn);
        if (z.size() < sn) z.resize(sn);
        if (p.size() < sn) p.resize(sn);
        if (Ap.size() < sn) Ap.resize(sn);
        const std::size_t nb = (sn + kDotBlockSize - 1) / kDotBlockSize;
        if (block_buf.size() < nb) block_buf.resize(nb);
    }
};

// Fixed-block deterministic dot product: 0.0 ULP %a parity across OMP_NUM_THREADS=1,2,4.
inline double det_dot(int n, const double *a, const double *b,
                      std::vector<double> &block_buf, int nth = 1) {
    (void)nth;
    if (n <= 0) return 0.0;
    constexpr int B = PcgWorkspace::kDotBlockSize;
    const int nb = (n + B - 1) / B;
    if (block_buf.size() < static_cast<std::size_t>(nb)) {
        block_buf.resize(static_cast<std::size_t>(nb));
    }

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (n >= 1024 && nth > 1))
    for (int blk = 0; blk < nb; ++blk) {
        const int lo = blk * B;
        const int hi = std::min(lo + B, n);
        DoubleDouble acc{};
        for (int i = lo; i < hi; ++i) {
            acc.add(a[i] * b[i]);
        }
        block_buf[static_cast<std::size_t>(blk)] = acc.to_double();
    }

    DoubleDouble total{};
    for (int blk = 0; blk < nb; ++blk) {
        total.add(block_buf[static_cast<std::size_t>(blk)]);
    }
    return total.to_double();
}

// Fast fixed-block deterministic dot product (plain double): 0.0 ULP %a parity across OMP_NUM_THREADS=1,2,4.
inline double fast_det_dot(int n, const double *a, const double *b,
                           std::vector<double> &block_buf, int nth = 1) {
    (void)nth;
    if (n <= 0) return 0.0;
    constexpr int B = PcgWorkspace::kDotBlockSize;
    const int nb = (n + B - 1) / B;
    if (block_buf.size() < static_cast<std::size_t>(nb)) {
        block_buf.resize(static_cast<std::size_t>(nb));
    }

    FHL_OMP_FOR(num_threads(nth) schedule(static) if (n >= 1024 && nth > 1))
    for (int blk = 0; blk < nb; ++blk) {
        const int lo = blk * B;
        const int hi = std::min(lo + B, n);
        double acc = 0.0;
        for (int i = lo; i < hi; ++i) {
            acc += a[i] * b[i];
        }
        block_buf[static_cast<std::size_t>(blk)] = acc;
    }

    double total = 0.0;
    for (int blk = 0; blk < nb; ++blk) {
        total += block_buf[static_cast<std::size_t>(blk)];
    }
    return total;
}

// Deterministic preconditioned conjugate gradient solver for SPD systems A * x = rhs.
// Zero per-solve heap allocations once ws.ensure(n) has been sized.
template <typename MatVecFn, typename PrecondFn>
inline PcgResult pcg_solve(
    int n,
    const double *rhs,
    double *x,
    MatVecFn &&matvec,
    PrecondFn &&precond,
    PcgWorkspace &ws,
    const PcgConfig &cfg = PcgConfig{},
    int nth = 1,
    bool zero_init = true
) {
    PcgResult res{};
    if (n <= 0) {
        res.converged = true;
        return res;
    }

    ws.ensure(n);
    double *r = ws.r.data();
    double *z = ws.z.data();
    double *p = ws.p.data();
    double *Ap = ws.Ap.data();

    if (zero_init) {
        std::fill_n(x, n, 0.0);
        std::copy_n(rhs, n, r);
    } else {
        bool all_zero = true;
        for (int i = 0; i < n; ++i) {
            if (x[i] != 0.0) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) {
            std::copy_n(rhs, n, r);
        } else {
            matvec(x, Ap);
            for (int i = 0; i < n; ++i) {
                r[i] = rhs[i] - Ap[i];
            }
        }
    }

    const double norm_rhs_sq = fast_det_dot(n, rhs, rhs, ws.block_buf, nth);
    const double norm_rhs = std::sqrt(std::max(0.0, norm_rhs_sq));
    double norm_r = std::sqrt(std::max(0.0, fast_det_dot(n, r, r, ws.block_buf, nth)));
    if (!std::isfinite(norm_rhs) || !std::isfinite(norm_r)) {
        res.rel_res = norm_r;
        res.converged = false;
        return res;
    }

    const double tol = std::max(cfg.atol, cfg.rtol * norm_rhs);
    res.rel_res = (norm_rhs > 0.0) ? (norm_r / norm_rhs) : norm_r;
    if (norm_r <= tol) {
        res.converged = true;
        return res;
    }

    precond(r, z);
    std::copy_n(z, n, p);
    double rz = fast_det_dot(n, r, z, ws.block_buf, nth);
    if (!std::isfinite(rz) || rz <= 0.0) {
        res.converged = false;
        return res;
    }

    const int max_it = std::max(1, cfg.max_iter);
    for (int iter = 1; iter <= max_it; ++iter) {
        res.iters = iter;
        matvec(p, Ap);
        const double pAp = fast_det_dot(n, p, Ap, ws.block_buf, nth);
        if (!std::isfinite(pAp) || pAp <= 0.0) {
            res.converged = false;
            return res;
        }
        const double alpha = rz / pAp;

        FHL_OMP_FOR(num_threads(nth) schedule(static) if (n >= 4096 && nth > 1))
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        norm_r = std::sqrt(std::max(0.0, fast_det_dot(n, r, r, ws.block_buf, nth)));
        res.rel_res = (norm_rhs > 0.0) ? (norm_r / norm_rhs) : norm_r;
        if (!std::isfinite(norm_r)) {
            res.converged = false;
            return res;
        }
        if (norm_r <= tol) {
            res.converged = true;
            return res;
        }

        precond(r, z);
        const double rz_new = fast_det_dot(n, r, z, ws.block_buf, nth);
        if (!std::isfinite(rz_new) || rz_new <= 0.0) {
            res.converged = false;
            return res;
        }
        const double beta = rz_new / rz;
        FHL_OMP_FOR(num_threads(nth) schedule(static) if (n >= 4096 && nth > 1))
        for (int i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    return res;
}

// Deterministic multi-RHS PCG solver (column-major n x nrhs matrices).
template <typename MatVecFn, typename PrecondFn>
inline PcgResult block_pcg_solve(
    int n,
    int nrhs,
    const double *rhs_colmajor,
    double *x_colmajor,
    MatVecFn &&matvec,
    PrecondFn &&precond,
    PcgWorkspace &ws,
    const PcgConfig &cfg = PcgConfig{},
    int nth = 1,
    bool zero_init = true
) {
    PcgResult summary{};
    summary.converged = true;
    if (n <= 0 || nrhs <= 0) return summary;

    ws.ensure(n);
    for (int col = 0; col < nrhs; ++col) {
        const std::size_t off = static_cast<std::size_t>(col) * static_cast<std::size_t>(n);
        PcgResult cr = pcg_solve(
            n,
            rhs_colmajor + off,
            x_colmajor + off,
            matvec,
            precond,
            ws,
            cfg,
            nth,
            zero_init
        );
        if (cr.iters > summary.iters) summary.iters = cr.iters;
        if (cr.rel_res > summary.rel_res) summary.rel_res = cr.rel_res;
        if (!cr.converged) summary.converged = false;
    }
    return summary;
}

} // namespace fhl
