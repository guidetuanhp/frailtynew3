#pragma once

#include "fhl_omp_compat.h"
#include "fhl_eigen.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef R_NO_REMAP
#  define R_NO_REMAP
#endif
#ifndef R_NO_REMAP_RMATH
#  define R_NO_REMAP_RMATH
#endif
#ifndef STRICT_R_HEADERS
#  define STRICT_R_HEADERS
#endif

#include <Rconfig.h>
#include <R.h>
#include <Rinternals.h>
#include <Rmath.h>
#include <R_ext/Utils.h>

namespace fhl {

inline std::size_t checked_mul_size(std::size_t a, std::size_t b, const char *ctx) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("size_t multiplication overflow in ") + ctx);
    }
    return a * b;
}

inline std::size_t checked_mul3_size(std::size_t a, std::size_t b, std::size_t c, const char *ctx) {
    return checked_mul_size(checked_mul_size(a, b, ctx), c, ctx);
}

// 106-bit IEEE-754 compensated accumulator using Knuth's TwoSum (portable across x86-64 & ARM64).
struct DoubleDouble {
    double hi = 0.0;
    double lo = 0.0;

    static inline void two_sum(double a, double b, double &s, double &e) noexcept {
        s = a + b;
        double v = s - a;
        e = (a - (s - v)) + (b - v);
    }

    inline void add(double x) noexcept {
        double s = 0.0, e = 0.0;
        two_sum(hi, x, s, e);
        double t = 0.0, e2 = 0.0;
        two_sum(s, lo + e, t, e2);
        hi = t;
        lo = e2;
    }

    inline void add(const DoubleDouble &other) noexcept {
        double s1 = 0.0, e1 = 0.0;
        double s2 = 0.0, e2 = 0.0;
        two_sum(hi, other.hi, s1, e1);
        two_sum(lo, other.lo, s2, e2);
        e1 += s2;
        two_sum(s1, e1, s1, e1);
        e1 += e2;
        two_sum(s1, e1, hi, lo);
    }

    inline void sub(const DoubleDouble &other) noexcept {
        add(DoubleDouble{-other.hi, -other.lo});
    }

    inline double to_double() const noexcept {
        return hi + lo;
    }

    inline DoubleDouble operator+(const DoubleDouble &other) const noexcept {
        DoubleDouble res = *this;
        res.add(other);
        return res;
    }

    inline DoubleDouble operator-(const DoubleDouble &other) const noexcept {
        DoubleDouble res = *this;
        res.sub(other);
        return res;
    }

    inline DoubleDouble operator-() const noexcept {
        return DoubleDouble{-hi, -lo};
    }

    static inline DoubleDouble mul(const DoubleDouble &a, const DoubleDouble &b) noexcept {
        const double p = a.hi * b.hi;
        double e = std::fma(a.hi, b.hi, -p);
        e += a.hi * b.lo + a.lo * b.hi;
        double rhi = 0.0, rlo = 0.0;
        two_sum(p, e, rhi, rlo);
        return DoubleDouble{rhi, rlo};
    }

    static inline DoubleDouble mul_d(const DoubleDouble &a, double b) noexcept {
        const double p = a.hi * b;
        double e = std::fma(a.hi, b, -p);
        e += a.lo * b;
        double rhi = 0.0, rlo = 0.0;
        two_sum(p, e, rhi, rlo);
        return DoubleDouble{rhi, rlo};
    }

    static inline DoubleDouble div(const DoubleDouble &a, const DoubleDouble &b) noexcept {
        const double q1 = a.hi / b.hi;
        DoubleDouble r = a - mul_d(b, q1);
        const double q2 = r.hi / b.hi;
        r = r - mul_d(b, q2);
        const double q3 = r.hi / b.hi;
        return DoubleDouble{q1, 0.0} + DoubleDouble{q2, 0.0} + DoubleDouble{q3, 0.0};
    }

    static inline DoubleDouble sqrt(const DoubleDouble &a) noexcept {
        if (a.hi <= 0.0) return DoubleDouble{0.0, 0.0};
        const double x = std::sqrt(a.hi);
        const DoubleDouble r1 = a - mul_d(DoubleDouble{x, 0.0}, x);
        const DoubleDouble cur = DoubleDouble{x, 0.0} + DoubleDouble{r1.hi / (2.0 * x), 0.0};
        const DoubleDouble r2 = a - mul(cur, cur);
        return cur + DoubleDouble{r2.hi / (2.0 * cur.hi), 0.0};
    }
};

// Preallocated workspace for zero-malloc O(n + m) risk_forward / risk_backward sweeps.
struct RiskWorkspace {
    std::vector<DoubleDouble> cs;
    std::vector<DoubleDouble> ends;
    std::vector<DoubleDouble> starts;
    std::vector<double> buf;

    void ensure(int m, int n = 0) {
        const std::size_t sm = static_cast<std::size_t>(std::max(0, m)) + 1;
        const std::size_t sb = static_cast<std::size_t>(std::max({0, m + 1, n}));
        if (cs.size() < sm) cs.resize(sm);
        if (ends.size() < sm) ends.resize(sm);
        if (starts.size() < sm) starts.resize(sm);
        if (buf.size() < sb) buf.resize(sb);
    }

    void zero_backward(int m) {
        const std::size_t sm = static_cast<std::size_t>(std::max(0, m)) + 1;
        std::fill_n(ends.begin(), sm, DoubleDouble{});
        std::fill_n(starts.begin(), sm, DoubleDouble{});
    }
};

namespace detail {
inline int parse_omp_pos_int(const char *s) noexcept {
    if (s == nullptr || s[0] == '\0') return 0;
    errno = 0;
    char *end = nullptr;
    const long val = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || val < 1L) return 0;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0' && *end != ',') return 0;
    if (val > static_cast<long>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return static_cast<int>(val);
}
} // namespace detail

// CRAN-safe thread count: honors OMP_THREAD_LIMIT and OMP_NUM_THREADS, else min(2, max_threads).
inline int fhl_omp_threads() noexcept {
#ifdef _OPENMP
    if (omp_in_parallel()) return 1;
    const int limit = detail::parse_omp_pos_int(std::getenv("OMP_THREAD_LIMIT"));
    const int n_env = detail::parse_omp_pos_int(std::getenv("OMP_NUM_THREADS"));
    int max_t = omp_get_max_threads();
    if (max_t < 1) max_t = 1;
    int threads = 1;
    if (n_env >= 1) {
        threads = std::min(n_env, max_t);
    } else {
        const int procs = omp_get_num_procs();
        const int def = (procs >= 2) ? 2 : 1;
        threads = std::min(def, max_t);
    }
    if (limit >= 1 && threads > limit) {
        threads = limit;
    }
    return (threads >= 1) ? threads : 1;
#else
    return 1;
#endif
}

[[noreturn]] inline void throw_error(const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    buf[sizeof(buf) - 1] = '\0';
    throw std::runtime_error(buf);
}

class ProtectGuard {
    int n_ = 0;

public:
    ProtectGuard() noexcept = default;
    ~ProtectGuard() noexcept {
        if (n_ > 0) UNPROTECT(n_);
    }
    ProtectGuard(const ProtectGuard &) = delete;
    ProtectGuard &operator=(const ProtectGuard &) = delete;

    SEXP protect(SEXP x) noexcept {
        PROTECT(x);
        ++n_;
        return x;
    }

    void release() noexcept {
        if (n_ > 0) {
            UNPROTECT(n_);
            n_ = 0;
        }
    }
};

struct UserInterrupt : public std::exception {
    const char *what() const noexcept override { return "User interrupt"; }
};

namespace detail {
inline void check_interrupt_cb(void *) {
    R_CheckUserInterrupt();
}
} // namespace detail

// Must be called strictly outside OpenMP parallel regions.
inline void check_interrupt() {
    if (!R_ToplevelExec(detail::check_interrupt_cb, nullptr)) {
        throw UserInterrupt();
    }
}

inline bool fhl_option_full_matrix() noexcept {
    SEXP opt = Rf_GetOption1(Rf_install("frailtyHL.full_matrix"));
    return TYPEOF(opt) == LGLSXP && Rf_length(opt) == 1 && LOGICAL(opt)[0] == 1;
}

template <typename Fn>
inline SEXP fhl_guard_call(Fn &&fn) {
    enum class Outcome { Ok, Interrupt, Error };
    Outcome outcome = Outcome::Ok;
    char err_msg[512];
    err_msg[0] = '\0';
    SEXP result = R_NilValue;
    try {
        result = fn();
    } catch (const UserInterrupt &) {
        outcome = Outcome::Interrupt;
    } catch (const std::exception &e) {
        outcome = Outcome::Error;
        const char *w = e.what();
        std::snprintf(err_msg, sizeof(err_msg), "%s", w ? w : "C++ exception in frailtyHL");
    } catch (...) {
        outcome = Outcome::Error;
        std::snprintf(err_msg, sizeof(err_msg), "%s", "Unknown C++ exception in frailtyHL");
    }
    if (outcome == Outcome::Interrupt) {
        R_CheckUserInterrupt();
        Rf_error("User interrupt");
    }
    if (outcome == Outcome::Error) {
        Rf_error("%s", err_msg);
    }
    return result;
}

} // namespace fhl
