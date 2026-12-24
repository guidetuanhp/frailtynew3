#pragma once
#define FHL_OMP_COMPAT_H

#ifdef _OPENMP
#  include <omp.h>
#  define FHL_PRAGMA_IMPL(x) _Pragma(#x)
#  define FHL_OMP_PARALLEL(...) FHL_PRAGMA_IMPL(omp parallel __VA_ARGS__)
#  define FHL_OMP_FOR(...) FHL_PRAGMA_IMPL(omp parallel for __VA_ARGS__)
#  define FHL_OMP_FOR_IN(...) FHL_PRAGMA_IMPL(omp for __VA_ARGS__)
#else
inline int omp_get_thread_num() noexcept { return 0; }
inline int omp_get_num_threads() noexcept { return 1; }
inline int omp_get_max_threads() noexcept { return 1; }
inline int omp_get_num_procs() noexcept { return 1; }
inline int omp_in_parallel() noexcept { return 0; }
inline void omp_set_num_threads(int) noexcept {}
#  define FHL_OMP_PARALLEL(...)
#  define FHL_OMP_FOR(...)
#  define FHL_OMP_FOR_IN(...)
#endif
