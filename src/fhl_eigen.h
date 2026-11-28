#pragma once

#ifndef EIGEN_DONT_PARALLELIZE
#  define EIGEN_DONT_PARALLELIZE
#endif

#if defined(__GNUC__) || defined(__clang__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wignored-attributes"
#  pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#  if !defined(__clang__)
#    pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#  endif
#endif
#include <Eigen/Dense>
#include <Eigen/Sparse>
#if defined(__GNUC__) || defined(__clang__)
#  pragma GCC diagnostic pop
#endif
