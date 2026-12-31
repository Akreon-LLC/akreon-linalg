/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <concepts>
#include <tuple>
#include "akreon/linalg/numerical_config.hpp"
#include "akreon/linalg/vector/vector.hpp"

#include "akreon/linalg/matrix/structured_matrix.hpp"

namespace linalg {

/// A real factorization that solves a vector system and reports its status.
template <class F>
concept FactorSolver = requires(const F& factor,
                                const Vector<typename F::T, F::N>& b) {
  requires Real<typename F::T>;
  { factor.is_valid() } -> std::same_as<bool>;
  {
    factor.solve(b)
  } -> std::same_as<std::tuple<Vector<typename F::T, F::N>, NumericalEvent>>;
};

/// @brief forward declaration of hessenberg matrix
template <SquareMatrix Mat>
struct Hessenberg;

/// @brief forward declaration of LDL^T factorization
template <SquareMatrix Mat>
  requires RealMatrix<Mat>
struct LDL;

/// @brief forward declaration of cholesky
template <SquareMatrix Mat>
  requires RealMatrix<Mat> && WritableMatrix<std::remove_cvref_t<Mat>>
struct Cholesky;

/// @brief mat type traits definition for hessenberg matrices
template <SquareMatrix Mat>
struct mat_traits<Hessenberg<Mat>> {
  using value_type = matrix_scalar_t<Mat>;
  static constexpr std::size_t ROWS = mat_rows_v<Mat>;
  static constexpr std::size_t COLS = mat_cols_v<Mat>;
  using MatT = Mat;
};

/// @brief mat type traits definition for LDL
template <SquareMatrix Mat>
struct mat_traits<LDL<Mat>> {
  using value_type = matrix_scalar_t<Mat>;
  static constexpr std::size_t ROWS = mat_rows_v<Mat>;
  static constexpr std::size_t COLS = mat_cols_v<Mat>;
  using MatT = Mat;
};

/// @brief mat type traits definition for Cholesky
template <SquareMatrix Mat>
struct mat_traits<Cholesky<Mat>> {
  using value_type = matrix_scalar_t<Mat>;
  static constexpr std::size_t ROWS = mat_rows_v<Mat>;
  static constexpr std::size_t COLS = mat_cols_v<Mat>;
  using MatT = Mat;
};

/// @brief vec type traits for hessenberg matrices
template <SquareMatrix Mat>
struct vector_traits<Hessenberg<Mat>> {
  using element_type = matrix_scalar_t<Mat>;
  static constexpr std::size_t N = mat_rows_v<Mat>;
  static constexpr std::size_t dim = N * N;
  using Vec = Vector<element_type, N>;
};

/// @brief vec type traits for LDL matrices
template <SquareMatrix Mat>
struct vector_traits<LDL<Mat>> {
  using element_type = matrix_scalar_t<Mat>;
  static constexpr std::size_t N = mat_rows_v<Mat>;
  static constexpr std::size_t dim = N * (N + 1) / 2;
  using Vec = Vector<element_type, N>;
};

/// @brief vec type traits for cholesky matrices
template <SquareMatrix Mat>
struct vector_traits<Cholesky<Mat>> {
  using element_type = matrix_scalar_t<Mat>;
  static constexpr std::size_t N = mat_rows_v<Mat>;
  static constexpr std::size_t dim = N * (N + 1) / 2;
  using Vec = Vector<element_type, N>;
};

} // namespace linalg
