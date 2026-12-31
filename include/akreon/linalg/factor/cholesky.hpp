/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "factor_traits.hpp"
#include "akreon/linalg/assert.hpp"
#include "akreon/linalg/linalg_util.hpp"
#include "akreon/linalg/operator/symmetric_operator.hpp"

namespace linalg {

/**
 * @brief Factors a real positive-definite matrix as A = G G^T.
 *
 * @tparam Mat Real square matrix type.
 */
template <SquareMatrix Mat>
  requires RealMatrix<Mat> && WritableMatrix<std::remove_cvref_t<Mat>>
struct Cholesky : SymmetricOperator<Mat> {
  /// @brief alias for symmetric operators
  using SymmetricBase = SymmetricOperator<Mat>;
  using typename SymmetricBase::ComplexT;
  using typename SymmetricBase::ScalarT;
  using typename SymmetricBase::T;

  /// @brief helpers for symmetric matrix
  using SymmetricBase::DIM;
  using SymmetricBase::N;

  static_assert(N > 1, "GG^T requires as least 2x2 matrix");

  /**
   * @brief Factor A as G G^T using Cholesky column updates.
   *
   * @param[in] A Real symmetric positive-definite input matrix.
   */
  constexpr explicit Cholesky(const Mat& A) : SymmetricBase(A) { factor(A); }

  /**
   * @brief Compute Cholesky factors with explicit settings.
   *
   * @param[in] A Real symmetric positive-definite input matrix.
   * @param[in] config_in Factorization settings and definiteness tolerance.
   */
  constexpr explicit Cholesky(const Mat& A,
                              const config::FactorConfig<T>& config_in)
      : SymmetricBase(A), config(config_in) {
    factor(A);
  }

  /**
   * @brief Reconstruct the lower-triangular Cholesky factor.
   *
   * @return Matrix<T, N, N> containing G such that A = G G^T.
   */
  constexpr auto G() const { return make_lower_triangle<Mat>(G_vec); }

private:
  /**
   * @brief Compute and pack the lower Cholesky factor.
   *
   * @param[in] A Positive-definite input matrix copied for column updates.
   */
  constexpr void factor(Mat A) {
    // The completed columns of G occupy the lower triangle of A.
    auto update = [&]<std::size_t j = 0>(this auto&& self) -> void {
      for (std::size_t i = j; i < SymmetricBase::N; ++i) {
        T sum{};
        for (std::size_t k = 0; k < j; ++k) sum += A(i, k) * A(j, k);
        A(i, j) -= sum;
      }
      const T scale = T(1) / constexpr_sqrt_safe(A(j, j));
      for (std::size_t i = j; i < SymmetricBase::N; ++i) A(i, j) *= scale;
      if constexpr (j + 1 < SymmetricBase::N) self.template operator()<j + 1>();
    };
    update();

    // Pack the completed lower factor, including its diagonal.
    G_vec = get_lower_triangle_with_diag(A);

    this->compute_definiteness(get_diag(A), config.tol);
  }

  /** @brief member vars */
  config::FactorConfig<T> config; ///< factor config
  Vector<T, DIM> G_vec;           ///< lower left triangle of chol
};

} // namespace linalg
