/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/linalg/linalg_util.hpp"
#include "akreon/linalg/spectral/eig_decomp.hpp"
#include "akreon/linalg/operator/symmetric_operator.hpp"

namespace linalg {

/**
 * @brief Classify a symmetric or Hermitian matrix by its eigenvalues.
 *
 * @tparam Mat Square matrix type.
 */
template <SquareMatrix Mat>
struct SymmetricMatrix : SymmetricOperator<Mat> {
  /// @brief alias for symmetric matrix
  using SymmetricBase = SymmetricOperator<Mat>;
  using typename SymmetricBase::ComplexT;
  using typename SymmetricBase::ScalarT;
  using typename SymmetricBase::T;

  /// @brief helpers for symmetric matrix
  using SymmetricBase::DIM;
  using SymmetricBase::N;

  /**
   * @brief Check symmetry before computing the eigenvalues.
   *
   * The classification remains INV if the symmetry check fails or
   * the eigensolver does not converge.
   *
   * @param[in] A Matrix compared with its transpose or conjugate transpose
   * using the default tolerance of all_equal().
   * @param[in] tol Absolute zero tolerance for eigenvalue classification.
   */
  constexpr explicit SymmetricMatrix(const Mat& A, ScalarT tol = 1e-8)
      : SymmetricBase(A) {
    if constexpr (Real<T>) {
      if (!all_equal(A, transpose(A))) return;
    } else {
      if (!all_equal(A, conjugate_transpose(A))) return;
    }

    const auto eig = EigenDecomposition(A);
    if (eig.converged) this->compute_definiteness(eig.lambda, tol);
  }
};

} // namespace linalg
