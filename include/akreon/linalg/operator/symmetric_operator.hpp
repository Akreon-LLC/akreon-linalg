/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/linalg/linalg_util.hpp"
#include "akreon/linalg/matrix/structured_matrix.hpp"
#include "operator_traits.hpp"

namespace linalg {

/**
 * @brief Store the original coefficients and definiteness of a symmetric
 * or Hermitian operator.
 *
 * Structured matrices retain their native layout. Other inputs store
 * the unscaled lower triangle, including the diagonal. Factorizations
 * may reorder entries internally. Coefficient access preserves input order.
 *
 * @tparam Mat Square matrix type.
 */
template <SquareMatrix Mat>
struct SymmetricOperator {
  using T = matrix_scalar_t<Mat>;
  using ScalarT = real_type_t<T>;
  using ComplexT = std::complex<ScalarT>;
  static constexpr std::size_t N = mat_rows_v<Mat>;

  /// @brief Number of entries in the lower triangle including the diagonal.
  static constexpr std::size_t DIM = (N * (N + 1)) / 2;

private:
  using Storage = std::conditional_t<SymmetricMatrixContainer<Mat>,
                                     std::remove_cvref_t<Mat>, Vector<T, DIM>>;
  Storage original;

  /// @brief Copy structured storage or pack the lower triangle of a.
  static constexpr Storage store(const Mat& a) {
    if constexpr (SymmetricMatrixContainer<Mat>) return a;
    else return get_lower_triangle_with_diag(a);
  }

public:
  /**
   * @brief Store the input without checking symmetry or definiteness.
   *
   * @param[in] a Input matrix. The classification starts at INV.
   */
  constexpr explicit SymmetricOperator(const Mat& a) : original(store(a)) {}

  /**
   * @brief Read a coefficient in the original matrix order.
   *
   * @param[in] i Row index in [0, N).
   * @param[in] j Column index in [0, N).
   * @return Entry (i, j). For packed complex input, upper entries are
   * conjugates of the corresponding lower entries.
   */
  constexpr auto operator()(std::size_t i, std::size_t j) const {
    if constexpr (SymmetricMatrixContainer<Mat>) return original(i, j);
    else {
      const auto value = original(detail::packed_index<N>(i, j));
      if constexpr (Complex<T>) {
        if (i < j) return std::conj(value);
      }
      return value;
    }
  }

  /// @brief Return true if positive definite.
  constexpr bool is_pd() const { return type == SymmetricOperatorType::PD; }
  /// @brief Return true if negative definite.
  constexpr bool is_nd() const { return type == SymmetricOperatorType::ND; }
  /// @brief Return true if positive definite or positive semidefinite.
  constexpr bool is_psd() const {
    return is_pd() || type == SymmetricOperatorType::PSD;
  }
  /// @brief Return true if negative definite or negative semidefinite.
  constexpr bool is_nsd() const {
    return is_nd() || type == SymmetricOperatorType::NSD;
  }
  /// @brief Return true if indefinite.
  constexpr bool is_ind() const { return type == SymmetricOperatorType::IND; }
  /// @brief Return true if classified with a type other than INV.
  constexpr bool is_valid() const { return type != SymmetricOperatorType::INV; }

  /**
   * @brief Classify definiteness from the signs of eigenvalues or pivots.
   *
   * Both signs give IND even when zeros are present. With one sign,
   * a zero makes the classification semidefinite. All zeros give PSD.
   *
   * @tparam DiagT Real or complex scalar type.
   * @param[in] diag Eigenvalues or pivots. Only real parts are used.
   * @param[in] tol Nonnegative absolute tolerance. Values in [-tol, tol]
   * count as zero.
   */
  template <typename DiagT>
  constexpr void compute_definiteness(const Vector<DiagT, N>& diag,
                                      const ScalarT& tol) {
    bool positive = false;
    bool negative = false;
    bool zero = false;
    auto classify = [&](const auto& value) {
      if (value > tol) positive = true;
      else if (value < -tol) negative = true;
      else zero = true;
    };
    for (const auto& d : diag) {
      if constexpr (is_complex_v<DiagT>) classify(d.real());
      else classify(d);
    }

    if (positive && negative) type = SymmetricOperatorType::IND;
    else if (negative)
      type = zero ? SymmetricOperatorType::NSD : SymmetricOperatorType::ND;
    // Preserve the PSD classification of the all-zero matrix.
    else type = zero ? SymmetricOperatorType::PSD : SymmetricOperatorType::PD;
  }

  /// @brief Current classification, or INV if unavailable.
  SymmetricOperatorType type = SymmetricOperatorType::INV;
};

} // namespace linalg
