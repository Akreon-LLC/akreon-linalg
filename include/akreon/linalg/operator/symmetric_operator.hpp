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
 * @brief Retain the original symmetric operator separately from its factors.
 *
 * @tparam Mat Square matrix stored in its native structured layout or as
 * the unscaled lower triangle of a dense input.
 */
template <SquareMatrix Mat>
struct SymmetricOperator {
  using T = matrix_scalar_t<Mat>;
  using ScalarT = real_type_t<T>;
  using ComplexT = std::complex<ScalarT>;
  static constexpr std::size_t N = mat_rows_v<Mat>;

  /// @brief helpers to get DIM from mat
  static constexpr std::size_t DIM = (N * (N + 1)) / 2;

private:
  using Storage = std::conditional_t<SymmetricMatrixContainer<Mat>,
                                     std::remove_cvref_t<Mat>, Vector<T, DIM>>;
  Storage original;

  static constexpr Storage store(const Mat& a) {
    if constexpr (SymmetricMatrixContainer<Mat>) return a;
    else return get_lower_triangle_with_diag(a);
  }

public:
  /// Preserve the input coefficients for subsequent reads.
  constexpr explicit SymmetricOperator(const Mat& a) : original(store(a)) {}

  /// Read a coefficient in original matrix order.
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

  constexpr bool is_pd() const { return type == SymmetricOperatorType::PD; }
  constexpr bool is_nd() const { return type == SymmetricOperatorType::ND; }
  constexpr bool is_psd() const {
    return is_pd() || type == SymmetricOperatorType::PSD;
  }
  constexpr bool is_nsd() const {
    return is_nd() || type == SymmetricOperatorType::NSD;
  }
  constexpr bool is_ind() const { return type == SymmetricOperatorType::IND; }
  constexpr bool is_valid() const { return type != SymmetricOperatorType::INV; }

  /// Classify real eigenvalues or pivots. Values within tolerance count as
  /// zero.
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

  SymmetricOperatorType type = SymmetricOperatorType::INV;
};

} // namespace linalg
