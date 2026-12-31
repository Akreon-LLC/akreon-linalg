/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <functional>

#include "akreon/linalg/linalg_util.hpp"

namespace linalg {

/**
 * @brief Quadratic representation P(x) of a Jordan algebra.
 *
 * For L(x)y = x ∘ y, P(x) = 2L(x)² − L(x ∘ x).
 * If x is invertible, P(x)⁻¹ = P(x⁻¹).
 *
 * @tparam JxJ Square matrix defining the scalar type and dimension of J.
 * @tparam Circ Default-constructible Jordan product on J.
 */
template <SquareMatrix JxJ, typename Circ>
struct QuadraticRep {
  /// @brief extract type & sizes
  using T = matrix_scalar_t<JxJ>;
  static constexpr std::size_t N = mat_rows_v<JxJ>;
  using J = Vector<T, N>;

  /**
   * @brief Store x for repeated applications of P(x).
   *
   * @param[in] x_in Element of J.
   */
  constexpr explicit QuadraticRep(const J& x_in) : x(x_in) {}

  /**
   * @brief Apply the quadratic representation to y.
   *
   * @param[in] y Element of J.
   * @return 2 x ∘ (x ∘ y) − (x ∘ x) ∘ y.
   */
  constexpr auto apply(const J& y) const {
    const Circ circ;
    return T(2) * circ(x, circ(x, y)) - circ(circ(x, x), y);
  }

  /**
   * @brief Apply P(x) to each column of Y.
   *
   * @tparam MatX Matrix with N rows.
   * @param[in] Y Matrix with columns in J.
   *
   * @return P(x)Y
   */
  template <MatrixContainer MatX>
    requires(N == mat_rows_v<MatX>)
  constexpr auto apply(const MatX& Y) const {
    constexpr std::size_t Cols = mat_cols_v<MatX>;
    Matrix<T, N, Cols> result{};
    for (std::size_t j = 0; j < Cols; ++j) {
      const auto y_col = get_col(Y, j);
      const auto p_y_col = apply(y_col);
      for (std::size_t i = 0; i < N; ++i) result(i, j) = p_y_col(i);
    }
    return result;
  }

  J x; ///< Element defining P(x).
};

} // namespace linalg
