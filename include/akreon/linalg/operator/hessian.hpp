/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/linalg/linalg_util.hpp"

namespace linalg {

/**
 * @brief Apply a Hessian or its inverse as a linear operator.
 *
 * A pushforward maps a primal direction to a gradient change.
 * A pullback maps a gradient change back to a primal direction.
 * The caller supplies the matrix for the chosen direction.
 *
 * @tparam Mat Square matrix type.
 * @tparam Type Direction of the stored map.
 */
template <SquareMatrix Mat,
          DifferentialType Type = DifferentialType::PUSHFORWARD>
struct Hessian {
  using T = matrix_scalar_t<Mat>;
  static constexpr std::size_t N = mat_rows_v<Mat>;

  /// @brief alias to bring in vec
  using Vec = linalg::Vector<T, N>;

  /**
   * @brief Store the supplied map without inverting it.
   *
   * @param[in] A Hessian for PUSHFORWARD or inverse Hessian for PULLBACK.
   */
  constexpr explicit Hessian(const Mat& A) : H(A) {}

  /**
   * @brief Read a coefficient of the stored map.
   *
   * @param[in] i Row index in [0, N).
   * @param[in] j Column index in [0, N).
   * @return H(i, j).
   */
  constexpr auto operator()(std::size_t i, std::size_t j) const {
    return H(i, j);
  }

  /**
   * @brief Apply the stored map to each column of X.
   *
   * @tparam MatX Matrix with N rows.
   * @param[in] X Input directions.
   * @return H X.
   */
  template <MatrixContainer MatX>
    requires(N == mat_rows_v<MatX>)
  constexpr auto apply(const MatX& X) const {
    return H * X;
  }

  /**
   * @brief Apply the stored map to a vector.
   *
   * @param[in] x Input direction.
   * @return H x.
   */
  constexpr auto apply(const Vec& x) const { return H * x; }

  /**
   * @brief Scale the stored matrix.
   *
   * @param[in] a Scalar multiplier.
   * @return a H.
   */
  constexpr auto apply(const T& a) const { return a * H; }

  /**
   * @brief Return true for a pullback.
   */
  constexpr bool is_pullback() const {
    return Type == DifferentialType::PULLBACK;
  }

  Mat H; ///< Hessian or inverse Hessian.
};

} // namespace linalg
