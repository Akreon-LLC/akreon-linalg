/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/linalg/assert.hpp"
#include "akreon/linalg/numerical_config.hpp"
#include "akreon/linalg/linalg_util.hpp"
#include "akreon/linalg/vector/householder.hpp"

namespace linalg {
/**
 * @brief Factors A = Q R using Householder reflections.
 *
 * Successive reflections eliminate each column below its diagonal. The upper
 * triangle stores R; reflector tails and coefficients reconstruct the full
 * orthogonal or unitary Q. For wide matrices, factor A^* to obtain an LQ form.
 *
 * @tparam Mat Input matrix type with at least as many rows as columns.
 */
template <MatrixContainer Mat>
struct QR {
  // @brief alias for underlying type
  using T = matrix_scalar_t<Mat>;
  using ScalarT = real_type_t<T>;

  // @brief get rows and cols from matrix type
  static constexpr std::size_t Rows = mat_rows_v<Mat>;
  static constexpr std::size_t Cols = mat_cols_v<Mat>;

  static_assert(Rows >= Cols && Rows > 0,
                "QR Factorization requires [square | overdetermined] system");

  /**
   * @brief Factor A using Householder reflections.
   *
   * @param[in] A Input matrix with Rows >= Cols.
   */
  constexpr QR(const Mat& A) { solve_householder(A); }

  /**
   * @brief Factor A with an explicit solve configuration.
   *
   * @param[in] A Input matrix with Rows >= Cols.
   * @param[in] config_in Factorization settings and triangular pivot floor.
   */
  constexpr QR(const Mat& A, const config::FactorConfig<ScalarT>& config_in)
      : config(config_in) {
    solve_householder(A);
  }

  /**
   * @brief Reconstruct the full orthogonal or unitary factor.
   *
   * @return Matrix<T, Rows, Rows> containing Q in A = Q R.
   */
  constexpr auto Q() const { return get_unitary_matrix(); }

  /**
   * @brief Extract the upper-trapezoidal factor.
   *
   * @return Matrix<T, Rows, Cols> containing R in A = Q R.
   */
  constexpr auto R() const { return get_upper_right_triangular_matrix(H); }

  /**
   * @brief Estimate rank from the diagonal of R.
   *
   * @param[in] tol Absolute threshold for counting nonzero diagonal entries.
   * @return Number of diagonal magnitudes greater than tol (std::size_t).
   */
  constexpr auto rank(ScalarT tol = 1e-6) const {
    const auto LT = R();
    const std::size_t mn = std::min(Rows, Cols);
    std::size_t rank = 0;
    for (std::size_t i = 0; i < mn; ++i)
      if (L2<Vector<T, 1>>()(Vector<T, 1>{LT(i, i)}) > tol) rank += 1;
    return rank;
  }

  /**
   * @brief Solve A x = b in the least-squares sense.
   *
   * Project c = Q^* b, then back-substitute through the leading block of R.
   *
   * @param[in] b Right-hand side with Rows entries.
   * @return Tuple (Vector<T, Cols> x, NumericalEvent event).
   */
  [[nodiscard("Check the numerical event before using the solution")]]
  constexpr auto solve(const Vector<T, Rows>& b) const {
    Vector<T, Rows> c;

    const auto U = Q();
    const auto LT = R();

    if constexpr (Complex<T>) c = conjugate_transpose(U) * b;
    else c = transpose(U) * b;

    return back_solve(LT, c);
  }

private:
  /**
   * @brief Apply the Householder reflector I - beta(J) v v^* from the left.
   *
   * Compute the projection before overwriting the trailing block. During
   * Q reconstruction, columns before J are still identity columns and
   * remain unchanged by this reflector.
   *
   * @tparam J First row and column of the active block.
   * @tparam Target Packed factor matrix or square matrix used to form Q.
   * @param[in,out] A Matrix whose trailing block receives the reflection.
   * @param[in] v Reflector vector of length Rows - J with leading entry one.
   */
  template <std::size_t J, class Target>
  constexpr void reflect(Target& A, const Vector<T, Rows - J>& v) const {
    constexpr auto width = mat_cols_v<Target> - J;
    Vector<T, width> projection{};
    for (std::size_t i = J; i < Rows; ++i) {
      T value = v(i - J);
      if constexpr (Complex<T>) value = std::conj(value);
      for (std::size_t c = 0; c < width; ++c)
        projection(c) += value * A(i, J + c);
    }
    for (std::size_t i = J; i < Rows; ++i) {
      const T scale = beta(J) * v(i - J);
      for (std::size_t c = 0; c < width; ++c) {
        // Round the outer product before subtraction, as in the block update.
        const T correction = scale * projection(c);
        A(i, J + c) = A(i, J + c) - correction;
      }
    }
  }

  /**
   * @brief Reduce A to R and pack its Householder reflectors.
   *
   * @param[in] A Input matrix copied into packed factor storage.
   */
  constexpr void solve_householder(const Mat& A) {
    H = A;
    constexpr_for<0, Cols>(
        [&]<std::size_t j>(std::integral_constant<std::size_t, j>) {
          Vector<T, Rows - j> column;
          for (std::size_t i = j; i < Rows; ++i) column(i - j) = H(i, j);
          const auto q = HouseholderVector(column);
          beta(j) = q.beta;
          reflect<j>(H, q.v);

          // Store the reflector tail in the eliminated entries; v(0) is
          // implicit.
          for (std::size_t k = j + 1, a = 1; k < Rows; ++k, ++a)
            H(k, j) = q.v(a);
        });
  }

  /**
   * @brief Reconstruct Q by applying packed reflectors in reverse order.
   *
   * @return Matrix<T, Rows, Rows> containing the full factor Q.
   */
  constexpr auto get_unitary_matrix() const {
    auto U = make_identity<T, Rows>();
    constexpr_for<0, Cols>(
        [&]<std::size_t jj>(std::integral_constant<std::size_t, jj>) {
          const std::size_t j = Cols - jj - 1;
          Vector<T, Rows - j> v;
          v(0) = T(1);
          for (std::size_t i = j + 1, a = 1; i < Rows; ++i, ++a) v(a) = H(i, j);

          reflect<j>(U, v);
        });
    return U;
  }

  /**
   * @brief Back-substitute through the leading triangular block of R.
   *
   * @param[in] R Upper-trapezoidal factor.
   * @param[in] rhs Projected right-hand side; uses the first Cols entries.
   * @return Tuple (Vector<T, Cols> x, NumericalEvent event).
   */
  constexpr auto back_solve(const Matrix<T, Rows, Cols>& R,
                            const Vector<T, Rows>& rhs) const {
    Vector<T, Cols> x;
    constexpr auto mn = std::min(Rows, Cols);
    linalg::NumericalEvent event{linalg::NumericalEvent::NONE};
    for (int i = static_cast<int>(mn) - 1; i >= 0; --i) {
      T sum = 0;
      for (std::size_t j = i + 1; j < Cols; ++j) sum += (R(i, j) * x(j));

      AK_ASSERT(R(i, i) != T(0) &&
                "QR back_solve requires non-zero diagonal in R");
      // Floor a small pivot while preserving its sign or complex phase.
      T d = R(i, i);
      ScalarT mag = constexpr_abs(d);
      if (mag <= config.floor_eps) {
        d = (mag > ScalarT(0)) ? d * config.floor_eps / mag
                               : T(config.floor_eps);
        event = linalg::NumericalEvent::NEAR_SINGULAR_TRIANGULAR_SOLVE;
      }
      x(i) = (rhs(i) - sum) / d;
    }
    return std::tuple{x, event};
  }

  /** @brief QR decomposition for matrix input A */
  Mat H; ///< R in the upper triangle; packed reflector tails below it.
  Vector<T, Rows> beta;                 ///< beta scalars
  config::FactorConfig<ScalarT> config; ///< Factor config
};

} // namespace linalg
