/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cmath>
#include <limits>

#include "factor_traits.hpp"
#include "akreon/linalg/assert.hpp"
#include "akreon/linalg/linalg_util.hpp"
#include "akreon/linalg/operator/symmetric_operator.hpp"
#include "akreon/linalg/matrix/arrowhead_matrix.hpp"
#include "akreon/linalg/matrix/banded_matrix.hpp"
#include "akreon/linalg/matrix/block_diagonal_matrix.hpp"

namespace linalg {

/**
 * @brief Factor a real symmetric matrix without numerical pivoting.
 *
 * The factors satisfy P A P^T = L D L^T, where (P x)(i) = x(permutation(i)).
 * L has a unit diagonal. Each D(j,j) is the pivot after eliminating columns
 * 0 through j-1. L() and D() expose elimination order, while operator()(i,j)
 * reads the original A and solve() accepts and returns vectors in input order.
 *
 * Only arrowheads change order. Eliminating local blocks first keeps them
 * independent as the shared Schur complement forms. This fixed order can
 * encounter a zero pivot even for an invertible matrix. Regularization is
 * up to the caller. Check is_valid() before inspecting L(), D() or det().
 *
 * @tparam Mat Square symmetric matrix type.
 */
template <SquareMatrix Mat>
  requires RealMatrix<Mat>
struct LDL : SymmetricOperator<Mat> {
  using SymmetricBase = SymmetricOperator<Mat>;
  using typename SymmetricBase::ComplexT;
  using typename SymmetricBase::ScalarT;
  using typename SymmetricBase::T;

  using SymmetricBase::DIM;
  using SymmetricBase::N;

  /// Owning input type, including when Mat is a const reference.
  using Input = std::remove_cvref_t<Mat>;
  /// Structured inputs retain their native layout during elimination.
  static constexpr bool structured = SymmetricMatrixContainer<Input>;

  /**
   * @brief Map a factor coordinate to the original input order.
   *
   * @param[in] i Row or column of L or D in [0, N).
   * @return Corresponding index in A, b and x.
   */
  static constexpr std::size_t permutation(std::size_t i) {
    if constexpr (structured) return detail::original_index<Input>(i);
    else return i;
  }
  static_assert(structured || N > 1, "LDL^T requires at least a 2x2 matrix");

  /**
   * @brief Factor the input in the order given by permutation().
   *
   * @param[in] A Square symmetric input matrix.
   */
  constexpr explicit LDL(const Mat& A) : SymmetricBase(A) { factor(A); }

  /**
   * @brief Factor a symmetric matrix with explicit pivot tolerance.
   *
   * @param[in] A Square symmetric input matrix.
   * @param[in] config_in Only tol is used. It sets an absolute lower bound
   * on the magnitude of each pivot in D.
   */
  constexpr explicit LDL(const Mat& A, const config::FactorConfig<T>& config_in)
      : SymmetricBase(A), config(config_in) {
    factor(A);
  }

  /**
   * @brief Reconstruct the diagonal factor.
   *
   * @return Matrix<T, N, N> containing D in elimination order.
   */
  constexpr auto D() const { return make_diag(pivots()); }

  /**
   * @brief Reconstruct the unit lower-triangular factor.
   *
   * @return Matrix<T, N, N> containing L in elimination order.
   */
  constexpr auto L() const {
    Matrix<T, N, N> lower{};
    for (std::size_t j = 0; j < N; ++j) {
      lower(j, j) = 1;
      for (auto i = next_row(j, j); i < N; i = next_row(j, i))
        lower(i, j) = factor_entry(i, j);
    }
    return lower;
  }

  /**
   * @brief Solve A x = b using the stored LDL^T factors.
   *
   * For P A P^T = L D L^T, permutation(j) selects the input coordinate
   * for row j of P. All three stages reuse one vector in input order.
   * Indefinite factors return a usable solution with the nonfatal
   * INDEFINITE_FACTORIZATION event. An invalid factorization returns
   * FACTORIZATION_FAILED. Dense solves also assert validity when assertions
   * are enabled, so check is_valid() before solving.
   * A nonfinite result returns a zero vector and fatal NONFINITE_SOLUTION.
   *
   * @param[in] b Right-hand side with N entries.
   * @return Tuple (Vector<T, N> x, NumericalEvent event).
   */
  [[nodiscard("Check the numerical event before using the solution")]]
  constexpr auto solve(const Vector<T, N>& b) const {
    if constexpr (!structured) {
      AK_ASSERT(this->is_valid() &&
                "LDL::solve requires a valid factorization (non-singular)");
    }
    if (!this->is_valid())
      return std::tuple(Vector<T, N>{}, NumericalEvent::FACTORIZATION_FAILED);

    auto x = b;
    forward_solve(x);
    diag_solve(x);
    back_solve(x);
    for (const auto& value : x)
      if (!std::isfinite(value))
        return std::tuple(Vector<T, N>{}, NumericalEvent::NONFINITE_SOLUTION);
    return std::tuple(x, success_event());
  }

  /**
   * @brief Compute the determinant from the diagonal pivots.
   *
   * @return Scalar T equal to the product of the entries of D.
   */
  constexpr T det() const {
    T res{1};
    for (std::size_t j = 0; j < N; ++j) res *= factor_entry(j, j);
    return res;
  }

  /**
   * @brief Solve A X = Y, processing multiple right-hand sides together.
   *
   * Each column follows the same validity and event rules as solve().
   * INDEFINITE_FACTORIZATION leaves the solution usable.
   * NONFINITE_SOLUTION discards all columns and returns a zero matrix.
   *
   * @tparam MatIn Matrix type sharing the factorization scalar type.
   * @param[in] Y Right-hand-side matrix with N rows.
   * @return Tuple (solution matrix X, NumericalEvent event); X = A^-1 Y on
   * success.
   */
  template <linalg::MatrixContainer MatIn>
    requires(std::same_as<linalg::matrix_scalar_t<MatIn>, T> &&
             mat_rows_v<MatIn> == N)
  [[nodiscard("Check the numerical event before using the solution")]]
  constexpr auto apply(const MatIn& Y) const {
    constexpr std::size_t YRows = linalg::mat_rows_v<MatIn>;
    constexpr std::size_t YCols = linalg::mat_cols_v<MatIn>;

    linalg::Matrix<T, N, YCols> A_inv_Y{};
    if constexpr (structured) {
      if (!this->is_valid())
        return std::tuple(A_inv_Y, NumericalEvent::FACTORIZATION_FAILED);
    }
    if constexpr (YCols >= 2) {
      if (this->is_valid() && solve_columns(Y, A_inv_Y))
        return std::tuple(A_inv_Y, success_event());
      // Retry exceptional corrections through solve_row's alternate order.
      A_inv_Y = {};
    }
    for (std::size_t i = 0; i < YCols; ++i) {
      const auto y_col = get_col(Y, i);
      const auto [res, event] = solve(y_col);
      if (event == NumericalEvent::NONFINITE_SOLUTION)
        return std::tuple(decltype(A_inv_Y){}, event);
      if (linalg::is_fatal_event(event)) {
        if constexpr (!structured && std::same_as<MatIn, decltype(A_inv_Y)>)
          return std::tuple(Y, event);
        else return std::tuple(A_inv_Y, event);
      }
      for (std::size_t j = 0; j < YRows; ++j) A_inv_Y(j, i) = res(j);
    }
    return std::tuple(A_inv_Y, success_event());
  }

private:
  /**
   * @brief Solve A X = B by applying each factor row to all columns.
   *
   * Preserve the reduction order within each column. If the result is
   * nonfinite, apply() discards it and retries each column separately.
   *
   * @tparam MatIn Right-hand-side matrix type.
   * @tparam K Number of right-hand sides.
   * @param[in] B Matrix of shape N x K in the original row order.
   * @param[out] X Solution in the original row order, usable only on success.
   * @return True if every solution entry is finite.
   */
  template <MatrixContainer MatIn, std::size_t K>
  constexpr bool solve_columns(const MatIn& B, Matrix<T, N, K>& X) const {
    auto row = [&]<bool Forward>(std::size_t i) {
      std::array<T, K> correction{};
      auto subtract = [&](std::size_t j, T coefficient) {
        for (std::size_t c = 0; c < K; ++c)
          correction[c] -= coefficient * X(permutation(j), c);
      };
      if constexpr (Forward) {
        for (auto j = first_column(i); j < i; ++j)
          subtract(j, factor_entry(i, j));
      } else {
        for (auto j = next_row(i, i); j < SymmetricBase::N; j = next_row(i, j))
          subtract(j, factor_entry(j, i));
      }
      const auto r = permutation(i);
      for (std::size_t c = 0; c < K; ++c)
        X(r, c) = (Forward ? static_cast<T>(B(r, c)) : X(r, c)) + correction[c];
    };
    for (std::size_t i = 0; i < N; ++i) row.template operator()<true>(i);
    for (std::size_t i = 0; i < N; ++i) {
      const auto pivot = factor_entry(i, i);
      for (std::size_t c = 0; c < K; ++c) X(permutation(i), c) /= pivot;
    }
    for (std::size_t i = N; i-- > 0;) row.template operator()<false>(i);
    for (auto value : X)
      if (!std::isfinite(value)) return false;
    return true;
  }

  /// Report mixed pivot signs only after all solution entries are finite.
  constexpr NumericalEvent success_event() const {
    return this->is_ind() ? NumericalEvent::INDEFINITE_FACTORIZATION
                          : NumericalEvent::NONE;
  }

  /**
   * @brief Traverse a column of L in elimination order.
   *
   * @param[in] j Column index.
   * @param[in] i Current stored row, starting at j.
   * @return Next stored row or N at the end of the column.
   */
  static constexpr auto next_row(std::size_t j, std::size_t i) {
    if constexpr (structured) return detail::next_row<Input>(j, i);
    else return i + 1;
  }

  /**
   * @brief Read D(i,i) for i == j or the multiplier L(i,j) for i > j.
   *
   * @pre (i,j) is a stored lower-triangle entry in elimination order.
   * Structured factors use input indices, so map both indices back before
   * reading. Dense factors are packed by row in elimination order.
   */
  constexpr T factor_entry(std::size_t i, std::size_t j) const {
    if constexpr (structured) return factors(permutation(i), permutation(j));
    else return factors(detail::packed_index<N>(i, j));
  }

  /**
   * @brief Gather the signed diagonal of D in elimination order.
   *
   * The factor buffer uses the implicit unit diagonal of L to store D.
   * Materialize a vector only for classification and D() reconstruction.
   * Solves and det() read each pivot directly from the buffer.
   */
  constexpr auto pivots() const {
    Vector<T, N> diagonal{};
    for (std::size_t j = 0; j < N; ++j) diagonal(j) = factor_entry(j, j);
    return diagonal;
  }

  /**
   * @brief Check a diagonal pivot before using it as a divisor.
   *
   * @param[in] d Candidate diagonal entry of D.
   * @param[in] tol Minimum accepted absolute pivot magnitude.
   * @return True if d is finite, nonzero and has magnitude at least tol.
   */
  static constexpr bool valid_pivot(T d, T tol) {
    const auto magnitude = constexpr_abs(d);
    return d != T{} && magnitude >= tol &&
           magnitude <= std::numeric_limits<T>::max();
  }

  /**
   * @brief Factor a structured matrix with rank-one Schur updates.
   *
   * At column j, divide the stored entries below d = D(j,j) by d to form
   * L(:,j). For each pair of remaining rows in that column, subtract
   * L(r,j) d L(i,j) from the trailing entry (r,i). Visiting only r >= i
   * updates each symmetric pair once and preserves the storage pattern.
   *
   * Cache d L(i,j) in elimination order, skipping unstored rows. The
   * trailing update then walks across each row, contiguous for packed
   * storage. Only the active prefix of the scratch array is read.
   *
   * @param[in] A Symmetric input in original order.
   * @return False for a zero, nonfinite or below-tolerance pivot magnitude.
   */
  constexpr bool factor_structured(const Input& A) {
    factors = A;
    auto entry = [&](std::size_t i, std::size_t j) -> T& {
      return factors.ref(permutation(i), permutation(j));
    };
    // Maximum number of stored entries strictly below a pivot.
    constexpr auto width = [] -> std::size_t {
      if constexpr (Banded<Input>) return Input::bandwidth;
      else if constexpr (BlockDiagonal<Input>) return Input::local_size - 1;
      else if constexpr (ArrowheadOperator<Input>)
        return Input::local_size + Input::shared_size - 1;
      else return N - 1;
    }();
    std::array<T, width> v;
    for (std::size_t j = 0; j < N; ++j) {
      const T d = entry(j, j);
      if (!valid_pivot(d, config.tol)) return false;
      const auto first = next_row(j, j);
      std::size_t count = 0;
      for (auto i = first; i < N; i = next_row(j, i)) {
        entry(i, j) /= d;
        v[count++] = d * entry(i, j);
      }
      for (auto r = first; r < N; r = next_row(j, r)) {
        const T l = entry(r, j);
        std::size_t k = 0;
        for (auto i = first; i <= r; i = next_row(j, i))
          entry(r, i) -= l * v[k++];
      }
    }
    return true;
  }

  /**
   * @brief Compute the factors and classify definiteness on success.
   *
   * Accepted pivots already passed the magnitude test, so classify their
   * signs exactly, including pivots at the tolerance boundary.
   *
   * @param[in] A Symmetric input in original order.
   */
  constexpr void factor(const Input& A) {
    if constexpr (structured) {
      if (!factor_structured(A)) return;
    } else if (!factor_dense(A)) return;
    this->compute_definiteness(pivots(), ScalarT{});
  }

  /**
   * @brief Compute and pack the unpivoted LDL^T factors.
   *
   * @param[in] A Symmetric input matrix copied for in-place column updates.
   * @return True if all pivot checks pass.
   */
  constexpr bool factor_dense(Input A) {
    auto update =
        [&A, tol = config.tol]<std::size_t j = 0>(this auto&& self) -> bool {
      std::array<T, j> v{};
      // Reuse v[k] = L(j,k) D(k,k) for the pivot and every entry below it.
      for (std::size_t k = 0; k < j; ++k) v[k] = A(j, k) * A(k, k);
      auto correction = [&](std::size_t i) {
        T sum{};
        for (std::size_t k = 0; k < j; ++k) sum += A(i, k) * v[k];
        return sum;
      };
      A(j, j) -= correction(j);
      if (!valid_pivot(A(j, j), tol)) return false;
      if constexpr (j + 1 == SymmetricBase::N) return true;
      else {
        const T scale = T(1) / A(j, j);
        for (std::size_t i = j + 1; i < SymmetricBase::N; ++i)
          A(i, j) = scale * (A(i, j) - correction(i));
        return self.template operator()<j + 1>();
      }
    };
    if (!update()) return false;

    factors = get_lower_triangle_with_diag(A);
    return true;
  }

  /**
   * @brief Start of the stored part of row i for forward substitution.
   *
   * Columns [first_column(i), i) are contiguous in elimination order.
   * A band reaches back at most its bandwidth. Local rows start at their
   * block boundary. Dense, packed and shared arrowhead rows start at zero.
   */
  static constexpr std::size_t first_column(std::size_t i) {
    if constexpr (Banded<Input>)
      return i > Input::bandwidth ? i - Input::bandwidth : 0;
    else if constexpr (BlockDiagonal<Input> || ArrowheadOperator<Input>) {
      if (i >= Input::blocks * Input::local_size) return 0;
      return i - i % Input::local_size;
    } else return 0;
  }

  /**
   * @brief Subtract one triangular row's contributions from its right-hand
   * side.
   *
   * Accumulate from zero first so opposite terms can cancel before touching
   * a large rhs. If that correction is nonfinite, retry from rhs so it can
   * cancel a large term instead. This assumes nontrapping arithmetic.
   * Neither order guarantees a finite result. solve() checks the final vector.
   *
   * @param[in] rhs Current entry before substitution.
   * @param[in] subtract_terms Subtracts the same terms from a supplied initial
   * value on each call. It must leave the working vector unchanged.
   */
  static constexpr T solve_row(T rhs, auto subtract_terms) {
    const T correction = subtract_terms(T{});
    return std::isfinite(correction) ? rhs + correction : subtract_terms(rhs);
  }

  /**
   * @brief Solve L y = P b with a unit lower-triangular factor.
   *
   * @param[in,out] x Right-hand side b on entry, P^T y on return.
   */
  constexpr void forward_solve(Vector<T, N>& x) const {
    for (std::size_t i = 0; i < N; ++i) {
      auto& rhs = x(permutation(i));
      rhs = solve_row(rhs, [&](T value) {
        for (auto j = first_column(i); j < i; ++j)
          value -= factor_entry(i, j) * x(permutation(j));
        return value;
      });
    }
  }

  /**
   * @brief Solve D z = y using pivots in elimination order.
   *
   * @param[in,out] x P^T y on entry, P^T z on return.
   */
  constexpr void diag_solve(Vector<T, N>& x) const {
    for (std::size_t j = 0; j < N; ++j) x(permutation(j)) /= factor_entry(j, j);
  }

  /**
   * @brief Solve L^T w = z by visiting columns of L in reverse order.
   *
   * @param[in,out] x P^T z on entry, solution P^T w in original order on
   * return.
   */
  constexpr void back_solve(Vector<T, N>& x) const {
    for (std::size_t j = N; j-- > 0;) {
      auto& rhs = x(permutation(j));
      rhs = solve_row(rhs, [&](T value) {
        for (auto i = next_row(j, j); i < N; i = next_row(j, i))
          value -= factor_entry(i, j) * x(permutation(i));
        return value;
      });
    }
  }

  config::FactorConfig<T> config; ///< Absolute pivot tolerance in config.tol.
  /// The unit diagonal of L is implicit, leaving its slots available for D.
  std::conditional_t<structured, Input, Vector<T, DIM>> factors{};
};

} // namespace linalg
