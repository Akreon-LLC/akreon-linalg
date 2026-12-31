// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>
#include "ldl.hpp"
#include "factor_traits.hpp"

namespace linalg {

/**
 * @brief Solve (B + αUUᵀ)x = b using a factorization of symmetric B.
 *
 * Since UUᵀ = Σₖ uₖuₖᵀ, successive rank-one Sherman–Morrison updates
 * evaluate the symmetric Woodbury identity. For S = I + αUᵀB⁻¹U,
 * (B + αUUᵀ)⁻¹ = B⁻¹ − αB⁻¹US⁻¹UᵀB⁻¹.
 *
 * Starting with A₀ = B, each column uₖ gives Aₖ₊₁ = Aₖ + αuₖuₖᵀ.
 * For nonzero α, cache zₖ = Aₖ⁻¹uₖ and dₖ = 1 + αuₖᵀzₖ in column
 * order. The dₖ are the unpivoted LDLᵀ pivots of S. A singular
 * intermediate Aₖ can prevent setup even when the final matrix is
 * invertible. Neither S nor the updated matrix is formed.
 *
 * For r columns and nonzero α, setup costs r base solves plus O(Nr²).
 * Each right-hand side normally costs one base solve plus O(Nr).
 *
 * @tparam Factor Copyable FactorSolver for B, e.g. LDL.
 * @tparam Rank Number of columns in U. Columns may be dependent.
 */
template <FactorSolver Factor, size_t Rank = 1>
  requires std::constructible_from<Factor, const Factor&>
class SymmetricWoodbury {
public:
  using T = typename Factor::T;
  static constexpr size_t N = Factor::N;
  using V = Vector<T, N>;
  using Columns = std::array<V, Rank>;
  static_assert(Rank > 0);

  /**
   * @brief Factor the rank-one update B + αuuᵀ.
   *
   * @param[in] base_in Factorization of B.
   * @param[in] u Update direction.
   * @param[in] alpha_in Finite signed coefficient.
   */
  constexpr SymmetricWoodbury(const Factor& base_in, const V& u,
                              T alpha_in = T(1))
    requires(Rank == 1)
      : SymmetricWoodbury(base_in, Columns{u}, alpha_in) {}

  /**
   * @brief Factor B + αUUᵀ in column order without pivoting.
   *
   * For s = 1 + Σᵢ |αuₖᵢzₖᵢ| and machine epsilon ε, accept a finite
   * pivot only if |dₖ| > (N+1)εs and s ≤ 1/√ε.
   *
   * @param[in] base_in Factorization of B, stored by value.
   * @param[in] U_in Update columns copied in elimination order.
   * @param[in] alpha_in Finite signed coefficient shared by all columns.
   * Zero retains the base solver with unit pivots and zero responses.
   */
  constexpr SymmetricWoodbury(const Factor& base_in, const Columns& U_in,
                              T alpha_in = T(1))
      : base(base_in), U(U_in), alpha(alpha_in) {
    const auto& solver = std::as_const(base);
    if (!solver.is_valid() || !std::isfinite(alpha)) return;
    for (size_t k = 0; k < Rank; ++k) {
      if (alpha == T(0)) {
        d[k] = T(1);
        continue;
      }
      auto [z, event] = solver.solve(std::as_const(U[k]));
      if (is_fatal_event(event) || !correct(z, k)) return;
      T pivot = 1;
      T scale = 1;
      for (size_t i = 0; i < N; ++i) {
        const T term = alpha * U[k](i) * z(i);
        pivot += term;
        scale += constexpr_abs(term);
      }
      constexpr T eps = std::numeric_limits<T>::epsilon();
      if (!std::isfinite(pivot) || scale > (T(1) / eps) / scale ||
          !(constexpr_abs(pivot) > T(N + 1) * eps * scale))
        return;
      Z[k] = z;
      d[k] = pivot;
    }
  }

  /// @brief Return true if the base is valid and all updates succeeded.
  constexpr bool is_valid() const { return d.back() != T(0); }

  /// @brief Return dₖ in column order, with zeros for unaccepted pivots.
  constexpr auto pivots() const { return d; }

  /// @brief Access the cached responses zₖ by reference for an lvalue.
  constexpr const Columns& responses() const& { return Z; }
  /// @brief Return the cached responses by value for a temporary.
  constexpr Columns responses() && { return Z; }
  /// @brief Return the cached responses by value for a temporary.
  constexpr Columns responses() const&& { return Z; }

  /**
   * @brief Solve for x starting from By = b.
   *
   * Apply y ← y − (αuₖᵀy / dₖ)zₖ in column order. For nonzero α,
   * retry NONFINITE_SOLUTION once with b divided by its infinity norm
   * if that norm is finite and greater than one. Rescale x on return.
   *
   * @param[in] b Right-hand side.
   * @return Tuple (x, event). Invalid setup returns zero and
   * FACTORIZATION_FAILED. Check is_fatal_event(event) before using x.
   * Nonfatal events describe the base factor, even if the update changes
   * the inertia.
   */
  [[nodiscard("Check the numerical event before using the solution")]]
  constexpr auto solve(const V& b) const {
    using Event = NumericalEvent;
    if (!is_valid()) return std::tuple(V{}, Event::FACTORIZATION_FAILED);
    if (alpha == T(0)) return base.solve(b);
    auto attempt = [&](const V& rhs, T scale) {
      auto [y, event] = base.solve(rhs);
      if (is_fatal_event(event)) return std::tuple(V{}, event);
      if (!correct(y, Rank)) return std::tuple(V{}, Event::NONFINITE_SOLUTION);
      for (size_t i = 0; i < N; ++i) {
        y(i) *= scale;
        if (!std::isfinite(y(i)))
          return std::tuple(V{}, Event::NONFINITE_SOLUTION);
      }
      return std::tuple(y, event);
    };
    const auto result = attempt(b, T(1));
    if (std::get<1>(result) != Event::NONFINITE_SOLUTION) return result;
    T scale{};
    for (const auto value : b) scale = std::max(scale, constexpr_abs(value));
    if (!(scale > T(1)) || !std::isfinite(scale)) return result;
    V normalized{};
    for (size_t i = 0; i < N; ++i) normalized(i) = b(i) / scale;
    return attempt(normalized, scale);
  }

  /**
   * @brief Solve each right-hand side with the cached updates.
   *
   * @tparam Mat Matrix with N rows and scalar type T.
   * @param[in] B Right-hand sides stored by column.
   * @return Tuple (X, event). A fatal event discards all solutions and
   * returns a zero matrix. Otherwise report the last non-NONE event or NONE.
   */
  template <MatrixContainer Mat>
    requires(mat_rows_v<Mat> == N && std::same_as<matrix_scalar_t<Mat>, T>)
  [[nodiscard("Check the numerical event before using the solution")]]
  constexpr auto apply(const Mat& B) const {
    using Result = Matrix<T, N, mat_cols_v<Mat>>;
    Result X{};
    if (!is_valid()) return std::tuple(X, NumericalEvent::FACTORIZATION_FAILED);
    auto status = NumericalEvent::NONE;
    for (size_t j = 0; j < mat_cols_v<Mat>; ++j) {
      const auto [x, event] = solve(get_col(B, j));
      if (is_fatal_event(event)) return std::tuple(Result{}, event);
      if (event != NumericalEvent::NONE) status = event;
      for (size_t i = 0; i < N; ++i) X(i, j) = x(i);
    }
    return std::tuple(X, status);
  }

private:
  /// @brief Apply the first count updates to y in place. Return false on
  /// the first nonfinite component.
  constexpr bool correct(V& y, size_t count) const {
    for (size_t k = 0; k < count; ++k) {
      const T lambda = (alpha / d[k]) * inner_product(U[k], y);
      for (size_t i = 0; i < N; ++i) {
        y(i) -= Z[k](i) * lambda;
        if (!std::isfinite(y(i))) return false;
      }
    }
    return true;
  }

  Factor base;             ///< Factorization of B.
  Columns U;               ///< Update directions in elimination order.
  T alpha;                 ///< Common signed coefficient.
  Columns Z{};             ///< Responses after preceding corrections.
  std::array<T, Rank> d{}; ///< Zero indicates an incomplete elimination.
};

template <FactorSolver Factor, class V, size_t R>
SymmetricWoodbury(const Factor&, const std::array<V, R>&,
                  typename Factor::T = 1) -> SymmetricWoodbury<Factor, R>;
} // namespace linalg
