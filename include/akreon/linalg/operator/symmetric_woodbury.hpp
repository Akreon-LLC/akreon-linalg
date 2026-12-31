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
#include "operator_traits.hpp"

namespace linalg {
/**
 * @brief Solve (B + αUUᵀ)x = b using a factorization of symmetric B.
 *
 * Successive rank-one Sherman–Morrison updates evaluate the symmetric
 * Woodbury identity without forming the updated matrix.
 *
 * Use this when a few directions change a matrix you already factored.
 * For example, adding uuᵀ to a diagonal B can fill every off-diagonal
 * entry. SymmetricWoodbury keeps the original factor and never forms the dense
 * sum.
 *
 * @code{.cpp}
 * using namespace linalg;
 * using V = Vector<double, 2>;
 * BandedMatrix<double, 2, 0> B{};
 * B.ref(0, 0) = B.ref(1, 1) = 1.;
 * const std::array U{V{1., 0.}, V{1., 1.}};
 * const SymmetricWoodbury factor(LDL{B}, U);
 * const auto [x, event] = factor.solve(V{5., 5.});
 * if (!is_fatal_event(event)) {
 *   // The updated matrix has rows (3, 1) and (1, 2). x = (1, 2).
 * }
 * @endcode
 *
 * @par Setup
 * Start with A₀ = B. Column uₖ adds αuₖuₖᵀ to Aₖ to give Aₖ₊₁.
 * For nonzero α, cache zₖ = Aₖ⁻¹uₖ and dₖ = 1 + αuₖᵀzₖ. To get zₖ,
 * solve with B and apply the first k corrections. In the example, the
 * first update doubles the first diagonal entry, so the second response
 * is (1/2, 1). The two pivots are 2 and 5/2.
 *
 * @par Each right-hand side
 * Given Aₖy = b, the new term adds αuₖ(uₖᵀy) to the left side.
 * Since Aₖ₊₁zₖ = dₖuₖ, subtracting (αuₖᵀy / dₖ)zₖ from y cancels
 * exactly that contribution. In the example y goes from (5, 5) to
 * (5/2, 5) to (1, 2). Each step uses the latest y.
 *
 * @par Cost
 * For r columns and nonzero α, setup takes r base solves and O(Nr²)
 * additional work. Each solve normally takes one base solve and O(Nr)
 * additional work. The factor owns its base, U, r responses and r pivots.
 *
 * @par Numerical limits
 * The pivots eliminate I + αUᵀB⁻¹U in column order without pivoting.
 * A singular intermediate Aₖ can invalidate the factor even when the
 * final matrix is invertible. For each pivot let s = 1 + Σᵢ |αuₖᵢzₖᵢ|.
 * To limit cancellation, require a finite pivot with |dₖ| > (N+1)εs
 * and s ≤ 1/√ε, where ε is machine epsilon for T.
 *
 * @tparam Factor Copyable solver exposing T, N, is_valid() and solve().
 * @tparam Rank Number of update columns. Columns may be dependent.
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

  /// Use a single column u for B + αuuᵀ.
  constexpr SymmetricWoodbury(const Factor& base_in, const V& u,
                              T alpha_in = T(1))
    requires(Rank == 1)
      : SymmetricWoodbury(base_in, Columns{u}, alpha_in) {}

  /// Copy the columns and use the same finite α for every column.
  /// Negative α subtracts the update. With α = 0, a valid base passes
  /// through unchanged, with unit pivots and zero responses.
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

  /// True if the base is valid, α is finite and setup completed.
  constexpr bool is_valid() const { return d.back() != T(0); }

  /// Elimination pivots in column order. Uncomputed entries are zero.
  constexpr auto pivots() const { return d; }

  /// Column k is the response to U[k] after the first k updates.
  /// For a valid nonzero update these support bordered Schur elimination.
  constexpr const Columns& responses() const& { return Z; }
  constexpr Columns responses() && { return Z; }
  constexpr Columns responses() const&& { return Z; }

  /// Return (x, event). Invalid setup yields a zero vector and
  /// FACTORIZATION_FAILED. Check is_fatal_event(event) before using x.
  /// Nonfatal events describe the base factor, even if the update changes
  /// the inertia. For nonzero α, retry NONFINITE_SOLUTION once with a
  /// normalized b if its infinity norm is finite and greater than one.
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

  /// Return (X, event) with one solution per right-hand side column.
  /// A fatal event discards all columns and returns a zero matrix.
  /// Otherwise report the last non-NONE event, or NONE if all succeeded.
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
  /// Transform a base solution in place using the first count updates.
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
