/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "packed_symmetric_matrix.hpp"

namespace linalg {

/**
 * @brief Store a symmetric arrowhead matrix with shared block C at the top
 * left.
 *
 * The diagonal contains C followed by K local blocks D_k. Each P × Q coupling
 * block B_k sits below C, with its transpose to the right of C. Entries
 * between distinct local blocks are zero.
 *
 * For example, `ArrowheadMatrix<double, 3, 2, 1>` is a 7 × 7 matrix with
 * a 1 × 1 shared block C and three 2 × 2 local blocks D_0, D_1 and D_2.
 *
 * @tparam T Real coefficient type.
 * @tparam K Number of local diagonal blocks (K > 0).
 * @tparam P Size of each local block D_k (P × P, P > 0).
 * @tparam Q Size of the shared block C (Q × Q, Q > 0).
 */
template <Real T, std::size_t K, std::size_t P = 1, std::size_t Q = 1>
struct ArrowheadMatrix : detail::DenseExpansion<ArrowheadMatrix<T, K, P, Q>> {
  static_assert(K && P && Q);
  using Shared = PackedSymmetricMatrix<T, Q>;
  using Local = PackedSymmetricMatrix<T, P>;
  static constexpr std::size_t N = Q + K * P;
  static constexpr std::size_t blocks = K;
  static constexpr std::size_t local_size = P;
  static constexpr std::size_t shared_size = Q;
  static constexpr std::size_t STORAGE_SIZE =
      Shared::STORAGE_SIZE + K * (Local::STORAGE_SIZE + P * Q);
  Shared shared{};                           ///< Shared block C (Q × Q).
  std::array<Local, K> diagonal{};           ///< Local blocks D_k (P × P).
  std::array<Matrix<T, P, Q>, K> coupling{}; ///< Coupling blocks B_k (P × Q).

  /**
   * @brief Access a stored coefficient through either triangle.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @pre At least one index must be shared or both must be in the same local
   * group.
   * @return T& or const T& shared by (i, j) and (j, i).
   */
  constexpr auto& ref(this auto& self, std::size_t i, std::size_t j) {
    AK_ASSERT(i < N && j < N);
    if (i < j) std::swap(i, j);
    if (i < Q) return self.shared.ref(i, j);
    i -= Q;
    if (j < Q) return self.coupling[i / P].ref(i % P, j);
    j -= Q;
    AK_ASSERT(i / P == j / P);
    return self.diagonal[i / P].ref(i % P, j % P);
  }

  /**
   * @brief Read a coefficient in the original coordinate order.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @return The coefficient or zero between distinct local groups.
   */
  constexpr T operator()(std::size_t i, std::size_t j) const {
    AK_ASSERT(i < N && j < N);
    if (i < j) std::swap(i, j);
    if (i < Q) return shared(i, j);
    i -= Q;
    if (j < Q) return coupling[i / P](i % P, j);
    j -= Q;
    return i / P == j / P ? diagonal[i / P](i % P, j % P) : T{};
  }
};

template <Real T, std::size_t K, std::size_t P, std::size_t Q>
struct mat_traits<ArrowheadMatrix<T, K, P, Q>>
    : detail::structured_traits<T, Q + K * P, SymmetricLayout::Arrowhead> {};

} // namespace linalg
