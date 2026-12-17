/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "packed_symmetric_matrix.hpp"

namespace linalg {

/**
 * @brief Store independent symmetric blocks along the diagonal.
 *
 * Block k starts at global coordinate k * P.
 *
 * @tparam T Real coefficient type.
 * @tparam K Number of blocks, positive.
 * @tparam P Order of each block, positive.
 */
template <Real T, std::size_t K, std::size_t P>
struct BlockDiagonalMatrix
    : detail::DenseExpansion<BlockDiagonalMatrix<T, K, P>> {
  static_assert(K && P);
  using Block = PackedSymmetricMatrix<T, P>;
  static constexpr std::size_t N = K * P;
  static constexpr std::size_t blocks = K;
  static constexpr std::size_t local_size = P;
  static constexpr std::size_t STORAGE_SIZE = K * Block::STORAGE_SIZE;
  std::array<Block, K> diagonal{};

  /**
   * @brief Access a stored coefficient through either triangle.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @pre Both indices must belong to the same block.
   * @return T& or const T& shared by (i, j) and (j, i).
   */
  constexpr auto& ref(this auto& self, std::size_t i, std::size_t j) {
    AK_ASSERT(i < N && j < N && i / P == j / P);
    return self.diagonal[i / P].ref(i % P, j % P);
  }

  /**
   * @brief Read a coefficient in the original coordinate order.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @return The coefficient within a block or zero between blocks.
   */
  constexpr T operator()(std::size_t i, std::size_t j) const {
    AK_ASSERT(i < N && j < N);
    return i / P == j / P ? diagonal[i / P](i % P, j % P) : T{};
  }
};

template <Real T, std::size_t K, std::size_t P>
struct mat_traits<BlockDiagonalMatrix<T, K, P>>
    : detail::structured_traits<T, K * P, SymmetricLayout::BlockDiagonal> {};

} // namespace linalg
