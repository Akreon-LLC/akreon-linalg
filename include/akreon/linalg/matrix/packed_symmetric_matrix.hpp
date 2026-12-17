/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "structured_matrix.hpp"

namespace linalg {

/**
 * @brief Store the lower triangle of a symmetric matrix in row order.
 *
 * Entries are unscaled matrix coefficients. Only svec coordinates scale
 * off-diagonal entries by sqrt(2).
 *
 * @tparam T Real coefficient type.
 * @tparam Order Positive matrix order.
 */
template <Real T, std::size_t Order>
struct PackedSymmetricMatrix
    : detail::DenseExpansion<PackedSymmetricMatrix<T, Order>> {
  static_assert(Order > 0);
  static constexpr std::size_t N = Order;
  static constexpr std::size_t STORAGE_SIZE = N * (N + 1) / 2;
  std::array<T, STORAGE_SIZE> data{};

  /**
   * @brief Access a stored coefficient through either triangle.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @return T& or const T& shared by (i, j) and (j, i).
   */
  constexpr auto& ref(this auto& self, std::size_t i, std::size_t j) {
    return self.data[detail::packed_index<N>(i, j)];
  }

  /**
   * @brief Read a coefficient in the original coordinate order.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @return The coefficient shared by both triangles.
   */
  constexpr T operator()(std::size_t i, std::size_t j) const {
    return data[detail::packed_index<N>(i, j)];
  }
};

template <Real T, std::size_t N>
struct mat_traits<PackedSymmetricMatrix<T, N>>
    : detail::structured_traits<T, N, SymmetricLayout::Packed> {};

} // namespace linalg
