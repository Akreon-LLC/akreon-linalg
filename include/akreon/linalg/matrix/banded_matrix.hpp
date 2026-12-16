/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "structured_matrix.hpp"

namespace linalg {

/**
 * @brief Store a symmetric band by column, starting at each diagonal entry.
 *
 * Columns shorten at the bottom edge. W = 0 stores just the diagonal.
 *
 * @tparam T Real coefficient type.
 * @tparam Order Positive matrix order.
 * @tparam W Number of subdiagonals, strictly less than Order.
 */
template <Real T, std::size_t Order, std::size_t W>
struct BandedMatrix : detail::DenseExpansion<BandedMatrix<T, Order, W>> {
  static_assert(W < Order);
  static constexpr std::size_t N = Order;
  static constexpr std::size_t bandwidth = W;
  static constexpr std::size_t STORAGE_SIZE = N * (W + 1) - W * (W + 1) / 2;
  std::array<T, STORAGE_SIZE> data{};

  /**
   * @brief Access a stored coefficient through either triangle.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @pre The distance between i and j must be at most W.
   * @return T& or const T& shared by (i, j) and (j, i).
   */
  constexpr auto& ref(this auto& self, std::size_t i, std::size_t j) {
    if (i < j) std::swap(i, j);
    AK_ASSERT(i < N && i - j <= W);
    return self.data[index(i, j)];
  }

  /**
   * @brief Read a coefficient in the original coordinate order.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @return The coefficient inside the band or zero outside it.
   */
  constexpr T operator()(std::size_t i, std::size_t j) const {
    if (i < j) std::swap(i, j);
    AK_ASSERT(i < N);
    return i - j <= W ? data[index(i, j)] : T{};
  }

private:
  /**
   * @brief Locate a coefficient in the packed array.
   *
   * @param[in] i Global row index in [0, N).
   * @param[in] j Global column index in [0, N).
   * @pre The indices satisfy j <= i and i - j <= W.
   * @return Zero-based offset in data.
   */
  static constexpr std::size_t index(std::size_t i, std::size_t j) {
    // Count full columns from the left or the triangular tail from the right.
    const auto start =
        j < N - W ? j * (W + 1) : STORAGE_SIZE - (N - j) * (N - j + 1) / 2;
    return start + (i - j);
  }
};

template <Real T, std::size_t N, std::size_t W>
struct mat_traits<BandedMatrix<T, N, W>>
    : detail::structured_traits<T, N, SymmetricLayout::Banded> {};

} // namespace linalg
