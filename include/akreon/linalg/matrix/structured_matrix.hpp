/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include "matrix_concepts.hpp"

namespace linalg {
/// Structure tags allow dispatch through normalized matrix metadata.
enum class SymmetricLayout { Packed, Arrowhead, Banded, BlockDiagonal };

/// @brief Square matrix whose traits declare a symmetric storage layout.
template <class A>
concept SymmetricMatrixContainer = SquareMatrix<A> && requires {
  {
    mat_traits<std::remove_cvref_t<A>>::layout
  } -> std::same_as<const SymmetricLayout&>;
};
template <class A>
concept ArrowheadOperator =
    SymmetricMatrixContainer<A> &&
    mat_traits<std::remove_cvref_t<A>>::layout == SymmetricLayout::Arrowhead;
template <class A>
concept Banded =
    SymmetricMatrixContainer<A> &&
    mat_traits<std::remove_cvref_t<A>>::layout == SymmetricLayout::Banded;
template <class A>
concept BlockDiagonal =
    SymmetricMatrixContainer<A> && mat_traits<std::remove_cvref_t<A>>::layout ==
                                       SymmetricLayout::BlockDiagonal;
template <class A>
concept PackedSymmetric =
    SymmetricMatrixContainer<A> &&
    mat_traits<std::remove_cvref_t<A>>::layout == SymmetricLayout::Packed;

namespace detail {
/// Row-major lower-triangle offset for either half of an N × N matrix.
template <std::size_t N>
constexpr std::size_t packed_index(std::size_t i, std::size_t j) {
  AK_ASSERT(i < N && j < N);
  if (i < j) std::swap(i, j);
  return i * (i + 1) / 2 + j;
}

/**
 * @brief Map an elimination index to the original matrix order.
 *
 * Arrowheads eliminate local groups before shared coordinates to avoid
 * fill between groups. Other layouts use the identity permutation.
 *
 * @param[in] i Elimination index in [0, N).
 * @return Original coordinate corresponding to i.
 */
template <SymmetricMatrixContainer A>
constexpr std::size_t original_index(std::size_t i) {
  if constexpr (ArrowheadOperator<A>) return (i + A::shared_size) % A::N;
  else return i;
}

/**
 * @brief Advance down a stored column in elimination order.
 *
 * @param[in] j Column index.
 * @param[in] i Current stored row, starting at j.
 * @return Next stored row or N at the end of the column.
 */
template <SymmetricMatrixContainer A>
constexpr std::size_t next_row(std::size_t j, std::size_t i) {
  if constexpr (Banded<A>) {
    if (i - j == A::bandwidth) return A::N;
  } else if constexpr (BlockDiagonal<A> || ArrowheadOperator<A>) {
    constexpr auto local_end = A::blocks * A::local_size;
    const auto block_end = (j / A::local_size + 1) * A::local_size;
    if (j < local_end && i + 1 == block_end) return local_end;
  }
  return i + 1;
}

/**
 * @brief Visit each independent coefficient once, including the diagonal.
 *
 * @param[in] visit Callback receiving row and column in original order.
 * The row may precede the column for arrowhead couplings.
 */
template <SymmetricMatrixContainer A, class F>
constexpr void for_each_stored(F visit) {
  for (std::size_t j = 0; j < A::N; ++j)
    for (std::size_t i = j; i < A::N; i = next_row<A>(j, i))
      visit(original_index<A>(i), original_index<A>(j));
}

template <class T, std::size_t Order, SymmetricLayout Layout>
struct structured_traits {
  using value_type = T;
  static constexpr std::size_t ROWS = Order;
  static constexpr std::size_t COLS = Order;
  static constexpr auto layout = Layout;
};

/// Stateless expansion helper. All writable access stays on the container.
template <class Derived>
struct DenseExpansion {

  /**
   * @brief Expand both triangles and all structural zeros.
   *
   * @return Independent dense matrix in original coordinate order.
   */
  constexpr auto to_dense() const {
    const auto& A = static_cast<const Derived&>(*this);
    Matrix<matrix_scalar_t<Derived>, Derived::N, Derived::N> D{};
    for_each_stored<Derived>(
        [&](auto i, auto j) { D(i, j) = D(j, i) = A(i, j); });
    return D;
  }
};
} // namespace detail

/**
 * @brief Add matching matrices without visiting structural zeros.
 *
 * @param[in] A Left operand.
 * @param[in] B Right operand.
 * @return A + B in the original layout.
 */
template <SymmetricMatrixContainer Mat>
constexpr Mat operator+(const Mat& A, const Mat& B) {
  Mat C{};
  detail::for_each_stored<Mat>(
      [&](auto i, auto j) { C.ref(i, j) = A(i, j) + B(i, j); });
  return C;
}

/**
 * @brief Subtract matching matrices without visiting structural zeros.
 *
 * @param[in] A Left operand.
 * @param[in] B Right operand.
 * @return A - B in the original layout.
 */
template <SymmetricMatrixContainer Mat>
constexpr Mat operator-(const Mat& A, const Mat& B) {
  Mat C{};
  detail::for_each_stored<Mat>(
      [&](auto i, auto j) { C.ref(i, j) = A(i, j) - B(i, j); });
  return C;
}

/**
 * @brief Scale each stored coefficient.
 *
 * @param[in] scale Scalar multiplier.
 * @param[in] A Structured input matrix.
 * @return Product in the original layout and coefficient type.
 */
template <SymmetricMatrixContainer Mat, Real S>
constexpr Mat operator*(const S& scale, const Mat& A) {
  Mat C{};
  detail::for_each_stored<Mat>(
      [&](auto i, auto j) { C.ref(i, j) = scale * A(i, j); });
  return C;
}

/** @brief Scale a structured matrix while preserving its layout. */
template <SymmetricMatrixContainer Mat, Real S>
  requires MatScaleCompatible<Mat, S>
constexpr Mat operator*(const Mat& A, const S& scale) {
  return scale * A;
}

/**
 * @brief Multiply by a vector without expanding the symmetric matrix.
 *
 * Each stored off-diagonal entry contributes to both corresponding rows.
 *
 * @param[in] A Structured matrix.
 * @param[in] x Vector in original coordinate order.
 * @return Product in the same coordinate order.
 */
template <SymmetricMatrixContainer Mat, VectorContainer V>
  requires MatVecCompatible<Mat, V>
constexpr auto operator*(const Mat& A, const V& x) {
  Vector<matrix_scalar_t<Mat>, Mat::N> y{};
  detail::for_each_stored<Mat>([&](auto i, auto j) {
    const matrix_scalar_t<Mat> value = A(i, j);
    y(i) += value * x(j);
    if (i != j) y(j) += value * x(i);
  });
  return y;
}

} // namespace linalg
