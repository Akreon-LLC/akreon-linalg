/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <concepts>
#include <cstddef>

#include <akreon/linalg/linalg.hpp>

namespace unit_test {

/**
 * @brief Build a positive-definite matrix coupling the first and last
 * coordinates.
 *
 * @tparam N Matrix order of at least two.
 * @return Identity with unit corner couplings and a final diagonal entry of
 * two.
 */
template <std::size_t N>
constexpr auto first_and_last_coupled_matrix() {
  static_assert(N >= 2);
  auto A = linalg::make_identity<double, N>();
  A(0, N - 1) = A(N - 1, 0) = 1;
  A(N - 1, N - 1) = 2;
  return A;
}

/**
 * @brief Construct the expected factor independently of the Cholesky
 * implementation.
 *
 * @tparam N Matrix order of at least two.
 * @return Identity with an additional unit entry at (N - 1, 0).
 */
template <std::size_t N>
constexpr auto expected_coupled_cholesky_factor() {
  auto G = linalg::make_identity<double, N>();
  G(N - 1, 0) = 1;
  return G;
}

/// Exercise scalar conversion when a right-hand side returns proxy entries.
struct ProxyRhs {
  struct Entry {
    float value;
    constexpr Entry(float x) : value(x) {}
    constexpr operator float() const { return value; }
  };

  /**
   * @brief Read a right-hand side through a proxy convertible to float.
   *
   * @param[in] i Row index.
   * @param[in] j Column index.
   * @return Proxy holding the row-major value 2 * i + j + 1.
   */
  constexpr Entry operator()(std::size_t i, std::size_t j) const {
    return static_cast<float>(2 * i + j + 1);
  }
};

// Both conversions are implicit, so selecting between the wrapper and a
// dense shift expression requires an explicit destination type.
struct WrappedMatrix {
  using Dense = linalg::Matrix<double, 2, 2>;
  Dense data{};
  constexpr WrappedMatrix() = default;
  constexpr WrappedMatrix(Dense M) : data(M) {}
  constexpr operator Dense() const { return data; }
  constexpr auto& operator()(std::size_t i, std::size_t j) {
    return data(i, j);
  }
  constexpr const auto& operator()(std::size_t i, std::size_t j) const {
    return data(i, j);
  }
};

/**
 * @brief Compare a wrapper with its dense transpose during shifted QR.
 *
 * The dense overload cannot deduce its template arguments through an
 * implicit conversion from the wrapper.
 *
 * @param[in] A Wrapped matrix.
 * @param[in] B Dense comparison matrix.
 * @param[in] tol Tolerance forwarded to the dense comparison.
 * @return True if the underlying matrices agree within tolerance.
 */
constexpr bool all_equal(const WrappedMatrix& A, const WrappedMatrix::Dense& B,
                         double tol) {
  return linalg::all_equal(A.data, B, tol);
}

template <class Mat>
concept CanLDL = requires(const Mat& A) { linalg::LDL(A); };

template <class Mat>
concept CanCholesky = requires(const Mat& A) { linalg::Cholesky(A); };

/**
 * @brief Check structured arithmetic, operator application and LDL input forms.
 *
 * @tparam Mat Structured matrix type with double coefficients.
 * @return True if the runtime checks agree with the expected diagonal system.
 */
template <class Mat>
constexpr bool structured_contract() {
  Mat A{};
  for (std::size_t i = 0; i < Mat::N; ++i) A.ref(i, i) = 2;
  static_assert(linalg::EndomorphicOperator<Mat>);
  linalg::Vector<double, Mat::N> x{};
  x(0) = 3;
  if (linalg::apply(A, x)(0) != 6) return false;
  const auto Input = A;
  const linalg::LDL<decltype(Input)> f(Input);
  const linalg::LDL<decltype((Input))> ref(Input);
  static_assert(std::same_as<decltype(A - A), Mat> &&
                std::same_as<decltype(A + A), Mat> &&
                std::same_as<decltype(2.0 * A), Mat> &&
                std::same_as<decltype(A * 2.0), Mat>);
  static_assert(!linalg::WritableMatrix<Mat> && !CanCholesky<Mat>);
  return f.is_pd() && ref.is_pd() && f(0, 0) == 2 && (A - A)(0, 0) == 0 &&
         (A + A)(0, 0) == 4 && (2.0 * A)(0, 0) == 4 && (A * 2.0)(0, 0) == 4;
}

} // namespace unit_test

namespace linalg {

template <>
struct mat_traits<unit_test::WrappedMatrix>
    : mat_traits<unit_test::WrappedMatrix::Dense> {};

template <>
struct mat_traits<unit_test::ProxyRhs> : mat_traits<Matrix<float, 2, 2>> {};

} // namespace linalg
