/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <concepts>
#include <cstddef>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Large rectangular products preserve row strides") {
  Matrix<double, 64, 65> A{};
  Matrix<double, 65, 66> B{};
  for (std::size_t i = 0; i < 64; ++i) A(i, i + 1) = 2;
  for (std::size_t i = 0; i < 65; ++i)
    for (std::size_t j = 0; j < 66; ++j) B(i, j) = 100 * i + j;
  const auto C = A * B;
  for (std::size_t i = 0; i < 64; ++i)
    for (std::size_t j = 0; j < 66; ++j) REQUIRE(C(i, j) == 2 * B(i + 1, j));
}

TEST_CASE(
    "Adjoint product conjugates the left matrix and transposes its shape") {
  using C = std::complex<double>;
  constexpr auto MatA = mat_traits<Matrixcd<3, 2>>{};
  constexpr auto MatB = mat_traits<Matrixcd<3, 1>>{};
  constexpr auto A = MatA(0., 0., C{1, 2}, 0., 0., C{-2, 3});
  constexpr auto B = MatB(0., C{2, 1}, C{1, -1});

  STATIC_REQUIRE(
      all_equal(linalg::adjoint_product(A, B), conjugate_transpose(A) * B));
}

TEST_CASE(
    "Real adjoint product accepts rectangular matrices with equal row counts") {
  constexpr auto MatA = mat_traits<Matrixd<2, 3>>{};
  constexpr auto MatB = mat_traits<Matrixd<2, 1>>{};
  constexpr auto A = MatA(1., 2., 3., 4., 5., 6.);
  constexpr auto B = MatB(2., -1.);

  STATIC_REQUIRE(all_equal(linalg::adjoint_product(A, B), transpose(A) * B));
}

TEST_CASE(
    "Adjoint product preserves both columns of a rectangular right operand") {
  constexpr auto MatA = mat_traits<Matrixd<2, 7>>{};
  constexpr auto MatB = mat_traits<Matrixd<2, 2>>{};
  constexpr auto A =
      MatA(1., 2., 3., 4., 5., 6., 7., 7., 6., 5., 4., 3., 2., 1.);
  constexpr auto B = MatB(2., -1., 0., 3.);

  STATIC_REQUIRE(all_equal(linalg::adjoint_product(A, B), transpose(A) * B));
}

TEST_CASE("Matrix-vector multiplication computes row inner products",
          "[y=Ax]") {
  constexpr auto x = Vectord<3>{3.0, -2.0, 1.0};
  constexpr auto A = Matrixd<3, 3>{x, x, x};
  constexpr auto y = A * x;
  STATIC_REQUIRE(y(0) == 14.0);
  STATIC_REQUIRE(y(1) == 14.0);
  STATIC_REQUIRE(y(2) == 14.0);
}

TEST_CASE("Dense matrix scaling works on either side", "[matrix]") {
  STATIC_REQUIRE([] {
    Matrix<double, 2, 3> A{};
    A(1, 2) = 3;
    static_assert(std::same_as<decltype(A * 2.0), decltype(A)>);
    return (A * 2.0)(1, 2) == 6 && (2.0 * A)(1, 2) == 6;
  }());
}

TEST_CASE("Matrix addition and scaling act elementwise", "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Matrixd<2, 2>{A, A};
  constexpr auto C = B + B;
  constexpr auto D = add(B, B);
  STATIC_REQUIRE(all_equal(C, D));
  STATIC_REQUIRE(C(0, 0) == 2.0);
  STATIC_REQUIRE(C(0, 1) == 4.0);
  STATIC_REQUIRE(C(1, 0) == 2.0);
  STATIC_REQUIRE(C(1, 1) == 4.0);

  constexpr double alpha = 3.0;
  constexpr auto E = scalar_multiplication(alpha, B);
  constexpr auto F = alpha * B;
  STATIC_REQUIRE(E == F);
  STATIC_REQUIRE(E(0, 0) == 3.0);
  STATIC_REQUIRE(E(0, 1) == 6.0);
  STATIC_REQUIRE(E(1, 0) == 3.0);
  STATIC_REQUIRE(E(1, 1) == 6.0);
}

TEST_CASE("Block replacement preserves surrounding entries", "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Matrixd<2, 2>{A, A};
  constexpr auto Mat11 = mat_traits<Matrixd<1, 1>>{};
  constexpr auto B_11 = get_block<0, 1, 0, 1>(B);
  STATIC_REQUIRE(B_11(0, 0) == 1.0);

  constexpr auto B_new = set_block<0, 1, 0, 1>(B, Mat11(-2.0));
  STATIC_REQUIRE(B_new(0, 0) == -2.0);
  STATIC_REQUIRE(B_new(0, 1) == 2.0);
  STATIC_REQUIRE(B_new(1, 0) == 1.0);
  STATIC_REQUIRE(B_new(1, 1) == 2.0);
}

TEST_CASE("Row and column slices preserve orientation", "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Matrixd<2, 2>{A, A};
  STATIC_REQUIRE(as_vector(get_n_rows<0, 1>(B)) == get_row(B, 0));
  STATIC_REQUIRE(all_equal(get_n_rows<0, 2>(B), B));
  STATIC_REQUIRE(get_n_cols<0, 1>(B) == transpose(get_col(B, 0)));
  STATIC_REQUIRE(all_equal(get_n_cols<0, 2>(B), B));

  constexpr auto B_col_0 = get_col(B, 0);
  STATIC_REQUIRE(B_col_0(0) == B(0, 0));
  STATIC_REQUIRE(B_col_0(1) == B(1, 0));
  constexpr auto B_col_1 = get_col(B, 1);
  STATIC_REQUIRE(B_col_1(0) == B(0, 1));
  STATIC_REQUIRE(B_col_1(1) == B(1, 1));
  constexpr auto B_row_0 = get_row(B, 0);
  STATIC_REQUIRE(B_row_0 == B.row(0));
  constexpr auto B_row_1 = get_row(B, 1);
  STATIC_REQUIRE(B_row_1 == B.row(1));

  constexpr auto BT = transpose(B);
  STATIC_REQUIRE(rows_equal_cols(BT, B));

  constexpr auto Mat13 = mat_traits<Matrixd<1, 3>>{};
  constexpr auto G = Mat13(1.0, 2.0, 3.0);
  constexpr auto Mat31 = mat_traits<Matrixd<3, 1>>{};
  constexpr auto H = Mat31(1.0, 2.0, 3.0);

  constexpr auto GT = transpose(G);
  constexpr auto HT = transpose(H);
  STATIC_REQUIRE(G == HT);
  STATIC_REQUIRE(GT == H);
}

TEST_CASE("Triangular extraction preserves the diagonal", "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Matrixd<2, 2>{A, A};
  constexpr auto BR = get_upper_right_triangular_matrix(B);
  constexpr auto BL = get_lower_left_triangular_matrix(B);
  STATIC_REQUIRE(BR(1, 0) == 0.0);
  STATIC_REQUIRE(BL(0, 1) == 0.0);
  STATIC_REQUIRE(get_diag(BR) == get_diag(BL));

  STATIC_REQUIRE(trace(B) == 3.0);
}

TEST_CASE("Complex Gram matrix trace equals squared Frobenius norm",
          "[vector_space]") {
  constexpr auto c = std::complex<double>(1.0, 2.0);  // 1 + 2i
  constexpr auto c_conj = std::conj(c);               // 1 - 2i
  constexpr auto d = std::complex<double>(5.0, -1.0); // 5 - 1i
  constexpr auto d_conj = std::conj(d);               // 5 + 1i
  constexpr auto J = Vectorcd<2>{c, d};
  constexpr auto K = Matrixcd<2, 2>{J, J};
  // K = [[c d]; [c d]] -> K^* = [[\bar{c} \bar{c}] [\bar{d} \bar{d}]]
  constexpr auto KH = conjugate_transpose(K);
  STATIC_REQUIRE(KH(0, 0) == c_conj);
  STATIC_REQUIRE(KH(0, 1) == c_conj);
  STATIC_REQUIRE(KH(1, 0) == d_conj);
  STATIC_REQUIRE(KH(1, 1) == d_conj);

  constexpr auto L = K * KH;
  STATIC_REQUIRE(L(0, 0) == c * c_conj + d * d_conj);
  STATIC_REQUIRE(L(0, 1) == c * c_conj + d * d_conj);
  STATIC_REQUIRE(L(1, 0) == c * c_conj + d * d_conj);
  STATIC_REQUIRE(L(1, 1) == c * c_conj + d * d_conj);
  STATIC_REQUIRE(Fro<Matrix<std::complex<double>, 2, 2>>()(K) ==
                 constexpr_sqrt_safe(trace(L).real()));
}

TEST_CASE("Identity has unit diagonal and zero off-diagonal entries",
          "[vector_space]") {
  constexpr auto I = make_identity<double, 3>();
  constexpr auto I_diag = get_diag(I);
  STATIC_REQUIRE(I_diag == Vectord<3>{1.0, 1.0, 1.0});
  constexpr auto OffDiag = I - make_diag(I_diag);
  constexpr auto Zeros = make_zeros<double, 3, 3>();
  STATIC_REQUIRE(all_equal(OffDiag, Zeros));

  STATIC_REQUIRE(I * I == I);

  STATIC_REQUIRE(Fro<Matrix<double, 3, 3>>()(I) ==
                 constexpr_sqrt_safe<double>(3));
}
