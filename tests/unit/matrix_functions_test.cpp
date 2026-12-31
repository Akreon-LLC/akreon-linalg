/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <tuple>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Matrix square root", "[matrix_sqrt]") {
  SECTION("2x2 diagonal") {
    constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
    constexpr auto A = Mat(4.0, 0.0, 0.0, 9.0);
    constexpr auto A_sqrt_res = MatrixSqrt<decltype(A)>()(A);
    constexpr auto A_sqrt = std::get<0>(A_sqrt_res);
    constexpr auto A_inv_sqrt = std::get<1>(A_sqrt_res);
    constexpr auto A_sqrt_exp = Mat(2.0, 0.0, 0.0, 3.0);
    constexpr auto A_inv_sqrt_exp = Mat(0.5, 0.0, 0.0, 1.0 / 3.0);

    STATIC_REQUIRE(all_equal(A_sqrt, A_sqrt_exp, 1e-5));
    STATIC_REQUIRE(all_equal(A_inv_sqrt, A_inv_sqrt_exp, 1e-5));
    STATIC_REQUIRE(all_equal(A_sqrt * A_sqrt, A, 1e-5));
    STATIC_REQUIRE(
        all_equal(A_inv_sqrt * A_sqrt, make_identity<double, 2>(), 1e-5));
  }

  SECTION("3x3 diagonal") {
    constexpr auto A_mat = mat_traits<Matrixd<3, 3>>();
    constexpr auto A = A_mat(1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 16.0);
    constexpr auto A_sqrt_res = MatrixSqrt<decltype(A)>()(A);
    constexpr auto A_sqrt = std::get<0>(A_sqrt_res);
    constexpr auto A_inv_sqrt = std::get<1>(A_sqrt_res);
    constexpr auto A_sqrt_exp =
        A_mat(1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0);
    constexpr auto A_inv_sqrt_exp =
        A_mat(1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25);

    STATIC_REQUIRE(all_equal(A_sqrt, A_sqrt_exp, 1e-5));
    STATIC_REQUIRE(all_equal(A_inv_sqrt, A_inv_sqrt_exp, 1e-5));
    STATIC_REQUIRE(all_equal(A_sqrt * A_sqrt, A, 1e-5));
    STATIC_REQUIRE(
        all_equal(A_inv_sqrt * A_sqrt, make_identity<double, 3>(), 1e-5));
  }

  SECTION("2x2 SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<2, 2>>();
    constexpr auto A = A_mat(4.0, 2.0, 2.0, 3.0);
    constexpr auto A_sqrt_res = MatrixSqrt<decltype(A)>()(A);
    constexpr auto A_sqrt = std::get<0>(A_sqrt_res);
    constexpr auto A_inv_sqrt = std::get<1>(A_sqrt_res);

    STATIC_REQUIRE(all_equal(A_sqrt * A_sqrt, A, 1e-5));
    STATIC_REQUIRE(all_equal(A_sqrt, transpose(A_sqrt), 1e-5));
    STATIC_REQUIRE(
        all_equal(A_inv_sqrt * A_sqrt, make_identity<double, 2>(), 1e-5));
  }

  SECTION("3x3 SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<3, 3>>();
    constexpr auto A = A_mat(4.0, 2.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 9.0);
    constexpr auto A_sqrt_res = MatrixSqrt<decltype(A)>()(A);
    constexpr auto A_sqrt = std::get<0>(A_sqrt_res);
    constexpr auto A_inv_sqrt = std::get<1>(A_sqrt_res);

    STATIC_REQUIRE(all_equal(A_sqrt * A_sqrt, A, 1e-5));
    STATIC_REQUIRE(all_equal(A_sqrt, transpose(A_sqrt), 1e-5));
    STATIC_REQUIRE(
        all_equal(A_inv_sqrt * A_sqrt, make_identity<double, 3>(), 1e-5));
  }

  SECTION("4x4 diagonal") {
    constexpr auto A_mat = mat_traits<Matrixd<4, 4>>();
    constexpr auto A = A_mat(1.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0,
                             9.0, 0.0, 0.0, 0.0, 0.0, 16.0);
    constexpr auto A_sqrt_res = MatrixSqrt<decltype(A)>()(A);
    constexpr auto A_sqrt = std::get<0>(A_sqrt_res);
    constexpr auto A_inv_sqrt = std::get<1>(A_sqrt_res);
    constexpr auto A_sqrt_exp = A_mat(1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0,
                                      0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0);
    constexpr auto A_inv_sqrt_exp =
        A_mat(1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 0.0,
              0.0, 0.0, 0.0, 0.25);

    STATIC_REQUIRE(all_equal(A_sqrt, A_sqrt_exp, 1e-5));
    STATIC_REQUIRE(all_equal(A_inv_sqrt, A_inv_sqrt_exp, 1e-5));
    STATIC_REQUIRE(all_equal(A_sqrt * A_sqrt, A, 1e-5));
    STATIC_REQUIRE(
        all_equal(A_inv_sqrt * A_sqrt, make_identity<double, 4>(), 1e-5));
  }

  SECTION("4x4 SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<4, 4>>();
    constexpr auto A = A_mat(6.0, 2.0, 1.0, 0.0, 2.0, 5.0, 2.0, 1.0, 1.0, 2.0,
                             5.0, 2.0, 0.0, 1.0, 2.0, 6.0);
    constexpr auto A_sqrt_res = MatrixSqrt<decltype(A)>()(A);
    constexpr auto A_sqrt = std::get<0>(A_sqrt_res);
    constexpr auto A_inv_sqrt = std::get<1>(A_sqrt_res);

    STATIC_REQUIRE(all_equal(A_sqrt * A_sqrt, A, 1e-5));
    STATIC_REQUIRE(all_equal(A_sqrt, transpose(A_sqrt), 1e-5));
    STATIC_REQUIRE(
        all_equal(A_inv_sqrt * A_sqrt, make_identity<double, 4>(), 1e-5));
  }
}

TEST_CASE("Matrix exponential solves constant linear ODEs", "[dot(x) = Ax]") {
  SECTION("Zero matrix -> Identity") {
    constexpr auto Z = Matrix<double, 2, 2>{};
    constexpr auto E = matrix_exp(Z);
    constexpr auto I = make_identity<std::complex<double>, 2>();
    STATIC_REQUIRE(all_equal(E, I));
  }

  SECTION("Identity matrix -> e * I") {
    constexpr auto I = make_identity<std::complex<double>, 2>();
    constexpr auto E = matrix_exp(I);
    constexpr auto Expected = constexpr_exp(1.0) * I;
    STATIC_REQUIRE(all_equal(E, Expected));
  }

  SECTION("Matrix exponential of Jordan block") {
    constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
    constexpr auto A = Mat(2.0, 1.0, 0.0, 2.0);
    constexpr double e2 = constexpr_exp(2.0);
    constexpr auto ComplexMat = mat_traits<Matrixcd<2, 2>>{};
    constexpr auto Expected = ComplexMat(e2, e2, 0.0, e2);
    constexpr auto E = matrix_exp(A);
    STATIC_REQUIRE(all_equal(E, Expected));
  }

  SECTION("Three-element Jordan chain retains the quadratic term") {
    constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
    constexpr auto A = Mat(0.0, 0.5, 0.0, 0.0, 0.0, -0.75, 0.0, 0.0, 0.0);
    constexpr auto ComplexMat = mat_traits<Matrixcd<3, 3>>{};
    constexpr auto Expected =
        ComplexMat(1.0, 0.5, -0.1875, 0.0, 1.0, -0.75, 0.0, 0.0, 1.0);
    constexpr auto E = matrix_exp(A);
    STATIC_REQUIRE(all_equal(E, Expected, 1e-8));
  }
}
