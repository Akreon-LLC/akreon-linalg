/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <tuple>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Dense inverse reports a singular triangular solve for repeated rows",
          "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Matrixd<2, 2>{A, A};
  constexpr auto B_inv_res = MatrixInverse<decltype(B)>()(B);
  constexpr auto B_inv = std::get<0>(B_inv_res);
  constexpr auto B_inv_event = std::get<1>(B_inv_res);
  STATIC_REQUIRE(B_inv_event ==
                 linalg::NumericalEvent::NEAR_SINGULAR_TRIANGULAR_SOLVE);
  STATIC_REQUIRE(B_inv == Matrixd<2, 2>{});
}

TEST_CASE("Dense inverse recovers the identity", "[vector_space]") {
  constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
  constexpr auto Z = Mat(1.0, 2.0, 3.0, 4.0);
  constexpr auto Z_inv_res = MatrixInverse<decltype(Z)>()(Z);
  constexpr auto Z_inv = std::get<0>(Z_inv_res);
  constexpr auto Z_inv_event = std::get<1>(Z_inv_res);
  STATIC_REQUIRE(Z_inv_event == linalg::NumericalEvent::NONE);
  constexpr auto Z_Z_inv = Z * Z_inv;
  STATIC_REQUIRE(all_equal(Z_Z_inv, make_identity<double, 2>()));
}

TEST_CASE("Positive definite inverse is symmetric and two-sided",
          "[vector_space]") {
  constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
  constexpr auto S = Mat(4.0, 2.0, 2.0, 3.0);
  constexpr auto S_inv_res = SymmetricMatrixInverse<decltype(S)>()(S);
  constexpr auto S_inv = std::get<0>(S_inv_res);
  constexpr auto S_inv_event = std::get<1>(S_inv_res);
  STATIC_REQUIRE(S_inv_event == linalg::NumericalEvent::NONE);
  constexpr auto S_inv_exp = Mat(0.375, -0.25, -0.25, 0.5);
  STATIC_REQUIRE(all_equal(S_inv, S_inv_exp));
  STATIC_REQUIRE(all_equal(S * S_inv, make_identity<double, 2>()));
  STATIC_REQUIRE(all_equal(S_inv * S, make_identity<double, 2>()));
  STATIC_REQUIRE(all_equal(S_inv, transpose(S_inv)));
}

TEST_CASE("Scalar symmetric inverse returns the reciprocal", "[vector_space]") {
  constexpr auto Mat11 = mat_traits<Matrixd<1, 1>>{};
  constexpr auto S_1x1 = Mat11(4.0);
  constexpr auto S_1x1_inv_res =
      SymmetricMatrixInverse<decltype(S_1x1)>()(S_1x1);
  constexpr auto S_1x1_inv = std::get<0>(S_1x1_inv_res);
  constexpr auto S_1x1_inv_event = std::get<1>(S_1x1_inv_res);
  STATIC_REQUIRE(S_1x1_inv_event == linalg::NumericalEvent::NONE);
  STATIC_REQUIRE(S_1x1_inv(0, 0) == 0.25);
}

TEST_CASE("Singular symmetric inverses report factorization failure",
          "[vector_space]") {
  constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
  constexpr auto Mat11 = mat_traits<Matrixd<1, 1>>{};
  constexpr auto S_1x1_zero = Mat11(0.0);
  constexpr auto S_1x1_zero_inv_res =
      SymmetricMatrixInverse<decltype(S_1x1_zero)>()(S_1x1_zero);
  constexpr auto S_1x1_zero_inv_event = std::get<1>(S_1x1_zero_inv_res);
  STATIC_REQUIRE(S_1x1_zero_inv_event ==
                 linalg::NumericalEvent::FACTORIZATION_FAILED);

  constexpr auto S_singular = Mat(1.0, 0.0, 0.0, 0.0);
  constexpr auto S_singular_inv_res =
      SymmetricMatrixInverse<decltype(S_singular)>()(S_singular);
  constexpr auto S_singular_inv_event = std::get<1>(S_singular_inv_res);
  STATIC_REQUIRE(S_singular_inv_event ==
                 linalg::NumericalEvent::FACTORIZATION_FAILED);
}
