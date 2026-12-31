/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <tuple>
#include <concepts>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Vector addition, scaling and splice preserve components",
          "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Vectord<2>{-1.0, 5.0};
  constexpr auto C = add(A, B);
  constexpr auto D = A + B;
  STATIC_REQUIRE(C == D);
  STATIC_REQUIRE(C(0) == 0.0);
  STATIC_REQUIRE(C(1) == 7.0);

  constexpr auto split = splice<1>(A);
  STATIC_REQUIRE(std::get<0>(split)(0) == 1.0);
  STATIC_REQUIRE(std::get<1>(split)(0) == 2.0);

  constexpr double alpha = 2.0;
  constexpr auto E = alpha * A;
  constexpr auto F = scalar_multiplication(alpha, A);
  STATIC_REQUIRE(E == F);
  STATIC_REQUIRE(E(0) == 2.0);
  STATIC_REQUIRE(E(1) == 4.0);

  STATIC_REQUIRE(9.0 == inner_product(A, B));
}

TEST_CASE("Complex self inner product is real", "[vector_space]") {
  constexpr std::complex<double> c(1.0, 2.0);
  constexpr auto X = Vectorcd<5>{c, c, c, c, c};
  constexpr auto result = inner_product(X, X);
  STATIC_REQUIRE(result == std::complex<double>{25, 0});
}

TEST_CASE("Vector distances equal norms of the difference", "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Vectord<2>{-1.0, 5.0};
  constexpr auto G = A - B;
  STATIC_REQUIRE(G(0) == 2.0);
  STATIC_REQUIRE(G(1) == -3.0);
  STATIC_REQUIRE(inner_product(G, G) == 13.0);
  STATIC_REQUIRE(constexpr_abs(L2<Vector<double, 2>>()(G) -
                               constexpr_sqrt_safe(13.0)) < eps);
  STATIC_REQUIRE(L2<Vector<double, 2>>()(G) == euclidean_distance(A, B));
  STATIC_REQUIRE(L1<Vector<double, 2>>()(G) == 5.0);
  STATIC_REQUIRE(L1<Vector<double, 2>>()(G) == manhattan_distance(A, B));
  STATIC_REQUIRE(Linf<Vector<double, 2>>()(G) == 3.0);
}

TEST_CASE("Vector orientation determines the outer product", "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  constexpr auto B = Vectord<2>{-1.0, 5.0};
  constexpr auto G = A - B;
  constexpr auto GT = transpose(G);
  STATIC_REQUIRE(GT(0, 0) == 2.0);
  STATIC_REQUIRE(GT(1, 0) == -3.0);
  constexpr auto GTT = transpose(GT);
  STATIC_REQUIRE(as_vector(GTT) == G);

  constexpr auto G_col_vec = as_col_vector(G);
  constexpr auto G_row_vec = as_row_vector(G);
  STATIC_REQUIRE(std::same_as<decltype(G_col_vec), const ColVectord<2>>);
  STATIC_REQUIRE(std::same_as<decltype(G_row_vec), const RowVectord<2>>);

  constexpr auto G_outer_prod = outer_product(G_col_vec, G_row_vec);
  STATIC_REQUIRE(G_outer_prod(0, 0) == 4.0);
  STATIC_REQUIRE(G_outer_prod(0, 1) == -6.0);
  STATIC_REQUIRE(G_outer_prod(1, 0) == -6.0);
  STATIC_REQUIRE(G_outer_prod(1, 1) == 9.0);
}

TEST_CASE("Cross products follow the right hand rule", "[vector_space]") {
  constexpr auto Zeros = Vectord<3>(0.0, 0.0, 0.0);
  STATIC_REQUIRE(cross(Zeros, Zeros) == Zeros);

  constexpr auto ex = Vectord<3>(1.0, 0.0, 0.0);
  constexpr auto ey = Vectord<3>(0.0, 1.0, 0.0);
  constexpr auto ez = Vectord<3>(0.0, 0.0, 1.0);
  STATIC_REQUIRE(cross(ex, ey) == ez);
  STATIC_REQUIRE(cross(ey, ex) == -1.0 * ez);
  STATIC_REQUIRE(cross(ez, ex) == ey);
  STATIC_REQUIRE(cross(ex, ez) == -1.0 * ey);
  STATIC_REQUIRE(cross(ey, ez) == ex);
  STATIC_REQUIRE(cross(ez, ey) == -1.0 * ex);

  STATIC_REQUIRE(cross(Vectord<3>(1.0, 2.0, 3.0), Vectord<3>(4.0, 5.0, 6.0)) ==
                 Vectord<3>(-3.0, 6.0, -3.0));
}

TEST_CASE("Vector extrema report values and indices", "[vector_space]") {
  constexpr auto A = Vectord<2>{1.0, 2.0};
  STATIC_REQUIRE(min(A) == 1.0);
  STATIC_REQUIRE(max(A) == 2.0);
  STATIC_REQUIRE(arg_min(A) == 0);
  STATIC_REQUIRE(arg_max(A) == 1);
}
