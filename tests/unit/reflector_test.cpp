/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Householder vectors", "[householder]") {
  SECTION("Real householder vector") {
    constexpr Vector<double, 4> x{1.0, 2.0, 3.0, 4.0};
    constexpr auto h = HouseholderVector(x);
    constexpr auto beta = h.beta;
    constexpr auto v = h.v;

    constexpr auto I = make_identity<double, 4>();
    constexpr auto P =
        I - beta * outer_product(as_col_vector(v), as_row_vector(v));
    STATIC_REQUIRE(all_equal(transpose(P) * P, I));

    constexpr auto Px = P * x;
    constexpr auto expected = Vectord<4>{-5.477225575051661, 0.0, 0.0, 0.0};
    STATIC_REQUIRE(euclidean_distance(Px, expected) <= eps);
  }

  SECTION("Complex householder vector (all real)") {
    constexpr std::complex<double> a(1.0, 0.0);
    constexpr std::complex<double> b(2.0, 0.0);
    constexpr std::complex<double> c(3.0, 0.0);
    constexpr std::complex<double> d(4.0, 0.0);
    constexpr Vector<std::complex<double>, 4> x{a, b, c, d};

    constexpr auto h = HouseholderVector(x);
    constexpr auto beta = h.beta;
    constexpr auto v = h.v;

    constexpr auto I = make_identity<std::complex<double>, 4>();
    constexpr auto P =
        I - beta * outer_product(as_col_vector(v), as_row_vector(conjugate(v)));
    STATIC_REQUIRE(all_equal(conjugate_transpose(P) * P, I));

    // (dakre) complex case reflects in opp dir as reals maybe monitor more as
    // time goes on
    constexpr auto Px = P * x;
    constexpr std::complex<double> e(-5.477225575051661, 0.0);
    constexpr std::complex<double> f(0.0, 0.0);
    constexpr auto expected = Vectorcd<4>{e, f, f, f};
    STATIC_REQUIRE(euclidean_distance(Px, expected) <= eps);
  }

  SECTION("Complex householder vector") {
    constexpr std::complex<double> a(1.0, 2.0);
    constexpr std::complex<double> b(3.0, 4.0);
    constexpr Vector<std::complex<double>, 2> x{a, b};

    constexpr auto h = HouseholderVector(x);
    constexpr auto beta = h.beta;
    constexpr auto v = h.v;

    constexpr auto I = make_identity<std::complex<double>, 2>();
    constexpr auto P =
        I - beta * outer_product(as_col_vector(v), as_row_vector(conjugate(v)));
    STATIC_REQUIRE(all_equal(conjugate_transpose(P) * P, I));
  }
}

TEST_CASE("Hessenberg matrices", "[hessenberg]") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
  constexpr auto H_mat = Hessenberg(A);
  constexpr auto H = H_mat.H();
  constexpr auto beta = H_mat.beta;
  STATIC_REQUIRE(constexpr_abs(beta(0)) > 0.0);
  STATIC_REQUIRE(constexpr_abs(beta(1)) == 0.0);
  STATIC_REQUIRE(constexpr_abs(beta(2)) == 0.0);
  STATIC_REQUIRE(H(2, 0) == 0.0);
  STATIC_REQUIRE(H(0, 0) == H_mat(0, 0));
  STATIC_REQUIRE(H(0, 1) == H_mat(0, 1));
  STATIC_REQUIRE(H(0, 2) == H_mat(0, 2));
  STATIC_REQUIRE(H(1, 0) == H_mat(1, 0));
  STATIC_REQUIRE(H(1, 1) == H_mat(1, 1));
  STATIC_REQUIRE(H(1, 2) == H_mat(1, 2));
  STATIC_REQUIRE(H(0, 2) == H_mat(0, 2));
  STATIC_REQUIRE(H(1, 2) == H_mat(1, 2));
  STATIC_REQUIRE(H(2, 2) == H_mat(2, 2));

  constexpr auto U = H_mat.U();
  constexpr auto UTU = transpose(U) * U;
  STATIC_REQUIRE(all_equal(UTU, make_identity<double, 3>()));

  STATIC_REQUIRE(all_equal(H, transpose(U) * A * U));
}

TEST_CASE("Householder reflection of a negative axis vector is orthogonal",
          "[householder][regression]") {
  constexpr auto x = Vectord<3>{-2.0, 0.0, 0.0};
  constexpr auto reflector = HouseholderVector(x);
  constexpr auto I = make_identity<double, 3>();
  constexpr auto P =
      I - reflector.beta * outer_product(as_col_vector(reflector.v),
                                         as_row_vector(reflector.v));
  STATIC_REQUIRE(reflector.beta == 2.0);
  STATIC_REQUIRE(P * x == Vectord<3>{2.0, 0.0, 0.0});
  STATIC_REQUIRE(transpose(P) * P == I);
}

TEST_CASE("Householder remains orthogonal with a tiny tail near deflation",
          "[householder][regression]") {
  // Squaring the old positive-leading cancellation term underflowed in float.
  constexpr auto x = Vector<float, 3>{1.0f, 1e-12f, -2e-12f};
  constexpr auto reflector = HouseholderVector(x);
  constexpr auto I = make_identity<float, 3>();
  constexpr auto P =
      I - reflector.beta * outer_product(as_col_vector(reflector.v),
                                         as_row_vector(reflector.v));
  STATIC_REQUIRE(all_equal(transpose(P) * P, I, 1e-6f));
  STATIC_REQUIRE(all_equal(P * x, Vector<float, 3>{-1.0f, 0.0f, 0.0f}, 1e-6f));
}
