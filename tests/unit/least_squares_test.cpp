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

TEST_CASE("Least-squares solve recovers real and complex solutions",
          "[least_squares]") {
  SECTION("Real A") {
    constexpr auto Mat = mat_traits<Matrixd<3, 2>>{};
    constexpr auto A = Mat(1.0, 1.0, 1.0, 2.0, 1.0, 3.0);
    constexpr auto qr = QR(A);
    constexpr auto b = Vectord<3>{3.0, 5.0, 7.0};
    constexpr auto solve_res = qr.solve(b);
    constexpr auto x_tilde = std::get<0>(solve_res);
    constexpr auto flag = std::get<1>(solve_res);
    STATIC_REQUIRE(flag == NumericalEvent::NONE);

    STATIC_REQUIRE(euclidean_distance(x_tilde, Vectord<2>{1.0, 2.0}) <= eps);
  }

  SECTION("Complex A") {
    // (dakre) adding small eps to im part but otherwise same as before
    constexpr auto a = std::complex<double>(1.0, 1e-8);
    constexpr auto b = std::complex<double>(2.0, 0.0);
    constexpr auto c = std::complex<double>(3.0, 0.0);
    constexpr auto Mat = mat_traits<Matrixcd<3, 2>>{};
    constexpr auto A = Mat(a, a, a, b, a, c);
    constexpr auto qr = QR(A);
    constexpr auto Q = qr.Q();
    constexpr auto R = qr.R();
    STATIC_REQUIRE(std::same_as<decltype(Q), const Matrixcd<3, 3>>);
    STATIC_REQUIRE(std::same_as<decltype(R), const Matrixcd<3, 2>>);

    constexpr auto rank = qr.rank();
    STATIC_REQUIRE(rank == 2);

    constexpr auto QTQ = conjugate_transpose(Q) * Q;
    STATIC_REQUIRE(std::same_as<decltype(QTQ), const Matrixcd<3, 3>>);
    STATIC_REQUIRE(all_equal(QTQ, make_identity<std::complex<double>, 3>()));

    constexpr auto expected = Vectorcd<2>{1.0, 2.0};
    constexpr auto y = A * expected;
    constexpr auto solve_res = qr.solve(y);
    constexpr auto x_tilde = std::get<0>(solve_res);
    constexpr auto flag = std::get<1>(solve_res);
    STATIC_REQUIRE(flag == NumericalEvent::NONE);
    STATIC_REQUIRE(euclidean_distance(x_tilde, expected) <= eps);
  }
}

TEST_CASE("QR floors a small negative pivot and preserves its sign") {
  constexpr config::FactorConfig<double> settings{.floor_eps = 0.125};
  constexpr auto A = mat_traits<Matrixd<1, 1>>{}(-0.0625);
  constexpr auto result = QR(A, settings).solve(Vectord<1>{settings.floor_eps});
  STATIC_REQUIRE(std::get<1>(result) ==
                 NumericalEvent::NEAR_SINGULAR_TRIANGULAR_SOLVE);
  STATIC_REQUIRE(std::get<0>(result)(0) == -1.);
}

TEST_CASE("Least squares projects an inconsistent RHS onto the column space") {
  constexpr auto A = mat_traits<Matrixd<3, 2>>{}(1., 0., 0., 1., 1., 1.);
  constexpr auto b = Vectord<3>{3., 4., 4.};
  constexpr auto result = QR(A).solve(b);
  STATIC_REQUIRE(std::get<1>(result) == NumericalEvent::NONE);
  // The residual (1, 1, -1) is orthogonal to both columns.
  STATIC_REQUIRE(euclidean_distance(std::get<0>(result), Vectord<2>{2., 3.}) <=
                 eps);
}
