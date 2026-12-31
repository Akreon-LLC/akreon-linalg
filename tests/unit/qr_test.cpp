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

TEST_CASE("QR reconstructs real and complex matrices", "[A = QR]") {
  SECTION("Real A") {
    constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
    constexpr auto A = Mat(1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0);
    constexpr auto qr = QR(A);
    constexpr auto Q = qr.Q();
    constexpr auto R = qr.R();
    constexpr auto A_prime = Q * R;
    STATIC_REQUIRE(all_equal(A_prime, A));

    STATIC_REQUIRE(R(1, 0) == 0);
    STATIC_REQUIRE(R(2, 0) == 0);
    STATIC_REQUIRE(R(2, 1) == 0);

    constexpr auto QTQ = transpose(Q) * Q;
    STATIC_REQUIRE(all_equal(QTQ, make_identity<double, 3>()));
  }

  SECTION("Real A m > n") {
    constexpr auto Mat = mat_traits<Matrixd<3, 2>>{};
    constexpr auto A = Mat(1.0, 1.0, 1.0, 0.0, 1.0, 0.0);
    constexpr auto qr = QR(A);
    constexpr auto Q = qr.Q();
    constexpr auto R = qr.R();
    STATIC_REQUIRE(std::same_as<decltype(Q), const Matrixd<3, 3>>);
    STATIC_REQUIRE(std::same_as<decltype(R), const Matrixd<3, 2>>);
    constexpr auto A_prime = Q * R;
    STATIC_REQUIRE(all_equal(A_prime, A));

    constexpr auto rank = qr.rank();
    STATIC_REQUIRE(rank == 2);

    constexpr auto QTQ = transpose(Q) * Q;
    STATIC_REQUIRE(std::same_as<decltype(QTQ), const Matrixd<3, 3>>);
    STATIC_REQUIRE(all_equal(QTQ, make_identity<double, 3>()));
  }

  SECTION("Wide real matrix via QR of its transpose") {
    constexpr auto Mat = mat_traits<Matrixd<2, 3>>{};
    constexpr auto A = Mat(1.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    constexpr auto qr = QR(transpose(A));
    constexpr auto Q = transpose(qr.Q());
    constexpr auto L = transpose(qr.R());
    STATIC_REQUIRE(std::same_as<decltype(Q), const Matrixd<3, 3>>);
    STATIC_REQUIRE(std::same_as<decltype(L), const Matrixd<2, 3>>);
    constexpr auto A_prime = L * Q;
    STATIC_REQUIRE(all_equal(A_prime, A));

    constexpr auto rank = qr.rank();
    STATIC_REQUIRE(rank == 2);
  }

  SECTION("Complex A") {
    constexpr auto a = std::complex<double>(2.0, 0.0);
    constexpr auto b = std::complex<double>(3.0, 1.0);
    constexpr auto c = std::complex<double>(4.0, 0.0);
    constexpr auto Mat = mat_traits<Matrixcd<2, 2>>{};
    constexpr auto A = Mat(a, b, std::conj(b), c);
    constexpr auto qr = QR(A);
    constexpr auto Q = qr.Q();
    constexpr auto R = qr.R();
    constexpr auto A_prime = Q * R;
    STATIC_REQUIRE(all_equal(A_prime, A));

    constexpr auto zero = std::complex<double>(0.0, 0.0);
    STATIC_REQUIRE(R(1, 0) == zero);

    constexpr auto QTQ = conjugate_transpose(Q) * Q;
    STATIC_REQUIRE(all_equal(QTQ, make_identity<std::complex<double>, 2>()));
    STATIC_REQUIRE(2 == qr.rank());
  }
}

TEST_CASE("QR preserves complex reflector phases in its packed representation",
          "[qr][regression]") {
  constexpr auto Mat = mat_traits<Matrixcd<3, 2>>{};
  constexpr auto A =
      Mat(std::complex<double>(1.0, 2.0), std::complex<double>(3.0, -1.0),
          std::complex<double>(-2.0, 1.0), std::complex<double>(0.0, 4.0),
          std::complex<double>(2.0, -3.0), std::complex<double>(1.0, 1.0));
  constexpr auto result = QR(A);
  STATIC_REQUIRE(all_equal(result.Q() * result.R(), A));
  STATIC_REQUIRE(all_equal(conjugate_transpose(result.Q()) * result.Q(),
                           make_identity<std::complex<double>, 3>()));
}

TEST_CASE("Complex QR preserves a small leading phase", "[qr][regression]") {
  constexpr auto Mat = mat_traits<Matrixcd<2, 2>>{};
  constexpr auto A = Mat(0.003965974050843096, -0.9999921354939889,
                         0.9999921354939888, 0.003965974050843096);
  constexpr auto qr = QR(A);
  constexpr auto Q = qr.Q();
  STATIC_REQUIRE(all_equal(conjugate_transpose(Q) * Q,
                           make_identity<std::complex<double>, 2>(), 1e-9));
  STATIC_REQUIRE(all_equal(Q * qr.R(), A, 1e-9));
  constexpr auto inverse = MatrixInverse<decltype(A)>()(A);
  STATIC_REQUIRE(std::get<1>(inverse) == NumericalEvent::NONE);
  STATIC_REQUIRE(all_equal(A * std::get<0>(inverse),
                           make_identity<std::complex<double>, 2>(), 1e-9));
}

TEST_CASE("QR of a zero scalar has identity Q and zero R") {
  constexpr auto Mat = mat_traits<Matrixd<1, 1>>{};
  constexpr auto A = Mat(0.0);
  constexpr auto qr = QR(A);
  constexpr auto Q = qr.Q();
  constexpr auto R = qr.R();
  STATIC_REQUIRE(Q(0, 0) == 1.0);
  STATIC_REQUIRE(R(0, 0) == 0.0);
}
