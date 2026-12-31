/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <concepts>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("SVD reconstructs matrices and reports singular values",
          "[A = U Sigma VT]") {
  SECTION("Known SVD") {
    constexpr auto Mat = mat_traits<Matrixd<3, 2>>{};
    constexpr auto A = Mat(1.0, 0.0, 0.0, 2.0, 0.0, 0.0);
    constexpr auto result = SVD(A);
    STATIC_REQUIRE(result.converged);
    constexpr auto U = result.U;
    constexpr auto S = result.S;
    constexpr auto VT = result.VT;
    STATIC_REQUIRE(std::same_as<decltype(U), const Matrixcd<3, 3>>);
    STATIC_REQUIRE(std::same_as<decltype(S), const Matrixd<3, 2>>);
    STATIC_REQUIRE(std::same_as<decltype(VT), const Matrixcd<2, 2>>);
    STATIC_REQUIRE(euclidean_distance(get_diag(S), Vectord<2>{2.0, 1.0}) <=
                   eps);

    constexpr auto UTU = conjugate_transpose(U) * U;
    STATIC_REQUIRE(all_equal(get_n_rows<0, 2>(get_n_cols<0, 2>(UTU)),
                             make_identity<std::complex<double>, 2>()));

    constexpr auto VTV = VT * conjugate_transpose(VT);
    STATIC_REQUIRE(all_equal(VTV, make_identity<std::complex<double>, 2>()));

    constexpr auto USVT = U * (as_complex_matrix(S) * VT);
    STATIC_REQUIRE(all_equal(as_complex_matrix(A), USVT));
  }

  SECTION("Zeros case") {
    constexpr auto Z1 = make_zeros<double, 2, 2>();
    constexpr auto all_zeros = [](const auto& Z) {
      bool rc = true;
      for (const auto& elem : Z) rc &= elem == 0;
      return rc;
    };
    STATIC_REQUIRE(all_zeros(Z1));
    constexpr auto result = SVD(Z1);
    STATIC_REQUIRE(result.converged);
    constexpr auto U = result.U;
    constexpr auto S = result.S;
    constexpr auto VT = result.VT;
    STATIC_REQUIRE(std::same_as<decltype(U), const Matrixcd<2, 2>>);
    STATIC_REQUIRE(std::same_as<decltype(S), const Matrixd<2, 2>>);
    STATIC_REQUIRE(std::same_as<decltype(VT), const Matrixcd<2, 2>>);
    STATIC_REQUIRE(all_zeros(S));

    constexpr auto I = make_identity<std::complex<double>, 2>();
    STATIC_REQUIRE(all_equal(VT * conjugate_transpose(VT), I));
    STATIC_REQUIRE(all_equal(conjugate_transpose(U) * U, I));
  }

  SECTION("Complex hermitian A") {
    constexpr auto a = std::complex<double>(2.0, 0.0);
    constexpr auto b = std::complex<double>(3.0, 1.0);
    constexpr auto c = std::complex<double>(4.0, 0.0);
    constexpr auto Mat = mat_traits<Matrixcd<2, 2>>{};
    constexpr auto A = Mat(a, b, std::conj(b), c);

    constexpr auto d = double(3 + constexpr_sqrt_safe(11.0));
    constexpr auto e = constexpr_abs(double(3 - constexpr_sqrt_safe(11.0)));
    constexpr auto Expected = make_diag(Vectord<2>{d, e});

    constexpr auto result = SVD(A);
    STATIC_REQUIRE(result.converged);
    constexpr auto U = result.U;
    constexpr auto S = result.S;
    constexpr auto VT = result.VT;
    STATIC_REQUIRE(std::same_as<decltype(U), const Matrixcd<2, 2>>);
    STATIC_REQUIRE(std::same_as<decltype(S), const Matrixd<2, 2>>);
    STATIC_REQUIRE(std::same_as<decltype(VT), const Matrixcd<2, 2>>);

    // (dakre) since A is hermitian its singular values are equivalent to the
    // abs value of the eigenvalues of A
    STATIC_REQUIRE(all_equal(S, Expected));

    constexpr auto I = make_identity<std::complex<double>, 2>();

    constexpr auto UTU = conjugate_transpose(U) * U;
    STATIC_REQUIRE(all_equal(UTU, I));

    constexpr auto VTV = VT * conjugate_transpose(VT);
    STATIC_REQUIRE(all_equal(VTV, I));

    constexpr auto USVT = U * (as_complex_matrix(S) * VT);
    STATIC_REQUIRE(all_equal(A, USVT));
  }
}

TEST_CASE("Float SVD retains a small nonzero singular direction",
          "[svd][regression]") {
  // Forming A^T A can round its smallest eigenvalue to zero or below, even
  // though A has full rank. Recovering sigma from A*v preserves this direction.
  constexpr auto Mat = mat_traits<Matrixf<2, 2>>{};
  constexpr auto A = Mat(1.0f, 1.0f, 1.0f, 1.0001f);
  constexpr auto result = SVD(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(result.S(1, 1) > 0.0f);
  STATIC_REQUIRE(all_equal(as_complex_matrix(A),
                           result.U * (as_complex_matrix(result.S) * result.VT),
                           1e-5f));
}
