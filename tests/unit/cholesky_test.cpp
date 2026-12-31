/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <cstddef>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>
#include <akreon/linalg/linear_systems_support.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Cholesky Factorization") {
  SECTION("Identity matrix factors exactly") {
    constexpr auto I = make_identity<double, 5>();
    constexpr auto chol = Cholesky(I);
    STATIC_REQUIRE(chol.is_valid());
    STATIC_REQUIRE(chol.is_psd());
    STATIC_REQUIRE(all_equal(chol.G(), make_identity<double, 5>()));
    STATIC_REQUIRE(all_equal(I, chol.G() * transpose(chol.G())));
  }

  SECTION("2x2 SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<2, 2>>();
    constexpr auto A = A_mat(4.0, 2.0, 2.0, 3.0);
    constexpr auto chol = Cholesky(A);
    constexpr auto G_exp = A_mat(2.0, 0.0, 1.0, constexpr_sqrt_safe(2.0));

    STATIC_REQUIRE(chol.is_valid());
    STATIC_REQUIRE(chol.is_psd());
    STATIC_REQUIRE(all_equal(chol.G(), G_exp));
    STATIC_REQUIRE(all_equal(A, chol.G() * transpose(chol.G())));
  }

  SECTION("4x4 SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<4, 4>>();
    constexpr auto A = A_mat(6.0, 2.0, 1.0, 0.0, 2.0, 5.0, 2.0, 1.0, 1.0, 2.0,
                             5.0, 2.0, 0.0, 1.0, 2.0, 6.0);
    constexpr auto chol = Cholesky(A);
    constexpr auto G_exp =
        A_mat(constexpr_sqrt_safe(6.0), 0.0, 0.0, 0.0, 0.8164965809,
              2.0816659995, 0.0, 0.0, 0.4082482905, 0.8006407690, 2.0475125622,
              0.0, 0.0, 0.4803844614, 0.7889497946, 2.2686535634);

    STATIC_REQUIRE(chol.is_valid());
    STATIC_REQUIRE(chol.is_psd());
    STATIC_REQUIRE(all_equal(chol.G(), G_exp, 1e-6));
    STATIC_REQUIRE(all_equal(A, chol.G() * transpose(chol.G()), 1e-6));
  }

  SECTION("Banded SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<5, 5>>();
    constexpr auto A = A_mat(2.0, -1.0, 0.0, 0.0, 0.0, -1.0, 2.0, -1.0, 0.0,
                             0.0, 0.0, -1.0, 2.0, -1.0, 0.0, 0.0, 0.0, -1.0,
                             2.0, -1.0, 0.0, 0.0, 0.0, -1.0, 2.0);
    constexpr auto chol = Cholesky(A);
    constexpr auto G_exp =
        A_mat(constexpr_sqrt_safe(2.0), 0.0, 0.0, 0.0, 0.0, -0.7071067812,
              1.2247448714, 0.0, 0.0, 0.0, 0.0, -0.8164965809, 1.1547005384,
              0.0, 0.0, 0.0, 0.0, -0.8660254038, 1.1180339887, 0.0, 0.0, 0.0,
              0.0, -0.8944271910, 1.0954451150);

    STATIC_REQUIRE(chol.is_valid());
    STATIC_REQUIRE(chol.is_psd());
    STATIC_REQUIRE(all_equal(chol.G(), G_exp, 1e-6));
    STATIC_REQUIRE(all_equal(A, chol.G() * transpose(chol.G()), 1e-6));
  }
}

TEST_CASE("Cholesky recovers the lower triangular factor of a dense product") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto G = Mat(2.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 1.0, 2.0);
  constexpr auto chol = Cholesky(G * transpose(G));

  STATIC_REQUIRE(chol.is_pd());
  STATIC_REQUIRE(all_equal(chol.G(), G));
}

TEMPLATE_TEST_CASE_SIG(
    "Dense factors update the final pivot from the first column",
    "[Cholesky][LDL]", ((std::size_t N), N), 9, 17) {
  constexpr auto A = first_and_last_coupled_matrix<N>();
  // Eliminating the first column reduces the last diagonal from 2 to 1.
  constexpr auto chol = Cholesky(A);
  STATIC_REQUIRE(chol.is_pd());
  STATIC_REQUIRE(all_equal(chol.G(), expected_coupled_cholesky_factor<N>()));

  constexpr auto ldl = LDL(A);
  STATIC_REQUIRE(ldl.is_pd());
  STATIC_REQUIRE(ldl.D()(N - 1, N - 1) == 1);
  STATIC_REQUIRE(ldl.det() == 1);
}
