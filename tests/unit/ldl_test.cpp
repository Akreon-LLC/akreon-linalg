/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <tuple>
#include <limits>
#include <cstddef>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("LDL^T Factorization") {
  SECTION("Identity matrix factors exactly") {
    constexpr auto I = make_identity<double, 10>();
    constexpr auto ldl = LDL(I);
    STATIC_REQUIRE(ldl.is_valid());
    STATIC_REQUIRE(ldl.is_psd());
    STATIC_REQUIRE(get_diag(ldl.D()) == vector_traits<Vectord<10>>().fill(1.0));
    STATIC_REQUIRE(ldl.L() == make_identity<double, 10>());
  }

  SECTION("Zero matrix is rejected by LDL") {
    constexpr auto Z = Matrixd<6, 6>{};
    constexpr auto ldl = LDL(Z);
    STATIC_REQUIRE(!ldl.is_valid());
  }

  SECTION("Diagonal indefinite matrix factors and solves") {
    constexpr auto A_mat = mat_traits<Matrixd<4, 4>>();
    constexpr auto A = A_mat(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                             -1.0, 0.0, 0.0, 0.0, 0.0, -1.0);
    constexpr auto ldl = LDL(A);
    STATIC_REQUIRE(ldl.is_valid());
    STATIC_REQUIRE(ldl.is_ind());
    STATIC_REQUIRE(get_diag(ldl.D()) == Vectord<4>{1.0, 1.0, -1.0, -1.0});
    STATIC_REQUIRE(ldl.L() == make_identity<double, 4>());

    constexpr auto b = Vectord<4>{1.0, 1.0, 1.0, 1.0};
    constexpr auto solve_res = ldl.solve(b);
    constexpr auto x = std::get<0>(solve_res);
    constexpr auto event = std::get<1>(solve_res);
    STATIC_REQUIRE(event == linalg::NumericalEvent::INDEFINITE_FACTORIZATION);
    constexpr auto y = A * x;
    STATIC_REQUIRE(y == b);
  }

  SECTION("2x2 SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<2, 2>>();
    constexpr auto A = A_mat(4.0, 2.0, 2.0, 3.0);
    constexpr auto ldl = LDL(A);
    STATIC_REQUIRE(ldl.is_valid());
    STATIC_REQUIRE(ldl.is_psd());
    STATIC_REQUIRE(get_diag(ldl.D()) == Vectord<2>{4.0, 2.0});
    STATIC_REQUIRE(A == ldl.L() * (ldl.D() * transpose(ldl.L())));

    constexpr auto b = Vectord<2>{1.0, 2.0};
    constexpr auto solve_res = ldl.solve(b);
    constexpr auto x = std::get<0>(solve_res);
    constexpr auto event = std::get<1>(solve_res);
    STATIC_REQUIRE(event == linalg::NumericalEvent::NONE);
    constexpr auto y = A * x;
    STATIC_REQUIRE(y == b);
  }

  SECTION("4x4 SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<4, 4>>();
    constexpr auto A = A_mat(6.0, 2.0, 1.0, 0.0, 2.0, 5.0, 2.0, 1.0, 1.0, 2.0,
                             5.0, 2.0, 0.0, 1.0, 2.0, 6.0);
    constexpr auto ldl = LDL(A);
    STATIC_REQUIRE(ldl.is_valid());
    STATIC_REQUIRE(ldl.is_psd());
    STATIC_REQUIRE(L2<Vectord<4>>()(get_diag(ldl.D()) -
                                    Vectord<4>{6.0, 4.3333333333, 4.1923076923,
                                               5.146789}) < eps);
    STATIC_REQUIRE(A == ldl.L() * (ldl.D() * transpose(ldl.L())));

    constexpr auto b = Vectord<4>{1.0, 2.0, 3.0, 4.0};
    constexpr auto solve_res = ldl.solve(b);
    constexpr auto x = std::get<0>(solve_res);
    constexpr auto event = std::get<1>(solve_res);
    STATIC_REQUIRE(event == linalg::NumericalEvent::NONE);
    constexpr auto y = A * x;
    STATIC_REQUIRE(y == b);
  }

  SECTION("Determinant from LDL diagonal") {
    constexpr auto A_mat = mat_traits<Matrixd<4, 4>>();
    constexpr auto A = A_mat(1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0,
                             -3.0, 0.0, 0.0, 0.0, 0.0, 4.0);
    constexpr auto ldl = LDL(A);

    STATIC_REQUIRE(ldl.is_valid());
    STATIC_REQUIRE(get_diag(ldl.D()) == Vectord<4>{1.0, 2.0, -3.0, 4.0});
    STATIC_REQUIRE(ldl.det() == -24.0);
  }

  SECTION("Banded SPD") {
    constexpr auto A_mat = mat_traits<Matrixd<5, 5>>();
    constexpr auto A = A_mat(2.0, -1.0, 0.0, 0.0, 0.0, -1.0, 2.0, -1.0, 0.0,
                             0.0, 0.0, -1.0, 2.0, -1.0, 0.0, 0.0, 0.0, -1.0,
                             2.0, -1.0, 0.0, 0.0, 0.0, -1.0, 2.0);
    constexpr auto ldl = LDL(A);
    STATIC_REQUIRE(ldl.is_valid());
    STATIC_REQUIRE(ldl.is_psd());
    STATIC_REQUIRE(A == ldl.L() * (ldl.D() * transpose(ldl.L())));

    constexpr auto b = Vectord<5>{1.0, 2.0, 3.0, 4.0, 5.0};
    constexpr auto solve_res = ldl.solve(b);
    constexpr auto x = std::get<0>(solve_res);
    constexpr auto event = std::get<1>(solve_res);
    STATIC_REQUIRE(event == linalg::NumericalEvent::NONE);
    constexpr auto y = A * x;
    STATIC_REQUIRE(L2<Vectord<5>>()(y - b) < eps);
  }

  SECTION(
      "Coupled indefinite matrix reconstructs and solves within tolerance") {
    constexpr auto A_mat = mat_traits<Matrixd<4, 4>>();
    constexpr auto A = A_mat(2.0, 0.4, -0.2, 0.1, 0.4, -0.92, -0.38, 0.21, -0.2,
                             -0.38, 2.89, 0.91, 0.1, 0.21, 0.91, -1.8625);
    constexpr auto ldl = LDL(A);
    STATIC_REQUIRE(ldl.is_valid());
    STATIC_REQUIRE(ldl.is_ind());
    constexpr auto Reconstructed = ldl.L() * (ldl.D() * transpose(ldl.L()));
    /// (dakre) we can see no longer == but equals within tolerance
    STATIC_REQUIRE(all_equal(A, Reconstructed));

    constexpr auto b = Vectord<4>{-1.0, -2.0, -3.0, -4.0};
    constexpr auto solve_res = ldl.solve(b);
    constexpr auto x = std::get<0>(solve_res);
    constexpr auto event = std::get<1>(solve_res);
    STATIC_REQUIRE(event == linalg::NumericalEvent::INDEFINITE_FACTORIZATION);
    constexpr auto y = A * x;
    STATIC_REQUIRE(L2<Vectord<4>>()(y - b) < eps);
  }

  SECTION("Tiny leading pivot is rejected") {
    constexpr auto A_mat = mat_traits<Matrixd<3, 3>>();
    constexpr auto A = A_mat(1e-12, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, -1.0);
    constexpr auto ldl = LDL(A);
    STATIC_REQUIRE(!ldl.is_valid());
  }

  SECTION("Near-singular matrix is rejected") {
    constexpr auto A_mat = mat_traits<Matrixd<3, 3>>();
    constexpr auto A =
        A_mat(1.0, 0.999999, 0.0, 0.999999, 0.999998, 0.0, 0.0, 0.0, 1.0);
    constexpr auto ldl = LDL(A);
    STATIC_REQUIRE(!ldl.is_valid());
  }
}

TEST_CASE("LDL reconstructs a dense positive definite matrix") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(4.0, 2.0, -2.0, 2.0, 5.0, 1.0, -2.0, 1.0, 6.0);
  constexpr auto ldl = LDL(A);

  STATIC_REQUIRE(ldl.is_pd());
  STATIC_REQUIRE(all_equal(ldl.L() * ldl.D() * transpose(ldl.L()), A));
}

TEST_CASE("LDL rejects a zero final pivot after two positive pivots") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0);

  STATIC_REQUIRE_FALSE(LDL(A).is_valid());
}

TEST_CASE("LDL counts accepted pivots at the tolerance boundary by sign",
          "[LDL]") {
  constexpr auto A = [] {
    BandedMatrix<double, 2, 0> M{};
    M.ref(0, 0) = 1;
    M.ref(1, 1) = -0.5;
    return M;
  }();
  constexpr auto check = [](const auto& M) {
    const auto f = LDL(M, config::FactorConfig<double>{.tol = 0.5});
    if (!f.is_valid() || !f.is_ind()) return false;
    const auto [x, event] = f.solve(Vectord<2>{1.0, 1.0});
    const auto [Inverse, apply_event] = f.apply(make_identity<double, 2>());
    return event == NumericalEvent::INDEFINITE_FACTORIZATION &&
           x == Vectord<2>{1.0, -2.0} && apply_event == event &&
           Inverse(1, 1) == -2;
  };
  STATIC_REQUIRE(check(A));
  STATIC_REQUIRE(check(A.to_dense()));
}

TEST_CASE("LDL rejects zero and nonfinite pivots even at zero tolerance",
          "[LDL]") {
  constexpr auto rejected = [](double pivot) {
    const config::FactorConfig<double> cfg{.tol = 0};
    for (std::size_t j = 0; j < 2; ++j) {
      BandedMatrix<double, 2, 0> A{};
      A.ref(j, j) = pivot;
      A.ref(1 - j, 1 - j) = 1;
      if (LDL(A, cfg).is_valid() || LDL(A.to_dense(), cfg).is_valid())
        return false;
    }
    return true;
  };
  STATIC_REQUIRE(rejected(0.0));
  STATIC_REQUIRE(rejected(std::numeric_limits<double>::infinity()));
  // Updating the second dense pivot performs NaN arithmetic at runtime.
  REQUIRE(rejected(std::numeric_limits<double>::quiet_NaN()));
}

TEST_CASE("Dense LDL preserves unscaled input coefficients", "[LDL]") {
  STATIC_REQUIRE([] {
    Matrix<double, 2, 2> A{};
    A(0, 0) = A(1, 1) = 8;
    // Scaling 7 by sqrt(2) and back loses precision in double.
    A(0, 1) = A(1, 0) = 7;
    const auto f = LDL(A);
    A(1, 0) = 0;
    return f.is_valid() && f(0, 1) == 7 && f(1, 0) == 7 && f(1, 1) == 8;
  }());
}
