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
#include <akreon/linalg/linear_systems_support.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("LDL apply accepts multiple RHS columns with scalar proxies") {
  constexpr auto result = LDL(make_identity<float, 2>()).apply(ProxyRhs{});
  STATIC_REQUIRE(std::get<1>(result) == NumericalEvent::NONE);
  constexpr auto X = std::get<0>(result);
  STATIC_REQUIRE(X(0, 0) == 1 && X(0, 1) == 2);
  STATIC_REQUIRE(X(1, 0) == 3 && X(1, 1) == 4);
}

TEST_CASE("LDL cancels large terms before subtracting from the RHS", "[LDL]") {
  constexpr auto h = 0.75 * std::numeric_limits<double>::max();
  SECTION("Forward substitution") {
    constexpr Vectord<3> b{h, h, h};
    constexpr auto Arrow = [] {
      ArrowheadMatrix<double, 2> A{};
      A.ref(1, 1) = A.ref(2, 2) = 4;
      A.ref(0, 1) = -4;
      A.ref(0, 2) = 4;
      A.ref(0, 0) = 12;
      return A;
    }();
    // The last elimination row is h - (-h + h). Adding h to h first overflows.
    constexpr auto result = LDL(Arrow).solve(b);
    STATIC_REQUIRE(std::get<1>(result) == NumericalEvent::NONE);
    STATIC_REQUIRE(std::get<0>(result) == Vectord<3>{h / 4, h / 2, 0.0});

    constexpr auto packed = [](double coupling) {
      PackedSymmetricMatrix<double, 3> A{};
      A.ref(0, 0) = A.ref(1, 1) = 4;
      A.ref(2, 0) = coupling;
      A.ref(2, 1) = 4;
      A.ref(2, 2) = 12;
      return A;
    };
    constexpr auto check = [b](const auto& M) {
      const auto [y, status] = LDL(M).solve(b);
      return status == NumericalEvent::NONE &&
             y == Vectord<3>{h / 2, 0.0, h / 4};
    };
    STATIC_REQUIRE(check(packed(-4)));
    STATIC_REQUIRE(check(packed(-4).to_dense()));

    // Now h - (h + h) needs the RHS to participate in cancellation.
    // Exercise the overflow and retry at runtime.
    const auto [z, status] = LDL(packed(4)).solve(b);
    REQUIRE(status == NumericalEvent::NONE);
    REQUIRE(z == Vectord<3>{h / 2, h / 2, -h / 4});
    Matrix<double, 3, 2> B{};
    for (std::size_t i = 0; i < 3; ++i) B(i, 0) = b(i);
    const auto [X, event] = LDL(packed(4)).apply(B);
    REQUIRE(event == status);
    REQUIRE(get_col(X, 0) == z);
    REQUIRE(get_col(X, 1) == Vectord<3>{});
  }

  SECTION("Back substitution") {
    // D = I/4 and L(1,0) = -1, L(2,0) = 1. The diagonal solve gives (h,h,h).
    constexpr auto banded = [](double coupling) {
      BandedMatrix<double, 3, 2> A{};
      A.ref(0, 0) = 0.25;
      A.ref(1, 0) = A.ref(2, 1) = coupling;
      A.ref(2, 0) = 0.25;
      A.ref(1, 1) = A.ref(2, 2) = 0.5;
      return A;
    };
    constexpr auto result =
        LDL(banded(-0.25)).solve(Vectord<3>{h / 4, 0.0, h / 2});
    STATIC_REQUIRE(std::get<1>(result) == NumericalEvent::NONE);
    STATIC_REQUIRE(std::get<0>(result) == Vectord<3>{h, h, h});

    // The correction overflows before the runtime retry.
    const auto [y, status] =
        LDL(banded(0.25)).solve(Vectord<3>{h / 4, h / 2, h / 2});
    REQUIRE(status == NumericalEvent::NONE);
    REQUIRE(y == Vectord<3>{-h, h, h});
  }
}

TEST_CASE("LDL reports a fatal event for nonfinite solutions", "[LDL]") {
  constexpr auto A = [] {
    BlockDiagonalMatrix<double, 2, 1> M{};
    M.ref(0, 0) = -1;
    M.ref(1, 1) = 0.5;
    return M;
  }();
  STATIC_REQUIRE(LDL(A).is_ind());
  STATIC_REQUIRE(LDL(A.to_dense()).is_ind());
  STATIC_REQUIRE(is_fatal_event(NumericalEvent::NONFINITE_SOLUTION));
  // Overflow and NaN arithmetic need runtime evaluation.
  const auto check = [](const auto& M) {
    const auto f = LDL(M);
    for (double value : {std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
      const auto [x, event] = f.solve(Vectord<2>{1.0, value});
      REQUIRE(event == NumericalEvent::NONFINITE_SOLUTION);
      REQUIRE(x == Vectord<2>{});
      auto B = make_identity<double, 2>();
      B(1, 1) = value;
      const auto [Y, status] = f.apply(B);
      REQUIRE(status == event);
      REQUIRE(all_equal(Y, Matrix<double, 2, 2>{}));
    }
  };
  check(A);
  check(A.to_dense());
}

TEST_CASE("LDL solves coupled systems in original coordinates at compile time",
          "[LDL]") {
  STATIC_REQUIRE([] {
    ArrowheadMatrix<double, 2> A{};
    A.ref(0, 0) = 4;
    A.ref(1, 0) = 1;
    A.ref(2, 0) = 2;
    A.ref(1, 1) = 1;
    A.ref(2, 2) = 2;
    Vector<double, 3> b{};
    b(0) = 12;
    b(1) = 3;
    b(2) = 8;
    const auto solves = [&](const auto& M) {
      const auto [x, event] = LDL(M).solve(b);
      return event == NumericalEvent::NONE && constexpr_abs(x(0) - 1) < 1e-12 &&
             constexpr_abs(x(1) - 2) < 1e-12 && constexpr_abs(x(2) - 3) < 1e-12;
    };
    return solves(A) && solves(A.to_dense()) && b(0) == 12 && b(1) == 3 &&
           b(2) == 8;
  }());
}
