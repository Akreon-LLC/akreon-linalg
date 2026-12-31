/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <tuple>
#include <concepts>
#include <cstddef>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Arrowhead LDL preserves the Convex solve and apply interface",
          "[LDL]") {
  constexpr auto arrow = [](double shared) {
    ArrowheadMatrix<double, 2> M{};
    M.shared.ref(0, 0) = shared;
    M.diagonal[0].ref(0, 0) = -1;
    M.diagonal[1].ref(0, 0) = 1;
    return M;
  };
  constexpr config::FactorConfig<double> cfg{.tol = 1e-12};
  constexpr auto f = LDL(arrow(2), cfg);
  constexpr auto dense = LDL(arrow(2).to_dense(), cfg);
  constexpr Vectord<3> b{0.0, 3.0, 0.0};
  constexpr Matrix<double, 2, 3> A{b, Vectord<3>{4.0, 0.0, 0.0}};
  constexpr auto B = transpose(A);
  STATIC_REQUIRE(std::same_as<decltype(f.solve(b)), decltype(dense.solve(b))>);
  STATIC_REQUIRE(std::same_as<decltype(f.apply(B)), decltype(dense.apply(B))>);
  constexpr auto solved = f.solve(b);
  constexpr auto applied = f.apply(B);
  constexpr auto event = std::get<1>(solved);
  STATIC_REQUIRE(f.is_valid());
  STATIC_REQUIRE(event == NumericalEvent::INDEFINITE_FACTORIZATION);
  STATIC_REQUIRE_FALSE(is_fatal_event(event));
  STATIC_REQUIRE(std::get<1>(applied) == event);
  STATIC_REQUIRE(std::get<0>(solved)(1) == -3);
  STATIC_REQUIRE(std::get<0>(applied)(1, 0) == -3);
  STATIC_REQUIRE(std::get<0>(applied)(0, 1) == 2);
  STATIC_REQUIRE(std::get<1>(dense.solve(b)) == event);
  STATIC_REQUIRE(std::get<1>(dense.apply(B)) == event);
  constexpr auto failed = LDL(arrow(0), cfg);
  STATIC_REQUIRE_FALSE(failed.is_valid());
  STATIC_REQUIRE(is_fatal_event(std::get<1>(failed.solve(b))));
  STATIC_REQUIRE(is_fatal_event(std::get<1>(failed.apply(B))));
}

TEST_CASE("Arrowhead LDL updates shared rows across skipped local blocks",
          "[LDL]") {
  constexpr auto factor = [] {
    ArrowheadMatrix<double, 2, 2, 2> A{};
    for (std::size_t i = 0; i < 6; ++i) A.ref(i, i) = 4;
    A.ref(3, 2) = 2;
    A.ref(2, 0) = 1;
    A.ref(2, 1) = 2;
    A.ref(3, 0) = 0.5;
    A.ref(3, 1) = 1;
    return LDL(A);
  }();
  STATIC_REQUIRE(factor.is_valid());
  STATIC_REQUIRE(factor.D()(1, 1) == 3.);
  STATIC_REQUIRE(factor.D()(4, 4) == 3.75);
  STATIC_REQUIRE(factor.L()(5, 4) == -0.5 / 3.75);
}
