/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <tuple>
#include <cmath>
#include <limits>
#include <array>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

namespace {
template <class F>
concept SymmetricWoodburyBase = requires { typename SymmetricWoodbury<F>; };
} // namespace

TEST_CASE("FactorSolver requires a vector solution and numerical event") {
  using Base = LDL<BandedMatrix<double, 2, 0>>;
  struct MissingEvent : Base {
    Vector<double, 2> solve(const Vector<double, 2>&) const;
  };
  struct Noncopyable : Base {
    Noncopyable(const Noncopyable&) = delete;
  };
  STATIC_REQUIRE(FactorSolver<Noncopyable>);
  STATIC_REQUIRE_FALSE(SymmetricWoodburyBase<Noncopyable>);
  STATIC_REQUIRE(FactorSolver<Base>);
  STATIC_REQUIRE(FactorSolver<SymmetricWoodbury<Base>>);
  STATIC_REQUIRE_FALSE(FactorSolver<MissingEvent>);
  STATIC_REQUIRE_FALSE(FactorSolver<Matrixd<2, 2>>);
}

TEST_CASE("SymmetricWoodbury reuses a nondiagonal base for signed updates") {
  STATIC_REQUIRE([] {
    BandedMatrix<double, 3, 1> B{};
    for (size_t i = 0; i < 3; ++i) B.ref(i, i) = 4;
    B.ref(1, 0) = 1;
    B.ref(2, 1) = -1;
    const Vector<double, 3> u{1., 0., -1.};
    Matrix<double, 3, 2> R{};
    R(0, 0) = 3;
    R(2, 1) = -2;
    for (double alpha : {-0.5, 0., 2.}) {
      const SymmetricWoodbury factor(LDL{B}, u, alpha);
      if (!factor.is_valid()) return false;
      const auto [X, event] = factor.apply(R);
      if (event != NumericalEvent::NONE) return false;
      for (size_t j = 0; j < 2; ++j)
        for (size_t i = 0; i < 3; ++i) {
          double residual = -R(i, j);
          for (size_t k = 0; k < 3; ++k)
            residual += (B(i, k) + alpha * u(i) * u(k)) * X(k, j);
          if (constexpr_abs(residual) > 1e-12) return false;
        }
    }
    return true;
  }());
}

TEST_CASE("SymmetricWoodbury accepts a negative pivot and solves the updated "
          "system") {
  STATIC_REQUIRE([] {
    BandedMatrix<double, 2, 0> B{};
    B.ref(0, 0) = B.ref(1, 1) = 1.;
    using V = Vector<double, 2>;
    const SymmetricWoodbury factor(LDL{B}, V{1., 0.}, -2.);
    const auto [x, event] = factor.solve(V{3., 4.});
    return factor.is_valid() && factor.pivots()[0] == -1. &&
           event == NumericalEvent::NONE && x(0) == -3. && x(1) == 4.;
  }());
}

TEST_CASE("SymmetricWoodbury responses include only preceding updates") {
  STATIC_REQUIRE([] {
    BandedMatrix<double, 2, 0> B{};
    B.ref(0, 0) = 2.;
    B.ref(1, 1) = 4.;
    using V = Vector<double, 2>;
    const std::array U{V{1., 0.}, V{1., 1.}, V{1., 0.}};
    const SymmetricWoodbury factor(LDL{B}, U, 2.);
    if (!factor.is_valid()) return false;
    const auto& Z = factor.responses();
    return Z[0](0) == 0.5 && Z[0](1) == 0. && Z[1](0) == 0.25 &&
           Z[1](1) == 0.25 && Z[2](0) == 3. / 16 && Z[2](1) == -1. / 16;
  }());
}

TEST_CASE("SymmetricWoodbury rejects invalid bases and singular updates") {
  STATIC_REQUIRE([] {
    BandedMatrix<double, 2, 0> B{};
    const Vector<double, 2> u{1., 0.};
    if (SymmetricWoodbury(LDL{B}, u).is_valid()) return false;
    B.ref(0, 0) = 1;
    B.ref(1, 1) = 1;
    for (double a : {-1., -1. + std::numeric_limits<double>::epsilon()}) {
      const SymmetricWoodbury factor(LDL{B}, u, a);
      if (factor.is_valid() ||
          std::get<1>(factor.solve(u)) != NumericalEvent::FACTORIZATION_FAILED)
        return false;
    }
    return SymmetricWoodbury(LDL{B}, u).pivots()[0] == 2;
  }());
}

TEST_CASE("SymmetricWoodbury retries an overflowing projection") {
  BandedMatrix<double, 2, 0> B{};
  B.ref(0, 0) = 1;
  B.ref(1, 1) = 1;
  const Vector<double, 2> b{1e308, 0.};
  const SymmetricWoodbury factor(LDL{B}, Vector<double, 2>{2., 0.}, 2.);
  const auto [x, event] = factor.solve(b);
  REQUIRE(event == NumericalEvent::NONE);
  REQUIRE(std::abs(x(0) / 1e308 - 1. / 9) < 1e-15);
  B.ref(0, 0) = 0.1;
  const SymmetricWoodbury overflow(LDL{B}, Vector<double, 2>{});
  REQUIRE(std::get<1>(overflow.solve(b)) == NumericalEvent::NONFINITE_SOLUTION);
}

TEST_CASE("SymmetricWoodbury preserves a zero update and rejects loss of the "
          "unit term") {
  STATIC_REQUIRE([] {
    BandedMatrix<double, 2, 0> B{};
    B.ref(0, 0) = 1;
    B.ref(1, 1) = 1;
    const LDL base(B);
    const Vector<double, 2> b{1., 1.};
    const SymmetricWoodbury identity(base, Vector<double, 2>{1e308, 1e308}, 0.);
    const auto [x, event] = identity.solve(b);
    return event == NumericalEvent::NONE && x(0) == 1 && x(1) == 1 &&
           !SymmetricWoodbury(base, Vector<double, 2>{1e8, 0.}).is_valid();
  }());
}

TEST_CASE("SymmetricWoodbury eliminates coupled and dependent columns") {
  STATIC_REQUIRE([] {
    BandedMatrix<double, 3, 0> B{};
    for (size_t i = 0; i < 3; ++i) B.ref(i, i) = 1.;
    using V = Vector<double, 3>;
    const std::array U{V{1., 1., 0.}, V{0., 1., 1.}, V{1., 1., 0.}};
    const SymmetricWoodbury factor(LDL{B}, U, 2.);
    const V expected{1., 2., -1.};
    const auto [x, e] = factor.solve(V{13., 16., 1.});
    for (size_t i = 0; i < 3; ++i)
      if (constexpr_abs(x(i) - expected(i)) > 1e-12) return false;
    const std::array huge{V{6e7, 0., 0.}, V{0., 6e7, 0.}};
    if (SymmetricWoodbury(LDL{B}, huge).is_valid()) return false;
    const std::array singular{V{.5, 0., 0.}, V{0., 1., 0.}};
    return e == NumericalEvent::NONE &&
           !SymmetricWoodbury(LDL{B}, singular, -1.).is_valid();
  }());
}
