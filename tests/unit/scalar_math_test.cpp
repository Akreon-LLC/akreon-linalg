/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <cmath>
#include <limits>
#include <array>
#include <cstddef>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Square roots retain constexpr support and runtime precision",
          "[math]") {
  STATIC_REQUIRE(try_sqrt(9.0).value() == 3.0);
  STATIC_REQUIRE(sqrt_or(-1.0, 4.0) == 4.0);
  STATIC_REQUIRE(constexpr_abs(try_sqrt(2.0).value() - 1.4142135623730951) <
                 1e-15);
  // Force runtime evaluation even when the optimizer knows the input.
  volatile double tiny = 1e-24;
  REQUIRE(try_sqrt(tiny).value() == std::sqrt(tiny));
  REQUIRE(sqrt_or(-1., double(tiny)) == tiny);
  volatile float large = std::numeric_limits<float>::max();
  REQUIRE(try_sqrt(large).value() == std::sqrt(large));
  REQUIRE_FALSE(try_sqrt(std::numeric_limits<double>::quiet_NaN()).has_value());
}

TEST_CASE("Constexpr square roots preserve scale at floating-point extremes",
          "[math]") {
  auto check = []<class T>() {
    using Limits = std::numeric_limits<T>;
    for (T x : {Limits::denorm_min(), Limits::min(), T(1e-24), Limits::max()}) {
      const T r = try_sqrt(x).value();
      if (!(r > T(0)) ||
          constexpr_abs((x / r) / r - T(1)) > T(4) * Limits::epsilon())
        return false;
    }
    return sqrt_or(Limits::infinity()) == Limits::infinity();
  };
  STATIC_REQUIRE(check.template operator()<float>());
  STATIC_REQUIRE(check.template operator()<double>());
  REQUIRE(sqrt_or(std::numeric_limits<double>::quiet_NaN(), -2.) == -2.);
}

TEST_CASE("Constexpr math evaluates known values and rejects invalid domains",
          "[math]") {
  constexpr auto res1 = sqrt_or(64.0) - 8.0;
  STATIC_REQUIRE(res1 < eps);
  STATIC_REQUIRE(try_sqrt(0.0).value() == 0.0);
  STATIC_REQUIRE(sqrt_or(0.0) == 0.0);
  STATIC_REQUIRE(!try_sqrt(-1.0).has_value());

  STATIC_REQUIRE(constexpr_pow(2.0, 0) == 1.0);
  STATIC_REQUIRE(constexpr_pow(2.0, 3) == 8.0);

  STATIC_REQUIRE(constexpr_nrt_safe<double>(0.0, 3) == 0.0);
  STATIC_REQUIRE(constexpr_abs(constexpr_nrt_safe<double>(1.0, 3) - 1.0) < eps);
  STATIC_REQUIRE(
      constexpr_abs(constexpr_nrt_safe<double>(3.0, 3) - 1.44224957031) < eps);
  STATIC_REQUIRE(constexpr_abs(constexpr_nrt_safe<double>(-8.0, 3) + 2.0) <
                 eps);
  STATIC_REQUIRE(!constexpr_nrt<double>(-8.0, 2).has_value());
  STATIC_REQUIRE(!constexpr_nrt<double>(8.0, 0).has_value());

  STATIC_REQUIRE(constexpr_abs(-2.0) == 2.0);

  STATIC_REQUIRE(constexpr_abs(constexpr_cos(0.0) - 1.0) < eps);
  STATIC_REQUIRE(constexpr_sin(0.0) < eps);

  STATIC_REQUIRE(constexpr_cos(M_PI / 2) < eps);
  STATIC_REQUIRE(constexpr_abs(constexpr_sin(M_PI / 2) - 1.0) < eps);

  STATIC_REQUIRE(constexpr_sin(M_PI) < eps);

  STATIC_REQUIRE(constexpr_sin(M_PI / 4) - constexpr_cos(M_PI / 4) < eps);

  constexpr auto a = constexpr_expi(M_PI / 6);
  STATIC_REQUIRE(a.real() == constexpr_cos(M_PI / 6));
  STATIC_REQUIRE(a.imag() == constexpr_sin(M_PI / 6));

  STATIC_REQUIRE(!constexpr_atanh(2.0).has_value());
  STATIC_REQUIRE(!constexpr_atanh(-1.0).has_value());
  STATIC_REQUIRE(!constexpr_atanh(1.0).has_value());
  STATIC_REQUIRE(constexpr_atanh(0.0).value() == 0.0);
  STATIC_REQUIRE(
      constexpr_abs(constexpr_atanh(0.5).value() - 0.549306144224055) < eps);

  constexpr auto b = std::complex<double>(1.0, -2.0);
  constexpr auto expected = 2.23606797749979;
  STATIC_REQUIRE(
      constexpr_abs(L2<Vector<std::complex<double>, 1>>()(b) - expected) < eps);

  constexpr auto V = Vectord<5>{1.0, 2.0, 3.0, 4.0, 5.0};
  constexpr auto P = argsort_desc(V);
  STATIC_REQUIRE(P == std::array<std::size_t, 5>{4, 3, 2, 1, 0});

  STATIC_REQUIRE(!constexpr_ln(-1.0).has_value());
  STATIC_REQUIRE(constexpr_ln(1.0).has_value());
  STATIC_REQUIRE(constexpr_ln(1.0).value() == 0.0);
  STATIC_REQUIRE(constexpr_abs(constexpr_ln(constexpr_exp(1.0)).value() - 1.0) <
                 eps);
  STATIC_REQUIRE(constexpr_ln(1e-10).has_value());
}
