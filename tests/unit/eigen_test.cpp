/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <limits>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>
#include <akreon/linalg/linear_systems_support.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE(
    "Shifted QR accepts a wrapper convertible to and from dense storage") {
  constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
  constexpr WrappedMatrix A{Mat(2., 1., 1., 2.)};
  STATIC_REQUIRE(EigenDecomposition(A).converged);
}

TEST_CASE(
    "Eigen decomposition recovers eigenpairs of real and complex matrices",
    "[A X = Lambda X]") {
  SECTION("Diagonal A") {
    constexpr auto diag = Vectord<3>{1.0, 2.0, 3.0};
    constexpr auto A = make_diag<double, 3>(diag);
    constexpr auto result = EigenDecomposition(A);
    STATIC_REQUIRE(result.converged);

    constexpr auto lambdas = result.lambda;
    STATIC_REQUIRE(lambdas(0).real() == diag(0));
    STATIC_REQUIRE(lambdas(1).real() == diag(1));
    STATIC_REQUIRE(lambdas(2).real() == diag(2));

    constexpr auto V = result.V;
    STATIC_REQUIRE(all_equal(V, make_identity<std::complex<double>, 3>()));

    constexpr auto rho = result.spectral_radius();
    STATIC_REQUIRE(rho == std::complex<double>(3.0));
  }

  SECTION("Symmetric A") {
    constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
    constexpr auto A = Mat(2.0, 1.0, 1.0, 2.0);
    constexpr auto result = EigenDecomposition(A);
    constexpr auto expected =
        make_diag(Vectorcd<2>{std::complex(3.0, 0.0), std::complex(1.0, 0.0)});
    STATIC_REQUIRE(result.converged);

    constexpr auto V = result.V;
    constexpr auto VTV = conjugate_transpose(V) * V;
    STATIC_REQUIRE(all_equal(VTV, make_identity<std::complex<double>, 2>()));

    constexpr auto VTAV = conjugate_transpose(V) * (as_complex_matrix(A) * V);

    constexpr auto lambdas = result.lambda;
    STATIC_REQUIRE(all_equal(make_diag(lambdas), VTAV));

    constexpr auto VLVT = V * (make_diag(lambdas) * conjugate_transpose(V));
    STATIC_REQUIRE(all_equal(as_complex_matrix(A), VLVT));

    constexpr auto rho = result.spectral_radius();
    STATIC_REQUIRE(constexpr_abs(rho - expected(0, 0)) <= eps);
  }

  SECTION("Real A") {
    constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
    constexpr auto A = Mat(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
    constexpr auto result = EigenDecomposition(A);
    STATIC_REQUIRE(result.converged);

    constexpr auto Expected = make_diag(
        Vectorcd<3>{std::complex(16.116843969807043),
                    std::complex(-1.116843969807043), std::complex(0.0)});
    constexpr auto lambdas = result.lambda;
    STATIC_REQUIRE(all_equal(make_diag(lambdas), Expected));

    constexpr auto rho = result.spectral_radius();
    STATIC_REQUIRE(rho == lambdas(0));
  }

  SECTION("Complex hermitian A") {
    constexpr auto a = std::complex<double>(2.0, 0.0);
    constexpr auto b = std::complex<double>(3.0, 1.0);
    constexpr auto c = std::complex<double>(4.0, 0.0);
    constexpr auto Mat = mat_traits<Matrixcd<2, 2>>{};
    constexpr auto A = Mat(a, b, std::conj(b), c);

    constexpr auto res = EigenDecomposition(A);
    constexpr auto lambdas = res.lambda;
    STATIC_REQUIRE(res.converged);

    constexpr auto d = std::complex<double>(3 + constexpr_sqrt_safe(11.0));
    constexpr auto e = std::complex<double>(3 - constexpr_sqrt_safe(11.0));
    constexpr auto Expected = make_diag(Vectorcd<2>{d, e});
    constexpr auto D = make_diag(lambdas);
    STATIC_REQUIRE(all_equal(D, Expected));

    constexpr auto V = res.V;

    constexpr auto VTV = conjugate_transpose(V) * V;
    STATIC_REQUIRE(all_equal(VTV, make_identity<std::complex<double>, 2>()));

    constexpr auto VTAV = conjugate_transpose(V) * (as_complex_matrix(A) * V);
    STATIC_REQUIRE(all_equal(make_diag(lambdas), VTAV));

    constexpr auto VLVT = V * (D * conjugate_transpose(V));
    STATIC_REQUIRE(all_equal(A, VLVT));

    constexpr auto rho = res.spectral_radius();
    STATIC_REQUIRE(rho == lambdas(0));
  }
}

TEST_CASE(
    "Eigenvectors use their computed eigenvalues during back substitution",
    "[eigen][regression]") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(2.0, 1.0, -1.0, 0.0, 3.0, 2.0, 0.0, 0.0, 5.0);
  constexpr auto result = EigenDecomposition(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(all_equal(as_complex_matrix(A) * result.V,
                           result.V * make_diag(result.lambda)));
}

TEST_CASE("Eigen QR deflates subdiagonals before reporting convergence",
          "[eigen][regression]") {
  // This matrix is already Hessenberg, but its nonzero subdiagonals mean
  // Hessenberg reduction alone cannot establish spectral convergence.
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0);
  constexpr auto result = EigenDecomposition(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(all_equal(as_complex_matrix(A) * result.V,
                           result.V * make_diag(result.lambda)));
  STATIC_REQUIRE(all_equal(conjugate_transpose(result.V) * result.V,
                           make_identity<std::complex<double>, 3>()));
  constexpr auto root2 = constexpr_sqrt_safe(2.0);
  STATIC_REQUIRE(constexpr_abs(result.lambda(0).real() - (2 + root2)) < eps);
  STATIC_REQUIRE(constexpr_abs(result.lambda(1).real() - 2) < eps);
  STATIC_REQUIRE(constexpr_abs(result.lambda(2).real() - (2 - root2)) < eps);

  constexpr config::FactorConfig<double> no_iterations{.steps = 0};
  constexpr auto unfinished = EigenDecomposition(A, no_iterations);
  STATIC_REQUIRE(!unfinished.converged);
  constexpr config::FactorConfig<double> configured{
      .steps = 128, .tol = 1e-12, .floor_eps = 1e-14};
  constexpr auto explicit_result = EigenDecomposition(A, configured);
  STATIC_REQUIRE(explicit_result.converged);
  STATIC_REQUIRE(
      all_equal(as_complex_matrix(A) * explicit_result.V,
                explicit_result.V * make_diag(explicit_result.lambda)));
}

TEST_CASE("Real Schur conjugate blocks preserve eigenpair residuals",
          "[eigen][regression]") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(0.0, -2.0, 1.0, 2.0, 0.0, 3.0, 0.0, 0.0, 4.0);
  constexpr auto result = EigenDecomposition(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(all_equal(as_complex_matrix(A) * result.V,
                           result.V * make_diag(result.lambda)));
  STATIC_REQUIRE(constexpr_abs(result.lambda(0).imag() - 2.0) < eps);
  STATIC_REQUIRE(constexpr_abs(result.lambda(1).imag() + 2.0) < eps);
}

TEST_CASE("Scalar eigen decomposition needs no Hessenberg reduction",
          "[eigen][regression]") {
  constexpr auto Mat = mat_traits<Matrixd<1, 1>>{};
  constexpr auto A = Mat(-3.0);
  constexpr auto result = EigenDecomposition(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(result.lambda(0) == std::complex<double>(-3.0));
  STATIC_REQUIRE(result.V == make_identity<std::complex<double>, 1>());
}

TEST_CASE("Complex triangular eigenvectors retain independent complex roots",
          "[eigen][regression]") {
  constexpr auto Mat = mat_traits<Matrixcd<2, 2>>{};
  constexpr auto A =
      Mat(std::complex<double>(1.0, -2.0), std::complex<double>(3.0, 1.0),
          std::complex<double>(0.0, 0.0), std::complex<double>(4.0, 3.0));
  constexpr auto result = EigenDecomposition(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(all_equal(A * result.V, result.V * make_diag(result.lambda)));
}

TEST_CASE("Eigen deflation tolerance scales with the input matrix",
          "[eigen][regression]") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  const auto A = Mat(2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0);
  for (const double scale : {1e-6, 1.0, 1e6}) {
    CAPTURE(scale);
    const auto result = EigenDecomposition(scale * A);
    REQUIRE(result.converged);
    REQUIRE(all_equal(as_complex_matrix(A) * result.V,
                      result.V * make_diag((1.0 / scale) * result.lambda)));
  }
}

TEST_CASE(
    "Eigen decomposition rejects invalid configuration and nonfinite input",
    "[eigen][regression]") {
  constexpr auto A = make_identity<double, 2>();
  constexpr auto invalid =
      EigenDecomposition(A, config::FactorConfig<double>{.tol = -1.0});
  STATIC_REQUIRE(!invalid.converged);
  auto Nonfinite = A;
  Nonfinite(0, 0) = std::numeric_limits<double>::infinity();
  REQUIRE(!EigenDecomposition(Nonfinite).converged);
}

TEST_CASE(
    "Eigen shifts resolve a small coupled block beside a large eigenvalue",
    "[eigen][regression]") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(2e-5, 1e-5, 0.0, 1e-5, 2e-5, 0.0, 0.0, 0.0, 4.0);
  constexpr auto result = EigenDecomposition(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(all_equal(as_complex_matrix(A) * result.V,
                           result.V * make_diag(result.lambda)));
  STATIC_REQUIRE(constexpr_abs(result.lambda(1).real() - 3e-5) < 1e-12);
  STATIC_REQUIRE(constexpr_abs(result.lambda(2).real() - 1e-5) < 1e-12);
}

TEST_CASE("Complex QR shifts resolve a conjugate spectrum off the real axis",
          "[eigen][regression]") {
  constexpr auto Mat = mat_traits<Matrixcd<2, 2>>{};
  constexpr auto A = Mat(std::complex<double>(0.0), std::complex<double>(-1.0),
                         std::complex<double>(1.0), std::complex<double>(0.0));
  constexpr auto result = EigenDecomposition(A);
  STATIC_REQUIRE(result.converged);
  STATIC_REQUIRE(all_equal(A * result.V, result.V * make_diag(result.lambda)));
}
