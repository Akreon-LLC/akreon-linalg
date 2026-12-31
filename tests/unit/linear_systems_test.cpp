/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <iostream>
#include <limits>

#include "akreon/linalg/linalg.hpp"
#include <akreon/linalg/linear_systems_support.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE(
    "Shifted QR accepts a wrapper convertible to and from dense storage") {
  constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
  constexpr WrappedMatrix A{Mat(2., 1., 1., 2.)};
  STATIC_REQUIRE(EigenDecomposition(A).converged);
}

TEST_CASE("LDL apply accepts multiple RHS columns with scalar proxies") {
  constexpr auto result = LDL(make_identity<float, 2>()).apply(ProxyRhs{});
  STATIC_REQUIRE(std::get<1>(result) == NumericalEvent::NONE);
  constexpr auto X = std::get<0>(result);
  STATIC_REQUIRE(X(0, 0) == 1 && X(0, 1) == 2);
  STATIC_REQUIRE(X(1, 0) == 3 && X(1, 1) == 4);
}

TEST_CASE("Cholesky recovers the lower triangular factor of a dense product") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto G = Mat(2.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 1.0, 2.0);
  constexpr auto chol = Cholesky(G * transpose(G));

  STATIC_REQUIRE(chol.is_pd());
  STATIC_REQUIRE(all_equal(chol.G(), G));
}

TEST_CASE("LDL reconstructs a dense positive definite matrix") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(4.0, 2.0, -2.0, 2.0, 5.0, 1.0, -2.0, 1.0, 6.0);
  constexpr auto ldl = LDL(A);

  STATIC_REQUIRE(ldl.is_pd());
  STATIC_REQUIRE(all_equal(ldl.L() * ldl.D() * transpose(ldl.L()), A));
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

TEST_CASE("LDL rejects a zero final pivot after two positive pivots") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0);

  STATIC_REQUIRE_FALSE(LDL(A).is_valid());
}

TEST_CASE("Matrix exponential solves constant linear ODEs", "[dot(x) = Ax]") {
  SECTION("Zero matrix -> Identity") {
    constexpr auto Z = Matrix<double, 2, 2>{};
    constexpr auto E = matrix_exp(Z);
    constexpr auto I = make_identity<std::complex<double>, 2>();
    STATIC_REQUIRE(all_equal(E, I));
  }

  SECTION("Identity matrix -> e * I") {
    constexpr auto I = make_identity<std::complex<double>, 2>();
    constexpr auto E = matrix_exp(I);
    constexpr auto Expected = constexpr_exp(1.0) * I;
    STATIC_REQUIRE(all_equal(E, Expected));
  }

  SECTION("Matrix exponential of Jordan block") {
    constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
    constexpr auto A = Mat(2.0, 1.0, 0.0, 2.0);
    constexpr double e2 = constexpr_exp(2.0);
    constexpr auto ComplexMat = mat_traits<Matrixcd<2, 2>>{};
    constexpr auto Expected = ComplexMat(e2, e2, 0.0, e2);
    constexpr auto E = matrix_exp(A);
    STATIC_REQUIRE(all_equal(E, Expected));
  }

  SECTION("Three-element Jordan chain retains the quadratic term") {
    constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
    constexpr auto A = Mat(0.0, 0.5, 0.0, 0.0, 0.0, -0.75, 0.0, 0.0, 0.0);
    constexpr auto ComplexMat = mat_traits<Matrixcd<3, 3>>{};
    constexpr auto Expected =
        ComplexMat(1.0, 0.5, -0.1875, 0.0, 1.0, -0.75, 0.0, 0.0, 1.0);
    constexpr auto E = matrix_exp(A);
    STATIC_REQUIRE(all_equal(E, Expected, 1e-8));
  }
}

TEST_CASE("Matrix-vector multiplication computes row inner products",
          "[y=Ax]") {
  constexpr auto x = Vectord<3>{3.0, -2.0, 1.0};
  constexpr auto A = Matrixd<3, 3>{x, x, x};
  constexpr auto y = A * x;
  STATIC_REQUIRE(y(0) == 14.0);
  STATIC_REQUIRE(y(1) == 14.0);
  STATIC_REQUIRE(y(2) == 14.0);
}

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
    constexpr auto QTQr = get_n_cols<0, rank>(get_n_rows<0, rank>(QTQ));
    STATIC_REQUIRE(all_equal(QTQr, make_identity<double, 2>()));
  }

  SECTION("Real A m < n") {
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

TEST_CASE("Least-squares solve recovers real and complex solutions",
          "[R x = Q^T b]") {
  SECTION("Real A") {
    constexpr auto Mat = mat_traits<Matrixd<3, 2>>{};
    constexpr auto A = Mat(1.0, 1.0, 1.0, 2.0, 1.0, 3.0);
    constexpr auto qr = QR(A);
    constexpr auto Q = qr.Q();
    constexpr auto R = qr.R();
    STATIC_REQUIRE(std::same_as<decltype(Q), const Matrixd<3, 3>>);
    STATIC_REQUIRE(std::same_as<decltype(R), const Matrixd<3, 2>>);

    constexpr auto rank = qr.rank();
    STATIC_REQUIRE(rank == 2);

    constexpr auto A_prime = Q * R;
    STATIC_REQUIRE(all_equal(A_prime, A));

    constexpr auto QTQ = transpose(Q) * Q;
    STATIC_REQUIRE(std::same_as<decltype(QTQ), const Matrixd<3, 3>>);
    constexpr auto QTQr = get_n_cols<0, rank>(get_n_rows<0, rank>(QTQ));
    STATIC_REQUIRE(all_equal(QTQr, make_identity<double, 2>()));

    constexpr auto b = Vectord<3>{3.0, 5.0, 7.0};
    constexpr auto solve_res = qr.solve(b);
    constexpr auto x_tilde = std::get<0>(solve_res);
    constexpr auto flag = std::get<1>(solve_res);
    static_cast<void>(flag);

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
    constexpr auto QTQr = get_n_cols<0, rank>(get_n_rows<0, rank>(QTQ));
    STATIC_REQUIRE(all_equal(QTQr, make_identity<std::complex<double>, 2>()));

    constexpr auto expected = Vectorcd<2>{1.0, 2.0};
    constexpr auto y = A * expected;
    constexpr auto solve_res = qr.solve(y);
    constexpr auto x_tilde = std::get<0>(solve_res);
    constexpr auto flag = std::get<1>(solve_res);
    static_cast<void>(flag);
    STATIC_REQUIRE(euclidean_distance(x_tilde, expected) <= eps);
  }

  SECTION("1x1 case") {
    constexpr auto Mat = mat_traits<Matrixd<1, 1>>{};
    constexpr auto A = Mat(0.0);
    constexpr auto qr = QR(A);
    constexpr auto Q = qr.Q();
    constexpr auto R = qr.R();
    STATIC_REQUIRE(Q(0, 0) == 1.0);
    STATIC_REQUIRE(R(0, 0) == 0.0);
  }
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
    constexpr auto V1 = as_col_vector(V.row(0));
    constexpr auto V2 = as_col_vector(V.row(1));
    constexpr auto V1TV2 = conjugate_transpose(V1) * V2;
    STATIC_REQUIRE((V1TV2 * V1TV2)(0, 0).real() < eps);
    STATIC_REQUIRE((V1TV2 * V1TV2)(0, 0).imag() < eps);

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

TEST_CASE("SVD reconstructs matrices and reports singular values",
          "[A = U Sigma VT]") {
  SECTION("Known SVD") {
    constexpr auto Mat = mat_traits<Matrixd<3, 2>>{};
    constexpr auto A = Mat(1.0, 0.0, 0.0, 2.0, 0.0, 0.0);
    constexpr auto result = SVD(A);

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
    constexpr auto U = result.U;
    constexpr auto S = result.S;
    constexpr auto VT = result.VT;
    STATIC_REQUIRE(std::same_as<decltype(U), const Matrixcd<2, 2>>);
    STATIC_REQUIRE(std::same_as<decltype(S), const Matrixd<2, 2>>);
    STATIC_REQUIRE(std::same_as<decltype(VT), const Matrixcd<2, 2>>);
    STATIC_REQUIRE(euclidean_distance(get_diag(S), Vectord<2>{0.0, 0.0}) <=
                   eps);

    constexpr auto V1 = as_col_vector(VT.row(0));
    constexpr auto V2 = as_col_vector(VT.row(1));
    constexpr auto V1TV2 = conjugate_transpose(V1) * V2;
    STATIC_REQUIRE((V1TV2 * V1TV2)(0, 0).real() < eps);
    STATIC_REQUIRE((V1TV2 * V1TV2)(0, 0).imag() < eps);

    constexpr auto U1 = as_col_vector(U.row(0));
    constexpr auto U2 = as_col_vector(U.row(1));
    constexpr auto U1TU2 = conjugate_transpose(U1) * U2;
    STATIC_REQUIRE((U1TU2 * U1TU2)(0, 0).real() < eps);
    STATIC_REQUIRE((U1TU2 * U1TU2)(0, 0).imag() < eps);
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

TEST_CASE("Hermitian storage conjugates only the upper triangle", "[matrix]") {
  using C = std::complex<double>;
  using M = Matrix<C, 2, 2>;
  constexpr auto Mat = mat_traits<M>{};
  constexpr auto A = Mat(C{2}, C{1, 1}, C{1, -1}, C{2});
  STATIC_REQUIRE_FALSE(CanLDL<M>);
  STATIC_REQUIRE_FALSE(CanCholesky<M>);
  constexpr SymmetricMatrix H(A);
  STATIC_REQUIRE(H.is_pd());
  STATIC_REQUIRE(H(0, 1) == A(0, 1));
  STATIC_REQUIRE(H(1, 0) == A(1, 0));
  STATIC_REQUIRE(H(1, 1) == A(1, 1));
  constexpr auto Invalid = Mat(C{2}, C{1, -1}, C{1, -1}, C{2});
  STATIC_REQUIRE_FALSE(SymmetricMatrix(Invalid).is_valid());
}

TEST_CASE(
    "Symmetric classification starts invalid and includes tolerance boundaries",
    "[matrix]") {
  STATIC_REQUIRE([] {
    SymmetricOperator<Matrix<double, 2, 2>> op(Matrix<double, 2, 2>{});
    if (op.is_valid()) return false;
    const auto classify = [&](double a, double b) {
      op.compute_definiteness(Vectord<2>{a, b}, 0.5);
      return op.type;
    };
    using Type = SymmetricOperatorType;
    return classify(0, 0) == Type::PSD && classify(1, -0.5) == Type::PSD &&
           classify(-1, 0.5) == Type::NSD && classify(-1, -1) == Type::ND &&
           classify(1, 1) == Type::PD && classify(1, -1) == Type::IND;
  }());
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

TEST_CASE("Matrix references preserve constness and storage identity",
          "[matrix]") {
  STATIC_REQUIRE([] {
    const auto check = []<class Mat>(Mat& A, std::size_t i, std::size_t j) {
      const Mat& Read = A;
      static_assert(std::same_as<decltype(A.ref(i, j)), double&>);
      static_assert(std::same_as<decltype(Read.ref(i, j)), const double&>);
      A.ref(i, j) = 7;
      if (&Read.ref(i, j) != &A.ref(i, j) || Read(i, j) != 7) return false;
      if constexpr (SymmetricMatrixContainer<Mat>)
        return &Read.ref(j, i) == &A.ref(i, j);
      else return &Read.ref(i, j) == &Read(i, j);
    };
    Matrix<double, 2, 3> D{};
    PackedSymmetricMatrix<double, 3> P{};
    BandedMatrix<double, 4, 1> B{};
    BlockDiagonalMatrix<double, 2, 2> C{};
    ArrowheadMatrix<double, 2, 2, 2> A{};
    return check(D, 1, 2) && check(P, 0, 2) && check(B, 2, 3) && B(0, 2) == 0 &&
           check(C, 2, 3) && C(1, 2) == 0 && check(A, 0, 1) && check(A, 1, 4) &&
           check(A, 4, 5) && A(2, 4) == 0;
  }());
}

TEST_CASE("Dense matrix scaling works on either side", "[matrix]") {
  STATIC_REQUIRE([] {
    Matrix<double, 2, 3> A{};
    A(1, 2) = 3;
    static_assert(std::same_as<decltype(A * 2.0), decltype(A)>);
    return (A * 2.0)(1, 2) == 6 && (2.0 * A)(1, 2) == 6;
  }());
}

TEST_CASE(
    "Banded multiplication uses both triangles and shortens trailing columns",
    "[matrix]") {
  constexpr auto A = [] {
    BandedMatrix<double, 4, 2> M{};
    M.ref(0, 0) = 1;
    M.ref(1, 0) = 2;
    M.ref(2, 0) = 3;
    M.ref(1, 1) = 4;
    M.ref(2, 1) = 5;
    M.ref(3, 1) = 6;
    M.ref(2, 2) = 7;
    M.ref(3, 2) = 8;
    M.ref(3, 3) = 9;
    return M;
  }();
  constexpr Vectord<4> x{1., 2., 3., 4.};
  STATIC_REQUIRE(A * x == Vectord<4>{14., 49., 66., 72.});
}

TEST_CASE("Diagonal banded multiplication counts each diagonal entry once",
          "[matrix]") {
  constexpr auto A = [] {
    BandedMatrix<double, 2, 0> M{};
    M.ref(0, 0) = 2;
    M.ref(1, 1) = -3;
    return M;
  }();
  STATIC_REQUIRE(A * Vectord<2>{4., 5.} == Vectord<2>{8., -15.});
}

TEST_CASE("Packed symmetric writes share storage across triangles", "[LDL]") {
  STATIC_REQUIRE(PackedSymmetricMatrix<double, 3>::STORAGE_SIZE == 6);
  STATIC_REQUIRE([] {
    PackedSymmetricMatrix<double, 3> A{};
    A.ref(0, 2) = 5;
    if (A(2, 0) != 5 || &A.ref(0, 2) != &A.ref(2, 0)) return false;
    A.ref(2, 0) = -3;
    return A(0, 2) == -3 && A(1, 1) == 0 && A(2, 1) == 0;
  }());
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

TEST_CASE("Structured storage and factor dispatch", "[LDL]") {
  using ComplexMatrix3 = Matrix<std::complex<double>, 3, 3>;
  STATIC_REQUIRE(WritableMatrix<ComplexMatrix3>);
  STATIC_REQUIRE_FALSE(WritableMatrix<const ComplexMatrix3>);
  STATIC_REQUIRE_FALSE(WritableMatrix<const Hessenberg<ComplexMatrix3>>);
  STATIC_REQUIRE_FALSE(WritableMatrix<Hessenberg<ComplexMatrix3>>);
  STATIC_REQUIRE(CanCholesky<Matrix<double, 3, 3>>);
  STATIC_REQUIRE(structured_contract<ArrowheadMatrix<double, 2>>());
  STATIC_REQUIRE(structured_contract<BandedMatrix<double, 4, 1>>());
  STATIC_REQUIRE(structured_contract<BlockDiagonalMatrix<double, 2, 2>>());
  STATIC_REQUIRE(structured_contract<PackedSymmetricMatrix<double, 1>>());
  using DenseFactor = LDL<Matrix<double, 6, 6>>;
  STATIC_REQUIRE(sizeof(LDL<PackedSymmetricMatrix<double, 6>>) <=
                 sizeof(DenseFactor));
  STATIC_REQUIRE(sizeof(LDL<BandedMatrix<double, 6, 5>>) <=
                 sizeof(DenseFactor));
  STATIC_REQUIRE(ArrowheadMatrix<double, 2>::STORAGE_SIZE == 5);
  STATIC_REQUIRE(BandedMatrix<double, 5, 2>::STORAGE_SIZE == 12);
  STATIC_REQUIRE(BlockDiagonalMatrix<double, 3, 2>::STORAGE_SIZE == 9);
  STATIC_REQUIRE([] {
    ArrowheadMatrix<double, 2> A{};
    A.shared.ref(0, 0) = 4;
    A.diagonal[0].ref(0, 0) = 2;
    A.diagonal[1].ref(0, 0) = 1;
    A.coupling[0](0, 0) = 1;
    const auto factor = LDL(A);
    static_assert(std::same_as<decltype(factor(0, 1)), double>);
    if (factor(0, 1) != 1 || A(1, 2) != 0 || A(0, 1) != 1 ||
        !Cholesky(A.to_dense()).is_pd())
      return false;
    A.diagonal[0].ref(0, 0) = 1e-12;
    return !LDL(A).is_valid() &&
           LDL(A, config::FactorConfig<double>{.tol = 1e-14}).is_valid();
  }());
}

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
