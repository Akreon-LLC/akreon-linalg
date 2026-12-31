/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Symmetric matrices classify definiteness", "[symmetric_matrices]") {
  SECTION("Positive Definite Matrices") {
    constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
    constexpr auto A = Mat(2.0, 1.0, 1.0, 2.0);
    constexpr auto A_smat = SymmetricMatrix(A);
    STATIC_REQUIRE(A_smat.type == SymmetricOperatorType::PD);
    STATIC_REQUIRE(A(0, 0) == A_smat(0, 0));
    STATIC_REQUIRE(A(0, 1) == A_smat(0, 1));
    STATIC_REQUIRE(A(1, 0) == A_smat(1, 0));
    STATIC_REQUIRE(A(1, 1) == A_smat(1, 1));

    constexpr auto B = Mat(4.0, -1.0, -1.0, 3.0);
    constexpr auto B_smat = SymmetricMatrix(B);
    STATIC_REQUIRE(B_smat.type == SymmetricOperatorType::PD);

    constexpr auto I = make_identity<double, 3>();
    constexpr auto I_smat = SymmetricMatrix(I);
    STATIC_REQUIRE(I_smat.type == SymmetricOperatorType::PD);

    constexpr auto I2 = linalg::make_smat<3>(linalg::get_svec(I_smat));
    STATIC_REQUIRE(linalg::all_equal(I, I2));
  }

  SECTION("Coupled rank-one matrix is positive semidefinite") {
    constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
    constexpr auto C = Mat(1.0, 1.0, 1.0, 1.0);
    constexpr auto C_smat = SymmetricMatrix(C);
    STATIC_REQUIRE(C_smat.type == SymmetricOperatorType::PSD);
  }

  SECTION("Positive semidefinite Matrices") {
    constexpr auto Z_mat = mat_traits<Matrixd<2, 2>>();
    constexpr auto Z = Z_mat(1.0, 0.0, 0.0, 0.0);
    constexpr auto Z_smat = SymmetricMatrix(Z);
    STATIC_REQUIRE(Z_smat.type == SymmetricOperatorType::PSD);
  }

  SECTION("Negative semidefinite Matrices") {
    constexpr auto Z_mat = mat_traits<Matrixd<2, 2>>();
    constexpr auto Z = Z_mat(-1.0, 0.0, 0.0, 0.0);
    constexpr auto Z_smat = SymmetricMatrix(Z);
    STATIC_REQUIRE(Z_smat.type == SymmetricOperatorType::NSD);
  }

  SECTION("Negative definite Matrices") {
    constexpr auto I = -1.0 * make_identity<double, 3>();
    constexpr auto I_smat = SymmetricMatrix(I);
    STATIC_REQUIRE(I_smat.type == SymmetricOperatorType::ND);
  }

  SECTION("Indefinite matrix") {
    constexpr auto I_mat = mat_traits<Matrixd<3, 3>>();
    constexpr auto I = I_mat(-1.0, 2.0, 0.0, 2.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    constexpr auto I_smat = SymmetricMatrix(I);
    STATIC_REQUIRE(I_smat.type == SymmetricOperatorType::IND);
  }

  SECTION("Invalid matrix") {
    constexpr auto Mat = mat_traits<Matrixd<2, 2>>{};
    constexpr auto A = Mat(1.0, 2.0, 3.0, 4.0);
    constexpr auto A_smat = SymmetricMatrix(A);
    STATIC_REQUIRE(A_smat.type == SymmetricOperatorType::INV);
  }
}

TEST_CASE("svec/smat preserve symmetric geometry", "[symmetric_matrices]") {
  constexpr auto Mat = mat_traits<Matrixd<3, 3>>{};
  constexpr auto A = Mat(2.0, -1.0, 3.0, -1.0, 4.0, 0.5, 3.0, 0.5, 5.0);

  constexpr auto svec = get_svec(A);
  constexpr auto A_roundtrip = make_smat<3>(svec);

  STATIC_REQUIRE(all_equal(A_roundtrip, A));
  STATIC_REQUIRE(all_equal(make_svec(A_roundtrip), svec));
  STATIC_REQUIRE(constexpr_abs(inner_product(svec, svec) - trace(A * A)) <
                 1e-10);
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
