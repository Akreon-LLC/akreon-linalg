/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <concepts>
#include <cstddef>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>
#include <akreon/linalg/linear_systems_support.hpp>

using namespace linalg;
using namespace unit_test;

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
