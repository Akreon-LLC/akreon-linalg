/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>
#include <akreon/linalg/linalg.hpp>
#include <akreon/linalg/test_helpers.hpp>
#include <akreon/linalg/affine/matrix_pencil.hpp>

using namespace linalg;
using namespace unit_test;

TEST_CASE("Matrix Pencil") {
  SECTION("Symmetric basis expansion") {
    using Mat = Matrixd<2, 2>;
    constexpr linalg::MatrixPencil<Mat, 3> pencil;
    constexpr auto F_blks = pencil.template apply_sym_mat<Mat>(
        [](const Mat& E) constexpr { return E; });

    constexpr auto inv_s2 = inv_sqrt2_v<double>;
    constexpr auto E11 = Mat{Vectord<2>{1.0, 0.0}, Vectord<2>{0.0, 0.0}};
    constexpr auto E12 = Mat{Vectord<2>{0.0, inv_s2}, Vectord<2>{inv_s2, 0.0}};
    constexpr auto E22 = Mat{Vectord<2>{0.0, 0.0}, Vectord<2>{0.0, 1.0}};

    STATIC_REQUIRE(F_blks(0) == E11);
    STATIC_REQUIRE(F_blks(1) == E12);
    STATIC_REQUIRE(F_blks(2) == E22);
  }

  SECTION("Symmetric basis expansion follows svec order for 3x3") {
    using Mat = Matrixd<3, 3>;
    constexpr linalg::MatrixPencil<Mat, 6> pencil;
    constexpr auto F_blks = pencil.template apply_sym_mat<Mat>(
        [](const Mat& E) constexpr { return E; });

    constexpr auto inv_s2 = inv_sqrt2_v<double>;
    constexpr auto E11 =
        Mat{Vectord<3>{1.0, 0.0, 0.0}, Vectord<3>{0.0, 0.0, 0.0},
            Vectord<3>{0.0, 0.0, 0.0}};
    constexpr auto E21 =
        Mat{Vectord<3>{0.0, inv_s2, 0.0}, Vectord<3>{inv_s2, 0.0, 0.0},
            Vectord<3>{0.0, 0.0, 0.0}};
    constexpr auto E22 =
        Mat{Vectord<3>{0.0, 0.0, 0.0}, Vectord<3>{0.0, 1.0, 0.0},
            Vectord<3>{0.0, 0.0, 0.0}};
    constexpr auto E31 =
        Mat{Vectord<3>{0.0, 0.0, inv_s2}, Vectord<3>{0.0, 0.0, 0.0},
            Vectord<3>{inv_s2, 0.0, 0.0}};
    constexpr auto E32 =
        Mat{Vectord<3>{0.0, 0.0, 0.0}, Vectord<3>{0.0, 0.0, inv_s2},
            Vectord<3>{0.0, inv_s2, 0.0}};
    constexpr auto E33 =
        Mat{Vectord<3>{0.0, 0.0, 0.0}, Vectord<3>{0.0, 0.0, 0.0},
            Vectord<3>{0.0, 0.0, 1.0}};

    STATIC_REQUIRE(F_blks(0) == E11);
    STATIC_REQUIRE(F_blks(1) == E21);
    STATIC_REQUIRE(F_blks(2) == E22);
    STATIC_REQUIRE(F_blks(3) == E31);
    STATIC_REQUIRE(F_blks(4) == E32);
    STATIC_REQUIRE(F_blks(5) == E33);
  }

  SECTION("Full basis expansion") {
    using Block = Matrixd<2, 2>;
    using FullMat = Matrixd<2, 2>;
    constexpr linalg::MatrixPencil<Block, 4> pencil;
    constexpr auto F_blks = pencil.template apply_full<FullMat>(
        [](const FullMat& E) constexpr { return E + 2.0 * transpose(E); });

    constexpr auto F00 = Block{Vectord<2>{3.0, 0.0}, Vectord<2>{0.0, 0.0}};
    constexpr auto F01 = Block{Vectord<2>{0.0, 1.0}, Vectord<2>{2.0, 0.0}};
    constexpr auto F10 = Block{Vectord<2>{0.0, 2.0}, Vectord<2>{1.0, 0.0}};
    constexpr auto F11 = Block{Vectord<2>{0.0, 0.0}, Vectord<2>{0.0, 3.0}};

    STATIC_REQUIRE(F_blks(0) == F00);
    STATIC_REQUIRE(F_blks(1) == F01);
    STATIC_REQUIRE(F_blks(2) == F10);
    STATIC_REQUIRE(F_blks(3) == F11);
  }
}
