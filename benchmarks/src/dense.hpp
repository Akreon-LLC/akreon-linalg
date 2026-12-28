#pragma once
#include "harness.hpp"
#include <akreon/linalg/linalg.hpp>
#include <Eigen/Dense>
#ifdef BENCH_BLAS
#include <cblas.h>
#endif

namespace bench {
using namespace linalg;

/**
 * @brief Benchmark dense operations on identical row-major inputs.
 *
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 */
template <class T, size_t N>
void dense(Trial<T, N>& t) {
  using M = Matrix<T, N, N>;
  using E = Eigen::Matrix<T, N, N, Eigen::RowMajor>;
  using V = Eigen::Matrix<T, N, 1>;
  M A, B;
  Vector<T, N> x, y;
  E EigenA, EigenB;
  V eigen_x, eigen_y;
  std::mt19937 rng(t.seed);
  auto draw = [&] { return std::uniform_real_distribution<T>(-1, 1)(rng); };
  for (size_t i = 0; i < N; ++i) {
    eigen_x(i) = x(i) = draw();
    eigen_y(i) = y(i) = draw();
    for (size_t j = 0; j < N; ++j) {
      const bool active = present(t.layout, i, j, t.seed);
      EigenA(i, j) = A(i, j) = active ? draw() : 0;
      EigenB(i, j) = B(i, j) = active ? draw() : 0;
    }
  }
  auto dot = [&] { return inner_product(x, y); };
  auto mv = [&] { return A * x; };
  auto mm = [&] { return A * B; };
  auto tm = [&] { return linalg::adjoint_product(A, B); };
  auto check = [&](const char* name, auto ref_dot, auto ref_mv, auto ref_mm,
                   auto ref_tm) {
    auto actual = mv();
    auto expected = ref_mv();
    double err = 0;
    for (size_t i = 0; i < N; ++i)
      err = std::isfinite(err)
                ? std::max(std::abs(double(actual(i)) - expected(i)), err)
                : INFINITY;
    if (t.layout == "dense")
      t.pair("dot", name, dot, ref_dot, std::abs(double(dot()) - ref_dot()),
             sizeof(x), sizeof(eigen_x), [&] {
               accuracy::Sum target;
               for (size_t i = 0; i < N; ++i) target.product(x(i), y(i));
               accuracy::Errors errors;
               errors.observe(target, dot(), ref_dot());
               return errors.result();
             });
    t.pair("gemv", name, mv, ref_mv, err, sizeof(A), sizeof(EigenA),
           [&] { return accuracy::gemv<N>(A, x, actual, expected); });
    t.pair("gemm", name, mm, ref_mm, diff<N, N>(mm(), ref_mm()), sizeof(A),
           sizeof(EigenA), [&] {
             return accuracy::product<N>(N, N, std::cref(A), std::cref(B), mm(),
                                         ref_mm());
           });
    t.pair("transpose_product", name, tm, ref_tm, diff<N, N>(tm(), ref_tm()),
           sizeof(A), sizeof(EigenA), [&] {
             return accuracy::product<N>(
                 N, N, [&](size_t i, size_t k) { return A(k, i); },
                 std::cref(B), tm(), ref_tm());
           });
  };
  check(
      "eigen", [&] { return eigen_x.dot(eigen_y); },
      [&] { return V(EigenA * eigen_x); }, [&] { return E(EigenA * EigenB); },
      [&] { return E(EigenA.transpose() * EigenB); });
#ifdef BENCH_BLAS
  constexpr bool single = sizeof(T) == 4;
  auto product = [&](auto trans) {
    E C;
    if constexpr (single)
      cblas_sgemm(CblasRowMajor, trans, CblasNoTrans, N, N, N, 1, EigenA.data(),
                  N, EigenB.data(), N, 0, C.data(), N);
    else
      cblas_dgemm(CblasRowMajor, trans, CblasNoTrans, N, N, N, 1, EigenA.data(),
                  N, EigenB.data(), N, 0, C.data(), N);
    return C;
  };
  check(
      "blas",
      [&] {
        if constexpr (single)
          return cblas_sdot(N, eigen_x.data(), 1, eigen_y.data(), 1);
        else return cblas_ddot(N, eigen_x.data(), 1, eigen_y.data(), 1);
      },
      [&] {
        V out;
        if constexpr (single)
          cblas_sgemv(CblasRowMajor, CblasNoTrans, N, N, 1, EigenA.data(), N,
                      eigen_x.data(), 1, 0, out.data(), 1);
        else
          cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N, 1, EigenA.data(), N,
                      eigen_x.data(), 1, 0, out.data(), 1);
        return out;
      },
      [&] { return product(CblasNoTrans); },
      [&] { return product(CblasTrans); });
#endif
}
} // namespace bench
