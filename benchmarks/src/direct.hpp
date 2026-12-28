#pragma once
#include "harness.hpp"
#include <akreon/linalg/linalg.hpp>
#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#ifdef BENCH_BLAS
#include <cblas.h>
#include <lapacke.h>
#endif
#include <stdexcept>

namespace bench {
using namespace linalg;

/**
 * @brief Compare products, factorizations and solves on the same SPD system.
 *
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @tparam Mat Matrix storage type.
 * @tparam F Reusable factor type.
 * @tparam Multiply Reference product callable.
 * @tparam Factor Reference factorization callable.
 * @tparam Solve Reference solve callable.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 * @param[in] name Reference backend label.
 * @param[in] A Positive-definite matrix.
 * @param[in] f Factorization of A.
 * @param[in] R Two right-hand sides for the solve checks.
 * @param[in] mv Reference matrix-vector product.
 * @param[in] factor Reference factorization kernel.
 * @param[in] solve Reference solve using a precomputed factor and column-major
 * inputs.
 * @param[in] matrix_bytes Reference matrix storage in bytes.
 * @param[in] reconstruction Reference factor reconstruction residual.
 * @param[in] factor_bytes Reference factor storage in bytes.
 */
template <class T, size_t N, class Mat, class F, class Multiply, class Factor,
          class Solve>
void direct(Trial<T, N>& t, const char* name, const Mat& A, const F& f,
            const Matrix<T, N, 2>& R, Multiply mv, Factor factor, Solve solve,
            size_t matrix_bytes, size_t factor_bytes, auto reconstruction) {
  using EigenRhs = Eigen::Matrix<T, N, 2>;
  using V = Eigen::Matrix<T, N, 1>;
  EigenRhs EigenB;
  for (size_t i = 0; i < N; i++)
    for (int j = 0; j < 2; j++) EigenB(i, j) = R(i, j);
  auto v = get_col(R, 0);
  V w = EigenB.col(0);
  auto [X, status] = f.apply(R);
  auto [z, s] = f.solve(v);
  EigenRhs Y = solve(EigenB);
  V ref = solve(w);
  auto D = [&] {
    if constexpr (requires { A.to_dense(); }) return A.to_dense();
    else return A;
  }();
  double e = f.is_valid() && status == NumericalEvent::NONE
                 ? diff<N, 2>(D * X, R)
                 : INFINITY;
  Matrix<T, N, 2> Reference;
  for (size_t i = 0; i < N; i++)
    for (int j = 0; j < 2; j++) Reference(i, j) = Y(i, j);
  e = std::max(e, diff<N, 2>(D * Reference, R));
  auto product = A * v;
  V other = mv(w);
  double me = 0, se = s == NumericalEvent::NONE ? e : INFINITY;
  for (size_t i = 0; i < N; i++) {
    auto update = [](double& error, double delta) {
      error =
          std::isfinite(delta) ? std::max(error, std::abs(delta)) : INFINITY;
    };
    update(me, double(product(i)) - other(i));
    update(se, double(z(i)) - ref(i));
  }
  t.pair(
      "gemv", name, [&] { return A * v; }, [&] { return mv(w); }, me, sizeof(A),
      matrix_bytes, [&] { return accuracy::gemv<N>(D, v, product, other); });
  t.pair(
      "factor", name, [&] { return LDL(A); }, factor, e, sizeof(f),
      factor_bytes,
      [&] { return Accuracy{accuracy::ldlt<N>(D, f), reconstruction(D)}; });
  t.pair(
      "solve", name, [&] { return f.solve(v); }, [&] { return solve(w); }, se,
      sizeof(f), factor_bytes,
      [&] {
        return Accuracy{accuracy::backward<N, 1>(D, v, z),
                        accuracy::backward<N, 1>(D, v, ref)};
      });
  t.pair(
      "apply", name, [&] { return f.apply(R); }, [&] { return solve(EigenB); },
      e, sizeof(f), factor_bytes,
      [&] {
        return Accuracy{accuracy::backward<N, 2>(D, R, X),
                        accuracy::backward<N, 2>(D, R, Y)};
      });
  auto schur = [&] { return transpose(R) * std::get<0>(f.apply(R)); };
  auto reference = [&] {
    return Eigen::Matrix<T, 2, 2>(EigenB.transpose() * solve(EigenB));
  };
  t.pair("schur", name, schur, reference,
         std::max(e, diff<2, 2>(schur(), reference())), sizeof(f), factor_bytes,
         [&] { return accuracy::schur<N>(D, R, schur(), reference()); });
}

/**
 * @brief Compare the stored system with Eigen sparse Cholesky.
 *
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @tparam Mat Matrix storage type.
 * @tparam F Reusable factor type.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 * @param[in] A Positive-definite matrix.
 * @param[in] f Factorization of A.
 * @param[in] R Two right-hand sides for the solve checks.
 */
template <class T, size_t N, class Mat, class F>
void sparse_reference(Trial<T, N>& t, const Mat& A, const F& f,
                      const Matrix<T, N, 2>& R) {
  using S = Eigen::SparseMatrix<T>;
  S B(N, N);
  for (size_t j = 0; j < N; j++)
    for (size_t i = 0; i < N; i++)
      if (A(i, j) != 0) B.insert(i, j) = A(i, j);
  B.makeCompressed();
  Eigen::SimplicialLDLT<S> g;
  g.analyzePattern(B);
  auto factor = [&] {
    g.factorize(B);
    if (g.info() != Eigen::Success)
      throw std::runtime_error("Sparse LDLT failed");
    return &g;
  };
  factor();
  // Logical CSC payload plus D and both permutations. Exclude symbolic
  // workspace.
  auto csc = [](size_t nnz) {
    return (N + 1) * sizeof(int) + nnz * (sizeof(T) + sizeof(int));
  };
  size_t bytes =
      sizeof(g) + csc(g.matrixL().nestedExpression().nonZeros()) +
      N * sizeof(T) +
      (g.permutationP().size() + g.permutationPinv().size()) * sizeof(int);
  direct(
      t, "eigen_sparse", A, f, R,
      [&](const auto& v) { return std::decay_t<decltype(v)>(B * v); }, factor,
      [&](const auto& q) { return std::decay_t<decltype(q)>(g.solve(q)); },
      sizeof(B) + csc(B.nonZeros()), bytes,
      [&](const auto& D) {
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> Lower(
            g.matrixL().nestedExpression());
        Lower.diagonal().setOnes();
        const auto pivots = g.vectorD();
        return accuracy::reconstruct<N>(
            D, Lower, [&](size_t i) { return pivots(i); },
            [&](size_t i) {
              return g.permutationPinv().size()
                         ? size_t(g.permutationPinv().indices()(i))
                         : i;
            });
      });
}

#ifdef BENCH_BLAS
/**
 * @brief Compare against LAPACK using lower band or packed storage.
 *
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @tparam Mat Matrix storage type.
 * @tparam F Reusable factor type.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 * @param[in] A Positive-definite matrix.
 * @param[in] f Factorization of A.
 * @param[in] R Two right-hand sides for the solve checks.
 */
template <class T, size_t N, class Mat, class F>
void lapack_reference(Trial<T, N>& t, const Mat& A, const F& f,
                      const Matrix<T, N, 2>& R) {
  constexpr bool band = std::is_same_v<Mat, BandedMatrix<T, N, 2>>;
  constexpr int m =
      std::is_same_v<Mat, BlockDiagonalMatrix<T, N / 4, 4>> ? 4 : N;
  constexpr int stride = band ? 3 * m : m * (m + 1) / 2;
  constexpr bool single = sizeof(T) == 4;
  std::array<T, stride*(N / m)> B{};
  for (int k = 0; k < N; k += m) {
    int p = k / m * stride;
    for (int j = 0; j < m; j++)
      for (int i = j; i < m && (!band || i <= j + 2); i++)
        B[band ? k / m * stride + j * 3 + i - j : p++] = A(k + i, k + j);
  }
  auto factor = [&] {
    auto out = B;
    for (int k = 0; k < N; k += m) {
      auto ptr = out.data() + k / m * stride;
      int info;
      if constexpr (band) {
        if constexpr (single)
          info = LAPACKE_spbtrf_work(LAPACK_COL_MAJOR, 'L', m, 2, ptr, 3);
        else info = LAPACKE_dpbtrf_work(LAPACK_COL_MAJOR, 'L', m, 2, ptr, 3);
      } else {
        if constexpr (single)
          info = LAPACKE_spptrf_work(LAPACK_COL_MAJOR, 'L', m, ptr);
        else info = LAPACKE_dpptrf_work(LAPACK_COL_MAJOR, 'L', m, ptr);
      }
      if (info) throw std::runtime_error("LAPACK factor failed");
    }
    return out;
  };
  auto g = factor();
  auto solve = [&](auto q) {
    for (int k = 0; k < N; k += m) {
      auto ptr = g.data() + k / m * stride;
      int info;
      if constexpr (band) {
        if constexpr (single)
          info = LAPACKE_spbtrs_work(LAPACK_COL_MAJOR, 'L', m, 2, q.cols(), ptr,
                                     3, q.data() + k, N);
        else
          info = LAPACKE_dpbtrs_work(LAPACK_COL_MAJOR, 'L', m, 2, q.cols(), ptr,
                                     3, q.data() + k, N);
      } else {
        if constexpr (single)
          info = LAPACKE_spptrs_work(LAPACK_COL_MAJOR, 'L', m, q.cols(), ptr,
                                     q.data() + k, N);
        else
          info = LAPACKE_dpptrs_work(LAPACK_COL_MAJOR, 'L', m, q.cols(), ptr,
                                     q.data() + k, N);
      }
      if (info) throw std::runtime_error("LAPACK solve failed");
    }
    return q;
  };
  auto mv = [&](const auto& v) {
    Eigen::Matrix<T, N, 1> out;
    for (int k = 0; k < N; k += m) {
      auto ptr = B.data() + k / m * stride;
      if constexpr (band) {
        if constexpr (single)
          cblas_ssbmv(CblasColMajor, CblasLower, m, 2, 1, ptr, 3, v.data() + k,
                      1, 0, out.data() + k, 1);
        else
          cblas_dsbmv(CblasColMajor, CblasLower, m, 2, 1, ptr, 3, v.data() + k,
                      1, 0, out.data() + k, 1);
      } else {
        if constexpr (single)
          cblas_sspmv(CblasColMajor, CblasLower, m, 1, ptr, v.data() + k, 1, 0,
                      out.data() + k, 1);
        else
          cblas_dspmv(CblasColMajor, CblasLower, m, 1, ptr, v.data() + k, 1, 0,
                      out.data() + k, 1);
      }
    }
    return out;
  };
  direct(t,
         band                  ? "lapack_band"
         : t.layout == "block" ? "lapack_block"
                               : "lapack_packed",
         A, f, R, mv, factor, solve, sizeof(B), sizeof(g), [&](const auto& D) {
           Matrix<T, N, N> Lower{};
           for (int k = 0; k < N; k += m) {
             int p = k / m * stride;
             for (int j = 0; j < m; ++j)
               for (int i = j; i < m && (!band || i <= j + 2); ++i)
                 Lower(k + i, k + j) =
                     g[band ? k / m * stride + j * 3 + i - j : p++];
           }
           return accuracy::cholesky<N>(D, Lower);
         });
}
#endif
} // namespace bench
