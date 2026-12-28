#pragma once
#include "direct.hpp"
namespace bench {

/**
 * @brief Compare one batched solve with independent column solves.
 *
 * @tparam K Number of right-hand sides.
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @tparam F Factor supporting apply and solve.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 * @param[in] f Factor shared by both solve strategies.
 * @param[in] A Dense matrix used to check residuals.
 * @param[in] backend Comparison label.
 * @param[in] operation Name of the measured operation.
 */
template <size_t K, class T, size_t N, class F>
void rhs_case(Trial<T, N>& t, const F& f, const Matrix<T, N, N>& A,
              const char* backend, const char* operation) {
  std::mt19937 rng(t.seed);
  Matrix<T, N, K> B{};
  for (auto& v : B) v = std::uniform_real_distribution<T>(-1, 1)(rng);
  auto batch_solve = [&] { return f.apply(B); };
  auto columns = [&] {
    Matrix<T, N, K> X{};
    for (size_t j = 0; j < K; ++j) {
      auto [x, event] = f.solve(get_col(B, j));
      if (event != NumericalEvent::NONE) return std::tuple{X, event};
      for (size_t i = 0; i < N; ++i) X(i, j) = x(i);
    }
    return std::tuple{X, NumericalEvent::NONE};
  };
  auto [X, status] = batch_solve();
  auto [Y, other] = columns();
  double error = status == NumericalEvent::NONE && other == status
                     ? std::max(diff<N, K>(A * X, B), diff<N, K>(A * Y, B))
                     : INFINITY;
  t.pair(operation, backend, batch_solve, columns, error, sizeof(f), sizeof(f),
         [&] {
           return Accuracy{accuracy::backward<N, K>(A, B, X),
                           accuracy::backward<N, K>(A, B, Y)};
         });
}

/**
 * @brief Compare batched and column solves at widths 1, 2, 4 and 8.
 *
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @tparam F Factor supporting apply and solve.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 * @param[in] f Factor shared by both solve strategies.
 * @param[in] A Dense matrix used to check residuals.
 * @param[in] backend Comparison label.
 */
template <class T, size_t N, class F>
void rhs_cases(Trial<T, N>& t, const F& f, const Matrix<T, N, N>& A,
               const char* backend) {
  rhs_case<1>(t, f, A, backend, "apply_1");
  rhs_case<2>(t, f, A, backend, "apply_2");
  rhs_case<4>(t, f, A, backend, "apply_4");
  rhs_case<8>(t, f, A, backend, "apply_8");
}

/**
 * @brief Compare compact and dense storage for the same SPD system.
 *
 * @tparam Mat Compact matrix type.
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 * @param[in] name Label for the structured representation.
 */
template <class Mat, class T, size_t N>
void structured(Trial<T, N>& t, const char* name) {
  std::mt19937 rng(t.seed);
  Mat A{};
  linalg::detail::for_each_stored<Mat>([&](auto i, auto j) {
    A.ref(i, j) =
        i == j ? T(2) : std::uniform_real_distribution<T>(-1, 1)(rng) / N;
  });
  auto D = A.to_dense();
  Matrix<T, N, 2> R;
  for (auto& x : R) x = std::uniform_real_distribution<T>(-1, 1)(rng);
  auto f = LDL(A);
  rhs_cases(t, f, D, "structured_vs_columns");
  if (t.layout != "dense") sparse_reference(t, A, f, R);
#ifdef BENCH_BLAS
  if constexpr (!std::is_same_v<Mat, ArrowheadMatrix<T, N - 1>>)
    lapack_reference(t, A, f, R);
#endif
  auto g = LDL(D);
  auto v = get_col(R, 0);
  auto [z, status] = f.solve(v);
  auto [w, ref] = g.solve(v);
  double mv = 0, sv = 0;
  auto u = A * v;
  auto y0 = D * v;
  for (size_t i = 0; i < N; ++i) {
    if (!std::isfinite(u(i) - y0(i)) || !std::isfinite(z(i) - w(i)))
      mv = sv = INFINITY;
    mv = std::max(mv, double(std::abs(u(i) - y0(i))));
    sv = std::max(sv, double(std::abs(z(i) - w(i))));
  }
  t.pair(
      "gemv", name, [&] { return A * v; }, [&] { return D * v; }, mv, sizeof(A),
      sizeof(D), [&] { return accuracy::gemv<N>(D, v, u, y0); });
  t.pair(
      "solve", name, [&] { return f.solve(v); }, [&] { return g.solve(v); },
      status == NumericalEvent::NONE && ref == status ? sv : INFINITY,
      sizeof(f), sizeof(g),
      [&] {
        return Accuracy{accuracy::backward<N, 1>(D, v, z),
                        accuracy::backward<N, 1>(D, v, w)};
      });
  auto solve = [&](const auto& fac) { return fac.apply(R); };
  auto [X, s] = solve(f);
  auto [Y, h] = solve(g);
  double e = f.is_valid() && g.is_valid() && s == NumericalEvent::NONE && h == s
                 ? std::max(diff<N, 2>(D * X, R), diff<N, 2>(D * Y, R))
                 : INFINITY;
  t.pair(
      "factor", name, [&] { return LDL(A); }, [&] { return LDL(D); }, e,
      sizeof(f), sizeof(g),
      [&] {
        return Accuracy{accuracy::ldlt<N>(D, f), accuracy::ldlt<N>(D, g)};
      });
  t.pair(
      "apply", name, [&] { return solve(f); }, [&] { return solve(g); }, e,
      sizeof(f), sizeof(g),
      [&] {
        return Accuracy{accuracy::backward<N, 2>(D, R, X),
                        accuracy::backward<N, 2>(D, R, Y)};
      });
  auto schur = [&](const auto& fac) {
    return transpose(R) * std::get<0>(solve(fac));
  };
  t.pair(
      "schur", name, [&] { return schur(f); }, [&] { return schur(g); },
      std::max(diff<2, 2>(schur(f), schur(g)), e), sizeof(f), sizeof(g),
      [&] { return accuracy::schur<N>(D, R, schur(f), schur(g)); });
}

/**
 * @brief Benchmark factorization and reuse on positive-definite systems.
 *
 * @tparam T Scalar type.
 * @tparam N Matrix order.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 */
template <class T, size_t N>
void factor(Trial<T, N>& t) {
  if constexpr (N >= 3) {
    using E = Eigen::Matrix<T, N, N, Eigen::RowMajor>;
    using EigenRhs = Eigen::Matrix<T, N, 2>;
    using V = Eigen::Matrix<T, N, 1>;
    std::mt19937 rng(t.seed);
    auto draw = [&] { return std::uniform_real_distribution<T>(-1, 1)(rng); };
    Matrix<T, N, N> A;
    Matrix<T, N, 2> R;
    E B;
    EigenRhs EigenB;
    for (size_t i = 0; i < N; ++i) {
      for (size_t j = 0; j <= i; ++j)
        B(i, j) = B(j, i) = A(i, j) = A(j, i) =
            i == j ? T(2) + draw() / 2
                   : (present(t.layout, i, j, t.seed) ? draw() / N : 0);
      for (size_t j = 0; j < 2; ++j) EigenB(i, j) = R(i, j) = draw();
    }
    auto f = LDL(A);
    rhs_cases(t, f, A, "dense_vs_columns");
    if (t.layout == "sparse") sparse_reference(t, A, f, R);
    Eigen::LDLT<E> g(B);
    auto [X, s] = f.apply(R);
    EigenRhs Y = g.solve(EigenB);
    double e =
        f.is_valid() && s == NumericalEvent::NONE && g.info() == Eigen::Success
            ? std::max(diff<N, 2>(A * X, R), diff<N, 2>(E(B) * Y, EigenB))
            : INFINITY;
    t.pair(
        "ldlt", "eigen", [&] { return LDL(A); },
        [&] { return Eigen::LDLT<E>(B); }, e, sizeof(f), sizeof(g),
        [&] {
          const E Lower = g.matrixL();
          Eigen::PermutationMatrix<N> P(g.transpositionsP());
          const Eigen::PermutationMatrix<N> inverse = P.inverse();
          const auto reference_error = accuracy::reconstruct<N>(
              A, Lower, [&](size_t i) { return g.vectorD()(i); },
              [&](size_t i) { return inverse.indices()(i); });
          return Accuracy{accuracy::ldlt<N>(A, f), reference_error};
        });
    t.pair(
        "apply", "eigen", [&] { return f.apply(R); },
        [&] { return EigenRhs(g.solve(EigenB)); }, e, sizeof(f), sizeof(g),
        [&] {
          return Accuracy{accuracy::backward<N, 2>(A, R, X),
                          accuracy::backward<N, 2>(A, R, Y)};
        });
    auto schur = [&] { return transpose(R) * std::get<0>(f.apply(R)); };
    auto reference = [&] {
      return Eigen::Matrix<T, 2, 2>(EigenB.transpose() * g.solve(EigenB));
    };
    t.pair("schur", "eigen", schur, reference,
           std::max(e, diff<2, 2>(schur(), reference())), sizeof(f), sizeof(g),
           [&] { return accuracy::schur<N>(A, R, schur(), reference()); });
    auto v = get_col(R, 0);
    V w = EigenB.col(0);
    auto [z, status] = f.solve(v);
    V ref = g.solve(w);
    if (status != NumericalEvent::NONE) e = INFINITY;
    for (size_t i = 0; i < N; ++i)
      e = std::isfinite(e) ? std::max(std::abs(double(z(i)) - ref(i)), e)
                           : INFINITY;
    t.pair(
        "solve", "eigen", [&] { return f.solve(v); },
        [&] { return V(g.solve(w)); }, e, sizeof(f), sizeof(g),
        [&] {
          return Accuracy{accuracy::backward<N, 1>(A, v, z),
                          accuracy::backward<N, 1>(A, v, ref)};
        });
    auto c = Cholesky(A);
    Eigen::LLT<E> l(B);
    E L = l.matrixL();
#ifdef BENCH_BLAS
    // Symmetric row-major input is also its column-major transpose.
    auto potrf = [&] {
      std::pair<E, int> result{B, 0};
      auto& [Copy, status] = result;
      if constexpr (sizeof(T) == 4)
        status = LAPACKE_spotrf_work(LAPACK_COL_MAJOR, 'U', N, Copy.data(), N);
      else
        status = LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'U', N, Copy.data(), N);
      return result;
    };
    auto [LapackL, info] = potrf();
    LapackL.template triangularView<Eigen::StrictlyUpper>().setZero();
    t.pair(
        "cholesky", "lapack", [&] { return Cholesky(A); }, potrf,
        info == 0 && c.is_valid() ? diff<N, N>(c.G(), LapackL) : INFINITY,
        sizeof(c), sizeof(LapackL),
        [&] {
          return Accuracy{accuracy::cholesky<N>(A, c.G()),
                          accuracy::cholesky<N>(A, LapackL)};
        });
#endif
    t.pair(
        "cholesky", "eigen", [&] { return Cholesky(A); },
        [&] { return Eigen::LLT<E>(B); },
        c.is_valid() && l.info() == Eigen::Success ? diff<N, N>(c.G(), L)
                                                   : INFINITY,
        sizeof(c), sizeof(l),
        [&] {
          return Accuracy{accuracy::cholesky<N>(A, c.G()),
                          accuracy::cholesky<N>(A, L)};
        });
  }
  if constexpr (N >= 4 && N % 4 == 0) {
    if (t.layout == "dense")
      structured<PackedSymmetricMatrix<T, N>>(t, "packed_vs_dense");
    if (t.layout == "banded")
      structured<BandedMatrix<T, N, 2>>(t, "banded_vs_dense");
    if (t.layout == "block")
      structured<BlockDiagonalMatrix<T, N / 4, 4>>(t, "block_vs_dense");
    if (t.layout == "arrow")
      structured<ArrowheadMatrix<T, N - 1>>(t, "arrow_vs_dense");
  }
}
} // namespace bench
