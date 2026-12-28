#include "harness.hpp"
#include <akreon/linalg/linalg.hpp>
#include <Eigen/Dense>
namespace bench {
using namespace linalg;
namespace {
using Wide = std::complex<long double>;

/// Measure max-entry residual relative to the expected matrix scale.
double scaled(auto actual, auto expected) {
  long double error = 0, scale = 1;
  for (size_t i = 0; i < DIMENSION; ++i)
    for (size_t j = 0; j < DIMENSION; ++j) {
      const Wide target = Wide(expected(i, j));
      const auto delta = std::abs(actual(i, j) - target);
      if (!std::isfinite(delta)) return INFINITY;
      error = std::max(error, delta);
      scale = std::max(scale, std::abs(target));
    }
  return double(error / scale);
}

/// Multiply in a common precision independent of backend and expression type.
auto multiply(const auto& A, const auto& B) {
  return [&](size_t i, size_t j) {
    Wide sum{};
    for (size_t k = 0; k < DIMENSION; ++k) sum += Wide(A(i, k)) * Wide(B(k, j));
    return sum;
  };
}

/// Check QᴴQ against identity, including complex singular vectors.
double orthogonality(const auto& Q) {
  auto adjoint = [&](size_t i, size_t j) { return std::conj(Wide(Q(j, i))); };
  return scaled(multiply(adjoint, Q),
                [](size_t i, size_t j) { return double(i == j); });
}

/// Measure A V − V Λ without depending on the eigenpair order or signs.
double eigen_error(const auto& A, const auto& V, const auto& values) {
  auto product = multiply(A, V);
  return scaled(
      [&](size_t i, size_t j) { return product(i, j); },
      [&](size_t i, size_t j) { return Wide(V(i, j)) * Wide(values(j)); });
}
} // namespace

/**
 * @brief Check spectral decompositions by reconstruction to allow different
 * vector signs and ordering.
 *
 * @tparam T Scalar type.
 * @param[in,out] t Trial providing the seed and layout and recording failures.
 */
template <class T>
void spectral(Trial<T, DIMENSION>& t) {
  constexpr size_t N = DIMENSION;
  using E = Eigen::Matrix<T, N, N, Eigen::RowMajor>;
  Matrix<T, N, N> A;
  E B;
  std::mt19937 rng(t.seed);
  auto draw = [&] { return std::uniform_real_distribution<T>(-1, 1)(rng); };
  for (size_t i = 0; i < N; ++i)
    for (size_t j = 0; j <= i; ++j) {
      T v = i == j ? T(2) + T(i) / N + draw() / (4 * N) : draw() / (2 * N);
      B(i, j) = B(j, i) = A(i, j) = A(j, i) =
          present(t.layout, i, j, t.seed) ? v : 0;
    }
  auto qr = [&] { return QR(A); };
  auto eqr = [&] { return Eigen::HouseholderQR<E>(B); };
  auto q = qr();
  auto r = eqr();
  E R = r.matrixQR().template triangularView<Eigen::Upper>();
  E QRProduct = r.householderQ() * R;
  t.pair("qr", "eigen", qr, eqr,
         std::max(diff<N, N>(q.Q() * q.R(), A), diff<N, N>(QRProduct, B)),
         sizeof(q), sizeof(r), [&] {
           const E Q = r.householderQ();
           return Accuracy{scaled(multiply(q.Q(), q.R()), std::cref(A)),
                           scaled(multiply(Q, R), std::cref(A)),
                           orthogonality(q.Q()), orthogonality(Q)};
         });
  auto sv = [&] { return SVD(A); };
  auto esv = [&] {
    return Eigen::JacobiSVD<E>(B, Eigen::ComputeFullU | Eigen::ComputeFullV);
  };
  auto s = sv();
  auto z = esv();
  auto ec = [&] { return Eigen::SelfAdjointEigenSolver<E>(B); };
  auto ac = [&] { return EigenDecomposition(A); };
  auto h = ac();
  auto g = ec();
  auto residual = [&](const auto& M) {
    double err = 0;
    for (size_t i = 0; i < N; ++i)
      for (size_t j = 0; j < N; ++j) {
        double d = std::abs(M(i, j) - A(i, j));
        if (!std::isfinite(d)) return double(INFINITY);
        err = std::max(err, d);
      }
    return err;
  };
  double se = INFINITY, he = INFINITY;
  if (s.converged && z.info() == Eigen::Success) {
    E back =
        z.matrixU() * z.singularValues().asDiagonal() * z.matrixV().transpose();
    se =
        std::max(residual(s.U * as_complex_matrix(s.S) * s.VT), residual(back));
  }
  if (h.converged && g.info() == Eigen::Success) {
    E back = g.eigenvectors() * g.eigenvalues().asDiagonal() *
             g.eigenvectors().transpose();
    he =
        std::max(residual(h.V * make_diag(h.lambda) * conjugate_transpose(h.V)),
                 residual(back));
  }
  t.pair("svd", "eigen", sv, esv, se, sizeof(s), sizeof(z), [&] {
    auto us = [&](size_t i, size_t j) {
      return Wide(s.U(i, j)) * Wide(s.S(j, j));
    };
    auto ref_us = [&](size_t i, size_t j) {
      return Wide(z.matrixU()(i, j)) * Wide(z.singularValues()(j));
    };
    auto V = [&](size_t i, size_t j) { return std::conj(Wide(s.VT(j, i))); };
    return Accuracy{
        scaled(multiply(us, s.VT), std::cref(A)),
        scaled(multiply(ref_us, z.matrixV().transpose()), std::cref(A)),
        std::max(orthogonality(s.U), orthogonality(V)),
        std::max(orthogonality(z.matrixU()), orthogonality(z.matrixV()))};
  });
  t.pair("symmetric_eig", "eigen", ac, ec, he, sizeof(h), sizeof(g), [&] {
    return Accuracy{eigen_error(A, h.V, h.lambda),
                    eigen_error(A, g.eigenvectors(), g.eigenvalues()),
                    orthogonality(h.V), orthogonality(g.eigenvectors())};
  });
}
template void spectral(Trial<float, DIMENSION>&);
template void spectral(Trial<double, DIMENSION>&);
} // namespace bench
