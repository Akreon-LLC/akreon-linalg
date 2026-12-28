#include "harness.hpp"
#include <akreon/linalg/linalg.hpp>
#include <Eigen/Dense>
namespace bench {
using namespace linalg;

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
         sizeof(q), sizeof(r));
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
  t.pair("svd", "eigen", sv, esv, se, sizeof(s), sizeof(z));
  t.pair("symmetric_eig", "eigen", ac, ec, he, sizeof(h), sizeof(g));
}
template void spectral(Trial<float, DIMENSION>&);
template void spectral(Trial<double, DIMENSION>&);
} // namespace bench
