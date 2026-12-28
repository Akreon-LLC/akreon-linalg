#include "accuracy.hpp"
#include <array>

namespace {
struct Matrix {
  std::array<double, 4> data;
  double operator()(size_t i, size_t j) const { return data[2 * i + j]; }
};
} // namespace

/// Check independent residuals against small exact systems, even in Release.
int main() {
  using namespace bench::accuracy;
  Sum sum;
  sum.add(1e20);
  sum.add(1);
  sum.add(-1e20);
  if (sum.difference(1) != 0) return 1;

  // The rounded product is 1, but its exact value is 1 - 2^-54.
  Sum rounded;
  rounded.product(1 + 0x1p-27, 1 - 0x1p-27);
  if (rounded.difference(1) != -0x1p-54) return 2;

  const Matrix A{{4, 0, 0, 1}}, I{{1, 0, 0, 1}}, X{{0.25, 0, 0, 1}};
  auto errors = product<2>(2, 2, A, X, I, A);
  if (errors.left != 0 || errors.right != 3) return 3;
  if (backward<2, 2>(A, I, X) != 0 || backward<2, 2>(A, I, I) != 0.6) return 4;
  if (cholesky<2>(A, Matrix{{2, 0, 0, 1}}) != 0) return 5;
  const auto diagonal = [](size_t i) { return i == 0 ? 1. : 4.; };
  const auto reverse = [](size_t i) { return 1 - i; };
  if (reconstruct<2>(A, I, diagonal, reverse) != 0) return 6;
  errors = schur<2>(A, I, I, X);
  if (errors.left != 0.75 || errors.right != 0) return 7;
  return 0;
}
