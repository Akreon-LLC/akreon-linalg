#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <vector>

namespace bench {
/// Independent, dimensionless errors for one successful seed.
struct Accuracy {
  double left, right;
  double left_orthogonality = 0, right_orthogonality = 0;
};

namespace accuracy {
/// Compensate product rounding with FMA and addition rounding with TwoSum.
/// This also works where long double has only 53 significand bits.
struct Sum {
  double high = 0, low = 0;

  void add(double x) {
    const double total = high + x;
    const double part = total - high;
    low += (high - (total - part)) + (x - part);
    high = total;
  }

  void product(double x, double y) {
    const double p = x * y;
    add(p);
    low += std::fma(x, y, -p);
  }

  double difference(double x) const { return (high - x) + low; }
};

/// Compare two results against the same compensated target, entry by entry.
struct Errors {
  double left = 0, right = 0, scale = 1;
  void observe(Sum target, double a, double b) {
    scale = std::max(scale, std::abs(target.high + target.low));
    left = std::max(left, std::abs(target.difference(a)));
    right = std::max(right, std::abs(target.difference(b)));
    if (!std::isfinite(a) || !std::isfinite(b) ||
        !std::isfinite(target.high + target.low))
      left = right = INFINITY;
  }
  Accuracy result() const { return {left / scale, right / scale}; }
};

/// Recompute each output entry from the original operands before comparison.
template <size_t N>
Accuracy product(size_t rows, size_t cols, auto a, auto b, auto x, auto y) {
  Errors errors;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) {
      Sum target;
      for (size_t k = 0; k < N; ++k) target.product(a(i, k), b(k, j));
      errors.observe(target, x(i, j), y(i, j));
    }
  return errors.result();
}

/// Compare matrix-vector products in the original input order.
template <size_t N>
Accuracy gemv(const auto& A, const auto& v, const auto& x, const auto& y) {
  return product<N>(
      N, 1, [&](auto i, auto k) { return A(i, k); },
      [&](auto k, auto) { return v(k); }, [&](auto i, auto) { return x(i); },
      [&](auto i, auto) { return y(i); });
}

/// Return the worst normwise backward error over independent RHS columns.
template <size_t N, size_t K>
double backward(const auto& A, const auto& B, const auto& X) {
  auto entry = [](const auto& M, size_t i, size_t j) -> double {
    if constexpr (requires { M(i, j); }) return M(i, j);
    else return M(i);
  };
  double norm = 0, worst = 0;
  for (size_t i = 0; i < N; ++i) {
    double row = 0;
    for (size_t k = 0; k < N; ++k) row += std::abs(double(A(i, k)));
    norm = std::max(norm, row);
  }
  for (size_t j = 0; j < K; ++j) {
    double x = 0, b = 0, residual = 0;
    for (size_t i = 0; i < N; ++i) {
      Sum sum;
      for (size_t k = 0; k < N; ++k) sum.product(A(i, k), entry(X, k, j));
      const double delta = sum.difference(entry(B, i, j));
      if (!std::isfinite(delta)) return INFINITY;
      residual = std::max(residual, std::abs(delta));
      x = std::max(x, std::abs(entry(X, i, j)));
      b = std::max(b, std::abs(entry(B, i, j)));
    }
    const double scale = norm * x + b;
    if (scale) worst = std::max(worst, residual / scale);
  }
  return worst;
}

/// Reconstruct L D Lᵀ against the input in factor order. D is identity for LLᵀ.
template <size_t N>
double reconstruct(const auto& A, const auto& L, auto diagonal, auto original) {
  double error = 0, scale = 1;
  for (size_t i = 0; i < N; ++i)
    for (size_t j = 0; j <= i; ++j) {
      Sum sum;
      for (size_t k = 0; k <= j; ++k) {
        const double x = L(i, k), y = L(j, k), d = diagonal(k);
        const double p = x * d;
        sum.product(p, y);
        sum.low += std::fma(x, d, -p) * y;
      }
      const double expected = A(original(i), original(j));
      const double delta = sum.difference(expected);
      if (!std::isfinite(delta)) return INFINITY;
      error = std::max(error, std::abs(delta));
      scale = std::max(scale, std::abs(expected));
    }
  return error / scale;
}

template <size_t N>
double cholesky(const auto& A, const auto& L) {
  return reconstruct<N>(
      A, L, [](size_t) { return 1.; }, [](size_t i) { return i; });
}

template <size_t N>
double ldlt(const auto& A, const auto& f) {
  const auto D = f.D();
  return reconstruct<N>(
      A, f.L(), [&](size_t k) { return D(k, k); }, f.permutation);
}

/// Independent SPD solve followed by a compensated residual correction.
/// RᵀX + Xᵀ(R − AX) differs from RᵀA⁻¹R only quadratically in solve error.
template <size_t N>
Accuracy schur(const auto& A, const auto& R, const auto& left,
               const auto& right) {
  std::vector<double> L(N * N), X(N * 2);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      double value = A(i, j);
      for (size_t k = 0; k < j; ++k) value -= L[i * N + k] * L[j * N + k];
      L[i * N + j] = i == j ? std::sqrt(value) : value / L[j * N + j];
    }
    for (size_t j = 0; j < 2; ++j) {
      double value = R(i, j);
      for (size_t k = 0; k < i; ++k) value -= L[i * N + k] * X[2 * k + j];
      X[2 * i + j] = value / L[i * N + i];
    }
  }
  for (size_t i = N; i-- > 0;)
    for (size_t j = 0; j < 2; ++j) {
      double value = X[2 * i + j];
      for (size_t k = i + 1; k < N; ++k) value -= L[k * N + i] * X[2 * k + j];
      X[2 * i + j] = value / L[i * N + i];
    }
  Errors errors;
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 2; ++j) {
      Sum target;
      for (size_t k = 0; k < N; ++k) {
        Sum ax;
        for (size_t l = 0; l < N; ++l) ax.product(A(k, l), X[2 * l + j]);
        target.product(R(k, i), X[2 * k + j]);
        target.product(-X[2 * k + i], ax.difference(R(k, j)));
      }
      errors.observe(target, left(i, j), right(i, j));
    }
  return errors.result();
}
} // namespace accuracy
} // namespace bench
