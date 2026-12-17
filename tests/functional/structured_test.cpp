/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fuzz_support.hpp"
#include <cmath>
#include <cstdlib>
#include <limits>
#include <source_location>
#include <string_view>

namespace {
using namespace functional_test;

// Deliberately derive the lower-triangle pattern independently. Reusing the
// LDL traversal would hide a skipped coefficient in both input and reference.
template <class A>
constexpr bool present(std::size_t i, std::size_t j) {
  if constexpr (ArrowheadOperator<A>) {
    constexpr auto q = A::shared_size;
    return j < q || (i - q) / A::local_size == (j - q) / A::local_size;
  } else if constexpr (BlockDiagonal<A>)
    return i / A::local_size == j / A::local_size;
  else if constexpr (Banded<A>) return i - j <= A::bandwidth;
  else return true;
}

struct Residuals {
  double absolute = 0;
  double scaled = 0;
};

template <class A, std::size_t E>
struct Fixture {
  using T = matrix_scalar_t<A>;
  static constexpr auto N = A::N;
  static constexpr auto scalar = std::same_as<T, float> ? "float" : "double";
  static constexpr double tolerance = std::same_as<T, float> ? 1e-4 : 1e-9;
  static constexpr double residual_limit =
      8 * N * std::numeric_limits<T>::epsilon();

  const char* name;
  std::size_t trial;
  A structured{};
  Matrix<T, N, N> dense{};
  Vector<T, N> expected;
  Matrix<T, E, N> eq;

  Fixture(const char* layout, std::size_t index, std::mt19937& rng)
      : name(layout), trial(index) {
    std::uniform_real_distribution<T> dist(-.05, .05);
    expected = make_vec<T, N>(rng, dist);
    eq = make_A<T, E, N>(rng, dist);
    // Positive diagonal congruence changes conditioning without changing
    // inertia. Global scales keep determinants representable even for float.
    constexpr T scales[] = {1, 0.25, 4};
    const T scale = scales[(trial / 2) % 3];
    const T first = (trial / 6) % 2 ? T(1) / 16 : T(1);
    for (std::size_t i = 0; i < N; ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        if (!present<A>(i, j)) continue;
        const T diagonal = trial % 2 && i == 0 ? -2 : 2;
        T value = scale * (i == j ? diagonal : dist(rng));
        if (i == 0) value *= first;
        if (j == 0) value *= first;
        structured.ref(i, j) = value;
        dense(i, j) = dense(j, i) = value;
      }
  }

  void check(bool ok, std::source_location where =
                          std::source_location::current()) const {
    if (ok) return;
    std::fprintf(
        stderr,
        "seed=%u layout=%s scalar=%s N=%zu E=%zu trial=%zu failed at %s:%u\n",
        Seed, name, scalar, N, E, trial, where.file_name(), where.line());
    std::abort();
  }

  void near(
      double actual, double reference,
      std::source_location where = std::source_location::current()) const {
    check(std::isfinite(reference) && std::abs(actual - reference) <=
                                          tolerance * (1 + std::abs(reference)),
          where);
  }

  // Componentwise backward error using the independent dense coefficients.
  // A large row must not mask an inaccurate solve in a small row.
  void check_residual(const auto& solution, const auto& rhs,
                      Residuals& worst) const {
    for (std::size_t i = 0; i < N; ++i) {
      double error = -static_cast<double>(rhs(i));
      double scale = std::abs(error);
      for (std::size_t j = 0; j < N; ++j) {
        const double term = static_cast<double>(dense(i, j)) * solution(j);
        error += term;
        scale += std::abs(term);
      }
      check(std::isfinite(scale) && std::abs(error) <= residual_limit * scale);
      worst.absolute = std::max(worst.absolute, std::abs(error));
      if (scale > 0)
        worst.scaled = std::max(worst.scaled, std::abs(error) / scale);
    }
  }

  void verify(Residuals& worst) const {
    const auto expanded = structured.to_dense();
    const auto difference = T(2) * structured - structured;
    const auto sum = structured + structured;
    const auto factor = LDL(structured);
    const auto reference = LDL(dense);
    check(factor.is_valid() && reference.is_valid());
    check(std::isfinite(reference.det()) && reference.det() != 0);
    near(static_cast<double>(factor.det()) / reference.det(), 1);

    const auto rhs = dense * expected;
    const auto product = structured * expected;
    const auto [solution, event] = factor.solve(rhs);
    check(event == (trial % 2 ? NumericalEvent::INDEFINITE_FACTORIZATION
                              : NumericalEvent::NONE));
    const auto lower = factor.L();
    const auto reconstructed = lower * factor.D() * transpose(lower);
    const auto columns = transpose(eq);
    const auto [solved, status] = factor.apply(columns);
    const auto [reference_solved, reference_status] = reference.apply(columns);
    check(status == event && reference_status == event);
    check_residual(solution, rhs, worst);
    for (std::size_t j = 0; j < E; ++j)
      check_residual(get_col(solved, j), get_col(columns, j), worst);

    for (std::size_t i = 0; i < N; ++i) {
      near(product(i), rhs(i));
      near(solution(i), expected(i));
      for (std::size_t j = 0; j < N; ++j) {
        near(expanded(i, j), dense(i, j));
        near(difference(i, j), dense(i, j));
        near(sum(i, j), 2 * dense(i, j));
        near(reconstructed(i, j),
             dense(factor.permutation(i), factor.permutation(j)));
      }
      for (std::size_t j = 0; j < E; ++j)
        near(solved(i, j), reference_solved(i, j));
    }
  }

  void benchmark() const {
    const auto factor = LDL(structured);
    const auto reference = LDL(dense);
    const auto rhs = dense * expected;
    const auto columns = transpose(eq);
    compare(
        "expand / copy", [&] { return structured.to_dense(); },
        [&] { return structured; });
    compare(
        "matvec", [&] { return dense * expected; },
        [&] { return structured * expected; });
    compare(
        "factor", [&] { return LDL(dense); }, [&] { return LDL(structured); });
    compare(
        "solve", [&] { return reference.solve(rhs); },
        [&] { return factor.solve(rhs); });
    compare(
        "apply", [&] { return reference.apply(columns); },
        [&] { return factor.apply(columns); });
    compare(
        "Schur", [&] { return eq * std::get<0>(reference.apply(columns)); },
        [&] { return eq * std::get<0>(factor.apply(columns)); });
  }
};

template <class A, std::size_t E = 2>
void run(const char* name, bool benchmark) {
  using Case = Fixture<A, E>;
  using Dense = Matrix<matrix_scalar_t<A>, A::N, A::N>;
  std::mt19937 rng(Seed);
  Residuals worst;
  for (std::size_t trial = 0; trial < DefaultTrials; ++trial)
    Case(name, trial, rng).verify(worst);
  std::printf("%s %s N=%zu E=%zu tol=%.3g max_abs_residual=%.6g "
              "max_scaled_residual=%.6g limit=%.6g "
              "matrix_bytes=%zu/%zu factor_bytes=%zu/%zu\n",
              name, Case::scalar, A::N, E, Case::tolerance, worst.absolute,
              worst.scaled, Case::residual_limit, sizeof(Dense), sizeof(A),
              sizeof(LDL<Dense>), sizeof(LDL<A>));
  if (benchmark) {
    rng.seed(Seed);
    Case(name, 0, rng).benchmark();
  }
}

template <class T>
void run_all(bool benchmark) {
  run<ArrowheadMatrix<T, 4>, 1>("scalar arrowhead", benchmark);
  run<ArrowheadMatrix<T, 4, 1, 3>>("wide shared block", benchmark);
  run<ArrowheadMatrix<T, 4, 3, 1>>("wide local blocks", benchmark);
  run<ArrowheadMatrix<T, 16, 2, 2>>("arrowhead", benchmark);
  run<BlockDiagonalMatrix<T, 8, 4>>("block diagonal", benchmark);
  run<BandedMatrix<T, 6, 0>>("diagonal", benchmark);
  run<BandedMatrix<T, 6, 5>>("full band", benchmark);
  run<BandedMatrix<T, 32, 2>>("banded", benchmark);
  run<PackedSymmetricMatrix<T, 6>>("packed", benchmark);
}
} // namespace

int main(int argc, char** argv) {
  const bool benchmark =
      argc == 2 && std::string_view(argv[1]) == "--benchmark";
  if (argc != 1 && !benchmark) return 2;
  std::printf("seed=%u trials_per_case=%zu dense/structured\n", Seed,
              DefaultTrials);
  run_all<float>(benchmark);
  run_all<double>(benchmark);
}
