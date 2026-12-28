#pragma once
#include "profile.hpp"
#include "accuracy.hpp"
#include <iomanip>
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

namespace bench {
using namespace std::chrono;

/**
 * @brief Time a batch while keeping each result visible to the compiler.
 *
 * @tparam F Kernel callable type.
 * @param[in] fn Kernel to invoke.
 * @param[in] count Positive number of invocations.
 * @return Mean elapsed nanoseconds per invocation.
 */
template <class F>
double batch(F& fn, int count) {
  auto start = steady_clock::now();
  for (int i = 0; i < count; ++i) {
    asm volatile("" ::: "memory");
    auto value = fn();
    asm volatile("" : : "m"(value) : "memory");
  }
  return duration<double, std::nano>(steady_clock::now() - start).count() /
         count;
}

/**
 * @brief Choose how many calls to time together to amortize clock overhead.
 *
 * Double the call count until a trial batch takes at least 50 microseconds
 * or reaches the cap. Only the count carries over to the recorded batches.
 *
 * @tparam F Kernel callable type.
 * @param[in] fn Kernel to time.
 * @return Invocation count capped at 1,048,576.
 */
template <class F>
int calibrate(F& fn) {
  constexpr int min_batch_ns = 50'000;
  constexpr int max_iterations = 1'048'576;
  int count = 1;
  while (batch(fn, count) * count < min_batch_ns && count < max_iterations)
    count *= 2;
  return count;
}
inline constexpr std::string_view patterns[] = {"dense", "arrow", "banded",
                                                "block", "sparse"};

/**
 * @brief Select entries of a symmetric mask independently of coefficient draws.
 *
 * @param[in] layout Matrix pattern.
 * @param[in] i Row index.
 * @param[in] j Column index.
 * @param[in] seed Seed for the sparse mask.
 * @return True for diagonal entries and entries retained by the pattern.
 */
inline bool present(std::string_view layout, size_t i, size_t j,
                    unsigned seed) {
  if (i < j) std::swap(i, j);
  if (i == j || layout == "dense") return true;
  if (layout == "arrow") return j == 0;
  if (layout == "banded") return i - j <= 2;
  if (layout == "block") return i / 4 == j / 4;
  unsigned hash = seed + unsigned(i * 257 + j);
  hash = (hash ^ (hash >> 16)) * 0x45d9f3bu;
  return (hash ^ (hash >> 16)) % 10 == 0;
}
/// One paired observation per operation, competitor and seed.
template <class T, size_t N>
struct Trial {
  unsigned seed;
  bool reference_first;
  bool first_seed;
  int threads;
  bool extended;
  std::string_view layout = "dense";
  bool failed = false;

  /**
   * @brief Write a paired CSV observation, skipping timing if validation fails.
   *
   * @tparam A Akreon callable type.
   * @tparam B Reference callable type.
   * @param[in] op Operation label.
   * @param[in] backend Reference label.
   * @param[in] akreon Akreon kernel.
   * @param[in] reference Reference kernel.
   * @param[in] error Numerical error checked before timing.
   * @param[in] akreon_bytes Akreon storage in bytes.
   * @param[in] assess Untimed independent errors computed only for timed cases.
   * @param[in] reference_bytes Reference storage in bytes.
   */
  template <class A, class B>
  void pair(const char* op, const char* backend, A akreon, B reference,
            double error, size_t akreon_bytes, size_t reference_bytes,
            auto assess) {
    bool ok = std::isfinite(error) &&
              error <= 64 * N * std::numeric_limits<T>::epsilon();
    failed |= !ok;
    // Keep numerical checks active even when the timing study is disabled.
    const std::string_view comparison = backend;
    const bool optional =
        comparison.ends_with("_vs_columns") || comparison == "eigen_sparse";
    const bool dense = comparison == "eigen" || comparison == "blas" ||
                       comparison == "lapack" ||
                       comparison == "dense_vs_columns";
    const std::string_view operation = op;
    const bool iterative = operation == "svd" || operation == "symmetric_eig";
    if ((optional && !extended) || (dense && layout != "dense" && !iterative)) {
      if (!ok)
        std::cerr << "\nCheck failed: seed=" << seed << " N=" << N << " "
                  << (sizeof(T) == 4 ? "float" : "double") << " " << layout
                  << " " << backend << " " << op << " error=" << error;
      return;
    }
    double akreon_ns = 0, reference_ns = 0;
    if (memory_pass) {
      std::cout << seed << ',' << (sizeof(T) == 4 ? "float" : "double") << ','
                << N << ',' << op << ',' << backend << ',' << layout << ','
                << threads;
      if (ok) {
        write_memory(probe(akreon));
        write_memory(probe(reference));
      } else std::cout << ",,,,,,,,";
      std::cout << '\n';
      return;
    }
    Accuracy errors{};
    if (ok) {
      errors = assess();
      ok = std::isfinite(errors.left) && std::isfinite(errors.right) &&
           std::isfinite(errors.left_orthogonality) &&
           std::isfinite(errors.right_orthogonality);
      failed |= !ok;
    }
    constexpr int jitter_samples = 101;
    std::array<double, jitter_samples> akreon_samples{}, reference_samples{};
    int akreon_count = 0, reference_count = 0;
    if (ok) {
      akreon_count = calibrate(akreon);
      reference_count = calibrate(reference);
      const int repeats = first_seed ? jitter_samples : 1;
      for (int k = 0; k < repeats; ++k) {
        if (reference_first != bool(k % 2)) {
          reference_samples[k] = batch(reference, reference_count);
          akreon_samples[k] = batch(akreon, akreon_count);
        } else {
          akreon_samples[k] = batch(akreon, akreon_count);
          reference_samples[k] = batch(reference, reference_count);
        }
      }
      std::sort(akreon_samples.begin(), akreon_samples.begin() + repeats);
      std::sort(reference_samples.begin(), reference_samples.begin() + repeats);
      akreon_ns = akreon_samples[repeats / 2];
      reference_ns = reference_samples[repeats / 2];
    }
    std::cout << seed << ',' << (sizeof(T) == 4 ? "float" : "double") << ','
              << N << ',' << op << ',' << backend << ',' << akreon_ns << ','
              << reference_ns << ',' << error << ',' << akreon_bytes << ','
              << reference_bytes << ',' << ok << ',' << layout << ','
              << threads;
    if (first_seed && ok) {
      std::cout << ',' << akreon_count << ',' << reference_count << ','
                << akreon_samples[95] << ',' << akreon_samples[99] << ','
                << akreon_samples.back() << ',' << reference_samples[95] << ','
                << reference_samples[99] << ',' << reference_samples.back();
    } else std::cout << ",,,,,,,,";
    if (ok) {
      std::cout << std::setprecision(17) << ',' << errors.left << ','
                << errors.right;
      if (operation == "svd" || operation == "symmetric_eig" ||
          operation == "qr")
        std::cout << ',' << errors.left_orthogonality << ','
                  << errors.right_orthogonality;
      else std::cout << ",,";
      std::cout << std::setprecision(6);
    } else std::cout << ",,,,";
    std::cout << '\n';
  }
};

/**
 * @brief Measure the largest absolute entry error relative to the reference
 * scale.
 *
 * @tparam R Row count.
 * @tparam C Column count.
 * @tparam MatA Computed matrix type.
 * @tparam MatB Reference matrix type.
 * @param[in] A Computed result.
 * @param[in] B Reference result.
 * @return Maximum error divided by the larger of one and the maximum absolute
 * reference entry, or infinity for a nonfinite difference.
 */
template <size_t R, size_t C, class MatA, class MatB>
double diff(const MatA& A, const MatB& B) {
  double e = 0, s = 1;
  for (size_t i = 0; i < R; ++i)
    for (size_t j = 0; j < C; ++j) {
      double d = std::abs(double(A(i, j)) - B(i, j));
      if (!std::isfinite(d)) return INFINITY;
      e = std::max(e, d);
      s = std::max(s, std::abs(double(B(i, j))));
    }
  return e / s;
}
} // namespace bench
