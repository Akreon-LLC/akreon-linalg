/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "akreon/linalg/linalg.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <random>
#include <cstdio>

namespace functional_test {
using namespace linalg;
constexpr unsigned Seed = 42;
constexpr std::size_t DefaultTrials = 100;
template <typename T, std::size_t Rows, std::size_t Cols>
auto make_A(std::mt19937& rng, std::uniform_real_distribution<T>& dist) {
  Matrix<T, Rows, Cols> A;
  for (std::size_t i = 0; i < Rows; ++i)
    for (std::size_t j = 0; j < Cols; ++j) A(i, j) = dist(rng);
  return A;
}

template <typename T, std::size_t N>
auto make_vec(std::mt19937& rng, std::uniform_real_distribution<T>& dist) {
  Vector<T, N> b;
  for (std::size_t i = 0; i < N; ++i) b(i) = dist(rng);
  return b;
}

template <class F>
double median(F fn) {
  std::array<double, 31> samples{};
  for (auto& s : samples) {
    auto start = std::chrono::steady_clock::now();
    // Batch short kernels so a single timer tick cannot dominate the ratio.
    constexpr int batch = 64;
    for (int iteration = 0; iteration < batch; ++iteration) {
      auto value = fn();
#if defined(__GNUC__) || defined(__clang__)
      asm volatile("" : : "g"(&value) : "memory");
#endif
    }
    s = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - start)
            .count() /
        batch;
  }
  std::sort(samples.begin(), samples.end());
  return samples[15];
}
void compare(const char* name, auto dense, auto sparse) {
  auto d = median(dense), s = median(sparse);
  if (d > 0 && s > 0)
    std::printf("%s %.2f / %.2f ns (%.2fx)\n", name, d, s, d / s);
  else std::printf("%s below timer resolution\n", name);
}

} // namespace functional_test
