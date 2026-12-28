#include "dense.hpp"
#include "factor.hpp"
#include <iostream>
#include <string>
#include <string_view>

namespace bench {
template <class T>
void spectral(Trial<T, DIMENSION>&);
} // namespace bench

/**
 * @brief Run single-threaded comparisons for both scalar precisions.
 *
 * @param[in] argc Argument count including the executable.
 * @param[in] argv Executable, initial seed, trial count and thread count and
 * optional extended suite.
 * @return Zero on success, 1 on numerical failure, 2 for a wrong argument count
 * or 3 for a thread configuration mismatch.
 */
int main(int argc, char** argv) {
  if (argc != 4 && (argc != 5 || std::string_view(argv[4]) != "--extended"))
    return 2;
  constexpr int threads = 1;
  if (std::string_view(argv[3]) != "1" || Eigen::nbThreads() != 1) return 3;
  std::cerr << "Eigen=1";
#ifdef BENCH_BLAS
  openblas_set_num_threads(threads);
  if (openblas_get_num_threads() != threads) return 3;
  std::cerr << " OpenBLAS=" << openblas_get_num_threads() << " "
            << openblas_get_config();
#endif
  std::cerr << "\n";
  const auto seed = static_cast<unsigned>(std::stoul(argv[1]));
  const auto trials = std::stoul(argv[2]);
  bool failed = false;
  auto run = [&]<class T>() {
    for (unsigned i = 0; i < trials; ++i) {
      bench::Trial<T, DIMENSION> t{seed + i, bool(i % 2), i == 0, threads,
                                   argc == 5};
      for (auto layout : bench::patterns) {
        t.layout = layout;
        bench::dense(t);
        bench::factor(t);
        if constexpr (DIMENSION <= 16) bench::spectral(t);
        failed |= t.failed;
      }
    }
  };
  run.operator()<float>();
  run.operator()<double>();
  return failed;
}
