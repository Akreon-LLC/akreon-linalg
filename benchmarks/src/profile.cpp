#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <iostream>
#include <pthread.h>
#include <stdexcept>
#include "profile.hpp"

namespace bench {
#ifdef BENCH_PROFILE
const bool memory_pass = true;
void track_allocations(Memory*);
#else
const bool memory_pass = false;
static void track_allocations(Memory*) {}
#endif
} // namespace bench

namespace {
struct Job {
  void (*fn)(void*);
  void* arg;
  bench::Memory result{};
};

/**
 * @brief Run a kernel with allocation tracking enabled for this thread.
 *
 * @param[in,out] raw Pointer to the job containing the callback and its
 * measurements.
 * @return A null thread result.
 */
void* worker(void* raw) {
  auto& job = *static_cast<Job*>(raw);
  bench::track_allocations(&job.result);
  job.fn(job.arg);
  bench::track_allocations(nullptr);
  return nullptr;
}
} // namespace
namespace bench {
void write_memory(const Memory& memory) {
  std::cout << ',' << memory.stack_bytes << ',' << memory.allocation_calls
            << ',' << memory.requested_bytes << ',' << memory.free_calls;
}

Memory profile(void (*fn)(void*), void* arg) {
  constexpr size_t mib = 1024 * 1024;
  // Allow room for 64 dense double matrices, with a floor for pthread and BLAS.
  constexpr size_t matrix_bytes = DIMENSION * DIMENSION * sizeof(double);
  constexpr size_t stack_bytes = std::max(2 * mib, 64 * matrix_bytes);
  constexpr size_t alignment = 65536;
  constexpr unsigned char watermark = 0xa5;
  static_assert(stack_bytes % alignment == 0);
  static auto* stack = [] {
    auto* data =
        static_cast<unsigned char*>(std::aligned_alloc(alignment, stack_bytes));
    if (!data) throw std::bad_alloc();
    std::memset(data, watermark, stack_bytes);
    return data;
  }();
  pthread_attr_t attr;
  pthread_t thread;
  Job job{fn, arg};
  if (pthread_attr_init(&attr) ||
      pthread_attr_setstack(&attr, stack, stack_bytes) ||
      pthread_create(&thread, &attr, worker, &job) ||
      pthread_join(thread, nullptr))
    throw std::runtime_error("stack probe failed");
  pthread_attr_destroy(&attr);
  // Compare whole blocks first, including gaps between sparse stack writes.
  unsigned char untouched[4096];
  std::memset(untouched, watermark, sizeof(untouched));
  size_t i = 0;
  while (i + sizeof(untouched) <= stack_bytes &&
         std::memcmp(stack + i, untouched, sizeof(untouched)) == 0)
    i += sizeof(untouched);

  while (i < stack_bytes && stack[i] == watermark) ++i;
  job.result.stack_bytes = stack_bytes - i;
  // Only the suffix from the deepest write needs restoring before reuse.
  std::memset(stack + i, watermark, job.result.stack_bytes);
  return job.result;
}
} // namespace bench
