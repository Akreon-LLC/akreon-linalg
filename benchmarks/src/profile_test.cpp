#include "profile.hpp"
#include <cstdio>
#include <cstdlib>
#include <new>

/**
 * @brief Verify stack watermarking and each intercepted allocation family.
 * @return Zero if the empty and positive controls match expectations.
 */
int main() {
  auto empty = [] { return 0; };
  auto control = [] {
    volatile unsigned char scratch[65536];
    for (std::size_t i = 0; i < sizeof(scratch); i += 1024) scratch[i] = 42;
    asm volatile("" ::"m"(scratch) : "memory");
    auto observe = [](void* p) {
      if (!p) std::abort();
      asm volatile("" ::"r"(p) : "memory");
    };
    void* p = std::malloc(16);
    observe(p);
    p = std::realloc(p, 32);
    observe(p);
    std::free(p);
    p = std::calloc(4, 16);
    observe(p);
    std::free(p);
    p = std::aligned_alloc(64, 128);
    observe(p);
    std::free(p);
    if (posix_memalign(&p, 64, 256)) std::abort();
    observe(p);
    std::free(p);
    p = ::operator new(4096);
    observe(p);
    ::operator delete(p);
    return scratch[0];
  };
  auto base = bench::probe(empty);
  auto measured = bench::probe(control);
  // A deep write must not leak into the next shallow measurement.
  auto repeated = bench::probe(empty);
  std::printf("{\"stack_baseline\":%zu,\"control_stack\":%zu,\"allocation_"
              "calls\":%zu,\"requested_bytes\":%zu,\"free_calls\":%zu}\n",
              base.stack_bytes, measured.stack_bytes, measured.allocation_calls,
              measured.requested_bytes, measured.free_calls);
  const auto deep_threshold = base.stack_bytes + 32768;
  return repeated.stack_bytes >= deep_threshold || repeated.allocation_calls ||
         repeated.free_calls || base.allocation_calls || base.free_calls ||
         measured.allocation_calls != 6 ||
         measured.requested_bytes != 16 + 32 + 64 + 128 + 256 + 4096 ||
         measured.free_calls != 5 || measured.stack_bytes < deep_threshold;
}
