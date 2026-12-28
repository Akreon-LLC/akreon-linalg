#pragma once
#include <cstddef>
namespace bench {
/// True only in the separately linked memory executable.
extern const bool memory_pass;
struct Memory {
  std::size_t stack_bytes = 0;
  std::size_t allocation_calls = 0;
  std::size_t requested_bytes = 0;
  std::size_t free_calls = 0;
};

/// Append one kernel's stack and heap counters to the current CSV row.
void write_memory(const Memory& memory);

/**
 * @brief Estimate touched stack including pthread overhead and count heap
 * allocations.
 *
 * @param[in] fn Callback run once on the measurement thread.
 * @param[in] arg Context passed to fn.
 * @return Stack estimate, allocation count, requested bytes and free count.
 * @pre Calls must be serialized because the worker stack is shared.
 */
Memory profile(void (*fn)(void*), void* arg);

/**
 * @brief Measure one kernel invocation outside the timed batches.
 *
 * @tparam F Kernel callable type.
 * @param[in] fn Kernel to profile.
 * @return Memory measurements for the worker thread.
 */
template <class F>
Memory probe(F& fn) {
  return profile(
      [](void* p) {
        auto value = (*static_cast<F*>(p))();
        asm volatile("" ::"m"(value) : "memory");
      },
      &fn);
}
} // namespace bench
