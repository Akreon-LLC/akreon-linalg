#include "profile.hpp"
#include <cstdlib>
#include <new>

// Only the profiling executable links these hooks. Keep them allocation-free.
namespace {
thread_local bench::Memory* active = nullptr;

void record(void* result, std::size_t bytes) {
  if (active && result) {
    ++active->allocation_calls;
    active->requested_bytes += bytes;
  }
}
} // namespace

namespace bench {
void track_allocations(Memory* counters) { active = counters; }
} // namespace bench

#ifdef __APPLE__
// dyld redirects callers outside this dylib. Within it the original functions
// remain callable, including when the system C++ runtime uses malloc.
#define ORIGINAL(name) name
#define INTERPOSE(name)                                                        \
  __attribute__((used, section("__DATA,__interpose"))) static const struct {   \
    decltype(&wrap_##name) replacement;                                        \
    decltype(&name) original;                                                  \
  } hook_##name = {wrap_##name, name}
#else
// GNU ld wraps unresolved calls from objects linked into the executable.
#define ORIGINAL(name) __real_##name
#define INTERPOSE(name)                                                        \
  extern "C" decltype(wrap_##name) __wrap_##name                               \
      __attribute__((alias("wrap_" #name)))
extern "C" {
decltype(malloc) __real_malloc;
decltype(calloc) __real_calloc;
decltype(realloc) __real_realloc;
decltype(aligned_alloc) __real_aligned_alloc;
decltype(posix_memalign) __real_posix_memalign;
decltype(free) __real_free;
}
#endif

extern "C" void* wrap_malloc(size_t bytes) {
  void* p = ORIGINAL(malloc)(bytes);
  record(p, bytes);
  return p;
}
INTERPOSE(malloc);

extern "C" void* wrap_calloc(size_t count, size_t bytes) {
  void* p = ORIGINAL(calloc)(count, bytes);
  record(p, count * bytes);
  return p;
}
INTERPOSE(calloc);

extern "C" void* wrap_realloc(void* old, size_t bytes) {
  void* p = ORIGINAL(realloc)(old, bytes);
  record(p, bytes);
  return p;
}
INTERPOSE(realloc);

extern "C" void* wrap_aligned_alloc(size_t alignment, size_t bytes) {
  void* p = ORIGINAL(aligned_alloc)(alignment, bytes);
  record(p, bytes);
  return p;
}
INTERPOSE(aligned_alloc);

extern "C" int wrap_posix_memalign(void** out, size_t alignment, size_t bytes) {
  int status = ORIGINAL(posix_memalign)(out, alignment, bytes);
  if (!status) record(*out, bytes);
  return status;
}
INTERPOSE(posix_memalign);

extern "C" void wrap_free(void* p) {
  if (active && p) ++active->free_calls;
  ORIGINAL(free)(p);
}
INTERPOSE(free);

#ifndef __APPLE__
// libstdc++ is normally shared, so route C++ requests through the same hooks.
static void* allocate(size_t n, size_t alignment = 0) {
  void* p = nullptr;
  if (alignment) {
    if (wrap_posix_memalign(&p, alignment, n ? n : 1)) throw std::bad_alloc();
  } else p = wrap_malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void* operator new(size_t n, std::align_val_t a) {
  return allocate(n, size_t(a));
}
void* operator new[](size_t n, std::align_val_t a) {
  return allocate(n, size_t(a));
}
void operator delete(void* p) noexcept { wrap_free(p); }
void operator delete[](void* p) noexcept { wrap_free(p); }
void operator delete(void* p, size_t) noexcept { wrap_free(p); }
void operator delete[](void* p, size_t) noexcept { wrap_free(p); }
void operator delete(void* p, std::align_val_t) noexcept { wrap_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { wrap_free(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept {
  wrap_free(p);
}
void operator delete[](void* p, size_t, std::align_val_t) noexcept {
  wrap_free(p);
}

#endif
