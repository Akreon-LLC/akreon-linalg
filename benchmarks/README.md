# Linalg performance comparisons

Run from the repository root with Python 3.10+, CMake 3.30+, a C++26 compiler,
Eigen and OpenBLAS with LAPACKE. On macOS use AppleClang and
`brew install eigen openblas`. Ubuntu uses g++-14, libeigen3-dev,
libopenblas-dev and liblapacke-dev. These are optional developer dependencies.

```sh
python3 benchmarks/run.py --smoke
python3 benchmarks/run.py --smoke --lto --native
python3 benchmarks/run.py
python3 benchmarks/run.py --sizes 128 256 --seed 73 --trials 1
python3 benchmarks/run.py --no-blas --sizes 4 8
python3 -B -m unittest discover -s benchmarks
```

The runner enables AKREON_LINALG_BUILD_BENCHMARKS in a dedicated Release
build, compiles two jobs at a time and requests up to 256 MiB of stack for
large fixed-size temporaries. Each dimension compiles once
and links into separate timing and memory executables.
See [CMakeLists.txt](CMakeLists.txt) for the supported dimensions.
The full run uses 100 consecutive seeds from 42. Smoke uses five at 4, 8 and 16.
Dimension 8 exercises the multi-RHS LAPACK stride with two independent blocks.
Use the same toolchain and standard library for replay. Set BENCH_CPU to
record the CPU model if the OS restricts queries.

Use `--lto` to enable CMake's interprocedural optimization. CMake chooses the
toolchain's LTO mode, which may be ThinLTO. Use `--native` for `-mcpu=native`
on ARM64 or `-march=native` on x86. Both switches apply only to benchmark
targets. Native binaries may require CPU features unavailable on other hosts.
The runner records both settings and the base compiler flags in metadata.json.

## How timing works

The [harness](src/harness.hpp) measures **elapsed nanoseconds per operation**
on one thread. A *seed* selects the input. A *batch* repeats one operation on
that same input so the cost of reading the clock is spread over many calls.

1. **Check correctness.** Run Akreon and the reference on the same input.
   A nonfinite error or an error above `64 × N × epsilon` skips timing for
   that pair and fails the run. Epsilon is the scalar type's machine precision.
2. **Calibrate each side.** Start with one call and double the count until
   a practice batch takes at least 50 µs or reaches 1,048,576 calls.
   Keep the count and discard the practice timings.
3. **Time fresh batches.** Read `steady_clock` before and after each batch.
   Divide elapsed time by the call count. The harness alternates which
   implementation runs first across repetitions and seeds.
4. **Summarize by seed.** For the first seed, record the median of 101 batch
   averages per implementation. For each later seed, record one batch average
   per implementation.

**Example.** In one 8×8 double-precision matrix multiplication run, calibration
selected 2,048 calls. A batch taking 99.42 µs gives **99,420 ns ÷ 2,048 ≈ 48.54 ns
per multiplication**. The 50 µs target applies only to calibration.

| Question | Measurement |
|---|---|
| How fast is a typical input? | Median time across successful seeds |
| How long do 95% of inputs take at most? | Nearest-rank P95 across successful seeds |
| How much does timing vary on one input? | First-seed median, P95, P99 and maximum across 101 batch averages |
| How much faster is Akreon? | Median of the reference time divided by Akreon time for each successful seed |

Batch averages smooth out individual spikes. Even the maximum cannot establish
a worst-case latency bound for a single call.

### Numerical checks

Depending on the operation, the error measures an entrywise difference or a
reconstruction or solve residual. Real matrix comparisons divide the largest
absolute entry error by `max(1, largest absolute reference entry)`. Vector,
dot product, SVD and symmetric eigen checks use absolute errors.

## Memory measurements

Select **View** in `report.html` to switch from speedup to a memory metric.
Each cell reads **Akreon / reference**. For example, `0 / 64` in **Max heap
requested (B)** means the probe saw no requested bytes for Akreon and 64
for the reference. A dash means unmeasured. Zero only describes calls the
probe could observe.

| View | What one cell measures |
|---|---|
| Allocation-free probes (%) | Percentage of sampled invocations with zero observed allocation requests |
| Max allocation calls | Successful allocation and resize requests |
| Max heap requested (B) | Sum of request sizes, including the full new size of each successful resize |
| Max free calls | Explicit releases of non-null pointers, excluding implicit releases inside a resize |
| Median or max stack touched (B) | Estimated deepest stack write, including worker startup, runtime and return storage |
| Object storage (B) | First-seed size of the selected operand or factor, excluding workspace |

Each maximum is the largest single-invocation reading across successful
sampled seeds. The columns can reach their maxima on different seeds.
The case table gives the paired sample count. In `summary.csv` the raw
counter names hold maxima. `measurements.csv` retains individual readings.

**Keep the metrics separate.** Object storage can overlap stack or heap.
Requested bytes measure allocation traffic. They cannot establish peak live
memory or leaks.

### How the probe works

1. **Verify the counters.** An empty worker gives the stack baseline shown
   in the report. A positive control touches a 64 KiB buffer and checks six
   requests totaling 4,592 bytes and five explicit frees.
2. **Replay every timing seed by default.** The runner launches `memory_N` separately from
   `bench_N`. Both link the same kernel objects. Only the memory executable
   links the [allocator hooks](src/allocator.cpp). Each side runs once on a
   dedicated worker thread after input setup and numerical checks. Solves
   reuse existing factors. Factorization probes include numerical factorization.
   Eigen Sparse refactorizes with an existing solver after symbolic analysis
   and an initial factorization.
3. **Read the stack watermark.** The [profiler](src/profile.cpp) reserves
   a worker stack large enough for 64 dense double matrices, with a 2 MiB
   minimum. This gives 8 MiB at N=128 and 32 MiB at N=256. It fills the stack
   once with a known byte. After each worker exits, the profiler compares
   4 KiB blocks from the low end and locates the first changed byte within
   the first differing block. On a downward-growing stack this marks the
   deepest observed write. The profiler restores everything from that byte
   to the top before the next probe. Readings include thread overhead.
   The empty worker gives context for small differences and is never subtracted.
4. **Match the results.** The runner joins memory and timing by seed, scalar,
   dimension, operation, reference, layout and thread count. Unsampled seeds and failed
   numerical checks have blank memory fields. Missing or duplicate probes fail the run.

The hooks cover `malloc`, `calloc`, `realloc`, `aligned_alloc`,
`posix_memalign`, `free` and C++ allocation paths that reach them. macOS
uses dyld interposition. Linux uses GNU linker wrapping and routes replaceable
C++ allocation operators through the counters. Linux calls internal to shared
libraries such as OpenBLAS can bypass the wrappers. Both platforms exclude
other threads, preallocated workspace and custom allocators that bypass these
interfaces. Compare results on the same platform.

### Reproducing memory results for a preprint

1. Use a clean commit and record the CPU model. For example, run
   `python3 -B benchmarks/run.py --seed 42 --trials 100`
   to profile every timing input. For a shorter run, `--memory-trials N` profiles
   only the first N seeds. Choose N between one and the timing trial count.
2. Archive the run directory. Keep `metadata.json` (command, revision, build
   flags, compiler, Eigen, host, sampled seeds and control readings),
   `threads.log` (runtime OpenBLAS configuration), both CSVs and the report.
3. Report the sampled dimensions, layouts, precisions, seed count and hook
   coverage. The runner exits unsuccessfully after writing results if either
   Akreon implementation in a comparison requests heap storage, including
   zero-byte allocations. External reference requests are informational.
   Zero observed requests and the deepest observed stack write describe
   the tested inputs and build. Neither establishes an all-input bound.

## Reading a run

Open `report.html` to compare Akreon with external libraries and alternative
Akreon implementations. Filter the grid by operation, reference,
layout, precision or threads. Each column is a tested dimension. Hover for
median times or select an operation to open the plots. A 2× speedup means
Akreon took half the reference time.

With `--baseline`, open `regression.html` for the change in Akreon latency
between runs. Here −20% means 20% less time. Hover for both medians and the
number of matched successful seeds. The benchmark configuration
identifies the test setup. Both timings are Akreon, even for Eigen or LAPACK rows.

Both grids shade faster results green and slower results orange. The neutral
±5% band is a visual guide only. It does not measure statistical significance.

`report.md` lists winning dimensions for every suite. The CSV files retain
individual seed results and group summaries. `metadata.json` records the
build, machine and run settings under `out/benchmarks/<UTC>/`.

## Comparing runs

Eigen parallelism is disabled at compile time. The runner sets and verifies
the OpenBLAS thread count. Check `threads.log` and compare machine and build
settings in `metadata.json` before interpreting changes.

Use `--baseline out/benchmarks/<UTC>` when running a new benchmark, or compare
two saved runs without rebuilding.

```sh
python3 benchmarks/run.py --baseline BEFORE --compare AFTER
```

The runner writes `comparison.csv` and `regression.html` to the newer run's
directory. It matches successful single-thread measurements by seed, dimension,
precision, operation, layout and backend. For each pair it computes
`100 × (after_ns / before_ns − 1)`, then reports the median percentage change.
Positive changes mean slower execution. The two latency medians are shown
separately for context. Their ratio can give a different result.

## Coverage

- Dot products use vectors. GEMV, GEMM and transpose products use row-major
  matrices. Dense kernels run on full, arrowhead, bandwidth-two, four-wide
  block diagonal and irregular sparse patterns. The sparse mask retains the
  diagonal and approximately 10% of off-diagonal entries. At small sizes
  some patterns coincide. Dense masks retain full storage and arithmetic.
- Starting at N=3, strictly diagonally dominant SPD systems exercise Cholesky,
  LDLᵀ and reuse of LDLᵀ factors for one RHS, two RHS and Rᵀ A⁻¹ R. Pivot
  policies may differ. LAPACK Cholesky includes the input-preserving copy.
- `apply_1`, `apply_2`, `apply_4` and `apply_8` compare batched LDLᵀ apply
  with repeated vector solves using the same factor and RHS. The
  `structured_vs_columns` series uses packed storage for the dense pattern.
- At multiples of four, native packed, banded, block and arrowhead kernels
  compete against dense Akreon on the same coefficients. These comparisons
  cover GEMV, LDLᵀ, both solves and Schur formation. Input layout assembly
  is excluded. Linalg has no general-purpose sparse backend.
- Through N=16, each matrix pattern also exercises Householder QR, full SVD
  and symmetric eigenvectors on well-conditioned SPD matrices. QR times the
  factorization alone. Akreon SVD uses the Gram matrix and complex vector
  storage. Eigen uses Jacobi SVD and real storage. Symmetric eigen timings
  compare Akreon's general shifted QR with Eigen's self-adjoint solver. Results describe these
  implementations on this input family. They do not establish behavior for
  ill-conditioned, rectangular or nonsymmetric problems.

## Direct single-thread references

Run `python3 benchmarks/run.py --sizes 4 16 64 256 --trials 5`.
Filter report.html by backend or open the direct table in report.md.
Each pair uses identical SPD coefficients and RHS values. Timings exclude
layout conversion and symbolic setup. GEMV uses one vector. Factor measures
numerical factorization. Solve, apply and Schur reuse factors for one RHS,
two RHS and Rᵀ A⁻¹ R respectively.

- `eigen_sparse` uses compressed column-major GEMV and SimplicialLDLT with
  default ordering. Analyze once per input and reuse the symbolic pattern
  for factorize. Arrow, banded and block use native Akreon storage at
  multiples of four. Irregular sparse uses dense Akreon at N ≥ 3.
- `lapack_band` uses lower symmetric band storage with two subdiagonals
  (SBMV, PBTRF, PBTRS). `lapack_packed` uses packed lower triangles
  (SPMV, PPTRF, PPTRS). `lapack_block` applies those packed routines
  independently per four-wide block. GEMV is BLAS. LAPACK uses Cholesky
  against Akreon LDLᵀ, including copies to preserve inputs. The final
  Schur product uses Eigen. No specialized LAPACK arrow kernel is assumed.
- Storage shows first-seed bytes for one matrix for GEMV or one factor
  for factorization and reuse. Eigen Sparse includes the object and logical
  CSC values, row indices and column offsets, plus D and permutations for
  LDLᵀ. Excludes allocator overhead, unused capacity and symbolic workspace.
  These bytes can overlap stack or heap. Do not sum the columns.

## Automation

PRs run Linux x64 smoke checks with a 30-minute timeout. Every Monday at
06:23 UTC and on manual dispatch, the full suite runs on Linux x64 and ARM64
with a two-hour timeout per runner. Timings are informational.

[Public benchmarks](https://akreon.ai/akreon-linalg/benchmarks/) update only
after both jobs succeed on `main`. Pages publishes the dashboards, measurements,
summaries and environment metadata from that run together. Compare CPU and
compiler details before comparing timings. PR checks, branch runs and revision
comparisons stay out of the public reports.

Documentation builds reuse the latest successful pair. Before the first full
run the page shows a pending message. Actions artifacts expire after 30 days.
If the latest pair expires or is incomplete, deployment stops to preserve the
live site. Dispatch **Linalg benchmarks** on `main` to refresh both reports.
