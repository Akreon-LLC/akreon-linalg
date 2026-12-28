# Linalg performance comparisons

Run from the repository root with Python 3.10+, CMake 3.30+, a C++26 compiler,
Eigen and OpenBLAS with LAPACKE. On macOS use AppleClang and
`brew install eigen openblas`. Ubuntu uses g++-14, libeigen3-dev,
libopenblas-dev and liblapacke-dev. These are optional developer dependencies.

```sh
python3 benchmarks/run.py --smoke
python3 benchmarks/run.py --smoke --extended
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

1. **Check correctness and measure accuracy.** Run Akreon and the reference on the same input.
   A nonfinite gate error or a gate error above `64 × N × epsilon` skips timing for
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

### Timing metrics

For each case, let `aᵢ` and `bᵢ` be the Akreon and reference timings for
passing seed `i`. Each seed has equal weight, including the first. For
percentiles, sort the readings from smallest to largest and use one-based ranks.

| Dashboard metric | Calculation |
|---|---|
| Paired speedup | Median of the per-seed ratios `bᵢ / aᵢ`. This can differ from the ratio of the two medians. |
| Median latency (ns) | Median of each side’s seed timings. For an even count, average the two middle values. |
| P95 latency (ns) | Rank `ceil(0.95 × passing seeds)` on each side. With five smoke seeds, this is the maximum. |
| Fixed P50 (ns) | Rank 51 of 101 batch averages on the first seed, separately for each side. |
| Fixed P99 (ns) | Rank 100 of those same 101 averages, the second slowest. |

The fixed-input readings are unavailable if the first seed fails. Batch
averages can hide individual spikes. They cannot establish per-call jitter
or real-time bounds. For offline analysis, `summary.csv` retains fixed P95,
maximum and normalized spread `100 × (P99 / P50 − 1)` in `tail_pct` and
`reference_tail_pct`. A small median can magnify noise in this percentage.

### Comparative accuracy

Each successful timing seed also gets two independent numerical errors.
The [accuracy helpers](src/accuracy.hpp) run before calibration, outside
the timed batches and memory probes. The dashboard shows the maximum for
each side over the same passing seeds. These maxima can occur on different
seeds. Compare values within one operation and precision.

Write `m(X)` for the largest absolute entry of X. Unless specified below,
the scaled error is `m(actual − target) / max(1, m(target))`.

| Operation | Max numerical error per implementation |
|---|---|
| Dot, GEMV, GEMM and transpose product | Scaled difference from a common reference computed from the original operands. Fused multiply-add recovers product rounding errors and TwoSum compensates summation in double precision. |
| Cholesky and LDLᵀ | Reconstruct `L Lᵀ` or `L D Lᵀ` against the input in elimination order. Apply each factor’s permutation and unpack structured reference factors first. |
| Single or multiple RHS and RHS scaling | Worst column’s normwise backward error, `‖Ax − b‖∞ / (‖A‖∞ ‖x‖∞ + ‖b‖∞)`. The matrix norm is the maximum absolute row sum. An exact zero system scores zero. |
| Schur | Scaled difference from an independent double-precision Cholesky solve with compensated correction `RᵀX + Xᵀ(R − AX)`. For symmetric positive definite A this cancels the first-order solve error. |
| QR and SVD | Scaled reconstruction error for `Q R` or `U Σ Vᴴ` against A. |
| Symmetric eigen | Scaled eigenpair residual for `A V` against `V Λ`, using that implementation’s own eigenvectors and eigenvalues. |

**Max orthogonality error** is `m(QᴴQ − I)` for QR or the symmetric
eigenbasis. For SVD take the larger error of the U and V bases. Other
operations show a dash. Spectral checks use complex long double arithmetic,
which can have the same precision as double on some platforms. All references
are numerical approximations. Small differences may reflect roundoff in the
check itself.

Both CSVs use `numerical_error` and `orthogonality` for Akreon and the
`reference_` prefix for the second side. The raw file contains per-seed
values and the summary contains maxima. A nonfinite accuracy measurement
fails the seed. Earlier runs without these fields cannot recover them from
the original paired check.

### Correctness gate

The original paired error remains in `measurements.csv` as `error` and
in `summary.csv` as `max_error` over passing seeds.
It cannot rank the two implementations by accuracy. Some checks compare
outputs directly. Others check both results against the original problem
and keep the larger error.

For matrices, [diff](src/harness.hpp) computes
`max(abs(actual − expected)) / max(1, max(abs(expected)))` over entries.
This is an absolute error when every expected entry has magnitude below one.
The checks below use that scaling unless marked absolute.

| Operation | What the harness checks before timing |
|---|---|
| Dot and GEMV | Absolute difference for dot, largest absolute component difference for GEMV. |
| GEMM and transpose product | Difference between the two output matrices. |
| Dense Cholesky | Difference between the lower triangular factors. |
| LDLᵀ and structured factorization | Reuse the factors to solve two right-hand sides and check both `A X` results against `B`. |
| Solves | Multiple RHS use solve residuals. Single RHS compare solution components by absolute difference. Dense Eigen and direct library cases also include the two-RHS residual. |
| Schur | Difference between the two `Rᵀ A⁻¹ R` results and the underlying solve residuals. |
| QR | Reconstruct each input as `Q R` and keep the larger error. |
| SVD and symmetric eigen | Largest absolute reconstruction error across both implementations, using `U Σ Vᴴ` or `V Λ Vᴴ`. |
| RHS scaling | Check `A X` against `B` for both batched and repeated column solves. |

For example, if the largest residual entry in `A X − B` is `2e-8` and
the largest absolute entry in `B` is 4, the scaled error is `5e-9`.
A nonfinite error or a value above `64 × N × epsilon` fails the seed.
A failed seed marks the dashboard cell **Failed** even if other seeds pass.
The raw CSV retains each timed case’s check result, including failures.

## Memory measurements

Select **Metric** in `report.html` to switch from speedup to a memory metric.
Each cell reads **Akreon / reference**. For example, `0 / 64` in **Max heap
requested (B)** means the probe saw no requested bytes for Akreon and 64
for the reference. A dash means unmeasured. Zero only describes calls the
probe could observe.

| View | What one cell measures |
|---|---|
| Max allocations | Successful allocation and resize requests |
| Max heap requested (B) | Sum of request sizes, including the full new size of each successful resize |
| Max stack touched (B) | Estimated deepest stack write, including worker startup, runtime and return storage |
| Operand or factor storage (B) | First-seed storage for one matrix, vector or factor in memory. Excludes workspace and executable size. |

Each maximum is the largest single-invocation reading across successful
sampled seeds. The columns can reach their maxima on different seeds.
Hover for the paired sample count. The CSV also includes allocation-free
percentages, explicit free counts and median stack usage. In `summary.csv` the raw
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

Open `report.html` in a browser with JavaScript enabled. The self-contained
heatmap opens on dense double-precision results with all applicable libraries
together. Change **Comparison** to see other comparisons. Each row identifies one
operation, reference, structure and precision. Columns are matrix orders N.

| Comparison | What changes between the paired kernels |
|---|---|
| Dense | Dense Akreon against Eigen, OpenBLAS or LAPACK |
| Structured | Banded, packed or block diagonal Akreon against matching BLAS/LAPACK storage |
| Structured vs dense | Native Akreon storage against dense Akreon on identical coefficients, including arrowhead |
| Sparse crossover (extended) | Dense Akreon against Eigen Sparse on irregular inputs |
| Structured vs sparse (extended) | Arrowhead, banded or block diagonal Akreon against general Eigen Sparse storage |
| RHS scaling (extended) | Batched Akreon solves against repeated Akreon column solves |

The default suite matches library comparisons by operation and matrix
structure. Algorithms can differ. In particular, structured LAPACK uses
Cholesky where Akreon uses LDLᵀ. There is no matched arrowhead reference.
Use `--extended` for comparisons that change storage strategy across libraries
or vary RHS width. Numerical checks still run when these timings are disabled.

- **Performance.** Red favors the reference, teal favors Akreon. Speedup
  uses a log₂ scale centered at 1×. Reciprocal ratios receive equal intensity,
  saturating at ¼× and 4×. Median and P95 are in ns.
- **Predictability.** Fixed P50 and P99
  describe the first seed's 101 batch averages. The seed distribution in the
  drill-down answers a different question about variation across inputs.
- **Memory.** Select observed allocation calls, requested bytes, stack or
  object footprint. Separate workspace size is unavailable.
- **Accuracy.** Select numerical error or orthogonality to compare the two
  implementations independently. A failure on any seed marks the entire cell failed.
  Untimed checks also fail the run and appear in the report and threads.log.

For latency and memory, cells show the two readings in order.
Teal favors the first side (Akreon, compact storage or batched solves).
Red favors the second side (the reference, dense storage or repeated columns).
Color uses the same log₂ scale as speedup, dividing the second reading by
the first. Equal values, including two zeros, are neutral. A single zero
gets full color in favor of that side. Missing pairs have no color.
Accuracy uses the same colors with one exception. If the two errors differ
by at most one machine epsilon (2⁻²³ for float or 2⁻⁵² for double), the
cell is neutral. This visual convention does not change the raw readings
or the correctness threshold.
Hover for counts and both timings. Select a cell for median
scaling and the empirical latency percentiles across successful seeds.
A dash indicates unsupported or unmeasured data. No speedup threshold is
used to hide slower results.

`report.md` separates external libraries, native storage benefits and optional
studies. Each row names both sides. Its median gives each passing case one
vote, using the median paired speedup across seeds for that case. `measurements.csv`
retains raw identifiers for replay. `summary.csv` adds family, library,
structure, study and RHS width. The run folder under `out/benchmarks/<UTC>/`
also contains build and machine settings in `metadata.json`.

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
  matrices. Dense arithmetic, QR, dense SPD factorizations and reused
  solves are timed on full inputs. Their checks still exercise arrowhead,
  bandwidth-two, four-wide block diagonal and irregular sparse patterns. The sparse mask retains the
  diagonal and approximately 10% of off-diagonal entries. At small sizes
  some patterns coincide. Masked dense inputs retain full storage.
- Starting at N=3, strictly diagonally dominant SPD systems exercise Cholesky,
  LDLᵀ and reuse of LDLᵀ factors for one RHS, two RHS and Rᵀ A⁻¹ R. Pivot
  policies may differ. LAPACK Cholesky includes the input-preserving copy.
- `--extended` adds the **RHS scaling** study at widths 1, 2, 4 and 8.
  Select a cell to see the width curve for that N. Batched LDLᵀ apply and
  repeated vector solves share a factor and RHS. Both strategies are checked
  even without the flag. Dense storage runs on full inputs and structured
  storage runs on packed, arrowhead, banded and block systems.
- At multiples of four, native packed, banded, block and arrowhead kernels
  compete against dense Akreon on the same coefficients. These comparisons
  cover GEMV, LDLᵀ, both solves and Schur formation. Input layout assembly
  is excluded. Linalg has no general-purpose sparse backend.
- Through N=16, each matrix pattern also exercises Householder QR, full SVD
  and symmetric eigenvectors on well-conditioned SPD matrices. QR times the
  factorization alone on full inputs. SVD and eigen timings retain every
  pattern because convergence can depend on the coefficients. Akreon SVD uses the Gram matrix and complex vector
  storage. Eigen uses Jacobi SVD and real storage. Symmetric eigen timings
  compare Akreon's general shifted QR with Eigen's self-adjoint solver. Results describe these
  implementations on this input family. They do not establish behavior for
  ill-conditioned, rectangular or nonsymmetric problems.

## Direct single-thread references

Run `python3 benchmarks/run.py --sizes 4 16 64 256 --trials 5`.
Filter report.html by comparison and reference.
Each pair uses identical SPD coefficients and RHS values. Timings exclude
layout conversion and symbolic setup. GEMV uses one vector. Factor measures
numerical factorization. Solve, apply and Schur reuse factors for one RHS,
two RHS and Rᵀ A⁻¹ R respectively.

- With `--extended`, `eigen_sparse` uses compressed column-major GEMV and SimplicialLDLT with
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
