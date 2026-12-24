# Structured matrix verification

CTest runs `structured_test` without timings. Its latest output is in
`Testing/Temporary/LastTest.log` under the build directory. To keep a
timestamped report with timings, run from the repository root

```sh
cmake --preset host-functional-only -B out/build/structured-release -DCMAKE_BUILD_TYPE=Release
cmake --build out/build/structured-release --target structured_report
```

Each successful run writes a separate local file under
`out/build/structured-release/reports/`. The report records compiler, build
configuration, seed, trial count, tolerances, maximum residuals and object
sizes. Pairs list dense first and structured second. Timings use the first
fixture and report the median of 31 batches of 64 calls. They depend on the
machine and build flags and do not determine pass or fail.

[Structured tests](https://github.com/Akreon-LLC/akreon-linalg/blob/main/tests/functional/structured_test.cpp) cover nine layouts
for both float and double. Trials alternate positive definite and indefinite
inputs. Scaling the whole matrix by ¼, 1 or 4 changes magnitude. Scaling
the first row and column by 1/16 in half of each 12-trial cycle changes
conditioning while preserving inertia.

- Entry comparisons allow `tol × (1 + |reference|)`, with `tol` of 1e−4
  for float and 1e−9 for double. Determinants are compared by ratio to one.
- Each row of every solve and multi-column apply must satisfy
  `|Ax − b| ≤ 8 N ε (|A| |x| + |b|)` componentwise. The scale includes
  the magnitudes of the individual products so cancellation does not force
  an artificially small bound. A zero scale requires zero error.
  The test accumulates in double and uses the input scalar’s machine epsilon.
