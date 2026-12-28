"""Build and collect paired Linalg benchmark measurements on Linux or macOS."""

import argparse
import csv
import datetime
import json
import math
import os
import pathlib
import platform
import resource
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from cases import CLASSIFICATION, KEYS, classify, is_internal_comparison
from report import render, render_regression

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "out/benchmark-build"
TIMING_FIELDS = "seed scalar n operation comparison akreon_ns reference_ns error akreon_bytes reference_bytes ok layout threads".split()
PROBES = "batch reference_batch jitter_p95 jitter_p99 jitter_max reference_p95 reference_p99 reference_max".split()
ACCURACY = "numerical_error reference_numerical_error orthogonality reference_orthogonality".split()
TIMING_FIELDS += PROBES + ACCURACY
COUNTERS = "stack_bytes allocation_calls requested_bytes free_calls".split()
SIDES = ("", "reference_")
MEMORY = [side + field for side in SIDES for field in COUNTERS]
MEMORY_STATS = ["memory_samples"] + [
    side + field for side in SIDES
    for field in ("median_stack_bytes", "allocation_free_pct", *COUNTERS)
]
FIELDS = TIMING_FIELDS + MEMORY


def capture(*args):
    """Read a tool's version or machine description."""
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def cpu_description():
    """Allow an explicit model on hosts with restricted CPU queries."""
    if os.environ.get("BENCH_CPU"):
        return os.environ["BENCH_CPU"]
    try:
        if platform.system() == "Darwin":
            return capture("sysctl", "-n", "machdep.cpu.brand_string")
        return capture("lscpu")
    except (OSError, subprocess.CalledProcessError):
        return platform.machine() + " (model unavailable)"


def memory_stats(rows):
    """Summarize paired probes per invocation, keeping missing readings blank."""
    samples = [r for r in rows if r.get("allocation_calls")]
    stats = {"memory_samples": len(samples)}
    if not samples:
        return stats
    for side in SIDES:
        values = {
            field: [int(r[side + field]) for r in samples if r.get(side + field)]
            for field in COUNTERS
        }
        calls = values["allocation_calls"]
        stats[side + "median_stack_bytes"] = statistics.median(values["stack_bytes"])
        stats[side + "allocation_free_pct"] = 100 * calls.count(0) / len(calls)
        for field, readings in values.items():
            stats[side + field] = max(readings, default="")
    return stats


def allocation_regression(row):
    """Check both Akreon kernels in internal comparisons, ignoring external libraries."""
    sides = SIDES if is_internal_comparison(row["comparison"]) else ("",)
    return any(int(row.get(side + field) or 0) for side in sides
               for field in ("allocation_calls", "requested_bytes"))


def summarize(folder):
    """Aggregate per-input ratios, excluding and counting failed checks."""
    groups = defaultdict(list)
    with (folder / "measurements.csv").open() as source:
        for row in csv.DictReader(source):
            groups[tuple(row[k] for k in KEYS)].append(row)
    failures = 0
    allocation_failures = 0
    with (folder / "summary.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            KEYS
            + "median_ns p95_ns reference_median_ns speedup wins valid failed max_error akreon_bytes reference_bytes".split()
            + ["fixed_median", "reference_fixed_median"]
            + PROBES + MEMORY_STATS
            + "reference_p95_ns tail_pct reference_tail_pct".split() + CLASSIFICATION + ACCURACY
        )
        for key, rows in groups.items():
            good = [r for r in rows if r["ok"] == "1"]
            regression = next((r for r in good if allocation_regression(r)), None)
            if regression:
                if not allocation_failures:
                    print("Unexpected Akreon heap request", regression, file=sys.stderr)
                allocation_failures += 1
            failed = len(rows) - len(good)
            failures += failed
            a = [float(r["akreon_ns"]) for r in good]
            b = [float(r["reference_ns"]) for r in good]
            ratios = [y / x for x, y in zip(a, b)]
            stats = (
                [
                    statistics.median(a),
                    sorted(a)[math.ceil(0.95 * len(a)) - 1],
                    statistics.median(b),
                    statistics.median(ratios),
                ]
                if good
                else [""] * 4
            )
            memory = memory_stats(good)
            fixed = next((r for r in good if r.get("batch")), {})

            def spread(p99, time):
                if fixed.get(p99):
                    return 100 * (float(fixed[p99]) / float(fixed[time]) - 1)
                return ""

            writer.writerow(
                [
                    *key,
                    *stats,
                    sum(x > 1 for x in ratios),
                    len(a),
                    failed,
                    max((float(r["error"]) for r in good), default=""),
                    rows[0]["akreon_bytes"],
                    rows[0]["reference_bytes"],
                    fixed.get("akreon_ns", ""),
                    fixed.get("reference_ns", ""),
                    *(fixed.get(k, "") for k in PROBES),
                    *(memory.get(k, "") for k in MEMORY_STATS),
                    sorted(b)[math.ceil(0.95 * len(b)) - 1] if b else "",
                    spread("jitter_p99", "akreon_ns"),
                    spread("reference_p99", "reference_ns"),
                    *classify(rows[0]["operation"], rows[0]["comparison"], rows[0]["layout"]),
                    *(max((float(r[k]) for r in good if r.get(k)), default="") for k in ACCURACY),
                ]
            )
    return failures, len(groups), allocation_failures


def expected_benchmark_cases(sizes, blas, extended=False):
    """Yield benchmark cases that must produce exactly one measurement per seed."""
    for n in sizes:
        for scalar in ("float", "double"):
            for layout in ("dense", "arrow", "banded", "block", "sparse"):

                def group(op, backend="eigen"):
                    return scalar, str(n), op, backend, layout, "1"

                if layout == "dense":
                    for op in ("dot", "gemv", "gemm", "transpose_product"):
                        yield group(op)
                        if blas:
                            yield group(op, "blas")
                    if n <= 16:
                        yield group("qr")
                    if n >= 3:
                        for op in ("ldlt", "apply", "solve", "cholesky", "schur"):
                            yield group(op)
                        if blas:
                            yield group("cholesky", "lapack")
                if n <= 16:
                    for op in ("svd", "symmetric_eig"):
                        yield group(op)
                if extended:
                    for width in (1, 2, 4, 8):
                        if n >= 3 and layout == "dense":
                            yield group(f"apply_{width}", "dense_vs_columns")
                        if n % 4 == 0 and layout != "sparse":
                            yield group(f"apply_{width}", "structured_vs_columns")
                for op in ("gemv", "factor", "apply", "solve", "schur"):
                    if extended and (
                        (layout == "sparse" and n >= 3)
                        or (n % 4 == 0 and layout in ("banded", "block", "arrow"))
                    ):
                        yield group(op, "eigen_sparse")
                    if (
                        blas
                        and n % 4 == 0
                        and layout in ("dense", "banded", "block")
                    ):
                        yield group(
                            op,
                            {
                                "dense": "lapack_packed",
                                "banded": "lapack_band",
                                "block": "lapack_block",
                            }[layout],
                        )
                if n % 4 == 0 and layout != "sparse":
                    storage = "packed" if layout == "dense" else layout
                    for op in ("gemv", "factor", "apply", "solve", "schur"):
                        yield group(op, storage + "_vs_dense")


def validate(rows, groups, seeds):
    """Reject incomplete or duplicated measurements, even if timings look valid."""
    counts = defaultdict(Counter)
    for row in rows:
        if row.get("ok") == "1":
            spectral = row["operation"] in ("qr", "svd", "symmetric_eig")
            for field in ACCURACY if spectral else ACCURACY[:2]:
                if not row.get(field) or not 0 <= float(row[field]) < math.inf:
                    raise ValueError(f"Missing or invalid {field} for {row['operation']}")
        counts[tuple(row[k] for k in KEYS)][int(row["seed"])] += 1
    expected = Counter(seeds)
    if set(groups) != counts.keys() or any(v != expected for v in counts.values()):
        raise ValueError("Missing, unexpected or duplicate benchmark inputs")


def join_memory(timings, profiles, seeds):
    """Attach each memory probe to its matching sampled timing only."""
    keys = ["seed", *KEYS]
    memory = {}
    for row in csv.DictReader(profiles, fieldnames=keys + MEMORY):
        key = tuple(row[k] for k in keys)
        if key in memory or None in row or any(row[k] is None for k in MEMORY):
            raise ValueError(f"Duplicate or malformed memory probe {key}")
        memory[key] = {k: row[k] for k in MEMORY}
    for row in csv.DictReader(timings, fieldnames=TIMING_FIELDS):
        if int(row["seed"]) in seeds:
            key = tuple(row[k] for k in keys)
            probe = memory.pop(key, None)
            if probe is None or (
                row["ok"] == "1" and not all(v.isdigit() for v in probe.values())
            ):
                raise ValueError(f"Missing or invalid memory probe {key}")
            if row["ok"] == "1":
                row.update(probe)
        yield row
    if memory:
        raise ValueError("Unexpected memory probes")


def compare(folder, baseline):
    """Pair successful single-thread observations, including historical runs."""

    def read(path):
        samples = {}
        with (path / "measurements.csv").open() as source:
            for row in csv.DictReader(source):
                if row["threads"] != "1" or row["ok"] != "1":
                    continue
                key = tuple(row[k] for k in KEYS + ["seed"])
                if key in samples:
                    raise ValueError(f"Duplicate observation {key}")
                latency = float(row["akreon_ns"])
                if not math.isfinite(latency) or latency <= 0:
                    raise ValueError(f"Invalid latency in {path}/measurements.csv for seed {row['seed']}: {latency}")
                samples[key] = latency
        return samples

    # A failed replay must not leave results from a previous baseline.
    comparison_path = folder / "comparison.csv"
    (folder / "regression.html").unlink(missing_ok=True)
    comparison_path.unlink(missing_ok=True)
    before, after = read(baseline), read(folder)
    groups = defaultdict(list)
    for key in before.keys() & after.keys():
        groups[key[:-1]].append((before[key], after[key]))
    if not groups:
        raise ValueError("No matching successful single-thread measurements")
    with comparison_path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(KEYS + ["matched", "before_ns", "after_ns", "change_pct"])
        for key, pairs in sorted(groups.items()):
            change_pct = statistics.median(100 * (new / old - 1) for old, new in pairs)
            medians = map(statistics.median, zip(*pairs))
            writer.writerow([*key, len(pairs), *medians, change_pct])

    render_regression(folder, baseline)


def parse_args(argv=None):
    """Resolve timing and memory trial counts before building any kernels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true",
                        help="Also time Eigen Sparse comparisons and RHS scaling")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--memory-trials", type=int,
                        help="Profile the first N timing seeds (default all timing seeds)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[])
    parser.add_argument("--no-blas", action="store_true")
    parser.add_argument("--lto", action="store_true", help="Enable link-time optimization")
    parser.add_argument("--native", action="store_true", help="Target the build host CPU")
    parser.add_argument(
        "--baseline", type=pathlib.Path,
        help="Generate regression.html and comparison.csv against a saved Akreon run",
    )
    parser.add_argument(
        "--compare", type=pathlib.Path, metavar="SAVED_RUN",
        help="Compare a saved run with --baseline without rebuilding",
    )
    args = parser.parse_args(argv)
    if args.compare:
        if not args.baseline:
            parser.error("--compare requires --baseline")
        return args
    if args.trials is None:
        args.trials = 5 if args.smoke else 100
    if not (
        0 <= args.seed
        and 0 < args.trials < 2**32
        and args.seed + args.trials <= 2**32
        and len(set(args.sizes)) == len(args.sizes)
    ):
        parser.error("Use unique sizes and a valid unsigned 32-bit seed range")
    if args.memory_trials is None:
        args.memory_trials = args.trials
    if not 1 <= args.memory_trials <= args.trials:
        parser.error("--memory-trials must be between 1 and the timing trial count")
    return args


def main():
    """Run a complete sweep or replay selected dimensions and seeds."""
    args = parse_args()
    if args.compare:
        compare(args.compare, args.baseline)
        return
    trials = args.trials
    memory_seeds = range(args.seed, args.seed + args.memory_trials)
    flags = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_UNIT_TESTS=OFF",
        "-DBUILD_FUNCTIONAL_TESTS=OFF",
        "-DAKREON_LINALG_BUILD_BENCHMARKS=ON",
        "-DBENCH_SMOKE=" + ("ON" if args.smoke else "OFF"),
        "-DBENCH_SIZES=" + ";".join(map(str, args.sizes)),
        "-DBENCH_LTO=" + ("ON" if args.lto else "OFF"),
        "-DBENCH_NATIVE=" + ("ON" if args.native else "OFF"),
        "-DBENCH_BLAS=" + ("OFF" if args.no_blas else "ON"),
    ]
    config = subprocess.run(["cmake", "-S", ROOT, "-B", BUILD, *flags])
    if config.returncode:
        raise SystemExit(config.returncode)
    sizes = [int(n) for n in (BUILD / "benchmarks/sizes.txt").read_text().split(";")]
    subprocess.run(["cmake", "--build", BUILD, "-j2"], check=True)
    subprocess.run([BUILD / "benchmarks/bench_accuracy_test"], check=True)
    probe_control = json.loads(capture(BUILD / "benchmarks/bench_profile_test"))
    print(probe_control)
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    if platform.system() != "Darwin" and 0 <= soft < 256 * 1024**2:
        resource.setrlimit(
            resource.RLIMIT_STACK,
            (min(256 * 1024**2, hard) if hard > 0 else 256 * 1024**2, hard),
        )
    folder = (
        ROOT
        / "out/benchmarks"
        / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    folder.mkdir(parents=True)
    versions = {}
    if not args.no_blas:
        if platform.system() == "Darwin":
            versions["macOS"] = platform.mac_ver()[0]
        elif pathlib.Path("/usr/bin/dpkg-query").exists():
            versions["packages"] = capture(
                "dpkg-query", "-W", "libopenblas*", "liblapacke*"
            )
    meta = dict(
        extended=args.extended,
        versions=versions,
        threads=[1],
        probe_control=probe_control,
        memory_seeds=list(memory_seeds),
        command=sys.orig_argv,
        python=platform.python_version(),
        cmake=capture("cmake", "--version").splitlines()[0],
        allocator="dyld" if platform.system() == "Darwin" else "GNU ld --wrap",
        commit=capture("git", "rev-parse", "HEAD"),
        dirty=bool(capture("git", "status", "--porcelain")),
        system=platform.platform(),
        arch=platform.machine(),
        sizes=sizes,
        seed=args.seed,
        trials=trials,
        flags=flags,
        cpu=cpu_description(),
        build=(BUILD / "benchmarks/build-info.txt").read_text(),
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(folder, flush=True)
    bad_exit = False
    checks = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with (folder / "measurements.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for n in sizes:
            outputs = []
            for program, count in (("bench", trials), ("memory", args.memory_trials)):
                result = subprocess.run(
                    [BUILD / f"benchmarks/{program}_{n}", str(args.seed), str(count), "1",
                     *(["--extended"] if args.extended else [])],
                    capture_output=True, text=True, env=env,
                )
                message = f"{program} N={n} {result.stderr.strip()}"
                checks.extend(line for line in result.stderr.splitlines()
                              if line.startswith("Check failed:") and program == "bench")
                print(message, flush=True)
                with (folder / "threads.log").open("a") as log:
                    print(message, file=log)
                bad_exit |= result.returncode != 0
                if result.returncode not in (0, 1):
                    result.check_returncode()
                outputs.append(result.stdout.splitlines())
            writer.writerows(join_memory(*outputs, memory_seeds))
            out.flush()
    with (folder / "measurements.csv").open() as source:
        validate(
            csv.DictReader(source),
            expected_benchmark_cases(sizes, not args.no_blas, args.extended),
            range(args.seed, args.seed + trials),
        )
    failures, groups, allocation_failures = summarize(folder)
    render(folder, meta, failures, groups, allocation_failures, checks)
    if args.baseline:
        compare(folder, args.baseline)
    if bad_exit or failures or allocation_failures or not groups:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
