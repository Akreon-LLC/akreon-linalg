"""Regression checks for paired statistics and failure accounting."""

from contextlib import redirect_stderr
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from run import (
    FIELDS, allocation_regression, compare, expected_benchmark_cases,
    join_memory, parse_args, summarize, validate,
)
from cases import classify
from report import comparison_tables, memory_summary, render


def dashboard_data(page):
    return json.JSONDecoder().raw_decode(page.split("const rows = ", 1)[1])[0]


class TrialCountTest(unittest.TestCase):
    def test_memory_defaults_to_every_timing_seed(self):
        for argv, count in [([], 100), (["--smoke"], 5), (["--trials", "20"], 20)]:
            with self.subTest(argv=argv):
                args = parse_args(argv)
                self.assertEqual((args.trials, args.memory_trials), (count, count))

    def test_memory_override_preserves_timing_count(self):
        args = parse_args(["--trials", "20", "--memory-trials", "2"])
        self.assertEqual((args.trials, args.memory_trials), (20, 2))

    def test_memory_count_must_fit_timing_range(self):
        for count in ("0", "6"):
            with self.subTest(count=count), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--smoke", "--memory-trials", count])


class ReportTest(unittest.TestCase):
    def test_comparison_families_and_storage(self):
        for backend, layout, family, library, storage in (
            ("blas", "dense", "Dense", "OpenBLAS", "dense"),
            ("lapack_packed", "dense", "Structured", "OpenBLAS", "packed"),
            ("packed_vs_dense", "dense", "Structured vs dense", "Akreon", "packed"),
            ("eigen_sparse", "sparse", "Sparse crossover", "Eigen Sparse", "sparse"),
        ):
            self.assertEqual(classify("gemv", backend, layout)[:3], (family, library, storage))
        self.assertEqual(classify("factor", "lapack_band", "banded")[1:4],
                         ("LAPACK", "banded", "ldlt"))

    def test_paired_median_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "measurements.csv").open("w") as out:
                writer = csv.writer(out)
                writer.writerow(FIELDS)
                for i, (a, b) in enumerate([(1, 4), (10, 5), (20, 40), (0, 0)]):
                    writer.writerow(
                        [
                            i,
                            "float",
                            4,
                            "dot",
                            "eigen",
                            a,
                            b,
                            0,
                            16,
                            16,
                            int(a > 0),
                            "dense",
                            1,
                        ]
                    )
            self.assertEqual(summarize(path), (1, 1, 0))
            with (path / "summary.csv").open() as source:
                result = next(csv.DictReader(source))
            self.assertEqual(float(result["speedup"]), 2)
            self.assertEqual(result["wins"], "2")
            self.assertEqual(float(result["p95_ns"]), 20)

    def test_coverage(self):
        group = ("double", "2", "dot", "eigen", "dense", "1")
        row = dict(zip(FIELDS, ("42", *group[:4])))
        row.update(layout="dense", threads="1")
        validate([row], [group], [42])
        for rows in ([], [row, row], [dict(row, seed="43")]):
            with self.assertRaises(ValueError):
                validate(rows, [group], [42])

    def test_single_thread_layouts_and_widths(self):
        groups = set(expected_benchmark_cases([4, 32], True))
        self.assertEqual({g[-1] for g in groups}, {"1"})
        for pattern in ("dense", "arrow", "banded", "block", "sparse"):
            self.assertIn(("float", "4", "svd", "eigen", pattern, "1"), groups)
            for op in ("schur", "gemm", "ldlt", "apply", "solve"):
                self.assertEqual(("double", "32", op, "eigen", pattern, "1") in groups,
                                 pattern == "dense")
        self.assertFalse(any(g[3].endswith("_vs_columns") for g in groups))

    def test_extended_rhs_is_one_study(self):
        groups = set(expected_benchmark_cases([4], True, extended=True))
        for width in (1, 2, 4, 8):
            op = f"apply_{width}"
            self.assertIn(("float", "4", op, "dense_vs_columns", "dense", "1"), groups)
            self.assertEqual(classify(op, "structured_vs_columns", "dense"),
                             ("RHS scaling", "Akreon", "packed", "rhs_scaling", str(width)))

    def test_fixed_input_tail_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "measurements.csv").open("w") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                writer.writeheader()
                for threads in (1, 4):
                    writer.writerow(
                        dict(
                            seed=42,
                            scalar="double",
                            n=4,
                            operation="qr",
                            comparison="eigen",
                            layout="banded",
                            threads=threads,
                            akreon_ns=10,
                            reference_ns=12 if threads == 1 else 6,
                            ok=1,
                            error=0,
                            batch=16,
                            reference_batch=16,
                            jitter_p99=15,
                            reference_p99=24 if threads == 1 else 12,
                        )
                    )
            self.assertEqual(summarize(path), (0, 2, 0))
            render(path, dict(arch="test", trials=1, threads=[1, 4]), 0, 2, 0)
            self.assertFalse((path / "regression.html").exists())
            baseline = path / "before"
            baseline.mkdir()
            with (path / "measurements.csv").open() as source:
                sample = next(csv.DictReader(source))
            with (baseline / "measurements.csv").open("w") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerow(dict(sample, akreon_ns=8))
                writer.writerow(dict(sample, seed=43, akreon_ns=100))
                writer.writerow(dict(sample, layout="dense", akreon_ns=200))
            compare(path, baseline)
            with (path / "comparison.csv").open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["matched"], "1")
            self.assertEqual(rows[0]["change_pct"], "25.0")
            page = (path / "report.html").read_text()
            self.assertIn("akreon-linalg vs. Eigen | Akreon</title>", page)
            self.assertIn('<meta name="description" content="Compare akreon-linalg with Eigen in', page)
            one, four = dashboard_data(page)
            self.assertEqual(float(one["tail_pct"]), 50)
            self.assertEqual(float(four["reference_tail_pct"]), 100)
            self.assertEqual(float(one["reference_p95_ns"]), 12)
            self.assertEqual(one["samples"], [[10, 12]])
            self.assertEqual(four["samples"], [[10, 6]])
            comparison = (path / "regression.html").read_text()
            self.assertIn("Benchmark Revision Comparison | Akreon</title>", comparison)
            self.assertIn("Both timings are Akreon", comparison)
            self.assertEqual(dashboard_data(comparison)[0]["change_pct"], "25.0")

    def test_revision_change_is_median_of_paired_percentages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, times in (("before", [1, 10, 20]), ("after", [4, 5, 40])):
                folder = root / name
                folder.mkdir()
                with (folder / "measurements.csv").open("w") as out:
                    writer = csv.DictWriter(out, fieldnames=FIELDS)
                    writer.writeheader()
                    for seed, ns in enumerate(times):
                        writer.writerow(dict(
                            seed=seed, scalar="double", n=4, operation="qr",
                            comparison="eigen", layout="dense", threads=1,
                            ok=1, akreon_ns=ns,
                        ))
            compare(root / "after", root / "before")
            with (root / "after/comparison.csv").open() as source:
                row, = csv.DictReader(source)
            # Paired changes are +300%, −50%, +100%. The medians alone suggest −50%.
            self.assertEqual(float(row["change_pct"]), 100)
            self.assertEqual(float(row["before_ns"]), 10)
            self.assertEqual(float(row["after_ns"]), 5)

    def test_replay_rejects_invalid_successful_latency(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for ns in (0, -1, "nan", "inf"):
                with self.subTest(ns=ns):
                    with (path / "measurements.csv").open("w") as out:
                        writer = csv.DictWriter(out, fieldnames=FIELDS)
                        writer.writeheader()
                        writer.writerow(dict(seed=43, threads=1, ok=1, akreon_ns=ns))
                    with self.assertRaisesRegex(ValueError, "measurements.csv for seed 43"):
                        compare(path, path)

    def test_failed_replay_removes_previous_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, seed in (("after", 42), ("before", 42), ("other", 43)):
                folder = root / name
                folder.mkdir()
                with (folder / "measurements.csv").open("w") as out:
                    writer = csv.DictWriter(out, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerow(
                        dict(
                            seed=seed,
                            scalar="double",
                            n=4,
                            operation="qr",
                            comparison="eigen",
                            layout="dense",
                            threads=1,
                            ok=1,
                            akreon_ns=10,
                        )
                    )
            after = root / "after"
            compare(after, root / "before")
            self.assertTrue((after / "comparison.csv").exists())
            with self.assertRaisesRegex(ValueError, "No matching"):
                compare(after, root / "other")
            self.assertFalse((after / "comparison.csv").exists())
            self.assertFalse((after / "regression.html").exists())

    def test_masked_spectral_inputs_still_use_dense_storage(self):
        cases = [dict(family="Dense", library="Eigen", structure=layout,
                      speedup=ratio, failed=failed)
                 for layout, ratio, failed in (("arrow", "2", "0"), ("sparse", "0.5", "0"),
                                                ("dense", "", "1"))]
        table = list(comparison_tables(cases))
        self.assertIn("| Akreon dense vs Eigen | 1.25× | 1 | 0 | 1 | 1 |", table)

    def test_independent_error_maxima_exclude_failed_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "measurements.csv").open("w") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                writer.writeheader()
                for seed, (a, b) in enumerate([(1e-8, 3e-8), (2e-8, 0), (1, 1)]):
                    writer.writerow(dict(seed=seed, n=4, scalar="float", layout="dense",
                                        operation="qr", comparison="eigen", threads=1,
                                        akreon_ns=1, reference_ns=1, ok=int(seed < 2),
                                        error=0, numerical_error=a, reference_numerical_error=b,
                                        orthogonality=b, reference_orthogonality=a))
            self.assertEqual(summarize(path), (1, 1, 0))
            with (path / "summary.csv").open() as source:
                row, = csv.DictReader(source)
            self.assertEqual(float(row["numerical_error"]), 2e-8)
            self.assertEqual(float(row["reference_numerical_error"]), 3e-8)
            self.assertEqual(float(row["orthogonality"]), 3e-8)
            self.assertEqual(float(row["reference_orthogonality"]), 2e-8)
            self.assertEqual(float(row["max_error"]), 0)

    def test_accuracy_required_for_passing_cases(self):
        group = ("double", "4", "qr", "eigen", "dense", "1")
        row = dict(seed=42, scalar="double", n="4", operation="qr", comparison="eigen",
                   layout="dense", threads="1", ok="1", numerical_error="0",
                   reference_numerical_error="0", orthogonality="0", reference_orthogonality="0")
        validate([row], [group], [42])
        for invalid in ("", "nan", "inf", "-1"):
            with self.assertRaises(ValueError):
                validate([dict(row, reference_orthogonality=invalid)], [group], [42])

    def test_direct_references(self):
        groups = set(expected_benchmark_cases([3, 8], True))
        for op in ("gemv", "factor", "solve", "apply", "schur"):
            for layout, backend in (
                ("banded", "lapack_band"),
                ("block", "lapack_block"),
                ("dense", "lapack_packed"),
            ):
                key = ("double", "8", op, backend, layout)
                self.assertIn((*key, "1"), groups)
                self.assertNotIn((*key, "4"), groups)
        self.assertFalse(any(g[3] == "eigen_sparse" for g in groups))
        for layout in ("arrow", "banded", "block", "dense"):
            storage = "packed" if layout == "dense" else layout
            self.assertIn(("double", "8", "factor", storage + "_vs_dense", layout, "1"), groups)
        self.assertFalse(
            any(g[3].startswith("lapack") for g in expected_benchmark_cases([8], False))
        )

    def test_sparse_timings_require_extended_even_without_blas(self):
        for extended in (False, True):
            cases = expected_benchmark_cases([3, 8], False, extended)
            sparse = {(g[1], g[4]) for g in cases if g[3] == "eigen_sparse"}
            self.assertEqual(sparse, {("3", "sparse"), ("8", "sparse"), ("8", "arrow"),
                                      ("8", "banded"), ("8", "block")} if extended else set())

    def test_memory_matches_case_and_first_seed(self):
        timings = [
            f"{seed},float,8,{op},eigen,1,2,0,64,64,1,dense,1" + "," * 8
            for seed in (42, 43) for op in ("dot", "gemv")
        ]
        profiles = [
            "42,float,8,gemv,eigen,dense,1,900,1,32,1,960,0,0,0",
            "42,float,8,dot,eigen,dense,1,800,0,0,0,960,2,64,2",
        ]
        rows = list(join_memory(timings, profiles, [42]))
        self.assertEqual(rows[0]["reference_requested_bytes"], "64")
        self.assertEqual(rows[0]["allocation_calls"], "0")
        self.assertEqual(rows[1]["allocation_calls"], "1")
        self.assertNotIn("allocation_calls", rows[2])
        for invalid in (profiles[:1], profiles * 2, [profiles[0], profiles[1][:-1]],
                        [*profiles, profiles[0].replace("42,", "43,")]):
            with self.assertRaises(ValueError):
                list(join_memory(timings, invalid, [42]))

    def test_memory_summary_uses_only_sampled_seeds(self):
        timings = [
            f"{seed},float,8,dot,eigen,1,2,0,64,64,1,dense,1" + "," * 8
            for seed in (42, 43, 44)
        ]
        profiles = [
            "43,float,8,dot,eigen,dense,1,900,1,32,1,800,0,0,0",
            "42,float,8,dot,eigen,dense,1,800,0,0,0,960,2,64,2",
        ]
        rows = list(join_memory(timings, profiles, [42, 43]))
        self.assertFalse(allocation_regression(rows[0]))
        self.assertTrue(allocation_regression(rows[1]))
        self.assertFalse(allocation_regression(rows[2]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "measurements.csv").open("w") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            with redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(summarize(path), (0, 1, 1))
            self.assertIn("'seed': '43'", errors.getvalue())
            with (path / "summary.csv").open() as source:
                row, = csv.DictReader(source)
            self.assertEqual(row["memory_samples"], "2")
            self.assertEqual(float(row["median_stack_bytes"]), 850)
            self.assertEqual(row["stack_bytes"], "900")
            self.assertEqual(float(row["allocation_free_pct"]), 50)
            self.assertEqual(row["requested_bytes"], "32")
            self.assertEqual(row["reference_requested_bytes"], "64")

    def test_heap_summary_distinguishes_zero_from_missing(self):
        meta = {"probe_control": {"stack_baseline": 1744}}
        row = dict(comparison="eigen", memory_samples="5", allocation_calls="0",
                   reference_allocation_calls="0")
        note = memory_summary([row], meta, 0)
        self.assertIn("No heap requests observed.", note)
        self.assertIn("1,744 B", note)
        self.assertEqual(memory_summary([], meta, 0), "No heap measurements.")

    def test_only_internal_reference_allocations_fail_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "measurements.csv").open("w") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                writer.writeheader()
                for backend in ("dense_vs_columns", "eigen_sparse"):
                    writer.writerow(dict(
                        seed=42, n=8, scalar="float", layout="dense", threads=1,
                        operation="apply", comparison=backend, ok=1, error=0,
                        akreon_ns=1, reference_ns=2, stack_bytes=32,
                        reference_stack_bytes=32, allocation_calls=0,
                        reference_allocation_calls=1, reference_requested_bytes=0,
                    ))
            with redirect_stderr(io.StringIO()) as errors:
                results = summarize(path)
            self.assertIn("dense_vs_columns", errors.getvalue())
            self.assertEqual(results, (0, 2, 1))
            render(path, dict(arch="test", threads=[1], trials=1), *results)
            for name in ("report.html", "report.md"):
                report = (path / name).read_text()
                self.assertIn("Akreon 1, external references 1", report)

    def test_failed_first_seed_has_no_memory_reading(self):
        timing = "42,float,8,dot,eigen,0,0,inf,64,64,0,dense,1" + "," * 8
        profile = "42,float,8,dot,eigen,dense,1" + "," * 8
        row, = join_memory([timing], [profile], [42])
        self.assertNotIn("allocation_calls", row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "measurements.csv").open("w") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerow(row)
            render(path, dict(arch="test", threads=[1], trials=1), *summarize(path))
            page = (path / "report.html").read_text()
            self.assertIn("Single thread", page)
            result, = dashboard_data(page)
            self.assertEqual(result["failed"], "1")
            self.assertEqual(result["tail_pct"], "")
            self.assertEqual(result["samples"], [])
            self.assertIn("No heap measurements", page)

    def test_direct_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "measurements.csv").open("w") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerow(
                    dict(
                        seed=42,
                        scalar="double",
                        n=8,
                        operation="solve",
                        comparison="eigen_sparse",
                        layout="arrow",
                        threads=1,
                        akreon_ns=6,
                        reference_ns=20,
                        ok=1,
                        error=0,
                        batch=1,
                        jitter_p99=9,
                        reference_p99=24,
                        stack_bytes=800,
                        reference_stack_bytes=960,
                        requested_bytes=0,
                        reference_requested_bytes=0,
                        allocation_calls=0,
                        reference_allocation_calls=0,
                        akreon_bytes=128,
                        reference_bytes=320,
                    )
                )
                writer.writerow(dict(seed=42, scalar="double", n=8, operation="solve",
                                     comparison="eigen_sparse", layout="arrow", threads=4,
                                     akreon_ns=6, reference_ns=18, ok=1, error=0, batch=1))
            render(path, dict(arch="test", threads=[1, 4], trials=1), *summarize(path))
            markdown = (path / "report.md").read_text()
            self.assertIn("| Akreon arrowhead vs Eigen Sparse | 3.17× | 2 | 0 | 0 | 0 |", markdown)
            one, four = dashboard_data((path / "report.html").read_text())
            self.assertEqual(one["requested_bytes"], "0")
            self.assertEqual(one["reference_stack_bytes"], "960")
            self.assertEqual(one["free_calls"], "")
            self.assertEqual(four["requested_bytes"], "")
