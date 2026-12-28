"""Regression checks for paired statistics and failure accounting."""

from contextlib import redirect_stderr
import csv
import io
from pathlib import Path
import tempfile
import unittest

from run import (
    FIELDS, allocation_regression, compare, expected_benchmark_cases,
    join_memory, parse_args, summarize, validate,
)
from report import cell, render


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
    def test_grid_boundaries(self):
        for ratio, tone in [(0.5, "loss"), (0.95, "close"), (1.05, "close"), (2, "gain")]:
            row = dict(failed="0", speedup=str(ratio), median_ns="10",
                       reference_median_ns="10", wins="1", valid="2")
            self.assertIn(f'class="{tone}"', cell(row, False))
        self.assertIn("Check", cell(dict(failed="1"), False))
        self.assertIn("Not measured", cell(None, False))
        row = dict(change_pct="-20", before_ns="10", after_ns="8", matched="2")
        self.assertIn('class="gain"', cell(row, True))
        for new in (95, 105):
            row.update(before_ns="100", after_ns=str(new), change_pct=100 * (new / 100 - 1))
            self.assertIn('class="close"', cell(row, True))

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
            self.assertIn(("double", "32", "schur", "eigen", pattern, "1"), groups)
            self.assertNotIn(("float", "32", "qr", "eigen", pattern, "1"), groups)
            for width in (1, 2, 4, 8):
                key = ("float", "4", f"apply_{width}")
                self.assertIn((*key, "dense_vs_columns", pattern, "1"), groups)
                self.assertEqual(
                    (*key, "structured_vs_columns", pattern, "1") in groups,
                    pattern != "sparse",
                )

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
            self.assertIn('href="#case-0"', page)
            self.assertIn('id="case-0"', page)
            comparison = (path / "regression.html").read_text()
            self.assertIn('aria-label="Threads"', page)
            self.assertIn("<th>T</th>", page)
            self.assertIn("● 4 thread(s)", page)
            self.assertNotIn('aria-label="Threads"', comparison)
            self.assertIn("Benchmark configuration", comparison)
            self.assertIn("Both timings are Akreon", comparison)
            self.assertIn('aria-label="Reference"', page)
            self.assertNotIn('aria-label="Reference"', comparison)
            self.assertIn("+25.0%", comparison)
            self.assertIn('class="loss"', comparison)
            self.assertIn("N=4, 1T, 1.5", page)
            self.assertIn("N=4, 4T, 2", page)
            self.assertIn(
                "qr | eigen | banded | double | 4 | —", (path / "report.md").read_text()
            )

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

    def test_direct_references(self):
        groups = set(expected_benchmark_cases([3, 8], True))
        for op in ("gemv", "factor", "solve", "apply", "schur"):
            for layout, backend in (
                ("arrow", "eigen_sparse"),
                ("banded", "lapack_band"),
                ("block", "lapack_block"),
                ("dense", "lapack_packed"),
            ):
                key = ("double", "8", op, backend, layout)
                self.assertIn((*key, "1"), groups)
                self.assertNotIn((*key, "4"), groups)
        self.assertIn(("float", "3", "solve", "eigen_sparse", "sparse", "1"), groups)
        self.assertFalse(
            any(g[3].startswith("lapack") for g in expected_benchmark_cases([8], False))
        )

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
            self.assertNotIn('aria-label="Threads"', page)
            self.assertNotIn("<th>T</th>", page)
            self.assertNotIn("● 1 thread(s)", page)
            self.assertIn("Winning dimensions", (path / "report.md").read_text())
            self.assertIn("No heap measurements", page)
            self.assertNotIn('data-allocation_calls="0 / 0"', page)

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
            self.assertNotIn("6 / 18", markdown)
            self.assertIn("solve | eigen_sparse | arrow | double | 8 | 8 |", markdown)
            self.assertIn(
                "6 / 20 | 9 / 24 | 800 / 960 | 0 / 0 | 128 / 320",
                (path / "report.md").read_text(),
            )
            page = (path / "report.html").read_text()
            self.assertIn("Both sides measured zero", page)
            self.assertIn('data-requested_bytes="0 / 0"', page)
            self.assertIn('data-free_calls="— / —"', page)
            self.assertIn('data-stack_bytes="800 / 960"', page)
