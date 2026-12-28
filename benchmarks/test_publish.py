"""Check publication independently of GitHub and the benchmark binaries."""

import json
from pathlib import Path
import tempfile
import unittest

from publish import publish


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.results = Path(temp.name) / "results"
        self.output = Path(temp.name) / "public"
        self.commit = "a" * 40

    def artifact(self, suffix, arch, **overrides):
        folder = self.results / ("linalg-1t-ubuntu-24.04" + suffix) / "20261228T012813636449Z"
        folder.mkdir(parents=True)
        metadata = dict(commit=self.commit, arch=arch, flags=["-DBENCH_SMOKE=OFF"],
                        cpu="Model name: CPU <test>", build="GCC 14", trials=100)
        metadata.update(overrides)
        (folder / "metadata.json").write_text(json.dumps(metadata))
        for name in ("report.html", "summary.csv", "measurements.csv", "regression.html"):
            (folder / name).write_text(arch)
        return folder

    def test_pending_before_first_run(self):
        publish(self.results, self.output, "")
        self.assertIn("first successful full run", (self.output / "index.html").read_text())

    def test_links_and_public_files(self):
        self.artifact("", "x86_64")
        self.artifact("-arm", "aarch64")
        publish(self.results, self.output, self.commit)
        page = (self.output / "index.html").read_text()
        self.assertIn("<title>C++26 Linear Algebra Benchmarks: akreon-linalg vs. Eigen &amp; OpenBLAS | Akreon</title>", page)
        self.assertIn('<meta name="description" content="Compare akreon-linalg with Eigen, OpenBLAS and LAPACK', page)
        for label, arch in (("x64", "x86_64"), ("ARM64", "aarch64")):
            folder = self.output / label
            self.assertEqual((folder / "report.html").read_text(), arch)
            self.assertFalse((folder / "regression.html").exists())
            for name in ("report.html", "summary.csv", "measurements.csv", "metadata.json"):
                self.assertTrue((folder / name).is_file())
                self.assertIn(f'href="{label}/{name}"', page)
        for text in (self.commit, "CPU &lt;test&gt;", "GCC 14", "2026-12-28 01:28 UTC"):
            self.assertIn(text, page)

    def test_missing_arm_report_stops_publication(self):
        self.artifact("", "x86_64")
        folder = self.artifact("-arm", "aarch64")
        (folder / "report.html").unlink()
        with self.assertRaises(FileNotFoundError):
            publish(self.results, self.output, self.commit)
        self.assertFalse((self.output / "index.html").exists())

    def test_rejects_mismatched_revision(self):
        self.artifact("", "x86_64", commit="b" * 40)
        with self.assertRaisesRegex(ValueError, "Unexpected benchmark metadata"):
            publish(self.results, self.output, self.commit)

    def test_rejects_smoke_run(self):
        self.artifact("", "x86_64", flags=["-DBENCH_SMOKE=ON"])
        with self.assertRaisesRegex(ValueError, "Unexpected benchmark metadata"):
            publish(self.results, self.output, self.commit)
