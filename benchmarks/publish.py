"""Assemble the public benchmark directory inside a fresh Doxygen build."""

import datetime
from html import escape
import json
from pathlib import Path
import shutil
import sys


REPOSITORY = "https://github.com/Akreon-LLC/akreon-linalg"
FILES = {
    "report.html": "Interactive report",
    "measurements.csv": "Raw CSV",
    "summary.csv": "Summary CSV",
    "metadata.json": "Environment JSON",
}


def dashboard(source, destination, arch, commit):
    """Publish only the expected files from one full run on the requested CPU."""
    candidates = list(source.glob("*/metadata.json"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one benchmark run in {source}")
    metadata = candidates[0]
    meta = json.loads(metadata.read_text())
    if (
        meta["commit"] != commit
        or meta["arch"] != arch
        or "-DBENCH_SMOKE=OFF" not in meta["flags"]
    ):
        raise ValueError(f"Unexpected benchmark metadata in {metadata}")
    date = datetime.datetime.strptime(metadata.parent.name, "%Y%m%dT%H%M%S%fZ")
    cpu = next(
        (line.partition(":")[2].strip() for line in meta["cpu"].splitlines()
         if line.startswith("Model name:")),
        meta["arch"],
    )
    destination.mkdir()
    links = []
    for name, label in FILES.items():
        shutil.copyfile(metadata.parent / name, destination / name)
        links.append(f'<a href="{destination.name}/{name}">{label}</a>')
    return f"""<section>
<h2>Linux {destination.name}</h2>
<p>{date:%Y-%m-%d %H:%M} UTC · {escape(cpu)} · {meta["trials"]} seeds</p>
<pre>{escape(meta["build"])}</pre>
<nav>{" · ".join(links)}</nav>
</section>"""


def publish(results, output, commit):
    output.mkdir(parents=True, exist_ok=True)
    revision = commit or "main"
    page = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C++26 Linear Algebra Benchmarks: akreon-linalg vs. Eigen &amp; OpenBLAS | Akreon</title>
<meta name="description" content="Compare akreon-linalg with Eigen, OpenBLAS and LAPACK on Linux x64 and ARM64. Explore C++26 benchmarks for latency, memory use and numerical accuracy.">
<style>
body{{font:16px/1.55 system-ui;color:#172f45;background:#f1f5f8;max-width:900px;margin:4% auto;padding:0 4%}}
section{{background:white;padding:1.4rem;margin:1rem 0;border-radius:10px}}
h2{{margin:0}}a{{color:#006b67}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
</style>
<a href="../">← Akreon Linalg</a>
<h1>Performance benchmarks</h1>
<p>Explore single-thread latency and memory use against Eigen and OpenBLAS.
Weekly runs use GitHub-hosted machines. Check the processor and build settings before comparing results.</p>
<a href="{REPOSITORY}/blob/{revision}/benchmarks/README.md#how-timing-works">Methodology and limitations</a>"""]
    if commit:
        page.append(f' · <a href="{REPOSITORY}/commit/{commit}">Commit {commit[:12]}</a>')
        page.append(dashboard(results / "linalg-1t-ubuntu-24.04", output / "x64", "x86_64", commit))
        page.append(dashboard(results / "linalg-1t-ubuntu-24.04-arm", output / "ARM64", "aarch64", commit))
    else:
        page.append("<p>Reports will appear after the first successful full run on main.</p>")
    (output / "index.html").write_text("\n".join(page) + "\n</html>\n")


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
