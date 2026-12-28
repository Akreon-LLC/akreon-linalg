"""Package the offline dashboard and a small CI digest from collected data."""

import csv
import html
import json
import re
from collections import defaultdict
from statistics import median
from pathlib import Path

from cases import CLASSIFICATION, KEYS, classify, is_internal_comparison


def memory_summary(rows, meta, allocation_failures):
    """Summarize observed requests separately from the stack baseline."""
    measured = [
        r for r in rows
        if r["allocation_calls"] and r["reference_allocation_calls"]
    ]

    external = sum(
        int(r["reference_allocation_calls"]) > 0 for r in measured
        if not is_internal_comparison(r["comparison"])
    )
    probes = sum(int(r["memory_samples"]) for r in measured)
    if not measured:
        return "No heap measurements."
    requests = (f"Cases with observed heap requests · Akreon {allocation_failures:,}, "
                f"external references {external:,}."
                if allocation_failures or external else "No heap requests observed.")
    scope = ("Linux hooks can miss requests inside shared libraries."
             if meta.get("allocator") == "GNU ld --wrap" else
             "Only intercepted calls count.")
    baseline = meta.get("probe_control", {}).get("stack_baseline")
    stack = (f"Stack includes worker overhead. Empty worker baseline · {baseline:,} B."
             if baseline is not None else "Stack includes worker overhead.")
    probe_label = "probe" if probes == 1 else "probes"
    case_label = "case" if len(measured) == 1 else "cases"
    return (f"{probes:,} paired {probe_label} across {len(measured):,} {case_label}. "
            f"{requests} {scope} {stack}")


def dashboard(path, rows, intro, note, regression=False):
    """Embed only measurements, never executable markup from the run."""
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("dashboard.html").read_text()
    if regression:
        title = "akreon-linalg Benchmark Revision Comparison | Akreon"
        description = "Compare C++26 linear algebra latency across two akreon-linalg runs using matched input seeds."
    else:
        targets = "Eigen & OpenBLAS" if any(r["library"] == "OpenBLAS" for r in rows) else "Eigen"
        title = f"C++26 Linear Algebra Benchmarks: akreon-linalg vs. {targets} | Akreon"
        description = (f"Compare akreon-linalg with {targets} in an interactive heatmap. "
                       "Explore latency, memory use and numerical accuracy by matrix size and precision.")
    values = dict(rows=payload, regression=json.dumps(regression),
                  title=html.escape(title), description=html.escape(description),
                  scope="Revision" if regression else "Memory",
                  intro=html.escape(intro), note=html.escape(note))
    path.write_text(re.sub(r"{{(\w+)}}", lambda match: values[match[1]], template))


def render_regression(folder, baseline):
    """Keep historical comparisons separate from library speedups."""
    with (folder / "comparison.csv").open() as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row.update(zip(CLASSIFICATION, classify(row["operation"], row["comparison"], row["layout"])))
    dashboard(folder / "regression.html", rows,
              f"{baseline.resolve().name} → {folder.resolve().name} · Single thread",
              "Both timings are Akreon. Reference identifies the benchmark configuration. "
              "Negative means faster. Each cell is the median percentage change over matched seeds.",
              regression=True)


def render(folder, meta, failures, groups, allocation_failures, checks=()):
    """Link successful seed pairs to summaries for distribution drill-downs."""
    samples = defaultdict(list)

    def key(row):
        return tuple(row[k] for k in KEYS)

    with (folder / "measurements.csv").open() as source:
        for row in csv.DictReader(source):
            if row["ok"] == "1":
                samples[key(row)].append([float(row["akreon_ns"]), float(row["reference_ns"])])
    with (folder / "summary.csv").open() as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row["samples"] = samples[key(row)]
    intro = (f'{meta["arch"]} · {groups} comparisons × {meta["trials"]} seeds · '
             f'{failures + len(checks)} numerical failures')
    if meta["threads"] == [1]:
        intro += " · Single thread"
    note = memory_summary(rows, meta, allocation_failures)
    if checks:
        intro += "\n" + "\n".join(checks)
    dashboard(folder / "report.html", rows, intro, note)
    digest = ["# Linalg benchmarks", intro, "",
              "Each case covers one operation, size, precision and input configuration. "
              "Speedup is the median of passing case ratios, weighted equally. "
              "Above 1× favors the left side. A failed seed excludes the case from speedup.", ""]
    digest.extend(comparison_tables(rows))
    digest.extend(["", note])
    (folder / "report.md").write_text("\n".join(digest) + "\n")
    print(intro)

def comparison_tables(rows):
    """Separate library comparisons from storage benefits and optional studies."""
    sections = defaultdict(lambda: defaultdict(list))
    for row in rows:
        family = row["family"]
        structure = {"arrow": "arrowhead", "block": "block diagonal"}.get(
            row["structure"], row["structure"])
        if family in ("Dense", "Structured"):
            section = "Performance against external libraries"
            if family == "Dense":
                structure = "dense"
            reference = row["library"]
            if reference == "LAPACK" and family == "Structured":
                reference += " Cholesky"
            label = f"Akreon {structure} vs {reference}"
        elif family == "Structured vs dense":
            section = "Benefit of native Akreon storage"
            label = f"Akreon {structure} vs Akreon dense"
        else:
            section = "Optional studies"
            if family == "RHS scaling":
                label = f"Akreon {structure} batch vs columns ({row['rhs']} RHS)"
            else:
                storage = "dense" if family == "Sparse crossover" else structure
                label = f"Akreon {storage} vs Eigen Sparse"
        sections[section][label].append(row)

    for section in ("Performance against external libraries", "Benefit of native Akreon storage",
                    "Optional studies"):
        if section not in sections:
            continue
        yield f"## {section}"
        yield ""
        subject = {"Performance against external libraries": "Akreon",
                   "Benefit of native Akreon storage": "Compact"}.get(section, "Left")
        yield f"| Comparison | Median speedup | {subject} faster | Equal | {subject} slower | Failed |"
        yield "|---|---:|---:|---:|---:|---:|"
        for label, cases in sorted(sections[section].items()):
            ratios = [float(r["speedup"]) for r in cases if not int(r["failed"])]
            speed = f"{median(ratios):.3g}×" if ratios else "—"
            faster = sum(v > 1 for v in ratios)
            slower = sum(v < 1 for v in ratios)
            yield (f"| {label} | {speed} | {faster} | {ratios.count(1)} | "
                   f"{slower} | {len(cases) - len(ratios)} |")
        yield ""
