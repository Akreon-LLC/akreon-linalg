"""Generate offline, dependency-free comparison charts and CI summaries."""

from collections import defaultdict
import csv
import html
import math


def is_internal_comparison(comparison):
    """Both sides of an Akreon vs Akreon comparison must be allocation-free."""
    return "_vs_" in comparison


PLOT_LEFT, PLOT_RIGHT = 72, 540
PLOT_TOP, PLOT_BOTTOM = 37, 160
PLOT_HEIGHT = PLOT_BOTTOM - PLOT_TOP


def svg_header(title):
    title = html.escape(title)
    return [
        '<svg viewBox="0 0 550 215" xmlns="http://www.w3.org/2000/svg" role="img">',
        f'<title>{title}</title><text x="12" y="18" font-weight="bold">{title}</text>',
    ]


def chart(rows, modes, field, title):
    """Plot matched dimensions with log scaling and a labeled parity line."""
    sizes = sorted({int(r["n"]) for r in rows})
    points = {}
    for r in rows:
        if not r[field] or int(r["failed"]):
            continue
        value = float(r[field])
        if field in ("jitter_p99", "reference_p99"):
            value /= float(
                r["fixed_median" if field == "jitter_p99" else "reference_fixed_median"]
            )
        if value > 0:
            points[int(r["n"]), int(r["threads"])] = value
    if not points:
        return ""
    logs = [0, *(math.log2(v) for v in points.values())]
    low, high = math.floor(min(logs)), math.ceil(max(logs))
    high = max(high, low + 1)

    def y(v):
        return PLOT_BOTTOM - PLOT_HEIGHT * (math.log2(v) - low) / (high - low)

    def x(n):
        return PLOT_LEFT + (PLOT_RIGHT - PLOT_LEFT) * (sizes.index(n) + 0.5) / len(sizes)

    svg = svg_header(title)
    ticks = {low, high}
    if low < 0 < high:
        ticks.add(0)
    for power in ticks:
        v = 2**power
        svg.append(
            f'<path d="M{PLOT_LEFT} {y(v)} H{PLOT_RIGHT}" stroke="#a6b6c6" stroke-dasharray="4 3"/><text x="65" y="{y(v)+4}" text-anchor="end">{v:.2g}</text>'
        )
    for n in sizes:
        svg.append(f'<text x="{x(n)}" y="179" text-anchor="middle">{n}</text>')
    for i, mode in enumerate(modes):
        color = ["#006b67", "#bd5000", "#6145b8", "#a22669"][i % 4]
        series = [(n, points[n, mode]) for n in sizes if (n, mode) in points]
        if not series:
            continue
        coords = " ".join(f"{x(n):.1f},{y(v):.1f}" for n, v in series)
        svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>'
        )
        for n, v in series:
            svg.append(
                f'<circle fill="{color}" r="3.5" cx="{x(n)}" cy="{y(v)}"><title>N={n}, {mode}T, {v:.4g}</title></circle>'
            )
        if modes != [1]:
            svg.append(
                f'<text x="{80+i*96}" y="204" fill="{color}">● {mode} thread(s)</text>'
            )
    return "".join(svg) + "</svg>"


def paired_chart(rows, left, right, title):
    """Show both single-thread series on a shared linear scale including zero."""
    pairs = [
        (r["n"], float(r[left]), float(r[right]))
        for r in rows
        if r["threads"] == "1" and not int(r["failed"]) and r[left] and r[right]
    ]
    if not pairs:
        return ""
    peak = max(max(a, b) for _, a, b in pairs)
    svg = svg_header(title)
    svg.append(
        f'<text x="68" y="40" text-anchor="end">{peak:.3g}</text>'
        f'<path d="M{PLOT_LEFT} {PLOT_TOP}H{PLOT_RIGHT}M{PLOT_LEFT} {PLOT_BOTTOM}H{PLOT_RIGHT}" stroke="#ccd7df"/>'
    )
    step = (PLOT_RIGHT - PLOT_LEFT) / len(pairs)
    for i, (n, a, b) in enumerate(pairs):
        center = PLOT_LEFT + step * (i + 0.5)
        svg.append(f'<text x="{center}" y="178" text-anchor="middle">{n}</text>')
        for j, (value, label, color) in enumerate(
            ((a, "Akreon", "#006b67"), (b, "Reference", "#6145b8"))
        ):
            height = PLOT_HEIGHT * value / (peak or 1)
            x = center + (j - 1) * step * 0.34
            svg.append(
                f'<rect x="{x}" y="{PLOT_BOTTOM-height}" width="{step*.33}" height="{height}" fill="{color}"><title>N={n} {label} {value:g}</title></rect>'
            )
    svg.append(
        '<text x="78" y="202" fill="#006b67">■ Akreon</text><text x="190" y="202" fill="#6145b8">■ Reference</text>'
    )
    if not peak:
        svg.append('<text x="210" y="95">Both sides measured zero</text>')
    return "".join(svg) + "</svg>"


HEADER = """<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1"><meta charset="utf-8">
<style>
body{font:15px system-ui;background:#f1f5f8;color:#172f45;margin:3% auto;max-width:1280px;padding:0 2%}
details{background:white;padding:13px;margin:6px 0;border-radius:6px;overflow:auto}
summary{cursor:pointer;font-weight:600}svg{width:49%;font-size:12px}table{width:100%;border-collapse:collapse;font:13px monospace}
td,th{padding:7px;text-align:right;border-bottom:1px solid #dce5eb}input{padding:10px;width:80%;margin:8px}
@media(max-width:760px){svg{width:100%}}
</style>"""


def case_key(row):
    return tuple(row[k] for k in ("operation", "comparison", "layout", "scalar"))


MEMORY_VIEWS = {
    "allocation_free_pct": "Allocation-free probes (%)",
    "allocation_calls": "Max allocation calls",
    "median_stack_bytes": "Median stack touched (B)",
    "requested_bytes": "Max heap requested (B)",
    "free_calls": "Max free calls",
    "stack_bytes": "Max stack touched (B)",
    "storage": "Object storage (B)",
}


def cell(row, baseline):
    """Shade the displayed values so rounding cannot contradict the legend. The neutral band is descriptive."""
    if row is None:
        return '<td title="Not measured">—</td>'
    if baseline:
        change = round(float(row["change_pct"]), 1)
        tone = "gain" if change < -5 else "loss" if change > 5 else "close"
        label = f"{change:+.1f}%" if change else "0%"
        tip = (f'Median before {row["before_ns"]} ns → median after {row["after_ns"]} ns'
               f' · {row["matched"]} matched seeds')
    else:
        if int(row["failed"]) or not row["speedup"]:
            return '<td class="failed">Check</td>'
        ratio = float(format(float(row["speedup"]), ".3g"))
        tone = "gain" if ratio > 1.05 else "loss" if ratio < 0.95 else "close"
        label = f"{ratio:.3g}×"
        tip = (f'Akreon {row["median_ns"]} ns · reference {row["reference_median_ns"]} ns'
               f' · Akreon won {row["wins"]}/{row["valid"]} seeds')
    attrs = ""
    if not baseline:
        for metric in MEMORY_VIEWS:
            left = "akreon_bytes" if metric == "storage" else metric
            right = "reference_bytes" if metric == "storage" else "reference_" + metric
            values = [row.get(k) or "—" for k in (left, right)]
            if metric == "allocation_free_pct":
                values = [f"{float(v):.4g}" if v != "—" else v for v in values]
            pair = " / ".join(values)
            attrs += f' data-{metric}="{html.escape(pair)}"'
    return f'<td class="{tone}" title="{html.escape(tip)}"{attrs}>{label}</td>'


def overview(rows, baseline=False):
    """One row per case and thread count, with common dimension columns."""
    grid = defaultdict(dict)
    sizes = sorted({int(r["n"]) for r in rows})
    for r in rows:
        grid[case_key(r), int(r["threads"])][int(r["n"])] = r
    fields = ["Operation", "Reference", "Layout", "Precision"]
    show_threads = any(mode != 1 for _, mode in grid)
    if show_threads:
        fields.append("Threads")
    if baseline:
        fields[1] = "Benchmark configuration"
    page = ["""<style>
.grid{overflow:auto;max-height:68vh;background:white;border-radius:8px}
.grid th{position:sticky;top:0;background:#173349;color:white}
.grid td,.grid th{white-space:nowrap;padding:9px 6px}
.grid :is(td,th):nth-child(-n+4){text-align:left}
.grid td:first-child{position:sticky;left:0;background:white}
.grid th:first-child{left:0;z-index:1}
.grid tr:hover td{box-shadow:inset 0 -2px #294965}
.gain{background:#c9efe3;color:#005740}.loss{background:#ffe0ce;color:#8b3400}
.close{background:#edf1f5;color:#43566a}.failed{background:#822648;color:white}
.filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:16px 0}
.filters :is(select,button){padding:8px;background:white;border:1px solid #9bacbb;border-radius:5px}
a{color:#005977}strong{padding:3px 6px;border-radius:4px}
#metric{padding:8px;border:1px solid #9bacbb;border-radius:5px;background:white;font-weight:600}
.memory{background:#eef4fa;color:#173349}
</style>"""]
    if not baseline:
        page.append('<label>View <select id="metric"><option value="">Speedup</option>')
        for metric, label in MEMORY_VIEWS.items():
            page.append(f'<option value="{metric}">{label}</option>')
        page.append('</select></label> <span id="units"></span>')
    page.append('<div class="filters">')
    for index, field in enumerate(fields):
        values = {(*key, str(mode))[index] for key, mode in grid}
        page.append(f'<select aria-label="{field}"><option value="">{field} · All</option>')
        page.extend(f"<option>{html.escape(v)}</option>" for v in sorted(values))
        page.append("</select>")
    page.append(f"""<button>Reset</button><output>{len(grid)} rows</output></div>
<p id="legend"><strong class="gain">Faster</strong> <strong class="close">Within ±5%</strong>
<strong class="loss">Slower</strong> · The shading is a guide, not a significance test.
Hover for median times in ns. A dash means no measurement.</p>
<div class="grid"><table><thead><tr>""")
    page.extend(f"<th>{label}</th>" for label in fields + [f"N={n}" for n in sizes])
    page.append("</tr></thead><tbody>")
    ids = {key: i for i, key in enumerate(sorted({key for key, _ in grid}))}
    for (key, mode), by_size in sorted(grid.items()):
        labels = list(map(html.escape, key))
        if show_threads:
            labels.append(str(mode))
        if not baseline:
            labels[0] = f'<a href="#case-{ids[key]}">{labels[0]}</a>'
        page.append("<tr>" + "".join(f"<td>{v}</td>" for v in labels))
        page.extend(cell(by_size.get(n), baseline) for n in sizes)
        page.append("</tr>")
    page.append("""</tbody></table></div>
<script>
const metric = document.getElementById('metric');
if (metric) {
  const cells = [...document.querySelectorAll('td[data-stack_bytes]')];
  const original = cells.map(c => [c.textContent, c.className, c.title]);
  metric.onchange = () => {
    const key = metric.value;
    document.getElementById('legend').hidden = !!key;
    const hint = key === 'allocation_free_pct' ? '100% means no observed requests' : '0 means none observed';
    document.getElementById('units').textContent = key ?
      'Akreon / reference · ' + hint + ' · — means unmeasured' : '';
    cells.forEach((cell, i) => {
      const [speed, tone, tip] = original[i];
      cell.textContent = key ? cell.dataset[key] : speed;
      cell.className = key ? 'memory' : tone;
      cell.title = key ? metric.selectedOptions[0].text + ' · Akreon / reference' : tip;
    });
  };
}
const filters = [...document.querySelectorAll('.filters select')];
function filterRows() {
  let count = 0;
  for (const row of document.querySelectorAll('.grid tbody tr')) {
    row.hidden = filters.some((f,i) => f.value && f.value !== row.cells[i].textContent);
    if (!row.hidden) count++;
  }
  document.querySelector('.filters output').textContent = count ? count+' rows' : 'No matches';
}
filters.forEach(f => f.onchange = filterRows);
document.querySelector('.filters button').onclick = () => {
  filters.forEach(f => f.selectedIndex = 0);
  if (metric) { metric.selectedIndex = 0; metric.onchange(); }
  filterRows();
};
document.querySelectorAll('.grid a').forEach(a => a.onclick = () => {
  const target = document.getElementById(a.hash.slice(1));
  const search = document.querySelector('input');
  if (search.value) {
    search.value = '';
    search.dispatchEvent(new Event('input'));
  }
  target.open = true;
});
</script>""")
    return "\n".join(page)


def render_regression(folder, baseline):
    with (folder / "comparison.csv").open() as source:
        rows = list(csv.DictReader(source))
    (folder / "regression.html").write_text(
        HEADER + "<title>Akreon regression report</title><h1>Akreon latency between runs</h1>"
        + f"<p>Baseline <b>{html.escape(baseline.resolve().name)}</b> → "
        f"Current <b>{html.escape(folder.resolve().name)}</b> · Single thread</p>"
        + "<p>Negative means faster. −20% means the same operation took 20% less time. "
        "Each cell shows the median of percentage changes for seeds that passed in both runs. "
        "Both timings are Akreon. The benchmark configuration identifies the test setup. "
        "Selecting eigen still compares Akreon with Akreon.</p>"
        + overview(rows, baseline=True)
    )


def memory_summary(rows, meta, allocation_failures):
    baseline = meta.get("probe_control", {}).get("stack_baseline")
    stack_note = (f"Empty worker stack baseline {baseline:,} B. Stack readings are raw."
                  if baseline is not None else "Stack includes worker overhead.")
    measured = [
        r for r in rows
        if r["allocation_calls"] and r["reference_allocation_calls"]
    ]

    external = sum(
        int(r["reference_allocation_calls"]) > 0 for r in measured
        if not is_internal_comparison(r["comparison"])
    )
    probes = sum(int(r["memory_samples"]) for r in measured)
    memory_note = (
        f'{probes:,} paired probes across {len(measured):,} cases · '
        f'Cases with heap requests — Akreon {allocation_failures:,}, external references {external:,}. '
        if measured else "No heap measurements. "
    ) + stack_note
    scope = ("Linux linker hooks can miss allocations inside shared libraries."
             if meta.get("allocator") == "GNU ld --wrap" else
             "Only calls reaching the intercepted allocator functions are visible.")
    return memory_note + " " + scope


def case_plots(rows, modes):
    page = [chart(rows, modes, "speedup", "Median paired speedup ×")]
    for left, right, title in (
        ("median_ns", "reference_median_ns", "Median latency ns"),
        ("jitter_p99", "reference_p99", "Fixed P99 ns"),
        ("stack_bytes", "reference_stack_bytes", "Max stack touched B"),
        ("requested_bytes", "reference_requested_bytes", "Max heap requested B"),
        ("akreon_bytes", "reference_bytes", "Storage B"),
        ("allocation_calls", "reference_allocation_calls", "Max allocation calls"),
    ):
        if modes != [1]:
            title += " · 1T"
        page.append(paired_chart(rows, left, right, title))
    for field, title in (
        ("jitter_p99", "Akreon P99 / median ×"),
        ("reference_p99", "Reference P99 / median ×"),
    ):
        page.append(chart(rows, modes, field, title))
    return "".join(page)


def fmt(r, k):
    if not r[k]:
        return "—"
    return r[k] if r[k].isdigit() else f"{float(r[k]):.4g}"


def pair(r, a, b):
    return fmt(r, a) + " / " + fmt(r, b)


def case_table(rows, show_threads):
    headers = [
        "N",
        "Median A/R",
        "Speedup",
        "Wins/valid",
        "Failed",
        "Max error",
        "Fixed P50 A/R",
        "Fixed P95 A/R",
        "Fixed P99 A/R",
        "Fixed max A/R",
        "Storage B A/R",
        "Memory seeds",
        "Allocation-free % A/R",
        "Median stack B A/R",
        "Max stack B A/R",
        "Max allocations A/R",
        "Max requested B A/R",
        "Max frees A/R",
    ]
    if show_threads:
        headers.insert(1, "T")
    page = ["<table><tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for r in rows:
        values = [
            r["n"],
            pair(r, "median_ns", "reference_median_ns"),
            fmt(r, "speedup"),
            r["wins"] + "/" + r["valid"],
            r["failed"],
            fmt(r, "max_error"),
            pair(r, "fixed_median", "reference_fixed_median"),
            pair(r, "jitter_p95", "reference_p95"),
            pair(r, "jitter_p99", "reference_p99"),
            pair(r, "jitter_max", "reference_max"),
            pair(r, "akreon_bytes", "reference_bytes"),
            r["memory_samples"],
            pair(r, "allocation_free_pct", "reference_allocation_free_pct"),
            pair(r, "median_stack_bytes", "reference_median_stack_bytes"),
            pair(r, "stack_bytes", "reference_stack_bytes"),
            pair(r, "allocation_calls", "reference_allocation_calls"),
            pair(r, "requested_bytes", "reference_requested_bytes"),
            pair(r, "free_calls", "reference_free_calls"),
        ]
        if show_threads:
            values.insert(1, r["threads"])
        page.append("<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>")
    return "".join(page) + "</table>"


def markdown_summary(cases, modes, intro, memory_note):
    md = [
        "# Linalg benchmarks",
        intro,
        "",
        memory_note,
        "",
    ]
    direct_rows = []
    wins = []
    for key, rows in cases.items():
        dimensions = []
        for mode in modes:
            winning = [
                r["n"] for r in rows
                if int(r["threads"]) == mode and not int(r["failed"])
                and float(r["speedup"] or 0) > 1
            ]
            dimensions.append(", ".join(winning) or "—")
        wins.append("| " + " | ".join((*key, *dimensions)) + " |")
        if not key[1].startswith(("eigen_sparse", "lapack_")):
            continue
        for r in rows:
            if r["threads"] != "1" or int(r["failed"]):
                continue
            values = (
                *key,
                r["n"],
                pair(r, "median_ns", "reference_median_ns"),
                pair(r, "jitter_p99", "reference_p99"),
                pair(r, "stack_bytes", "reference_stack_bytes"),
                pair(r, "requested_bytes", "reference_requested_bytes"),
                pair(r, "akreon_bytes", "reference_bytes"),
            )
            direct_rows.append("| " + " | ".join(values) + " |")
    if direct_rows:
        direct_md = [
            "",
            "## Direct single-thread comparisons",
            "",
            "Akreon / reference. Median across seeds, P99 of first-seed batch means. Stack includes pthread overhead. Stack and heap show observed maxima across sampled seeds. Heap B sums requests within one invocation. Storage is one matrix or factor including logical sparse arrays. Irregular sparse uses dense Akreon. LAPACK uses Cholesky vs LDLᵀ.",
            "",
            "| Operation | Reference | Layout | Scalar | N | Median ns | P99 ns | Max stack B | Max heap B | Storage B |",
            "|---" * 10 + "|",
        ]
        md.extend(direct_md + direct_rows)
    columns = ["Winning dimensions"] if modes == [1] else [f"{t}T" for t in modes]
    md.extend([
        "",
        "Median paired speedup above 1 favors Akreon. Winning dimensions exclude failures."
        + ("" if modes == [1] else " T denotes threads."),
        "",
        "| Operation | Reference | Input | Scalar | " + " | ".join(columns) + " |",
        "|---" * (4 + len(columns)) + "|",
        *wins,
    ])
    return "\n".join(md) + "\n"


def render(folder, meta, failures, groups, allocation_failures):
    """Group all suites by scalar, storage pattern and comparator."""
    cases = defaultdict(list)
    with (folder / "summary.csv").open() as source:
        rows = sorted(csv.DictReader(source), key=lambda r: (case_key(r), int(r["n"]), int(r["threads"])))
    for r in rows:
        cases[case_key(r)].append(r)
    modes = meta["threads"]
    intro = (
        f'{meta["arch"]} · {groups} comparisons × {meta["trials"]} seeds · '
        f'{failures} numerical failures'
    )
    if modes == [1]:
        intro += " · Single thread"
    memory_note = memory_summary(rows, meta, allocation_failures)
    page = [
        HEADER + '<title>Akreon benchmarks</title><h1>Akreon vs reference implementations</h1>',
        html.escape(intro),
        "<p><b>Speedup = reference time ÷ Akreon time.</b> "
        "2× means Akreon took half the time. 0.5× means it took twice as long. "
        "Each cell shows the median paired ratio. Check indicates failed or missing results. "
        "Select an operation in the grid to open its plots.</p>",
        f'<p><b>Memory</b> · {html.escape(memory_note)}</p>',
        overview(rows),
        '<h2>Measurement notes and detailed plots</h2>',
        """<p>QR times packed factors. SVD compares Gram-based and Jacobi methods. Symmetric eigen compares shifted QR with Eigen self-adjoint iteration.
    QR, SVD and symmetric eigen cases cover N ≤ 16. Dense kernels use masked inputs, direct 1T comparisons use eigen_sparse or lapack_*.
    Irregular sparse uses dense Akreon. Only lapack_* factor rows compare Cholesky with LDLᵀ. Plain lapack rows compare Cholesky on both sides.
    Line plots use a log scale and equally spaced tested dimensions. Hover for exact values.</p>
    <p>Times in ns per operation. Jitter uses 101 batches of the first seed. Memory maxima are per invocation across sampled seeds. Allocation-free means zero observed requests.
    Heap totals count successful requests on the probe thread. A resize counts the full requested size. Free calls exclude implicit releases during resize. Totals do not represent peak live memory. Storage covers one operand or factor, including logical sparse arrays, excluding workspace. Memory probes run at 1T. A / R denotes Akreon / reference.</p>
    <input placeholder="Filter by operation, backend, pattern or precision" oninput="for(const d of document.querySelectorAll('details')) d.hidden=!d.querySelector('summary').textContent.toLowerCase().includes(this.value.toLowerCase())">""",
    ]
    for index, (key, case_rows) in enumerate(cases.items()):
        page.append(f'<details id="case-{index}"><summary>{html.escape(" · ".join(key))}</summary>')
        page.append(case_plots(case_rows, modes))
        page.append(case_table(case_rows, show_threads=modes != [1]))
        page.append("</details>")
    (folder / "report.html").write_text("\n".join(page))
    (folder / "report.md").write_text(markdown_summary(cases, modes, intro, memory_note))
    print(intro)
