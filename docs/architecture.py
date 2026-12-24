# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0
"""Render direct project includes at group and header level with Clang and Graphviz."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HEADERS = Path("include/akreon/linalg")
# Specific headers override their directory's default responsibility.
GROUPS = {
    "scalar": "Scalars",
    "constants.hpp": "Scalars",
    "vector": "Containers",
    "matrix": "Containers",
    "space": "Spaces and operators",
    "operator/operator_traits.hpp": "Spaces and operators",
    "operator/inner_product.hpp": "Spaces and operators",
    "linalg_ops.hpp": "Arithmetic and norms",
    "norms": "Arithmetic and norms",
    "numerical_config.hpp": "Numerical settings",
    "linalg_util.hpp": "Utilities",
    "vector/householder.hpp": "Householder",
    "operator": "Matrix algorithms",
    "operator/hessenberg.hpp": "Hessenberg",
    "spectral/qr.hpp": "QR",
    "spectral/eig_decomp.hpp": "Eigendecomposition",
    "spectral/svd.hpp": "SVD and matrix exponential",
    "spectral/matrix_exp.hpp": "SVD and matrix exponential",
    "operator/symmetric_matrix.hpp": "Symmetric matrix",
    "space/symmetric_matrix_space.hpp": "Symmetric space",
    "affine": "Affine maps",
}


# Show all direct edges between the selected headers, including shared helpers.
FOCUS = {
    "factorizations": (
        "operator/matrix_inverse.hpp",
        "operator/ldl.hpp",
        "operator/cholesky.hpp",
        "operator/symmetric_operator.hpp",
        "operator/operator_traits.hpp",
        "spectral/qr.hpp",
        "matrix/*_matrix.hpp",
        "matrix/matrix_concepts.hpp",
    ),
    "spectral": (
        "spectral/*.hpp",
        "operator/hessenberg.hpp",
        "operator/symmetric_matrix.hpp",
        "vector/householder.hpp",
        "numerical_config.hpp",
        "linalg_util.hpp",
    ),
    "spaces": (
        "space/*.hpp",
        "operator/operator_traits.hpp",
        "operator/symmetric_matrix.hpp",
        "matrix/matrix_traits.hpp",
    ),
}


def group(header):
    """Omit the umbrella and shared assertion infrastructure."""
    if str(header) in {"linalg.hpp", "assert.hpp"}:
        return None
    for key in (str(header), header.parts[0]):
        if key in GROUPS:
            return GROUPS[key]
    raise ValueError(f"Assign {header} to an architecture group")


def dependencies():
    """Trace each header independently so include guards cannot hide edges."""
    headers = {
        path: path.relative_to(ROOT / HEADERS).as_posix()
        for path in (ROOT / HEADERS).rglob("*.hpp")
    }
    edges = set()
    for path, source in headers.items():
        trace = subprocess.run(
            [
                "clang++",
                "-std=c++2c",
                "-Iinclude",
                "-E",
                "-H",
                "-fshow-skipped-includes",
                "-o",
                "/dev/null",
                str(path),
            ],
            cwd=ROOT,
            stderr=subprocess.PIPE,
            text=True,
        )
        if trace.returncode:
            raise SystemExit(trace.stderr)
        # Clang prefixes direct includes with one dot, nested includes with more.
        for line in trace.stderr.splitlines():
            if line.startswith(". "):
                target = headers.get((ROOT / line[2:]).resolve())
                if target:
                    edges.add((source, target))
    return set(headers.values()), edges


def node_style(node):
    """Highlight the worked examples and distinguish header directories."""
    if node in {"Symmetric space", "Symmetric matrix"} or node.startswith("operator/"):
        return ' [fillcolor="#ffedcb", color="#ae6818"]'
    reductions = {"Eigendecomposition", "QR", "Hessenberg", "Householder"}
    if node in reductions or node.startswith("spectral/"):
        return ' [fillcolor="#e5ebff", color="#5369ab"]'
    if node.endswith(".hpp") and not node.startswith("matrix/"):
        return ' [fillcolor="#edf1f6", color="#8796a5"]'
    return ""


def render(output, nodes, edges, *, compact=False):
    """Render a stable selection of nodes and every edge between them."""
    graph = [
        "digraph Architecture {",
        'graph [bgcolor="white", pad=0.25, nodesep=0.4, ranksep=0.48]',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", '
        'fillcolor="#e6f4f2", color="#268079", fontcolor="#123943", margin="0.18,0.10"]',
        'edge [color="#536c83", arrowsize=0.7]',
    ]
    for node in sorted(nodes):
        label = f' [label="{Path(node).name}"]' if compact else ""
        graph.append(f'"{node}"{node_style(node)}{label}')
    for source, target in sorted(edges):
        if source in nodes and target in nodes:
            style = ""
            if source in {"operator/ldl.hpp", "operator/cholesky.hpp"}:
                style = ' [color="#ae511b", penwidth=1.8]'
            graph.append(f'"{source}" -> "{target}"{style}')
    graph.append("}")
    svg = subprocess.check_output(["dot", "-Tsvg"], input="\n".join(graph).encode())
    output.write_bytes(svg)


def main():
    """Derive the overview, full graph and focused views from one Clang pass."""
    docs = ROOT / "docs"
    images = docs / "images"
    headers, edges = dependencies()
    groups = {name: group(Path(name)) for name in headers}
    grouped = {(groups[a], groups[b]) for a, b in edges if groups[a] != groups[b]}
    views = {}
    for name, patterns in FOCUS.items():
        selected = set()
        for pattern in patterns:
            matches = {h for h in headers if Path(h).match(pattern)}
            if not matches:
                raise ValueError(f"No headers match {pattern} in {name}")
            selected.update(matches)
        views[name] = selected

    visible = {edge for edge in grouped if None not in edge}
    render(images / "architecture.svg", set(groups.values()) - {None}, visible)
    render(docs / "headers.svg", headers, edges)
    for name, selected in views.items():
        render(images / f"{name}.svg", selected, edges, compact=True)


if __name__ == "__main__":
    main()
