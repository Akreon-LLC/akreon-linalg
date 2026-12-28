"""Classify paired observations independently of how they are displayed."""


KEYS = "scalar n operation comparison layout threads".split()
CLASSIFICATION = "family library structure study rhs".split()


def is_internal_comparison(comparison):
    """Both sides of an Akreon comparison must be allocation-free."""
    return "_vs_" in comparison


def classify(operation, comparison, layout):
    """Keep wire identifiers stable for replay and expose RHS width as data."""
    if operation == "factor":
        operation = "ldlt"
    width = ""
    structure = layout
    if comparison.endswith("_vs_columns"):
        family = "RHS scaling"
        width = operation.removeprefix("apply_")
        operation = "rhs_scaling"
        if comparison == "structured_vs_columns" and layout == "dense":
            structure = "packed"
    elif comparison.endswith("_vs_dense"):
        family = "Structured vs dense"
        structure = comparison.removesuffix("_vs_dense")
    elif comparison == "eigen_sparse":
        family = "Sparse crossover" if layout == "sparse" else "Structured vs sparse"
    elif comparison.startswith("lapack_"):
        family = "Structured"
        if comparison == "lapack_packed":
            structure = "packed"
    else:
        family = "Dense"
    library = {
        "blas": "OpenBLAS", "eigen": "Eigen", "lapack": "LAPACK",
    }.get(comparison.split("_")[0], "Akreon")
    if comparison == "eigen_sparse":
        library = "Eigen Sparse"
    if comparison.startswith("lapack_") and operation == "gemv":
        library = "OpenBLAS"
    return family, library, structure, operation, width
