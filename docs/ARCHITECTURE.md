# Akreon Linalg Architecture

Akreon Linalg provides fixed-size containers, mathematical spaces, and numerical
algorithms in C++26 headers. Convex, Control, and Dynamics build on these
primitives and own their domain policies. See the [roadmap](ROADMAP.md) for
target and storage support.

## Header dependencies

An arrow points from a header to one it includes directly. The overview groups
headers by responsibility. Amber highlights symmetric matrices and their
coordinate space. Blue highlights the reductions behind eigendecomposition.

![Direct includes between Linalg header groups](images/architecture.svg)

[Open the full header graph](headers.svg) to trace individual files under
`include/akreon/linalg/`, including dependencies within groups, `linalg.hpp`,
and `assert.hpp`. In the full graph and the focused views below, colors identify
directories — amber for `operator/`, green for `matrix/`, blue for `spectral/`,
and gray for other headers.

## Migrating direct includes

Keep the `akreon/linalg/` prefix and filename. The umbrella header and
`linalg::` names are unchanged.

| Old directory | New directory | Headers |
| --- | --- | --- |
| `operator/` | `factor/` | `ldl.hpp` |
| `operator/` | `factor/` | `cholesky.hpp` |
| `operator/` | `factor/` | `hessenberg.hpp` |
| `spectral/` | `factor/` | `qr.hpp` |
| `operator/` | `factor/` | `symmetric_woodbury.hpp` |
| `operator/` | `function/` | `matrix_inverse.hpp` |
| `operator/` | `function/` | `matrix_sqrt.hpp` |
| `spectral/` | `function/` | `matrix_exp.hpp` |
| `operator/` | `space/` | `inner_product.hpp` |
| `operator/` | `affine/` | `matrix_pencil.hpp` |
| `operator/` | `matrix/` | `symmetric_matrix.hpp` |

The `FactorSolver` concept, factor declarations, and matrix and vector traits
for factorizations moved from `operator/operator_traits.hpp` to
`factor/factor_traits.hpp`. Concrete factor headers include the traits they need.

Use `factor/` for reusable
factorizations and reductions, `function/` for matrix functions and
`spectral/` for eigenvalue and singular value decompositions.

## Storage and type contracts

`Vector<T, N>` and `Matrix<T, M, N>` own fixed-size storage. Traits describe
the type. The [matrix concepts](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/matrix/matrix_concepts.hpp) constrain which operations can use it.

| Contract | Guarantee |
| --- | --- |
| `MatrixContainer` | `mat_traits` supplies a field scalar and compile-time dimensions. Indexing requires a separate check. |
| `SquareMatrix` | Row and column counts agree. Invertibility depends on the entries. |
| `WritableMatrix` | Mutable indexing returns a scalar reference. Two positions may still share storage. |
| `SymmetricMatrixContainer` | A square container declares a symmetric layout through its traits. |

## Spaces, coordinates, and operators

A `Matrix<double, 3, 2>` maps a two-component vector to a three-component
vector. As an element of [`MatrixSpace<double, 3, 2>`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/space/matrix_space.hpp), the same matrix has
six coordinates in row-major order.

`space_traits` defines the element, scalar, coordinate type, and dimension.
[`coordinate_map`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/space/coordinate_map.hpp) converts between elements and coordinates. The space
descriptors below share this interface.

![Space descriptors depend on coordinate maps and space traits](images/spaces.svg)

[`operator_traits`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/operator/operator_traits.hpp) identifies the domain, codomain, scalar, and matrix type
of a linear action. An [affine map](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/affine/affine_map.hpp) adds a translation in the codomain.
For f(x) = Ux + c and g(x) = Vx + d, `f.compose(g)` applies g first, giving
linear part UV and translation Ud + c.

### Symmetric storage and coordinates

A real symmetric N × N matrix has N(N + 1)/2 independent entries. Packed
storage and symmetric coordinates use the same number of values for different
purposes.

| Representation | Values | Squared norm |
| --- | --- | --- |
| Dense matrix | `[[4, 2], [2, 3]]` | 33 (Frobenius) |
| Packed lower triangle | `[4, 2, 3]` | 29 (raw vector) |
| Symmetric coordinates | `[4, 2√2, 3]` | 33 (coordinate vector) |

[`PackedSymmetricMatrix`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/matrix/packed_symmetric_matrix.hpp) stores each coefficient once. A matrix inner product
counts each off-diagonal twice, so [`get_svec` and `make_smat`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/linalg_util.hpp) apply and
undo a √2 scale to preserve that inner product in coordinates.

Use `make_smat` for dense reconstruction. Converting back through
[`SymmetricMatrixSpace<T, N>`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/space/symmetric_matrix_space.hpp) also constructs a [wrapper](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/matrix/symmetric_matrix.hpp) that checks
symmetry and classifies definiteness when eigendecomposition converges.

## Structured storage and factorizations

The orange arrows trace LDL and Cholesky includes. LDL directly includes
the arrowhead, banded, and block-diagonal layouts. Arrowhead and block-diagonal
matrices both store packed symmetric blocks. Cholesky reaches shared layout
contracts through `symmetric_operator.hpp`.

![LDL and Cholesky dependencies on structured matrix headers](images/factorizations.svg)

| Method | Input | Result and checks |
| --- | --- | --- |
| [Cholesky](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/factor/cholesky.hpp) | Real symmetric positive-definite | `G()` returns the lower factor in A = GGᵀ. |
| [LDL](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/factor/ldl.hpp) | Real symmetric | Check `is_valid()` before `solve()`. A zero pivot can stop elimination even for an invertible matrix. |
| [QR](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/factor/qr.hpp) | At least as many rows as columns | Packed reflectors reconstruct Q. Least-squares solves require a nonzero diagonal in R. |

LDL uses a fixed order without numerical pivoting. For arrowhead matrices it
eliminates local blocks first, so P A Pᵀ = L D Lᵀ. The solve accepts and returns
vectors in the original order.

Reuse QR or LDL factors across right-hand sides. Inspect the returned
`NumericalEvent` before using a solution. Even when `is_fatal_event` is false,
LDL can report `INDEFINITE_FACTORIZATION` and QR can report
`NEAR_SINGULAR_TRIANGULAR_SOLVE` after flooring a small pivot.

## Spectral methods

[`EigenDecomposition`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/spectral/eig_decomp.hpp) uses [Hessenberg reduction](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/factor/hessenberg.hpp) and shifted QR. Both use
[Householder reflectors](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/vector/householder.hpp). SVD, the matrix exponential, and symmetric matrix
classification all depend on the eigensolver.

![Eigendecomposition connects spectral methods to Hessenberg, QR, and Householder](images/spectral.svg)

1. **Scale and reduce.** Normalize by the largest entry magnitude when nonzero.
   For orders above two, apply reflectors on both sides to eliminate entries
   below the first subdiagonal while preserving the normalized spectrum.
2. **Iterate.** A single-shift step factors H − μI = QR and forms RQ + μI.
   Small subdiagonal entries split the problem into smaller blocks.
3. **Recover eigenpairs.** Accumulated basis changes map vectors back to the
   input coordinates. The solver restores the eigenvalue scale. Check
   `converged` before reading `lambda` or `V`.

[SVD](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/spectral/svd.hpp) obtains its right singular basis from AᴴA and propagates the eigensolver's
convergence flag. The [matrix exponential](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/function/matrix_exp.hpp) uses eigenvectors and generalized
eigenvectors. It returns a zero matrix if eigendecomposition fails to converge.

## Numerical policy and extensions

[`config::FactorConfig`](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/numerical_config.hpp) sets the iteration budget, tolerance, and numerical
floor. Algorithm defaults vary. Eigendecomposition allows 256 iterations with
a tolerance of 8ε, while a default-constructed `FactorConfig` uses 64 steps
and 1e−8. Compiler constexpr limits govern evaluation during translation.

- **New layout.** Define stored entries, shared positions, and implicit zeros.
  Register dimensions, scalar, and layout in `mat_traits`. Check dense expansion
  and mirrored writes against the [layout contracts](https://github.com/Akreon-LLC/akreon-linalg/blob/main/include/akreon/linalg/matrix/structured_matrix.hpp).
- **New coordinates.** Test round trips and preservation of inner products.
- **New solver.** Document input constraints, pivot assumptions, and failure
  events. Check residuals in original coordinates against a dense reference.
  See [structured matrix verification](TESTING.md).

## Refresh the diagrams offline

Run from the repository root with Python 3, C++26-capable Clang, and Graphviz.

```sh
python3 docs/architecture.py
git diff -- docs/headers.svg docs/images/
```

Clang traces direct includes for each `.hpp` file. Graphviz renders all views.
Unclassified headers stop generation. Update `GROUPS` for new top-level headers
or directories and `FOCUS` for the detailed views. Review the SVG changes with
the headers, since local fonts and Graphviz versions can affect layout.
