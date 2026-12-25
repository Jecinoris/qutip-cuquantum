"""
The products of factors that cuDensityMat applies to a state, simplified.

cuDensityMat merges nothing itself: it applies every factor of every product,
identities included. The functions here find fewer products that do the same.
"""
from typing import Any, NamedTuple

import cupy as cp
import numpy as np
from scipy import sparse

from cuquantum.densitymat import DenseOperator, MultidiagonalOperator
from qutip.core import data as _data
from qutip.core.cy.coefficient import (
    ConjCoefficient, ConstantCoefficient, FunctionCoefficient,
    InterCoefficient, StrFunctionCoefficient
)

from .operator import _oper_to_array
from .utils import Transform

__all__ = []


class Product(NamedTuple):
    """
    A number times factors, given in the order they act.

    A factor is a pair: the modes it acts on, sorted, and its matrix, as a
    numpy array or a scipy sparse array. A superoperator has the modes of
    the bra side first, then those of the ket side, like ``CuOperator``.
    """
    number: complex
    factors: list[tuple[tuple[int, ...], Any]]


def is_fixed(term):
    """Whether the matrices of a term are known: no callback, no batch."""
    return all(
        getattr(pterm.operator, "callback", None) is None
        and getattr(pterm.operator, "batch_size", 1) == 1
        for pterm in term.prod_terms
    )


def _matrix(oper, transform):
    """The matrix of a factor, sparse if it is stored as such."""
    if isinstance(oper, (_data.CSR, _data.Dia)):
        matrix = sparse.csr_array(oper.as_scipy())
    elif isinstance(oper, MultidiagonalOperator):
        size = oper.shape[0]
        diagonals = np.zeros((len(oper.offsets), size), dtype=complex)
        for i, offset in enumerate(oper.offsets):
            diagonal = cp.asnumpy(oper.data[:size - abs(offset), i, 0])
            diagonals[i, max(offset, 0):][:len(diagonal)] = diagonal
        matrix = sparse.dia_array(
            (diagonals, oper.offsets), shape=(size, size)
        ).tocsr()
    else:
        return cp.asnumpy(_oper_to_array(oper, transform))

    if transform in (Transform.TRANSPOSE, Transform.ADJOINT):
        matrix = matrix.T.tocsr()
    if transform in (Transform.CONJ, Transform.ADJOINT):
        matrix = matrix.conj()
    return matrix


def reorder(modes, matrix, dims):
    """A factor with its modes sorted."""
    order = np.argsort(modes)
    if np.any(order[1:] < order[:-1]):
        size = matrix.shape[0]
        index = np.arange(size).reshape([dims[mode] for mode in modes])
        index = index.transpose(order).ravel()
        matrix = matrix[index][:, index]
    return tuple(int(modes[i]) for i in order), matrix


def _identity_scale(matrix):
    """``c`` if the matrix is exactly ``c`` times the identity, else None."""
    diagonal = matrix.diagonal()
    scale = diagonal[0]
    if (diagonal != scale).any():
        return None
    count = (
        matrix.count_nonzero() if sparse.issparse(matrix)
        else np.count_nonzero(matrix)
    )
    return scale if count == np.count_nonzero(diagonal) else None


def _without_identities(number, factors):
    kept = []
    for modes, matrix in factors:
        scale = _identity_scale(matrix)
        if scale is None:
            kept.append((modes, matrix))
        else:
            number = number * scale
    return Product(complex(number), kept)


def _multiply(factors, modes, matrix):
    """
    Let one more factor act after the others. It joins the last one on the
    same modes, unless a factor in between shares a mode with it.
    """
    for i in reversed(range(len(factors))):
        if factors[i][0] == modes:
            factors[i] = modes, matrix @ factors[i][1]
            return
        if set(factors[i][0]) & set(modes):
            break
    factors.append((modes, matrix))


def simplify(terms, dims):
    """
    Products that add up to the terms of a ``CuOperator``.

    Identities and products that are zero are dropped, factors that follow
    each other on the same modes are multiplied, and terms of a single factor
    are added up. What is left of a term of identities, such as ``L.dag() * L``
    for dephasing, is a product without factors.

    A product of several factors, such as a coupling or one relaxation
    channel, stays as it is.
    """
    alone, products, scale = {}, [], 0
    for term in terms:
        product = _without_identities(term.factor, [
            reorder(pterm.hilbert, _matrix(*pterm[::2]), dims)
            for pterm in term.prod_terms
        ])
        factors = []
        for factor in product.factors:
            _multiply(factors, *factor)
        product = _without_identities(product.number, factors)
        if product.number == 0:
            continue
        if len(product.factors) == 1:
            (modes, matrix), = product.factors
            matrix = product.number * matrix
            alone[modes] = alone[modes] + matrix if modes in alone else matrix
        elif product.factors:
            products.append(product)
        else:
            scale += product.number

    alone = [_without_identities(1, [factor]) for factor in alone.items()]
    scale += sum(number for number, factors in alone if not factors)
    products = [product for product in alone if product.factors] + products
    if scale != 0:
        products.append(Product(scale, []))
    return products


def place_identity(products, dims):
    """
    Put the product without factors, if there is one, into an operator that
    acts on a single mode, so that it takes no action of its own.
    """
    scale = sum(number for number, factors in products if not factors)
    products = [product for product in products if product.factors]
    if scale == 0:
        return products
    for i, (number, factors) in enumerate(products):
        modes, matrix = factors[0]
        if len(factors) == len(modes) == 1:
            identity = sparse.eye_array(dims[modes[0]], format="csr")
            products[i] = Product(
                1, [(modes, number * matrix + scale * identity)]
            )
            return products
    identity = sparse.eye_array(dims[0], dtype=complex, format="csr")
    return [*products, Product(scale, [((0,), identity)])]


def _mirror(product, dims):
    """
    The product that does the same on the other side of a density matrix:
    ``c * A @ rho @ B.dag()`` becomes ``conj(c) * B @ rho @ A.dag()``.
    """
    N = len(dims) // 2
    return _sorted(Product(product.number.conjugate(), [
        reorder(
            [(mode + N) % (2 * N) for mode in modes], matrix.conj(), dims
        )
        for modes, matrix in product.factors
    ]))


def _sorted(product):
    """The factors by their modes, if they can change places."""
    modes = [mode for modes, _ in product.factors for mode in modes]
    if len(set(modes)) < len(modes):
        return product
    return Product(
        product.number, sorted(product.factors, key=lambda factor: factor[0])
    )


def _same_product(first, second):
    """
    Whether two products are equal up to rounding, however their numbers are
    spread over the factors.
    """
    if [modes for modes, _ in first.factors] != [
        modes for modes, _ in second.factors
    ]:
        return False
    number = first.number
    for (_, a), (_, b) in zip(first.factors, second.factors):
        ratio = (b.conj() * a).sum() / (b.conj() * b).sum()
        if abs(a - ratio * b).max() > 1e-12 * abs(a).max():
            return False
        number = number * ratio
    return abs(number - second.number) <= 1e-12 * abs(number)


def _same_drive(f, g):
    """
    Whether QuTiP's coefficients are the same function. They are not
    evaluated. QuTiP's own comparison accepts small differences in arrays.
    """
    if f is g:
        return True
    if type(f) is not type(g):
        return False
    if isinstance(f, ConjCoefficient):
        return _same_drive(f.conj(), g.conj())
    if isinstance(f, InterCoefficient):
        return all(map(np.array_equal, f.__reduce__()[1], g.__reduce__()[1]))
    exact = FunctionCoefficient, StrFunctionCoefficient, ConstantCoefficient
    return isinstance(f, exact) and f == g


def halve(parts, dims):
    """
    Half of a superoperator, for density matrices that are Hermitian.

    ``parts`` are pairs of a coefficient and its products. If every product
    has its mirror image among them, adding the mirror image of the result
    makes up for one product of each pair. A product that is its own mirror
    image keeps half its number. Returns None if any product has no mirror.
    """
    rest = [
        (i, _sorted(product))
        for i, (_, products) in enumerate(parts) for product in products
    ]
    kept = [[] for _ in parts]
    while rest:
        i, product = rest.pop()
        coeff, mirror = parts[i][0], _mirror(product, dims)
        coeff = None if coeff is None else coeff.conj()

        def is_mirror(j, other):
            return (
                _same_drive(coeff, parts[j][0])
                and _same_product(mirror, other)
            )

        if is_mirror(i, product):
            kept[i].append(Product(product.number / 2, product.factors))
            continue
        for at, (j, other) in enumerate(rest):
            if is_mirror(j, other):
                break
        else:
            return None
        del rest[at]
        # The one that acts on the ket side, if only one of them does.
        on_bra = all(
            mode < len(dims) // 2
            for modes, _ in product.factors for mode in modes
        )
        i, product = (j, other) if on_bra else (i, product)
        kept[i].append(product)
    return [
        (coeff, products) for (coeff, _), products in zip(parts, kept)
        if coeff is None or products
    ]


def factor_arrays(modes, matrices, dims, dual, recorded=False):
    """
    How cuDensityMat stores matrices that act on the same modes.

    Returns the offsets of the diagonals, or None for full matrices, and an
    array for each matrix, all with the same layout.

    A few diagonals are stored as such, except for very small matrices. The
    limits were measured; they change the speed and not the result.
    A recorded action can use the main diagonal and its neighbours only. For
    any other, cuDensityMat copies a list from CPU memory in every action and
    does not keep it, so a replay would read freed memory.
    """
    bra = [dual and mode < len(dims) // 2 for mode in modes]
    if len(modes) == 1:
        if bra[0]:
            matrices = [matrix.T for matrix in matrices]
        size = matrices[0].shape[0]
        entries = [sparse.coo_array(matrix) for matrix in matrices]
        for entry in entries:
            entry.eliminate_zeros()
        offsets = np.unique(np.concatenate(
            [entry.col - entry.row for entry in entries]
        )).tolist()
        near = all(abs(offset) <= 1 for offset in offsets)
        if size >= 4 and len(offsets) <= 3 and (near or not recorded):
            arrays = []
            for matrix in matrices:
                array = np.zeros((size, len(offsets)), dtype=complex)
                for i, offset in enumerate(offsets):
                    array[:size - abs(offset), i] = matrix.diagonal(offset)
                arrays.append(array)
            return offsets, arrays

        bra = [False]  # Transposed above.

    N, shape = len(modes), [dims[mode] for mode in modes]
    order = [i + N if side else i for i, side in enumerate(bra)]
    order += [i if side else i + N for i, side in enumerate(bra)]
    return None, [
        (matrix.toarray() if sparse.issparse(matrix) else matrix)
        .astype(complex).reshape(shape * 2)
        .transpose(order)
        for matrix in matrices
    ]


def elementary(offsets, array, **kwargs):
    """The cuDensityMat operator for an array from ``factor_arrays``."""
    if offsets is None:
        return DenseOperator(array, **kwargs)
    return MultidiagonalOperator(array, offsets, **kwargs)


def append_product(term, operators, dims, dual, coeff):
    """Append a product of ``(modes, elementary operator)`` to a term."""
    N = len(dims) // 2 if dual else len(dims)
    term.append_elementary_product(
        [operator for _, operator in operators],
        [tuple(mode % N for mode in modes) for modes, _ in operators],
        [
            tuple(dual and mode < N for mode in modes)
            for modes, _ in operators
        ],
        coeff,
    )
