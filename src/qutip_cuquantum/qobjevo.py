from functools import cached_property

from cuquantum.densitymat import Operator, OperatorTerm

from qutip.core.cy.qobjevo import QobjEvo
from qutip.settings import settings
from qutip import Qobj

from .state import zeros_like_cuState, CuState
from .kernels import kept_kernels
from .operator import CuOperator
from .callable import wrap_coeff, wrap_funcelement
from .products import (
    append_product, elementary, factor_arrays, is_fixed,
    place_identity, same_drive, simplify
)


class CuQobjEvo(QobjEvo):
    """
    A QobjEvo using cuDensity's Operator instead of qutip's cython operations.
    Designed to use in solver only, as a static object

    It only support list based `QobjEvo`.

    Attributes
    ----------
    parts : list
        Pairs of a coefficient, None for the constant part, and the products
        it multiplies, see :func:`products.simplify`. The constant part is
        the first one.

    functions : list
        What has no matrix to work with, as pairs of an ``OperatorTerm`` and
        its coefficient: operators given as functions, and the terms with a
        callback or a batch in a ``CuOperator``.
    """
    def __init__(self, qobjevo):
        # Not compressed, so that ``update`` finds the same elements again.
        super().__init__(qobjevo.to(CuOperator), compress=False)
        self.dual = self._dims.issuper
        if self.dual:
            self.hilbert_space_dims = tuple(self.dims[0][0])
            self._modes = self.hilbert_space_dims * 2
        else:
            self.hilbert_space_dims = tuple(self.dims[0])
            self._modes = self.hilbert_space_dims
        self._read()

    def _read(self):
        """Find the products of the elements that QuTiP holds."""
        self.functions = []
        constant, driven = [], []
        # Where to find the coefficient of each part but the constant one.
        self._driven = []
        for index, part in enumerate(self.to_list(sort=False)):
            if isinstance(part, Qobj):
                constant += self._fixed_terms(part, None)
            elif isinstance(part[0], Qobj):
                qobj, coeff = part
                terms = self._fixed_terms(qobj, coeff)
                for other, others in driven:
                    if same_drive(other, coeff):
                        others += terms
                        break
                else:
                    driven.append((coeff, terms))
                    self._driven.append(index)
            else:
                oper = wrap_funcelement(
                    *part, self.dual, self.hilbert_space_dims
                )
                self.functions.append((oper, 1.))
        self.parts = [
            (coeff, simplify(terms, self._modes))
            for coeff, terms in [(None, constant), *driven]
        ]
        self.__dict__.pop("operator", None)
        self.action_ready = False
        self.expect_ready = False

    def _fixed_terms(self, qobj, coeff):
        """The terms with known matrices; others are left to cuDensityMat."""
        oper = qobj.data.copy(shallow=True)
        oper._update_hilbert(self._modes)
        others = oper.copy(shallow=True)
        others.terms = [term for term in oper.terms if not is_fixed(term)]
        if others.terms:
            self.functions.append((
                others.to_OperatorTerm(self.dual),
                1. if coeff is None else wrap_coeff(coeff),
            ))
        return [term for term in oper.terms if is_fixed(term)]

    @cached_property
    def operator(self):
        """The cuDensityMat ``Operator``, with all products in one term."""
        term, parts = OperatorTerm(dtype="complex128"), self.parts
        for index, (coeff, products) in enumerate(parts):
            # Looked up at each call, because ``update`` may replace it.
            callback = None if coeff is None else wrap_coeff(
                lambda t, index=index: parts[index][0](t)
            )
            for number, factors in place_identity(products, self._modes):
                operators = [
                    (modes, elementary(offsets, array))
                    for modes, matrix in factors
                    for offsets, (array,) in [
                        factor_arrays(modes, [matrix], self._modes, self.dual)
                    ]
                ]
                append_product(
                    term, operators, self._modes, self.dual,
                    number if callback is None else (number, callback),
                )
        operator = Operator(self.hilbert_space_dims)
        if term.terms or not self.functions:
            operator.append(term)
        for function in self.functions:
            operator.append(*function)
        return operator

    def matmul_data(self, t, state, out=None, scale=1.):
        if scale != 1.:
            raise NotImplementedError()
        if not isinstance(state, CuState):
            state = CuState(state, hilbert_dims=self.hilbert_space_dims)
        if not self.action_ready:
            ctx = settings.cuDensity["ctx"]
            with kept_kernels(ctx.device_id):
                self.operator.prepare_action(ctx, state.base)
            self.action_ready = True
        if out is None:
            out = zeros_like_cuState(state)
        self.operator.compute_action(
            t,
            None,
            state.base,
            out.base,
        )
        return out

    def expect_data(self, t, state):
        if not isinstance(state, CuState):
            state = CuState(state, hilbert_dims=self.hilbert_space_dims)
        if not self.expect_ready:
            ctx = settings.cuDensity["ctx"]
            with kept_kernels(ctx.device_id):
                self.operator.prepare_expectation(ctx, state.base)
            self.expect_ready = True
        return self.operator.compute_expectation(t, None, state.base).get()[0]

    def update(self, qobjevo):
        """
        Take the coefficients of the ``QobjEvo`` that this was made from, after
        its arguments have changed. The operator is not built again, unless
        some of it is given as functions.
        """
        if self.functions:
            super().__init__(qobjevo.to(CuOperator), compress=False)
            self._read()
            return
        elements = qobjevo.to_list(sort=False)
        self.parts[1:] = [
            (elements[index][1], products)
            for index, (_, products) in zip(self._driven, self.parts[1:])
        ]

    def arguments(self, _args=None, **kwargs):
        raise NotImplementedError

    def linear_map(self, op_mapping, *, _skip_check=False):
        raise NotImplementedError

    def tidyup(self, atol=1e-12):
        raise NotImplementedError

    def to(self, data_type):
        raise NotImplementedError

    def dag(self):
        raise NotImplementedError

    def conj(self):
        raise NotImplementedError

    def trans(self):
        raise NotImplementedError

    @property
    def dtype(self):
        return Operator

    @property
    def num_elements(self):
        raise NotImplementedError

    @property
    def isconstant(self):
        raise NotImplementedError

    def __call__(self, t, _args=None, **kwargs):
        raise NotImplementedError

    def data(self, t):
        raise NotImplementedError

    def __repr__(self):
        return "qutip-cuQuantum QobjEvo"
