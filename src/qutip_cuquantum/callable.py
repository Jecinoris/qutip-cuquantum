from cuquantum.densitymat import CPUCallback, DenseOperator

from qutip.core.cy._element import _BaseElement, _FuncElement, _MapElement, _ProdElement, _ConstantElement
from qutip.core import Qobj

from . import CuOperator


def wrap_coeff(coeff):
    return CPUCallback(lambda t, _: coeff(t))


def _wrap_callable(func):
    sample = func(0)
    shape = sample._dims._get_tensor_shape()
    perm = sample._dims._get_tensor_perm()

    def wrapped(t, _=None):
        # TODO: Should we make this a class for pickling?
        return func(t).full().reshape(*shape).transpose(*perm)

    return DenseOperator(wrapped(0), CPUCallback(wrapped))


def _as_function(element):
    """The whole element as one callback, which gives its full matrix."""
    def value(t):
        return element.qobj(t) * element.coeff(t)

    oper = _wrap_callable(value)
    return Qobj(CuOperator(oper), dims=element.qobj(0)._dims)


def _as_qobj(element):
    """
    The element as a ``Qobj`` of ``CuOperator`` in which every function is a
    callback, so that QuTiP's own products and transformations apply to it.
    """
    if isinstance(element, _ConstantElement):
        return element.qobj(0)

    if isinstance(element, _MapElement):
        out, scale = _as_qobj(element._base), element._coeff
    elif isinstance(element, _ProdElement):
        out, scale = _as_qobj(element._left) @ _as_qobj(element._right), 1.
    else:
        return _as_function(element)

    for transform in element._transform:
        out = transform(out)
        if out.dtype is not CuOperator:
            # Another format only holds the values at one time.
            return _as_function(element)
    return out * scale


def wrap_funcelement(element, args, dual, hilbert_dims):
    if not isinstance(element, _BaseElement):
        element = _FuncElement(element, args)
    return _as_qobj(element).data.to_OperatorTerm(
        dual, hilbert_dims=hilbert_dims
    )
