import qutip.core.data as _data
from qutip.testing import mixin
import pytest
import numpy as np
import cupy as cp
import qutip
from utils import StateType, random_custate, random_CuOperator, cases_cuoperator

cudense = pytest.importorskip("cuquantum.densitymat")

from qutip_cuquantum.operator import CuOperator
from qutip_cuquantum.state import CuState
from qutip_cuquantum.mixed_dispatch import matmul_cuoperator_custate_custate, matmul_custate_cuoperator_custate
import qutip_cuquantum
cudm_ctx = cudense.WorkStream()
qutip_cuquantum.set_as_default(cudm_ctx)

mixin.CORRECT_CASES = {
    CuOperator: cases_cuoperator,
    CuState: lambda shape: [lambda random_generator: random_custate(shape),],
}

mixin.WRONG_CASES = {
    CuOperator: lambda hilbert: [lambda random_generator: random_CuOperator(hilbert, [2], 0)],
    CuState: lambda shape: [lambda random_generator: random_custate(shape),],
}

_compatible_op_state = [
    (pytest.param((2,), id="single"), pytest.param((2, StateType.KET), id="single")),
    (pytest.param((2, 3), id="double"), pytest.param((2, 3, StateType.DM), id="2-dm")),
    (pytest.param((-6,), id="single_weak"), pytest.param((2, 3, StateType.KET), id="2-ket")),
    (pytest.param((2, -4), id="double_weak"), pytest.param((2, 2, 2, StateType.DM), id="3-dm")),
    (pytest.param((2, 2, 2), id="triple"), pytest.param((2, 2, 2, StateType.KET), id="3-ket")),
]

_imcompatible_op_state = [
    (pytest.param((2,), id="single"), pytest.param((3, StateType.DM), id="different")),
    (pytest.param((2, 3), id="double"), pytest.param((6, StateType.DM), id="merged")),
    (pytest.param((2, 3), id="double"), pytest.param((3, 2, StateType.DM), id="inverted")),
    (pytest.param((2, -4), id="double_weak"), pytest.param((4, 2, StateType.DM), id="double_weak")),
    (pytest.param((2, 3, -4), id="complex"), pytest.param((6, 2, 2, StateType.DM), id="complex")),
    (pytest.param((2,), id="dm"), pytest.param((2, StateType.BRA), id="bra")),    
]


class TestOpStateMatmul(mixin.TestMatmul):
    specialisations = [
        pytest.param(matmul_cuoperator_custate_custate, CuOperator, CuState, CuState),
    ]

    shapes = _compatible_op_state
    bad_shapes = _imcompatible_op_state

_compatible_state_op = [
    (pytest.param((2, StateType.BRA), id="single"), pytest.param( (2,), id="single")),
    (pytest.param((2, 3, StateType.BRA), id="2-bra"), pytest.param( (2, 3), id="double")),
    (pytest.param((2, 3, StateType.DM), id="2-dm"), pytest.param((-6,), id="single_weak")),
    (pytest.param((2, 2, 2, StateType.BRA), id="3-bra"), pytest.param((2, -4), id="double_weak")),
    (pytest.param((2, 2, 2, StateType.DM), id="3-dm"), pytest.param((2, 2, 2), id="triple")),
]

_imcompatible_state_op = [
    (pytest.param((2, StateType.KET), id="single"), pytest.param( (2,), id="single")),
]

class TestStateOpMatmul(mixin.TestMatmul):
    specialisations = [
        pytest.param(matmul_custate_cuoperator_custate, CuState, CuOperator, CuState),
    ]

    shapes = _compatible_state_op
    bad_shapes = _imcompatible_state_op


def test_mixed_dispatch_dual_op_dm():
    op = random_CuOperator((2, 3, 2, 3), [5], 0)
    state = random_custate((2, 3, StateType.DM))
    actual = matmul_cuoperator_custate_custate(op, state).to_array().ravel('F')
    expected = np.matmul(op.to_array(), state.to_array().ravel('F'))
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-7)


@pytest.mark.parametrize("columns", [1, 3])
@pytest.mark.parametrize("storage", ["dense", "csr"])
def test_operator_times_kets(columns, storage):
    rng = np.random.default_rng(0)
    a = qutip.tensor(qutip.destroy(3), qutip.qeye(4)).to("CuOperator")
    op = a + 2j * a.dag()
    kets = rng.random((12, columns)) + 1j * rng.random((12, columns))
    dims = [[3, 4], [1] if columns == 1 else [columns]]
    psi = qutip.Qobj(kets, dims=dims).to(storage)

    after = op @ psi
    assert type(after.data) is _data.Dense
    assert after.dims == dims
    np.testing.assert_allclose(after.full(), op.full() @ kets, atol=1e-12)
    before = psi.dag() @ op
    assert type(before.data) is _data.Dense
    np.testing.assert_allclose(
        before.full(), kets.conj().T @ op.full(), atol=1e-12
    )
    if columns == 1:
        wanted = (kets.conj().T @ op.full() @ kets)[0, 0]
        assert op.matrix_element(psi, psi) == pytest.approx(wanted)
        assert qutip.expect(op, psi) == pytest.approx(wanted)


def test_operator_times_square_matrix():
    """It stays a product of operators, whatever the matrix is stored as."""
    a = qutip.destroy(4).to("CuOperator")
    for storage in ("dense", "csr", "dia"):
        other = qutip.rand_herm(4).to(storage)
        for left, right in ((a, other), (other, a)):
            after = left @ right
            assert type(after.data) is CuOperator
            np.testing.assert_allclose(
                after.full(), left.full() @ right.full(), atol=1e-12
            )


def test_operator_times_wrong_shape():
    op = qutip.destroy(4).to("CuOperator").data
    with pytest.raises(ValueError):
        _data.matmul(op, _data.Dense(np.ones((3, 1))))
    with pytest.raises(ValueError):
        _data.matmul(_data.Dense(np.ones((1, 3))), op)
