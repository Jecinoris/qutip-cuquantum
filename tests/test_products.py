import numpy as np
import pytest
import qutip
import qutip_cuquantum
from cuquantum.densitymat import (
    CPUCallback, DenseOperator, MultidiagonalOperator, WorkStream
)
from qutip_cuquantum import CuOperator, CuQobjEvo, CuState
from qutip_cuquantum.operator import ProdTerm, Term
from qutip_cuquantum.products import halve, same_drive
from qutip_cuquantum.utils import Transform
from scipy import sparse

from utils import random_CuOperator

DIMS = (3, 2, 4)


@pytest.fixture(autouse=True)
def backend():
    with qutip_cuquantum.CuQuantumBackend(WorkStream()):
        yield


def on(mode, oper, dims=DIMS):
    """The operator on one mode, with explicit identities on the others."""
    factors = [qutip.qeye(dim).to("dia") for dim in dims]
    factors[mode] = oper
    return qutip.tensor(*(
        qutip.Qobj(factor.data, dims=factor.dims).to("CuOperator")
        for factor in factors
    ))


def products(system):
    """The factors that cuDensityMat gets, as pairs of modes and storage."""
    return [
        [(modes, type(oper)) for modes, oper in zip(modes_, opers)]
        for term in CuQobjEvo(qutip.QobjEvo(system)).operator.terms
        for modes_, opers in zip(term.modes, term.terms)
    ]


def random_state(dims, ket):
    size = np.prod(dims)
    shape = (size, 1 if ket else size)
    return np.random.rand(*shape) + 1j * np.random.rand(*shape)


def check_action(system, dims=DIMS, t=0.3):
    """The simplified system does the same as its full matrix."""
    system = qutip.QobjEvo(system)
    state = random_state(dims, ket=not system.issuper)
    out = CuQobjEvo(system).matmul_data(
        t, CuState(qutip.core.data.Dense(state), dims)
    )
    expected = system(t).full() @ state.reshape((-1, 1), order="F")
    np.testing.assert_allclose(
        out.to_array(), expected.reshape(state.shape, order="F"), atol=1e-12
    )


def test_identities_are_dropped():
    dims = (3, 5)
    a, b = on(0, qutip.destroy(3), dims), on(1, qutip.destroy(5), dims)
    H = a.dag() * a + 2 * b.dag() * b + 0.1 * (a * b.dag() + a.dag() * b)
    found = products(H)
    # Each mode's own terms, and the two halves of the coupling.
    assert sorted(len(factors) for factors in found) == [1, 1, 2, 2]
    check_action(H, dims)

    L = qutip.liouvillian(H, [0.3 * b])
    found = products(L)
    # On each side the terms above, and the loss on both sides at once.
    assert sorted(len(factors) for factors in found) == [1] * 4 + [2] * 5
    check_action(L, dims)


def test_zero_products_are_dropped():
    a, b = on(0, qutip.destroy(3)), on(1, qutip.sigmax())
    assert len(products(a.dag() * a + 0 * b)) == 1
    assert len(products(a.dag() * a + b - b)) == 1


@pytest.mark.parametrize("zero", [
    pytest.param(lambda a: 0 * a, id="number"),
    pytest.param(lambda a: a - a, id="sum"),
])
def test_zero_operator(zero):
    check_action(zero(on(0, qutip.destroy(3))))
    check_action(qutip.liouvillian(zero(on(0, qutip.destroy(3)))))


@pytest.mark.parametrize("H", [
    pytest.param(lambda z, x: 0 * z, id="alone"),
    pytest.param(lambda z, x: z, id="with_diagonal"),
    pytest.param(lambda z, x: x, id="with_other_mode"),
])
def test_scaled_identity_is_kept(H):
    # For dephasing, L.dag() * L is a number times the identity.
    z, x = on(1, qutip.sigmaz()), on(2, qutip.create(4) + qutip.destroy(4))
    L = qutip.liouvillian(H(z, x), [np.sqrt(0.2) * z])
    check_action(L)
    result = qutip.mesolve(
        H(z, x), qutip.rand_ket(list(DIMS)), [0, 1, 2],
        c_ops=[np.sqrt(0.2) * z],
        options={"normalize_output": False, "store_states": True},
    )
    for state in result.states:
        assert abs(state.data.to_array().trace() - 1) < 1e-6


def test_relaxation_channels_are_not_combined():
    dims = (4, 5)
    jumps = []
    for i in range(1, 4):
        matrix = np.zeros((4, 4))
        matrix[i - 1, i] = 1
        jumps.append(on(0, qutip.Qobj(matrix), dims))
    L = qutip.liouvillian(0 * jumps[0], jumps)
    # One product for each channel, and one for L.dag() * L on each side.
    assert sorted(len(factors) for factors in products(L)) == [1, 1, 2, 2, 2]
    check_action(L, dims)


def test_combined_dissipator_stays_one():
    dims = (4, 5)
    a, b = on(0, qutip.destroy(4), dims), on(1, qutip.destroy(5), dims)
    total = sum(
        qutip.lindblad_dissipator(rate * qutip.destroy(4, dtype="csr"))
        for rate in (0.1, 0.2)
    )
    combined = qutip.Qobj(
        CuOperator(
            total.to("csr").data, mode=(0, 2), hilbert_dims=dims * 2
        ),
        dims=[[list(dims)] * 2] * 2,
    )
    L = qutip.liouvillian(b.dag() * b) + combined
    assert ((0, 0), DenseOperator) in sum(products(L), [])
    assert len(products(L)) == 3
    check_action(L, dims)
    separate = qutip.liouvillian(b.dag() * b, [0.1 * a, 0.2 * a])
    state = random_state(dims, ket=False)
    np.testing.assert_allclose(*(
        CuQobjEvo(qutip.QobjEvo(system)).matmul_data(
            0, CuState(qutip.core.data.Dense(state), dims)
        ).to_array()
        for system in (L, separate)
    ), atol=1e-12)


@pytest.mark.parametrize(["levels", "oper", "storage"], [
    (3, qutip.num, DenseOperator),
    (4, qutip.num, MultidiagonalOperator),
    (4, lambda N: qutip.destroy(N) + qutip.create(N), MultidiagonalOperator),
    (6, lambda N: qutip.destroy(N)**2, MultidiagonalOperator),
    (6, lambda N: qutip.position(N)**4, DenseOperator),
])
def test_storage(levels, oper, storage):
    dims = (levels, 2)
    # The storage follows from the matrix, not from what the user passed.
    for dtype in ("dense", "dia", "csr"):
        H = on(0, oper(levels).to(dtype), dims)
        assert products(H) == [[((0,), storage)]]
        check_action(H, dims)
        check_action(qutip.liouvillian(H), dims)


def test_drives():
    a, x = on(2, qutip.destroy(4)), on(1, qutip.sigmax())
    f = qutip.coefficient(lambda t: np.exp(-2j * t))
    H = qutip.QobjEvo([
        a.dag() * a, [a, f], [a.dag(), f.conj()],
        [x * (a + a.dag()), lambda t: np.cos(t)],
    ])
    check_action(H)
    loss = qutip.QobjEvo([x, lambda t: np.sin(t)])
    check_action(qutip.liouvillian(H, [0.2 * a, loss]))


@pytest.mark.parametrize("hilbert", [(2, 3, 4), (2, -12), (-6, 4), (-24,)])
@pytest.mark.parametrize("seed", range(5))
def test_random_operators(hilbert, seed):
    dims, rng = (2, 3, 4), np.random.default_rng(seed)
    np.random.seed(seed)
    data = random_CuOperator(hilbert, rng.integers(0, 7, 5), seed)
    check_action(qutip.Qobj(data, dims=[list(dims)] * 2), dims)


@pytest.mark.parametrize("seed", range(5))
def test_random_superoperators(seed):
    dims = (2, 3)
    np.random.seed(seed)
    data = random_CuOperator(
        dims * 2, np.random.default_rng(seed).integers(0, 7, 5), seed
    )
    check_action(qutip.Qobj(data, dims=[[list(dims)] * 2] * 2), dims)


@pytest.mark.parametrize("dual", [False, True])
def test_factors_that_share_modes(dual):
    """A factor cannot pass another one that shares a mode with it."""
    dims = (2, 3)
    modes = dims * 2 if dual else dims
    rng = np.random.default_rng(3)
    term = Term([], 1.)
    for acts_on in [(0, 1), (1,), (1, 0), (0,), (1, 0), (0, 1), (1,)]:
        if dual:
            acts_on = tuple({0: 0, 1: 3}[mode] for mode in acts_on)
        shape = tuple(modes[mode] for mode in acts_on) * 2
        term.prod_terms.append(ProdTerm(
            DenseOperator(rng.random(shape) + 1j * rng.random(shape)),
            acts_on, Transform.DIRECT,
        ))
    data = CuOperator(hilbert_dims=modes)
    data.terms.append(term)
    qdims = [[list(dims)] * 2] * 2 if dual else [list(dims)] * 2
    system = qutip.Qobj(data, dims=qdims)
    (factors,) = products(system)
    assert len(factors) == 6
    check_action(system, dims)


def test_callbacks_are_left_alone():
    dims = (2, 4)

    def callback(t, _):
        return t * np.arange(4.).reshape(2, 2) + 0j

    data = CuOperator(hilbert_dims=dims)
    data.terms.append(Term([ProdTerm(
        DenseOperator(callback(0., None), CPUCallback(callback)),
        (0,), Transform.DIRECT,
    )], 1.))
    system = CuQobjEvo(qutip.QobjEvo(
        qutip.Qobj(data, dims=[list(dims)] * 2)
        + on(1, qutip.num(4), dims)
    ))
    state = random_state(dims, ket=True)
    out = system.matmul_data(0.3, CuState(qutip.core.data.Dense(state), dims))
    expected = (
        np.kron(callback(0.3, None), np.eye(4))
        + np.kron(np.eye(2), np.diag(range(4)))
    ) @ state
    np.testing.assert_allclose(out.to_array(), expected, atol=1e-12)


def test_new_arguments():
    """They reach the coefficients, and the operator is not built again."""
    a, b = on(0, qutip.destroy(3), (3, 4)), on(1, qutip.destroy(4), (3, 4))

    def system(w, A):
        return qutip.liouvillian(qutip.QobjEvo([
            a.dag() * a,
            [b, lambda t, w, A: A * np.exp(-1j * w * t)],
            [b.dag(), lambda t, w, A: A * np.exp(1j * w * t)],
            [a + a.dag(), np.cos(np.linspace(0, 1, 20))],
        ], args={"w": w, "A": A}, tlist=np.linspace(0, 1, 20)), [0.2 * b])

    state = random_state((3, 4), ket=False)
    column = state.reshape((-1, 1), order="F")
    state = CuState(qutip.core.data.Dense(state), (3, 4))
    source = system(1., 1.)
    tested = CuQobjEvo(source)
    before = tested.matmul_data(0.3, state).to_array()
    operator = tested.operator
    for args, now in [
        ({"w": 2.}, (2., 1.)), ({"A": 0.5j}, (2., 0.5j)),
        ({"A": 3., "w": 4.}, (4., 3.)),
    ]:
        source.arguments(args)
        tested.update(source)
        found = tested.matmul_data(0.3, state).to_array()
        assert abs(found - before).max() > 0.01
        np.testing.assert_allclose(
            found.reshape((-1, 1), order="F"),
            system(*now)(0.3).full() @ column, atol=1e-12,
        )
    assert tested.operator is operator


def test_new_arguments_for_functions():
    a, b = on(0, qutip.destroy(3), (3, 4)), on(1, qutip.destroy(4), (3, 4))
    system = qutip.QobjEvo(
        [b.dag() * b, [a + a.dag(), lambda t, w: np.cos(w * t)]],
        args={"w": 1.},
    ) + qutip.QobjEvo(lambda t, w: np.sin(w * t) * (b + b.dag()), {"w": 1.})
    state = random_state((3, 4), ket=True)
    tested = CuQobjEvo(system)
    for w in (1., 3.):
        system.arguments(w=w)
        tested.update(system)
        found = tested.matmul_data(
            0.3, CuState(qutip.core.data.Dense(state), (3, 4))
        )
        np.testing.assert_allclose(
            found.to_array(), system(0.3).full() @ state, atol=1e-12
        )


def test_drives_that_become_equal():
    """New arguments must not mix up drives that were different before."""
    a, b = on(0, qutip.destroy(3), (3, 4)), on(1, qutip.destroy(4), (3, 4))

    def drive(t, w):
        return np.cos(w * t)

    source = qutip.QobjEvo([
        [b + b.dag(), qutip.coefficient(drive, args={"w": 1.})],
        [a + a.dag(), qutip.coefficient(drive, args={"w": 2.})],
        [a.dag() * a, lambda t: t],
    ])
    state = random_state((3, 4), ket=True)
    tested = CuQobjEvo(source)
    for args in ({}, {"w": 3.}, {"w": 5.}):
        source.arguments(args)
        tested.update(source)
        found = tested.matmul_data(
            0.3, CuState(qutip.core.data.Dense(state), (3, 4))
        )
        np.testing.assert_allclose(
            found.to_array(), source(0.3).full() @ state, atol=1e-12
        )


def functions():
    """Operators given as functions, by what is done with them."""
    a, b = on(0, qutip.destroy(3), (3, 4)), on(1, qutip.destroy(4), (3, 4))
    f = qutip.QobjEvo(lambda t: np.exp(1j * t) * a + t * b)
    g = qutip.QobjEvo([b, lambda t: np.exp(0.3j * t)])
    return {
        "scaled, dag": lambda: (2j * f).dag(),
        "conj": f.conj,
        "trans": f.trans,
        "other format": lambda: f.to("csr"),
        "product in another format": lambda: (1j * f @ a).to("dense").dag(),
        "f @ a, dag": lambda: (f @ a).dag(),
        "i f @ b, conj": lambda: (1j * f @ b).conj(),
        "f @ f.dag()": lambda: f @ f.dag(),
        "f @ drive": lambda: f @ g,
        "drive @ f, dag": lambda: (g @ f).dag(),
        "sum": lambda: f + f.dag() + a.dag() * a,
        "liouvillian": lambda: qutip.liouvillian(f + f.dag()),
        "dissipator": lambda: qutip.lindblad_dissipator(f),
        "dissipator of two": lambda: qutip.lindblad_dissipator(f, 1j * f @ a),
        "dissipator of a product": lambda: qutip.lindblad_dissipator(f @ g),
    }


@pytest.mark.parametrize("name", functions())
def test_functions(name):
    system = functions()[name]()
    state = random_state((3, 4), ket=not system.issuper)
    tested = CuQobjEvo(system)
    for t in (0., 0.7):
        found = tested.matmul_data(
            t, CuState(qutip.core.data.Dense(state), (3, 4))
        )
        column = state.reshape((-1, 1), order="F")
        np.testing.assert_allclose(
            found.to_array().reshape((-1, 1), order="F"),
            system(t).full() @ column, atol=1e-12,
        )


def test_function_that_gives_diagonals():
    """QuTiP's format for ladder operators; one diagonal is empty at first."""
    n, a = (oper(4, dtype="dia") for oper in (qutip.num, qutip.destroy))
    check_action(qutip.QobjEvo(lambda t: n + np.sin(t) * a), (4,))


def test_expectation_values_and_actions_in_turn():
    """They share cuDensityMat's workspace and do not disturb each other."""
    dims = (3, 40)
    a, b = on(0, qutip.destroy(3), dims), on(1, qutip.destroy(40), dims)
    systems = [
        qutip.QobjEvo(each) for each in (
            a.dag() * a, [b.dag() * b, [b + b.dag(), lambda t: np.cos(t)]],
            a * b.dag() + a.dag() * b,
        )
    ]
    for ket in (True, False):
        state = random_state(dims, ket)
        on_gpu = CuState(qutip.core.data.Dense(state), dims)
        ready = [CuQobjEvo(each) for each in systems]
        for t in (0., 0.5, 1.):
            for tested, system in zip(ready, systems):
                after = system(t).full() @ state
                np.testing.assert_allclose(
                    tested.matmul_data(t, on_gpu).to_array(), after,
                    rtol=1e-12, atol=1e-10,
                )
                np.testing.assert_allclose(
                    tested.expect_data(t, on_gpu),
                    np.vdot(state, after) if ket else np.trace(after),
                    rtol=1e-12,
                )


def paired_systems():
    """Equations that keep a density matrix Hermitian, term by term."""
    dims = (3, 4)
    a, b = on(0, qutip.destroy(3), dims), on(1, qutip.destroy(4), dims)
    H = a.dag() * a + 2 * b.dag() * b + 0.1 * (a * b.dag() + a.dag() * b)
    x, times = b + b.dag(), np.linspace(0, 2, 50)

    def L(H, c_ops=()):
        return qutip.liouvillian(qutip.QobjEvo(H, tlist=times), c_ops)

    yield "constant", L(H, [0.3 * b, 0.2 * a])
    yield "two operators in one channel", L(H, [0.3 * b + 0.2 * a])
    yield "loss in H", L(H - 0.1j * b.dag() * b, [0.3 * b])
    yield "function", L([H, [x, lambda t: np.cos(t)]], [0.3 * b])
    yield "complex functions", L([
        H, [b, lambda t: np.exp(-1j * t)], [b.dag(), lambda t: np.exp(1j * t)]
    ])
    yield "drive without its adjoint", L([H, [b, lambda t: np.exp(-1j * t)]])
    yield "real array", L([H, [x, np.cos(times)]], [0.3 * b])
    yield "complex array", L([
        H, [b, np.exp(-1j * times)], [b.dag(), np.exp(1j * times)]
    ])
    yield "sum of functions", L([
        H, [b, qutip.coefficient(lambda t: np.exp(-1j * t))
            + qutip.coefficient(np.cos(times), tlist=times)]
    ])
    signs = qutip.Qobj(np.diag([1., -1., 1.]))
    yield "dephasing", L(H, [0.3 * on(0, signs, dims)])
    # Each number taken from an array is a new object.
    turning, rates = lambda t, w, size: size * np.exp(1j * w * t), np.ones(1)
    yield "numbers from an array", L([H, [b, qutip.coefficient(
        turning, args={"w": rates[0], "size": 0.5}
    )], [b.dag(), qutip.coefficient(
        turning, args={"size": 0.5, "w": rates[0]}
    ).conj()]])
    # As if the two sides were calculated in a different order.
    yield "equal up to rounding", L(H) + 1e-15j * qutip.spre(b.dag() * b)


def unpaired_systems():
    """The last ones do not keep it Hermitian, the first one is not seen."""
    dims = (3, 4)
    a, b = on(0, qutip.destroy(3), dims), on(1, qutip.destroy(4), dims)
    H, times = a.dag() * a + b.dag() * b, np.linspace(0, 2, 50)
    drive = qutip.coefficient(np.exp(-1j * times), tlist=times)
    almost = qutip.coefficient(np.exp(1j * times) * (1 + 1e-7), tlist=times)
    assert drive.conj() == almost

    yield "rate depends on time", qutip.liouvillian(
        H, [qutip.QobjEvo([b, lambda t: np.sin(t)])]
    )
    yield "one side only", qutip.liouvillian(H) + qutip.spre(b + b.dag())
    yield "counting", qutip.liouvillian(H, [0.3 * b], chi=[0.8])
    yield "damaged", qutip.liouvillian(H) + 1.01j * qutip.sprepost(b, b.dag())
    yield "arrays that almost match", (
        -1j * qutip.QobjEvo([qutip.spre(b), drive])
        + 1j * qutip.QobjEvo([qutip.spost(b.dag()), almost])
    )
    yield "weak term beside a strong one", (
        qutip.liouvillian(1e6 * b.dag() * b)
        + 1e-7 * qutip.spre(on(1, qutip.basis(4, 0).proj(), dims))
    )
    # QuTiP cannot tell whether this function is real.
    yield "function without annotations", qutip.QobjEvo(
        [qutip.liouvillian(H), [qutip.liouvillian(b + b.dag()), np.sin]]
    )


@pytest.mark.parametrize("name", [
    "constant", "two operators in one channel", "loss in H", "function",
    "complex functions", "drive without its adjoint", "real array",
    "complex array", "sum of functions", "dephasing", "numbers from an array",
    "equal up to rounding",
])
def test_half_and_its_mirror_image(name):
    system = CuQobjEvo(qutip.QobjEvo(dict(paired_systems())[name]))
    state = random_state((3, 4), ket=False)
    state = CuState(qutip.core.data.Dense(state + state.conj().T), (3, 4))
    whole = system.matmul_data(0.3, state).to_array()

    half = CuQobjEvo(qutip.QobjEvo(dict(paired_systems())[name]))
    half.parts = [
        (coeff, products) for (coeff, _), products
        in zip(half.parts, halve(system.parts, system._modes))
    ]
    count = [
        sum(len(products) for _, products in each.parts)
        for each in (system, half)
    ]
    assert count[1] < count[0]
    found = half.matmul_data(0.3, state).to_array()
    np.testing.assert_allclose(found + found.conj().T, whole, atol=1e-12)


@pytest.mark.parametrize("name", [
    "rate depends on time", "one side only", "counting", "damaged",
    "arrays that almost match", "weak term beside a strong one",
    "function without annotations",
])
def test_no_half_without_all_mirror_images(name):
    system = CuQobjEvo(qutip.QobjEvo(dict(unpaired_systems())[name]))
    assert halve(system.parts, system._modes) is None


def _sampled(t, times, values):
    return np.interp(t, times, values)


def drives(scale=1.):
    """Coefficients that contain arrays, in every way QuTiP has for it."""
    times = np.linspace(0, 1, 11)
    array = qutip.coefficient(scale * np.cos(times), tlist=times)
    function = qutip.coefficient(
        _sampled, args={"times": times, "values": scale * np.sin(times)}
    )
    return {
        "array": array, "function": function, "sum": array + function,
        "product": array * function, "conjugate": function.conj(),
    }


@pytest.mark.parametrize("name", drives())
def test_drives_are_compared_exactly(name):
    drive = drives()[name]
    assert same_drive(drive, drives()[name])
    assert not same_drive(drive, drives(1 + 1e-7)[name])
    # QuTiP would add these up itself, so it is told not to.
    oper = on(0, qutip.destroy(3))
    system = qutip.QobjEvo(
        [[oper, drive], [oper.dag(), drives(1 + 1e-7)[name]]], compress=False
    )
    assert len(CuQobjEvo(system).parts) == 3


def _constant(t, values):
    return 1.


class Tagged(np.ndarray):
    """An array that == only compares in part, like one with a unit."""


class TaggedNumber(np.float64):
    pass


@pytest.mark.parametrize(["first", "second"], [
    (np.ones(3, "float32"), np.ones(3, "float64")),
    # Comparing these gives another array.
    (sparse.eye_array(3), 2 * sparse.eye_array(3)),
    # And comparing these leaves something out.
    (np.ma.array([1, 1], mask=[0, 1]), np.ma.array([1, 1], mask=[1, 0])),
    (np.ones(3).view(Tagged), np.ones(3).view(Tagged)),
    (np.array([1, "a"], object), np.array([1, "a"], object)),
    (TaggedNumber(1), TaggedNumber(1)),
    ({1}, {True}),
    ({1: 0}, {True: 0}),
    # Equal, but a function can go through them in order, like a schedule.
    ({"up": 1, "down": 2}, {"down": 2, "up": 1}),
    ([{"up": 1, "down": 2}], [{"down": 2, "up": 1}]),
    ({0, 8}, {8, 0}),
], ids=[
    "precision", "sparse", "masked", "subclass", "objects", "number", "set",
    "keys", "order", "order inside a list", "order of a set",
])
def test_other_arguments_make_another_drive(first, second):
    def drive(values):
        return qutip.coefficient(_constant, args={"values": values})

    assert same_drive(drive(first), drive(first))
    assert not same_drive(drive(first), drive(second))
