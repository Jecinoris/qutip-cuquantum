from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest
import qutip
import qutip_cuquantum
from cuquantum.densitymat import DenseOperator, WorkStream
from qutip.solver.integrator import IntegratorException
from qutip_cuquantum import CuOperator, CuState, ode
from qutip_cuquantum.recorded import RecordedRungeKutta

DIMS = [2, 6]
OPTIONS = {"atol": 1e-8, "rtol": 1e-6, "nsteps": 10000}
METHODS = {
    "CuVern7": ode.CuIntegratorVern7,
    "CuVern9": ode.CuIntegratorVern9,
    "CuTsit5": ode.CuIntegratorTsit5,
}
method = pytest.mark.parametrize("method", METHODS)


@pytest.fixture(autouse=True)
def backend():
    with qutip_cuquantum.CuQuantumBackend(WorkStream()):
        yield


def operators():
    return (
        qutip.tensor(qutip.destroy(2), qutip.qeye(6)),
        qutip.tensor(qutip.qeye(2), qutip.destroy(6)),
    )


def combined_dissipator():
    total = sum(
        qutip.lindblad_dissipator(rate * qutip.Qobj(oper, dtype="csr"))
        for rate, oper in [(0.3, np.eye(2)[::-1]), (0.2, np.diag([1, -1]))]
    )
    return qutip.Qobj(
        CuOperator(
            total.to("csr").data, mode=(0, 2), hilbert_dims=(2, 6, 2, 6)
        ),
        dims=[[DIMS] * 2] * 2,
    )


def single_precision():
    """A coupling twice, with numbers that differ only in double precision."""
    coupling = qutip.tensor(*(
        qutip.Qobj(CuOperator(DenseOperator(np.ones((dim, dim), "float32"))))
        for dim in DIMS
    ))
    return (1 + 1e-8) * coupling - coupling


def systems():
    """The right-hand sides of equations of motion, by what is in them."""
    a, b = operators()
    H = 2 * a.dag() * a + 3 * b.dag() * b + 0.4 * (a * b.dag() + a.dag() * b)
    x = b + b.dag()
    drive = [x, lambda t: 0.8 * np.cos(3 * t)]

    def L(H, c_ops=()):
        return qutip.liouvillian(qutip.QobjEvo(H), c_ops)

    return {
        "ket": lambda: -1j * H,
        "ket, drive": lambda: -1j * qutip.QobjEvo([H, drive]),
        "loss": lambda: L(H, [0.3 * b]),
        "loss, drive": lambda: L([H, drive], [0.3 * b, 0.1 * a]),
        "two drives": lambda: L([
            H, drive, [1j * (b.dag() - b), lambda t: 0.5 * np.sin(t)]
        ], [0.3 * b]),
        "complex drive": lambda: L([
            H, [b, lambda t: 0.5 * np.exp(3j * t)],
            [b.dag(), lambda t: 0.5 * np.exp(-3j * t)],
        ], [0.3 * b]),
        "drive on a coupling": lambda: L(
            [H, [(a + a.dag()) * x, lambda t: 0.5 * np.sin(t)]], [0.3 * b]
        ),
        "drive alone": lambda: L([drive]),
        "loss with a drive": lambda: L(
            H, [0.1 * a, qutip.QobjEvo([b, lambda t: 0.5 * np.sin(t)])]
        ),
        # Diagonals away from the main one cannot be replayed as such.
        "two photons": lambda: L(
            [H + 0.2 * (b * b + b.dag() * b.dag()), drive], [0.2 * b * b]
        ),
        "two-photon drive": lambda: L(
            [H, [b * b + b.dag() * b.dag(), lambda t: 0.2 * np.sin(t)]]
        ),
        "dephasing": lambda: L([H, drive], [0.4 * (2 * a.dag() * a - 1)]),
        "combined dissipator": lambda: L([H, drive]) + combined_dissipator(),
        "single precision": lambda: L([H + single_precision(), drive]),
    }


def system(name):
    return qutip.QobjEvo(systems()[name]())


def initial(rhs, hermitian=True):
    state = qutip.tensor(
        (qutip.basis(2, 0) + qutip.basis(2, 1)).unit(), qutip.basis(6, 1)
    )
    if rhs.issuper:
        other = state if hermitian else qutip.basis(DIMS, [1, 2])
        state = state * other.dag()
    return CuState(state.to("dense").data, tuple(DIMS))


def integrators(rhs, method, hermitian=True, state=None, **options):
    """QuTiP's loop and the recorded one, both at the start."""
    state = state or initial(rhs, hermitian)
    solver = SimpleNamespace(rhs=rhs)
    both = [METHODS[method](solver, OPTIONS | options) for _ in range(2)]
    super(ode._CuIntegrator, both[0])._prepare()
    for integrator in both:
        integrator.set_state(0., state)
    assert isinstance(both[1]._ode_solver, RecordedRungeKutta)
    return both


def check_same(both, times, atol=1e-10):
    for t in times:
        (t1, expected), (t2, found) = (each.integrate(t) for each in both)
        assert t1 == t2 == t
        np.testing.assert_allclose(
            found.to_array(), expected.to_array(), atol=atol
        )


def replayed(integrator):
    return [
        graph is not None
        for graph in integrator._ode_solver._graphs.values()
    ]


@pytest.mark.parametrize("name", systems())
@pytest.mark.parametrize(["method", "hermitian"], [
    *((method, True) for method in METHODS), ("CuTsit5", False)
])
def test_same_as_qutip(method, name, hermitian):
    # QuTiP's loop makes ordinary calls, so this also compares each kind of
    # operator between a replay and an ordinary call.
    rhs = system(name)
    both = integrators(rhs, method, hermitian, max_step=0.2)
    check_same(both, np.linspace(0, 1.4, 11)[1:])
    # Half the operator, except for kets and a rate that depends on time.
    assert both[1]._ode_solver._mirrored == (
        hermitian and rhs.issuper and name != "loss with a drive"
    )
    # From both ends of a step, and the stages between them.
    recordings = replayed(both[1])
    assert recordings == [True] * (2 if method == "CuTsit5" else 4)


@pytest.mark.parametrize("levels", [256, 257])
@pytest.mark.parametrize("ket", [True, False])
def test_largest_mode_stored_by_diagonals(ket, levels):
    b = qutip.tensor(qutip.qeye(2), qutip.destroy(levels))
    x = qutip.tensor(qutip.sigmax(), qutip.qeye(levels))
    # Slow enough for a few long steps in a mode of so many levels.
    H = qutip.QobjEvo([
        2e-2 * b.dag() * b + x, [b + b.dag(), lambda t: 0.1 * np.cos(3 * t)]
    ])
    rhs = -1j * H if ket else qutip.liouvillian(H, [0.02 * b])
    state = qutip.tensor(qutip.basis(2, 0), qutip.basis(levels, levels // 2))
    state = state if ket else state.proj()
    state = CuState(state.to("dense").data, (2, levels))
    both = integrators(rhs, "CuVern7", state=state, max_step=0.2)
    check_same(both, np.linspace(0, 1.4, 11)[1:])
    # A density matrix with a larger mode takes the same steps unrecorded.
    recorded = ket or levels == 256
    assert replayed(both[1]) == [recorded] * 4


def test_larger_operator_on_two_modes():
    # Matrices on several modes are stored in full, and may be larger.
    b = qutip.Qobj(qutip.destroy(17), dtype="csr")
    total = qutip.lindblad_dissipator(b) + qutip.lindblad_dissipator(b.dag())
    both_sides = CuOperator(total.data, mode=(1, 3), hilbert_dims=(2, 17) * 2)
    H = qutip.tensor(qutip.sigmax(), 0.1 * (b + b.dag()))
    rhs = qutip.QobjEvo(
        qutip.liouvillian(H) + 0.1 * qutip.Qobj(both_sides, dims=[H.dims] * 2)
    )
    state = qutip.basis([2, 17], [0, 8]).proj()
    state = CuState(state.to("dense").data, (2, 17))
    both = integrators(rhs, "CuVern7", state=state, max_step=0.2)
    check_same(both, np.linspace(0, 1.4, 11)[1:])
    assert replayed(both[1]) == [True] * 4


def test_limit_is_still_needed(monkeypatch):
    # If this fails, cuDensityMat replays diagonals of any length, and
    # ``MOST_REPLAYED`` can go.
    monkeypatch.setattr("qutip_cuquantum.products.MOST_REPLAYED", 1024)
    monkeypatch.setattr("qutip_cuquantum.recorded.MOST_REPLAYED", 1024)
    with pytest.raises((AssertionError, IntegratorException)):
        test_largest_mode_stored_by_diagonals(False, 257)


@method
def test_without_interpolation(method):
    both = integrators(system("loss, drive"), method, interpolate=False)
    check_same(both, np.linspace(0, 2, 9)[1:])
    assert replayed(both[1]) == [True] * 2


@method
def test_same_steps(method):
    both = integrators(system("loss, drive"), method)
    for _ in range(10):
        for each in both:
            each.mcstep(10.)
        old, new = (each._ode_solver for each in both)
        assert new._t_front == pytest.approx(old.t_front, rel=1e-9)
        assert new.t == pytest.approx(old.t, rel=1e-9)


@method
def test_rejected_steps(method):
    # A step that is much too long is tried again from the same state.
    both = integrators(system("loss, drive"), method, first_step=5.)
    tried = []
    solver = both[1]._ode_solver
    step = solver._step
    solver._step = lambda t: tried.append(step(t)) or tried[-1]
    check_same(both, [0.01, 0.5, 2])
    assert tried[0] > 1


def test_a_short_solve_is_not_recorded():
    _, new = integrators(system("loss, drive"), "CuVern7", first_step=0.01)
    new.mcstep(10.)
    new.mcstep(10.)
    assert not any(replayed(new))


@method
def test_start_again(method):
    """Another state of the same kind reuses the memory and recordings."""
    rhs = system("loss, drive")
    old, new = integrators(rhs, method)
    new.integrate(5)
    graphs = {
        work: graph for work, graph in new._ode_solver._graphs.items() if graph
    }
    other = CuState(
        qutip.tensor(qutip.basis(2, 1), qutip.basis(6, 3)).proj()
        .to("dense").data, tuple(DIMS),
    )
    for each in (old, new):
        each.set_state(1., other)
    check_same((old, new), [1.5, 2, 5])
    assert graphs and graphs.items() <= new._ode_solver._graphs.items()


@method
@pytest.mark.parametrize("ket", [True, False])
def test_new_arguments_between_steps(method, ket):
    """A drive in pieces needs one solver, and its recordings stay valid."""
    a, b = operators()
    H = qutip.QobjEvo([
        2 * a.dag() * a + 0.4 * (a * b.dag() + a.dag() * b),
        [b, lambda t, A: A * np.exp(3j * t)],
        [b.dag(), lambda t, A: np.conj(A) * np.exp(-3j * t)],
    ], args={"A": 0.})
    rhs = -1j * H if ket else qutip.liouvillian(H, [0.3 * b])
    both = integrators(rhs, method, max_step=0.1)
    solver = both[1]._ode_solver
    check_same(both, [0.5])
    parts = solver._operator, dict(solver._graphs)
    assert any(replayed(both[1]))
    for i, amplitude in enumerate([0.7, -0.4j, 0.2 + 0.5j], 1):
        rhs.arguments({"A": amplitude})
        for each in both:
            each.reset()
        check_same(both, [0.5 * i + 0.25, 0.5 * i + 0.5])
    assert solver._operator is parts[0]
    assert solver._mirrored == (not ket)
    assert all(
        solver._graphs[key] is graph
        for key, graph in parts[1].items() if graph is not None
    )


def test_half_depends_on_the_initial_state():
    rhs = system("loss, drive")
    old, new = integrators(rhs, "CuVern7")
    for hermitian in (True, False, True):
        for each in (old, new):
            each.set_state(0., initial(rhs, hermitian))
        assert new._ode_solver._mirrored == hermitian
        check_same((old, new), [0.5, 1.5])


def test_two_solvers_take_turns():
    # Each has a workspace of its own, which the other must not replace.
    small = integrators(system("ket, drive"), "CuVern7")
    large = integrators(system("two drives"), "CuVern9")
    for t in np.linspace(0, 3, 9)[1:]:
        check_same(small, [t])
        check_same(large, [t])


@method
@pytest.mark.parametrize("ket", [True, False])
def test_states_from_step_stay_the_same(method, ket):
    """QuTiP does not copy the density matrices that ``step`` returns."""
    a, b = operators()
    H = b.dag() * b + 0.3 * (a * b.dag() + a.dag() * b)
    options = {"method": method, "normalize_output": False}
    solver = (
        qutip.SESolver(H, options=options) if ket
        else qutip.MESolver(H, [0.2 * b], options=options)
    )
    start, states, before = qutip.basis(DIMS, [1, 0]), [], []
    for _ in range(2):
        solver.start(start, 0.)
        for t in (0.2, 0.7, 5.):
            states.append(solver.step(t))
            before.append(states[-1].full())
    for state, expected in zip(states, before):
        np.testing.assert_array_equal(state.full(), expected)


@pytest.mark.parametrize(["options", "message"], [
    ({"nsteps": 3}, "Too much work"),
    ({"min_step": 1., "first_step": 1.}, "too small"),
])
def test_errors(options, message):
    for each in integrators(system("loss, drive"), "CuVern7", **options):
        with pytest.raises(IntegratorException, match=message):
            each.integrate(50.)


def test_no_way_back():
    for each in integrators(system("loss"), "CuVern7"):
        each.integrate(5.)
        with pytest.raises(IntegratorException, match="outside"):
            each.integrate(0.01)


@method
def test_max_step(method):
    both = integrators(system("ket"), method, max_step=0.01)
    check_same(both, [0.1, 0.2])
    solver = both[1]._ode_solver
    assert solver._t_front - solver._t_prev <= 0.01 + 1e-12


@method
@pytest.mark.parametrize("ket", [True, False])
def test_solvers(method, ket):
    """The solvers use it, and give the results of QuTiP on the CPU."""
    a, b = (qutip.Qobj(op.to("dense")) for op in operators())
    H = [b.dag() * b + 0.3 * (a * b.dag() + a.dag() * b), [
        b + b.dag(), lambda t: 0.5 * np.cos(t)
    ]]
    # With a relative phase, so that its density matrix is not symmetric.
    state = (qutip.basis(DIMS, [1, 0]) + 1j * qutip.basis(DIMS, [0, 1])).unit()
    state, times = state.to("dense"), np.linspace(0, 5, 9)
    c_ops, e_ops = [] if ket else [0.2 * b], [a.dag() * a, b]
    options = {
        "atol": 1e-10, "rtol": 1e-8, "nsteps": 10000, "progress_bar": "",
        "store_states": True,
    }
    qutip_cuquantum.set_as_default(reverse=True)
    expected = qutip.mesolve(
        H, state, times, c_ops=c_ops, e_ops=e_ops,
        options=options | {"method": "vern9"},
    )
    with qutip_cuquantum.CuQuantumBackend(WorkStream()):
        kind = qutip.SESolver if ket else qutip.MESolver
        solver = kind(
            qutip.QobjEvo(H), *([] if ket else [c_ops]),
            options=options | {"method": method},
        )
        assert isinstance(solver._integrator, METHODS[method])
        loop = solver._integrator._ode_solver
        assert isinstance(loop, RecordedRungeKutta)
        result = solver.run(state, times, e_ops=e_ops)
    np.testing.assert_allclose(result.expect, expected.expect, atol=1e-7)
    for found, wanted in zip(result.states, expected.states):
        np.testing.assert_allclose(
            found.data.to_array(), wanted.full(), atol=1e-7
        )


def test_solver_with_new_arguments():
    a, b = (qutip.Qobj(op.to("dense")) for op in operators())
    H = qutip.QobjEvo(
        [b.dag() * b, [b + b.dag(), lambda t, A: A * np.cos(t)]],
        args={"A": 1.},
    )
    psi, times = qutip.basis(DIMS, [1, 0]).to("dense"), np.linspace(0, 2, 5)
    options = {
        "atol": 1e-10, "rtol": 1e-8, "nsteps": 10000, "progress_bar": "",
        "store_states": True,
    }

    def run(method):
        """The states of two runs, then of steps with other amplitudes."""
        solver = qutip.MESolver(
            H, [0.2 * b], options=options | {"method": method}
        )
        for amplitude in (0.3, 0.8):
            yield from solver.run(psi, times, args={"A": amplitude}).states
        solver.start(psi, 0)
        for t, amplitude in ((1, 0.5), (2, -0.5)):
            yield solver.step(t, args={"A": amplitude})

    qutip_cuquantum.set_as_default(reverse=True)
    expected = [state.full() for state in run("vern9")]
    with qutip_cuquantum.CuQuantumBackend(WorkStream()):
        found = [state.data.to_array() for state in run("CuVern7")]
    np.testing.assert_allclose(found, expected, atol=1e-7)


def test_operator_as_state():
    # sesolve can evolve an operator, such as a propagator.
    a, b = operators()
    H = b.dag() * b + a + a.dag()
    identity = qutip.tensor(qutip.qeye(2), qutip.qeye(6)).to("dense")
    result = qutip.sesolve(H, qutip.Qobj(identity), [0, 1, 2])
    np.testing.assert_allclose(
        result.states[-1].data.to_array(),
        (-2j * qutip.Qobj(H.full())).expm().full(), atol=1e-5,
    )


def test_functions_use_qutips_loop():
    a, b = operators()
    H = b.dag() * b + qutip.tensor(
        qutip.QobjEvo(lambda t: qutip.sigmax() * np.sin(t)), qutip.qeye(6)
    )
    solver = qutip.SESolver(H, options=OPTIONS)
    assert not isinstance(solver._integrator._ode_solver, RecordedRungeKutta)


def test_mcsolve_uses_qutips_loop():
    a, b = operators()
    solver = qutip.MCSolver(b.dag() * b, [0.3 * b], options=OPTIONS)
    integrator = solver._integrator._integrator
    assert not isinstance(integrator._ode_solver, RecordedRungeKutta)


def test_memory_is_released():
    """Solves after each other do not pile up memory on the GPU."""
    import gc

    def used():
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        free, total = cp.cuda.runtime.memGetInfo()
        return total - free

    a = qutip.tensor(qutip.qeye(2), qutip.destroy(200))
    rho = qutip.basis([2, 200], [0, 0]).proj()

    def solve():
        qutip.mesolve(a.dag() * a, rho, [0, 1, 2], c_ops=[0.1 * a],
                      options=OPTIONS)

    solve()
    before = used()
    for _ in range(5):
        solve()
    # One state is 2.6 MB, and a solver holds about 20 of them.
    assert used() - before < 20e6
