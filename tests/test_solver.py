import qutip
import numpy as np
import qutip_cuquantum
import cuquantum.densitymat as cu_dense
import pytest

cudm_ctx = cu_dense.WorkStream()
qutip_cuquantum.set_as_default(cudm_ctx)


def test_sesolve_cte():
    H = (
        (qutip.sigmaz() & qutip.qeye(2) & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.sigmaz() & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.qeye(2) & qutip.sigmaz()) +
        (qutip.sigmax() & qutip.sigmay() & qutip.sigmaz())
    )

    result = qutip.sesolve(
        H, 
        qutip.rand_ket([2, 2, 2]), 
        np.linspace(0, 1, 11),
        e_ops=[qutip.num(2) & qutip.qeye(2) & qutip.qeye(2)]
    )
    assert len(result.expect) == 1
    assert len(result.expect[0]) == 11


def test_mesolve_cte():
    H = (
        (qutip.sigmaz() & qutip.qeye(2) & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.sigmaz() & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.qeye(2) & qutip.sigmaz())
    )

    c_ops = [
        (qutip.sigmap() & qutip.sigmam() & qutip.sigmax()),
        (qutip.sigmax() & qutip.sigmap() & qutip.sigmam()),
        (qutip.sigmam() & qutip.sigmax() & qutip.sigmap()),
    ]

    result = qutip.mesolve(
        H, 
        qutip.rand_ket([2, 2, 2]), 
        np.linspace(0, 1, 11),
        c_ops=c_ops,
        e_ops=[qutip.num(2) & qutip.qeye(2) & qutip.qeye(2)]
    )
    assert len(result.expect) == 1
    assert len(result.expect[0]) == 11


def test_mesolve_td_H():
    H = [(
        (qutip.sigmaz() & qutip.qeye(2) & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.sigmaz() & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.qeye(2) & qutip.sigmaz())
    ), [
        (qutip.sigmax() & qutip.sigmax() & qutip.sigmax()),
        lambda t: np.sin(t)
    ]]

    c_ops = [
        (qutip.sigmap() & qutip.sigmam() & qutip.sigmax()),
        (qutip.sigmax() & qutip.sigmap() & qutip.sigmam()),
        (qutip.sigmam() & qutip.sigmax() & qutip.sigmap()),
    ]

    result = qutip.mesolve(
        H,
        qutip.rand_ket([2, 2, 2]),
        np.linspace(0, 1, 11),
        c_ops=c_ops,
        e_ops=[qutip.num(2) & qutip.qeye(2) & qutip.qeye(2)]
    )
    assert len(result.expect) == 1
    assert len(result.expect[0]) == 11


def test_mesolve_td_c_op():

    def f(t):
        return np.sin(t)

    H = (
        (qutip.sigmaz() & qutip.qeye(2) & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.sigmaz() & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.qeye(2) & qutip.sigmaz())
    )

    c_ops = [
        (qutip.sigmap() & qutip.sigmam() & qutip.sigmax()),
        (qutip.sigmax() & qutip.sigmap() & qutip.sigmam()),
        [(qutip.sigmam() & qutip.sigmax() & qutip.sigmap()), f]
    ]

    result = qutip.mesolve(
        H, 
        qutip.rand_ket([2, 2, 2]), 
        np.linspace(0, 1, 11),
        c_ops=c_ops,
        e_ops=[qutip.num(2) & qutip.qeye(2) & qutip.qeye(2)]
    )
    assert len(result.expect) == 1
    assert len(result.expect[0]) == 11


def test_mesolve_H_func():

    def op(t):
        return qutip.sigmap() * np.sin(t)

    H0 = (
        (qutip.sigmaz() & qutip.qeye(2) & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.sigmaz() & qutip.qeye(2)) +
        (qutip.qeye(2) & qutip.qeye(2) & qutip.sigmaz())
    )

    H = H0 + (qutip.QobjEvo(op).trans() & qutip.qeye(2) & qutip.sigmaz())

    c_ops = [
        (qutip.sigmap() & qutip.sigmam() & qutip.sigmax()),
        (qutip.sigmax() & qutip.sigmap() & qutip.sigmam()),
        (qutip.sigmam() & qutip.sigmax() & qutip.sigmap()),
    ]

    result = qutip.mesolve(
        H, 
        qutip.rand_ket([2, 2, 2]), 
        np.linspace(0, 1, 11),
        c_ops=c_ops,
        e_ops=[qutip.num(2) & qutip.qeye(2) & qutip.qeye(2)]
    )
    assert len(result.expect) == 1
    assert len(result.expect[0]) == 11


def test_mcsolve():
    H = (
        (qutip.sigmaz() & qutip.qeye(3)) + 
        (qutip.qeye(2) & qutip.num(3)) +
        (qutip.sigmam() & qutip.create(3)) +
        (qutip.sigmap() & qutip.destroy(3))
    )
    
    result = qutip.mcsolve(
        H, qutip.basis([2, 3]), np.linspace(0, 1, 11), 
        c_ops=[qutip.qeye(2) & qutip.num(3)], 
        e_ops=[qutip.destroy(2) & qutip.destroy(3)],
        ntraj = 10
    )
    assert len(result.expect) == 1
    assert len(result.expect[0]) == 11


@pytest.mark.parametrize("option", ["store_states", "store_final_state"])
def test_mcsolve_average_of_states(option):
    a, b = (
        qutip.destroy(2) & qutip.qeye(3), qutip.qeye(2) & qutip.destroy(3)
    )
    H = b.dag() * b + 0.4 * (a * b.dag() + a.dag() * b)
    dense = [qutip.Qobj(oper.full(), dims=oper.dims) for oper in (H, b)]

    def solve(H, b, method):
        result = qutip.mcsolve(
            H, qutip.basis([2, 3], [1, 1]), np.linspace(0, 2, 5),
            c_ops=[0.5 * b], ntraj=5, seeds=1, options={
                option: True, "method": method, "map": "serial",
                "atol": 1e-9, "rtol": 1e-7, "progress_bar": "",
            }
        )
        if option == "store_states":
            return [state.full() for state in result.average_states]
        return [result.average_final_state.full()]

    found = solve(H, b, "CuVern7")
    qutip_cuquantum.set_as_default(reverse=True)
    try:
        expected = solve(*dense, "vern7")
    finally:
        qutip_cuquantum.set_as_default(cudm_ctx)
    np.testing.assert_allclose(found, expected, atol=1e-7)


@pytest.mark.parametrize("solve", [qutip.mesolve, qutip.mcsolve])
def test_jump_as_function(solve):
    a, b = (
        qutip.destroy(2) & qutip.qeye(3), qutip.qeye(2) & qutip.destroy(3)
    )
    H = b.dag() * b + 0.4 * (a * b.dag() + a.dag() * b)
    options = {"atol": 1e-9, "rtol": 1e-7, "progress_bar": ""}
    more = {}
    if solve is qutip.mcsolve:
        options["map"], more = "serial", {"ntraj": 5, "seeds": 1}
    function = qutip.QobjEvo(lambda t: (0.5 + 0.1 * np.cos(t)) * b)
    driven = qutip.QobjEvo([b, lambda t: 0.5 + 0.1 * np.cos(t)])
    found, expected = (
        solve(
            H, qutip.basis([2, 3], [1, 1]), np.linspace(0, 2, 5),
            c_ops=[c_op], e_ops=[a.dag() * a], options=options, **more
        ).expect for c_op in (function, driven)
    )
    np.testing.assert_allclose(found, expected, atol=1e-7)


def test_mcsolve_with_new_arguments():
    """They reach the drive and the jumps."""
    b = qutip.qeye(2) & qutip.destroy(3)
    H = qutip.QobjEvo(
        [b.dag() * b, [b + b.dag(), lambda t, A: A * np.cos(t)]],
        args={"A": 0.1},
    )
    jump = qutip.QobjEvo([b, lambda t, g: g], args={"g": 0.1})
    options = {
        "atol": 1e-9, "rtol": 1e-7, "progress_bar": "", "map": "serial"
    }

    def run(solver, args=None):
        return solver.run(
            qutip.basis([2, 3], [1, 1]), np.linspace(0, 2, 5), ntraj=5,
            seeds=1, args=args, e_ops=[b.dag() * b],
        ).expect

    args = {"A": 0.6, "g": 0.7}
    solver = qutip.MCSolver(H, [jump], options=options)
    before, found = run(solver), run(solver, args)
    fresh = qutip.MCSolver(
        qutip.QobjEvo(H, args=args), [qutip.QobjEvo(jump, args=args)],
        options=options,
    )
    np.testing.assert_allclose(found, run(fresh), atol=1e-7)
    assert abs(np.array(found) - before).max() > 0.01
