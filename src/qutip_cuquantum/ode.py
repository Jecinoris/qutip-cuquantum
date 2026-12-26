import qutip
import qutip.solver.integrator as qode
from qutip import settings
from qutip.solver.mcsolve import MCSolver, MCIntegrator
from qutip.solver.mesolve import MESolver
from qutip.solver.sesolve import SESolver
from qutip.solver.result import Result as qt_Result

from .state import CuState
from .qobjevo import CuQobjEvo
from .recorded import RecordedRungeKutta


__all__ = []


class Result(qt_Result):
    def _e_op_func(self, e_op):
        if isinstance(e_op, (qutip.Qobj, qutip.QobjEvo)):
            gpu_caller = CuQobjEvo(qutip.QobjEvo(e_op))
            return gpu_caller.expect
        raise NotImplementedError


class _CuIntegrator:
    """
    QuTiP's integrators with steps recorded on the GPU, see :mod:`.recorded`.

    QuTiP's own loop stays for mcsolve, which stops at random jumps, and for
    what cannot be recorded: operators given as Python functions, and states
    distributed over several GPUs.
    """
    # QuTiP gives the solver, because the operator itself is needed.
    rhs_format = "solver"

    def __init__(self, solver, options):
        self._jumps = isinstance(solver, MCSolver)
        self._rhs = solver.rhs() if self._jumps else solver.rhs
        self.system = CuQobjEvo(self._rhs)
        super().__init__(self.system.matmul_data, options)
        self.name = f"{self.method} with cuDensity"

    def _prepare(self):
        distributed = settings.cuDensity["ctx"].get_num_ranks() > 1
        if self._jumps or self.system.functions or distributed:
            super()._prepare()
        else:
            self._ode_solver = RecordedRungeKutta(
                self.system, self.tableau, **self.options
            )

    def set_state(self, t, state):
        state = CuState(state, self.system.hilbert_space_dims)
        self._ode_solver.set_initial_value(state, t)
        self._is_set = True

    def reset(self, hard=False):
        """Called when the solver has new arguments or options."""
        self.system.update(self._rhs)
        super().reset(hard)


class CuIntegratorVern7(_CuIntegrator, qode.IntegratorVern7):
    method = "vern7"


class CuIntegratorVern9(_CuIntegrator, qode.IntegratorVern9):
    method = "vern9"


class CuIntegratorTsit5(_CuIntegrator, qode.IntegratorTsit5):
    method = "tsit5"


class CuMCIntegrator(MCIntegrator):
    def __init__(self, integrator, system, options=None):
        self._integrator = integrator
        self.system = system
        self._c_ops = [CuQobjEvo(op) for op in system.c_ops]
        self._n_ops = [CuQobjEvo(op) for op in system.n_ops]
        self.options = options
        self._generator = None
        self.method = f"{self.name} {self._integrator.method}"
        self._is_set = False
        self.issuper = self._c_ops[0].issuper

    def reset(self, hard=False):
        for oper, rhs in zip(
            self._c_ops + self._n_ops, self.system.c_ops + self.system.n_ops
        ):
            oper.update(rhs)
        super().reset(hard)


for _solver in (MCSolver, MESolver, SESolver):
    _solver.add_integrator(CuIntegratorVern7, "CuVern7")
    _solver.add_integrator(CuIntegratorVern9, "CuVern9")
    _solver.add_integrator(CuIntegratorTsit5, "CuTsit5")
