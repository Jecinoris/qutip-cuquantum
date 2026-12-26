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
    # QuTiP gives the solver, because the operator itself is needed.
    rhs_format = "solver"

    def __init__(self, solver, options):
        rhs = solver.rhs
        self._rhs = rhs() if isinstance(solver, MCSolver) else rhs
        self.system = CuQobjEvo(self._rhs)
        super().__init__(self.system.matmul_data, options)
        self.name = f"{self.method} with cuDensity"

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


class _RecordedIntegrator:
    """
    Steps recorded on the GPU and replayed, see :mod:`.recorded`.

    QuTiP's loop stays for what cannot be recorded: operators given as Python
    functions, and states distributed over several GPUs.
    """
    def _prepare(self):
        distributed = settings.cuDensity["ctx"].get_num_ranks() > 1
        if self.system.functions or distributed:
            super()._prepare()
        else:
            self._ode_solver = RecordedRungeKutta(
                self.system, self.tableau, **self.options
            )


class RecordedVern7(_RecordedIntegrator, CuIntegratorVern7):
    pass


class RecordedVern9(_RecordedIntegrator, CuIntegratorVern9):
    pass


class RecordedTsit5(_RecordedIntegrator, CuIntegratorTsit5):
    pass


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


# mcsolve stops at random jumps, so it needs QuTiP's own loop.
MCSolver.add_integrator(CuIntegratorVern7, "CuVern7")
MCSolver.add_integrator(CuIntegratorVern9, "CuVern9")
MCSolver.add_integrator(CuIntegratorTsit5, "CuTsit5")

for _solver in (MESolver, SESolver):
    _solver.add_integrator(RecordedVern7, "CuVern7")
    _solver.add_integrator(RecordedVern9, "CuVern9")
    _solver.add_integrator(RecordedTsit5, "CuTsit5")
