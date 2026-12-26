"""
Runge-Kutta steps that are recorded once and replayed with a single order.

QuTiP's loop orders each addition and each action of a step by itself, and
cuDensityMat waits for the GPU after each action. Here a whole step is recorded
as a CUDA graph. Before a step, the CPU writes the step size and the values of
the drives into memory that the graph reads. After it, the CPU waits once, for
the step's error.
"""
import math
import re
from functools import cache, cached_property

import cupy as cp
import cupyx
import numpy as np

from cuquantum.densitymat import (
    DenseMixedState, GPUCallback, Operator, OperatorTerm, WorkStream
)
from qutip.settings import settings

from .kernels import kept_kernels
from .products import (
    append_product, elementary, factor_arrays, halve, place_identity
)
from .state import CuState

__all__ = []


def _kernel(name, inputs, outputs, body, count, mirrored):
    """
    A kernel over all elements of a state, with ``count`` derivatives.

    ``SUM(w)`` in the body stands for the derivatives times the weights ``w``.
    If only half of the operator was applied, the derivative is ``k`` plus its
    mirror image, ``n`` being the size of the density matrix.
    """
    def total(match):
        term = "(k{0}[i] + conj(k{0}[m]))" if mirrored else "k{0}"
        return "(" + " + ".join(
            f"{match[1]}[{i}] * {term.format(i)}" for i in range(count)
        ) + ")"

    inputs = [
        *inputs,
        *(f"{'raw ' * mirrored}T k{i}" for i in range(count)), "int64 n",
    ]
    mirror = "ptrdiff_t m = i / n + (i % n) * n; " if mirrored else ""
    return cp.ElementwiseKernel(
        ", ".join(inputs), outputs,
        mirror + re.sub(r"SUM\((\w+)\)", total, body),
        name=f"qutip_cuquantum_{name}",
    )


@cache
def _stage_kernel(count, mirrored):
    """The state that a stage acts on. It also clears the stage's output."""
    return _kernel(
        "stage", ["T y", "raw T numbers", "raw float64 a"], "T state, T out",
        "state = y + numbers[0].real() * SUM(a); out = 0", count, mirrored,
    )


@cache
def _end_kernel(count, mirrored):
    """The state after the step, and the square of each element's error."""
    return _kernel(
        "end",
        [
            "T y", "raw T numbers", "raw float64 b", "raw float64 e",
            "float64 atol", "float64 rtol",
        ],
        "T state, float64 error",
        """state = y + numbers[0].real() * SUM(b);
        error = norm(
            numbers[0].real() * SUM(e) / (atol + rtol * abs(state))
        )""",
        count, mirrored,
    )


@cache
def _between_kernel(count, mirrored):
    """The state at a time inside the last step."""
    return _kernel(
        "between", ["T y", "raw float64 b"], "T state",
        "state = y + SUM(b)", count, mirrored,
    )


@cache
def _square_kernel(mirrored):
    """The square of each element of a derivative."""
    return _kernel(
        "square", ["T y", "raw float64 w"], "float64 square",
        "square = norm(SUM(w))", 1, mirrored,
    )


_asymmetry = cp.ElementwiseKernel(
    "T y, raw T x, int64 n", "float64 out",
    "out = abs(y - conj(x[i / n + (i % n) * n]))",
    name="qutip_cuquantum_asymmetry",
)


@cache
def _driven_kernel(count):
    """A constant matrix plus drives, each a matrix times a number."""
    inputs = "".join(f", T k{i}, int32 at{i}" for i in range(count))
    total = "".join(f" + numbers[at{i}] * k{i}" for i in range(count))
    return cp.ElementwiseKernel(
        f"T constant, raw T numbers{inputs}", "T out",
        f"out = constant{total}", name="qutip_cuquantum_driven",
    )


_total = cp.ReductionKernel(
    "float64 x", "float64 total", "x", "a + b", "total = a", "0",
    name="qutip_cuquantum_total",
)


def _driven(modes, constant, drives, dims, dual, numbers, width):
    """
    An operator for a constant matrix plus drives, computed on the GPU.

    A drive is a pair of its index and its matrix. The time that cuDensityMat
    passes on is the stage, which tells where the drives' values are.
    """
    matrices = [matrix for _, matrix in drives]
    if constant is None:
        constant = 0 * matrices[0]
    offsets, arrays = factor_arrays(
        modes, [constant, *matrices], dims, dual, recorded=True
    )
    constant, *matrices = [cp.asarray(array, order="F") for array in arrays]

    def fill(stage, _, out):
        places = [1 + int(stage) * width + index for index, _ in drives]
        _driven_kernel(len(drives))(
            constant, numbers,
            *(x for pair in zip(matrices, places) for x in pair),
            out.reshape(constant.shape, order="F"),
        )

    return elementary(
        offsets, constant, callback=GPUCallback(fill, is_inplace=True)
    )


def recordable_operator(constant, driven, dims, dual, numbers):
    """
    A cuDensityMat operator with the drives on the GPU. ``constant`` are the
    products without a coefficient, ``driven`` a list of them for each drive.

    What acts on the same modes becomes one operator, its drives included.
    A drive on several modes goes into the smallest of its factors.
    """
    width = len(driven)
    term, together = OperatorTerm(dtype="complex128"), {}

    def append(operators, coeff=1.):
        append_product(term, operators, dims, dual, coeff)

    def fixed(modes, matrix):
        offsets, (array,) = factor_arrays(
            modes, [matrix], dims, dual, recorded=True
        )
        return modes, elementary(offsets, array)

    # The drives count from 0, and the constant part is before them.
    for index, products in enumerate([constant, *driven], -1):
        for number, factors in place_identity(products, dims):
            if len(factors) == 1:
                (modes, matrix), = factors
                together.setdefault(modes, []).append((index, number * matrix))
            elif index < 0:
                append([fixed(*factor) for factor in factors], number)
            else:
                at = min(
                    range(len(factors)),
                    key=lambda i: factors[i][1].shape[0],
                )
                operators = [fixed(*factor) for factor in factors]
                modes, matrix = factors[at]
                operators[at] = modes, _driven(
                    modes, None, [(index, number * matrix)],
                    dims, dual, numbers, width,
                )
                append(operators)

    for modes, matrices in together.items():
        constant = matrices.pop(0)[1] if matrices[0][0] < 0 else None
        if matrices:
            append([(modes, _driven(
                modes, constant, matrices, dims, dual, numbers, width
            ))])
        else:
            append([fixed(modes, constant)])

    operator = Operator(dims[:len(dims) // 2] if dual else dims)
    operator.append(term)
    return operator


class RecordedRungeKutta:
    """
    An explicit Runge-Kutta method with adaptive steps and dense output.

    It has the interface of QuTiP's ``Explicit_RungeKutta`` that integrators
    use, and takes the same steps.

    The derivatives of a step live in ``_k``, and its two ends in ``_ends``.
    An accepted step makes its end the start of the next one, so there are two
    recordings, one from each end to the other. A rejected step is replayed
    from the same end with a smaller step size.

    Work is recorded when it runs for the second time, so a solve of a few
    steps does not pay for a recording it will not use.

    Parameters
    ----------
    system : CuQobjEvo
        The system. Nothing in it may be given as a function that returns an
        operator.

    tableau : dict
        QuTiP's coefficients for the method.

    For the other parameters, see the options of the integrator.
    """
    def __init__(
        self, system, tableau, *, rtol, atol, nsteps,
        first_step, min_step, max_step, interpolate
    ):
        self.system = system
        self.rtol, self.atol, self.nsteps = rtol, atol, nsteps
        self.first_step, self.max_step = first_step, max_step
        self.min_step = min_step or 1e-15
        self.order = tableau["order"]
        self.a, self.b, self.c, self.e = (tableau[name] for name in "abce")
        self.bi = tableau["bi"] if interpolate else None
        # Stages of a step, and with those that only dense output needs.
        self.steps = len(self.b)
        self.stages = len(self.c) if interpolate else self.steps
        # Then the last derivative of a step is the first one of the next.
        self.first_same_as_last = np.allclose(
            self.a[self.steps - 1, :self.steps], self.b, atol=1e-14
        )
        self._layout = None
        self._t = None
        self._error_message = None

    # Preparation

    def _allocate(self, state):
        """Allocate memory for states like this one."""
        user = state._ctx
        # cuDensityMat's WorkStream usually has CUDA's default stream, which
        # cannot be recorded. A replay also uses the workspace that was there
        # when it was recorded, so nothing else may replace it.
        self._ctx = WorkStream(
            device_id=user.device_id, stream=cp.cuda.Stream(),
            memory_limit=user.memory_limit, allocator=user.allocator,
            logger=user.logger,
        )
        # CUDA allows no wait while recording.
        self._ctx.blocking = False
        # A replay writes to all memory that the recorded calls used, freed
        # or not. So temporary arrays come from a pool of their own.
        self._memory = cp.cuda.MemoryPool()

        def new_state(ctx=self._ctx):
            new = type(state)(ctx, state.hilbert_space_dims, 1, "complex128")
            new.attach_storage(cp.zeros(state.storage.size, "complex128"))
            return new

        self._k = [new_state() for _ in range(self.stages)]
        self._ends = [new_state(), new_state()]
        self._stage_state = new_state()
        self._errors = cp.zeros(state.storage.size)
        self._error = cp.zeros(())
        self._error_on_cpu = cupyx.zeros_pinned(1)
        self._size = math.prod(state.hilbert_space_dims)
        # Without parameters, every action would upload an empty array.
        self._no_parameters = cp.zeros((1, 1), order="F")

        self._rows = [self._weights(row[:i]) for i, row in enumerate(self.a)]
        used = np.flatnonzero(np.abs(self.b) + np.abs(self.e))
        self._last_row = (
            used, cp.asarray(self.b[used]), cp.asarray(self.e[used])
        )
        self._mirrored = None

    def _build(self, mirrored):
        """Build the operator, whole or half."""
        system = self.system
        products = self._half if mirrored else [p for _, p in system.parts]
        self._mirrored, self._graphs = mirrored, {}
        # Which parts of the system are drives with something to act on.
        self._drives = [i for i, p in enumerate(products) if i and p]
        # The step size, then the values of the drives at each stage.
        self._numbers_on_cpu = cupyx.zeros_pinned(
            1 + self.stages * len(self._drives), "complex128"
        )
        self._numbers = cp.zeros_like(self._numbers_on_cpu)
        self._operator = recordable_operator(
            products[0], [products[i] for i in self._drives],
            system._modes, system.dual, self._numbers,
        )
        with kept_kernels(self._ctx.device_id):
            self._operator.prepare_action(self._ctx, *self._ends)

    @cached_property
    def _half(self):
        """
        Half of the system's products, or None if they do not come in pairs.
        New arguments do not change that: pairs have the same arguments.
        """
        return halve(self.system.parts, self.system._modes)

    def _can_mirror(self, state):
        """
        Whether half the operator is enough: the initial state is Hermitian,
        and then it stays so because the system comes in pairs.
        """
        if not self.system.dual or not isinstance(state, DenseMixedState):
            return False
        _asymmetry(state.storage, state.storage, self._size, self._errors)
        tolerance = settings.core["atol"]
        return self._errors.max() <= tolerance and self._half is not None

    @staticmethod
    def _weights(row):
        """Which derivatives a row of the tableau uses, and their weights."""
        used = np.flatnonzero(row)
        return used, cp.asarray(row[used])

    # Work on the GPU

    def _on_gpu(self):
        return cp.cuda.Device(self._ctx.device_id), self._ctx.stream

    def _stages_from(self, start):
        """The derivatives of a step that starts at this end."""
        if not self.first_same_as_last or start == 0:
            return self._k
        # The last derivative becomes the first by changing places with it.
        last = self.steps - 1
        return [self._k[last], *self._k[1:last], self._k[0]]

    def _new_output(self, like):
        """
        Memory for the next state to return. QuTiP does not copy the density
        matrices that ``MESolver.step`` returns, so each needs its own.
        """
        self._out = like.clone(cp.empty_like(like.storage))

    def _run(self, work, start):
        """Do the work of a step that starts at this end: record or replay."""
        graph = self._graphs.get((work, start))
        if graph is not None:
            graph.launch(self._ctx.stream)
            return
        with cp.cuda.using_allocator(self._memory.malloc):
            if (work, start) in self._graphs:
                self._ctx.stream.begin_capture()
                try:
                    work(self, start)
                finally:
                    graph = self._ctx.stream.end_capture()
            self._graphs[work, start] = graph
            # Recording runs nothing. And cuDensityMat's objects wait for
            # their last call, which fails if that one was recorded.
            work(self, start)

    def _write_numbers(self):
        cp.cuda.runtime.memcpyAsync(
            self._numbers.data.ptr, self._numbers_on_cpu.ctypes.data,
            self._numbers.nbytes, cp.cuda.runtime.memcpyHostToDevice,
            self._ctx.stream.ptr,
        )

    def _act(self, stage, state, out):
        self._operator.compute_action(stage, self._no_parameters, state, out)

    def _do_stages(self, stages, start):
        y, k = self._ends[start], self._stages_from(start)
        for stage in stages:
            used, weights = self._rows[stage]
            _stage_kernel(len(used), self._mirrored)(
                y.storage, self._numbers, weights,
                *(k[i].storage for i in used), self._size,
                self._stage_state.storage, k[stage].storage,
            )
            self._act(stage, self._stage_state, k[stage])

    def _do_step(self, start):
        y, k = self._ends[start], self._stages_from(start)
        self._write_numbers()
        if not self.first_same_as_last:
            k[0].storage.fill(0)
            self._act(0, y, k[0])
        self._do_stages(range(1, self.steps), start)
        used, b, e = self._last_row
        _end_kernel(len(used), self._mirrored)(
            y.storage, self._numbers, b, e, self.atol, self.rtol,
            *(k[i].storage for i in used), self._size,
            self._ends[1 - start].storage, self._errors,
        )
        _total(self._errors, out=self._error)
        cp.cuda.runtime.memcpyAsync(
            self._error_on_cpu.ctypes.data, self._error.data.ptr, 8,
            cp.cuda.runtime.memcpyDeviceToHost, self._ctx.stream.ptr,
        )

    def _do_extra_stages(self, start):
        self._write_numbers()
        self._do_stages(range(self.steps, self.stages), start)

    # The solver

    def set_initial_value(self, state, t):
        """Set the state, a ``CuState``, and the time to start from."""
        # QuTiP's shape for it: a density matrix comes as a single column.
        self._shape, state = state.shape, state.base
        layout = type(state), state.hilbert_space_dims, state._ctx
        if layout != self._layout:
            self._allocate(state)
            self._layout = layout
        self._error_message = None
        self._t = self._t_prev = self._t_front = t
        self._front = 0
        self._dense_ready = False
        cp.cuda.get_current_stream().synchronize()
        device, stream = self._on_gpu()
        with device, stream:
            self._ends[0].storage[:] = state.storage
            self._new_output(state)
            self._out.storage[:] = state.storage
            mirrored = bool(self._can_mirror(self._ends[0]))
            if mirrored != self._mirrored:
                self._build(mirrored)
            self._dt_safe = self.first_step or self._first_step(t)
            if self.first_same_as_last and self.first_step:
                self._first_derivative(t)
            stream.synchronize()

    def _set_numbers(self, t, dt, stages):
        numbers, width = self._numbers_on_cpu, len(self._drives)
        drives = [self.system.parts[i][0] for i in self._drives]
        numbers[0] = dt
        for stage in stages if width else ():
            time = t + self.c[stage] * dt
            at = 1 + stage * width
            numbers[at:at + width] = [drive(time) for drive in drives]

    def _first_derivative(self, t):
        self._set_numbers(t, 0, [0])
        self._write_numbers()
        self._k[0].storage.fill(0)
        self._act(0, self._ends[0], self._k[0])

    def _first_step(self, t):
        """QuTiP's estimate, from the derivative now and a little later."""
        y, first, later = self._ends[0], self._k[0], self._k[1]
        order = self.order
        norm = float(cp.linalg.norm(y.storage))
        tolerance = self.atol + norm * self.rtol
        if norm <= self.atol:
            norm = 1

        def estimate(derivative, default):
            _square_kernel(self._mirrored)(
                y.storage, cp.ones(1), derivative.storage, self._size,
                self._errors,
            )
            size = math.sqrt(_total(self._errors))
            if size < self.atol * 1e-6:
                return default
            return (
                tolerance * math.factorial(order) * norm**order
            )**(1 / (order + 1)) / size

        self._first_derivative(t)
        dt = estimate(first, 0.5 * norm * (
            tolerance * math.factorial(order)
        )**(1 / (order + 1)))
        # An arbitrary small fraction of the step.
        _between_kernel(1, self._mirrored)(
            y.storage, cp.full(1, dt / 100), first.storage, self._size,
            self._stage_state.storage,
        )
        self._set_numbers(t + dt / 100, 0, [1])
        self._write_numbers()
        later.storage.fill(0)
        self._act(1, self._stage_state, later)
        dt = min(dt, estimate(later, dt))
        if self.max_step:
            dt = min(self.max_step, dt)
        return max(self.min_step, dt)

    def _step(self, t):
        """
        Step from the front, with smaller steps until the error is accepted.
        Returns how many were tried.
        """
        start, tried, error = self._front, 0, 1
        while error >= 1:
            dt, needed = self._dt_safe, t - self._t_front
            if self.bi is None:
                if needed <= dt:
                    dt = needed
                else:
                    dt = needed / (int(needed / dt) + 1)
            first = 1 if self.first_same_as_last else 0
            self._set_numbers(self._t_front, dt, range(first, self.steps))
            self._run(RecordedRungeKutta._do_step, start)
            self._ctx.stream.synchronize()
            tried += 1
            error = math.sqrt(self._error_on_cpu[0] / self._errors.size)

            factor = 0.9 * error**(-1 / (self.order + 1)) if error else 10
            self._dt_safe = dt * max(0.2, min(10, factor))
            if self.max_step:
                self._dt_safe = min(self.max_step, self._dt_safe)
            self._dt_safe = max(self.min_step, self._dt_safe)
            if dt == self.min_step and error > 1:
                self._error_message = (
                    "Step size becomes too small. Try increasing tolerance."
                )
                break
            if tried > self._steps_left:
                self._error_message = (
                    "Too much work done in one call. Try to increase "
                    "the nsteps parameter or increasing the tolerance."
                )
                break
        self._dt = dt
        self._t_prev = self._t_front
        self._t_front = t if dt == needed else self._t_front + dt
        self._front = 1 - start
        self._dense_ready = False
        return tried

    def _state_between(self, t):
        """The state at a time inside the last step."""
        start = 1 - self._front
        if not self._dense_ready:
            if self.stages > self.steps:
                self._set_numbers(
                    self._t_prev, self._dt, range(self.steps, self.stages)
                )
                self._run(RecordedRungeKutta._do_extra_stages, start)
            self._dense_ready = True
        tau = (t - self._t_prev) / self._dt
        powers = tau ** np.arange(1, self.bi.shape[1] + 1)
        weights = self._dt * (self.bi @ powers)
        _between_kernel(self.stages, self._mirrored)(
            self._ends[start].storage, cp.asarray(weights),
            *(k.storage for k in self._stages_from(start)), self._size,
            self._out.storage,
        )

    def integrate(self, t, step=False):
        """Go to the time ``t``, or with ``step`` one step towards it."""
        if t == self._t:
            return
        if t < self._t_prev or (t < self._t_front and self.bi is None):
            self._error_message = "Step outside available range."
            return
        if step and self._t < self._t_front < t:
            t = self._t_front
        self._steps_left = self.nsteps
        device, stream = self._on_gpu()
        with device, stream:
            while self._t_front < t and self.successful():
                self._steps_left -= self._step(t)
                if step:
                    break
            if not self.successful():
                return
            self._new_output(self._out)
            if self._t_front > t:
                self._state_between(t)
            else:
                self._out.storage[:] = self._ends[self._front].storage
            stream.synchronize()
        self._t = min(t, self._t_front)

    @property
    def y(self):
        return CuState(self._out, shape=self._shape, copy=False)

    @property
    def t(self):
        return self._t

    def successful(self):
        return self._error_message is None

    def status_message(self):
        return self._error_message
