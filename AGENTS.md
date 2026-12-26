# qutip-cuquantum — AI Agent Context

## What This Package Does

`qutip-cuquantum` is a GPU-accelerated backend for [QuTiP](https://qutip.org/) (Quantum Toolbox in Python). It offloads quantum dynamics simulations to NVIDIA GPUs using NVIDIA's [cuQuantum](https://developer.nvidia.com/cuquantum-sdk) library. It targets **large composite quantum systems** where the Hilbert space is a tensor product of multiple subsystems.

The package provides drop-in replacements for QuTiP's data types (`Data`) and ODE integrators so that existing QuTiP code (e.g. `sesolve`, `mesolve`, `mcsolve`) can run on GPU with minimal changes.

## Architecture Overview

```
qutip_cuquantum/
├── __init__.py          # Package init, QuTiP registration, set_as_default()
├── operator.py          # CuOperator — symbolic operator on GPU
├── state.py             # CuState — quantum state on GPU (pure & mixed)
├── qobjevo.pyx          # CuQobjEvo — Cython, time-dependent Hamiltonian wrapper
├── ode.py               # GPU ODE integrators (Vern7, Vern9, Tsit5) + Result class
├── recorded.py          # Runge-Kutta steps recorded as a CUDA graph and replayed
├── products.py          # Simplifies the terms of a system for the solvers
├── callable.py          # Wraps QuTiP callable coefficients for cuQuantum callbacks
├── kernels.py           # cuTENSOR's compiled kernels, kept on disk
├── mixed_dispatch.py    # Operator @ State dispatch (matmul registration)
├── utils.py             # Hilbert space utilities, Transform enum
├── family.py            # QuTiP family entry point (version reporting)
└── version.py           # Auto-generated version info
```

## Key Concepts

### Data Type System

QuTiP has a pluggable data type system. This package registers two new types:

| Type | Role | Wraps |
|------|------|-------|
| `CuOperator` | Operators (Hamiltonians, collapse ops) | cuQuantum `DenseOperator` / `MultidiagonalOperator` |
| `CuState` | Quantum states (kets, density matrices) | cuQuantum `DensePureState` / `DenseMixedState` |

Both inherit from `qutip.core.data.Data`. A data type group `"cuDensity"` is registered so QuTiP's automatic dispatch can route to these types.

### WorkStream Context

All GPU operations require a `cuquantum.densitymat.WorkStream` context object. It is stored globally in `qutip.settings.cuDensity["ctx"]` and accessed by `CuOperator`/`CuState` at construction time.

### Hilbert Space Dimensions

Operators and states track which modes (subsystems) they act on via `hilbert_dims` tuples. Negative dimensions mark "weak" modes used during tensor product assembly. The `utils._compare_hilbert()` function merges Hilbert spaces when combining operators.

### Time-Dependent Systems

`CuQobjEvo` (Cython) wraps QuTiP's `QobjEvo` for GPU. Time-dependent coefficients become `CPUCallback` objects that cuQuantum calls during ODE stepping. List-format `[H0, [H1, coeff1], ...]` is supported.

## How the Backend Is Activated

```python
from cuquantum.densitymat import WorkStream
import qutip_cuquantum

# Option 1: global switch
qutip_cuquantum.set_as_default(WorkStream())

# Option 2: context manager
with qutip_cuquantum.CuQuantumBackend(WorkStream()):
    result = qutip.sesolve(H, psi0, tlist)
```

`set_as_default()` does the following:
- Sets `settings.core["default_dtype"] = "cuDensity"`
- Registers GPU integrators (`CuVern7`, `CuVern9`, `CuTsit5`) as solver defaults
- Replaces solver result classes with GPU-aware `Result`
- Disables `auto_real_casting` (required for GPU path)

## Source File Details

### `operator.py` — CuOperator

- `CuOperator(Data)`: Symbolic representation of a quantum operator.
- Internal structure: list of `Term`, each containing `ProdTerm` entries (tensor product factors).
- `ProdTerm` holds a cuQuantum `DenseOperator` or `MultidiagonalOperator`, its target Hilbert mode, and a `Transform` (direct/conj/transpose/adjoint).
- Key methods: `copy()`, `to_array()`, `conj()`, `transpose()`, `adjoint()`, `to_OperatorTerm()`.
- Arithmetic: `+`, `-`, `*` (scalar), `@` (matmul/compose), `&` (tensor/kron).
- Converts to cuQuantum's `OperatorTerm` for GPU execution.

### `state.py` — CuState

- `CuState(Data)`: Wraps cuQuantum state objects.
- Accepts: `DensePureState`, `DenseMixedState`, `cupy.ndarray`, `CuPyDense`, or any QuTiP `Data`.
- Pure states: shape `(N, 1)` — stored as `DensePureState`.
- Mixed states: shape `(N, N)` — stored as `DenseMixedState`.
- Supports MPI for multi-GPU distributed states.
- Key methods: `copy()`, `to_array()`, `to_cupy()`, `conj()`, `transpose()`, `adjoint()`.

### `qobjevo.pyx` — CuQobjEvo (Cython)

- `CuQobjEvo(QobjEvo)`: Wraps a time-dependent Hamiltonian for GPU.
- Converts list-based QobjEvo into cuQuantum `Operator` with `CPUCallback` coefficients, after simplifying its terms.
- Key methods: `matmul_data(t, state)`, `expect_data(t, state)`, `update(qobjevo)`. QuTiP changes the arguments in the solver's own `QobjEvo` and then resets the integrator, which calls `update` to take the new coefficients from there. The operator stays, unless some of it is given as functions.
- Uses `prepare_action()` / `compute_action()` from cuQuantum.

### `products.py` — Simplified Terms

- `simplify(terms, dims)`: turns the terms of a `CuOperator` into `Product`s: no identities, no zeros, factors on the same modes multiplied, terms of one factor added up. Relaxation channels are not combined.
- `place_identity`: a term that is a number times the identity goes into an operator on one mode.
- `in_adjoint_pairs`: whether an operator is Hermitian because the adjoint of every product is there too. If not, `isherm` compares the full matrix.
- `halve`: half of a superoperator, if every product has its mirror image. Matrices are compared entry by entry, up to rounding. Coefficients are compared exactly and never evaluated.
- `factor_arrays`: chooses the storage, by diagonals or as a full matrix, from the matrix itself.

### `ode.py` — Integrators

- `RecordedVern7`, `RecordedVern9`, `RecordedTsit5`: Used by `sesolve` and `mesolve`, with the loop of `recorded.py`. They fall back to QuTiP's loop for operators given as functions and for distributed states.
- `CuIntegratorVern7`, `CuIntegratorVern9`, `CuIntegratorTsit5`: Wrap QuTiP's Runge-Kutta integrators. Used by `mcsolve`.
- Convert state to `CuState` on entry, wrap system as `CuQobjEvo`. QuTiP gives them the solver (`rhs_format = "solver"`), because they need its operator and not only a function.
- `Result(qt_Result)`: Custom result class that computes expectation values on GPU via `CuQobjEvo.expect`.
- `CuMCIntegrator`: Monte Carlo integrator wrapper for `mcsolve`.

### `recorded.py` — Recorded Steps

- `RecordedRungeKutta`: has the interface of QuTiP's `Explicit_RungeKutta` that integrators use, and takes the same steps.
- Each solver makes its own `WorkStream`: a recording needs a stream other than CUDA's default, and a workspace that nothing else replaces.
- Rules for anything that is recorded: no wait for the GPU, no copy from CPU memory that is not kept, temporary arrays only from the solver's own memory pool, matrices stored in full or by the main diagonal and its neighbours.
- The CPU writes the step size and the drives' values into `_numbers_on_cpu`; GPU callbacks add the drives into the operators. The time passed to cuDensityMat is the index of the stage.
- Half the operator is used if the initial state is Hermitian and `halve` finds the pairs. The kernels then add the mirror image of each derivative.
- cuDensityMat's documentation does not say that an action can be recorded. `test_recorded.py` compares replays with ordinary calls for each kind of operator; run it on every new version of cuDensityMat.

### `callable.py` — Coefficient Wrapping

- `wrap_coeff(coeff)`: Wraps scalar coefficient functions for cuQuantum callbacks.
- `wrap_funcelement(element, ...)`: Wraps function-based operator elements that return a `Qobj`. Each function becomes a callback, and QuTiP's own products and transformations then apply to it.

### `kernels.py` — Compiled Kernels on Disk

- `kept_kernels(device_id)`: goes around every `prepare_action` and `prepare_expectation`. It loads the file once per process, and saves it after a preparation that was slow enough to have compiled something.
- Uses cuTENSOR through `ctypes`, because cuQuantum Python does not offer these functions. A failure of any kind only means that kernels are compiled again.

### `mixed_dispatch.py` — Operator-State Dispatch

- Registers `matmul` dispatch: `CuOperator @ CuState → CuState`.
- Uses cuQuantum's `Operator.prepare_action()` and `compute_action()`.
- Handles dual (superoperator) mode.
- `CuOperator @ Dense`: a square matrix becomes an operator, and a ket or several kets as columns give `Dense`.

### `utils.py` — Utilities

- `Transform` enum: `DIRECT`, `CONJ`, `TRANSPOSE`, `ADJOINT`.
- Transform composition tables: `conj_transform`, `trans_transform`, `adjoint_transform`.
- `_compare_hilbert(left, right)`: Merge two Hilbert space dimension tuples, used when adding or composing operators.

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `qutip` | `>=5.4.0` | Core quantum framework |
| `platformdirs` | any | Without it, QuTiP has no folder for files such as compiled kernels |
| `cupy` | CUDA-version specific | GPU arrays, GPU memory |
| `cuquantum-python` | `>=26.12`, CUDA-version specific | cuQuantum Python bindings. Steps cannot be recorded with older versions, so the import refuses them. |
| `numpy` | any | Array operations |
| `scipy` | any | Via qutip |
| `mpi4py` | optional | Multi-GPU / distributed |
| `qutip-cupy` | optional | CuPyDense conversions |
| `Cython` | build-time | Compiles `qobjevo.pyx` |

CUDA optional dependency groups in `pyproject.toml`:
- `cuda12`: `cupy-cuda12x`, `cuquantum-python-cu12`
- `cuda13`: `cupy-cuda13x`, `cuquantum-python-cu13`

## Testing

Tests are in `tests/` and use `pytest`. Key test files:

| File | Covers |
|------|--------|
| `test_operator.py` | CuOperator creation, arithmetic, transforms, kron, OperatorTerm conversion |
| `test_state.py` | CuState creation, arithmetic, norms, traces, pure/mixed |
| `test_recorded.py` | Recorded steps against QuTiP's loop, for each method and kind of operator |
| `test_solver.py` | sesolve, mesolve, mcsolve with constant and time-dependent Hamiltonians |
| `test_mixed.py` | CuOperator @ CuState matmul dispatch, and CuOperator with kets in `Dense` |
| `test_products.py` | Simplified terms: same action, no identities, storage, half and its mirror image |
| `test_kernels.py` | Kernels kept on disk, across processes |
| `test_family.py` | QuTiP family entry point version reporting |
| `test_mpi.py` | Multi-GPU distributed state assembly |

Run tests: `pytest tests/` (requires GPU and all dependencies installed).

## Build System

- `pyproject.toml`: Declares build dependencies (setuptools, Cython, qutip, numpy).
- `setup.py`: Compiles `qobjevo.pyx` Cython extension using QuTiP's include dirs. Reads version from `VERSION` file, appends git hash for dev builds.
- Entry point: `[project.entry-points."qutip.family"] qutip_cuquantum = "qutip_cuquantum.family"` — registers with QuTiP's plugin system.

## Common Patterns in the Codebase

### Getting the WorkStream context
```python
ctx = settings.cuDensity["ctx"]
```

### Converting QuTiP Data to CuOperator
```python
from qutip.core import data as _data
dense = _data.to(_data.Dense, qobj.data)
array = dense.to_array()
# ... build DenseOperator or MultidiagonalOperator from array
```

### Building an OperatorTerm for cuQuantum
```python
op_term = operator.to_OperatorTerm(hilbert_dims, dual=False)
# Returns cuquantum.densitymat.OperatorTerm
```

### Executing operator action on a state
```python
from cuquantum.densitymat import Operator
cu_op = Operator(ctx, operands, operator_term)
cu_op.prepare_action(state._base)
cu_op.compute_action(t, state._base, result._base)
```
