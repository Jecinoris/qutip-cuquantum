"""Compiled kernels are per process, so each step runs in a new one."""
import json
import subprocess
import sys

import pytest

SOLVE = """
import json, sys, time
import numpy as np
import qutip
from cuquantum.densitymat import WorkStream
import qutip_cuquantum
from qutip_cuquantum import kernels

qutip.settings.tmproot = sys.argv[1]
ctx = WorkStream()
with qutip_cuquantum.CuQuantumBackend(ctx):
    for levels in map(int, sys.argv[2:]):
        n = qutip.Qobj(np.random.default_rng(0).random((levels, levels)))
        a = qutip.tensor(qutip.qeye(levels), qutip.destroy(30))
        x = qutip.tensor(n + n.dag(), qutip.qeye(30))
        H = a.dag() * a + x * (a + a.dag()) / levels
        solver = qutip.MESolver(H, [0.1 * a])
        start = time.perf_counter()
        solver.start(qutip.basis([levels, 30], [0, 0]).proj(), 0)
        duration = time.perf_counter() - start
        trace = solver.step(0.1).data.to_array().trace().real
file = kernels._kernel_file(ctx.device_id)
print(json.dumps({
    "duration": duration, "trace": trace, "loads": file.load(),
    "path": str(file.path),
}))
"""


def solve(root, *levels):
    done = subprocess.run(
        [sys.executable, "-c", SOLVE, str(root), *map(str, levels)],
        capture_output=True, text=True, check=True,
    )
    result = json.loads(done.stdout.splitlines()[-1])
    assert result["trace"] == pytest.approx(1)
    return result


def files(root):
    return list((root / "cutensor_kernels").iterdir())


def test_kernels_are_kept(tmp_path):
    first = solve(tmp_path, 6)
    (path,) = files(tmp_path)
    assert first["path"] == str(path)
    before = path.stat()

    second = solve(tmp_path, 6)
    assert second["loads"]
    assert second["duration"] < first["duration"] / 2
    # Nothing was compiled, so the file stays as it is.
    assert path.stat().st_ino == before.st_ino

    # Another model adds its kernels, and then both are there.
    solve(tmp_path, 24)
    after = path.stat()
    assert after.st_size > before.st_size
    both = solve(tmp_path, 6, 24)
    assert both["duration"] < first["duration"] / 2
    assert files(tmp_path) == [path]
    assert path.stat().st_ino == after.st_ino


def test_damaged_file(tmp_path):
    path = solve(tmp_path, 6)["path"]
    with open(path, "r+b") as file:
        half = len(file.read()) // 2
        file.truncate(half)
    assert solve(tmp_path, 6)["loads"]
    (found,) = files(tmp_path)
    assert found.stat().st_size > half


def test_folder_that_cannot_be_written(tmp_path):
    (tmp_path / "cutensor_kernels").write_text("not a folder")
    assert not solve(tmp_path, 6)["loads"]
