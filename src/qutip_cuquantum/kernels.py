"""
cuTENSOR's compiled kernels, kept on disk.

cuTENSOR, which cuDensityMat uses, compiles kernels while an operator is
prepared, again in every new process. It can save all kernels of a process to
a file and load them again, but does not do so by itself.

There is one file for each version of cuTENSOR and CUDA and each kind of GPU,
in ``cutensor_kernels`` in QuTiP's own folder, ``qutip.settings.tmproot``.
A file that is missing, damaged or not writable only costs time.
"""
import ctypes
import filecmp
import os
import re
import tempfile
import time
from contextlib import contextmanager, suppress
from functools import cache
from pathlib import Path

import cupy as cp

from qutip.settings import settings

__all__ = []

# Seconds. Without compiling, a preparation is much faster.
_COMPILED = 0.1


class KernelFile:
    """The file for one GPU. Raises OSError if cuTENSOR cannot be used."""
    def __init__(self, device_id):
        # cuDensityMat has loaded the library already, wherever it is.
        lib = ctypes.CDLL("libcutensor.so.2")
        for version in (lib.cutensorGetVersion, lib.cutensorGetCudartVersion):
            version.restype = ctypes.c_size_t
        # The kernels belong to the library, so any handle will do.
        self._handle = ctypes.c_void_p()
        if lib.cutensorCreate(ctypes.byref(self._handle)) != 0:
            raise OSError("cuTENSOR gave no handle")
        self._lib = lib
        gpu = cp.cuda.runtime.getDeviceProperties(device_id)
        name = re.sub(r"\W+", "-", gpu["name"].decode())
        self.path = Path(settings.tmproot) / "cutensor_kernels" / (
            f"{lib.cutensorGetVersion()}-{lib.cutensorGetCudartVersion()}-"
            f"{name}-{gpu['multiProcessorCount']}.bin"
        )

    def load(self):
        """Add the kernels of the file to those of the process."""
        return self._lib.cutensorReadKernelCacheFromFile(
            self._handle, os.fsencode(self.path)
        ) == 0

    def _write(self, path):
        return self._lib.cutensorWriteKernelCacheToFile(
            self._handle, os.fsencode(path)
        ) == 0

    def save(self):
        """Add the kernels of the process to those of the file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        number, new = tempfile.mkstemp(dir=self.path.parent)
        os.close(number)
        try:
            if not self._write(new):
                return
            if self.path.exists():
                if filecmp.cmp(new, self.path, shallow=False):
                    return
                # Another process may have added kernels in the meantime.
                self.load()
                if not self._write(new):
                    return
            os.replace(new, self.path)
        finally:
            with suppress(FileNotFoundError):
                os.remove(new)


@cache
def _kernel_file(device_id):
    """The file for a GPU, loaded when it is first asked for."""
    try:
        kernels = KernelFile(device_id)
    except (OSError, AttributeError):
        return None
    kernels.load()
    return kernels


@contextmanager
def kept_kernels(device_id):
    """
    Prepare an operator with the kernels on disk, and save them if new ones
    were compiled.
    """
    with cp.cuda.Device(device_id):
        kernels = _kernel_file(device_id)
        start = time.perf_counter()
        yield
        if kernels and time.perf_counter() - start > _COMPILED:
            with suppress(OSError):
                kernels.save()
