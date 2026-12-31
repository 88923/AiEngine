# Copyright (c) 2026 88923. All rights reserved.
# Proprietary license - see LICENSE-PROPRIETARY. Do not redistribute.
"""Child-process helpers that clean up the whole tree when the launcher exits."""

from __future__ import annotations

import os
import subprocess
from typing import Any

_job_handle: Any = None

if os.name == "nt":
    import ctypes
    import ctypes.wintypes as wt

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wt.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD
    ]
    _kernel32.SetInformationJobObject.restype = wt.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wt.BOOL
    _kernel32.CloseHandle.argtypes = [wt.HANDLE]
    _kernel32.CloseHandle.restype = wt.BOOL

    def _get_job() -> Any:
        global _job_handle
        if _job_handle is not None:
            return _job_handle
        job = _kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: the OS kills the whole build/server
        # tree if the launcher process dies, even when it is killed by the IDE.
        info.BasicLimitInformation.LimitFlags = 0x2000
        if not _kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            _kernel32.CloseHandle(job)
            return None
        _job_handle = job
        return job

    def _attach(proc: subprocess.Popen) -> None:
        job = _get_job()
        if job is None:
            return
        try:
            handle = wt.HANDLE(int(proc._handle))  # type: ignore[attr-defined]
            _kernel32.AssignProcessToJobObject(job, handle)
        except Exception:
            pass

else:
    def _attach(proc: subprocess.Popen) -> None:
        pass


def popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen:
    """Start a child process and bind it to the launcher cleanup job."""
    proc = subprocess.Popen(cmd, **kwargs)
    _attach(proc)
    return proc


def run(cmd: list[str], **kwargs: Any) -> int:
    return popen(cmd, **kwargs).wait()
