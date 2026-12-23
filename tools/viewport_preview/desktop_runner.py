# SPDX-License-Identifier: GPL-3.0-or-later
"""Win32 isolated-desktop process launcher with Job Object cleanup guard.

Safe to import on non-Windows hosts (e.g. Linux CI); Win32 APIs are only bound on Windows.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
import time
from typing import Sequence


_DESKTOP_ALL_ACCESS = 0x000F01FF
_CREATE_NO_WINDOW = 0x08000000
_CREATE_SUSPENDED = 0x00000004
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
_WAIT_OBJECT_0 = 0x00000000
_JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
_JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK = 0x00001000
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JobObjectExtendedLimitInformation = 9
_ERROR_ACCESS_DENIED = 5
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

if os.name == "nt":
    from ctypes import wintypes

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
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

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]


def _win_apis():
    if os.name != "nt":
        raise RuntimeError("Isolated desktop execution requires Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.CreateDesktopW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    user32.CreateDesktopW.restype = wintypes.HANDLE
    user32.CloseDesktop.argtypes = [wintypes.HANDLE]
    user32.CloseDesktop.restype = wintypes.BOOL

    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    kernel32.IsProcessInJob.restype = wintypes.BOOL
    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    return user32, kernel32


def probe_parent_job_limits() -> dict[str, bool]:
    """Inspect whether the current Windows process lives inside a kill-on-close Job."""
    if os.name != "nt":
        return {"in_job": False, "kill_on_close": False, "breakaway_allowed": True}
    _, kernel32 = _win_apis()
    in_job = wintypes.BOOL(False)
    cur = kernel32.GetCurrentProcess()
    if not kernel32.IsProcessInJob(cur, None, ctypes.byref(in_job)) or not in_job.value:
        return {"in_job": False, "kill_on_close": False, "breakaway_allowed": True}
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    ret = wintypes.DWORD(0)
    if not kernel32.QueryInformationJobObject(
        None,
        _JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
        ctypes.byref(ret),
    ):
        return {"in_job": True, "kill_on_close": True, "breakaway_allowed": False}
    flags = int(info.BasicLimitInformation.LimitFlags)
    return {
        "in_job": True,
        "kill_on_close": bool(flags & _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE),
        "breakaway_allowed": bool(flags & (_JOB_OBJECT_LIMIT_BREAKAWAY_OK | _JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK)),
    }


def process_birth_time(handle_or_pid: int, *, is_handle: bool = False) -> int | None:
    """Return the Win32 64-bit FILETIME creation timestamp for a process handle or PID."""
    if os.name != "nt" or not handle_or_pid:
        return None
    _, kernel32 = _win_apis()
    owned = False
    handle = wintypes.HANDLE(int(handle_or_pid))
    if not is_handle:
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(handle_or_pid))
        if not handle:
            return None
        owned = True
    try:
        times = (ctypes.c_uint64 * 4)()
        if not kernel32.GetProcessTimes(
            handle,
            ctypes.byref(times, 0),
            ctypes.byref(times, 8),
            ctypes.byref(times, 16),
            ctypes.byref(times, 24),
        ):
            return None
        return int(times[0])
    finally:
        if owned:
            kernel32.CloseHandle(handle)


def cleanup_temp_dir(path: str | os.PathLike[str] | None) -> bool:
    """Safely remove a private blender-tmp-* scratch directory."""
    if not path:
        return False
    target = os.path.abspath(os.fspath(path))
    if not os.path.basename(target).startswith("blender-tmp-") or not os.path.isdir(target):
        return False
    shutil.rmtree(target, ignore_errors=True)
    return not os.path.exists(target)


def _private_environment(log_path, *, oneshot=False):
    """Isolate Blender's quit.blend even on startup failure or a normal GUI exit.

    The desktop itself does not isolate the user's session recovery directory.
    Only the child receives this environment. Do not mutate the caller's TEMP.
    """
    base = os.path.dirname(os.path.abspath(log_path)) if log_path else None
    # The one-shot worker is waited on synchronously. Only discard files
    # created inside its dedicated scratch directory once it has exited.
    owner = tempfile.TemporaryDirectory(prefix="blender-tmp-", dir=base, ignore_cleanup_errors=True) if oneshot else None
    directory = owner.name if owner else tempfile.mkdtemp(prefix="blender-tmp-", dir=base)
    env = dict(os.environ)
    env.update(TEMP=directory, TMP=directory, TMPDIR=directory)
    block = "\0".join(f"{key}={env[key]}" for key in sorted(env, key=str.upper))
    return ctypes.create_unicode_buffer(block + "\0"), (owner if oneshot else directory)


def run_on_isolated_desktop(
    argv: Sequence[str],
    *,
    desktop_prefix: str = "BlenderPreview",
    timeout_seconds: float = 90.0,
    log_path: str | None = None,
    cwd: str | None = None,
) -> dict[str, object]:
    """Run one Blender GUI process on a private hidden Windows Desktop and wait until exit.

    Never calls SwitchDesktop; the user's active desktop and focus are never touched.
    """
    if os.name != "nt":
        raise RuntimeError("Isolated desktop execution requires Windows")

    user32, kernel32 = _win_apis()
    environment, scratch = _private_environment(log_path, oneshot=True)
    desk_name = f"{desktop_prefix}_{os.getpid()}_{int(time.time() * 1000) % 1000000}"
    hdesk = user32.CreateDesktopW(desk_name, None, None, 0, _DESKTOP_ALL_ACCESS, None)
    if not hdesk:
        raise OSError(f"CreateDesktopW({desk_name!r}) failed with Win32 error {ctypes.get_last_error()}")

    hjob = kernel32.CreateJobObjectW(None, None)
    if hjob:
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel32.SetInformationJobObject(
            hjob,
            _JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )

    h_std = None
    inherit = False
    si = _STARTUPINFOW()
    si.cb = ctypes.sizeof(_STARTUPINFOW)
    si.lpDesktop = desk_name

    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        GENERIC_WRITE = 0x40000000
        FILE_SHARE_READ_WRITE = 0x00000003
        CREATE_ALWAYS = 2
        FILE_ATTRIBUTE_NORMAL = 0x80
        sa = _SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        h_std = kernel32.CreateFileW(
            str(log_path),
            GENERIC_WRITE,
            FILE_SHARE_READ_WRITE,
            ctypes.byref(sa),
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if h_std and h_std != wintypes.HANDLE(-1).value:
            STARTF_USESTDHANDLES = 0x00000100
            si.dwFlags |= STARTF_USESTDHANDLES
            si.hStdOutput = h_std
            si.hStdError = h_std
            inherit = True
        else:
            h_std = None

    pi = _PROCESS_INFORMATION()
    cmd_str = subprocess.list2cmdline([str(x) for x in argv])
    cmd_buf = ctypes.create_unicode_buffer(cmd_str)
    flags = _CREATE_NO_WINDOW | _CREATE_SUSPENDED | _CREATE_UNICODE_ENVIRONMENT

    t0 = time.monotonic()
    ok = kernel32.CreateProcessW(
        None,
        cmd_buf,
        None,
        None,
        inherit,
        flags,
        environment,
        cwd,
        ctypes.byref(si),
        ctypes.byref(pi),
    )
    if not ok:
        err = ctypes.get_last_error()
        if h_std:
            kernel32.CloseHandle(h_std)
        if hjob:
            kernel32.CloseHandle(hjob)
        user32.CloseDesktop(hdesk)
        raise OSError(f"CreateProcessW on isolated desktop failed with Win32 error {err}")

    timed_out = False
    exit_code = -1
    pid = int(pi.dwProcessId)
    try:
        if hjob:
            kernel32.AssignProcessToJobObject(hjob, pi.hProcess)
        kernel32.ResumeThread(pi.hThread)
        wait_ms = max(1000, int(timeout_seconds * 1000))
        res = kernel32.WaitForSingleObject(pi.hProcess, wait_ms)
        if res != _WAIT_OBJECT_0:
            timed_out = True
            kernel32.TerminateProcess(pi.hProcess, 124)
            kernel32.WaitForSingleObject(pi.hProcess, 5000)
        code_val = wintypes.DWORD(0)
        if kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code_val)):
            exit_code = int(code_val.value)
    finally:
        kernel32.CloseHandle(pi.hThread)
        kernel32.CloseHandle(pi.hProcess)
        if h_std:
            kernel32.CloseHandle(h_std)
        if hjob:
            kernel32.CloseHandle(hjob)
        user32.CloseDesktop(hdesk)
        scratch.cleanup()

    return {
        "pid": pid,
        "desktop": desk_name,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }


def spawn_detached_desktop_host_ex(
    argv: Sequence[str],
    *,
    desktop_name: str,
    log_path: str | None = None,
) -> dict[str, object]:
    """Start a persistent hidden-desktop Blender process with temp-dir and Job metadata.

    Returns dict(pid, h_proc, h_desk, birth, tmp_dir, broke_away).
    Caller must close handles and call cleanup_temp_dir(tmp_dir) after process exits.
    """
    if os.name != "nt":
        raise RuntimeError("Isolated desktop execution requires Windows")

    user32, kernel32 = _win_apis()
    environment, tmp_dir = _private_environment(log_path)
    hdesk = user32.CreateDesktopW(desktop_name, None, None, 0, _DESKTOP_ALL_ACCESS, None)
    if not hdesk:
        cleanup_temp_dir(tmp_dir)
        raise OSError(f"CreateDesktopW({desktop_name!r}) failed: err={ctypes.get_last_error()}")

    si = _STARTUPINFOW()
    si.cb = ctypes.sizeof(_STARTUPINFOW)
    si.lpDesktop = desktop_name
    inherit = False
    h_std = None

    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        sa = _SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        h_std = kernel32.CreateFileW(
            str(log_path), 0x40000000, 0x00000003, ctypes.byref(sa), 2, 0x80, None
        )
        if h_std and h_std != wintypes.HANDLE(-1).value:
            si.dwFlags |= 0x00000100
            si.hStdOutput = h_std
            si.hStdError = h_std
            inherit = True
        else:
            h_std = None

    pi = _PROCESS_INFORMATION()
    cmd_buf = ctypes.create_unicode_buffer(subprocess.list2cmdline([str(x) for x in argv]))
    base_flags = _CREATE_NO_WINDOW | _CREATE_UNICODE_ENVIRONMENT | _CREATE_NEW_PROCESS_GROUP
    broke_away = True
    ok = kernel32.CreateProcessW(
        None,
        cmd_buf,
        None,
        None,
        inherit,
        base_flags | _CREATE_BREAKAWAY_FROM_JOB,
        environment,
        None,
        ctypes.byref(si),
        ctypes.byref(pi),
    )
    if not ok and ctypes.get_last_error() == _ERROR_ACCESS_DENIED:
        broke_away = False
        pi = _PROCESS_INFORMATION()
        ok = kernel32.CreateProcessW(
            None,
            cmd_buf,
            None,
            None,
            inherit,
            base_flags,
            environment,
            None,
            ctypes.byref(si),
            ctypes.byref(pi),
        )
    if h_std:
        kernel32.CloseHandle(h_std)
    if not ok:
        err = ctypes.get_last_error()
        user32.CloseDesktop(hdesk)
        cleanup_temp_dir(tmp_dir)
        raise OSError(f"CreateProcessW failed: err={err}")

    birth = process_birth_time(int(pi.hProcess), is_handle=True)
    kernel32.CloseHandle(pi.hThread)
    return {
        "pid": int(pi.dwProcessId),
        "h_proc": int(pi.hProcess),
        "h_desk": int(hdesk),
        "birth": birth,
        "tmp_dir": str(tmp_dir),
        "broke_away": broke_away,
    }


def spawn_detached_desktop_host(
    argv: Sequence[str],
    *,
    desktop_name: str,
    log_path: str | None = None,
) -> tuple[int, int, int]:
    """Start a persistent hidden-desktop Blender process (caller manages lifetime).

    Returns (pid, hProcess, hDesktop). Caller must close handles after process exits.
    """
    info = spawn_detached_desktop_host_ex(argv, desktop_name=desktop_name, log_path=log_path)
    return int(info["pid"]), int(info["h_proc"]), int(info["h_desk"])
