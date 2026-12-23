# SPDX-License-Identifier: GPL-3.0-or-later
"""Hot isolated-desktop session manager (start / status / stop / list / submit)."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import desktop_runner


DEFAULT_SESSIONS_ROOT = Path(__file__).resolve().parents[2] / "runtime" / "blenderctl" / "preview-sessions"
WORKER_SCRIPT = THIS_DIR / "viewport_worker.py"


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _pid_alive(pid: int, birth: int | None = None) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False
    from ctypes import wintypes

    _, kernel32 = desktop_runner._win_apis()
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return False
    try:
        if birth is not None:
            actual = desktop_runner.process_birth_time(int(h), is_handle=True)
            if actual is None or int(actual) != int(birth):
                return False
        code = wintypes.DWORD(0)
        if not kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
            return False
        return int(code.value) == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(h)


def _terminate_pid(pid: int, birth: int | None = None) -> bool:
    if pid <= 0 or os.name != "nt":
        return False
    _, kernel32 = desktop_runner._win_apis()
    # Include QUERY_LIMITED_INFORMATION so we can verify birth before terminating.
    h = kernel32.OpenProcess(0x0001 | 0x00100000 | 0x1000, False, int(pid))
    if not h:
        return False
    try:
        if birth is not None:
            actual = desktop_runner.process_birth_time(int(h), is_handle=True)
            if actual is None or int(actual) != int(birth):
                return False
        kernel32.TerminateProcess(h, 15)
        kernel32.WaitForSingleObject(h, 5000)
        return True
    finally:
        kernel32.CloseHandle(h)


def _supervisor_main(session_dir: Path) -> None:
    """Tiny detached supervisor holding the Win32 HDESK handle until Blender exits."""
    if os.name != "nt":
        raise RuntimeError("Hot isolated-desktop sessions require Windows")
    from ctypes import wintypes

    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8-sig"))
    blender = meta["blender"]
    idle_timeout = float(meta["idle_timeout"])
    cell_size = int(meta.get("window_size", 640))
    desk_name = meta["desktop"]
    log_path = str(session_dir / "blender.log")

    is_sculpt = meta.get("workspace") == "sculpt"
    worker = THIS_DIR.parent / "sculpt_studio" / "viewport_host.py" if is_sculpt else WORKER_SCRIPT
    argv = [
        blender,
        "--factory-startup",
        *(["--disable-autoexec", "--threads", "1"] if is_sculpt else []),
        "-noaudio",
        "-p",
        "0",
        "0",
        str(cell_size),
        str(cell_size),
        "--python",
        str(worker),
        "--",
        "--session-dir",
        str(session_dir),
        "--idle-timeout",
        str(idle_timeout),
    ]

    info = desktop_runner.spawn_detached_desktop_host_ex(
        argv, desktop_name=desk_name, log_path=log_path
    )
    pid = int(info["pid"])
    h_proc = int(info["h_proc"])
    h_desk = int(info["h_desk"])
    tmp_dir = str(info["tmp_dir"])
    meta["blender_pid"] = pid
    meta["blender_birth"] = info["birth"]
    meta["supervisor_pid"] = os.getpid()
    meta["supervisor_birth"] = desktop_runner.process_birth_time(os.getpid())
    meta["blender_broke_away"] = bool(info["broke_away"])
    meta["tmp_dir"] = tmp_dir
    meta["state"] = "running"
    _atomic_json(session_dir / "session.json", meta)

    user32, kernel32 = desktop_runner._win_apis()
    try:
        kernel32.WaitForSingleObject(wintypes.HANDLE(h_proc), 0xFFFFFFFF)
    finally:
        kernel32.CloseHandle(wintypes.HANDLE(h_proc))
        user32.CloseDesktop(wintypes.HANDLE(h_desk))
        desktop_runner.cleanup_temp_dir(tmp_dir)
        meta["state"] = "stopped"
        meta["stopped_at"] = time.time()
        _atomic_json(session_dir / "session.json", meta)


def start_session(
    blender: str,
    *,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    idle_timeout: float = 180.0,
    window_size: int = 640,
    preload_file: str | None = None,
    startup_timeout: float = 25.0,
    workspace: str = "preview",
) -> dict[str, Any]:
    """Launch a new isolated-desktop hot preview session and wait until ready."""
    if workspace not in ("preview","sculpt"):
        raise ValueError("Unknown desktop workspace")
    sessions_root.mkdir(parents=True, exist_ok=True)
    session_id = f"vp-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    session_dir = sessions_root / session_id
    session_dir.mkdir(parents=True, exist_ok=False)
    (session_dir / "requests").mkdir()
    (session_dir / "responses").mkdir()

    parent_job = desktop_runner.probe_parent_job_limits()
    desk_name = f"BlenderPreviewHot_{session_id}"
    meta = {
        "workspace": workspace,
        "session_id": session_id,
        "directory": str(session_dir),
        "blender": str(Path(blender).resolve()),
        "desktop": desk_name,
        "idle_timeout": float(idle_timeout),
        "window_size": int(window_size),
        "created_at": time.time(),
        "state": "starting",
        "parent_job": parent_job,
    }
    _atomic_json(session_dir / "session.json", meta)

    # Spawn detached supervisor using the same Python interpreter.
    # Prefer breaking out of caller Job Objects so short CLI invocations do not kill the session.
    DETACHED_PROCESS = 0x00000008
    CREATE_NO_WINDOW = 0x08000000
    CREATE_NEW_PROCESS_GROUP = 0x00000200
    CREATE_BREAKAWAY_FROM_JOB = 0x01000000
    sup_argv = [sys.executable, "-B", str(Path(__file__).resolve()), "--supervise", str(session_dir)]
    base_flags = DETACHED_PROCESS | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    supervisor_broke_away = True
    try:
        sup_proc = subprocess.Popen(
            sup_argv,
            creationflags=base_flags | CREATE_BREAKAWAY_FROM_JOB if os.name == "nt" else 0,
            close_fds=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 5:
            raise
        supervisor_broke_away = False
        sup_proc = subprocess.Popen(
            sup_argv,
            creationflags=base_flags,
            close_fds=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    job_isolated = (not parent_job["in_job"]) or (not parent_job["kill_on_close"]) or supervisor_broke_away
    job_warning = (
        None
        if job_isolated
        else "外层命令环境禁止脱离 Job Object（KILL_ON_JOB_CLOSE），短命令退出时会回收隔离视口；请在常驻后台进程中保活直到 close"
    )
    sup_birth = desktop_runner.process_birth_time(int(sup_proc._handle), is_handle=True) if os.name == "nt" else None

    # Wait for daemon_status.json == ready
    deadline = time.monotonic() + startup_timeout
    status_file = session_dir / "daemon_status.json"
    while time.monotonic() < deadline:
        if status_file.is_file():
            try:
                st = json.loads(status_file.read_text(encoding="utf-8-sig"))
                if st.get("phase") == "ready":
                    cur_meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8-sig"))
                    cur_meta.setdefault("supervisor_pid", sup_proc.pid)
                    if sup_birth is not None:
                        cur_meta.setdefault("supervisor_birth", sup_birth)
                    cur_meta["supervisor_broke_away"] = supervisor_broke_away
                    cur_meta["job_isolated"] = job_isolated
                    if job_warning:
                        cur_meta["job_warning"] = job_warning
                    _atomic_json(session_dir / "session.json", cur_meta)
                    out = {**cur_meta, "daemon_status": st}
                    if preload_file:
                        # Warm-load is deferred to first capture or done via no-op; record hint
                        out["preload_hint"] = str(Path(preload_file).resolve())
                    return out
            except Exception:
                pass
        time.sleep(0.1)

    stop_session(session_id, sessions_root=sessions_root)
    raise TimeoutError(f"Hot preview session {session_id} did not become ready within {startup_timeout}s")


def get_session_status(session_id: str, *, sessions_root: Path = DEFAULT_SESSIONS_ROOT) -> dict[str, Any]:
    session_dir = sessions_root / session_id
    meta_file = session_dir / "session.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"Unknown preview session: {session_id}")
    meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
    b_pid = int(meta.get("blender_pid") or 0)
    b_birth = meta.get("blender_birth")
    alive = _pid_alive(b_pid, b_birth)
    status_file = session_dir / "daemon_status.json"
    daemon_status = None
    if status_file.is_file():
        try:
            daemon_status = json.loads(status_file.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    return {
        **meta,
        "alive": alive,
        "daemon_status": daemon_status,
    }


def list_sessions(*, sessions_root: Path = DEFAULT_SESSIONS_ROOT) -> list[dict[str, Any]]:
    if not sessions_root.is_dir():
        return []
    rows = []
    for entry in sorted(sessions_root.iterdir()):
        if entry.is_dir() and (entry / "session.json").is_file():
            try:
                rows.append(get_session_status(entry.name, sessions_root=sessions_root))
            except Exception:
                pass
    return rows


def stop_session(session_id: str, *, sessions_root: Path = DEFAULT_SESSIONS_ROOT, timeout: float = 8.0) -> dict[str, Any]:
    session_dir = sessions_root / session_id
    meta_file = session_dir / "session.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"Unknown preview session: {session_id}")
    meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
    b_pid = int(meta.get("blender_pid") or 0)
    b_birth = meta.get("blender_birth")
    s_pid = int(meta.get("supervisor_pid") or 0)
    s_birth = meta.get("supervisor_birth")

    if _pid_alive(b_pid, b_birth):
        (session_dir / "stop.request").write_text("stop", encoding="utf-8")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and _pid_alive(b_pid, b_birth):
            time.sleep(0.1)
        if _pid_alive(b_pid, b_birth):
            _terminate_pid(b_pid, b_birth)

    # Give supervisor a moment to close desktop handle, delete blender-tmp-* and mark stopped.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and _pid_alive(s_pid, s_birth):
        time.sleep(0.05)

    # Fallback cleanup if supervisor exited abnormally before running its finally block.
    if not _pid_alive(b_pid, b_birth) and not _pid_alive(s_pid, s_birth):
        desktop_runner.cleanup_temp_dir(meta.get("tmp_dir"))
        cur = json.loads(meta_file.read_text(encoding="utf-8-sig"))
        if cur.get("state") != "stopped":
            cur["state"] = "stopped"
            cur["stopped_at"] = time.time()
            _atomic_json(meta_file, cur)

    return get_session_status(session_id, sessions_root=sessions_root)


def submit_to_session(
    session_id: str,
    spec: dict[str, Any],
    *,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    timeout: float = 90.0,
) -> dict[str, Any]:
    st = get_session_status(session_id, sessions_root=sessions_root)
    if not st["alive"]:
        raise RuntimeError(f"Preview session {session_id} is not running (state={st.get('state')})")

    session_dir = Path(st["directory"])
    req_id = f"req-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
    req_file = session_dir / "requests" / f"{req_id}.json"
    res_file = session_dir / "responses" / f"{req_id}.json"

    _atomic_json(req_file, spec)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if res_file.is_file():
            try:
                payload = json.loads(res_file.read_text(encoding="utf-8-sig"))
                try:
                    res_file.unlink()
                except OSError:
                    pass
                return payload
            except Exception:
                pass
        if not _pid_alive(int(st.get("blender_pid") or 0), st.get("blender_birth")):
            raise RuntimeError(f"Preview session {session_id} exited unexpectedly while processing {req_id}")
        time.sleep(0.08)
    raise TimeoutError(f"Preview session {session_id} timed out after {timeout}s on request {req_id}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--supervise":
        _supervisor_main(Path(sys.argv[2]))
