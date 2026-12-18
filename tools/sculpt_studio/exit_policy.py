"""The verifier's JSON certifies geometry. Only the owning process can certify exit."""
import ctypes as ct
from ctypes import wintypes as wt

FILETIME_EPOCH = 116444736000000000


def exit_unix(stamp):
    return (stamp - FILETIME_EPOCH) / 10_000_000


def process_exit(tree):
    """Read the *original handle* after stop, before closing it. Never reopen by PID."""
    rc = tree.poll()
    if rc is None or not tree.process:
        raise RuntimeError("No terminated verifier handle")
    get_times = ct.WinDLL("kernel32", use_last_error=True).GetProcessTimes
    pointer = ct.POINTER(ct.c_uint64)
    get_times.argtypes = [wt.HANDLE, pointer, pointer, pointer, pointer]
    get_times.restype = wt.BOOL
    fields = [ct.c_uint64() for _ in range(4)]
    if not get_times(tree.process, *(ct.byref(field) for field in fields)):
        raise ct.WinError(ct.get_last_error())
    birth, end = (field.value for field in fields[:2])
    if birth != tree.birth or not end or end < birth:
        raise RuntimeError("Unconfirmed verifier FILETIME")
    return rc, end


def registered(p, attempt, pid, birth, prepared):
    """A new child may touch the candidate only after its owner was recorded."""
    if not p or not p.get("attempts") or p.get("attempt") != attempt:
        return False
    owner = p.get("verifier")
    return bool(not p.get("launching") and owner and owner == p["attempts"][-1]
                and owner == dict(batch=p["id"], version=p["version"], attempt=attempt,
                                  pid=pid, birth=birth, prepared=prepared))


def checked_exit(p):
    """Bind the exit observation to this attempt, never to another receipt or deadline."""
    owner, stamp = p.get("verifier"), p.get("exit")
    if not owner or not stamp or not p.get("attempts") or owner != p["attempts"][-1]:
        raise ValueError("Verifier exit not recorded")
    if (owner["attempt"] != p["attempt"] or owner["version"] != p["version"]
            or owner["batch"] != p["id"] or stamp.get("deadline") != p["deadline"]
            or any(stamp.get(key) != owner[key]
                   for key in ("attempt", "version", "batch", "pid", "birth", "prepared"))):
        raise ValueError("Verifier exit identity mismatch")
    end = stamp.get("exit_100ns")
    if type(end) is not int or end < owner["birth"]:
        raise ValueError("Invalid verifier exit time")
    if p.get("timed_out") or not exit_unix(end) <= p["deadline"]:
        raise ValueError("Independent verification timed out")
    if type(stamp.get("returncode")) is not int or stamp["returncode"] != 0:
        raise ValueError("Independent Blender returned an error")
    digest = stamp.get("proof_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)):
        raise ValueError("Missing verification receipt at exit")
    return digest
