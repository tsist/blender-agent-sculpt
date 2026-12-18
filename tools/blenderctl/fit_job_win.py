"""Windows 10+ job handles for owned fit workers. No process enumeration or PID signalling."""
import ctypes as c
from ctypes import wintypes as w
import os
import subprocess
import time

if os.name != "nt":
    raise ImportError("Windows Job Objects required")
K = c.WinDLL("kernel32", use_last_error=True)
P, D, H, S = c.c_void_p, w.DWORD, w.HANDLE, c.c_size_t

def _fn(name, args, result=w.BOOL):
    fn = getattr(K, name)
    fn.argtypes = args
    fn.restype = result
    return fn

_close = _fn("CloseHandle",[H])
_open = _fn("OpenProcess",[D,w.BOOL,D],H)
_times = _fn("GetProcessTimes",[H,P,P,P,P])
_current = _fn("GetCurrentProcess",[],H)
_wait = _fn("WaitForSingleObject",[H,D],D)
_code = _fn("GetExitCodeProcess",[H,P])
_make = _fn("CreateJobObjectW",[P,w.LPCWSTR],H)
_set = _fn("SetInformationJobObject",[H,D,P,D])
_query = _fn("QueryInformationJobObject",[H,D,P,D,P])
_stop = _fn("TerminateJobObject",[H,D])
_init = _fn("InitializeProcThreadAttributeList",[P,D,D,P])
_update = _fn("UpdateProcThreadAttribute",[P,D,S,P,S,P,P])
_delete = _fn("DeleteProcThreadAttributeList",[P],None)
_spawn = _fn("CreateProcessW",[w.LPCWSTR,w.LPWSTR,P,P,w.BOOL,D,P,w.LPCWSTR,P,P])

class _Basic(c.Structure):
    _fields_ = [("user",c.c_int64),("job",c.c_int64),("flags",D),("low",S),("high",S),
                ("count",D),("affinity",S),("priority",D),("scheduling",D)]

class _Limits(c.Structure):
    _fields_ = [("basic",_Basic),("io",c.c_uint64*6),("memory",S*4)]

class _Accounting(c.Structure):
    _fields_ = [("times",c.c_int64*4),("faults",D),("total",D),("active",D),("terminated",D)]

class _Startup(c.Structure):
    _fields_ = [("cb",D),("reserved",P),("desktop",P),("title",P),("geometry",D*7),
                ("flags",D),("show",w.WORD),("size",w.WORD),("extra",P),
                ("stdin",H),("stdout",H),("stderr",H),("attributes",P)]

class _Info(c.Structure):
    _fields_ = [("process",H),("thread",H),("pid",D),("tid",D)]

def _check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())
    return ok

def _created(handle):
    x = (c.c_uint64*4)()
    _check(_times(handle,*[c.byref(x,8*i) for i in range(4)]))
    return x[0]

def process_stamp(process):
    """Use the child's original Popen handle to avoid PID reuse."""
    return _created(H(int(process._handle)))

def identity():
    return os.getpid(), _created(_current())

def alive(pid, birth):
    """None means access indeterminate. PID reuse never grants ownership."""
    handle = _open(0x00101000,False,pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not handle:
        return False if c.get_last_error()==87 else None
    try:
        if _created(handle)!=birth:
            return False
        result = _wait(handle,0)
        return {0:False,258:True}.get(result)
    except OSError:
        return None
    finally:
        _close(handle)

class Tree:
    """One unnamed non-inheritable job per phase. Atomic membership at CreateProcess."""
    def __init__(self, argv, cwd, env):
        if not argv or not os.path.isabs(argv[0]):
            raise ValueError("absolute trusted executable required")
        command = c.create_unicode_buffer(subprocess.list2cmdline([str(a) for a in argv]))
        if any("\0" in str(a) for a in argv) or any(
                not k or "=" in k or "\0" in k or "\0" in v for k,v in env.items()):
            raise ValueError("invalid process arguments")
        envbuf = c.create_unicode_buffer("\0".join(
            f"{k}={v}" for k,v in sorted(env.items(),key=lambda x:x[0].upper()))+"\0\0")
        self.process = None
        self.job = _check(_make(None,None))
        try:
            limits = _Limits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            _check(_set(self.job,9,c.byref(limits),c.sizeof(limits)))
            size = S()
            _init(None,1,0,c.byref(size))
            if size.value==0:
                raise OSError("unsupported attribute list")
            attr = c.create_string_buffer(size.value)
            _check(_init(attr,1,0,c.byref(size)))
            try:
                owned = H(self.job)
                _check(_update(attr,0,0x0002000d,c.byref(owned),c.sizeof(owned),None,None))
                startup = _Startup()
                startup.cb = c.sizeof(startup)
                startup.flags = 1   # STARTF_USESHOWWINDOW / SW_HIDE
                startup.attributes = c.addressof(attr)
                info = _Info()
                flags = subprocess.CREATE_NO_WINDOW | 0x80000 | 0x400
                _check(_spawn(str(argv[0]),command,None,None,False,flags,envbuf,
                              str(cwd),c.byref(startup),c.byref(info)))
                self.process = info.process
                _close(info.thread)
                self.pid, self.birth = info.pid, _created(info.process)
            finally:
                _delete(attr)
        except BaseException:
            self.close()
            raise

    def active(self):
        info = _Accounting()
        _check(_query(self.job,1,c.byref(info),c.sizeof(info),None))
        return info.active

    def poll(self, milliseconds=0):
        waited = _wait(self.process,milliseconds)
        if waited == 258:
            return None
        _check(waited==0)
        result = D()
        _check(_code(self.process,c.byref(result)))
        return result.value

    def stop(self, seconds=5):
        if self.active():
            _check(_stop(self.job,125))
        end = time.monotonic()+seconds
        # Job accounting can report zero before the process handle is signalled.
        # Do not release a device or file lease in that interval.
        if self.poll(max(0, int(1000 * seconds))) is None:
            raise TimeoutError("unconfirmed worker termination")
        while self.active():
            if time.monotonic()>end:
                raise TimeoutError("unconfirmed termination")
            time.sleep(.03)

    def close(self):
        if self.job:
            _close(self.job)
            self.job = None
        if self.process:
            _close(self.process)
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
