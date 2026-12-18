"""Shared disk contract. The only mutable authority is the atomic session ledger."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "blenderctl"), str(HERE.parent)]
from protocol import atomic_json, digest, read_json, ROOT
from filesystem import FileGuard, PathLocks, read_shared_bytes
from batch_contract import implementation

BUILD = "02f0899d78e3"
ACTIONS = "open resume query preview replace drop commit wait status receipt close".split()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def code():
    return key([implementation(), digest(HERE.parent/"blenderctl"/"fit_job_win.py"),
                {p.name: digest(p) for p in HERE.glob("*.py")}])


def label(value):
    need(isinstance(value, str) and re.fullmatch("[a-z0-9][a-z0-9_-]{0,47}", value)
         and not (Path(value).is_reserved() if sys.version_info < (3, 13) else os.path.isreserved(value)),
         "Use a short lowercase ASCII session or request name")
    return value


def read(path):
    return json.loads(read_shared_bytes(path))


def state(folder):
    return read(folder / "ledger.json")


def desc(path):
    return {"file": str(path), "expected_sha256": digest(path)}


def validate_file(item):
    path = Path(item["file"])
    need(path.is_absolute() and path.suffix.lower() == ".blend" and path.is_file(),
         "Missing absolute .blend source")
    with FileGuard(path) as guard:
        need(guard.size <= 4096 << 20 and guard.sha256() == item["expected_sha256"],
             "External change: open a new session from the re-read file")


def view(s):
    pending = s["pending"]
    draft = s["draft"]
    return dict(version=pending["version"] if pending else s["version"], good=s["good"],
                pending=pending["id"] if pending else None, last_commit=s.get("last_commit"),
                draft=draft["signature"] if draft else None, object=s["object"],
                host=s.get("host"), build=BUILD, implementation=s["code"])


def invalid_reason(s):
    """A historical receipt is not a lease on today's input or implementation."""
    try:
        validate_file(s["good"])
        need(s["code"] == code(), "Implementation changed. Reopen from a checked source.")
        p = s["pending"]
        if p and p.get("sha"):
            directory = Path(s["directory"])/("batch-"+label(p["id"]))
            validate_file(dict(file=str(directory/"unverified.blend"), expected_sha256=p["sha"]))
    except Exception as exc:
        return str(exc)
    return None


def availability(s):
    current = view(s)
    error = invalid_reason(s)
    current.update(usable=not error, can_commit=bool(not error and current["draft"] and
                   not current["pending"]), invalid_reason=error)
    if error:
        current["draft"] = None
        last = current.get("last_commit")
        if last and last.get("candidate"):
            current["last_commit"] = historical(last, error)
    return current


def historical(result, reason):
    """Preserve the audit result without handing back an actionable bad candidate."""
    result = dict(result, usable=False, stale=True, is_current=False, invalid_reason=reason,
                  historical_ok=result.get("ok"), ok=False, error=reason)
    if result.get("candidate"):
        result["historical_candidate"] = result.pop("candidate")
    return result


def receipt(s, rid):
    row = s["receipts"].get(rid)
    if row is None:
        return None
    ref = row["response"]
    if Path(ref["file"]).is_file():
        result = read_json(ref["file"], expected_sha256=ref["expected_sha256"])
    else:
        result = dict(row["summary"], recovered_receipt=True)
    current = availability(s)
    answer = {**result, **row.get("verdict", {}), "current": current}
    reason = current["invalid_reason"]
    if result.get("action") in ("query", "preview", "drop", "replace"):
        if not reason and result.get("input_version") != current["version"]:
            reason = "Input version no longer current"
        if not reason and result.get("signature") and result["signature"] != current["draft"]:
            reason = "Draft no longer current"
        if not reason and not answer["ok"]:
            reason = answer.get("error", "Operation failed")
        ready = result.get("ready", False)
        answer.update(stale=bool(reason), invalid_reason=reason, historical_ok=result["ok"],
                      usable=not reason, can_commit=bool(ready and not reason and current["can_commit"]))
        if "ready" in result:
            answer.update(historical_ready=ready, ready=bool(ready and not reason))
    elif answer.get("candidate") or (answer.get("last_commit") or {}).get("candidate"):
        saved = answer if answer.get("candidate") else answer["last_commit"]
        try:
            validate_file(saved["candidate"])
        except Exception as exc:
            reason = str(exc)
        if reason:
            if saved is not answer:
                answer["last_commit"] = historical(saved, reason)
            return historical(answer, reason)
        # An older approved file can still be read without being the current edit base.
        answer.update(usable=True, stale=False, invalid_reason=None, historical_ok=answer["ok"],
                      is_current=saved["candidate"] == current["good"])
    return answer
