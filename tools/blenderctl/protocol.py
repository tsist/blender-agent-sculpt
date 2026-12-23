"""UTF-8 request and atomic response files for the stand-alone distribution."""
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "1.0"
VERSION = "0.7.0"


class Failure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def read_json(path, *, expected_sha256=None):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise Failure("INVALID_REQUEST", f"Duplicate JSON key: {key}")
            out[key] = value
        return out
    try:
        if os.name == "nt":
            from filesystem import read_shared_bytes
            data = read_shared_bytes(path)
        else:
            data = Path(path).read_bytes()
        if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise Failure("CONFLICT", f"JSON file SHA-256 changed: {path}")
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=pairs)
    except FileNotFoundError as exc:
        raise Failure("NOT_FOUND", f"JSON file not found: {path}") from exc
    except (ValueError, UnicodeError) as exc:
        raise Failure("INVALID_REQUEST", f"Invalid UTF-8 JSON: {exc}") from exc


def atomic_json(path, value):
    path = Path(path)
    # Same-directory unique O_EXCL file preserves atomic replacement without
    # inflating a legal Windows destination by its entire basename plus UUID.
    temp = path.with_name("." + uuid.uuid4().hex[:12] + ".tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    # Windows can briefly retain a delete-pending destination while shared
    # readers finish the old JSON generation. Retry only this metadata operation,
    # never a transaction publish or a failed worker. Keep a hard time bound.
    deadline = time.monotonic() + 2.0
    while True:
        try:
            os.replace(temp, path)
            break
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(.015)


def digest(path, checkpoint=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if checkpoint:
                checkpoint()
            h.update(chunk)
    return h.hexdigest()


def timeout_value(value):
    if not math.isfinite(value) or value <= 0 or value > 86400:
        raise Failure("INVALID_REQUEST", "timeout must be finite and in (0, 86400]")
    return value


def envelope(command=None, job_id=None, data=None, error=None, artifacts=None):
    return {"schema_version": SCHEMA, "cli_version": VERSION, "command": command,
            "job_id": job_id, "ok": error is None, "data": data,
            "error": error, "artifacts": artifacts or {}}
