"""Agent Sculpt batch v0.2.0. Keep the frozen v0.1.0 fingerprint independent."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from protocol import Failure, ROOT, SCHEMA, digest, read_json
from exchange_contract import descriptor
if sys.platform == "linux":
    from linux_file_guard import LinuxFileGuard

    class FileGuard(LinuxFileGuard):
        @property
        def size(self):
            self.check()
            return os.fstat(self.handle).st_size

else:
    from filesystem import FileGuard
from node_contract import FILE
from scene_contract import validate

COMMAND = "sculpt.batch"
MAX_BLEND = 4096 << 20
MAX_RECORD = 256 << 20
MAX_MANIFEST = 12 << 20
LINUX_MODES = ("query", "preview", "apply", "replay", "undo")
MODES = {
    "query": (set(), {"query"}),
    "preview": ({"recipe"}, set()),
    "apply": ({"recipe", "signature"}, set()),
    "replay": ({"history"}, set()),
    "undo": ({"history"}, {"omit"}),
}


def _require(ok, message, code="CONFLICT"):
    if not ok:
        raise Failure(code, message)


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise Failure("INVALID_REQUEST", "Expected finite UTF-8 JSON") from exc


def _name(value):
    return (isinstance(value, str) and bool(value.strip())
            and not re.search(r"[\x00-\x1f\x7f]", value))


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def normalize(params, command):
    """Validate only the envelope. The Blender-side parser owns shape parameters."""
    def check(condition, detail):
        _require(condition, detail, "INVALID_REQUEST")

    check(command == COMMAND and isinstance(params, dict) and set(params) == {"manifest"},
          "Expected a sculpt.batch manifest")
    m = params["manifest"]
    check(isinstance(m, dict) and isinstance(m.get("mode"), str) and m["mode"] in MODES,
          "Expected mode query, preview, apply, replay or undo")
    required, optional = MODES[m["mode"]]
    fields = required | {"mode", "source", "object"}
    check(fields <= set(m) <= fields | optional, "Missing or unknown fields for " + m["mode"])
    check(_name(m["object"]), "Expected a nonempty object name")
    for key in ("query", "recipe"):
        if key in m:
            check(isinstance(m[key], dict), key + " must be a JSON object")
    if "signature" in m:
        check(_sha(m["signature"]), "Expected a lowercase SHA-256 preview signature")
    if "omit" in m:
        names = m["omit"]
        check(isinstance(names, list) and names and all(map(_name, names))
              and len(names) == len(set(names)), "Expected distinct nonempty control names")
    check(len(_canonical(m)) <= MAX_MANIFEST, "Batch request exceeds 12 MiB")
    for key, limit in (("source", MAX_BLEND), ("history", MAX_RECORD)):
        if key not in m:
            continue
        item = m[key]
        validate(item, FILE)
        check(_name(item["file"]) and _sha(item["expected_sha256"]), "Invalid file descriptor")
        path = Path(item["file"])
        check(path.suffix.lower() == ".blend" if key == "source" else path.name == "batch-report.json",
              "Expected .blend source or original batch-report.json history")
        descriptor(item, limit)
    return params


def _files():
    cli = Path(__file__).resolve().parent
    for folder in ("agent_sculpt_batch", "agent_sculpt_workflow_addon"):
        yield from sorted((cli.parent / folder).rglob("*.py"))
    # Bind the entire stand-alone launcher, including its cold verifier.
    yield from sorted(cli.glob("*.py"))
    yield cli.parent / "agent_sculpt_workflow_addon" / "blender_manifest.toml"
    yield cli.parent / "viewport_preview" / "desktop_runner.py"
    yield cli.parent / "sculpt_studio" / "exit_policy.py"
    yield ROOT / "blenderctl.ps1"


def implementation():
    """Same identity in supervisor, worker, and cold verifier. Paths are project-relative."""
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in _files()}
    return hashlib.sha256(_canonical(hashes)).hexdigest()


def launch_binding(request):
    return {"batch_implementation_sha256": implementation(),
            "batch_request_sha256": hashlib.sha256(_canonical(request)).hexdigest()}


def _guard(path, guards, checkpoint, limit=MAX_RECORD, expected=None):
    path = Path(path)
    _require(path.is_file(), "Missing batch file: " + str(path))
    guard = guards.enter_context(FileGuard(path))
    _require(guard.size <= limit, "Batch file exceeds byte limit: " + str(path), "UNSUPPORTED")
    actual = guard.sha256(checkpoint)
    _require(expected is None or actual == expected, "Batch file changed: " + str(path))
    return actual


def _bound_json(path, guards, checkpoint, expected=None):
    sha = _guard(path, guards, checkpoint, expected=expected)
    doc = read_json(path, expected_sha256=sha)
    _require(isinstance(doc, dict), "Expected a JSON object in " + str(path))
    return doc


def _local(item, expected):
    validate(item, FILE)
    _require(Path(item["file"]) == expected and _sha(item["expected_sha256"]),
             "Unexpected path or fingerprint for " + expected.name)
    return item["expected_sha256"]


def _report(job, manifest, data, guards, checkpoint):
    report = job / "batch-report.json"
    doc = _bound_json(report, guards, checkpoint, _local(data.get("report"), report))
    _require(type(doc.get("version")) is int and doc["version"] == 1 and doc.get("action") == "batch"
             and doc.get("implementation_sha256") == implementation()
             and all(k in doc and _canonical(doc[k]) == _canonical(v) for k, v in manifest.items()),
             "Batch report, manifest or implementation mismatch")
    result = doc.get("result")
    _require(isinstance(result, dict), "Missing batch result")
    if manifest["mode"] in ("query", "preview"):
        _require("candidate" not in result and "candidate" not in data
                 and not any(os.path.lexists(job / n) for n in ("unverified.blend", "batch-candidate.blend")),
                 "Read-only operation unexpectedly produced a candidate")
        return None
    candidate = data.get("candidate")
    sha = _local(candidate, job / "batch-candidate.blend")
    _require(result.get("candidate") == candidate and result.get("cold_open") is True
             and data.get("cold_open") is True, "Candidate lacks a matching cold reopen")
    cold = job / "batch-cold.json"
    evidence = _bound_json(cold, guards, checkpoint, _local(result.get("cold_report"), cold))
    _require(evidence.get("ok") is True and evidence.get("action") == "batch"
             and evidence.get("sha256") == sha, "Cold receipt does not match batch candidate")
    return sha


def _history(m, guards, checkpoint):
    link = m["history"]
    folder = Path(link["file"]).parent
    original = _bound_json(folder / "request.json", guards, checkpoint)
    final = _bound_json(folder / "result.json", guards, checkpoint)
    launch = _bound_json(folder / "launch.json", guards, checkpoint)
    _require(original.get("schema_version") == SCHEMA and original.get("command") == COMMAND
             and all(launch.get(k) == v for k, v in launch_binding(original).items()),
             "History requires the original request and same implementation")
    prior = normalize(original.get("params"), COMMAND)["manifest"]
    _require(prior["mode"] == "apply" and prior["source"] == m["source"]
             and prior["object"] == m["object"], "History must be an apply for this source and object")
    data = final.get("data")
    _require(final.get("ok") is True and final.get("command") == COMMAND
             and final.get("job_id") == folder.name and isinstance(data, dict)
             and data.get("report") == link, "History is not a successful original batch job")
    sha = _report(folder, prior, data, guards, checkpoint)
    _guard(folder / "batch-candidate.blend", guards, checkpoint, MAX_BLEND, sha)
    return {str(folder / n): digest(folder / n, checkpoint) for n in
            ("request.json", "result.json", "launch.json", "batch-report.json", "batch-cold.json")
            } | {str(folder / "batch-candidate.blend"): sha}


def protect_inputs(request, launch, job, guards, checkpoint):
    """Pin the actual code, request, source and historical evidence until acceptance."""
    m = normalize(request["params"], request["command"])["manifest"]
    for name, value in (("request.json", request), ("launch.json", launch)):
        _require(_canonical(_bound_json(job / name, guards, checkpoint)) == _canonical(value),
                 "Batch job metadata changed: " + name)
    for path in _files():
        guards.enter_context(FileGuard(path))
    _require(all(launch.get(k) == v for k, v in launch_binding(request).items()),
             "Batch request or implementation changed while queued")
    source = m["source"]
    inputs = {source["file"]: _guard(source["file"], guards, checkpoint, MAX_BLEND,
                                      source["expected_sha256"])}
    if "history" in m:
        inputs.update(_history(m, guards, checkpoint))
    return inputs


def accept(request, launch, job, data, guards, checkpoint):
    """Publish only the bytes validated by cold reopen, never replacing another file."""
    _require(isinstance(data, dict) and launch["batch_implementation_sha256"] == implementation(),
             "Invalid batch result or implementation changed")
    sha = _report(job, request["params"]["manifest"], data, guards, checkpoint)
    if sha is None:
        return
    linux = sys.platform == "linux"
    with FileGuard(job / "unverified.blend", renameable=not linux) as pending:
        _require(0 < pending.size <= MAX_BLEND and pending.sha256(checkpoint) == sha,
                 "Pending batch file and cold fingerprint differ")
        checkpoint()
        if linux:
            from linux_publish import publish
            publish(job, pending, sha, checkpoint)
        else:
            pending.rename_new(job / "batch-candidate.blend")
