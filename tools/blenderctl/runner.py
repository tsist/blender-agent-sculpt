"""Run one pinned local operation. Never use caller-supplied script paths as commands."""
from contextlib import ExitStack
import os
import signal
import subprocess
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protocol import Failure, ROOT, SCHEMA, atomic_json, digest, envelope, read_json, timeout_value
import batch_contract as batch
import sculpt_contract as sculpt
from filesystem import FileGuard
from reviews import protect

SAMPLER = ROOT / "skills" / "blender-agent-sculpt" / "scripts" / "sample_sheet.py"


def check(condition, message):
    if not condition:
        raise Failure("CONFLICT", message)


def normalize(params, command):
    if command == batch.COMMAND:
        return batch.normalize(params, command)
    if command == "extension.run":
        # Backwards-compatible wire format, restricted to a single bundled reader.
        # The declared script path is never imported, executed or added to sys.path.
        m = params["manifest"]
        check(isinstance(m, dict) and set(m) == {"script", "trust", "params", "outputs"}
              and m["trust"] == "execute_local_python_without_sandbox"
              and m["outputs"] == ["output-spacing.json"]
              and isinstance(m["params"], dict), "Expected a sheet sampler request")
        check(m["script"]["expected_sha256"] == digest(SAMPLER)
              and Path(m["script"]["file"]).name == SAMPLER.name, "Only the bundled sheet sampler is supported")
        src = m["params"]["source"]
        check(Path(src["file"]).suffix.lower() == ".blend", "Expected a .blend file")
        from exchange_contract import descriptor
        descriptor(src, batch.MAX_BLEND)
        return params
    return sculpt.normalize(params, command)


def run_blender(job, blender, checkpoint, deadline, request_hash):
    cmd = [blender, "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
           "--threads", "1", "--python-exit-code", "23", "--python", HERE / "worker.py",
           "--", job, request_hash]
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    temp = job / "tmp"
    temp.mkdir()
    env.update(BLENDER_EXE=str(blender), BLENDER_AGENT_SCULPT_ROOT=str(ROOT),
               TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp))
    if sys.platform == "linux":
        return run_linux(job, cmd, env, checkpoint, deadline)
    from fit_job_win import Tree
    from exit_policy import exit_unix, process_exit
    with Tree(cmd, job, env) as proc:
        heartbeat = 0.
        while proc.poll(75) is None:
            checkpoint()
            now = time.monotonic()
            if now >= heartbeat:
                atomic_json(job / "status.json", dict(state="running", pid=proc.pid, heartbeat_at=time.time()))
                heartbeat = now + 2
        result, end = process_exit(proc)
        atomic_json(job / "exit.json", dict(pid=proc.pid, birth=proc.birth, exit_100ns=end,
                                            returncode=result, deadline=deadline))
        check(exit_unix(end) <= deadline, "Worker exited too late")
        if result != 0:
            failure = job / "worker-error.json"
            reason = read_json(failure) if failure.is_file() else {}
            raise Failure(reason.get("code", "WORKER_FAILED"),
                          reason.get("message", f"Blender exited with code {result}"))
    return read_json(job / "worker.json")


def run_linux(job, cmd, env, checkpoint, deadline):
    """Bound and reap one background Blender; do not use Windows process identity."""
    with (job / "worker.log").open("xb") as log:
        with subprocess.Popen(cmd, cwd=job, env=env, start_new_session=True,
                              stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as proc:
            try:
                heartbeat = 0.0
                while True:
                    checkpoint()
                    try:
                        rc = proc.wait(timeout=0.075)
                        break
                    except subprocess.TimeoutExpired:
                        now = time.monotonic()
                        if now >= heartbeat:
                            atomic_json(job / "status.json", dict(
                                state="running", pid=proc.pid, heartbeat_at=time.time()))
                            heartbeat = now + 2
                observed = time.time()
                check(observed <= deadline, "Worker exit was not observed before the deadline")
                checkpoint()
                atomic_json(job / "exit.json", dict(
                    pid=proc.pid, observed_at=observed, returncode=rc, deadline=deadline))
                if rc != 0:
                    failure = job / "worker-error.json"
                    reason = read_json(failure) if failure.is_file() else {}
                    raise Failure(reason.get("code", "WORKER_FAILED"),
                                  reason.get("message", f"Blender exited with code {rc}"))
                return read_json(job / "worker.json")
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()


def perform(job, blender, stamp, request, launch, guards):
    command = request["command"]
    params = normalize(request["params"], command)
    check(request["schema_version"] == SCHEMA and launch_binding_ok(request, launch), "Stale request")
    deadline = launch["submitted"] + timeout_value(launch["timeout"])
    if sys.platform == "linux" and (command != batch.COMMAND
                                     or params["manifest"]["mode"] not in ("query", "preview", "apply")):
        raise Failure("UNSUPPORTED", "Linux sculpt supports query, preview and signed apply only")

    def checkpoint():
        if sys.platform == "linux":
            from linux_file_guard import check_all_guards
            check_all_guards()
        if (job / "cancel").exists():
            raise Failure("CANCELLED", "Cancellation requested")
        if time.time() > deadline:
            raise Failure("TIMEOUT", "Job timed out")

    checkpoint()
    request_hash = digest(job / "request.json")
    if command == batch.COMMAND:
        inputs = batch.protect_inputs(request, launch, job, guards, checkpoint)
    else:
        for name, h in (("request.json", request_hash), ("launch.json", stamp)):
            check(guards.enter_context(FileGuard(job / name)).sha256(checkpoint) == h, "Job metadata changed")
        for path in batch._files():
            guards.enter_context(FileGuard(path))
        if command == "extension.run":
            m = params["manifest"]
            src = m["params"]["source"]
            protect(src, guards, checkpoint, max_bytes=batch.MAX_BLEND)
            check(guards.enter_context(FileGuard(SAMPLER)).sha256(checkpoint) == m["script"]["expected_sha256"],
                  "Sheet sampler changed")
            inputs = {src["file"]: src["expected_sha256"]}
        else:
            inputs = sculpt.protect_inputs(request, guards, checkpoint)
    check(digest(job / "launch.json") == stamp and read_json(job / "request.json") == request
          and launch_binding_ok(request, launch), "Launch changed before startup")
    checkpoint()
    data = run_blender(job, blender, checkpoint, deadline, request_hash)
    check(isinstance(data, dict) and launch_binding_ok(request, launch), "Implementation changed")
    for name, original in inputs.items():
        check(digest(name, checkpoint) == original, "Input changed during operation")
    checkpoint()
    if command == batch.COMMAND:
        batch.accept(request, launch, job, data, guards, checkpoint)
    elif command == "extension.run":
        output = job / "output-spacing.json"
        check(data["outputs"] == [dict(file=str(output), sha256=digest(output))]
              and data["result"]["unchanged"] and data["script_sha256_observed"] == digest(SAMPLER),
              "Inconsistent sheet sample")
    else:
        desc = data["report"]
        action = command.split(".")[1]
        check(Path(desc["file"]) == job / ("sculpt-" + action + ".json"), "Unexpected report path")
        doc = read_json(desc["file"], expected_sha256=desc["expected_sha256"])
        check(doc["action"] == action and doc["implementation_sha256"] == sculpt.implementation(action),
              "Unexpected report implementation")
        if action == "pinpoint":
            check(doc["schema"] == "blender.view-mark/1" and doc["request"] == params["manifest"]
                  and doc["status"]["edit_authorized"] is False
                  and all(data.get(k) == v for k, v in doc["status"].items()),
                  "Unexpected view-mark receipt")
            for key, filename in (("echo_image", "echo.png"), ("selection_image", "selection.png")):
                if key in doc or key in data:
                    path = job / filename
                    check(doc[key] == data[key] == dict(file=str(path), expected_sha256=digest(path)),
                          "Unexpected view-mark overlay")
        else:
            check(all(doc.get(k) == v for k, v in params["manifest"].items()), "Unexpected report contents")
        if action in {"edit", "redo", "pose", "repair", "migrate"}:
            sculpt.accept_candidate(request, job, data, checkpoint)
        else:
            check("candidate" not in data and not (job / "unverified.blend").exists(),
                  "Unexpected write from read-only request")
    data["input_hashes"] = inputs
    return data


def launch_binding_ok(request, launch):
    return all(launch.get(k) == v for k, v in batch.launch_binding(request).items())


def supervise(job, blender, stamp):
    sys.path.insert(0, str(HERE.parent / "sculpt_studio"))
    command = None
    info = dict(job_directory=str(job))
    try:
        request = read_json(job / "request.json")
        launch = read_json(job / "launch.json", expected_sha256=stamp)
        command = request["command"]
        with ExitStack() as guards:
            data = perform(job, blender, stamp, request, launch, guards)
            for name in ("report", "candidate"):
                if name in data:
                    path = Path(data[name]["file"])
                    info[path.name] = str(path)
            answer = envelope(command, job.name, data, artifacts=info)
    except Exception as exc:
        error = dict(code=getattr(exc, "code", "WORKER_FAILED"), message=str(exc))
        answer = envelope(command, job.name, error=error, artifacts=info)
    atomic_json(job / "result.json", answer)
    return answer


if __name__ == "__main__":
    _, directory, exe, fingerprint = sys.argv
    supervise(Path(directory), Path(exe), fingerprint)
