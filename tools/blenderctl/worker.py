"""Fixed Blender entry point, isolated from the interactive scene."""
from pathlib import Path
import runpy
import sys
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bpy
from protocol import Failure, atomic_json, digest, read_json
from runner import SAMPLER, check, normalize
from sculpt_actions import SCULPT_COMMANDS


def execute(job, checksum):
    if not bpy.app.background or bpy.app.version != (5, 3, 0) or bpy.app.build_hash != b"02f0899d78e3":
        raise Failure("UNSUPPORTED", "Requires the Blender 5.3.0 build 02f0899d78e3")
    req = read_json(job / "request.json", expected_sha256=checksum)
    command = req["command"]
    params = normalize(req["params"], command)
    if command == "sculpt.batch":
        from agent_sculpt_batch.workflow import run
    elif command in SCULPT_COMMANDS:
        from sculpt_workflow import run
    elif command == "extension.run":
        check(__debug__, "The sheet sampler requires enabled checks")
        # The supervisor holds a file lock on this specific packaged module.
        values = runpy.run_path(str(SAMPLER), init_globals={
            "parameters": params["manifest"]["params"], "job_directory": str(job)})
        result = job / "output-spacing.json"
        return dict(script_sha256_observed=digest(SAMPLER), result=values["result"],
                    outputs=[dict(file=str(result), sha256=digest(result))])
    else:
        raise Failure("UNSUPPORTED", "Unknown sculpt action")
    return run(command, params, job)


if __name__ == "__main__":
    path, expected = sys.argv[sys.argv.index("--") + 1:]
    directory = Path(path)
    try:
        atomic_json(directory / "worker.json", execute(directory, expected))
    except Exception as exc:
        atomic_json(directory / "worker-error.json",
                    dict(code=getattr(exc, "code", "WORKER_FAILED"), message=str(exc)))
        with (directory / "traceback.log").open("x", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise
