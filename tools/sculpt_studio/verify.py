"""One independent read-only verification attempt, bound to the prepared operation."""
import sys
import time
import traceback
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUILD, atomic_json, code, key, need, read_json, state
from exit_policy import registered
from agent_sculpt_batch.cold import verify
from fit_job_win import identity
from agent_sculpt_workflow_addon import core
from sculpt_studio.inspection import exposed

if __name__ == "__main__":
    folder, output, expected, implementation, log = sys.argv[sys.argv.index("--")+1:]
    attempt = Path(output).stem
    pid, birth = identity()
    admitted = False
    try:
        # The job exists before the writer can know its native birth time.
        # No preflight/candidate access is allowed in that short launch window.
        end = time.monotonic()+1.
        while True:
            session = state(Path(folder).parent)
            p = session["pending"]
            if registered(p, attempt, pid, birth, expected):
                break
            need(p and p.get("launching") == attempt and time.monotonic() < end,
                 "Unregistered verification attempt")
            time.sleep(.01)
        need(session["code"] == implementation and Path(folder).name == "batch-"+p["id"],
             "Wrong batch or implementation")
        admitted = True
        pre = read_json(Path(folder)/"batch-preflight.json")
        need(key(pre) == expected and implementation == code() and pre["build"] == BUILD,
             "Verification context changed")
        result = verify(Path(folder))
        if pre.get("observation"):
            alt = pre["observation"]
            result["observed"] = exposed(core.target(pre["object"]), alt["name"],
                                         result["evaluated"], pre["expected"])
            need(result["observed"] == alt["after"], "Exposed geometry differs on cold open")
        need(code() == implementation, "Implementation changed during cold open")
        atomic_json(output, dict(result, prepared=expected, attempt=attempt, birth=birth,
                                 completed=time.time()))
        with open(log, "a", encoding="utf8") as f:
            print("verified", pid, attempt, file=f)
    except Exception as error:
        # An unregistered process cannot author a receipt, even a negative one.
        if admitted:
            atomic_json(output, dict(ok=False, pid=pid, birth=birth, attempt=attempt,
                                     reason=str(error)))
        with open(log, "a", encoding="utf8") as f:
            traceback.print_exc(file=f)
        raise
