"""Isolated Blender owner. All transitions, including invalidation, have one writer."""
import os
from pathlib import Path
import sys
import time
import traceback
import uuid
import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BUILD, HERE, FileGuard, PathLocks, atomic_json, code, desc, digest,
                    implementation, key, label, need, read_json, state, validate_file, view)
from editor import Editor
from agent_sculpt_workflow_addon import core
from fit_job_win import Tree, alive, identity
from exit_policy import checked_exit, exit_unix, process_exit


class Unconfirmed(Exception):
    """Leave intent pending. An unknown process must never be replaced or signalled."""


class Session:
    def __init__(self, folder, token, backend):
        self.folder, self.token, self.backend = folder, token, backend
        self.s = state(folder)
        need(bpy.app.version == (5,3,0) and bpy.app.build_hash.decode() == BUILD, "Wrong Blender host")
        need(self.s["code"] == code(), "Implementation changed")
        self.s["host"] = dict(pid=os.getpid(), birth=identity()[1], token=token, backend=backend)
        self.child = self.editor = None
        self.stop = False

    def persist(self):
        atomic_json(self.folder/"ledger.json", self.s)

    def load(self):
        s = self.s
        self.editor = Editor(s["good"], s["object"], s["version"])
        self.editor.restore(s["draft"])

    def record(self, rid, answer):
        path = self.folder/"results"/(rid+".json")
        atomic_json(path, answer)
        summary = {k:v for k,v in answer.items() if k != "steps"}
        self.s["receipts"][rid] = dict(response=desc(path), summary=summary)

    def prepare(self, rid):
        """Intent is durable before Blender is allowed to create a single file."""
        s = self.s
        draft = s["draft"]
        try:
            checks = self.editor.apply(draft)
            job = self.folder/("batch-"+rid)
            job.mkdir()
            pre = dict(pid=os.getpid(), object=s["object"], build=BUILD,
                       implementation_sha256=implementation(), **checks)
            pending = dict(id=rid, pre=pre, base=s["version"], started=time.time(),
                           version=key([s["version"], draft["signature"], rid]), draft=draft,
                           sha=None, attempt=None)
            s.update(pending=pending, draft=None)
            self.persist()
            target = job/"unverified.blend"
            need(not os.path.lexists(target), "Candidate already present")
            original = bpy.data.filepath
            ok = bpy.ops.wm.save_as_mainfile(filepath=str(target), copy=True, relative_remap=True,
                                            check_existing=False, compress=True)
            need(ok == {"FINISHED"} and original == bpy.data.filepath, "Copy failed")
            # The saved identity and original deadline must become durable together.
            pending.update(sha=digest(target), deadline=time.time()+s["verify_seconds"])
            self.persist()
            self.start_check()
            self.editor = Editor(s["good"], s["object"], pending["version"], loaded=True)
        except Exception:
            if s["pending"]:
                # A fully written candidate might exist. Reconcile it on resume.
                self.stop = True
                raise
            self.load()
            raise

    def start_check(self):
        p = self.s["pending"]
        job = self.folder/("batch-"+p["id"])
        src = job/"unverified.blend"
        with FileGuard(src) as f:
            sha = f.sha256()
        need(p.get("sha") == sha, "Pending bytes changed or never recorded")
        need(time.time() < p["deadline"], "Independent verification timed out")
        data = dict(p["pre"], sha256=sha)
        atomic_json(job/"batch-preflight.json", data)
        p["attempt"] = uuid.uuid4().hex
        p["verifier"] = None
        p.pop("exit", None)
        # A launched child is not allowed to read the candidate until it observes
        # its own PID, birth and attempt recorded in the ledger by this writer.
        p["launching"] = p["attempt"]
        self.deadline = time.monotonic()+max(0, p["deadline"]-time.time())
        self.persist()
        out = job/(p["attempt"]+".json")
        log = out.with_suffix(".log")
        log.touch(exist_ok=False)
        cmd = [bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec",
               "--offline-mode", "--threads", "1", "--python-exit-code", "23", "--python",
               str(HERE/"verify.py"), "--", str(job), str(out), key(data), self.s["code"], str(log)]
        # Assign the job at CreateProcess, never by opening a PID after launch.
        self.child = Tree(cmd, job, dict(os.environ))
        p["verifier"] = dict(pid=self.child.pid, birth=self.child.birth, attempt=p["attempt"],
                             prepared=key(data), batch=p["id"], version=p["version"])
        p.setdefault("attempts", []).append(dict(p["verifier"]))
        p.pop("launching")
        self.persist()

    def finish_child(self, p, wait):
        """Return False only for a live, owned, nonblocking wait."""
        child = self.child
        if child is None:
            if not p.get("attempt"):
                return True
            owner = p.get("verifier")
            if (owner is None and p.get("launching") == p["attempt"] and not p.get("exit")
                    and all(row["attempt"] != p["attempt"] for row in p.get("attempts", []))):
                # Never retry, signal, rename or reuse this unregistered attempt.
                # The gated child cannot verify without a durable registration.
                raise ValueError("Verifier registration interrupted. Candidate isolated.")
            if (not owner or owner["attempt"] != p["attempt"] or owner["batch"] != p["id"]
                    or owner["version"] != p["version"]
                    or owner["prepared"] != key(dict(p["pre"], sha256=p["sha"]))):
                raise Unconfirmed("Unconfirmed verifier identity. Preserve pending batch.")
            # A lost host closes the kill-on-close handle. Confirm process exit before
            # reusing any proof or retrying the same bytes. No PID-based termination.
            end = time.monotonic()+5
            while alive(owner["pid"], owner["birth"]) is not False:
                if time.monotonic() >= end:
                    raise Unconfirmed("Verifier exit unconfirmed. Preserve pending batch.")
                time.sleep(.03)
            return True
        try:
            exit_code = child.poll()
            while exit_code is None:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    p["timed_out"] = True
                    self.persist()
                    break
                if not wait:
                    return False
                exit_code = child.poll(max(1, min(250, int(1000*remaining))))
            child.stop()
            returncode, end = process_exit(child)
            child.close()
            self.child = None
        except Exception as exc:
            raise Unconfirmed("Cannot confirm verifier shutdown. Preserve pending batch.") from exc
        # A busy writer may observe an exit well after it happened. Use the actual
        # exit from the process handle, not the polling time or the proof's mtime.
        if exit_unix(end) > p["deadline"]:
            p["timed_out"] = True
        out = self.folder / ("batch-"+p["id"]) / (p["attempt"]+".json")
        p["exit"] = dict(p["verifier"], exit_100ns=end, returncode=returncode,
                         deadline=p["deadline"], proof_sha256=digest(out) if out.is_file() else None)
        # The only point at which an interrupted writer can leave reusable proof.
        # File promotion happens strictly after this durable ledger checkpoint.
        self.persist()
        return True

    def finalize(self, p, job, out):
        cold = read_json(out, expected_sha256=checked_exit(p))
        pre = p["pre"]
        need(cold.get("ok") is True, "Reopen failed: "+str(cold.get("reason")))
        need(p["base"] == self.s["version"] and self.s["code"] == code()
             and cold["attempt"] == p["attempt"] == p["verifier"]["attempt"]
             and cold["pid"] == p["verifier"]["pid"] and cold["birth"] == p["verifier"]["birth"]
             and cold["completed"] <= p["deadline"]
             and cold["prepared"] == key(dict(pre, sha256=p["sha"]))
             and cold["pid"] != pre["pid"] and cold["build"] == BUILD
             and cold["object"] == self.s["object"] and cold["sha256"] == p["sha"]
             and cold["evaluated"] == pre["evaluated"] and not cold["protected_changes"]
             and cold.get("observed") == (pre["observation"]["after"] if pre.get("observation") else None)
             and cold["identity_sha256"] == core.digest(pre["expected"])
             and cold["control_sha256"] == pre["expected"]["hashes"]["position"],
             "Reopen receipt mismatch")
        src, final = job/"unverified.blend", job/"candidate.blend"
        # A crash can occur between the no-replace rename and the ledger write.
        already = final.exists() and not src.exists()
        with FileGuard(self.s["good"]["file"]) as base:
            need(base.sha256() == self.s["good"]["expected_sha256"], "Good version changed")
            with FileGuard(final if already else src, renameable=not already) as f:
                need(f.sha256() == p["sha"], "Candidate changed before acceptance")
                if not already:
                    f.rename_new(final)
                return dict(file=str(final), expected_sha256=p["sha"])

    def settle(self, wait=False):
        s = self.s
        p = s["pending"]
        if not p:
            return
        rid = p["id"]
        job = self.folder/("batch-"+rid)
        out = job/((p["attempt"] or "none")+".json")
        verdict = dict(id=rid, cold_open=False, ok=False, state="rejected")
        try:
            recovering = self.child is None
            if not self.finish_child(p, wait):
                return
            need(not p.get("timed_out"), "Independent verification timed out")
            if recovering and not p.get("exit"):
                # A proof can appear before Blender crashes or Job teardown. Without
                # an observed exit we can only retry the unpromoted bytes in time.
                need(not os.path.lexists(job/"candidate.blend"), "Renamed candidate has no exit proof")
                need(p.get("sha") and p.get("deadline"), "No saved identity and deadline. Candidate isolated.")
                need(time.time() < p["deadline"], "Independent verification timed out")
                self.start_check()
                out = job/(p["attempt"]+".json")
                if not self.finish_child(p, wait):
                    return
            candidate = self.finalize(p, job, out)
            verdict.update(ok=True, state="accepted", candidate=candidate, cold_open=True,
                           cold=dict(file=str(out), expected_sha256=p["exit"]["proof_sha256"]))
        except Unconfirmed:
            self.stop = True
            raise
        except Exception as exc:
            if self.child is not None:
                self.stop = True
                raise Unconfirmed("Verifier active, keep pending") from exc
            verdict["error"] = str(exc)
            if out.exists():
                verdict["cold"] = desc(out)
        if p.get("exit"):
            verdict["exit"] = dict(p["exit"])
        verdict["resolved"] = time.time()
        verdict["started"] = p["started"]
        if rid not in s["receipts"]:
            self.record(rid, dict(id=rid, action="commit", backend=self.backend, recovered=True))
        s["receipts"][rid]["verdict"] = verdict
        verdict["attempts"] = p.get("attempts", [])
        if verdict["ok"]:
            s.update(good=candidate, version=p["version"])
        else:
            verdict["discarded_trial"] = s["draft"]["signature"] if s["draft"] else None
            for rec in s["receipts"].values():
                if rec.get("depends_on") == rid:
                    rec["verdict"] = dict(ok=False, state="invalidated", error="Parent reopen failed")
            s["draft"] = None
            if (p["sha"] is None and p["base"] == s["version"] and not verdict["discarded_trial"]
                    and not any(os.path.lexists(job/name) for name in ("unverified.blend","candidate.blend"))):
                validate_file(s["good"])
                s["draft"] = p["draft"]
                verdict.update(state="not_saved", restored_draft=p["draft"]["signature"])
        s.update(pending=None, last_commit=verdict)
        self.persist()
        if not verdict["ok"] and self.editor:
            self.load()

    def edit(self, op):
        s = self.s
        action, body, draft = op["action"], op["body"], s["draft"]
        if action == "query":
            need(op["version"] in (None, self.editor.version), "Stale query version")
            data = self.editor.query(body)
            path = self.folder/"results"/(op["id"]+".mesh.json")
            atomic_json(path, dict(data, input_version=self.editor.version))
            return dict(report=desc(path), cached=data["cached"])
        need(op["version"] == self.editor.version == view(s)["version"], "Stale input version")
        if action in ("replace","drop","commit"):
            need(draft and draft["signature"] == op["signature"], "Stale or missing draft")
        if action == "commit":
            need(not s["pending"], "Wait for the previous reopen")
            self.prepare(op["id"])
            return dict(state="pending", cold_open=False)
        if action in ("replace","drop"):
            need(set(body) == ({"id","step"} if action=="replace" else {"id"}), "Expected step ID")
            steps = list(draft["body"]["steps"])
            i = [x["id"] for x in steps].index(body["id"])
            if action == "replace":
                need(body["step"]["id"] == body["id"], "Keep the step ID")
                steps[i] = body["step"]
            else:
                steps.pop(i)
            if not steps:
                s["draft"] = None
                self.editor.last = None
                return dict(state="cleared")
            body = dict(draft["body"], steps=steps)
            if action == "drop" and "adapt" in body:
                adapt = body.pop("adapt")
                ids = [sid for sid in adapt["ids"] if sid != op["body"]["id"]]
                if ids:
                    body["adapt"] = dict(adapt, ids=ids)
        else:
            need(action == "preview", "Unknown action")
        info, cached = self.editor.predict(body)
        path = self.folder/"results"/(op["id"]+".assessment.json")
        if cached and draft and draft["signature"] == info["signature"]:
            report = draft["report"]
        else:
            atomic_json(path, dict(info, input_version=self.editor.version))
            report = desc(path)
        if info["ready"]:
            s["draft"] = dict(body=body, version=op["version"], signature=info["signature"], report=report)
        return dict(report=report, cached=cached, steps=info["plan"]["steps"],
                    adjustments=info["plan"].get("adjustments", []),
                    **{k:info.get(k) for k in ("summary","ready","signature","reasons")})

    def process(self, request):
        op = request["op"]
        s = self.s
        action, rid = op["action"], label(op["id"])
        started = time.time()
        reply = dict(id=rid, action=action, backend=self.backend, started=started, ok=True,
                     input_version=view(s)["version"])
        parent = s["pending"]["id"] if s["pending"] else None
        try:
            need(request["token"] == self.token, "Orphaned request. Recheck state.")
            if action == "close":
                self.stop = True
            need(code() == s["code"], "Implementation changed")
            validate_file(s["good"])
            if action in ("open","resume"):
                reply.update(object=s["object"], bounds=self.editor.snapshot["world_bounds_mm"],
                             blocked=[], recovered=action=="resume")
            elif action in ("wait","close"):
                self.stop = action == "close"
                self.settle(True)
                reply["last_commit"] = s.get("last_commit")
                if action == "wait" and s.get("last_commit"):
                    reply["ok"] = s["last_commit"]["ok"]
            else:
                reply.update(self.edit(op))
            if self.backend == "once" and s["pending"]:
                self.record(rid, dict(reply, finished=time.time()))
                self.settle(True)
        except Exception as exc:
            traceback.print_exc()
            reply.update(ok=False, error=str(exc))
            if hasattr(exc, "retained") and hasattr(exc, "blocked"):
                reply.update(retained=exc.retained, blocked=exc.blocked,
                             adjustments=exc.adjustments, ready=False)
            if s["pending"] and rid == s["pending"]["id"]:
                self.stop = True
        reply["finished"] = time.time()
        if rid not in s["receipts"]:
            self.record(rid, reply)
        if parent and action in ("preview","replace","drop","query"):
            s["receipts"][rid]["depends_on"] = parent
        self.persist()

    def run(self, rid, idle):
        folder = self.folder
        try:
            self.settle(True)
            self.load()
            self.process(read_json(folder/"queue"/(rid+".json")))
            if self.backend == "once":
                return
            last = time.monotonic()
            while not self.stop:
                self.settle()
                queue = [x for x in (folder/"queue").glob("*.json") if x.stem not in self.s["receipts"]]
                for path in sorted(queue, key=lambda x:x.stat().st_mtime_ns):
                    if self.s["pending"]:
                        self.settle()
                    req = read_json(path)
                    need(req["op"]["id"] == path.stem, "Queue ID mismatch")
                    self.process(req)
                    last = time.monotonic()
                    if self.stop:
                        break
                if time.monotonic()-last >= idle:
                    self.settle(True)
                    break
                time.sleep(.04)
        finally:
            if self.child is not None:
                try:
                    self.child.stop()
                finally:
                    self.child.close()
            self.s["host"] = None
            self.persist()


if __name__ == "__main__":
    directory, rid, token, idle, backend = sys.argv[sys.argv.index("--")+1:]
    folder = Path(directory)
    with PathLocks([folder/"writer"]):
        Session(folder, token, backend).run(label(rid), int(idle))
