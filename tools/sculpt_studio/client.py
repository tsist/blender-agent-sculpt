"""blenderctl.ps1 sculpt studio ...  Local, offline, single-writer transport."""
import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from common import (ACTIONS, HERE, ROOT, PathLocks, atomic_json, availability, code, key, label, need,
                    read_json, receipt, state, validate_file)


def parse():
    p = argparse.ArgumentParser(allow_abbrev=False, description="0.5.1 · 隔离常驻雕刻。先用 open 绑定源和物体，"
                                "每笔用独立 --id，commit 后 wait 核实，丢回执先查 receipt。")
    p.add_argument("--blender", required=True)
    p.add_argument("--jobs-dir", type=Path, default=ROOT/"runtime"/"sculpt-studio")
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--session", required=True, type=label)
    p.add_argument("--id", type=label, help="持久请求号，建议提交前指定。receipt 时为待查号")
    p.add_argument("--manifest", type=Path, help="UTF-8 JSON，open 输入、query 条件或改形步骤")
    p.add_argument("--version", help="当前版本，改形及提交必填")
    p.add_argument("--signature", help="替换、撤回或提交所需预演签名")
    p.add_argument("--idle", type=int, default=900, help="后台闲置秒数，默认 900")
    p.add_argument("--verify-seconds", type=int, help="仅 open 可设每批独立验证期限，默认 300 秒")
    p.add_argument("--once", action="store_true", help="降级，按相同校验独立运行一次并释放")
    a = p.parse_args()
    need(10 <= a.idle <= 86400 and 1 <= a.timeout <= 3600, "Idle or timeout out of range")
    need(a.verify_seconds is None or (a.action == "open" and 2 <= a.verify_seconds <= 3600),
         "Use --verify-seconds 2..3600 on open only")
    need((a.action in ("open","preview","replace","drop") or not a.manifest or a.action == "query")
         and (a.manifest or a.action not in ("open","preview","replace","drop")), "Unexpected or missing manifest")
    if a.action in ("preview","replace","drop","commit"):
        need(a.version, "Missing --version")
    if a.action in ("replace","drop","commit"):
        need(a.signature, "Missing --signature")
    return a


def launch(a, folder, rid, token):
    cmd = [a.blender, "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
           "--threads", "1", "--python-exit-code", "23", "--python", str(HERE/"host.py"), "--",
           str(folder), rid, token, str(a.idle), "once" if a.once else "resident"]
    with (folder/(rid+".log")).open("xb") as log:
        return subprocess.Popen(cmd, cwd=folder, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)


def run(a):
    rid = a.id or uuid.uuid4().hex
    folder = a.jobs_dir.resolve()/("studio-"+a.session)
    path = folder/"ledger.json"
    if a.action in ("receipt","status"):
        s = state(folder)
        if a.action == "receipt":
            need(a.id, "receipt requires --id")
            result = receipt(s, rid)
            if not result:
                return dict(ok=False, id=rid, registered=(folder/"queue"/(rid+".json")).exists(),
                            current=availability(s), error="No final receipt. Check pending and resume before retry.")
            return result
        current = availability(s)
        if current["host"]:
            try:
                with PathLocks([folder/"writer"]):
                    current["host"] = None
                    current["interrupted"] = True
            except Exception:
                pass
        if current["invalid_reason"]:
            return dict(ok=False, current=current, error=current["invalid_reason"])
        return dict(ok=True, current=current, directory=str(folder), history=list(s["receipts"])[-10:])
    start = time.monotonic()
    body = {}
    if a.manifest:
        need(a.manifest.stat().st_size <= 12 << 20, "Manifest exceeds 12 MiB")
        body = read_json(a.manifest)
        need(isinstance(body, dict), "Expected an object")
    with PathLocks([folder/"sender"]):
        if a.action == "open":
            need({"source","object"} <= body.keys() <= {"source","object","mode","query"}
                 and body.get("mode","query") == "query" and isinstance(body["object"], str), "Bad open manifest")
            validate_file(body["source"])
            folder.mkdir(parents=True, exist_ok=False)
            (folder/"queue").mkdir()
            (folder/"results").mkdir()
            cid = code()
            atomic_json(path, dict(good=body["source"], object=body["object"], code=cid, host=None,
                                   directory=str(folder), verify_seconds=a.verify_seconds or 300,
                                   version=key([str(folder),body["source"],body["object"],cid]),
                                   draft=None, pending=None, receipts={}))
        s = state(folder)
        op = dict(id=rid, action=a.action, version=a.version, signature=a.signature, body=body,
                  backend="once" if a.once else "resident")
        ticket = folder/"queue"/(rid+".json")
        if ticket.exists():
            need(key(read_json(ticket)["op"]) == key(op), "Request ID already used with another payload")
            result = receipt(s, rid)
            need(result, "Unresolved request. Inspect receipt, then resume using a fresh ID.")
            return result
        need(rid not in s["receipts"], "Ticket missing for existing ID. Query receipt first.")
        need(s["code"] == code(), "Implementation changed. Use the matching client or start a new session.")
        boot = a.action in ("open","resume") or a.once
        if boot:
            with PathLocks([folder/"writer"]):
                token = uuid.uuid4().hex
        else:
            need(s["host"], "No resident. Inspect receipt and use resume or --once.")
            token = s["host"]["token"]
        atomic_json(ticket, dict(op=op, token=token, time=time.time()))
        child = launch(a, folder, rid, token) if boot else None
        while time.monotonic()-start < a.timeout:
            s = state(folder)
            result = receipt(s, rid)
            if result:
                if a.once or a.action == "close":
                    while state(folder)["host"] and time.monotonic()-start < a.timeout:
                        time.sleep(.025)
                    result = receipt(state(folder), rid)
                return dict(result, elapsed_s=time.monotonic()-start)
            if child and child.poll() is not None:
                if rid in state(folder)["receipts"]:
                    continue
                raise ValueError(f"Host exited. Check {folder/(rid+'.log')} and receipt before resume.")
            if not child:
                try:
                    with PathLocks([folder/"writer"]):
                        if rid not in state(folder)["receipts"]:
                            raise ValueError("Resident stopped. Check receipt and resume.")
                except ValueError:
                    raise
                except Exception:
                    pass
            time.sleep(.035)
        return dict(ok=False, id=rid, error="Timeout. Query receipt; do not resubmit.")


if __name__ == "__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse()
    try:
        answer = run(args)
    except Exception as exc:
        answer = dict(ok=False, id=args.id, error=str(exc))
    print(json.dumps(answer, ensure_ascii=False, allow_nan=False))
    sys.exit(0 if answer["ok"] else 4)
