"""One explicit, single-target session on the Blender main thread.

Only a locally initiated capture can save a copy. The only parsed response is
from the corresponding fixed CLI job. A timer never applies or removes a layer.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import time
import uuid

import bpy

from . import core, handoff, identity, projection
from . import live_files as io
from .live_files import check


def _run(args, out):
    exe = Path(os.environ["ProgramFiles"])/"PowerShell"/"7"/"pwsh.exe"
    check(exe.is_file(), "找不到本机 PowerShell 7")
    env = os.environ.copy()
    env["BLENDER_EXE"] = bpy.app.binary_path
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    with out.open("xb") as stdout, out.with_suffix(".log").open("xb") as stderr:
        return subprocess.Popen([str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-File",
                str(io.ROOT/"blenderctl.ps1"), *map(str,args)], cwd=io.ROOT, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW, env=env)


def _read_item(item):
    path = Path(item["file"])
    check(path.is_absolute() and io.descriptor(path) == item, "交接证据已变动")
    result = io.read(path)
    check(io.sha(path) == item["expected_sha256"], "读取时证据改变")
    return result


def _existing(path):
    return (path.is_file() and not path.is_symlink() and path.resolve() == path)


def _can_mark():
    check(bpy.ops.ed.undo_push.poll(), "当前状态不能记录撤销步骤，请在物体模式重试")


def _mark(message):
    # RNA changes from a timer or nested operator need an explicit checkpoint.
    # Only capture an applied or reverted scene, never a temporary preview.
    check(bpy.ops.ed.undo_push(message=message) == {"FINISHED"} and bpy.data.is_dirty,
          "未能标记未保存的改动，请手动另存并核对")


class Job:
    """Supervise exactly one blenderctl job. No generic scripts or console input."""
    def __init__(self, folder, kind, manifest):
        action = "capture" if kind == "capture" else "handoff"
        self.folder = folder
        self.kind = kind
        self.command = "sculpt."+action
        self.manifest = manifest
        self.jobs = folder/"jobs"
        self.limit = 230 if action == "capture" else 5400
        self.key = kind+"-"+uuid.uuid4().hex[:12]
        self.input = folder/(self.key+"-input.json")
        self.output = folder/(self.key+"-launch.json")
        self.job = None
        self.cancelled = False
        self.start = time.monotonic()
        self.read_deadline = None
        io.publish(self.input, manifest)
        self.process = _run(["--jobs-dir",self.jobs,"--timeout",self.limit,"--async",
                             "sculpt",action,"--manifest",self.input], self.output)

    def launched(self):
        if self.job:
            return True
        code = self.process.poll()
        if code is None:
            check(time.monotonic()-self.start < 60, "公共入口启动超时")
            return False
        reply = io.read(self.output)
        check(code == 0 and reply.get("ok") and reply.get("command") == "job.submit" and
              re.fullmatch("[a-f0-9]{32}",reply.get("job_id","")),
              str((reply.get("error") or {}).get("message", "工作进程启动失败")))
        folder = self.jobs/reply["job_id"]
        check(folder.resolve() == folder and reply["artifacts"]["job_directory"] == str(folder),
              "后台作业路径不匹配")
        self.job = folder
        return True

    def result(self):
        # On Windows a newly published JSON file can still carry a short
        # sharing lock. Retry the read in a later timer tick, never submit,
        # save, or apply a second time.
        try:
            return self._read_result()
        except PermissionError:
            now = time.monotonic()
            if self.read_deadline is None:
                self.read_deadline = now + 3.
            if now >= self.read_deadline:
                raise
            return None

    def _read_result(self):
        if not self.launched():
            return None
        path = self.job/"result.json"
        if not path.is_file():
            check(time.monotonic()-self.start < self.limit+45, "后台进程未返回结果")
            status = self.job/"status.json"
            if status.is_file() and time.monotonic()-self.start > 40:
                check(time.time()-io.read(status).get("heartbeat_at",0) < 40, "后台进程连接中断")
            return None
        result = io.read(path)
        check(result.get("ok") is True, str((result.get("error") or {}).get("message","后台验证失败")))
        check(result["command"] == self.command and result["job_id"] == self.job.name, "后台作业不匹配")
        data = result["data"]
        key = data["report"]
        check(Path(key["file"]) == self.job/("sculpt-"+data["action"]+".json"), "报告路径不一致")
        report = _read_item(key)
        check(all(report.get(k) == v for k,v in self.manifest.items()) and
              "sculpt."+report["action"] == self.command and report["build"] == io.BUILD,
              "回执与实际请求不一致")
        return data, report

    def cancel(self):
        if self.cancelled:
            return
        self.cancelled = True
        def cancel_when_ready():
            try:
                if not self.launched():
                    return .3
                if not (self.job/"result.json").exists():
                    _run(["--jobs-dir",self.jobs,"job","cancel",self.job.name],
                         self.folder/(self.key+"-cancel.json"))
            except (OSError, KeyError, ValueError, RuntimeError):
                # Results of a cancelled request are never consumed, even if the
                # worker is already gone or the supervisor cannot be reached.
                return None
            return None
        if cancel_when_ready() is not None:
            bpy.app.timers.register(cancel_when_ready, first_interval=.3)


class Live:
    def __init__(self, obj):
        io.check_host()
        check(not bpy.app.background, "快照须由现场窗口主动交出")
        bpy.context.view_layer.update()
        handoff._safe(obj)
        check(obj.select_get() and bpy.context.view_layer.objects.active == obj, "请先选中目标网格")
        self.obj, self.mesh = obj, obj.data
        self.scene, self.layer = bpy.context.scene, bpy.context.view_layer
        self.window = bpy.context.window
        self.folder_path = bpy.data.filepath
        self.code = io.identity_code()
        self.card = io.issue(obj)
        self.folder = io.path_for(io.BASE/self.card["session_id"])
        self.folder.mkdir(parents=True, exist_ok=False)
        self.phase = "opening"
        self.temporary = None
        self.job = None
        self.approval = None
        self.preview = None
        self.description = ""
        self.offer = None
        self.notices = []
        self.error = ""
        self.capture = None
        self.claimed = False
        self.initial_ambient = handoff._ambient(obj)
        path = self.folder/"session.json"
        io.publish(path, self.card)
        self.begin("capture", dict(session=io.descriptor(path)))

    def note(self, operation, **details):
        row = dict(time=time.time(), operation=operation, phase=self.phase, **details)
        self.notices.append(row)
        try:
            io.publish(self.folder/("event-"+uuid.uuid4().hex+".json"), row)
        except (ValueError, OSError):
            self.error = "本地记录写入失败，请保存工作并核对磁盘空间"

    def begin(self, action, manifest):
        check(not self.job, "已有一项请求在处理")
        check(io.identity_code() == self.code, "插件已改变，请重新加载再交出快照")
        self.invalidate()
        self.error = ""
        self.job = Job(self.folder,action,manifest)
        self.phase = action
        self.note("submitted", request=self.job.key)

    def invalidate(self):
        self.approval = None
        if self.phase == "passed":
            self.phase = "preview"

    def target(self, hidden=False):
        obj = self.obj
        check(self.scene == bpy.context.scene and self.layer == bpy.context.view_layer and
              self.window in bpy.context.window_manager.windows[:] and
              bpy.data.filepath == self.folder_path and io.identity_code() == self.code and
              obj.data == self.mesh and obj.data.users==1 and obj.mode=="OBJECT" and
              obj.name == self.card["source"]["object"] and self.layer.objects.get(obj.name)==obj and
              core.context()==self.card["source"]["context"], "工程、目标、依赖或对象模式改变，请重新交出快照")
        check(io.selection_hash(obj)==self.card["source"]["selection_sha256"], "手动选区已改变，请重新定位")
        if not hidden:
            handoff._safe(obj)
            check(io.source_state(obj) == self.card["source"], "目标或相关数据已有手调，请重算")
        return obj

    def _save_copy(self, file):
        check(not os.path.lexists(file), "已有同名快照")
        flags = dict(filepath=str(file),copy=True,relative_remap=True,compress=True,check_existing=True)
        check(bpy.ops.wm.save_as_mainfile(**flags)=={"FINISHED"} and file.is_file() and
              bpy.data.filepath == self.folder_path, "未能保存独立副本")
        return io.descriptor(file)

    def capture_once(self):
        claim_path = self.folder/"claim.json"
        if self.claimed or not claim_path.is_file():
            return
        self.claimed = True
        claim = io.read(claim_path, 4096)
        ack = dict(claim=claim,ok=False)
        try:
            io.valid(self.folder,self.card)
            check(claim["session"] == self.job.manifest["session"] and
                  re.fullmatch("[0-9a-f]{32}",claim["nonce"]) and type(claim["pid"]) is int and
                  self.job.job is not None, "交接请求不匹配")
            obj = self.target()
            check(obj.select_get() and bpy.context.view_layer.objects.active == obj,
                  "保存前目标已切换")
            ack["source"] = self._save_copy(self.folder/"source.blend")
            self.target()
            io.valid(self.folder,self.card)
            ack["ok"] = True
            self.note("saved_copy", source=ack["source"], dirty=self.card["dirty"])
        except Exception as exc:
            ack["error"] = str(exc)
        io.publish(self.folder/"response.json",ack)

    def _offer(self):
        # An agent can only provide data. The user explicitly requests a read
        # from this session's sole fixed, non-executable manifest path.
        path = self.folder/"return.json"
        check(_existing(path), "请等待本次候选交回")
        m = io.read(path, 12 << 20)
        need = {"source","object","snapshot","location","history","candidate"}
        check(need <= set(m) <= need|{"test"}, "交回清单字段不符")
        check(all(m[k]==self.capture[k] for k in ("source","object","snapshot")),
              "候选不属于刚交出的目标")
        for k in need-{"object"}:
            p = Path(m[k]["file"])
            check(p.is_absolute() and p.is_relative_to(io.ROOT/"runtime") and _existing(p),
                  "请使用本项目的独立作业记录")
        return m

    def receive(self):
        check(self.phase == "ready" and self.capture is not None, "请先完成快照或重新交出")
        self.target()
        self.offer = self._offer()
        self.begin("prepare",dict(self.offer,prepare=True))

    def original(self):
        check(not self.job and self.preview is not None, "没有可切换的候选")
        self.invalidate()
        self.preview.original()
        self.phase = "original"
        self.note("original")

    def _location(self, obj):
        req = _read_item(self.offer["location"])
        expected = req["result"]
        check(expected["footprint"] == self.prepared["footprint"] and
              req["protect"] == self.prepared["protection"], "保护记录已变动")
        for snap in self.prepared["follow"]:
            check(not identity.diff(snap,identity.snapshot(core.target(snap["name"]))), "随动物件已变化，请重算")
        if req["selection"]["kind"] == "image":
            marks = req["selection"]["marks"]
            view = marks["view"]
            check(io.descriptor(view["image"]["file"])==view["image"], "定位图已变动")
            hits = projection.pick(obj,req["source"],marks,_read_item(view["report"]))
            check(hits == expected["image_hits"], "命中位置已改变或被遮挡")
        # Identity and selection are already freshly verified. All other
        # deterministic region inputs are bound by the CLI's full re-location.

    def show(self, settings):
        check(not self.job and self.preview is not None and
              self.phase in {"original","preview","passed","blocked"}, "未取得可用候选")
        self.invalidate()
        if self.preview.status()["state"]=="preview":
            self.preview.original()
        self.phase = "original"
        self._location(self.target())
        self.preview.preview(settings)
        self.phase = "preview"
        self.error = ""
        self.note("shown", settings=settings)

    def verify(self, settings):
        check(not self.job and self.preview is not None and self.phase in {"preview","blocked","passed"},
              "请先预览当前设置")
        self.invalidate()
        check(self._offer()==self.offer, "候选清单更改，需重新交接")
        self.target(hidden=True)
        ticket = self.preview.ticket()
        check(ticket["settings"]==settings, "当前强度还没有预览")
        self.pending_ambient = handoff._ambient(self.obj, self.preview._preview)
        self.begin("verify", dict(self.offer,settings=settings,ticket=ticket))

    def poll(self):
        if not self.job:
            return
        job = self.job
        if job.kind == "capture" and job.launched():
            self.capture_once()
        reply = job.result()
        if reply is None:
            return
        data, report = reply
        self.job = None
        result = report["result"]
        check(not result.get("applied"), "不接受已应用的结果")
        if job.kind == "capture":
            self.target()
            check(result["session_id"]==self.folder.name and result["source_state"]==self.card["source"]
                  and result["gui_pid"]==os.getpid() and result["reopen_pid"]!=os.getpid() and
                  data["cold_open"] and io.descriptor(self.folder/"source.blend")==data["source"],
                  "重新打开的快照与本次交接不一致")
            self.capture = {k:data[k] for k in ("object","source","snapshot")}
            io.publish(self.folder/"captured.json",self.capture)
            self.phase = "ready"
            self.note("independently_reopened", report=data["report"])
            return
        check(self._offer()==self.offer, "复核期间交回的内容改变")
        if job.kind == "prepare":
            obj = self.target()
            check(result["preview_ready"] and not result["passed"] and
                  result["source_state"] == self.card["source"], "候选与现场快照不一致")
            self.prepared = result
            self.description = result["intent"]
            self._location(obj)
            self.preview = handoff.begin(obj, result["before"], result["handoff"],
                    candidate_sha256=self.offer["candidate"]["expected_sha256"],
                    selection_sha256=self.offer["location"]["expected_sha256"])
            self.phase = "original"
            self.note("ready_for_preview", report=data["report"])
            return
        self.target(hidden=True)
        ticket = self.preview.ticket()
        check(ticket == job.manifest["ticket"] and result["verified_values"] == ticket["settings"] and
              self.pending_ambient == handoff._ambient(self.obj,self.preview._preview),
              "复核期间现场或设置已变动，请重新复核")
        self.report = data["report"]
        self.outcome = result
        self.note("checked", report=self.report, reasons=result["reasons"], summary=result["summary"])
        if result["passed"] and not result["reasons"] and result.get("verified_ticket") == ticket["digest"]:
            self.approval = dict(ticket=ticket,ambient=self.pending_ambient,
                                 hashes=data["input_hashes"],after=result["applied_state_sha256"])
            self.phase = "passed"
        else:
            self.phase = "blocked"

    def apply(self, settings, token):
        check(self.phase == "passed" and self.approval and not self.job, "该设置尚未通过复核")
        approval = self.approval
        self.invalidate()
        self.target(hidden=True)
        ticket = self.preview.ticket()
        check(ticket==approval["ticket"] and settings==ticket["settings"] and token==ticket["digest"] and
              self.pending_ambient==handoff._ambient(self.obj,self.preview._preview) and self._offer()==self.offer,
              "复核后现场或强度改变，请重新检查")
        check(_read_item(self.report)["result"]==self.outcome, "复核记录改变")
        check(all(_existing(Path(p)) and io.sha(p)==v for p,v in approval["hashes"].items()),"复核后输入已更改")
        def before_write(obj):
            self.target()
            self._location(obj)
            _can_mark()
        try:
            result = self.preview.apply(ticket,pre_apply=before_write,expected_after=approval["after"])
            self.phase = "applied"
            _mark("应用局部精修图层")
            self.note("applied_in_memory", actual=result, originally_dirty=self.card["dirty"])
        except Exception:
            self.phase = self.preview._state
            self.note("application_stopped", status=self.phase)
            raise

    def undo(self):
        check(not self.job and self.phase=="applied", "没有可安全撤回的应用")
        self.target(hidden=True)
        _can_mark()
        try:
            self.preview.undo()
            self.phase = "undone"
            _mark("撤回局部精修图层")
            self.note("undone")
        except Exception:
            self.phase = self.preview._state
            self.note("undo_stopped", status=self.phase)
            raise

    def cancel(self):
        self.invalidate()
        if self.job:
            job, self.job = self.job, None
            if job.kind=="capture" and not (self.folder/"cancel.json").exists():
                io.publish(self.folder/"cancel.json",dict(cancelled=True))
            job.cancel()
            self.note("cancel_requested",request=job.key)
            self.phase = {"capture":"cancelled","prepare":"ready","verify":"preview"}[job.kind]

    def reject(self):
        check(self.phase != "rollback_unverified", "恢复状态未核实，不能继续交接")
        self.cancel()
        if self.preview and self.preview._state in ("original","preview"):
            try:
                self.preview.reject()
            finally:
                self.phase = self.preview._state
        elif self.phase != "applied":
            self.phase = "rejected"
        self.note("closed")

    def interrupted(self, message):
        self.cancel()
        self.error = str(message)
        if self.preview:
            self.phase = self.preview._state
        elif self.phase=="capture":
            self.phase = "cancelled"
        elif self.phase=="prepare":
            self.phase = "ready"
        self.note("stopped", error=self.error)

    def before_save(self):
        # Remove only a pristine transient clone before a manual save. A user's
        # changed preview is preserved and flagged instead of discarded.
        if self.preview and self.preview._state=="preview":
            self.cancel()
            try:
                self.original()
            finally:
                self.phase = self.preview._state
