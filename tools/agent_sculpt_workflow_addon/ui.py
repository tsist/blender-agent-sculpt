"""The panel owns a single explicit handoff. Registration starts no timer or service."""
import bpy
from bpy.props import (PointerProperty, StringProperty, IntProperty, FloatProperty, BoolProperty,
                       CollectionProperty, EnumProperty)
from bpy.types import Operator, Panel, PropertyGroup

from . import core, live_session

_current = None
_PHASE = {
    "opening":"准备交出", "capture":"正在保存并重开独立副本", "ready":"快照已核对，等待候选",
    "prepare":"正在重开候选并核对旧数据", "original":"当前显示原版",
    "preview":"当前显示隔离预览", "verify":"正在按面板数值重新检查",
    "passed":"当前预览已通过复核", "blocked":"仅供预览，未通过复核",
    "applied":"已应用到内存，工程尚未另存", "undone":"本次新增层已撤回",
    "cancelled":"已取消交接", "rejected":"已拒绝候选，保留原版",
    "conflict":"检测到手调或共享，已停止交接", "rolled_back":"写入失败，原版已核对",
    "rollback_unverified":"恢复未核实，请停止操作并保留副本",
}
_TERMINAL = {"undone","cancelled","rejected","conflict","rolled_back"}


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _state():
    return bpy.context.window_manager.agent_sculpt_state


def _values():
    return {item.name:dict(enabled=item.enabled, strength=float(item.strength)) for item in _state().layers}


def _changed(self, context):
    if _current:
        _current.invalidate()
    _redraw()


def _owner_exists(work):
    try:
        return work.window in bpy.context.window_manager.windows[:]
    except (ReferenceError, RuntimeError):
        return False


def _stop_live(*, explicit=False):
    global _current
    if _current:
        try:
            _current.reject()
        except Exception as exc:
            if explicit:
                raise
            _current.interrupted(exc)
        _current = None
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    for hooks, fn in _HOOKS:
        if fn in hooks:
            hooks.remove(fn)


def _leaving(*_):
    _stop_live()


def _before_save(*_):
    if _current:
        try:
            _current.before_save()
        except Exception as exc:
            _current.interrupted(exc)
        _redraw()


_HOOKS = [(bpy.app.handlers.load_pre, _leaving), (bpy.app.handlers.undo_pre, _leaving),
          (bpy.app.handlers.redo_pre, _leaving), (bpy.app.handlers.save_pre, _before_save)]


def _listen():
    for hooks, fn in _HOOKS:
        if fn not in hooks:
            hooks.append(fn)
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=.15)


def _poll():
    work = _current
    if not work or not work.job:
        return None
    try:
        job = work.job
        if not _owner_exists(work):
            raise ValueError("交接窗口已关闭")
        with bpy.context.temp_override(window=work.window):
            work.poll()
            if work.job:
                return .35
            if job.kind=="prepare":
                _state().layers.clear()
                for row in work.prepared["handoff"]:
                    item = _state().layers.add()
                    item.name = row["name"]
                    item.enabled = not row.get("muted",False)
                    item.strength = row.get("value",1.)
            if job.kind=="verify" and job.manifest["settings"]!=_values():
                work.invalidate()
                work.phase = "preview"
                work.error = "复核时发生调节，需要重新预览"
    except Exception as exc:
        work.interrupted(exc)
    _redraw()
    return None


class ASW_Layer(PropertyGroup):
    enabled: BoolProperty(name="启用", default=True, update=_changed)
    strength: FloatProperty(name="强度", min=0., max=1., default=1., precision=3, update=_changed)


class ASW_State(PropertyGroup):
    status: StringProperty(default="请先选定网格，检查共享数据和当前选区")
    owner: StringProperty()
    signature: StringProperty()
    warnings: StringProperty()
    selected: IntProperty()
    count: IntProperty()
    layers: CollectionProperty(type=ASW_Layer, options={"SKIP_SAVE"})


class ASW_OT_inspect(Operator):
    bl_idname = "agent_sculpt.inspect"
    bl_label = "核对目标和选区"
    bl_description = "读取当前物体和旧数据依赖。手调后请重新核对"

    @classmethod
    def poll(cls, context):
        return context.object and context.object.type == "MESH" and context.mode == "OBJECT"

    def execute(self, context):
        state = _state()
        state.signature = ""
        try:
            info = core.snapshot(context.object)
        except ValueError as exc:
            state.status = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        values = info["identity"]
        state.owner = values["name"]
        state.signature = core.digest(values)
        state.count = values["vertices"]
        state.selected = info["selected_count"]
        state.warnings = "、".join(values["risks"]) or "未发现已知结构风险"
        state.status = "已核对，手调后需重查"
        return {"FINISHED"}


class ASW_OT_live(Operator):
    bl_idname = "agent_sculpt.live"
    bl_label = "交接局部修改"
    bl_description = "仅处理当前交接。预览、取消、复核均不会应用修改"
    action: EnumProperty(items=[
        ("capture","交出工作副本","保留未保存手调，保存到项目独立目录"),
        ("receive","读取交回","核对同一快照与候选的实际储存内容"),
        ("copy","复制交接目录","把本次目录路径复制到剪贴板"),
        ("preview","预览当前设置","显示独立副本，调节后请重新预览"),
        ("original","原版","移除未修改的临时预览，显示原版"),
        ("check","复核当前设置","在后台复算几何、保护和指定姿态接触"),
        ("cancel","取消请求","请求停止后台任务，丢弃过时结果"),
        ("reject","结束交接","拒绝预览，不改原版"),
        ("undo","撤回新增层","只在已应用内容未被再编辑时撤回本次新增层"),
    ])

    def execute(self, context):
        global _current
        op = self.action
        try:
            if op=="capture":
                from . import workbench
                if workbench._current is not None:
                    raise ValueError("请先结束多尺度雕刻")
                if _current and _current.phase not in _TERMINAL:
                    raise ValueError("请先结束当前交接")
                _stop_live()
                _state().layers.clear()
                _current = live_session.Live(context.object)
                _listen()
            elif op=="reject" and _current and not _owner_exists(_current):
                _stop_live(explicit=True)
            elif not _current or context.window != _current.window:
                raise ValueError("请在交出快照的窗口操作")
            elif op=="copy":
                context.window_manager.clipboard = str(_current.folder)
            elif op=="receive":
                _current.receive()
                _listen()
            elif op=="preview":
                _current.show(_values())
            elif op=="original":
                _current.original()
            elif op=="check":
                _current.verify(_values())
                _listen()
            elif op=="cancel":
                _current.cancel()
            elif op=="reject":
                _stop_live(explicit=True)
            elif op=="undo":
                _current.undo()
            else:
                raise ValueError("未知操作")
        except Exception as exc:
            if _current and op not in {"capture","copy"}:
                _current.interrupted(exc)
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        finally:
            _redraw()
        return {"FINISHED"}


class ASW_OT_apply(Operator):
    bl_idname = "agent_sculpt.apply"
    bl_label = "确认应用当前预览"
    bl_description = "只在复核仍有效时追加图层。不会替换整个场景或保存原文件"
    token: StringProperty(options={"HIDDEN","SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return bool(_current and _current.phase == "passed" and _current.approval
                    and not _current.job and _current.window == context.window)

    def invoke(self, context, event):
        self.token = _current.approval["ticket"]["digest"]
        return context.window_manager.invoke_props_dialog(self,width=420,confirm_text="追加到当前物体")

    def draw(self, context):
        self.layout.label(text="仅合入本次新增层，原工程不会自动保存",icon="INFO")
        if _current:
            self.layout.label(text=_current.card["source"]["object"],icon="MESH_DATA")
        for layer in _state().layers:
            self.layout.label(text=layer.name+"   "+(f"{layer.strength:.3f}" if layer.enabled else "关闭"))
        if _current and _current.outcome["summary"]["pressure_failures"]:
            self.layout.label(text="超出标定范围的压力姿态仍有失败，请留意",icon="ERROR")

    def execute(self, context):
        try:
            _current.apply(_values(), self.token)
        except Exception as exc:
            if _current:
                _current.interrupted(exc)
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        finally:
            _redraw()
        return {"FINISHED"}


def _button(layout, key, title, icon):
    layout.operator("agent_sculpt.live",text=title,icon=icon).action=key


def _lines(layout, text, width=210):
    # Approximate CJK glyphs for narrow Blender N panels.
    limit = max(15, int(width/(7*bpy.context.preferences.system.ui_scale))-7)
    buf, weight = "", 0
    for c in text[:500]:
        size = 2 if ord(c)>127 else 1
        if buf and weight+size>limit and c not in "，。；、：！？）》」】…,.!?":
            layout.label(text=buf)
            buf,weight = "",0
        buf += c
        weight += size
    if buf:
        layout.label(text=buf)


class ASW_PT_main(Panel):
    bl_label = "旧版交接与复核"
    bl_idname = "ASW_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "雕刻编辑"
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 80

    def draw(self, context):
        from . import workbench
        if workbench._current is not None:
            self.layout.label(text="先结束多尺度雕刻再交接")
            return
        layout, state = self.layout, _state()
        work = _current
        if not work or work.phase in _TERMINAL:
            if work:
                layout.label(text=_PHASE[work.phase],icon="INFO")
                if work.error:
                    _lines(layout,work.error,context.region.width)
            o = context.object
            if not o or o.type != "MESH":
                layout.label(text="选中本次要修改的网格")
                return
            layout.label(text=o.name, icon="MESH_DATA")
            layout.label(text=f"数据用户 {o.data.users}　修改器 {len(o.modifiers)}")
            if context.mode != "OBJECT":
                layout.label(text="完成手动选区后回到物体模式",icon="INFO")
                return
            layout.operator("agent_sculpt.inspect",icon="VIEWZOOM")
            if state.signature and state.owner == o.name:
                box = layout.box()
                box.label(text=f"上次核对　已选 {state.selected} / {state.count}")
                _lines(box,state.warnings,context.region.width)
            row = layout.row()
            row.enabled = o.select_get() and o.data.users==1
            _button(row,"capture","交出独立快照","DUPLICATE")
            layout.label(text="包含未保存手调，原文件不变",icon="LOCKED")
            return
        if not _owner_exists(work):
            layout.label(text="交接窗口已关闭",icon="ERROR")
            if work.phase=="rollback_unverified":
                _lines(layout,work.error or _PHASE[work.phase],context.region.width)
            else:
                _button(layout,"reject","结束失联交接" if work.phase=="applied" else "恢复原版并结束交接","X")
            return
        if context.window!=work.window:
            layout.label(text="请回到原交接窗口",icon="INFO")
            return
        layout.label(text=work.card["source"]["object"],icon="MESH_DATA")
        box = layout.box()
        box.alert = work.phase in {"blocked","rollback_unverified"}
        box.label(text=_PHASE.get(work.phase,work.phase),icon="CHECKMARK" if work.phase=="passed" else "INFO")
        if work.error:
            _lines(box,work.error,context.region.width)
        if work.job:
            _button(layout,"cancel","取消后台请求","CANCEL")
            return
        if work.description:
            _lines(layout,work.description,context.region.width)
        if work.phase=="ready":
            _button(layout,"copy","复制本次交接目录","COPYDOWN")
            _button(layout,"receive","读取已交回候选","IMPORT")
        elif work.phase=="applied":
            _button(layout,"undo","撤回本次新增层","LOOP_BACK")
        elif work.phase in {"original","preview","passed","blocked"}:
            for layer in state.layers:
                layer_box = layout.box()
                layer_box.prop(layer,"enabled",text=layer.name)
                amount = layer_box.row()
                amount.enabled = layer.enabled
                amount.prop(layer,"strength",slider=True)
            pair = layout.row(align=True)
            _button(pair,"original","原版","HIDE_ON")
            _button(pair,"preview","预览当前值","HIDE_OFF")
            row = layout.row()
            row.enabled = work.phase!="original" and _values()==work.preview._settings
            _button(row,"check","重新复核当前值","VIEWZOOM")
            if work.phase in {"passed","blocked"}:
                summary = work.outcome["summary"]
                if summary["regular"]:
                    layout.label(text=f"常规姿态 {summary['regular']} 组 · 压力失败 {summary['pressure_failures']}")
                if work.phase=="blocked":
                    msg = ("接触未消除或出现新穿插" if "contact_regression" in work.outcome["reasons"]
                           else "本次几何或保护检查未通过")
                    layout.label(text=msg,icon="ERROR")
            layout.operator("agent_sculpt.apply",icon="CHECKMARK")
        if work.phase!="rollback_unverified":
            _button(layout,"reject","结束交接" if work.phase=="applied" else "拒绝并结束","X")


_CLASSES = (ASW_Layer, ASW_State, ASW_OT_inspect, ASW_OT_live, ASW_OT_apply, ASW_PT_main)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.agent_sculpt_state = PointerProperty(type=ASW_State, options={"SKIP_SAVE"})


def unregister():
    _stop_live()
    del bpy.types.WindowManager.agent_sculpt_state
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
