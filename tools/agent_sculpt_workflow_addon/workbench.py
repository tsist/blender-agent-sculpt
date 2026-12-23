"""One explicit in-memory sculpt session. Geometry lives in one relative key.
All staging, history, views and mask changes are local to the active mesh.
"""
import numpy as np
import bpy
from contextlib import contextmanager
import fnmatch
from . import influence, volume
from .influence import _read, _attr

_current = None


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _coords(data):
    return _read(data, "co", np.float32, 3)


def _relative_offsets(obj, exclude=None):
    """Relative shape mix in cage order, before modifiers. Never bake prior edits."""
    keys = obj.data.shape_keys
    if not keys:
        return None
    _require(keys.use_relative and not obj.show_only_shape_key, "请启用相对形态键混合")
    offset = None
    for k in keys.key_blocks:
        if k == keys.reference_key or k.name == exclude or k.mute or k.value == 0:
            continue
        _require(k.relative_key and k.relative_key.name != exclude, "上游形态键依赖本次工作键")
        change = _coords(k.data).astype(float) - _coords(k.relative_key.data)
        change *= k.value
        if k.vertex_group:
            change *= influence._group_values(obj, [k.vertex_group])[:, None]
        if offset is None:
            offset = change
        else:
            offset += change
    return offset


def pick_cage(obj, *, reselect=False):
    """Use the same local surface for the hit and the falloff."""
    _require(_current and _current.obj == obj, "请先在当前网格开始编辑")
    _require(not _current.cut and obj.mode == 'OBJECT', "请先退出截面并返回物体模式")
    _require(not _current.pending, "请先确认或取消试笔")
    _current.guard()
    if reselect:
        _current.clear_selection()
    return _current.mixed(_current.xyz)


def _attr_set(mesh, name, values, kind, domain):
    attr = mesh.attributes.get(name)
    if values is None:
        if attr:
            mesh.attributes.remove(attr)
        return
    if not attr:
        attr = mesh.attributes.new(name, kind, domain)
    _require(attr.name == name and attr.domain == domain and attr.data_type == kind, "属性冲突 " + name)
    attr.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.float32 if kind=="FLOAT" else np.int32))


@contextmanager
def viewport():
    c = bpy.context
    area = c.area if c.area and c.area.type == 'VIEW_3D' else next(
        (a for a in c.screen.areas if a.type == 'VIEW_3D'), None)
    _require(area, "请打开 3D 视图")
    region = next(r for r in area.regions if r.type == 'WINDOW')
    with c.temp_override(area=area, region=region):
        yield area.spaces.active
        area.tag_redraw()


def _blend_mask(values, edges, movable):
    a, b = edges.T
    use = movable[a] & movable[b]
    src = np.r_[a[use], b[use]]
    dst = np.r_[b[use], a[use]]
    degree = np.bincount(src, minlength=len(values))
    total = np.bincount(src, weights=values[dst], minlength=len(values))
    return (total + 2*values)/(degree + 2)


class Work:
    def __init__(self, obj, space):
        _require(obj and obj.type == 'MESH' and obj.mode=='OBJECT', "在物体模式选中网格")
        mesh = obj.data
        _require(not obj.library and not mesh.library and obj.is_editable and mesh.is_editable
                 and mesh.users-int(mesh.use_fake_user)==1 and len(obj.users_scene)==1,
                 "请先在独立副本上隔离共享、链接或跨场景数据")
        _require(not obj.show_only_shape_key, "请关闭仅显示形态键")
        keys = mesh.shape_keys
        _require(not keys or (keys.use_relative and not keys.library and keys.users==1),
                 "仅支持独立相对形态键")
        _require(len(mesh.polygons)>0, "需要可见面")
        self.obj, self.mesh = obj, mesh
        self.space = space
        self.original_view = (space.shading.type, space.shading.color_type, obj.show_wire,
                              obj.show_all_edges, space.overlay.show_overlays)
        self.saved_color = mesh.color_attributes.active_color_name
        self.saved_render = mesh.color_attributes.render_color_index
        self.key_index = obj.active_shape_key_index
        self.created_basis = None
        self.owned = {}
        self.active_group = obj.vertex_groups.active_index
        self.base = _coords(keys.reference_key.data if keys else mesh.vertices)
        self.xyz = self.base
        self.underlay = _relative_offsets(obj)
        self.edges = _read(mesh.edges,'vertices',width=2)
        self.topology = _read(mesh.loops,'vertex_index')
        self.starts = _read(mesh.polygons,'loop_start')
        self.mask = _attr(mesh,'.sculpt_mask','POINT','FLOAT',len(mesh.vertices),np.float32)
        self.sets = _attr(mesh,'.sculpt_face_set','FACE','INT',len(mesh.polygons),np.int32)
        self.hidden = [_read(x,'hide',bool) for x in (mesh.vertices,mesh.edges,mesh.polygons)]
        self.saved = (self.mask,self.sets,self.hidden)
        self.layer = self.tint = self.hide_group = self.hide_mod = None
        self.view_hide_group = self.view_hide_mod = None
        self.view_hidden_verts = None
        self.view_hide_matched = []
        self.view_hide_last_spec = None
        self.inspect_subsurf_saved = None
        self.inspect_flat_saved = None
        self.suspended_inspect = None
        self.suspended_view_hide = False
        self.protected_keys = []
        self.locked_verts = np.zeros(len(self.base), dtype=bool)
        self.rigid_verts = None
        self.rigid_blend = 2
        self._pairs_cache = None
        self.weights = self.pending = self.cut = None
        self.pick_center = None
        self.suspended = None
        self.mirror = True
        self.history, self.future = [], []
        self.label = "雕刻调整"
        self.display = 'solid'

    def pairs(self):
        if self._pairs_cache is None:
            self._pairs_cache = influence._pairs(self.mesh)
        return self._pairs_cache

    def set_protected_keys(self, names, tol=1e-6):
        _require(isinstance(names, (list, tuple)) and all(isinstance(n, str) and n for n in names),
                 "protect_keys 须为非空形态键名称列表")
        tol = float(tol)
        _require(np.isfinite(tol) and tol >= 0., "protect_keys_tol 须为非负数")
        keys = self.mesh.shape_keys
        if not names:
            self.protected_keys = []
            self.locked_verts = np.zeros(len(self.base), dtype=bool)
            return
        _require(keys is not None, "当前网格没有形态键，无法设置 protect_keys")
        locked = np.zeros(len(self.base), dtype=bool)
        dedup = list(dict.fromkeys(names))
        for name in dedup:
            k = keys.key_blocks.get(name)
            _require(k is not None and k != keys.reference_key, "找不到有效的保护形态键 " + name)
            rel = _coords(k.relative_key.data) if k.relative_key else self.base
            diff = np.linalg.norm(_coords(k.data).astype(float) - rel, axis=1)
            if k.vertex_group:
                diff *= influence._group_values(self.obj, [k.vertex_group])
            locked |= diff > tol
        self.protected_keys = dedup
        self.locked_verts = locked

    def set_inspect(self, *, subsurf=None, shade_flat=None):
        o, m = self.obj, self.mesh
        if subsurf is not None:
            _require(type(subsurf) is bool, "subsurf 须使用布尔值")
            if not subsurf:
                if self.inspect_subsurf_saved is None:
                    self.inspect_subsurf_saved = {
                        mod.name: bool(mod.show_viewport)
                        for mod in o.modifiers if mod.type == 'SUBSURF'
                    }
                for name in self.inspect_subsurf_saved:
                    mod = o.modifiers.get(name)
                    if mod:
                        mod.show_viewport = False
            elif self.inspect_subsurf_saved is not None:
                for name, prev in self.inspect_subsurf_saved.items():
                    mod = o.modifiers.get(name)
                    if mod:
                        mod.show_viewport = prev
                self.inspect_subsurf_saved = None
        if shade_flat is not None:
            _require(type(shade_flat) is bool, "shade_flat 须使用布尔值")
            if shade_flat:
                if self.inspect_flat_saved is None:
                    self.inspect_flat_saved = (
                        'sharp_face' in m.attributes,
                        _read(m.polygons, 'use_smooth', bool).copy(),
                    )
                if len(m.polygons):
                    m.polygons.foreach_set('use_smooth', np.zeros(len(m.polygons), dtype=bool))
            elif self.inspect_flat_saved is not None:
                had_sharp_face, saved_smooth = self.inspect_flat_saved
                if len(m.polygons):
                    m.polygons.foreach_set('use_smooth', saved_smooth)
                if not had_sharp_face:
                    sf = m.attributes.get('sharp_face')
                    if sf is not None:
                        m.attributes.remove(sf)
                self.inspect_flat_saved = None
        m.update()
        o.update_tag(refresh={'DATA'})

    def suspend_inspect(self):
        if self.inspect_subsurf_saved is None and self.inspect_flat_saved is None:
            return None
        prev = (self.inspect_subsurf_saved is not None, self.inspect_flat_saved is not None)
        self.set_inspect(subsurf=True, shade_flat=False)
        return prev

    def resume_inspect(self, prev):
        if not prev:
            return
        subsurf_off, flat_on = prev
        self.set_inspect(subsurf=False if subsurf_off else None,
                         shade_flat=True if flat_on else None)

    def _apply_view_hide(self):
        o, m = self.obj, self.mesh
        if self.view_hide_mod:
            mod = o.modifiers.get(self.view_hide_mod)
            if mod:
                o.modifiers.remove(mod)
            self.view_hide_mod = None
            self.owned.pop('view_hide_mod', None)
        if self.view_hide_group:
            g = o.vertex_groups.get(self.view_hide_group)
            if g:
                o.vertex_groups.remove(g)
            self.view_hide_group = None
            self.owned.pop('view_hide_group', None)
            if len(o.vertex_groups):
                o.vertex_groups.active_index = min(self.active_group, len(o.vertex_groups) - 1)
        if self.view_hidden_verts is not None and self.view_hidden_verts.any():
            g = o.vertex_groups.new(name='AS · 观察隐藏')
            self.own('view_hide_group', g)
            g.add(np.flatnonzero(~self.view_hidden_verts).tolist(), 1., 'REPLACE')
            mod = o.modifiers.new('AS · 观察遮挡', 'MASK')
            self.own('view_hide_mod', mod)
            mod.vertex_group = g.name
            mod.show_render = False
            o.modifiers.move(len(o.modifiers) - 1, 0)
        m.update()
        o.update_tag(refresh={'DATA'})

    def clear_view_hide(self, *, keep_memory=False):
        if not keep_memory:
            self.view_hidden_verts = None
            self.view_hide_matched = []
        o, m = self.obj, self.mesh
        if self.view_hide_mod:
            mod = o.modifiers.get(self.view_hide_mod)
            if mod:
                o.modifiers.remove(mod)
            self.view_hide_mod = None
            self.owned.pop('view_hide_mod', None)
        if self.view_hide_group:
            g = o.vertex_groups.get(self.view_hide_group)
            if g:
                o.vertex_groups.remove(g)
            self.view_hide_group = None
            self.owned.pop('view_hide_group', None)
            if len(o.vertex_groups):
                o.vertex_groups.active_index = min(self.active_group, len(o.vertex_groups) - 1)
        m.update()
        o.update_tag(refresh={'DATA'})

    def suspend_view_hide(self):
        if self.view_hide_mod is None and self.view_hide_group is None:
            return False
        self.clear_view_hide(keep_memory=True)
        return True

    def resume_view_hide(self, was_active):
        if was_active and self.view_hidden_verts is not None and self.view_hidden_verts.any():
            self._apply_view_hide()

    def set_view_hide(self, params):
        p = dict(params or {})
        _require(not set(p) - {'op', 'groups', 'patterns', 'threshold'}, "未知的 view_hide 参数")
        op = p.get('op')
        raw_patterns = p.get('groups') if 'groups' in p else p.get('patterns')
        if op is None:
            op = 'set' if raw_patterns is not None else 'clear'
        _require(op in ('set', 'add', 'clear', 'show', 'toggle'), "view_hide 操作无效，可选 set / add / clear / toggle")
        if op in ('clear', 'show'):
            self.clear_view_hide()
            return
        if op == 'toggle':
            if self.view_hidden_verts is not None and self.view_hidden_verts.any():
                self.clear_view_hide()
                return
            _require(self.view_hide_last_spec is not None, "尚无可切换的上次观察隐藏配置")
            p = dict(self.view_hide_last_spec)
            raw_patterns = p.get('groups')
            op = 'set'
        _require(isinstance(raw_patterns, (list, tuple)) and raw_patterns and
                 all(isinstance(x, str) and x for x in raw_patterns),
                 "view_hide 需提供非空顶点组名或通配符列表（如 ['*大臂*']）")
        threshold = float(p.get('threshold', 0.15))
        _require(np.isfinite(threshold) and 0. < threshold <= 1., "threshold 须在 (0, 1] 范围内")
        all_names = [g.name for g in self.obj.vertex_groups
                     if g.name not in (self.hide_group, self.view_hide_group)]
        matched = []
        for pat in raw_patterns:
            if any(ch in pat for ch in '*?['):
                hits = [n for n in all_names if fnmatch.fnmatchcase(n, pat)]
            else:
                hits = [pat] if pat in all_names else []
            matched.extend(hits)
        matched = list(dict.fromkeys(matched))
        _require(matched, "未匹配到任何顶点组，请检查名称或通配符")
        weights = influence._group_values(self.obj, matched, combine=True)
        hv = weights >= threshold
        if op == 'add' and self.view_hidden_verts is not None:
            hv = self.view_hidden_verts | hv
            matched = list(dict.fromkeys([*self.view_hide_matched, *matched]))
        _require(hv.any(), "所选顶点组在当前阈值下没有可隐藏顶点")
        hf = np.logical_or.reduceat(hv[self.topology], self.starts)
        _require(not hf.all(), "view_hide 不能隐藏全部可见表面")
        self.view_hidden_verts = hv
        self.view_hide_matched = matched
        self.view_hide_last_spec = dict(groups=list(raw_patterns), threshold=threshold)
        self._apply_view_hide()

    def _resolve_rigid_mask(self, *, groups=None, face_sets=None, center=None, radius=None,
                            seed_face=None, surface=True, mirror_x=False, threshold=0.5):
        n = len(self.base)
        threshold = float(threshold)
        _require(np.isfinite(threshold) and 0. < threshold <= 1., "threshold 须在 (0, 1] 范围内")
        if groups is not None:
            _require(isinstance(groups, (list, tuple)) and groups and
                     all(isinstance(x, str) and x for x in groups),
                     "刚性跟随顶点组须为非空名称或通配符列表")
            all_names = [g.name for g in self.obj.vertex_groups
                         if g.name not in (self.hide_group, self.view_hide_group)]
            matched = []
            for pat in groups:
                if any(ch in pat for ch in '*?['):
                    hits = [name for name in all_names if fnmatch.fnmatchcase(name, pat)]
                else:
                    hits = [pat] if pat in all_names else []
                matched.extend(hits)
            matched = list(dict.fromkeys(matched))
            _require(matched, "未匹配到任何刚性跟随顶点组，请检查名称或通配符")
            mask = influence._group_values(self.obj, matched, combine=True) >= threshold
            if mirror_x:
                mask = influence.mirror_weights(self.obj, mask.astype(float), pairs=self.pairs()) > 0.
        elif face_sets is not None:
            _require(isinstance(face_sets, (list, tuple)) and face_sets and
                     all(type(x) is int and x >= 0 for x in face_sets),
                     "刚性跟随面组须为非负整数编号列表")
            _require(self.sets is not None and np.isin(face_sets, self.sets).all(),
                     "找不到指定的刚性跟随面组编号")
            surf = influence._Surface(self.obj, False)
            mask = surf.members(np.isin(self.sets, face_sets))
            if mirror_x:
                mask = influence.mirror_weights(self.obj, mask.astype(float), pairs=self.pairs()) > 0.
        elif center is not None or radius is not None or seed_face is not None:
            _require(radius is not None and (center is not None or seed_face is not None),
                     "按范围设置刚性跟随需提供 radius 及 center 或 pick")
            _require(type(surface) is bool, "surface 须为布尔值")
            cage = self.mixed(self.xyz)
            ids = None
            if seed_face is not None:
                _require(type(seed_face) is int and 0 <= seed_face < len(self.starts), "无效起笔面")
                ids = np.asarray(self.mesh.polygons[seed_face].vertices[:])
                if center is None:
                    center = cage[ids].mean(axis=0)
                if mirror_x and surface:
                    mates = self.pairs()[ids]
                    matches = mates[mates >= 0]
                    if matches.size:
                        ids = np.r_[ids, matches]
            f = volume.falloff(cage, self.edges, center, radius, surface=surface, inner=1.0,
                               seed=ids, mirror_volume=bool(mirror_x) and not surface)
            if mirror_x and surface and ids is None:
                f = influence.mirror_weights(self.obj, f, pairs=self.pairs())
            mask = f > 0.
        else:
            _require(self.weights is not None, "请先创建选区或指定刚性跟随范围")
            mask = self.weights >= threshold
        mask = np.asarray(mask, dtype=bool)
        if self.locked_verts.any():
            mask = mask & ~self.locked_verts
        _require(len(mask) == n and mask.any(), "所选刚性跟随范围内没有可用顶点")
        return mask

    def set_rigid(self, params, *, show_view=True):
        p = dict(params or {})
        _require(not set(p) - {'op', 'groups', 'patterns', 'face_sets', 'center', 'radius',
                               'seed_face', 'surface', 'mirror_x', 'threshold', 'blend'},
                 "未知的 rigid 参数")
        if 'blend' in p:
            blend = p['blend']
            _require(type(blend) is int and 0 <= blend <= 12, "blend 须为 0 到 12 的整数环")
            self.rigid_blend = blend
        groups = p.get('groups') if 'groups' in p else p.get('patterns')
        face_sets = p.get('face_sets')
        has_spatial = any(p.get(k) is not None for k in ('center', 'radius', 'seed_face'))
        has_region = groups is not None or face_sets is not None or has_spatial
        op = p.get('op')
        if op is None:
            if not has_region and 'blend' in p and self.rigid_verts is not None and self.weights is None:
                op = 'config'
            else:
                op = 'set'
        _require(op in ('set', 'add', 'clear', 'config'), "rigid 操作无效，可选 set / add / clear / config")
        if op == 'clear':
            self.rigid_verts = None
            if show_view and self.display == 'rigid':
                self.show('solid')
            return
        if op == 'config':
            _require(self.rigid_verts is not None and self.rigid_verts.any(), "尚未设置刚性跟随区域")
            if show_view and self.display == 'rigid':
                self.show('rigid')
            return
        selectors = sum(1 for flag in (groups is not None, face_sets is not None, has_spatial) if flag)
        _require(selectors <= 1, "groups、face_sets 与 center/radius 请只选一种")
        default_mirror = self.mirror if has_spatial else False
        mirror_x = p.get('mirror_x', default_mirror)
        _require(type(mirror_x) is bool, "mirror_x 必须是布尔值")
        mask = self._resolve_rigid_mask(
            groups=groups, face_sets=face_sets, center=p.get('center'), radius=p.get('radius'),
            seed_face=p.get('seed_face'), surface=p.get('surface', False),
            mirror_x=mirror_x, threshold=p.get('threshold', 0.5),
        )
        if op == 'add' and self.rigid_verts is not None:
            mask = self.rigid_verts | mask
        self.rigid_verts = mask
        if show_view:
            self.show('rigid')

    def audit(self, params=None, *, eval_x_sign=None):
        """Strictly read-only live geometry, overlap, midline, symmetry and cage quality check."""
        p = dict(params or {})
        _require(not set(p) - {'tol', 'keys', 'selection_only'}, "未知的 audit 参数")
        tol = float(p.get('tol', 1e-6))
        _require(np.isfinite(tol) and tol >= 0., "tol 须为非负数")
        sel_only = bool(p.get('selection_only', False))
        scale_mm = 1000. * float(getattr(bpy.context.scene.unit_settings, 'scale_length', 1.0))

        delta = self.xyz.astype(np.float64) - self.base.astype(np.float64)
        disp = np.linalg.norm(delta, axis=1)
        changed = disp > tol
        changed_count = int(changed.sum())
        max_disp_mm = float(disp.max() * scale_mm) if len(disp) else 0.

        # Cross-key overlap check against all other non-reference shape keys.
        key_overlaps = {}
        keys = self.mesh.shape_keys
        req_keys = p.get('keys')
        if req_keys is not None:
            _require(isinstance(req_keys, (list, tuple)) and all(isinstance(x, str) and x for x in req_keys),
                     "keys 须为非空形态键名称列表")
        if keys:
            for k in keys.key_blocks:
                if k == keys.reference_key or k.name == self.layer:
                    continue
                if req_keys is not None and k.name not in req_keys:
                    continue
                rel = _coords(k.relative_key.data) if k.relative_key else self.base
                kd = np.linalg.norm(_coords(k.data).astype(float) - rel, axis=1)
                if k.vertex_group:
                    kd *= influence._group_values(self.obj, [k.vertex_group])
                ov = int((changed & (kd > tol)).sum())
                if ov > 0 or (req_keys is not None and k.name in req_keys) or k.name in self.protected_keys:
                    key_overlaps[k.name] = ov

        # Mixed control-cage midline crossings relative to session start (mixed base).
        cage_start = self.mixed(self.base).astype(np.float64)
        cage = self.mixed(self.xyz).astype(np.float64)
        base_x = cage_start[:, 0]
        cur_x = cage[:, 0]
        span = float(np.abs(base_x).max()) if len(base_x) else 0.
        seam_tol = max(1e-5 * span, 4. * np.finfo(np.float32).eps * span)
        pos_to_neg = (base_x > seam_tol) & (cur_x < -seam_tol)
        neg_to_pos = (base_x < -seam_tol) & (cur_x > seam_tol)
        cage_cross_vals = np.r_[np.abs(cur_x[pos_to_neg]), np.abs(cur_x[neg_to_pos])]
        cage_midline = dict(
            total=int(pos_to_neg.sum() + neg_to_pos.sum()),
            pos_to_neg=int(pos_to_neg.sum()),
            neg_to_pos=int(neg_to_pos.sum()),
            max_cross_mm=round(float(cage_cross_vals.max() * scale_mm), 6) if cage_cross_vals.size else 0.,
        )

        # Evaluated-surface midline crossings when unmodified by temporary view filters.
        eval_midline = None
        if eval_x_sign is not None:
            if self.inspect_subsurf_saved is not None or self.view_hide_mod is not None or self.hide_mod is not None:
                eval_midline = dict(skipped=True, reason="subsurf_or_hide_active")
            else:
                from . import core, surface
                ev_co = core.coords(surface.evaluated(self.obj).vertices)
                if len(ev_co) == len(eval_x_sign):
                    ex = ev_co[:, 0].astype(np.float64)
                    ep2n = (eval_x_sign > 0) & (ex < -seam_tol)
                    en2p = (eval_x_sign < 0) & (ex > seam_tol)
                    ev_vals = np.r_[np.abs(ex[ep2n]), np.abs(ex[en2p])]
                    eval_midline = dict(
                        skipped=False,
                        total=int(ep2n.sum() + en2p.sum()),
                        pos_to_neg=int(ep2n.sum()),
                        neg_to_pos=int(en2p.sum()),
                        max_cross_mm=round(float(ev_vals.max() * scale_mm), 6) if ev_vals.size else 0.,
                    )
                else:
                    eval_midline = dict(skipped=True, reason="evaluated_vertex_count_changed")

        # Bilateral symmetry error of current layer displacements.
        pair = self.pairs()
        ids = np.arange(len(self.base))
        paired_mask = changed & (pair >= 0) & (pair != ids) & (ids < pair)
        if paired_mask.any():
            li = np.flatnonzero(paired_mask)
            ri = pair[li]
            d_left = delta[li]
            d_right = delta[ri].copy()
            d_right[:, 0] *= -1.
            sym_err = np.linalg.norm(d_left - d_right, axis=1) * scale_mm
            symmetry = dict(
                paired_changed=int(len(li)),
                max_mm=round(float(sym_err.max()), 5),
                p95_mm=round(float(np.percentile(sym_err, 95)), 5),
                mean_mm=round(float(sym_err.mean()), 5),
            )
        else:
            symmetry = dict(paired_changed=0, max_mm=0., p95_mm=0., mean_mm=0.)

        # Raw-cage geometric smoothness diagnostics (dihedral angle, edge ratio, Laplacian normal osc).
        cage = self.mixed(self.xyz).astype(np.float64)
        n = len(cage)
        if sel_only and self.weights is not None:
            scope = self.weights > 0
        elif changed.any():
            scope = changed.copy()
            u_e, v_e = self.edges.T
            for _ in range(2):
                nxt = scope.copy()
                nxt[u_e[scope[v_e]]] = True
                nxt[v_e[scope[u_e]]] = True
                scope = nxt
        else:
            scope = np.ones(n, dtype=bool)

        u_e, v_e = self.edges.T
        elen = np.linalg.norm(cage[u_e] - cage[v_e], axis=1)
        src, dst = np.r_[u_e, v_e], np.r_[v_e, u_e]
        el_dir = np.r_[elen, elen]
        emax = np.zeros(n, dtype=np.float64)
        emin = np.full(n, np.inf, dtype=np.float64)
        np.maximum.at(emax, src, el_dir)
        np.minimum.at(emin, src, el_dir)
        valid_r = scope & (emin > 1e-12) & np.isfinite(emin)
        ratios = emax[valid_r] / emin[valid_r] if valid_r.any() else np.array([1.0])

        deg = np.bincount(src, minlength=n)
        valid_l = scope & (deg > 0)
        if valid_l.any():
            centroid = np.empty_like(cage)
            for ax in range(3):
                centroid[:, ax] = np.bincount(src, weights=cage[dst, ax], minlength=n)
            centroid[valid_l] /= deg[valid_l, None]
            norms = self.normals(cage)
            nlen = np.linalg.norm(norms, axis=1)
            good_n = valid_l & (nlen > 1e-12)
            if good_n.any():
                un = norms[good_n] / nlen[good_n, None]
                lap_osc = np.abs(np.einsum("ij,ij->i", cage[good_n] - centroid[good_n], un)) * scale_mm
            else:
                lap_osc = np.array([0.0])
        else:
            lap_osc = np.array([0.0])

        # Interior edge dihedral angles within scope.
        ne = len(self.edges)
        nf = len(self.starts)
        edge_ids = _read(self.mesh.loops, "edge_index")
        owners = np.repeat(np.arange(nf, dtype=np.int32), np.diff(np.r_[self.starts, len(self.topology)]))
        ecount = np.bincount(edge_ids, minlength=ne)
        first_f = np.full(ne, nf, dtype=np.int32)
        last_f = np.full(ne, -1, dtype=np.int32)
        np.minimum.at(first_f, edge_ids, owners)
        np.maximum.at(last_f, edge_ids, owners)
        inner_e = (ecount == 2) & (scope[u_e] | scope[v_e])
        if inner_e.any():
            vv = cage[self.topology]
            nxt_v = np.roll(vv, -1, axis=0)
            nxt_v[np.r_[self.starts[1:] - 1, len(vv) - 1]] = vv[self.starts]
            fn = np.add.reduceat(np.cross(vv, nxt_v), self.starts, axis=0)
            fn_len = np.linalg.norm(fn, axis=1)
            fa, fb = first_f[inner_e], last_f[inner_e]
            ok_f = (fn_len[fa] > 1e-12) & (fn_len[fb] > 1e-12)
            if ok_f.any():
                na = fn[fa[ok_f]] / fn_len[fa[ok_f], None]
                nb = fn[fb[ok_f]] / fn_len[fb[ok_f], None]
                dots = np.clip(np.einsum("ij,ij->i", na, nb), -1., 1.)
                dihedrals = np.rad2deg(np.arccos(dots))
            else:
                dihedrals = np.array([0.0])
        else:
            dihedrals = np.array([0.0])

        return dict(
            layer=self.layer,
            changed_verts=changed_count,
            max_disp_mm=round(max_disp_mm, 4),
            protected_keys=list(self.protected_keys),
            protected_key_verts=int(self.locked_verts.sum()),
            key_overlaps=key_overlaps,
            cage_midline_crossings=cage_midline,
            eval_midline_crossings=eval_midline,
            symmetry=symmetry,
            cage_quality=dict(
                scope_verts=int(scope.sum()),
                dihedral_deg=dict(max=round(float(dihedrals.max()), 3), p95=round(float(np.percentile(dihedrals, 95)), 3)),
                edge_ratio=dict(max=round(float(ratios.max()), 3), p90=round(float(np.percentile(ratios, 90)), 3)),
                laplacian_osc_mm=dict(max=round(float(lap_osc.max()), 4), p90=round(float(np.percentile(lap_osc, 90)), 4)),
            ),
        )

    def status(self):
        return dict(active=True, pending=self.pending is not None, section=self.cut is not None,
                    selection=self.weights is not None, undo=bool(self.history), redo=bool(self.future),
                    layer=self.layer, display=self.display, object=self.obj.name,
                    protected_keys=list(self.protected_keys),
                    protected_key_verts=int(self.locked_verts.sum()),
                    rigid_verts=int(self.rigid_verts.sum()) if self.rigid_verts is not None else 0,
                    rigid_blend=int(self.rigid_blend),
                    view_hidden_verts=int(self.view_hidden_verts.sum()) if self.view_hidden_verts is not None else 0,
                    subsurf_off=self.inspect_subsurf_saved is not None,
                    shade_flat=self.inspect_flat_saved is not None)

    def guard(self):
        o,m=self.obj,self.mesh
        _require(o.data==m and m.users-int(m.use_fake_user)==1 and len(o.users_scene)==1, "对象数据已变化或被共享")
        if not self.cut:
            _require(o.mode=='OBJECT', "请返回物体模式")
        self.check_owned()
        _require(len(m.vertices)==len(self.base) and len(m.polygons)==len(self.starts)
                 and np.array_equal(_read(m.loops,'vertex_index'), self.topology)
                 and np.array_equal(_read(m.polygons,'loop_start'), self.starts)
                 and np.array_equal(_read(m.edges,'vertices',width=2),self.edges),
                 "拓扑已变，拒绝应用旧笔刷")
        if self.layer:
            keys=m.shape_keys
            _require(keys and self.layer in keys.key_blocks, "工作形态键已被移除")
            k=keys.key_blocks[self.layer]
            _require(not k.mute and abs(k.value-1)<1e-6 and k.relative_key==keys.reference_key
                     and not k.vertex_group, "工作形态键已手动调整，恢复强度 1 和原设置后再继续")
            _require(np.array_equal(_coords(k.data),self.xyz), "检测到工作键外部变更，停止写入")
        _require(np.array_equal(_coords(m.shape_keys.reference_key.data if m.shape_keys else m.vertices),self.base),
                 "基础网格已在插件外修改，停止写入")
        mask = _attr(m,'.sculpt_mask','POINT','FLOAT',len(m.vertices),np.float32)
        sets = _attr(m,'.sculpt_face_set','FACE','INT',len(m.polygons),np.int32)
        if not np.array_equal(mask,self.mask) or not np.array_equal(sets,self.sets):
            _require(not self.pending,"试笔期间检测到外部改动，请先恢复遮罩或面组")
            # Start a fresh history at a native Sculpt edit. Never replay an
            # old mask or face set over the artist's newer work.
            self.mask,self.sets=mask,sets
            self.saved=(mask,sets,self.saved[2])
            self.history.clear()
            self.future.clear()
            self.weights=self.pick_center=None
            self.show('solid')

    def check_owned(self):
        m,o=self.mesh,self.obj
        keys=m.shape_keys.key_blocks if m.shape_keys else {}
        for field,collection in (('layer',keys),('created_basis',keys),
                                 ('hide_group',o.vertex_groups),('hide_mod',o.modifiers),
                                 ('view_hide_group',o.vertex_groups),('view_hide_mod',o.modifiers),
                                 ('tint',m.color_attributes)):
            name=getattr(self,field)
            if name:
                item=collection.get(name)
                _require(item is not None and item.as_pointer()==self.owned[field],
                         '临时数据已被外部修改，请恢复原名后继续 '+name)

    def own(self,field,item):
        setattr(self,field,item.name)
        self.owned[field]=item.as_pointer()

    def put(self, xyz):
        obj,m=self.obj,self.mesh
        xyz=np.ascontiguousarray(xyz,dtype=np.float32)
        _require(np.isfinite(xyz).all(), "坐标溢出")
        if self.layer is None:
            if not m.shape_keys:
                self.own('created_basis',obj.shape_key_add(name='Basis',from_mix=False))
            layer=obj.shape_key_add(name=self.label,from_mix=False)
            layer.relative_key=m.shape_keys.reference_key
            layer.value=1.
            self.own('layer',layer)
        k=m.shape_keys.key_blocks[self.layer]
        k.data.foreach_set("co",xyz.ravel())
        self.xyz=xyz
        m.shape_keys.update_tag()
        m.update()
        obj.update_tag(refresh={'DATA'})

    def discard_layer(self):
        if self.layer:
            self.obj.shape_key_remove(self.mesh.shape_keys.key_blocks[self.layer])
            self.layer=None
        if self.created_basis and self.mesh.shape_keys and len(self.mesh.shape_keys.key_blocks)==1:
            self.obj.shape_key_remove(self.mesh.shape_keys.reference_key)
            self.created_basis=None
        self.obj.active_shape_key_index=self.key_index
        self.xyz=self.base

    def snapshot(self):
        return (self.xyz,self.mask,self.sets,self.hidden,self.weights,self.mirror,self.pick_center)

    def remember(self, state):
        self.history.append(state)
        self.future.clear()
        # All snapshots share unchanged numpy arrays; bound memory on dense meshes.
        while len(self.history)>1:
            refs={id(x):x for s in self.history for x in (*s[:3],*s[3],s[4]) if x is not None}
            if len(self.history)<=48 and sum(x.nbytes for x in refs.values())<=384*1024**2:break
            self.history.pop(0)

    def restore(self,state):
        xyz,self.mask,self.sets,self.hidden,self.weights,self.mirror,self.pick_center=state
        if xyz is self.base:self.discard_layer()
        elif xyz is not self.xyz:self.put(xyz)
        self.sync()
        self.show('solid')

    def sync(self, *, visible=False):
        m,o=self.mesh,self.obj
        _attr_set(m,'.sculpt_mask',self.mask,'FLOAT','POINT')
        _attr_set(m,'.sculpt_face_set',self.sets,'INT','FACE')
        if self.hide_mod:
            o.modifiers.remove(o.modifiers[self.hide_mod])
            self.hide_mod=None
        if self.hide_group:
            o.vertex_groups.remove(o.vertex_groups[self.hide_group])
            self.hide_group=None
            if len(o.vertex_groups):o.vertex_groups.active_index=self.active_group
        # A temporary modifier hides the surface. Writing native hide flags
        # here would also lock the shared rim of the remaining visible patch.
        if not visible and self.hidden is not self.saved[2] and self.hidden[0].any():
            g=o.vertex_groups.new(name='AS · 临时显示')
            self.own('hide_group',g)
            g.add(np.flatnonzero(~self.hidden[0]).tolist(),1.,'REPLACE')
            mod=o.modifiers.new('AS · 隐藏遮罩','MASK')
            self.own('hide_mod',mod)
            mod.vertex_group=g.name
            mod.show_render=False
            o.modifiers.move(len(o.modifiers)-1,0)
        m.update()

    def untint(self):
        m=self.mesh
        if self.tint:
            attr=m.color_attributes.get(self.tint)
            if attr:m.color_attributes.remove(attr)
            self.tint=None
            if self.saved_color and self.saved_color in m.color_attributes:
                m.color_attributes.active_color=m.color_attributes[self.saved_color]
            if 0<=self.saved_render<len(m.color_attributes):
                m.color_attributes.render_color_index=self.saved_render

    def show(self,mode):
        m,o,s=self.mesh,self.obj,self.space
        _require(mode in ('solid','wire','weights','mask','face_sets','rigid'),"未知视图")
        _require(mode!='weights' or self.weights is not None, "请先选取")
        _require(mode!='face_sets' or self.sets is not None, "尚无面组")
        _require(mode!='rigid' or (self.rigid_verts is not None and self.rigid_verts.any()), "尚无刚性跟随区域")
        self.untint()
        s.shading.type='SOLID'
        s.shading.color_type='SINGLE'
        o.show_wire=o.show_all_edges=mode=='wire'
        s.overlay.show_overlays=True
        if mode in ('weights','face_sets','mask','rigid'):
            if mode=='face_sets':
                ids=np.repeat(self.sets,np.diff(np.r_[self.starts,len(self.topology)]))
                rgb=.38+.3*np.cos(ids[:,None]*2.4 + np.array([0.,2.,4.]))
                rgb[ids==0]=.18
            elif mode=='mask':
                w=(1.-self.mask[self.topology]) if self.mask is not None else np.ones(len(self.topology))
                rgb=np.repeat((.025+.67*w)[:,None],3,axis=1)
            elif mode=='rigid':
                rm = self.rigid_verts
                band = np.zeros(len(self.base), dtype=float)
                if self.rigid_blend > 0 and len(self.edges):
                    cur_m = rm.copy()
                    u_e, v_e = self.edges.T
                    for ring in range(1, self.rigid_blend + 1):
                        nxt_m = cur_m.copy()
                        nxt_m[u_e[cur_m[v_e]]] = True
                        nxt_m[v_e[cur_m[u_e]]] = True
                        fresh = nxt_m & ~cur_m
                        if not fresh.any():
                            break
                        band[fresh] = 1. - ring / (self.rigid_blend + 1.)
                        cur_m = nxt_m
                val = np.where(rm, 1.0, 0.55 * band)[self.topology, None]
                rgb = (1. - val) * [.145, .185, .235] + val * [.06, .85, .92]
            else:
                w=self.effective()[self.topology,None]
                rgb=(1-w)*[.145,.185,.235]+w*[1.,.24,.014]
            a=m.color_attributes.new(name='AS · 预览',type='FLOAT_COLOR',domain='CORNER')
            self.own('tint',a)
            a.data.foreach_set('color',np.column_stack((rgb,np.ones(len(rgb)))).astype('f').ravel())
            m.color_attributes.active_color=a
            s.shading.color_type='VERTEX'
        m.update()
        self.display=mode

    def mixed(self, xyz):
        # Leave cancel/undo/reset available if an old slider changed.
        _require(np.array_equal(_relative_offsets(self.obj, self.layer), self.underlay),
                 "原有形态键混合已变化，请还原原键或结束本次编辑后重选")
        return xyz if self.underlay is None else xyz + self.underlay

    def clear_selection(self):
        # An unsuccessful replacement must not arm the previous stroke area.
        self.weights=self.pick_center=None
        if self.display=='weights':
            self.show('solid')

    def select(self, params):
        self.clear_selection()
        spec=dict(params)
        cage=self.mixed(self.xyz)
        rad=spec.pop('radius',None)
        center=spec.pop('center',None)
        surface=spec.pop('surface',True)
        _require(type(surface) is bool, "沿表面须使用布尔值")
        _require(rad is not None or not {'surface','inner'}.intersection(params),
                 "请选择半径再设置衰减")
        inner=spec.pop('inner',.25)
        spec.setdefault('mirror_x',True)
        spec.setdefault('combine_groups',True)
        w=influence.compute(self.obj,spec,use_mask="barrier",pairs=self.pairs())
        if rad is not None:
            face=spec.get('seed_face')
            if face is not None:
                _require(type(face) is int and 0<=face<len(self.starts), "无效起笔面")
                ids=np.asarray(self.mesh.polygons[face].vertices[:])
                if center is None:center=cage[ids].mean(axis=0)
            else:ids=None
            _require(center is not None, "请在视口中拾取笔刷中心")
            allowed=(w>0)&~influence.protect(self.obj)&~self.locked_verts
            # Mirror the brush itself, not a sampled field. A missing
            # vertex pair inside a shoulder must not form a sharp notch.
            mirrored=spec['mirror_x']
            if mirrored and surface and ids is not None:
                mates=self.pairs()[ids]
                matches=mates[mates>=0]
                x=self.base[ids,0]
                if np.all(x>0) or np.all(x<0):
                    _require(matches.size, "起笔面没有可靠的镜像配对。请换到相邻表面，或关闭 X 镜像做单侧编辑")
                    _require(allowed[matches].any(), "镜像侧被隐藏、遮罩或选区限制。请检查保护范围，或关闭 X 镜像")
                    _require(allowed[ids].any(), "起笔处受保护，请重新选择")
                ids=np.r_[ids,matches]
            f=volume.falloff(cage,self.edges,center,rad,surface=surface,
                             inner=inner,allowed=allowed,seed=ids,
                             mirror_volume=mirrored and not surface)
            if mirrored and surface and ids is None:
                f=influence.mirror_weights(self.obj,f,pairs=self.pairs())
            w*=f
        if self.locked_verts.any():
            w[self.locked_verts]=0.
        _require(w.any(),"未选到可见表面，请核对遮挡、保护键及面组")
        if center is not None:
            hit = np.asarray(center, dtype=float)
            _require(hit.shape == (3,) and np.isfinite(hit).all(), "起笔中心无效")
            self.pick_center = tuple(map(float, hit))
        self.weights=w
        self.mirror=spec['mirror_x']
        self.show('weights')

    def effective(self):
        _require(self.weights is not None,"先确定雕刻范围")
        w=self.weights.copy()
        if self.mask is not None:w*=1-np.clip(self.mask,0,1)
        w[influence.protect(self.obj)]=0
        if self.locked_verts.any():w[self.locked_verts]=0
        return w

    def normals(self,xyz):
        # Use the confirmed working cage, not Basis normals from before the
        # first stroke. Corner contributions follow polygon winding.
        v=xyz[self.topology].astype(float)
        nxt=np.roll(v,-1,axis=0)
        nxt[np.r_[self.starts[1:]-1,len(v)-1]]=v[self.starts]
        face=np.add.reduceat(np.cross(v,nxt),self.starts,axis=0)
        count=np.diff(np.r_[self.starts,len(v)])
        result=np.zeros(xyz.shape,dtype=float)
        np.add.at(result,self.topology,np.repeat(face,count,axis=0))
        return result

    def stroke(self,action,p):
        _require(action=='brush' if self.pending is None else action in ('adjust','replace'), "先确认或取消试笔")
        if self.pending is None:
            start=self.snapshot()
            spec=dict(p)
            normals=None
            weights=self.effective()
        else:
            start,previous,normals,weights=self.pending
            spec=dict(p) if action=='replace' else {**previous,**p}
        _require(not set(spec)-{'kind','center','strength','angle','axis','delta','distance','iterations',
                                'mirror_x','factors','side_center','midline_clearance','seam_tol','guard_midline',
                                'mode','lam','mu','preserve_volume','symmetrize','reference_mode',
                                'rigid_follow','rigid_blend','rigid_rotate','rigid_groups','rigid_face_sets'}, "未知的雕刻参数")
        spec.setdefault('mirror_x',self.mirror)
        cage=self.mixed(start[0])
        needs_normals=(spec.get('kind')=='inflate' or
                       (spec.get('kind')=='smooth' and
                        (spec.get('mode')=='tangential' or bool(spec.get('preserve_volume')))))
        if needs_normals and normals is None:
            normals=self.normals(cage)
        # A mirrored grab follows the side actually picked. Keep the inferred
        # center out of the pending spec so changing tools retains its own pivot.
        applied = dict(spec)
        if (spec.get('kind') == 'grab' and spec['mirror_x']
                and 'center' not in spec and self.pick_center is not None):
            applied['center'] = self.pick_center
        rigid_flag = applied.pop('rigid_follow', None)
        if rigid_flag is not None:
            _require(type(rigid_flag) is bool, "rigid_follow 必须是布尔值")
        r_groups = applied.pop('rigid_groups', None)
        r_fsets = applied.pop('rigid_face_sets', None)
        rigid_mask = None
        if rigid_flag is False:
            rigid_mask = None
        elif r_groups is not None or r_fsets is not None:
            _require(not (r_groups is not None and r_fsets is not None),
                     "请单独指定 rigid_groups 或 rigid_face_sets")
            rigid_mask = self._resolve_rigid_mask(
                groups=r_groups, face_sets=r_fsets, mirror_x=bool(spec['mirror_x']))
        elif self.rigid_verts is not None and self.rigid_verts.any():
            rigid_mask = self.rigid_verts
        elif rigid_flag is True:
            raise ValueError("请先通过 rigid 设置刚性跟随区域，或在笔刷中指定 rigid_groups / rigid_face_sets")
        if rigid_mask is not None:
            applied.setdefault('rigid_blend', self.rigid_blend)
        ref_cage = None
        if spec.get('kind') == 'smooth' and spec.get('mode') == 'delta_diffuse':
            ref_mode = spec.get('reference_mode', 'base')
            _require(ref_mode in ('base', 'start'), "reference_mode 仅支持 base 或 start")
            ref_cage = self.mixed(self.base) if ref_mode == 'base' else cage
        pair_arr = self.pairs() if (spec.get('kind') == 'smooth' and spec.get('symmetrize')) else None
        face_arr = (self.topology, self.starts) if (spec.get('kind') == 'smooth' and spec.get('mode') == 'cotangent') else None
        hard_lock = (influence.protect(self.obj) | self.locked_verts) if rigid_mask is not None else None
        result=volume.deform(cage,self.edges,normals,weights,applied,
                             reference=ref_cage,pairs=pair_arr,faces=face_arr,
                             rigid_follow=rigid_mask,hard_lock=hard_lock)
        # Only the new displacement belongs in this Basis-relative layer.
        self.put(result if self.underlay is None else start[0]+(result-cage))
        self.pending=(start,spec,normals,weights)
        if self.display not in ('solid','wire'):self.show('solid')


    def region(self,action,p):
        m=self.mesh
        before=self.snapshot()
        original=self.saved[2]
        op=p.get('op')
        # Keep the sculpt layer when discarding a temporary mask or face set.
        # None means the attribute was absent. Clearing to zero is different.
        if op=='restore' and action in ('mask','faceset'):
            if action=='mask':
                self.mask=self.saved[0]
                display='mask' if self.mask is not None else 'solid'
            else:
                self.sets=self.saved[1]
                display='face_sets' if self.sets is not None else 'solid'
            # Re-pick before applying a stroke in the restored domain.
            self.weights=self.pick_center=None
        elif action=='mask':
            _require(op in ('clear','invert','smooth','protect','isolate'),"遮罩操作无效")
            visible=~influence.protect(self.obj,use_mask=False)
            vals=np.zeros(len(self.xyz)) if self.mask is None else self.mask.astype(float)
            if op=='clear':vals[visible]=0
            elif op=='invert':vals[visible]=1.-vals[visible]
            elif op=='smooth':vals=_blend_mask(vals,self.edges,visible)
            else:
                _require(self.weights is not None, "请先创建选区")
                change=self.weights if op=='protect' else 1-self.weights
                vals[visible]=np.maximum(vals,change)[visible]
            self.mask=vals.astype(np.float32)
            display='mask'
        elif action=='faceset':
            _require(op in (None,'','create'),"面组操作无效")
            _require(self.weights is not None, "请先创建选区")
            fs=self.sets.copy() if self.sets is not None else np.ones(len(self.starts),dtype=np.int32)
            w=self.effective()[self.topology]
            member=(np.minimum.reduceat(w,self.starts)>0) & (
                np.add.reduceat(w,self.starts)/np.diff(np.r_[self.starts,len(w)])>=.5)
            _require(member.any(),"没有可用的面组区域")
            fs[member]=max(int(np.abs(fs).max()), 0)+1
            self.sets=fs
            display='face_sets'
        elif action=='hide':
            if op=='show':self.hidden=original
            else:
                _require(op in ('inside','outside','masked'),"隐藏操作无效")
                if op=='masked':
                    _require(self.mask is not None,"需要先设置遮罩")
                    hide=self.mask>=.5
                else:
                    _require(self.weights is not None,"请先选择")
                    hide=(self.weights<=0) if op=='outside' else (self.weights>0)
                skip_vh = (self.view_hide_mod,) if self.view_hide_mod else ()
                hv=self.hidden[0]|hide|influence.protect(self.obj,use_mask=False,skip_modifiers=skip_vh)
                hf=self.hidden[2]|np.logical_or.reduceat(hv[self.topology],self.starts)
                _require(not hf.all(),"没有剩余可见表面")
                # Avoid loose orange edges on the rim of an isolated patch.
                hv |= ~influence._Surface(self.obj,False,skip_modifiers=skip_vh).members(~hf)
                self.hidden=[hv,self.hidden[1]|hv[self.edges].any(axis=1),hf]
            display='solid'
        try:
            self.sync()
            self.show(display)
        except Exception:
            self.restore(before)
            raise
        self.remember(before)

    def close(self,reset=False):
        _require(not self.cut,"先退出截面")
        _require(reset or not self.pending,"先确认或取消试笔")
        self.set_inspect(subsurf=True, shade_flat=False)
        self.clear_view_hide()
        self.rigid_verts = None
        if reset or np.array_equal(self.xyz,self.base):self.discard_layer()
        self.untint()
        if reset:self.mask,self.sets,self.hidden=self.saved
        else:self.hidden=self.saved[2]
        self.sync()
        self.obj.active_shape_key_index=self.key_index
        s=self.space
        s.shading.type,s.shading.color_type,self.obj.show_wire,self.obj.show_all_edges,s.overlay.show_overlays=self.original_view

    def before_save(self):
        # A manual save must not turn a temporary isolation or colour
        # preview into a permanent modifier, group or colour attribute.
        if self.cut:
            self.command('unsection',{})
        self.suspended_inspect = self.suspend_inspect()
        self.suspended_view_hide = self.suspend_view_hide()
        if not self.tint and not self.hide_mod:return
        self.guard()
        self.suspended=self.display
        self.show('solid')
        if self.hide_mod:self.sync(visible=True)

    def after_save(self):
        if self.suspended is not None:
            display,self.suspended=self.suspended,None
            self.sync()
            self.show(display)
        if self.suspended_view_hide:
            self.resume_view_hide(True)
            self.suspended_view_hide = False
        if self.suspended_inspect is not None:
            prev, self.suspended_inspect = self.suspended_inspect, None
            self.resume_inspect(prev)

    def command(self,action,p):
        from . import section
        if self.cut:
            _require(action=='unsection',"观察期间只可旋转查看，先退出截面")
            try:section.leave(self.obj,self.cut)
            finally:
                if self.cut['closed']:
                    self.cut=None
                    self.obj.active_shape_key_index=self.before_cut
            return
        self.guard()
        if action=='view':return self.show(p['mode'])
        if action=='view_hide':return self.set_view_hide(p)
        if action=='section':
            self.show('solid')
            self.before_cut=self.obj.active_shape_key_index
            if self.layer:self.obj.active_shape_key_index=self.mesh.shape_keys.key_blocks.find(self.layer)
            try:self.cut=section.enter(self.obj,p,self.weights)
            except Exception:
                self.obj.active_shape_key_index=self.before_cut
                raise
            return
        if action in ('brush','adjust','replace'):return self.stroke(action,p)
        if action in ('accept','cancel'):
            _require(self.pending is not None,"没有待定试笔")
            state=self.pending[0]
            if action=='cancel':self.restore(state)
            else:
                _require(not np.array_equal(self.xyz,state[0]),"试笔没有改变，请调整或取消")
                self.remember(state)
            self.pending=None
            return
        _require(not self.pending,"请先确认或取消试笔")
        if action in ('undo','redo'):
            stack,target=(self.history,self.future) if action=='undo' else (self.future,self.history)
            _require(stack,"没有可恢复的步骤")
            prev=self.snapshot()
            self.restore(stack[-1])
            target.append(prev)
            stack.pop()
        elif action=='select':self.select(p)
        elif action=='rigid':self.set_rigid(p)
        elif action in ('mask','hide','faceset'):self.region(action,p)
        else:raise ValueError("未知操作 "+action)


def run(obj,action,params=None):
    global _current
    p=params or {}
    if action=='status':
        if _current:
            try:
                if _current.obj==obj:return _current.status()
            except ReferenceError:_current=None
        return dict(active=False,pending=False,section=False,selection=False)
    with viewport() as space:
        _require(bpy.context.active_object==obj,"请激活本次网格")
        if action=='start':
            from . import ui
            _require(not ui._current or ui._current.phase in ui._TERMINAL,"请先结束旧版交接")
            _require(_current is None,"请先结束当前网格的编辑")
            _current=Work(obj,space)
            _current.show('solid')
        else:
            _require(_current and _current.obj==obj,"请在原工作对象上开始或继续")
            if action in ('reset','finish'):
                _current.guard()
                _current.close(reset=action=='reset')
                _current=None
            else:_current.command(action,p)
    return run(obj,'status')


@bpy.app.handlers.persistent
def forget(*_):
    global _current
    _current=None


@bpy.app.handlers.persistent
def before_save(*_):
    if _current:_current.before_save()


@bpy.app.handlers.persistent
def after_save(*_):
    if _current:_current.after_save()


def hooks():
    h=bpy.app.handlers
    return ((h.load_pre,forget),(h.save_pre,before_save),
            (h.save_post,after_save),(h.save_post_fail,after_save))

