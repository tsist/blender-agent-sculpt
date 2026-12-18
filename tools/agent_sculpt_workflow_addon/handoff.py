"""Explicit, in-memory handoff for additive, same-topology sculpt changes.

No filesystem access, operators, global hooks or arbitrary graph/driver import.
Call begin with a verified original snapshot and locally verified layer recipe.
A ticket identifies state, not permission. The caller verifies the candidate,
checks against a separate QA receipt and obtains user consent for that ticket.
Never save the scene while a transient preview is linked. Remove it with
original(), reject() or apply() first. Store no Session across file reloads.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid

import bpy
import numpy as np
from . import identity, pose_guard


def _require(ok, message):
    if not ok:
        raise ValueError('Sculpt handoff: ' + message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(',', ':')).encode('utf8')).hexdigest()


def _copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _unit(value):
    _require(type(value) in (int, float) and 0 <= value <= 1, 'expected strength in [0, 1]')
    return float(value)


def _name(value):
    _require(isinstance(value, str) and value.strip() == value and value and
             len(value.encode('utf8')) <= 63 and not any(ord(s) < 32 for s in value),
             'invalid name or name too long')
    return value


def _scope(values, n):
    _require(isinstance(values, list) and 0 < len(values) <= n and
             all(type(i) is int and 0 <= i < n for i in values) and len(set(values)) == len(values),
             'invalid or repeated source vertex')
    return np.array(values, dtype=np.int32)


def _safe(obj):
    _require(obj and obj.type == 'MESH' and obj.mode == 'OBJECT' and obj.is_editable and
             not obj.is_evaluated and obj.data.users == 1 and len(obj.users_scene) == 1 and
             len(obj.users_collection) == 1 and obj.users_scene[0] == bpy.context.scene and
             bpy.context.view_layer.objects.get(obj.name) == obj and obj.visible_get(),
             'expected a visible single-user local target in the active view layer')
    keys = obj.data.shape_keys
    _require(all(not x.library and not x.override_library and x.is_editable
                 for x in (obj, obj.data, keys) if x), 'linked or read-only target')
    if keys:
        _require(keys.users == 1 and keys.use_relative and keys.key_blocks[0] == keys.reference_key
                 and keys.reference_key.relative_key == keys.reference_key and not obj.show_only_shape_key,
                 'shared keys, nonrelative keys or pinned key')
        _require(np.array_equal(_points(keys.reference_key.data), _points(obj.data.vertices)),
                 'basis differs from stored position')
    _require(not obj.use_dynamic_topology_sculpting, 'dynamic topology unsupported')


def _points(data):
    buf = np.empty(3 * len(data), np.float32)
    data.foreach_get('co', buf)
    return buf.reshape(-1, 3)


def _update():
    bpy.context.view_layer.update()


def _check_snapshot(obj, expected):
    _update()
    changed = identity.diff(expected, identity.snapshot(obj))
    _require(not changed, 'related content changed: ' + ', '.join(changed))


def _guard_inputs(obj, spec):
    # These must match the neutral channels used for isolated preflight.
    _require(set(spec) <= {'layer', 'enabled', 'strength', 'armature', 'controls', 'threshold',
                           'span', 'limit', 'fade', 'manual', 'subdivision', 'group', 'min_weight',
                           'levels', 'direction', 'signature'}, 'unknown pose guard fields')
    rig = bpy.context.view_layer.objects.get(spec['armature'])
    _require(rig and rig.type == 'ARMATURE' and rig.data.users == 1 and
             any(m.type == 'ARMATURE' and m.object == rig and m.show_viewport for m in obj.modifiers)
             and not any(i.library or i.override_library for i in (rig, rig.data)), 'rig changed')
    for x in (rig, obj, obj.data.shape_keys):
        ad = getattr(x, 'animation_data', None)
        _require(not ad or (not ad.action and not ad.nla_tracks and
                 all(f.driver.is_valid and f.is_valid for f in ad.drivers)), 'animation requires separate replay')
    channels = []
    for c in spec['controls'] + ([spec['manual']] if 'manual' in spec else []):
        _require(c['axis'] in ('X', 'Y', 'Z') and type(c['scale']) in (int, float)
                 and math.isfinite(c['scale']) and c['scale'] != 0, 'invalid control')
        bone = rig.pose.bones.get(c['bone'])
        axis = 'XYZ'.index(c['axis'])
        _require(bone and bone.location[axis] == 0., 'requires unchanged neutral control')
        channels.append((bone, axis, c['scale']))
    _require(1 <= len(spec['controls']) <= 16 and spec['span'] > 0 and spec['fade'] > 0,
             'invalid guard envelope')
    return rig, channels


def _proof(obj, row, before):
    spec = row['guard']
    proof = {k: v for k, v in row['proof'].items()
             if k not in ('node_group', 'limitations', 'probe', 'signature')}
    indices = np.sort(_scope(row['allowed'], before['vertices']))
    signature = _digest([proof, {k: v for k, v in spec.items() if k != 'signature'}])
    _require(row['proof']['signature'] == signature == spec.get('signature', signature) and
             proof['source'] == _digest(before) and proof['build'] == bpy.app.build_hash.decode() and
             proof['allowed_count'] == len(indices) and
             proof['allowed_sha256'] == hashlib.sha256(indices.tobytes()).hexdigest() and
             proof['expression'] == pose_guard._expression(spec) and proof['rig'] == spec['armature'],
             'stale or unbound pose proof')
    sub = obj.modifiers.get(spec['subdivision'])
    _require(sub and sub.type == 'SUBSURF' and obj.modifiers[-1] == sub and
             sub.show_viewport and sub.show_render and not sub.use_adaptive_subdivision,
             'unexpected subdivision stack')
    levels = proof['levels']
    _require(1 <= len(levels) <= 8 and [(r['level'], r['indices']) for r in levels] ==
             [(r['level'], r['indices']) for r in spec['levels']] and
             {sub.levels, sub.render_levels} <= {r['level'] for r in levels},
             'density or target changed')
    for level in levels:
        _require(len(level['indices']) <= 2048 and 0 < level['count'] < 8388608 and
                 all(s['support_min'] >= .999999 and s['weight_min'] > spec['min_weight']
                     for s in level['states']), 'invalid evaluated support')
        _scope(level['indices'], level['count'])
    return proof


def _validate(obj, before, rows):
    _require(isinstance(rows, list) and 1 <= len(rows) <= 128, 'expected a layer list')
    names = set(before['shape_key_names'] + before['inventory']['modifiers'])
    if not before['shape_key_names']:
        names.add('Basis')
    properties = set(obj.keys())
    for row in rows:
        name = _name(row['name'])
        _require(name not in names, 'layer already exists: ' + name)
        names.add(name)
        _unit(row.get('value', 1.))
        _require(type(row.get('muted', False)) is bool, 'muted must be boolean')
        fields = {'name', 'value', 'muted', 'guard'}
        if 'guard' in row:
            spec = row['guard']
            _require(spec['layer'] == name, 'pose layer mismatch')
            for k in ('enabled', 'strength'):
                prop = _name(spec[k])
                _require(prop not in properties and not prop.startswith('_'), 'property collision')
                properties.add(prop)
            _guard_inputs(obj, spec)
            pose_guard._expression(spec)
        if 'proof' in row:
            fields.update(('proof', 'allowed'))
            _require('guard' in row and len(rows) == 1, 'guarded GN requires a single calibrated input')
            _proof(obj, row, before)
        else:
            fields.update(('indices', 'deltas'))
            ids = _scope(row['indices'], before['vertices'])
            delta = np.asarray(row['deltas'])
            _require(delta.dtype.kind in 'ifu' and delta.shape == (len(ids), 3) and
                     np.isfinite(delta).all() and np.any(delta) and np.max(np.abs(delta)) < 1.e10,
                     'invalid local-space deltas')
        _require(set(row) <= fields, 'unrecognized layer fields')


def _settings(rows, requested):
    defaults = {r['name']: dict(enabled=not r.get('muted', False), strength=_unit(r.get('value', 1.)))
                for r in rows}
    if requested is None:
        return defaults
    _require(isinstance(requested, dict) and set(requested) <= set(defaults), 'unknown layer')
    result = {}
    for key, default in defaults.items():
        if key not in requested:
            continue
        entry = requested[key]
        if type(entry) in (int, float):
            entry = {'strength': entry}
        _require(isinstance(entry, dict) and set(entry) <= {'enabled', 'strength'}, 'invalid settings')
        item = {**default, **entry}
        _require(type(item['enabled']) is bool, 'expected boolean enabled')
        item['strength'] = _unit(item['strength'])
        result[key] = item
    return result


def _key(obj, row):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name='Basis', from_mix=False)
    base = _points(obj.data.shape_keys.reference_key.data)
    key = obj.shape_key_add(name=row['name'], from_mix=False)
    _require(key.name == row['name'], 'key name collision')
    key.relative_key = obj.data.shape_keys.reference_key
    ids = row['indices']
    updated = base[ids].astype(float) + np.array(row['deltas'], float)
    _require(np.any(updated.astype(np.float32) != base[ids]), 'no representable displacement')
    base[ids] = updated
    key.data.foreach_set('co', base.ravel())
    _require(np.array_equal(_points(key.data), base), 'key write mismatch')
    return key


def _install(obj, rows, settings, journal):
    additions = dict(added_keys=[], added_modifiers=[], added_properties=[], added_drivers=[])
    for row in rows:
        name = row['name']
        if name not in settings:
            continue
        v = settings[name]
        if 'proof' in row:
            tree, identifier = pose_guard._graph(row['guard'], row['proof'])
            journal['trees'].append(tree)
            mod = obj.modifiers.new(name, 'NODES')
            journal['new_modifiers'].append(mod.name)
            mod.node_group = tree
            _require(mod.name == name and tree.users == 1, 'modifier allocation failed')
            socket = getattr(mod.properties.inputs, identifier)
            additions['added_modifiers'].append(name)
            kind = 'OBJECT'
        else:
            if not obj.data.shape_keys:
                journal['new_keys'].append('Basis')
            journal['new_keys'].append(name)
            socket = _key(obj, row)
            additions['added_keys'].append(name)
            kind = 'KEY'
        if 'guard' in row:
            spec = row['guard']
            if kind == 'KEY':
                socket.value = 0.
                socket.mute = False
            rig, channels = _guard_inputs(obj, spec)
            props = [spec['enabled'], spec['strength']]
            journal['new_paths'].add((kind, socket.path_from_id('value'), 0))
            journal['properties'].extend(props)
            f = pose_guard._wire(obj, socket, spec, rig, channels)
            additions['added_properties'].extend(props)
            additions['added_drivers'].append([kind, f.data_path, f.array_index])
            obj[props[0]], obj[props[1]] = v['enabled'], v['strength']
            obj.update_tag()
        else:
            socket.value = v['strength']
            socket.mute = not v['enabled']
    _restore_ui(obj, journal)
    obj.data.update()
    _update()
    if additions['added_modifiers']:
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mod = ev.modifiers[-1]
        level = obj.modifiers[rows[0]['guard']['subdivision']].levels
        witness = next(r for r in rows[0]['proof']['levels'] if r['level'] == level)
        _require(not list(mod.node_warnings) and pose_guard._topology(ev.data) == witness['topology']
                 and hashlib.sha256(pose_guard._xyz(ev.data).tobytes()).hexdigest()
                 == witness['states'][0]['position'], 'neutral GN replay changed')
    return additions

def _journal(obj):
    def drivers(owner):
        ad = getattr(owner, 'animation_data', None)
        return (ad is not None, {(f.data_path, f.array_index) for f in ad.drivers} if ad else set())
    keys = obj.data.shape_keys
    return dict(key_names=list(keys.key_blocks.keys()) if keys else [],
                modifiers=[m.name for m in obj.modifiers], index=obj.active_shape_key_index,
                active=next((m.name for m in obj.modifiers if m.is_active), None),
                object_drivers=drivers(obj), key_drivers=drivers(keys), properties=[], trees=[],
                new_paths=set(), new_keys=[], new_modifiers=[])


def _restore_ui(obj, journal):
    obj.active_shape_key_index = journal['index']
    if journal['active']:
        obj.modifiers[journal['active']].is_active = True


def _free_trees(journal):
    for tree in journal['trees']:
        _require(not tree.users, 'new node group has external users')
        bpy.data.node_groups.remove(tree)


def _rollback(obj, journal):
    """Only the just-written append suffix. Never restore by loading a scene."""
    keys = obj.data.shape_keys
    for actual, original, expected in (
            ([m.name for m in obj.modifiers], journal['modifiers'], journal['new_modifiers']),
            (list(keys.key_blocks.keys()) if keys else [], journal['key_names'], journal['new_keys'])):
        _require(len(actual) >= len(original) and
                 actual == original + expected[:len(actual) - len(original)],
                 'unknown layer appeared during rollback')
    for kind, owner, original in (('OBJECT', obj, journal['object_drivers']),
                                  ('KEY', keys, journal['key_drivers'])):
        ad = getattr(owner, 'animation_data', None)
        if ad:
            for fc in list(ad.drivers):
                if (fc.data_path, fc.array_index) not in original[1]:
                    _require((kind, fc.data_path, fc.array_index) in journal['new_paths'],
                             'unknown driver appeared during rollback')
                    ad.drivers.remove(fc)
            if not original[0] and not ad.action and not ad.nla_tracks and not ad.drivers:
                owner.animation_data_clear()
    for name in journal['properties']:
        if name in obj:
            del obj[name]
    for m in reversed(list(obj.modifiers)[len(journal['modifiers']):]):
        obj.modifiers.remove(m)
    if keys:
        if not journal['key_names']:
            obj.shape_key_clear()
        else:
            for key in reversed(list(keys.key_blocks)[len(journal['key_names']):]):
                obj.shape_key_remove(key)
    _free_trees(journal)
    _restore_ui(obj, journal)
    obj.update_tag()
    obj.data.update()
    _update()


def _ambient(obj, omit=None):
    # Only a notification hint. Unrelated data is never restored or written.
    return _digest(sorted([[x.name, [list(r) for r in x.matrix_basis], x.hide_viewport,
                            x.hide_render, identity._custom(x)]
                           for x in bpy.context.scene.objects if x != obj and x != omit],
                          key=lambda row: row[0]))


def _candidate_content(ob):
    """Local identity for deciding whether a preview can be discarded safely."""
    me = ob.data
    return _digest([identity._transform(ob), identity._keys(me.shape_keys), identity._modifiers(ob),
                    identity._custom(me), identity._animation(me), ob.show_only_shape_key,
                    [[identity._id(s.material), s.link] for s in ob.material_slots],
                    [me.uv_layers.active_index, [[u.name, u.active_render, u.active_clone] for u in me.uv_layers]],
                    identity._block(me.loops, 'edge_index'), identity._block(me.polygons, 'loop_total'),
                    identity._block(me.polygons, 'use_smooth', dtype=np.bool_),
                    identity._animation(ob), identity._animation(me.shape_keys), identity._weights(ob),
                    identity._attrs(me, set()), identity._block(me.vertices, 'co', 3, np.float32),
                    identity._block(me.edges, 'vertices', 2), identity._block(me.loops, 'vertex_index'),
                    identity._block(me.polygons, 'loop_start'), identity._block(me.polygons, 'material_index'),
                    [identity._id(x) for x in me.materials],
                    [identity._tree(m.node_group) for m in ob.modifiers
                     if m.type == 'NODES' and m.node_group]])


class Session:
    """One object per explicit handoff. Methods must be called on the Blender main thread."""

    def __init__(self, obj, before, layers, *, candidate_sha256, selection_sha256):
        _update()
        _safe(obj)
        _check_snapshot(obj, before)
        _require(not set(before['risks']).intersection({'linked_or_override', 'absolute_shape_keys',
                 'multiple_scenes', 'outside_current_scene', 'external_or_simulation_data_unverified',
                 'scene_or_collection_input'}), 'unsupported dependency')
        _require(all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v)
                     for v in (candidate_sha256, selection_sha256)), 'invalid receipt digest')
        self._source = obj
        self._mesh = obj.data
        self._scope = (bpy.context.scene, bpy.context.view_layer, obj.users_collection[0])
        self._before, self._rows = _copy(before), _copy(layers)
        _validate(obj, self._before, self._rows)
        self._binding = dict(session_id=uuid.uuid4().hex, source_sha256=_digest(before),
                             candidate_sha256=candidate_sha256, selection_sha256=selection_sha256,
                             layers_sha256=_digest(layers))
        self._ambient = _ambient(obj)
        self._state = 'original'
        self._preview = self._journal = self._receipt = self._origin_stage = None
        self._settings = {}
        self._revision = 0
        self._notice = []
        self._result = None

    def _target(self):
        obj = self._source
        _require(self._scope[:2] == (bpy.context.scene, bpy.context.view_layer) and
                 obj.data == self._mesh and obj.users_collection[:] == (self._scope[2],)
                 and obj.mode == 'OBJECT' and obj.data.users == 1 and
                 bpy.context.view_layer.objects.get(obj.name) == obj,
                 'target or mapping changed')
        _require(self._binding['layers_sha256'] == _digest(self._rows) and
                 self._binding['source_sha256'] == _digest(self._before), 'handoff contents changed')
        return obj

    def _note(self):
        if _ambient(self._source, self._preview) != self._ambient and 'unrelated_edits_preserved' not in self._notice:
            self._notice.append('unrelated_edits_preserved')

    def status(self):
        return dict(state=self._state, session_id=self._binding['session_id'], revision=self._revision,
                    object=self._before['name'], settings=_copy(self._settings), notices=list(self._notice),
                    preview_object=self._preview.name if self._preview else None,
                    result=_copy(self._result))

    def _release(self):
        ob = self._preview
        if ob is None:
            return
        # save_pre can run in another window. Visibility belongs to the
        # original view layer even after its window has been closed.
        scene, layer, collection = self._scope
        try:
            source = self._source
            if scene.view_layers.get(layer.name) != layer or layer.objects.get(source.name) != source:
                raise ValueError("原视图层中已无目标")
            source.hide_set(False, view_layer=layer)
            if self._selection:
                source.select_set(True, view_layer=layer)
            _require(not source.hide_get(view_layer=layer), '无法在原视图层恢复源物体')
        except (ReferenceError, RuntimeError, ValueError, TypeError) as exc:
            self._state = 'conflict'
            self._notice.append('source_or_view_layer_lost')
            self._preview = None
            raise ValueError('原视图层或目标已更改，未清理预览。请在大纲视图核对 Sculpt preview 对象') from exc
        name = "Sculpt preview " + self._binding["session_id"][:12]
        try:
            name = ob.name
            mesh = ob.data
            unsafe = (ob.mode != 'OBJECT' or mesh.users != 1 or len(ob.users_collection) != 1 or
                ob.users > 1 or mesh != self._preview_mesh or ob.users_collection[0] != collection
                or any(tree.users != 1 for tree in (self._journal or {}).get('trees', ()))
                or (self._receipt and self._preview_content != _candidate_content(ob)))
        except (ReferenceError, AttributeError, RuntimeError, ValueError, TypeError):
            unsafe = True
        if unsafe:
            self._notice.append('preview_edited_or_shared_retained')
            message = '预览已更改或移除。已恢复原版，请在大纲视图核对 ' + name
            try:
                if layer.objects.get(ob.name) == ob:
                    ob.hide_set(True, view_layer=layer)
                    message = '预览有手调或新增引用，已隐藏保留。请在大纲视图核对 ' + name
            except (ReferenceError, RuntimeError):
                pass
            self._state = 'conflict'
            self._preview = None
            raise ValueError(message)
        bpy.data.objects.remove(ob, do_unlink=True)
        _require(not mesh.users, 'preview mesh acquired users')
        bpy.data.meshes.remove(mesh)
        self._preview = None
        if self._journal:
            _free_trees(self._journal)
        self._journal = self._receipt = None
        _update()

    def original(self):
        _require(self._state in ('original', 'preview'), 'cannot show original in ' + self._state)
        self._release()
        self._state = 'original'
        self._revision += 1
        self._note()
        return self.status()

    def preview(self, settings=None):
        """Display an independent copy. Only named layers are included in explicit settings.

        Each value is a 0..1 strength or {'strength': float, 'enabled': bool}.
        A missing entry omits the layer. A disabled layer remains present but off.
        """
        _require(self._state in ('original', 'preview'), 'session ended')
        selected = _settings(self._rows, settings)
        _require(selected, 'no selected layers')
        if self._preview:
            self.original()
        source = self._target()
        _safe(source)
        _check_snapshot(source, self._before)
        self._settings = selected
        self._selection = source.select_get()
        self._revision += 1
        ob = source.copy()
        try:
            ob.data = source.data.copy()
            self._scope[2].objects.link(ob)
            self._preview = ob
            self._preview_mesh = ob.data
            ob.name = 'Sculpt preview ' + self._binding['session_id'][:12]
            ob.hide_render = True
            ob.hide_select = True
            _update()
            for layer in self._scope[0].view_layers:
                if layer.objects.get(ob.name) == ob:
                    ob.hide_set(layer != self._scope[1], view_layer=layer)
            _require(ob.data != source.data and (not source.data.shape_keys or
                     ob.data.shape_keys != source.data.shape_keys), 'preview did not isolate source')
            self._journal = _journal(ob)
            _install(ob, self._rows, selected, self._journal)
            source.hide_set(True, view_layer=self._scope[1])
            _update()
            self._preview_content = _candidate_content(ob)
            self._origin_stage = identity.snapshot(source)
            self._state = 'preview'
            self._note()
            self._receipt = self._issue()
            return _copy(self._receipt)
        except Exception:
            if self._preview:
                self._release()
            else:
                bpy.data.objects.remove(ob, do_unlink=True)
            self._state = 'original'
            raise

    def _issue(self):
        obj = self._target()
        _require(self._state == 'preview' and self._preview and self._preview.visible_get()
                 and obj.hide_get(), 'expected an active isolated preview')
        ticket = dict(**self._binding, revision=self._revision, settings=_copy(self._settings),
                      preview_sha256=_digest(identity.snapshot(self._preview)))
        ticket['digest'] = _digest(ticket)
        return ticket

    def ticket(self):
        _require(self._state == 'preview', 'no active preview')
        _check_snapshot(self._target(), self._origin_stage)
        current = self._issue()
        _require(current == self._receipt, 'preview edited, renew verification')
        return current

    def apply(self, ticket, *, pre_apply=None, expected_after=None):
        """Caller must independently authorize this exact ticket. No file writes."""
        _require(self._state == 'preview', 'application already consumed or not previewed')
        _require(_digest(self.ticket()) == _digest(ticket), 'stale verification ticket')
        self._note()
        self._release()
        self._state = 'original'
        obj = self._target()
        _safe(obj)
        _check_snapshot(obj, self._before)
        if pre_apply is not None:
            pre_apply(obj)
        journal = _journal(obj)
        self._state = 'applying'
        try:
            result = _install(obj, self._rows, self._settings, journal)
            baseline = identity.baseline(obj, self._before, **result)
            changed = identity.diff(self._before, baseline)
            _require(not changed, 'old data changed: ' + ', '.join(changed))
            self._after = identity.snapshot(obj)
            _require(expected_after is None or _digest(self._after) == expected_after,
                     'actual installation differs from the approved background result')
            self._journal = journal
            self._result = dict(**result, ticket_digest=ticket['digest'], after_sha256=_digest(self._after))
        except Exception as exc:
            self._state = 'rollback_unverified'
            try:
                _rollback(obj, journal)
                _check_snapshot(obj, self._before)
                self._state = 'rolled_back'
            except Exception as rollback_error:
                raise ValueError('rollback unverified: ' + str(rollback_error)) from exc
            raise ValueError('application failed, original verified: ' + str(exc)) from exc
        self._state = 'applied'
        return self.status()

    def reject(self):
        _require(self._state in ('original', 'preview'), 'cannot reject in ' + self._state)
        self._release()
        self._state = 'rejected'
        self._note()
        return self.status()

    def undo(self):
        _require(self._state == 'applied', 'nothing to undo')
        obj = self._target()
        _safe(obj)
        _check_snapshot(obj, self._after)
        self._note()
        self._state = 'rollback_unverified'
        _rollback(obj, self._journal)
        _check_snapshot(obj, self._before)
        self._state = 'undone'
        return self.status()


def begin(obj, before, layers, *, candidate_sha256, selection_sha256):
    """Create a single-use Session from the approved object's original identity.

    Layer = {name, indices, deltas[, value, muted, guard]} in local Basis units,
    or {name, guard, proof, allowed} for one pose_guard.recipe GN layer.
    Never pass an unverified candidate file or an arbitrary driver expression.
    """
    try:
        return Session(obj, before, layers, candidate_sha256=candidate_sha256,
                       selection_sha256=selection_sha256)
    except (AttributeError, KeyError, TypeError, RuntimeError, ReferenceError, IndexError) as exc:
        raise ValueError('invalid handoff input: ' + str(exc)) from exc
