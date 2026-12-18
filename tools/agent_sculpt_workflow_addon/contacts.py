"""Background-only contact sampling on the currently opened, disposable disk copy.

Validate SPEC with sculpt_contact_schema.normalize in the CLI before entry. sample()
does not open, save or select a file. Compare reports in memory or after JSON roundtrip.
All distances/positions use world millimetres. Control values are absolute bone-local
location components times the configured scale, with omitted values set to zero.
"""
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from time import perf_counter

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def _require(test, message):
    if not test:
        raise ValueError('Contact sampling: '+message)


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode()).hexdigest()


def _digest(a):
    a = np.ascontiguousarray(a)
    if a.dtype.kind == 'f':
        _require(np.isfinite(a).all(), 'non-finite evaluated data')
        if np.signbit(a[a == 0]).any():
            a = a.copy()
            a[a == 0] = 0
    return sha256(a.tobytes()).hexdigest()


def _get(seq, key, width=1, dtype=np.int32):
    a = np.empty(len(seq)*width, dtype)
    if a.size:
        seq.foreach_get(key, a)
    return a.reshape(-1, width) if width != 1 else a


def _points(mesh):
    return _get(mesh.vertices, 'co', 3, np.float32)


def _world(local, matrix, factor):
    transform = np.asarray(matrix, float)
    _require(np.isfinite(transform).all() and np.linalg.cond(transform[:3, :3]) < 1e12,
             'singular world transform')
    return (local @ transform[:3, :3].T + transform[:3, 3])*factor


def _mesh_state(ob, *, full=True):
    mesh = ob.data
    _require(len(mesh.vertices) and len(mesh.polygons), 'empty mesh '+ob.name)
    uvs = {u.name: _digest(_get(u.data, 'uv', 2, np.float32)) for u in mesh.uv_layers}
    result = dict(vertices=len(mesh.vertices), matrix=[list(r) for r in ob.matrix_world],
                  position=_digest(_points(mesh)),
                  topology=[_digest(_get(mesh.loops, 'vertex_index')),
                            _digest(_get(mesh.polygons, 'loop_total'))],
                  materials=[_digest(_get(mesh.polygons, 'material_index')),
                             [getattr(slot.material, 'name', None) for slot in ob.material_slots]],
                  uv=uvs, uv_roles=[getattr(mesh.uv_layers.active, 'name', None),
                                    sorted(u.name for u in mesh.uv_layers if u.active_render),
                                    sorted(u.name for u in mesh.uv_layers if u.active_clone)])
    if full:
        result['normals'] = _digest(_get(mesh.corner_normals, 'vector', 3, np.float32))
    return result


def _drivers(ob, arm):
    values = {}
    for label, target in [('object', ob), ('shape_keys', ob.data.shape_keys), ('armature', arm)]:
        animation = getattr(target, 'animation_data', None)
        for f in animation.drivers if animation else ():
            drv = f.driver
            variables = [[v.name, v.type, [[getattr(t.id, 'name', None), t.data_path, t.bone_target,
                                            t.transform_type, t.transform_space] for t in v.targets]]
                          for v in drv.variables]
            key = f'{label}:{f.data_path}[{f.array_index}]'
            values[key] = dict(valid=bool(drv.is_valid and f.is_valid), muted=f.mute,
                               signature=_hash([drv.type, drv.expression, variables]))
    return values


def _driver_errors(ob, arm):
    invalid = []
    for target in (ob, ob.data.shape_keys, arm):
        animation = getattr(target, 'animation_data', None)
        for f in animation.drivers if animation else ():
            if not f.driver.is_valid or not f.is_valid:
                invalid.append(f.data_path)
    return sorted(invalid)


def _island(tris, points, cfg):
    """Connected components by shared vertex. Rank at zero controls once per level."""
    ids, local = np.unique(tris, return_inverse=True)
    local = local.reshape(-1, 3)
    parent = np.arange(len(ids), dtype=np.int32)
    while True:
        labels = parent[local]
        target = labels.min(1)
        if np.all(labels == target[:, None]):
            break
        for i in range(3):
            np.minimum.at(parent, labels[:, i], target)
        while np.any(parent[parent] != parent):
            parent = parent[parent]
    roots, inverse = np.unique(parent, return_inverse=True)
    _require(len(roots) == cfg['count'], 'unexpected number of region islands')
    axis = 'XYZ'.index(cfg['axis'])
    center = np.bincount(inverse, points[ids, axis])/np.bincount(inverse)
    order = np.argsort(center)
    _require(np.all(np.diff(center[order]) > 1e-8), 'ambiguous island rank')
    return parent[local[:, 0]] == roots[order[cfg['index']]]


def _surface(mesh):
    mesh.calc_loop_triangles()
    tri = _get(mesh.loop_triangles, 'vertices', 3)
    poly = _get(mesh.loop_triangles, 'polygon_index')
    _require(len(tri) and len(tri) == len(mesh.loops)-2*len(mesh.polygons), 'incomplete triangulation')
    return tri, poly


def _partition(ev, regions, factor):
    mesh = ev.data
    tri, poly = _surface(mesh)
    mat = _get(mesh.polygons, 'material_index')
    points = _world(_points(mesh), ev.matrix_world, factor)
    result = {}
    for name, config in regions.items():
        active = np.ones(len(mat), dtype=bool)
        if 'materials' in config:
            _require(set(config['materials']) <= set(np.unique(mat).tolist()), 'absent material '+name)
            active &= np.isin(mat, config['materials'])
        if 'group' in config:
            index = ev.vertex_groups[config['group']].index
            threshold = config.get('min_weight', .5)
            keep = np.fromiter((any(g.group == index and g.weight >= threshold for g in v.groups)
                                for v in mesh.vertices), bool, len(mesh.vertices))
            active[poly[~np.all(keep[tri], axis=1)]] = False
        _require(active.any(), 'empty region '+name)
        if 'island' in config:
            selection = active[poly]
            chosen = _island(tri[selection], points, config['island'])
            active[:] = False
            active[poly[selection][chosen]] = True
        result[name] = active
    return result


def _tree(world, triangles):
    ids, index = np.unique(triangles, return_inverse=True)
    return BVHTree.FromPolygons(world[ids].tolist(), index.reshape(-1, 3).tolist(), all_triangles=True)


def _overlaps(tri, poly, masks, world, pairs):
    tables = {}
    for key in {name for pair in pairs for name in pair}:
        selection = masks[key][poly]
        t = tri[selection]
        _require(0 < len(t) <= 300_000, 'empty or oversized contact region '+key)
        a, b, c = (world[t[:, i]] for i in range(3))
        _require(np.all(np.any(np.cross(b-a, c-a) != 0, axis=1)), 'degenerate contact triangle '+key)
        tables[key] = (_tree(world, t), t, poly[selection])
    records = []
    for a, b in pairs:
        left, tx, px = tables[a]
        right, ty, py = tables[b]
        _require(not np.any(masks[a] & masks[b]), 'paired regions overlap')
        hits = left.overlap(right)
        _require(len(hits) <= 50_000, 'contact pair budget')
        # Stable identity includes ordered polygon pair plus sorted triangle
        # vertex triples. Loop triangle indices alone can change with a new diagonal.
        rows = []
        shared = 0
        for i, j in hits:
            x, y = tx[i].tolist(), ty[j].tolist()
            if set(x).intersection(y):
                shared += 1
                continue
            rows.append([int(px[i]), int(py[j]), *sorted(x), *sorted(y)])
        records.append(dict(pair=[a, b], triangles=sorted(rows), excluded_incident=shared))
    return records


def _state(ob, arm, helpers, spec, regions, factor, probe, *, check):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(graph)
    mesh = ev.data
    state = _mesh_state(ev)
    keys = ob.data.shape_keys
    state['keys'] = {k.name: float(k.value) for k in keys.key_blocks} if keys else {}
    state['invalid_drivers'] = _driver_errors(ob, arm)
    state['helpers'] = {obj.name: _mesh_state(obj.evaluated_get(graph)) for obj in helpers}
    state['warnings'] = [w.message for mod in ev.modifiers if mod.type == 'NODES' for w in mod.node_warnings]
    state['gain'] = float(probe.value) if probe else None
    if not check:
        return state
    points = _points(mesh)
    world = _world(points, ev.matrix_world, factor)
    tri, poly = _surface(mesh)
    _require(all(len(mask) == len(mesh.polygons) for mask in regions.values()), 'changing topology')
    region = regions[spec.get('movable', spec['pairs'][0][0])]
    fixed = np.ones(len(points), bool)
    fixed[tri[region[poly]]] = False
    state['protected_position'] = _digest(points[fixed])
    state['protected_count'] = int(fixed.sum())
    loops = _get(mesh.loops, 'vertex_index')
    normal = _get(mesh.corner_normals, 'vector', 3, np.float32)
    state['protected_normals'] = _digest(normal[fixed[loops]])
    _require(all(i < len(points) for i in spec.get('landmarks', [])), 'landmark outside evaluated mesh')
    state['landmarks'] = {str(i): world[i].tolist() for i in spec.get('landmarks', [])}
    state['contacts'] = _overlaps(tri, poly, regions, world, spec['pairs'])
    return state


def _show_helpers(objects, stack):
    """Expose only named objects' ancestor chains, restoring every changed flag."""
    layer = bpy.context.view_layer
    def clear(item, field):
        if getattr(item, field):
            stack.callback(setattr, item, field, True)
            setattr(item, field, False)
    def visit(node):
        children = [visit(c) for c in node.children]
        if any(children) or any(o.name in node.collection.objects for o in objects):
            clear(node, 'exclude')
            clear(node, 'hide_viewport')
            clear(node.collection, 'hide_viewport')
            return True
        return False
    if not objects:
        return
    visit(layer.layer_collection)
    layer.update()
    for ob in objects:
        clear(ob, 'hide_viewport')
        if ob.hide_get():
            stack.callback(ob.hide_set, True)
            ob.hide_set(False)
        for mod in ob.modifiers:
            if mod.type == 'SHRINKWRAP' and not mod.show_viewport:
                stack.callback(setattr, mod, 'show_viewport', False)
                mod.show_viewport = True
    layer.update()
    _require(all(ob.visible_get() for ob in objects), 'helper not visible in active view layer')


def _toggle(ob, switch, enabled, amount):
    ob[switch['enabled']] = enabled
    ob[switch['strength']] = amount
    ob.update_tag()


def sample(spec, *, branch='source', emit=None, active_enabled=True):
    """Evaluate all cases on the current background file, then restore touched RNA values.

    emit(row) is optional. No file access or deferred bpy references in the result.
    Only use on an isolated process: dependency-graph evaluation dirties runtime caches.
    """
    started = perf_counter()
    _require(bpy.app.background and bpy.context.mode == 'OBJECT', 'background object mode required')
    _require(branch in ('source', 'candidate'), 'branch')
    ob = bpy.data.objects[spec['object']]
    arm = bpy.data.objects[spec['armature']]
    helpers = [bpy.data.objects[n] for n in spec.get('helpers', [])]
    _require(arm.type == 'ARMATURE' and all(o.type == 'MESH' for o in [ob, *helpers]), 'object types')
    _require(all(not o.library and not o.data.library for o in [ob, arm, *helpers]), 'linked sampling target')
    factor = 1000.*bpy.context.scene.unit_settings.scale_length
    subdivision = spec.get('subdivision')
    sub = ob.modifiers[subdivision['modifier']] if subdivision else None
    levels = subdivision['levels'] if subdivision else [None]
    switch = spec.get('switch') if branch == 'candidate' else None
    controls = {k: (arm.pose.bones[v['bone']], 'XYZ'.index(v['axis']), v['scale'])
                for k, v in spec['controls'].items()}
    rows = []
    probe = None

    def pose(values):
        for name, (bone, axis, scale) in controls.items():
            bone.location[axis] = values.get(name, 0.)*scale
        bpy.context.view_layer.update()
        result = {k: float(b.location[i]) for k, (b, i, _) in controls.items()}
        for name, (_, _, scale) in controls.items():
            _require(math.isclose(result[name], values.get(name, 0.)*scale, rel_tol=1e-6, abs_tol=1e-10),
                     'control overridden '+name)
        return result

    with ExitStack() as stack:
        stack.callback(bpy.context.view_layer.update)
        _show_helpers(helpers, stack)
        # Restore controls and reevaluate while helpers are still visible.
        # Otherwise an excluded child retains the last pose's world matrix.
        stack.callback(bpy.context.view_layer.update)
        if sub:
            _require(sub.type == 'SUBSURF' and sub.show_viewport, 'subdivision modifier')
            stack.callback(setattr, sub, 'levels', sub.levels)
        for bone, _, _ in controls.values():
            stack.callback(setattr, bone, 'location', bone.location.copy())
        if switch:
            enabled, amount = ob[switch['enabled']], ob[switch['strength']]
            _require(type(enabled) is bool and type(amount) is float, 'switch must address bool and float')
            stack.callback(_toggle, ob, switch, enabled, amount)
            if 'probe' in switch:
                target = switch['probe']
                input_id = target['input']
                _require(input_id.startswith('Socket_') and input_id[7:].isdigit(), 'probe socket')
                probe = getattr(ob.modifiers[target['modifier']].properties.inputs, input_id)
                path = probe.path_from_id('value')
                matches = [f for f in ob.animation_data.drivers if f.data_path == path] if ob.animation_data else []
                _require(len(matches) == 1 and not matches[0].mute, 'missing or muted probe driver')
        for level in levels:
            if sub:
                sub.levels = level
                _require(sub.levels == level, 'subdivision clamped')
            if switch:
                _toggle(ob, switch, False, float(switch['amount']))
            pose({})
            regions = _partition(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()), spec['regions'], factor)
            regions_sha = {k: _digest(mask) for k, mask in regions.items()}
            for row in spec['samples']:
                observed = pose(row['values'])
                inputs = (ob, arm, helpers, spec, regions, factor, probe)
                record = dict(id=row['id'], level=level, pressure=row.get('pressure', False),
                              requires_clear=row.get('requires_clear', []), controls=observed, regions=regions_sha)
                if switch:
                    record['off'] = _state(*inputs, check=False)
                    _toggle(ob, switch, bool(active_enabled), float(switch['amount']))
                record['active'] = _state(*inputs, check=True)
                if switch:
                    _toggle(ob, switch, False, float(switch['amount']))
                    restored = _state(*inputs, check=False)
                    record['residual'] = [k for k in restored if record['off'][k] != restored[k]]
                rows.append(record)
                if emit is not None:
                    emit(record)
        drivers = _drivers(ob, arm)
    schedule = [[r['id'], level, r.get('pressure', False), r.get('requires_clear', [])]
                for level in levels for r in spec['samples']]
    result = dict(version=1, branch=branch, spec_sha256=_hash(spec), build=bpy.app.build_hash.decode(),
                  scene=bpy.context.scene.name, view_layer=bpy.context.view_layer.name,
                  frame=bpy.context.scene.frame_current_final, mm_per_unit=factor, drivers=drivers,
                  schedule=schedule, pairs=spec['pairs'], switch_requested='switch' in spec,
                  active_enabled=bool(active_enabled) if switch else None,
                  rows=rows, seconds=perf_counter()-started)
    _hash(result)
    return result


def _difference(old, new):
    _require(old['pair'] == new['pair'], 'different contact regions')
    previous = set(map(tuple, old['triangles']))
    current = set(map(tuple, new['triangles']))
    old_faces, new_faces = ({t[:2] for t in s} for s in (previous, current))
    introduced = [sorted({p[k] for p in new_faces}-{p[k] for p in old_faces}) for k in (0, 1)]
    return dict(pair=old['pair'], before=len(previous), after=len(current), kept=len(previous & current),
                added=len(current-previous), removed=len(previous-current),
                old_polygon_pairs=len(old_faces), current_polygon_pairs=len(new_faces),
                added_polygon_pairs=[list(pair) for pair in sorted(new_faces-old_faces)],
                removed_polygon_pairs=[list(pair) for pair in sorted(old_faces-new_faces)],
                new_participating_faces=introduced)


def _changed(a, b):
    return sorted(k for k in a if k not in b or a[k] != b[k])


def compare(source, candidate):
    """Compare two complete sample() reports. Reject mismatched schedules rather than zip-truncating.

    An unchanged polygon pair may move among tessellated triangles. This is reported
    independently from newly affected polygons. Pressure rows are diagnostic only.
    """
    _require(source['branch'] == 'source' and candidate['branch'] == 'candidate', 'report branches')
    for field in ('version', 'spec_sha256', 'build', 'scene', 'view_layer', 'frame', 'mm_per_unit',
                  'schedule', 'pairs', 'switch_requested'):
        _require(source[field] == candidate[field], 'mismatched '+field)
    _require(source['rows'] and len(source['rows']) == len(candidate['rows']), 'incomplete reports')
    for data in (source, candidate):
        _require(data['schedule'] == [[r['id'], r['level'], r['pressure'], r['requires_clear']]
                                      for r in data['rows']], 'incomplete schedule')
        for record in data['rows']:
            _require(data['pairs'] == [item['pair'] for item in record['active']['contacts']],
                     'incomplete pair list')
            _require(('off' in record) == (data['branch'] == 'candidate' and data['switch_requested']),
                     'incomplete switch test')
    changed_drivers = _changed(source['drivers'], candidate['drivers'])
    added_drivers = sorted(set(candidate['drivers'])-set(source['drivers']))
    failures = []
    pressure = []
    rows = []
    if changed_drivers:
        failures.append(dict(reason='existing_drivers_changed', paths=changed_drivers))
    if any(candidate['drivers'][p]['muted'] or not candidate['drivers'][p]['valid'] for p in added_drivers):
        failures.append(dict(reason='new_driver_unavailable'))
    seen = set()
    for a, b in zip(source['rows'], candidate['rows']):
        for field in ('id', 'level', 'pressure', 'requires_clear', 'controls', 'regions'):
            _require(a[field] == b[field], 'different '+field)
        key = (a['id'], a['level'])
        _require(key not in seen, 'duplicate row')
        seen.add(key)
        x, y = a['active'], b['active']
        _require(x['topology'] == y['topology'] and x['vertices'] == y['vertices'], 'evaluated topology changed')
        _require(x['contacts'] and len(x['contacts']) == len(y['contacts']), 'incomplete contact table')
        row = dict(id=a['id'], level=a['level'], pressure=a['pressure'], failures=[],
                   changed_helpers=_changed(x['helpers'], y['helpers']), changed_keys=_changed(x['keys'], y['keys']),
                   positions_changed=x['position'] != y['position'], gain=y['gain'], contacts=[],
                   invalid_drivers=y['invalid_drivers'], warnings=y['warnings'],
                   protected_diff=[k for k in ('uv', 'uv_roles', 'materials', 'matrix', 'protected_position',
                                                'protected_normals', 'protected_count') if x[k] != y[k]],
                   landmarks_mm={k: dict(before=v, after=y['landmarks'][k],
                                         displacement=math.dist(v, y['landmarks'][k]))
                                 for k, v in x['landmarks'].items()})
        for item in ('changed_helpers', 'changed_keys', 'invalid_drivers', 'warnings', 'protected_diff'):
            if row[item]:
                row['failures'].append(item)
        if 'off' in b:
            off = b['off']
            row['disabled_gain'] = off['gain']
            row['residual'] = b['residual']
            row['disabled_diff'] = [k for k in ('position', 'normals', 'matrix', 'topology', 'uv', 'uv_roles',
                                                'materials', 'helpers', 'invalid_drivers', 'warnings') if x[k] != off[k]]
            if _changed(x['keys'], off['keys']):
                row['disabled_diff'].append('keys')
            if row['residual'] or row['disabled_diff'] or off['gain'] not in (None, 0.):
                row['failures'].append('switch_residual')
        for old, new in zip(x['contacts'], y['contacts']):
            diff = _difference(old, new)
            diff['requires_clear'] = diff['pair'] in a['requires_clear']
            row['contacts'].append(diff)
            if diff['requires_clear'] and diff['after']:
                row['failures'].append('remaining:'+str(diff['pair']))
            if diff['added_polygon_pairs']:
                row['failures'].append('new_polygon_pair:'+str(diff['pair']))
        if row['failures']:
            (pressure if row['pressure'] else failures).append(dict(id=key[0], level=key[1], reasons=row['failures']))
        rows.append(row)
    regular_count = sum(not row['pressure'] for row in rows)
    _require(regular_count > 0, 'no regular samples')
    return dict(complete=True, passed=not failures, failures=failures, pressure_failures=pressure, rows=rows,
                summary=dict(regular=regular_count, pressure=len(rows)-regular_count, added_drivers=added_drivers,
                             changed_drivers=changed_drivers, source_seconds=source['seconds'],
                             candidate_seconds=candidate['seconds']),
                scope='Discrete viewport poses only. Blender BVH overlap counts, not penetration depth. '
                      'Shared-index triangles excluded. Current scene, supplied controls, named helpers '
                      '(exposed with Shrinkwrap enabled), and fixed zero-control region masks only. '
                      'No continuous motion or render certification.')
