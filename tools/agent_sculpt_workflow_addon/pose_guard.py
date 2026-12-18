"""Restricted pose correction on a disposable background copy. No saving or file access.

Caller supplies a validated sculpt_pose_schema recipe and original vertex allowance.
Any exception during application invalidates that working process; do not save it.
The preflight binds a fixed snapshot and two test poses. Re-run it after any change.
"""
from contextlib import contextmanager
import hashlib
import json

import bpy
import numpy as np

from . import identity


def _check(ok, message):
    if not ok:
        raise ValueError('Pose guard: '+message)


def _digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def _array(seq, field, width=1, dtype=np.int32):
    a = np.empty(len(seq)*width, dtype)
    seq.foreach_get(field, a)
    return a.reshape(-1, width) if width != 1 else a


def _xyz(mesh):
    points = _array(mesh.vertices, 'co', 3, np.float32)
    _check(np.isfinite(points).all(), 'non-finite evaluated mesh')
    return points


def _topology(mesh):
    h = hashlib.sha256()
    for seq, key, width in ((mesh.edges, 'vertices', 2), (mesh.loops, 'vertex_index', 1),
                            (mesh.loops, 'edge_index', 1), (mesh.polygons, 'loop_total', 1)):
        h.update(_array(seq, key, width).tobytes())
    return h.hexdigest()


def _fmt(value):
    return repr(float(value)).removesuffix('.0')


def _expression(spec):
    terms, limits = [], []
    for i, control in enumerate(spec['controls']):
        part = 'c%d/%s' % (i, _fmt(control['scale']))
        terms.append(_fmt(control['weight'])+'*min(1,'+part+')')
        limits.append(part)
    if spec.get('manual'):
        limits.append('1+abs(m)/'+_fmt(spec['manual']['scale']))
    high = limits[0] if len(limits) == 1 else 'max('+','.join(limits)+')'
    ramp = '('+'+'.join(terms)+'-'+_fmt(spec['threshold'])+')/'+_fmt(spec['span'])
    guard = '('+_fmt(spec['limit'])+'-'+high+')/'+_fmt(spec['fade'])
    expr = 'onoff*gain*max(0,min(1,'+guard+'))*(.5-.5*cos(pi*max(0,min(1,'+ramp+'))))'
    _check(len(expr) <= 255, 'driver expression too long')
    return expr


def _inputs(obj, spec):
    _check(bpy.app.background and obj.type == 'MESH' and not obj.is_evaluated and obj.mode == 'OBJECT',
           'requires original mesh in background object mode')
    rig = bpy.context.view_layer.objects.get(spec['armature'])
    _check(rig and rig.type == 'ARMATURE' and any(m.type == 'ARMATURE' and m.object == rig and
           m.show_viewport for m in obj.modifiers), 'wrong armature')
    _check(obj.data.users == 1 and rig.data.users == 1 and not any(x.library or x.override_library
           for x in (obj, obj.data, rig, rig.data)), 'linked or shared source')
    keys = obj.data.shape_keys
    if keys:
        _check(keys.users == 1 and not keys.library and keys.use_relative and
               keys.reference_key == keys.key_blocks[0] and keys.reference_key.relative_key == keys.reference_key,
               'invalid reference key')
        _check(np.array_equal(_array(keys.reference_key.data, 'co', 3, np.float32), _xyz(obj.data)),
               'reference key differs from original mesh')
    for owner in (obj, rig, keys):
        ad = getattr(owner, 'animation_data', None)
        if ad:
            _check(not ad.action and not ad.nla_tracks, 'active action or NLA requires separate replay')
            _check(all(f.driver.is_valid and f.is_valid for f in ad.drivers), 'invalid existing driver')
    _check(all(k not in obj for k in (spec['strength'], spec['enabled'])), 'property name collision')
    channels = []
    for item in spec['controls']+([spec['manual']] if 'manual' in spec else []):
        bone = rig.pose.bones.get(item['bone'])
        axis = 'XYZ'.index(item['axis'])
        _check(bone is not None and bone.location[axis] == 0., 'requires neutral control '+item['bone'])
        channels.append((bone, axis, item['scale']))
    return rig, channels


def _eval(ob):
    return ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data


def _weight(ob, index, group):
    group_id = ob.vertex_groups[group].index
    return next((g.weight for g in ob.data.vertices[index].groups if g.group == group_id), 0.)


def _pose(channels, count, amount):
    for i, (bone, axis, scale) in enumerate(channels):
        bone.location[axis] = float(scale*amount) if i < count else 0.
    bpy.context.view_layer.update()
    _check(all(b.location[axis] == np.float32(scale*amount if i < count else 0.)
               for i, (b, axis, scale) in enumerate(channels)), 'control overridden')


@contextmanager
def _probe(obj, indices):
    """Transport a point mask through a separate object, never touch shared geometry."""
    probe = obj.copy()
    mesh = None
    try:
        mesh = obj.data.copy()
        probe.data = mesh
        _check(not mesh.shape_keys or mesh.shape_keys != obj.data.shape_keys, 'probe shares shape keys')
        attr = mesh.attributes.new('PoseGuardProbe', 'FLOAT', 'POINT')
        mask = np.zeros(len(mesh.vertices), np.float32)
        mask[indices] = 1.
        attr.data.foreach_set('value', mask)
        bpy.context.scene.collection.objects.link(probe)
        bpy.context.view_layer.update()
        yield probe, attr.name
    finally:
        bpy.data.objects.remove(probe, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        bpy.context.view_layer.update()


def _direction(points, config):
    p, q, a, b = points[config['anchors']].astype(float)
    v = (p-q)-(a-b)*config['slope']
    size = np.linalg.norm(v)
    _check(size > 1e-9, 'direction collapsed')
    return v/size


def recipe(obj, spec, allowed):
    """Return a signature binding the raw source, controls, evaluated layers and point scope."""
    bpy.context.view_layer.update()
    rig, channels = _inputs(obj, spec)
    sub = obj.modifiers.get(spec['subdivision'])
    _check(sub and sub.type == 'SUBSURF' and sub == obj.modifiers[-1] and sub.show_viewport
           and sub.show_render and not sub.use_adaptive_subdivision, 'expected final fixed subdivision')
    levels = [cfg['level'] for cfg in spec['levels']]
    _check(sub.levels in levels and sub.render_levels in levels, 'incomplete subdivision scope')
    _check(spec['layer'] not in obj.modifiers and
           (not obj.data.shape_keys or spec['layer'] not in obj.data.shape_keys.key_blocks),
           'layer name collision')
    _check(spec['group'] in obj.vertex_groups and spec['group'] not in obj.data.attributes,
           'missing or shadowed weight group')
    source = identity.snapshot(obj)
    n = source['vertices']
    indices = np.asarray(allowed)
    _check(indices.ndim == 1 and indices.size and indices.dtype.kind in 'iu' and
           indices.min() >= 0 and indices.max() < n and len(np.unique(indices)) == len(indices),
           'invalid allowance')
    indices = np.sort(indices.astype(np.int32))
    anchors = spec['direction']['anchors']
    _check(max(anchors) < n, 'anchor outside cage')
    _check(all(_weight(obj, i, spec['group']) > spec['min_weight'] for i in anchors),
           'anchor outside source group')
    linear = np.asarray(obj.matrix_world, float)[:3, :3]
    scales = np.linalg.svd(linear, compute_uv=False)
    _check(scales[-1] > 1e-9 and scales[0]/scales[-1] < 1.000001, 'nonuniform world scale')
    mm = float(scales[0])*bpy.context.scene.unit_settings.scale_length*1000.
    proof = dict(source=_digest(source), allowed_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                 allowed_count=len(indices), expression=_expression(spec), mm_per_local=mm,
                 rig=rig.name, levels=[], build=bpy.app.build_hash.decode())
    _check(proof['build'] == '02f0899d78e3', 'unverified Blender host')
    old_level = sub.levels
    initial = [(bone, bone.location.copy()) for bone, _, _ in channels]
    try:
        with _probe(obj, indices) as (probe, attr):
            for cfg in spec['levels']:
                sub.levels = probe.modifiers[sub.name].levels = cfg['level']
                selected = cfg['indices']
                data = dict(level=cfg['level'], indices=list(selected), states=[])
                for amount in (0., 1.):
                    _pose(channels, len(spec['controls']), amount)
                    current = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    actual = current.data
                    marked = _eval(probe)
                    size = len(actual.vertices)
                    _check(max(selected+anchors) < size < 8_388_608 and size == len(marked.vertices),
                           'out-of-range evaluated index')
                    topo = _topology(actual)
                    points = _xyz(actual)
                    _check(topo == _topology(marked) and np.array_equal(points, _xyz(marked)),
                           'marker probe differs from evaluation')
                    propagated = marked.attributes.get(attr)
                    _check(propagated and propagated.domain == 'POINT' and propagated.data_type == 'FLOAT',
                           'allowance attribute lost')
                    values = _array(propagated.data, 'value', dtype=np.float32)[selected]
                    _check(np.all(values >= .999999), 'evaluated support escapes allowed cage')
                    weights = [_weight(current, i, spec['group']) for i in selected+anchors]
                    _check(min(weights) > spec['min_weight'], 'wrong evaluated layer')
                    if amount:
                        _check(data['topology'] == topo and data['count'] == size, 'pose-dependent topology')
                    data.update(topology=topo, count=size)
                    data['states'].append(dict(pose=amount, position=hashlib.sha256(points.tobytes()).hexdigest(),
                                               direction=_direction(points, spec['direction']).tolist(),
                                               support_min=float(values.min()), weight_min=float(min(weights))))
                proof['levels'].append(data)
    finally:
        sub.levels = old_level
        for bone, location in initial:
            bone.location = location
        bpy.context.view_layer.update()
    _check(len({d['count'] for d in proof['levels']}) == len(levels), 'ambiguous density')
    changed = identity.diff(source, identity.snapshot(obj))
    _check(not changed, 'source changed during preflight: '+str(changed))
    proof['signature'] = _digest([proof, {k: v for k, v in spec.items() if k != 'signature'}])
    _check(spec.get('signature', proof['signature']) == proof['signature'], 'stale source or pose recipe')
    return proof


def _graph(spec, proof):
    """P04 graph with public Geometry input first, a separate gain and no external assets."""
    tree = bpy.data.node_groups.new(spec['layer'], 'GeometryNodeTree')
    tree.is_modifier = True
    tree.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    gain = tree.interface.new_socket(name='避让量', in_out='INPUT', socket_type='NodeSocketFloat')
    gain.default_value, gain.min_value, gain.max_value = 0., 0., 1.
    tree.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def socket(sockets, name):
        return next(s for s in sockets if s.enabled and (s.identifier == name or s.name == name))

    # The UI may translate new datablock names, while the background copy
    # uses the factory locale. Keep identifiers stable and labels readable.
    counters = {}

    def node(kind, label, x, y, inputs=None, **options):
        item = tree.nodes.new(kind)
        base = item.bl_rna.name
        index = counters.get(base, 0)
        counters[base] = index + 1
        item.name = base if not index else f"{base}.{index:03d}"
        item.location = (x, y)
        item.label = label
        for key, value in options.items():
            setattr(item, key, value)
        for key, value in (inputs or {}).items():
            inlet = socket(item.inputs, key)
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, inlet)
            else:
                inlet.default_value = value
        return lambda name: socket(item.outputs, name)

    def math(label, x, y, op, a, b):
        inputs = {'Value': a, 'Value_001': b}
        if op == 'COMPARE':
            inputs['Value_002'] = .1
        return node('ShaderNodeMath', label, x, y, inputs, operation=op)('Value')

    def boolean(label, x, y, op, a, b):
        return node('FunctionNodeBooleanMath', label, x, y, {'Boolean': a, 'Boolean_001': b},
                    operation=op)('Boolean')

    def reduce_mask(terms, x, y):
        gap = 235
        while len(terms) > 1:
            terms = [boolean('允许点合并', x, y-i*gap, 'OR', terms[i], terms[i+1])
                     if i+1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
            gap *= 2
            x += 220
        return terms[0]

    source = node('NodeGroupInput', '原求值网格', -1750, 560)
    geo = source('Geometry')
    count = node('GeometryNodeAttributeDomainSize', '网格点数', -1500, 570,
                 {'Geometry': geo}, component='MESH')('Point Count')
    index = node('GeometryNodeInputIndex', '求值点号', -1500, 260)('Index')
    flags = []
    y = 700
    width = (max(len(cfg['indices']) for cfg in proof['levels'])-1).bit_length()
    for row in proof['levels']:
        valid = math(str(row['level'])+' 级细分', -1240, y, 'COMPARE', count, row['count'])
        terms = [math('点 '+str(i), -1240, y-235*(j+1), 'COMPARE', index, i)
                 for j, i in enumerate(row['indices'])]
        selected = reduce_mask(terms, -1020, y-320)
        flags.append(boolean('匹配已核验点数', -1010+220*width, y, 'AND', valid, selected))
        y -= 235*(len(terms)+1)
    mask = reduce_mask(flags, -780+220*width, 500)
    x = -300+220*width
    group = node('GeometryNodeInputNamedAttribute', '原权重组', x-240, -450,
                 {'Name': spec['group']}, data_type='FLOAT')('Attribute')
    permitted = math('权重下限', x, -450, 'GREATER_THAN', group, spec['min_weight'])
    selection = boolean('限制到已核验分组', x+220, 400, 'AND', mask, permitted)
    pos = node('GeometryNodeInputPosition', '姿态局部坐标', -1500, y-250)('Position')
    direction = spec['direction']
    p, q, a, b = [node('GeometryNodeFieldAtIndex', '方向参考 '+str(i), -1240, y-250*j,
                       {'Index': i, 'Value': pos}, data_type='FLOAT_VECTOR', domain='POINT')('Value')
                  for j, i in enumerate(direction['anchors'])]

    def vec(op, label, x, y, a, b=None):
        inputs = {'Vector': a}
        if b is not None:
            inputs['Scale' if op == 'SCALE' else 'Vector_001'] = b
        return node('ShaderNodeVectorMath', label, x, y, inputs, operation=op)('Vector')

    base = vec('SUBTRACT', '主方向', -990, y, p, q)
    axis = vec('SUBTRACT', '随姿态变化的轴', -990, y-490, a, b)
    slope = vec('SCALE', '仰角修正', -770, y-490, axis, direction['slope'])
    vector = vec('SUBTRACT', '局部避让方向', -550, y-280, base, slope)
    unit = vec('NORMALIZE', '单位方向', -330, y-280, vector)
    distance = math('满值毫米转局部单位', x+220, -500, 'MULTIPLY', source('避让量'),
                    direction['distance_mm']/proof['mm_per_local'])
    offset = vec('SCALE', '实际偏移', x+450, -500, unit, distance)
    result = node('GeometryNodeSetPosition', '局部点位避让', x+670, 560,
                  {'Geometry': geo, 'Selection': selection, 'Offset': offset})('Geometry')
    node('NodeGroupOutput', '保留原拓扑', x+910, 560, {'Geometry': result})
    return tree, gain.identifier


def _wire(obj, target, spec, rig, channels):
    expr = _expression(spec)
    enabled, strength = spec['enabled'], spec['strength']
    obj[enabled] = True
    obj[strength] = 1.
    obj.id_properties_ui(enabled).update(default=True, description='关闭后回到原姿态。改动控制、点序或细分后须重新核验。')
    obj.id_properties_ui(strength).update(default=1., min=0., max=1., soft_min=0., soft_max=1.,
                                          description='弱化后可能重新相交。请按实际姿态复核。')
    f = target.driver_add('value')
    driver = f.driver
    driver.type = 'SCRIPTED'
    paths = [(k, obj, '["'+bpy.utils.escape_identifier(name)+'"]')
             for k, name in (('onoff', enabled), ('gain', strength))]
    paths.extend(('c'+str(i) if i < len(spec['controls']) else 'm', rig,
                  bone.path_from_id('location')+'['+str(axis)+']') for i, (bone, axis, _) in enumerate(channels))
    for key, owner, path in paths:
        var = driver.variables.new()
        var.name = key
        var.type = 'SINGLE_PROP'
        var.targets[0].id = owner
        var.targets[0].data_path = path
    driver.expression = expr
    obj.update_tag()
    rig.update_tag()
    target.id_data.update_tag()
    bpy.context.view_layer.update()
    _check(driver.is_simple_expression and driver.is_valid and driver.expression == expr and
           f.is_valid and not f.mute and target.value == 0., 'unverified driver or nonzero rest gain')
    return f


def attach_key(obj, key, spec):
    """Attach the same trigger to a just-created, undriven final relative key.

    Caller owns the original signature, allowed displacement and new key verification.
    The key must already have been appended. Never call this on an existing layer.
    """
    rig, channels = _inputs(obj, spec)
    keys = obj.data.shape_keys
    _check(keys and key == keys.key_blocks[-1] and key != keys.reference_key and
           key.relative_key == keys.reference_key and key.name == spec['layer'] and
           key.value == 0 and not key.mute, 'expected an appended inactive relative key')
    path = key.path_from_id('value')
    _check(not keys.animation_data or not any(f.data_path == path for f in keys.animation_data.drivers),
           'key already driven')
    f = _wire(obj, key, spec, rig, channels)
    return dict(added_keys=[key.name], added_modifiers=[], added_drivers=[['KEY', f.data_path, f.array_index]],
                added_properties=[spec['enabled'], spec['strength']], guard=dict(expression=f.driver.expression))


def apply(obj, spec, allowed):
    """Require an exact prior recipe; add an append-only GN layer in memory."""
    _check(spec.get('signature'), 'missing preflight signature')
    proof = recipe(obj, spec, allowed)
    rig, channels = _inputs(obj, spec)
    active = next((m for m in obj.modifiers if m.is_active), None)
    tree, identifier = _graph(spec, proof)
    mod = obj.modifiers.new(spec['layer'], 'NODES')
    mod.node_group = tree
    _check(mod.name == spec['layer'] and tree.users == 1 and mod == obj.modifiers[-1], 'modifier mismatch')
    if active:
        active.is_active = True
    socket = getattr(mod.properties.inputs, identifier)
    curve = _wire(obj, socket, spec, rig, channels)
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    _check(not list(ev.modifiers[mod.name].node_warnings), 'geometry node warnings')
    level = obj.modifiers[spec['subdivision']].levels
    row = next(item for item in proof['levels'] if item['level'] == level)
    _check(_topology(ev.data) == row['topology'] and
           hashlib.sha256(_xyz(ev.data).tobytes()).hexdigest() == row['states'][0]['position'],
           'unexpected rest deformation')
    proof.update(node_group=tree.name, probe={'modifier': mod.name, 'input': identifier},
                 limitations='Fixed evaluated indices, original point order and calibrated density only. '
                             'Point count plus group weight is not a runtime identity test.')
    return dict(added_keys=[], added_modifiers=[mod.name],
                added_drivers=[['OBJECT', curve.data_path, curve.array_index]],
                added_properties=[spec['enabled'], spec['strength']], guard=proof)
