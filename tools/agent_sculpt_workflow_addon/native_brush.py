# SPDX-License-Identifier: GPL-3.0-or-later
"""One native sculpt stroke on a disposable, isolated world-space mesh patch.

From regular Python or Blender background Python, call run(request, new_dir).
vertices and trajectory (one or more surface hits) share the same world units
as radius. faces use zero-based patch indices. indices maps patch -> source.
allowed, protected and optional mask use source indices. protected and mask
override allowed. normal points toward the viewer. A success contains sparse
[source_index, dx, dy, dz] world deltas, never mesh replacements. The caller
must validate the source snapshot again and convert world displacements into
the appropriate local/rest space before replay. This does not invert a rig.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

_BUILD = '02f0899d78e3'
_BRUSHES = ('Draw', 'Smooth', 'Crease Sharp')
_PREFIX = 'AgentSculpt_'
_MODULE = Path(__file__).resolve()
_WORKSPACE = _MODULE.parents[2]
_HOST = Path(os.environ.get('BLENDER_EXE', ''))


def _num(x):
    return type(x) in (int, float) and -1e12 <= x <= 1e12


def _vec(x):
    return isinstance(x, list) and len(x) == 3 and all(_num(n) for n in x)


def _ids(values, name):
    if (not isinstance(values, list) or not all(type(i) is int and 0 <= i < 2**31 for i in values)
            or len(set(values)) != len(values)):
        raise ValueError('expected unique non-negative indices: ' + name)
    return set(values)


def _validate(req):
    keys = {'vertices', 'faces', 'indices', 'allowed', 'protected', 'brush', 'direction',
            'normal', 'radius', 'strength', 'trajectory'}
    if not isinstance(req, dict) or not keys <= set(req) <= keys | {'mask'}:
        raise ValueError('expected explicit geometry, source domains and brush parameters')
    v, f, path = req['vertices'], req['faces'], req['trajectory']
    if not isinstance(v, list) or not 3 <= len(v) <= 120000 or not all(map(_vec, v)):
        raise ValueError('expected 3 to 120000 finite xyz patch vertices')
    if not isinstance(f, list) or not 1 <= len(f) <= 240000:
        raise ValueError('expected one to 240000 faces')
    if any(not isinstance(row, list) or not 3 <= len(row) <= 64 or
           any(type(i) is not int or not 0 <= i < len(v) for i in row) or
           len(set(row)) != len(row) for row in f) or sum(map(len, f)) > 1000000:
        raise ValueError('invalid face or corner budget')
    ids = _ids(req['indices'], 'indices')
    if len(ids) != len(v):
        raise ValueError('source mapping must be one-to-one')
    for key in ('allowed', 'protected', 'mask'):
        if not _ids(req.get(key, []), key) <= ids:
            raise ValueError(key + ' contains unknown source vertex')
    if not _vec(req['normal']) or math.hypot(*req['normal']) < 1e-8:
        raise ValueError('expected a nonzero viewing normal')
    if not isinstance(path, list) or not 1 <= len(path) <= 256 or not all(map(_vec, path)):
        raise ValueError('expected 1 to 256 world-space surface hits')
    for key, low, high in [('radius', 1.e-9, 1.e8), ('strength', 0., 1.)]:
        if not _num(req[key]) or not low <= req[key] <= high:
            raise ValueError('invalid ' + key)
    if not isinstance(req['brush'], str) or not isinstance(req['direction'], str):
        raise ValueError('brush and direction must be strings')


def _write(path, payload):
    with path.open('x', encoding='utf8') as fh:
        json.dump(payload, fh, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _failure(reason, **details):
    return dict(ok=False, reason=reason, deltas=[], evidence=details)


def run(request, output_dir, *, timeout=60):
    """Run via the existing Win32 desktop launcher; no interactive fallback.

    output_dir must not exist. Malformed requests raise ValueError. Operational
    failures are reported as ok=False and never return mergeable deltas.
    """
    _validate(request)
    if not _num(timeout) or not 1 <= timeout <= 300:
        raise ValueError('invalid timeout')
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = out / 'sculpt-request.json'
    raw = out / 'sculpt-worker.json'
    _write(source, request)
    digest = _digest(source)
    process = None
    try:
        if os.name != 'nt' or not _HOST.is_absolute() or not _HOST.is_file():
            result = _failure('HOST_UNAVAILABLE')
        elif request['brush'] not in _BRUSHES:
            result = _failure('BRUSH_UNSUPPORTED', supported=list(_BRUSHES))
        elif request['direction'] not in ('NORMAL', 'INVERT') or (
                request['brush'] == 'Smooth' and request['direction'] != 'NORMAL'):
            result = _failure('DIRECTION_UNSUPPORTED')
        else:
            runner = _WORKSPACE / 'tools/viewport_preview/desktop_runner.py'
            spec = importlib.util.spec_from_file_location('_agent_sculpt_desktop', runner)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            nonce = _PREFIX + uuid.uuid4().hex
            argv = [str(_HOST), '--factory-startup', '--disable-autoexec', '--offline-mode',
                    '-p', '0', '0', '1152', '896', '-t', '4', '--python-exit-code', '13',
                    '--python', str(_MODULE), '--', nonce, str(source), digest]
            process = module.run_on_isolated_desktop(
                argv, desktop_prefix=nonce, timeout_seconds=timeout,
                log_path=str(out / 'sculpt-stdout.log'), cwd=str(out))
            if process['timed_out']:
                result = _failure('WORKER_TIMEOUT')
            elif process['exit_code'] or not raw.is_file():
                result = _failure('WORKER_FAILED')
            elif _digest(source) != digest:
                result = _failure('INPUT_CHANGED')
            else:
                result = json.loads(raw.read_text(encoding='utf8'))
                if (result['evidence']['desktop'] != process['desktop'] or
                        result['evidence']['pid'] != process['pid'] or
                        result['evidence']['request_sha256'] != digest or
                        result['evidence']['build'] != _BUILD):
                    result = _failure('WORKER_IDENTITY_MISMATCH')
                if result['ok']:
                    allowed = set(request['allowed']) - set(request['protected']) - set(request.get('mask', ()))
                    ids = [row[0] for row in result['deltas']]
                    if (not ids or len(ids) != len(set(ids)) or not set(ids) <= allowed or
                            not all(_vec(row[1:]) for row in result['deltas'])):
                        result = _failure('INVALID_WORKER_DELTAS')
    except (ImportError, OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
        result = _failure('ISOLATION_OR_WORKER_ERROR', detail=str(exc))
    result.update(process=process, request_sha256=digest)
    _write(out / 'sculpt-result.json', result)
    return result


def _desktop():
    import ctypes
    from ctypes import wintypes
    user = ctypes.WinDLL('user32', use_last_error=True)
    user.GetThreadDesktop.argtypes = [wintypes.DWORD]
    user.GetThreadDesktop.restype = wintypes.HANDLE
    handle = user.GetThreadDesktop(ctypes.windll.kernel32.GetCurrentThreadId())
    buf = ctypes.create_unicode_buffer(256)
    size = wintypes.DWORD()
    user.GetUserObjectInformationW.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                               wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    if not user.GetUserObjectInformationW(handle, 2, buf, ctypes.sizeof(buf), ctypes.byref(size)):
        raise RuntimeError('cannot verify private desktop')
    return buf.value


def _mask_and_hits(req, mesh, coords, path, view, ev):
    """Check first hit and visibility on the supplied patch, not the full scene."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    tree = BVHTree.FromPolygons(coords.tolist(), req['faces'])
    depth = float(np.max(coords @ view)) + 2.0
    n = Vector(view)

    def hit(pt):
        point = Vector(pt)
        origin = point + (depth - point.dot(n)) * n
        p, normal, face, dist = tree.ray_cast(origin, -n)
        if p is None:
            return None, None, None
        return int(face), (p - point).length, normal.dot(n)

    checks = [hit(p) for p in path]
    ev.update(hits=[{'face': f, 'offset_radii': d, 'alignment': a} for f, d, a in checks],
              hit=all(f is not None and d <= .05 and a > .05 for f, d, a in checks))
    if not ev['hit']:
        return None
    # Capsule around each consecutive pair. Reject back layers by a first-hit
    # test at each eligible vertex, even if the user selected both layers.
    inside = np.zeros(len(coords), np.bool_)
    for a, b in zip(path, np.vstack((path[1:], path[-1:]))):
        tangent = b - a
        local = coords - a
        length_sq = float(tangent @ tangent)
        if length_sq > 1.e-12:
            t = np.clip(np.einsum('ij,j->i', local, tangent) / length_sq, 0, 1)
            local -= t[:, None] * tangent
        inside |= np.einsum('ij,ij->i', local, local) <= 1
    allowed = set(req['allowed']) - set(req['protected']) - set(req.get('mask', ()))
    domain = np.array([i in allowed for i in req['indices']])
    writable = domain & inside
    candidates = int(writable.sum())
    for i in np.flatnonzero(writable):
        f, d, a = hit(coords[i])
        if f is None or d > 2e-4 or a <= .05:
            writable[i] = False
    ev.update(requested_count=len(req['allowed']), protected_count=len(req['protected']),
              explicit_mask_count=len(req.get('mask', ())), capsule_count=int(inside.sum()),
              depth_rejected=candidates - int(writable.sum()), writable_count=int(writable.sum()),
              masked_count=int((~writable).sum()), mask_sha256=hashlib.sha256(writable.tobytes()).hexdigest())
    attr = mesh.attributes.new('.sculpt_mask', 'FLOAT', 'POINT')
    attr.data.foreach_set('value', (~writable).astype(np.float32))
    mesh.update()
    return writable

def _measure(req, obj, before, writable, normal, ev):
    import numpy as np
    mesh = obj.data
    ev['topology_intact'] = (len(mesh.vertices) == len(before) and len(mesh.polygons) == len(req['faces'])
                             and all(list(p.vertices) == f for p, f in zip(mesh.polygons, req['faces'])))
    if not ev['topology_intact']:
        return 'TOPOLOGY_CHANGED', []
    after = np.empty(before.size, np.float32)
    mesh.vertices.foreach_get('co', after)
    after = after.reshape(-1, 3).astype(float)
    if not np.isfinite(after).all():
        return 'NONFINITE_OUTPUT', []
    delta = (after - before) * req['radius']
    distance = np.linalg.norm(delta, axis=1)
    moved = np.flatnonzero(distance > 0)
    off = moved[~writable[moved]]
    signed = delta @ normal
    sign = (-1 if req['direction'] == 'INVERT' else 1) * (-1 if req['brush'] == 'Crease Sharp' else 1)
    expected = sign if req['brush'] != 'Smooth' else None
    signed_total = float(signed.sum())
    direction_ok = expected is None or signed_total * sign > distance.sum() * .01
    ev.update(changed=len(moved), peak_world=float(distance.max()), signed_total_world=signed_total,
              direction_ok=bool(direction_ok), expected_sign=expected,
              outside_count=len(off), outside_indices=[req['indices'][i] for i in off[:32]],
              outside_peak_world=float(distance[off].max()) if len(off) else 0.,
              tangential_fraction=float(max(0, 1 - (signed @ signed) / (distance @ distance))) if len(moved) else 0.)
    if len(off):
        return 'MASK_OR_DOMAIN_VIOLATION', []
    if not writable.any():
        return 'FULLY_MASKED', []
    if not len(moved) or distance.max() <= req['radius'] * 1.e-7:
        return 'NO_MOVEMENT', []
    if not direction_ok:
        return 'WRONG_DIRECTION', []
    if req['brush'] == 'Smooth':
        # Tangent-plane roughness proxy. Evaluate on identical fixed vertices.
        edges = np.empty(len(mesh.edges) * 2, np.int32)
        mesh.edges.foreach_get('vertices', edges)
        a, b = edges.reshape(-1, 2).T
        def rough(p):
            height = p @ normal
            total = np.bincount(a, height[b], len(p)) + np.bincount(b, height[a], len(p))
            count = np.bincount(a, minlength=len(p)) + np.bincount(b, minlength=len(p))
            return float(np.mean(((height - total / np.maximum(count, 1))[writable]) ** 2))
        ev.update(rough_before=rough(before), rough_after=rough(after))
        if ev['rough_after'] >= ev['rough_before']:
            return 'NO_SMOOTHING_GAIN', []
    return None, [[req['indices'][i], *delta[i].tolist()] for i in moved]


def _worker():
    import bpy
    import numpy as np
    from mathutils import Vector
    from bpy_extras.view3d_utils import location_3d_to_region_2d

    nonce, filename, digest = sys.argv[sys.argv.index('--') + 1:]
    source = Path(filename)
    desk = _desktop()
    if (not nonce.startswith(_PREFIX) or not desk.startswith(nonce + '_') or
            bpy.app.background or bpy.data.filepath or _digest(source) != digest or
            '--factory-startup' not in sys.argv or '--disable-autoexec' not in sys.argv or
            '--offline-mode' not in sys.argv or Path(bpy.app.binary_path).resolve() != _HOST):
        raise RuntimeError('isolated factory desktop required')
    req = json.loads(source.read_text(encoding='utf8'))
    _validate(req)
    start = time.monotonic()
    ev = dict(desktop=desk, pid=os.getpid(), request_sha256=digest, build=bpy.app.build_hash.decode(),
              brush=req['brush'], direction=req['direction'], redraws=0, operator_invoked=False)
    state = {}

    def finish(reason=None, deltas=None):
        ev.update(elapsed_s=time.monotonic() - start)
        _write(source.with_name('sculpt-worker.json'),
               dict(ok=not reason, reason=reason, deltas=deltas or [], evidence=ev))
        # This disposable process owns only the synthetic patch. Blender's
        # normal interactive quit writes a shared TEMP/quit.blend even with
        # periodic autosave off. Exit only this verified private worker after
        # the response file is closed. Never execute in an existing session.
        os._exit(0)

    def drawn():
        if bpy.context.area == state['area'] and bpy.context.region == state['region']:
            ev['redraws'] += 1

    def setup():
        try:
            if ev['build'] != _BUILD:
                return finish('UNSUPPORTED_BUILD')
            bpy.context.preferences.filepaths.use_auto_save_temporary_files = False
            for other in bpy.context.scene.objects:
                other.hide_set(True)
                other.select_set(False)
            coords = np.asarray(req['vertices'], float)
            path = np.asarray(req['trajectory'], float)
            center = (path.min(axis=0) + path.max(axis=0)) / 2
            coords = ((coords - center) / req['radius']).astype(np.float32).astype(float)
            path = (path - center) / req['radius']
            normal = np.asarray(req['normal'], float)
            normal /= np.linalg.norm(normal)
            if np.max(np.abs(coords)) > 50000:
                return finish('PATCH_PRECISION_LIMIT')
            mesh = bpy.data.meshes.new('StrokePatch')
            mesh.from_pydata(coords.tolist(), [], req['faces'])
            if mesh.validate() or any(p.area <= 0 for p in mesh.polygons):
                return finish('INVALID_GEOMETRY')
            obj = bpy.data.objects.new('StrokePatch', mesh)
            bpy.context.collection.objects.link(obj)
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            writable = _mask_and_hits(req, mesh, coords, path, normal, ev)
            if writable is None:
                return finish('MISS_OR_OCCLUDED')
            w = bpy.context.window_manager.windows[0]
            area = next(a for a in w.screen.areas if a.type == 'VIEW_3D')
            region = next(r for r in area.regions if r.type == 'WINDOW')
            rv = area.spaces.active.region_3d
            rv.view_perspective = 'ORTHO'
            rv.view_rotation = Vector(normal).to_track_quat('Z', 'Y')
            rv.view_location = (0, 0, 0)
            rv.view_distance = max(4., np.linalg.norm(path, axis=1).max() + 2.)
            state.update(window=w, area=area, region=region, rv=rv, obj=obj,
                         coords=coords, path=path, normal=normal, writable=writable)
            with bpy.context.temp_override(window=w, area=area, region=region):
                bpy.ops.object.mode_set(mode='SCULPT')
                ts = bpy.context.tool_settings.sculpt
                if not ts.brush or ts.brush.name != req['brush']:
                    asset = 'brushes/essentials_brushes-mesh_sculpt.blend/Brush/' + req['brush']
                    ev['activation'] = sorted(bpy.ops.brush.asset_activate(
                        asset_library_type='ESSENTIALS', relative_asset_identifier=asset))
                if not ts.brush or ts.brush.name != req['brush']:
                    return finish('BRUSH_UNAVAILABLE')
                brush = ts.brush
                ev['asset_type'] = brush.sculpt_brush_type
                brush.use_unified_size = False
                brush.use_unified_strength = False
                brush.use_locked_size = 'VIEW'
                brush.strength = req['strength']
                brush.use_pressure_strength = False
                brush.use_pressure_size = False
                ts.use_symmetry_x = ts.use_symmetry_y = ts.use_symmetry_z = False
                state['handler'] = bpy.types.SpaceView3D.draw_handler_add(drawn, (), 'WINDOW', 'POST_PIXEL')
                area.tag_redraw()
            bpy.app.timers.register(stroke, first_interval=.16)
        except Exception as exc:
            ev['detail'] = str(exc)
            finish('SETUP_FAILED')

    def stroke():
        try:
            if not ev['redraws']:
                if time.monotonic() - start > 15:
                    return finish('NO_VIEWPORT_DRAW')
                state['area'].tag_redraw()
                return .1
            bpy.types.SpaceView3D.draw_handler_remove(state['handler'], 'WINDOW')
            w, a, r, rv = (state[k] for k in ('window', 'area', 'region', 'rv'))
            with bpy.context.temp_override(window=w, area=a, region=r):
                rv.update()
                def project(v):
                    return location_3d_to_region_2d(r, rv, Vector(v))
                axis = rv.view_rotation @ Vector((1, 0, 0))
                pixels = (project(axis) - project((0, 0, 0))).length
                # Blender sizes orthographic views on the long edge. Fit the
                # projected path including the brush disk to both region axes.
                origin = project((0, 0, 0))
                extent = np.max([np.abs(np.asarray(project(p)-origin)) for p in state['path']], axis=0)
                margins = np.minimum(np.asarray(origin), [r.width, r.height]-np.asarray(origin))-2.
                if np.min(margins) <= 0 or not np.isfinite(pixels) or pixels <= 0:
                    return finish('VIEWPORT_RADIUS_LIMIT')
                ratio = float(np.max((extent + pixels) / margins))
                if ratio > 1.0:
                    rv.view_distance *= ratio * 1.025
                    rv.update()
                    pixels = (project(axis) - project((0, 0, 0))).length
                ev['fit_scale'] = float(max(1., ratio * 1.025 if ratio > 1 else 1.))
                # Blender 5.3 defines Brush.size as diameter, in pixels.
                diameter = round(2 * pixels)
                radius = diameter / 2
                if not 8 <= radius <= 500:
                    return finish('VIEWPORT_RADIUS_LIMIT')
                brush = bpy.context.tool_settings.sculpt.brush
                brush.size = diameter
                if brush.size != diameter or abs(brush.strength - req['strength']) > 1.e-6:
                    return finish('BRUSH_SETTINGS_MISMATCH')
                ev.update(radius_px=radius, brush_diameter_px=diameter,
                          effective_world_radius=radius * req['radius'] / pixels,
                          unified_size=brush.use_unified_size, unified_strength=brush.use_unified_strength,
                          strength=brush.strength, view=[list(x) for x in rv.view_matrix],
                          projection=[list(x) for x in rv.window_matrix], resolution=[r.width, r.height])
                points = []
                for i, p in enumerate(state['path']):
                    xy = project(p)
                    if not xy or xy.x < radius or xy.y < radius or xy.x > r.width-radius or xy.y > r.height-radius:
                        return finish('TRAJECTORY_OUT_OF_VIEW')
                    points.append(dict(name='Hit', location=list(p), mouse=list(xy), mouse_event=list(xy),
                                       pressure=1., size=diameter, x_tilt=0., y_tilt=0., time=i*.06, is_start=i==0))
                if not bpy.ops.sculpt.brush_stroke.poll():
                    return finish('BRUSH_CONTEXT_UNAVAILABLE')
                ev['operator_invoked'] = True
                status = bpy.ops.sculpt.brush_stroke(stroke=points, mode=req['direction'],
                                                     override_location=False, ignore_background_click=False)
                ev['operator'] = sorted(status)
                bpy.ops.object.mode_set(mode='OBJECT')
            reason, deltas = _measure(req, state['obj'], state['coords'], state['writable'], state['normal'], ev)
            if 'FINISHED' not in status:
                return finish('OPERATOR_REJECTED')
            finish(reason, deltas)
        except Exception as exc:
            ev['detail'] = str(exc)
            finish('STROKE_FAILED')

    bpy.app.timers.register(setup, first_interval=.15)


if __name__ == '__main__' and '--' in sys.argv:
    _worker()
