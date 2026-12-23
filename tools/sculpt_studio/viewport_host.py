"""Private Blender desktop. Apply, redraw and capture the same live object."""
from pathlib import Path
import json
import math
import os
import re
import sys
import time
import traceback
import bpy
from mathutils import Vector
import numpy as np

sys.dont_write_bytecode=True
TOOLS=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(TOOLS),str(TOOLS/'blenderctl')]
from sculpt_studio.viewport_capture import _find_v3d, _capture_rgb, _atomic_json, _clean_viewport_chrome, save_rgb_png
import agent_sculpt_workflow_addon as addon
from agent_sculpt_workflow_addon import brush_ui, core, surface, workbench as wb
from sculpt_studio.viewport_save import save, protected, eval_state
from protocol import digest

directory=Path(sys.argv[sys.argv.index("--session-dir")+1])
idle=float(sys.argv[sys.argv.index("--idle-timeout")+1])
src=None
obj=None
rev=0
saved_state=None
saved_token=None
original=None
initial_eval=None
initial_uv_arrays=None
initial_raw_uv_hashes=None
initial_eval_x_sign=None
default_shading=None
last=time.monotonic()
busy=False


def _sync_eval(target):
    rig=target.find_armature()
    if rig:rig.update_tag()
    target.update_tag()
    bpy.context.view_layer.update()
    bpy.context.evaluated_depsgraph_get().update()


def _uv_arrays(mesh):
    return {uv.name: core.read(uv.data, "uv", 2, np.float32).copy() for uv in mesh.uv_layers}


def _uv_diff_report(target):
    if initial_uv_arrays is None:
        return None
    ev_mesh=surface.evaluated(target)
    now_uvs=_uv_arrays(ev_mesh)
    raw_now={uv.name: surface._hash(core.read(uv.data, "uv", 2, np.float32)) for uv in target.data.uv_layers}
    layers={}
    for name in sorted(set(initial_uv_arrays) | set(now_uvs)):
        a=initial_uv_arrays.get(name)
        b=now_uvs.get(name)
        if a is None or b is None or a.shape != b.shape:
            layers[name]=dict(shape_before=None if a is None else list(a.shape),
                              shape_after=None if b is None else list(b.shape))
            continue
        diff_mask=a != b
        if diff_mask.any():
            abs_d=np.abs(a.astype(np.float64)-b.astype(np.float64))
            ia=a.view(np.int32)
            ib=b.view(np.int32)
            ulp=np.abs(ia.astype(np.int64)-ib.astype(np.int64))
            layers[name]=dict(
                changed_floats=int(diff_mask.sum()),
                total_floats=int(a.size),
                max_abs_diff=float(abs_d.max()),
                max_ulp_diff=int(ulp[diff_mask].max()),
                raw_uv_unchanged=(initial_raw_uv_hashes or {}).get(name) == raw_now.get(name),
            )
    return layers


def phase(tag):
    _atomic_json(directory/'daemon_status.json',dict(phase=tag,pid=os.getpid(),revision=rev))


def verify():
    if not src or digest(Path(src['file']))!=src['expected_sha256'].lower():
        raise ValueError("工作副本已被外部改变，请重新核对")


def frame(space,options):
    if 'light' in options:
        light=options['light']
        if light not in ('flat','studio','matcap'):
            raise ValueError('视口照明可选 flat（轮廓）、studio（转面）或 matcap（曲率高光）')
        space.shading.light=light.upper()
        if light=='flat':
            space.shading.show_cavity=False
            space.shading.show_shadows=False
        elif default_shading is not None:
            space.shading.show_cavity=default_shading['show_cavity']
            space.shading.show_shadows=default_shading['show_shadows']
            if light=='studio':
                space.shading.studio_light=default_shading['studio_light']
    if 'matcap' in options:
        matcap=options['matcap']
        if not isinstance(matcap,str) or not matcap.strip():
            raise ValueError('matcap 须为非空内置文件名（如 check_rim_dark.exr）')
        space.shading.light='MATCAP'
        try:
            space.shading.studio_light=matcap
        except (TypeError, ValueError) as exc:
            raise ValueError('无效的 matcap 名称：'+matcap) from exc
    if 'cavity' in options:
        cav=options['cavity']
        if type(cav) is not bool:
            raise ValueError('cavity 须使用布尔值')
        space.shading.show_cavity=cav
        if cav:
            space.shading.cavity_type='BOTH'
            space.shading.cavity_ridge_factor=1.2
            space.shading.cavity_valley_factor=1.2
        elif default_shading is not None:
            space.shading.cavity_type=default_shading['cavity_type']
    if 'shadows' in options:
        sh=options['shadows']
        if type(sh) is not bool:
            raise ValueError('shadows 须使用布尔值')
        space.shading.show_shadows=sh
    angle=options.get("angle")
    custom_dir=options.get("direction")
    if angle and custom_dir is not None:
        raise ValueError("请不要同时指定 angle 和 direction")
    vec=None
    if angle:
        vec={'front':(0,-1,0),'back':(0,1,0),'right':(1,0,0),'left':(-1,0,0),
             'top':(0,0,1),'bottom':(0,0,-1),'three':(.75,-1,.25),'cut':(.42,-.68,1.25),
             'front45':(1,-1,0),'front45_right':(1,-1,0),'front45_left':(-1,-1,0),
             'back45':(1,1,0),'back45_right':(1,1,0),'back45_left':(-1,1,0)}.get(angle)
        if not vec:raise ValueError("未知视角")
    elif custom_dir is not None:
        if (not isinstance(custom_dir,(list,tuple)) or len(custom_dir)!=3 or
                not all(type(x) in (int,float) and math.isfinite(x) for x in custom_dir)):
            raise ValueError("direction 须为三个有限实数向量 [x, y, z]")
        v=Vector(tuple(float(x) for x in custom_dir))
        if v.length<=1e-9:
            raise ValueError("direction 不能为零向量")
        vec=tuple(v)
    if vec is not None:
        space.region_3d.view_rotation=Vector(tuple(-x for x in vec)).to_track_quat('-Z','Y')
        space.region_3d.view_perspective='ORTHO'
    if 'focus' in options:space.region_3d.view_location=Vector(options['focus'])
    if 'distance' in options:
        d=float(options['distance'])
        if not math.isfinite(d) or d<=0:raise ValueError('视距必须为正')
        space.region_3d.view_distance=d
        space.clip_start=max(1e-6,d/2000)
        space.clip_end=max(1000.,d*50)
    space.region_3d.update()


def open_object(options,space):
    global obj,original,initial_eval,initial_uv_arrays,initial_raw_uv_hashes,initial_eval_x_sign,default_shading
    if bpy.app.version!=(5,3,0) or bpy.app.build_hash.decode()!='02f0899d78e3':
        raise RuntimeError('需要 Blender 5.3.0 02f0899d78e3')
    layer=bpy.context.view_layer
    obj=layer.objects.get(options['object'])
    if not obj or obj.type!='MESH':raise ValueError('当前视图层内没有该网格')
    if bpy.context.mode!='OBJECT':
        if not bpy.ops.object.mode_set.poll() or bpy.ops.object.mode_set(mode='OBJECT')!={'FINISHED'}:
            raise ValueError('无法在工作副本退出当前模式 '+bpy.context.mode)
    for other in list(bpy.context.selected_objects):other.select_set(False)
    obj.hide_set(False)
    if not obj.visible_get():raise ValueError('先在副本中显示目标物体及其集合')
    obj.select_set(True)
    layer.objects.active=obj
    _clean_viewport_chrome(space)
    for name in ('show_floor','show_axis_x','show_axis_y','show_axis_z','show_cursor',
                 'show_bones','show_extras','show_relationship_lines','show_outline_selected',
                 'show_text','show_stats','show_object_origins','show_object_origins_all'):
        if hasattr(space.overlay,name):setattr(space.overlay,name,False)
    space.shading.light='STUDIO'
    space.shading.single_color=(.58,.66,.70)
    space.shading.background_type='VIEWPORT'
    space.shading.background_color=(.046,.058,.074)
    default_shading=dict(
        show_cavity=bool(space.shading.show_cavity),
        show_shadows=bool(space.shading.show_shadows),
        studio_light=str(space.shading.studio_light),
        cavity_type=str(space.shading.cavity_type),
    )
    # Sample protected and evaluated baseline BEFORE entering local_view with the exact same refresh as save().
    _sync_eval(obj)
    original=protected(obj)
    initial_eval=eval_state(obj)
    ev_mesh=surface.evaluated(obj)
    initial_uv_arrays=_uv_arrays(ev_mesh)
    initial_raw_uv_hashes={uv.name: surface._hash(core.read(uv.data, "uv", 2, np.float32)) for uv in obj.data.uv_layers}
    ev_co=core.coords(ev_mesh.vertices)
    ev_span=float(np.abs(ev_co[:,0]).max()) if len(ev_co) else 0.
    ev_tol=max(1e-5*ev_span, 4.*np.finfo(np.float32).eps*ev_span)
    initial_eval_x_sign=np.where(ev_co[:,0]>ev_tol,1,np.where(ev_co[:,0]<-ev_tol,-1,0)).astype(np.int8)
    if not space.local_view:bpy.ops.view3d.localview(frame_selected=False)
    bpy.ops.view3d.view_selected(use_all_regions=False)
    frame(space,{'angle':'front',**options.get('camera',{})})
    layer.update()
    wb.run(obj,'start')
    if 'layer_name' in options:
        label=options['layer_name']
        if (not isinstance(label,str) or not label.strip() or len(label.encode())>63
                or not label.isprintable() or (obj.data.shape_keys and label in obj.data.shape_keys.key_blocks)):
            raise ValueError('请填写未使用的工作层名称，最长 63 字节')
        wb._current.label=label
    if 'protect_keys' in options:
        wb._current.set_protected_keys(options['protect_keys'], tol=options.get('protect_keys_tol', 1e-6))
    if 'rigid_groups' in options or 'rigid_face_sets' in options:
        if 'rigid_groups' in options and 'rigid_face_sets' in options:
            raise ValueError('open 请单独指定 rigid_groups 或 rigid_face_sets')
        rspec = dict(op='set')
        if 'rigid_groups' in options:
            rspec['groups'] = options['rigid_groups']
        if 'rigid_face_sets' in options:
            rspec['face_sets'] = options['rigid_face_sets']
        if 'rigid_blend' in options:
            rspec['blend'] = options['rigid_blend']
        wb._current.set_rigid(rspec, show_view=False)
    return dict(groups=[g.name for g in obj.vertex_groups],materials=[s.name for s in obj.material_slots],
                face_sets='.sculpt_face_set' in obj.data.attributes,has_rig=obj.find_armature() is not None,
                protected_keys=list(wb._current.protected_keys),
                protected_key_verts=int(wb._current.locked_verts.sum()),
                rigid_verts=int(wb._current.rigid_verts.sum()) if wb._current.rigid_verts is not None else 0,
                rigid_blend=int(wb._current.rigid_blend))


def edit_token(cur):
    return (cur.xyz,cur.mask,cur.sets)


def save_controls(scales, folder):
    """Evaluate and save a reversible starting rig, before any brush is used."""
    rig=obj.find_armature()
    if (not rig or rig.library or rig.data.library or rig.data.users!=1 or
            rig.data.pose_position!='POSE' or len(rig.users_scene)!=1):
        raise ValueError('需要本地独立的姿态骨架')
    ad=rig.animation_data
    if not isinstance(scales,dict) or not scales or (ad and (ad.action or ad.nla_tracks)):
        raise ValueError('请提供非空的控件缩放，先排除动作与 NLA')
    original_scale={}
    for name,values in scales.items():
        b=rig.pose.bones.get(name)
        if (not b or not b.custom_shape or b.bone.use_deform or not b.parent
                or any(b.lock_scale) or not isinstance(values,list) or len(values)!=3
                or not all(type(n) in (int,float) and math.isfinite(n) and n>0 for n in values)
                or (ad and any(d.data_path==b.path_from_id('scale') for d in ad.drivers))):
            raise ValueError('请使用可缩放、无驱动的非根控制骨和三个正倍率 '+name)
        original_scale[name]=list(b.scale)
    protected(obj,original)
    try:
        for name,values in scales.items():
            rig.pose.bones[name].scale=values
        _sync_eval(obj)
        actual=eval_state(obj)
        if actual['witness']!=initial_eval['witness']:
            old,now=initial_eval['witness'],actual['witness']
            names={'topology':'拓扑','uv':'UV','active_uv':'活动 UV','material':'材质分区'}
            changed=[names.get(k,k) for k in sorted(set(old)|set(now)) if old.get(k)!=now.get(k)]
            diag=dict(before=old,after=now)
            if old.get('uv')!=now.get('uv'):
                diag['uv_diff']=_uv_diff_report(obj)
            _atomic_json(folder/'evaluated-difference.json', diag)
            raise ValueError('控件缩放改变了求值后的'+'、'.join(changed)+'，已保留对照并停止保存')
        if actual['position']==initial_eval['position']:
            raise ValueError('控件缩放未改变可见网格，停止保存')
        applied={name:list(rig.pose.bones[name].scale) for name in scales}
        if not all(np.allclose(applied[n],v,rtol=1e-6,atol=0) for n,v in scales.items()):
            raise ValueError('控件缩放与请求不符')
        result=save(obj,folder,None,controls=applied)
    finally:
        for name,values in original_scale.items():
            rig.pose.bones[name].scale=values
        _sync_eval(obj)
        protected(obj,original)
        restored=eval_state(obj)
        if restored!=initial_eval:
            diff=[k for k in sorted(set(initial_eval)|set(restored)) if initial_eval.get(k)!=restored.get(k)]
            raise ValueError('原架未能复原（差异：'+'、'.join(diff)+'），请检查姿态与驱动')
    verify()
    return dict(**result,controls=applied,previous_scales=original_scale,
                session_restored=True,source_protected=True)


def state():
    st=wb.run(obj,'status') if obj else {}
    active=wb._current
    dirty=False
    if active:
        baseline=saved_token if saved_token is not None else (active.base,*active.saved[:2])
        dirty=bool(active.pending or any(a is not b for a,b in zip(edit_token(active),baseline)))
    return dict(**st,revision=rev,dirty=dirty,saved_revision=saved_state)


def execute(action,params,folder,space,region):
    global saved_state,saved_token,rev
    p=dict(params)
    extra={}
    if action=='open':
        verify()
        extra=open_object(p,space)
    elif action=='status':return {}
    elif not obj:raise ValueError('未载入工作副本')
    elif action=='audit':
        cur=wb._current
        cur.guard()
        return cur.audit(p, eval_x_sign=initial_eval_x_sign)
    elif action=='save':
        verify()
        if set(p)-{'fitting','controls','review_hide','review_wire'} or len(p)>1:
            raise ValueError('请单独另存基型、审形视图或标定稿')
        cur=wb._current
        if 'controls' in p:
            if cur.pending or cur.cut or cur.layer or state()['dirty'] or cur.history or cur.future:
                raise ValueError('仅控件基型需在未做雕刻、面组和遮罩修改的新会话中保存')
        elif cur.pending or cur.cut or not cur.layer or np.array_equal(cur.xyz,cur.base):
            raise ValueError('需有已确认的改形，先退出截面并确认或撤回试笔')
        cur.guard()
        if cur.hide_mod:raise ValueError('保存前请先恢复被隐藏区域')
        cur.show('solid')
        rv=space.region_3d
        camera=(rv.view_rotation.copy(),rv.view_location.copy(),rv.view_distance,rv.view_perspective)
        suspended_inspect=cur.suspend_inspect()
        suspended_view_hide=cur.suspend_view_hide()
        if space.local_view:bpy.ops.view3d.localview(frame_selected=False)
        try:
            _sync_eval(obj)
            if 'controls' in p:
                return save_controls(p['controls'],folder)
            protected(obj,original,cur.layer)
            actual=eval_state(obj)
            if actual['witness']!=initial_eval['witness']:
                old,now=initial_eval['witness'],actual['witness']
                names={'topology':'拓扑','uv':'UV','active_uv':'活动 UV','material':'材质分区'}
                changed=[names.get(k,k) for k in sorted(set(old)|set(now)) if old.get(k)!=now.get(k)]
                diag=dict(before=old,after=now)
                if old.get('uv')!=now.get('uv'):
                    diag['uv_diff']=_uv_diff_report(obj)
                _atomic_json(folder/'evaluated-difference.json', diag)
                raise ValueError("修改器求值后的"+"、".join(changed)+"发生改变，已保留对照并停止保存")
            if actual['position']==initial_eval['position']:
                raise ValueError("工作层没有改变求值表面，请检查遮罩与修改器")
            if 'fitting' in p:
                from sculpt_studio.fitting_copy import fitting_copy
                # Calibrate only a guarded copy. Never keep subsequent brush picks
                # in a different coordinate space from the working cage.
                with fitting_copy(obj,p['fitting'],space) as fitted:
                    rv.view_rotation,rv.view_location,rv.view_distance,rv.view_perspective=camera
                    rv.update()
                    extra=save(obj,folder,cur.layer,fitting=fitted)
                protected(obj,original,cur.layer)
                if eval_state(obj)!=actual:
                    raise ValueError('退出制版审形后工作网格与保存前不一致')
                extra['fitting']=fitted
                extra['session_restored']=True
            elif 'review_hide' in p or 'review_wire' in p:
                # Local View ends before a portable save. Explicitly retain
                # only the requested view-layer hides, without removing assets.
                wire='review_wire' in p
                names=p['review_wire' if wire else 'review_hide']
                if (not isinstance(names,list) or not all(isinstance(n,str) and n for n in names)
                        or len(names)!=len(set(names))):
                    raise ValueError('请填写不重复的审形隐藏物体名称')
                items=[bpy.context.view_layer.objects.get(n) for n in names]
                if not all(q and q!=obj and q.type=='MESH' and q.visible_get() for q in items):
                    raise ValueError('只能临时隐藏当前可见的其他网格')
                overlay=space.overlay
                previous=(overlay.show_overlays, overlay.show_wireframes, overlay.wireframe_threshold)
                try:
                    for q in items:q.hide_set(True)
                    # Persist native viewport overlays only, never a wire modifier.
                    overlay.show_overlays=wire
                    if wire:
                        overlay.show_wireframes=True
                        overlay.wireframe_threshold=1.
                    rv.view_rotation,rv.view_location,rv.view_distance,rv.view_perspective=camera
                    rv.update()
                    bpy.context.view_layer.update()
                    protected(obj,original,cur.layer)
                    if eval_state(obj)!=actual:
                        raise ValueError('隐藏后改变了工作网格')
                    extra=save(obj,folder,cur.layer,review_hide=names)
                finally:
                    for q in items:q.hide_set(False)
                    overlay.show_overlays,overlay.show_wireframes,overlay.wireframe_threshold=previous
                    bpy.context.view_layer.update()
                    protected(obj,original,cur.layer)
                extra.update(review_hide=names,session_restored=True)
                if wire:extra['review_wire']=True
            else:
                extra=save(obj,folder,cur.layer)
            extra['source_protected']=True
            verify()
        finally:
            cur.resume_view_hide(suspended_view_hide)
            cur.resume_inspect(suspended_inspect)
            if not space.local_view:bpy.ops.view3d.localview(frame_selected=False)
            rv.view_rotation,rv.view_location,rv.view_distance,rv.view_perspective=camera
            rv.update()
        saved_state=rev
        saved_token=edit_token(cur)
    else:
        cam=p.pop('camera',None)
        if cam:frame(space,cam)
        if action in ('select', 'rigid') and 'pick' in p:
            x,y=map(float,p.pop('pick'))
            if not (0<x<1 and 0<y<1):raise ValueError("拾取用视口左上为原点的归一化坐标")
            f,center=brush_ui._pick(bpy.context,obj,region,(x*region.width,(1-y)*region.height))
            p['seed_face']=f
            p['center']=list(center)
        if action=='view':
            subsurf=p.pop('subsurf',None)
            shade_flat=p.pop('shade_flat',None)
            if subsurf is not None or shade_flat is not None:
                wb._current.guard()
                wb._current.set_inspect(subsurf=subsurf,shade_flat=shade_flat)
            if p:
                wb.run(obj,'view',p)
        elif action=='view_hide':
            wb.run(obj,'view_hide',p)
        elif action=='reset':
            label=wb._current.label
            protected_keys=list(wb._current.protected_keys)
            wb.run(obj,'reset')
            wb.run(obj,'start')
            wb._current.label=label
            if protected_keys:
                wb._current.set_protected_keys(protected_keys)
            saved_token=None
            saved_state=None
        else:wb.run(obj,action,p)
        if action not in ('view','view_hide'):rev+=1
    return extra


def run_job(path,req):
    global busy,last,src
    action=req['action']
    params=dict(req.get('params',{}))
    no_shot=params.pop('no_shot',False)
    started=time.monotonic()
    stage='init'
    result={}
    snap=None
    def respond(ok,error=None):
        global busy,last
        try:st=state()
        except Exception:st={}
        payload={**st,**result,"ok":ok,"seconds":round(time.monotonic()-started,4)}
        if error:payload['error']=error
        try:
            _atomic_json(folder/'receipt.json',payload)
            _atomic_json(directory/'responses'/path.name,payload)
            phase('ready')
        finally:
            last=time.monotonic()
            busy=False
    def tick():
        global src
        nonlocal stage,result,snap
        try:
            if stage=='init':
                if type(no_shot) is not bool:
                    raise ValueError('no_shot 须使用布尔值')
                if no_shot and action=='open':
                    raise ValueError('open 必须返回初始视口图，不支持 no_shot')
                if req.get('revision') not in (None,rev):raise ValueError('会话已变化，请查 status')
                if action=='open':
                    if src:raise ValueError("禁止覆盖正在使用的场景")
                    src=params['source']
                    verify()
                    bpy.ops.wm.open_mainfile(filepath=src['file'],load_ui=False,use_scripts=False)
                    stage='maximize'
                    return .25
                stage='work'
            window,area,region,space=_find_v3d()
            if not space:raise RuntimeError("隔离窗口无 3D 视口")
            if stage=='maximize':
                stage='work'
                if len(window.screen.areas)>1:
                    with bpy.context.temp_override(window=window,area=area,region=region):
                        bpy.ops.screen.screen_full_area(use_hide_panels=True)
                    return .25
            if stage=='work':
                with bpy.context.temp_override(window=window,area=area,region=region):
                    result=execute(action,params,folder,space,region)
                    if action not in ('status','audit'):
                        bpy.context.view_layer.update()
                        area.tag_redraw()
                if action in ('status','audit') or no_shot:
                    if no_shot:
                        result.update(view=None,camera=dict(focus=list(space.region_3d.view_location),
                                      distance=space.region_3d.view_distance),pid=os.getpid())
                    respond(True)
                    return None
                stage='redraw'
                return .20
            if stage=='redraw':
                area.tag_redraw()
                stage='shot'
                return .15
            rgb=_capture_rgb(window,region)
            if np.ptp(rgb)<=1:
                raise RuntimeError("视口未能绘制，需重新观察")
            file=folder/'view.png'
            save_rgb_png(rgb,file)
            result.update(view=str(file),camera=dict(focus=list(space.region_3d.view_location),
                          distance=space.region_3d.view_distance),pid=os.getpid())
            respond(True)
        except Exception as exc:
            traceback.print_exc()
            respond(False,str(exc))
        return None
    jid=req.get('job') or path.stem
    if not re.fullmatch('[0-9a-f]{32}|req-[0-9]+-[0-9a-f]+',jid):raise ValueError("invalid request")
    folder=directory/'steps'/jid
    folder.mkdir(parents=True,exist_ok=False)
    _atomic_json(folder/'request.json',req)
    busy=True
    phase('working')
    bpy.app.timers.register(tick,first_interval=.01,persistent=True)


def poll():
    if busy:return .04
    if (directory/'stop.request').exists() or time.monotonic()-last>idle:
        phase('stopped')
        try:
            # Clear dirty in-memory blend before quitting so Blender never dumps a ~25 MB quit.blend.
            bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        except Exception:
            pass
        bpy.ops.wm.quit_blender()
        return None
    for p in sorted((directory/'requests').glob('*.json')):
        try:
            # Claim before processing. A just-published file may be briefly
            # locked by the Windows writer. Never report a failure and then
            # replay the same operation on the next tick.
            claimed=p.rename(p.with_suffix('.read'))
        except (PermissionError, FileNotFoundError):
            return .06
        try:
            data=json.loads(claimed.read_bytes())
            try:
                claimed.unlink()
            except OSError:
                pass
            run_job(p,data)
        except Exception as e:
            traceback.print_exc()
            _atomic_json(directory/'responses'/p.name,dict(ok=False,error=str(e)))
        break
    return .055


bpy.context.preferences.view.show_splash=False
bpy.context.preferences.filepaths.use_auto_save_temporary_files=False
bpy.context.preferences.system.use_gpu_subdivision=False
addon.register()
phase('ready')
bpy.app.timers.register(poll,first_interval=.1,persistent=True)

