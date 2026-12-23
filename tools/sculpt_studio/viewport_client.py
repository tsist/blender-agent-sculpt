"""Public isolated viewport editor. One command per visible, reviewable change."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid
import time

TOOLS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOOLS))
from viewport_preview import session_manager as sm

ACTIONS="open status audit view view_hide select mask faceset hide rigid section unsection brush replace adjust cancel accept undo redo reset save close".split()


def main():
    p=argparse.ArgumentParser(description="0.7.0 · 同窗雕刻。open 指向独立副本，可设 layer_name、protect_keys 与 rigid_groups/rigid_face_sets。每步默认返回同窗 PNG，非 open 动作可传 no_shot=true 跳过截图加速。view 支持 mode=wire/solid/weights/mask/face_sets/rigid、subsurf=false、shade_flat=true、light=studio/flat/matcap、cavity=true、angle/direction。select 支持 exclude_groups/require_groups/exclude_face_sets/exclude_materials 组合筛选。rigid 标记乳头/肚脐等细部地标，大形变形时刚性跟随且平滑过渡、不胀大变形。view_hide 按顶点组名或通配符独立隐藏遮挡肢体，不冲毁雕刻遮罩且保存时自动暂撤。audit 只读汇报改动量、跨键重叠、中线越界、对称差与原笼凹凸指标。smooth 支持 uniform/taubin/tangential/delta_diffuse/inverse_length/cotangent 与 preserve_volume。全笔刷内置中线防越界（镜像默认开启，单侧可设 guard_midline 或 midline_clearance）。save 独立冷重开，close 自动收尾清理临时目录。")
    p.add_argument('action',choices=ACTIONS)
    p.add_argument('--blender',required=True)
    p.add_argument('--session',help="open 返回的会话名")
    p.add_argument('--jobs-dir',type=Path,default=TOOLS.parent/'runtime'/'sculpt-edit')
    p.add_argument('--timeout',type=int,default=150)
    p.add_argument('--idle',type=int,default=1800)
    p.add_argument('--window-size',type=int,default=900)
    p.add_argument('--manifest',type=Path,help="JSON 对象，字段详见雕刻编辑技能")
    p.add_argument('--params',help="直接传入 JSON 对象")
    p.add_argument('--revision',type=int,help="拒绝不符合当前会话版本的编辑")
    p.add_argument('--discard',action='store_true',help="放弃未保存修改并退出隔离窗口")
    a=p.parse_args()
    if a.manifest and a.params:p.error('仅传一种参数')
    spec=json.loads(a.manifest.read_text(encoding="utf-8-sig") if a.manifest else a.params or '{}')
    if not isinstance(spec,dict):raise ValueError('参数需为 JSON 对象')
    root=a.jobs_dir.resolve()/'viewport'
    sid=a.session
    started_meta=None
    if a.action=='open':
        if sid:raise ValueError("新会话由入口分配")
        if not 480<=a.window_size<=2048 or not 60<=a.idle<=86400:raise ValueError("窗口大小或闲置时间超界")
        src=spec['source']
        f=Path(src['file'])
        if not f.is_absolute() or f.suffix.lower()!='.blend':raise ValueError("请给工作副本绝对路径")
        with f.open('rb') as h:
            if hashlib.file_digest(h,'sha256').hexdigest()!=src['expected_sha256'].lower():
                raise ValueError("输入摘要不符")
        started_meta=sm.start_session(a.blender,sessions_root=root,idle_timeout=a.idle,
                                      window_size=a.window_size,workspace='sculpt')
        sid=started_meta['session_id']
    if not sid or not re.fullmatch(r"vp-\d{8}-\d{6}-[a-f0-9]{6}",sid):raise ValueError("需指定有效的 --session")
    meta=sm.get_session_status(sid,sessions_root=root)
    if meta.get('workspace')!='sculpt' or Path(meta['directory']).resolve()!=root/sid:
        raise ValueError('非雕刻会话')
    if not meta['alive']:raise ValueError("隔离窗口已退出，保留已保存候选")
    if a.action=='close':
        if not a.discard:
            r=sm.submit_to_session(sid,dict(action='status',params={}),sessions_root=root)
            if not r.get('ok') or r.get('dirty'):raise ValueError("有未保存的编辑，请先 save，或用 close --discard 放弃")
        stopped=sm.stop_session(sid,sessions_root=root,timeout=10.0)
        return dict(ok=not stopped['alive'],session=sid,action='close',state=stopped.get('state'))
    job=uuid.uuid4().hex
    msg=dict(action=a.action,params=spec,job=job,revision=a.revision)
    reply=sm.submit_to_session(sid,msg,sessions_root=root,timeout=a.timeout)
    reply.update(session=sid,action=a.action,job=job)
    if a.action=='open':
        if started_meta is not None:
            reply['job_isolated']=bool(started_meta.get('job_isolated',True))
            if started_meta.get('job_warning'):
                reply['job_warning']=started_meta['job_warning']
        if not reply.get('ok'):
            sm.stop_session(sid,sessions_root=root,timeout=5.0)
    return reply


if __name__=='__main__':
    try:result=main()
    except Exception as exc:result={'ok':False,'error':str(exc)}
    print(json.dumps(result,ensure_ascii=True,allow_nan=False))
    sys.exit(0 if result['ok'] else 4)

