# 常驻会话 0.5.2（试用）

适合先改轮廓、再顺弧和修正间距等有顺序依赖的调整。0.5.2 默认开启局部 X 对称并校验镜像一致性与表面穿层保护。同一会话的版本号、请求号和预演签名绑定到本次工作。一次性协调多个控制可使用[批处理](batch.md)，实时看图试改优先用[视口雕刻](viewport.md)。

## 建立、查询和预演

使用 PowerShell 7，在仓库根沿用[批处理示例](batch.md)生成的 `$dir` 和 `query.json`。也可自行建立新目录和输入清单，提供 `mode:"query"`、`object` 和 `source`。一份会话固定使用同一个作业根。会话名与请求号用 1 至 48 个小写字母、数字、下划线或短横线，首字符为字母或数字，避开系统保留名。

```powershell
$ctl = './blenderctl.ps1'
$common = @('--jobs-dir', "$dir/jobs", 'sculpt', 'studio')
$sn = 'work-' + [guid]::NewGuid().ToString('N')
$o = & $ctl @common open --session $sn --id start --manifest "$dir/query.json" | ConvertFrom-Json
if (!$o.ok) { throw $o.error }
$v = $o.current.version
$spec = "$dir/detail.json"
'{"regions":{"full":{"box_mm":[[-20,-20,-20],[20,20,20]]}},"detail":"full","max_vertices":30000}' |
    Out-File -LiteralPath $spec -Encoding utf8NoBOM -NoClobber
$raw = & $ctl @common query --session $sn --version $v --id mesh --manifest $spec
$raw | Out-File -LiteralPath "$dir/mesh.reply.json" -Encoding utf8NoBOM -NoClobber
$q = $raw | ConvertFrom-Json
if (!$q.ok -or !$q.usable -or $q.stale) { throw '检查当前会话与查询版本' }
Get-Content -LiteralPath $q.report.file -Raw -Encoding utf8
```

`query --manifest` 接收批处理 `query` 字段的内层对象。范围框与示例平面对应。未知范围时先省略该参数确认边界。正式使用时核对材质、邻接、可见性及原遮罩。以下清单仅用于同一合成四边形，在独立会话里从原始副本开始。

```powershell
$manifest = "$dir/steps.json"
@'
{
  "config": {
    "regions":{"tip":{"ids":[0]},"rest":{"ids":[1,2,3]}},
    "allow":"tip","fixed":["rest"],"max_mm":0.3,"max_stretch":1.1
  },
  "steps":[{"id":"lift","kind":"exact","deltas":[[0,[0,0,0.2]]]}]
}
'@ | Out-File -LiteralPath $manifest -Encoding utf8NoBOM -NoClobber
$p = & $ctl @common preview --session $sn --id draft --version $v --manifest $manifest | ConvertFrom-Json
if (!$p.ok -or !$p.ready -or !$p.usable -or $p.stale -or !$p.can_commit) {
    throw ($p | ConvertTo-Json -Depth 12)
}
Get-Content -LiteralPath $p.report.file -Raw -Encoding utf8
```

各步有唯一 `id` 和 `kind`。区域和保护在批初态确定，步骤按顺序生效。位移和坐标使用世界毫米。

| 步骤 | 如何选择 |
| --- | --- |
| `field`、`transfer` | [分区曲线与邻层跟随](fields.md) |
| `align` | `path` 按真实边顺序排列，`targets` 形如 `[[点号,[x,y,z]]]`，沿弧长插值位移 |
| `arc_relax`、`smooth` | 前者沿原折线调整点距，后者使轮廓平顺。用 `anchors` 锁定内部特征点 |
| `width` | `path` 相对 `peer` 调整三维宽度，`width_mm` 为标量或逐点数组 |
| `project` | 将 `region` 沿 `axis` 投向承托面 `faces`，留出 `gap_mm`。漏投、歧义或自投须重新选面 |
| `exact` | 明确给出点号和位移，保留原有保护限制 |
| `brush` | 用批处理的 `controls` 协调多个控制，也可逐步 `grab`、`follow`、`slide`、`relax` |

查看报告中的 `plan`、`coverage` 和 `summary`。边长冲突先检查位置、锚点和过渡带。允许减弱的步骤可在预演顶层给 `"adapt":{"ids":["rim"],"minimum":0.7}`。仅支持 field、align、arc_relax、smooth、width，最小比例相对原强度。核对 `adjustments` 再决定提交。失败时查看 `retained`、`blocked` 和 `reasons`，修正后用新请求号重新预演。失败之前保留的草案可能仍有效，核准本轮签名后再继续。

## 提交和独立验证

```powershell
$c = & $ctl @common commit --session $sn --id save --version $v --signature $p.signature | ConvertFrom-Json
if (!$c.ok) { throw $c.error }
$r = & $ctl @common wait --session $sn --id check | ConvertFrom-Json
if (!$r.ok -or !$r.last_commit.cold_open -or $r.current.pending) {
    throw ($r | ConvertTo-Json -Depth 12)
}
$r.current.good
$v = $r.current.version
```

等待时 `current.good` 仍指向上一份合格副本。只有上批验证通过才可再提交。验证失败时依赖上批的试改失效。继续修改先按新版本查询，只施加剩余差值。保存的文件要再看细分表面，尤其是薄片、接缝和相邻物体。冷重开不会检查所有求值三角面的碰撞、运动过程或其他对象。

- 操作回执不明，先用 `& $ctl @common receipt --session $sn --id save` 查询原请求，再用 `& $ctl @common status --session $sn` 查看状态。确认会话进程已停才能用 `resume --session $sn --id recover` 恢复。避免重复提交。
- 已通过的未提交草案可用 `replace` 或 `drop`，同时提供版本与草案签名。撤回已提交结果时从上一份核准的副本新开会话。代码或源变更后也应重新开始。
- 完成后执行 `& $ctl @common close --session $sn --id release`。保留整个会话目录与原文件。

## 用查询直接选边

在版本稳定且没有在途提交时，向[选边工具](../scripts/sculpt_paths.py)传入完整查询回执。下列槽号须按实际模型替换。批处理回执另加 `--batch`。局部查询缺少完整有序点、面和邻接，直接做常规预演即可。

```powershell
$tools = './skills/blender-agent-sculpt/scripts'
python -B "$tools/sculpt_paths.py" "$dir/mesh.reply.json"
python -B "$tools/sculpt_paths.py" "$dir/mesh.reply.json" --seam 0 1 --xyz
python -B "$tools/sculpt_paths.py" "$dir/mesh.reply.json" --pieces 1
```

`--seam 0 free` 取自由边。共边按边序排列，分叉时分段。Python 中可用 `Paths.load(receipt)`、`Paths.batch(receipt)` 读取数据，`m.seams(a,b)` 取材质交界，`m.pieces(a)` 取连通片。闭环用 `split_loop(loop,start,end)` 拆成两段，再按需用 `m.arc("rim", path, anchors=[end], relax=0.2, smooth=0.1)` 生成步骤。只允许不重复且真实连通的开放路径。材质连通性不代表修改器求值后的可见性。

## 实验性薄片测距

仅用于同一对象中的独立薄片与承托面，沿世界 −Y 朝外。场景单位比例须为 1，修改器顺序必须恰好是可见的二级表面细分（视口和渲染等级一致）及一个启用的蒙版。薄片材质槽须覆盖全部选中连通片，每片 3 至 512 个控制点，不能与其他材质共享点。先确认整片都允许移动。

[方案脚本](../scripts/sheet_plan.py)通过固定的 `extension run` 入口调用仓内[只读采样器](../scripts/sample_sheet.py)。只用随发行版提供的脚本或内容摘要一致的副本。采样器需要 Blender 提供的运行上下文，不能单独用普通 Python 启动。以下示例假定薄片在槽 1，支撑在槽 0，单面平面示例不适用。

```powershell
$out = Join-Path $dir ('spacing-' + [guid]::NewGuid().ToString('N'))
python -B "$tools/sheet_plan.py" "$dir/mesh.reply.json" $out --sheet 1 --shell 0 --reach 4
```

输入为当前稳定版的完整 studio 查询，输出目录须全新且位于会话目录外。先测距，再另建新目录，按实际间隙增加 `--gap 0.3 --budget 0.5 --stretch 1.1` 等选项请求提案。这些数值仅示范参数格式。[拟合器](../scripts/seat_fit.py)按连通片平滑深度差，只生成估计与步骤。没有唯一承托面、方向错误或超出预算时停止。

核对 `summary.json` 中的版本，再独立预演生成的 `preview.json`。其 `observe_mask` 在隔离副本中暂时停用指定蒙版，复核额外露出的表面后恢复原显示，不解除雕刻保护。提交后重新查询和测距，分别核对原显示和临时显露的表面。预测间距不能替代细分后的实际测量。
