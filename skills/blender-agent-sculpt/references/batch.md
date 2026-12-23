# 批处理 0.2.1

从仓库根目录用 PowerShell 7 执行。先按[环境说明](../SKILL.md)指定 Blender。每个清单是 UTF-8 JSON，顶层直接写动作字段。0.2.1 默认开启局部 X 对称（`symmetry_x: true`，非对称可显式关闭），并在预演时增加分离薄层穿层拦截与编辑模式镜像状态冷重开校验。保留源文件、清单、完整作业目录与回执。源或工具代码变化后重新查询和预演。

## 查询一个工作副本

示例使用一个合成的单面四边形。将该平面置于世界原点，边长 20 毫米，面平行 XY，场景每单位 1 米。四个点的编号为 0 至 3。为平面指定一个材质，方便按槽号选边。对象名由操作者输入。使用已保存的独立副本，确保未隐藏、无绑定、无其他对象共享网格。换用实际模型时先查范围、再按测得的位置调整示例。

```powershell
$ErrorActionPreference = 'Stop'
$dir = (New-Item -ItemType Directory -Path ("work-" + [guid]::NewGuid().ToString("N"))).FullName
$path = (Resolve-Path -LiteralPath (Read-Host '输入 .blend 工作副本路径')).Path
$source = @{
    file = $path
    expected_sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
}
$targetObject = Read-Host '输入网格对象的准确名称'
$base = @{source=$source; object=$targetObject}
function Invoke-SculptBatchExample([hashtable]$body) {
    $name = Join-Path $dir $body.mode
    $body | ConvertTo-Json -Depth 80 | Out-File -LiteralPath "$name.json" -Encoding utf8NoBOM -NoClobber
    $raw = ./blenderctl.ps1 --jobs-dir "$dir/jobs" sculpt batch --manifest "$name.json"
    $exitCode = $LASTEXITCODE
    $raw | Out-File -LiteralPath "$name.reply.json" -Encoding utf8NoBOM -NoClobber
    $r = $raw | ConvertFrom-Json -Depth 100 -AsHashtable
    if ($exitCode -or !$r.ok) { throw ($r.error | ConvertTo-Json -Depth 12) }
    $r.data
}
$detail = @{
    regions = @{full=@{box_mm=@(@(-20,-20,-20),@(20,20,20))}}
    detail = 'full'
}
$q = Invoke-SculptBatchExample ($base + @{mode='query'; query=$detail})
$report = Get-Content -LiteralPath $q.report.file -Raw -Encoding utf8 | ConvertFrom-Json -Depth 100 -AsHashtable
if ($q.blocked.Count) { throw ($q.blocked | ConvertTo-Json) }
$report.result.snapshot
$report.result.detail | ConvertTo-Json -Depth 12
```

每个模式在此演示目录只运行一次。重试使用新的目录或改用唯一文件名。初查未知范围时，可省掉整个 `query` 字段，读取 `result.snapshot.world_bounds_mm` 后再查目标与一圈邻居。点号和面号从 0 起，均对应控制网格。读 `columns` 与 `face_columns` 核对世界毫米坐标、法向、隐藏、原遮罩、邻点、材质槽及面组。详查默认上限一万点，可设 `max_vertices` 至 30000，超出分区查。

有完整点面和邻接时可选用[选边工具](../scripts/sculpt_paths.py)。传入命令输出的原始回执，保留它引用的报告及源。后一条取材质槽 0 的自由边，需该槽实际存在。

```powershell
$paths = './skills/blender-agent-sculpt/scripts/sculpt_paths.py'
python -B $paths "$dir/query.reply.json" --batch
python -B $paths "$dir/query.reply.json" --batch --seam 0 free --xyz
```

## 预演与应用

仅在确认示例四边形和点号后执行。允许移动 0 号点，其余三个点固定。世界 Z 方向抬高 0.2 毫米。预演不会写出工程。

```powershell
$recipe = @{
    target = $q.target
    regions = @{tip=@{ids=@(0)}; rest=@{ids=@(1,2,3)}}
    allow = 'tip'
    fixed = @('rest')
    controls = @(@{id='lift'; kind='grab'; seeds=@(0); radius_mm=0; delta_mm=@(0,0,0.2)})
    max_mm = 0.3
    max_stretch = 1.1
    trace = @(0,1,2,3)
}
$p = Invoke-SculptBatchExample ($base + @{mode='preview'; recipe=$recipe})
$plan = Get-Content -LiteralPath $p.report.file -Raw -Encoding utf8 | ConvertFrom-Json -Depth 100 -AsHashtable
$plan.result | ConvertTo-Json -Depth 30
if (!$p.ready -or !$p.signature) { throw '预演未通过，请检查原因和受影响的点' }
```

检查 `plan` 的控制贡献、允许、覆盖和重叠，再看 `coverage.moved` 和同序的 `delta_mm`。若实际移动超出预期、旧接缝分离、新增相交、翻面或检查不完整，先定位具体边面并修改配方。只在同一输入、同一实现和配方已确认时使用本次签名。

```powershell
$a = Invoke-SculptBatchExample ($base + @{mode='apply'; recipe=$recipe; signature=$p.signature})
if (!$a.cold_open) { throw '候选未通过独立重开，请保留本次作业检查' }
$a.candidate
$a.cold_report
```

从 `candidate.file` 检查新副本。核对控制点、保护数据、唯一 Basis（如有）和求值网格，再看[实体和控制线](layer-usage.md)。外部物体、动画、已有相交与材质外观须另查。

## 根据网格建立区域

查询和预演分别提供 `regions`。区域名须能解析为非空点集且无循环引用。先查各区数量与范围，再组合。以下均为单个区域的定义片段。

| 选择 | 写法 |
| --- | --- |
| 点集、已选、顶点组 | `{"ids":[0,1]}`、`{"selected":true}`、`{"group":"Rim","threshold":0.5}` |
| 面组、面号、材质 | `{"face_set":2}`、`{"faces":[0,1],"boundary":"inside"}`、`{"material":"Trim"}` |
| 组合 | `{"union":["a","b"]}`、`{"intersect":["a","b"]}`、`{"difference":["a","b"]}` |
| 沿边扩张 | `{"grow":"rim","within":"shell","radius_mm":3}` 或 `{"grow":"rim","metric":"rings","rings":2}` |

面选择默认包含共边点，`inside` 排除也属于未选面的点。`query.face_groups` 可列出完全落在命名区内的面，孤立点需单独处理。`allow` 指定允许区，`fixed` 为硬锁区名数组。隐藏几何涉及的点和满遮罩点不可移动。软保护可写 `"masks":[{"region":"rim","value":0.5,"fade_mm":2}]`，多层取最大值。需要严格不动的点加入固定区。

## 选用控制

- `grab` 指定 `seeds` 或 `seed_region`，可再用 `region` 限域。默认沿网格边长计算距离，`metric:"sphere"` 会穿过薄层。两者用 `radius_mm`，半径为零仅影响种子。按环扩张用 `metric:"rings"` 和 `rings`。默认平滑衰减只改变权重。
- `follow` 给 `region`、`delta_mm` 和 `fade_mm`。核心整体平移，外围渐变。核心之间不得重叠，核心内不能有保护权重。
- `slide` 给真实相邻边对 `edges` 与 `factor`，首点朝次点滑移，比例在 0 和 1 之间。一个控制内起点不重复。
- `relax` 给 `region` 与 `factor`，把邻点均值方向投到切平面。先保护特征棱和尖端。需要顺序平滑轮廓时用 [studio](studio.md)。

每批 1 至 64 个控制，基于同一初态计算。默认 `mix:"coordinate"` 协调重叠，反向目标可用 `conflict:"reject"` 拒绝。确需累加时用 `mix:"add"` 并省略 `conflict`。必填 `max_mm` 限制实际位移，`max_stretch` 将边长比限制在其倒数与该值之间。不要仅为通过预演而放宽限制。

## 重放与撤回

使用当时的 `$base` 和成功应用的 `$a.report` 整个描述符。保留当时的实现和完整作业。以下两条各生成独立文件。

```powershell
$replay = Invoke-SculptBatchExample ($base + @{mode='replay'; history=$a.report})
$undo = Invoke-SculptBatchExample ($base + @{mode='undo'; history=$a.report})
```

对多控制批次，`undo` 可再加顶层 `omit` 控制 ID 数组，从该批输入排除指定控制后重算。整批撤回只回到本批开始状态。要继续调整，改用新核准的候选作 `source`，重新查询。
