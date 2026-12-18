# 从反馈图定位到控制网格

在 Windows PowerShell 7 中用 Blender 5.3.0 构建 `02f0899d78e3`。本仓 **main** 的 `sculpt pinpoint` 接受 `blender.view-mark/1`。整个流程只读，`edit_authorized` 始终为 `false`。原图、工程和所有回执都保留在本地。

## 拍摄九点网格

从本仓根目录开始。**出图**用另一个仓库 [tsist/blenderctl](https://github.com/tsist/blenderctl) 中支持 `output_png.sha256` 和 `tiles[].projection_record.version=1` 的 `preview`。**定位与交接**用本仓入口。无需在 Blender 中安装扩展。只给文字或外部照片时可以跳过出图，见下文。

```powershell
$env:BLENDER_EXE = (Resolve-Path -LiteralPath (Read-Host 'blender.exe 的路径')).Path
$env:BLENDER_AGENT_SCULPT_ROOT = $PWD.Path
$python = Join-Path (Split-Path $env:BLENDER_EXE) '5.3/python/bin/python.exe'
$env:BLENDERCTL_PYTHON = $python
$sculpt = Join-Path $PWD 'blenderctl.ps1'
$preview = (Resolve-Path -LiteralPath (Read-Host '配套 tsist/blenderctl 仓库的 blenderctl.ps1 路径')).Path
& $sculpt discover --product sculpt --actions
& $sculpt sculpt pinpoint --help
$run = Join-Path $env:TEMP ('view-mark-' + [guid]::NewGuid().ToString('N'))
$jobs = Join-Path $run 'jobs'
New-Item -ItemType Directory -Path $jobs | Out-Null
$mesh = Join-Path $run 'grid.blend'
& $env:BLENDER_EXE --background --factory-startup --disable-autoexec --offline-mode --python-exit-code 23 --python "$PWD/tests/grid_fixture.py" -- $mesh
if ($LASTEXITCODE) { throw 'Fixture failed' }
function Get-ViewMarkRef([string]$Path) {
    @{file=(Get-Item -LiteralPath $Path).FullName;expected_sha256=(Get-FileHash -LiteralPath $Path).Hash.ToLowerInvariant()}
}
$source = Get-ViewMarkRef $mesh
& $preview --blender $env:BLENDER_EXE --jobs-dir $jobs preview $mesh --expected-sha256 $source.expected_sha256 --mode solid --view top --layout single --cell-size 512 --output "$run/grid-top.png"
if ($LASTEXITCODE) { throw 'Preview failed' }
$board = Get-Content "$run/grid-top.json" -Raw | ConvertFrom-Json
if (!$board.output_png.sha256 -or $board.tiles[0].projection_record.version -ne 1) { throw 'Update preview and recapture' }
"$run/grid-top.png"
```

打开 PNG。在顶视图中检查标记 (160, 220) 落在方板左上四分之一。坐标取**整张 PNG 左上角**，向右、向下为正，分格编号从 0 开始。另一个工程先重读原图、对象名和保护范围，不能沿用这里的点号、坐标或尺寸。

## 第一次请求只定位

```powershell
$q = @{
  source=$source
  view=@{report=(Get-ViewMarkRef "$run/grid-top.json");image=(Get-ViewMarkRef "$run/grid-top.png");tile=0}
  intent='检查左上方格';scope='point';coordinates='original';point=@(160,220)
  object='Grid';receiver='sculpt'
  region=@{fixed=@(0);limit=@(1..8);falloff_mm=12};protect=@{max_mm=0.5}
}
function Read-ViewMarkRecord($Descriptor) {
    if ((Get-ViewMarkRef $Descriptor.file).expected_sha256 -ne $Descriptor.expected_sha256) { throw 'Changed report' }
    Get-Content -LiteralPath $Descriptor.file -Raw | ConvertFrom-Json
}
$q | ConvertTo-Json -Depth 12 | Set-Content "$run/point.json" -Encoding utf8
$r = & $sculpt --jobs-dir $jobs sculpt pinpoint --manifest "$run/point.json" | ConvertFrom-Json
if ($LASTEXITCODE -or !$r.ok) { throw $r.error.message }
$r.data
$record = Read-ViewMarkRecord $r.data.report
$record.affected
$record.sampling.witnesses
$record.hits
```

打开 `$r.data.echo_image.file` 和原图核对。同一份几何应只命中 Grid 第 2 面，控制点为 3、4、6、7。先看遮挡层、受影响场景、共享网格用户和间接依赖。未确定对象可先省略 `object`，读 `data.objects`，再用准确对象名重发。仅批注为 `annotation`，有歧义为 `candidate`。读 `reasons` 与 `reshoot`，保持前后层可见，用配套入口换视角补拍。不要套用上次的摘要。

## 核对回显后再看选区

仅在亲眼确认原图和回显一致、请求不变时执行下面一段。

```powershell
if ($r.data.stage -ne 'located' -or $r.data.reasons -notcontains 'inspect_echo_first') { throw 'Review required' }
$q.review_sha256 = $r.data.review_sha256
$q | ConvertTo-Json -Depth 12 | Set-Content "$run/reviewed.json" -Encoding utf8
$v = & $sculpt --jobs-dir $jobs sculpt pinpoint --manifest "$run/reviewed.json" | ConvertFrom-Json
if ($LASTEXITCODE -or !$v.ok -or $v.data.stage -ne 'selection_preview') { throw "Check reasons $($v.data.reasons)" }
$record = Read-ViewMarkRecord $v.data.report
$record.preview
$v.data.selection_image.file
```

- 青色 `core` 为 3、4、6、7，黄色 `falloff` 为 1、5、8，玫红 `fixed` 为 0。核对 `seeds/allowed/follow`、域外固定点和保护策略。颜色含背面投影。细分时标出相邻可追溯面中心，末级遮罩切边新面只作遮挡。
- `preview.snapshot`、`preview.receipt` 和 `preview.page` 分别是快照、定位报告和 HTML 预览。扩张 `region.radius_mm` 或 `falloff_mm` 须另给 `region.limit`、`protect.permitted_group` 或 `protect.permitted_material`。后续编辑单独确认范围和授权，批处理需自行查询和预演。
- 改为 `receiver="hard_surface"` 时移除 `region` 和 `protect`，重新走两次请求。本仓只核验显式控制面 FACE，青线画完整控制面，可能超出原圈。面成员排序存入 `indices`，点选次序不同时另存 `selection_history`。本仓不提供建模提交命令。换实现、换版本或更改输入须重新定位和核验，禁止跨仓复用签名与回执。

## 聊天图、文字和失败边界

- 聊天整图用 `coordinates="chat"`。给 `display.image` 文件描述符和 `display.content=[左,上,宽,高]` 去掉聊天留白，已知时另给原图上的 `display.crop`。传截图上的点或多边形，坐标只换算一次。未知裁切只尝试 75%、100%、150% 等比缩放。纹理不足、重复、变形或错格时重新索取原图。原图最长边 2048，聊天图 4096，使用不透明 PNG 或 JPEG，视口原图限 PNG。
- 仅有文字可发 `{"intent":"板件之间的间隙","scope":"between","references":["Front","Rear"]}`。外部图用 `external` 文件描述符，不传工程或视图，不做三维投影。单件意见用 `part`。整片用 `scope="area"` 配 `polygon`，预算最多 2048 个位置，接收端最多 1024 个像素。抽样无法排除亚像素遮挡或共面重叠，空白不吸附。
- 默认 `purpose="review"`。留出图用 `holdout`，整板保留。只有显式 `measurement` 且记录含有效 `measurement` 字段时才可提取测量输入。尺度与相机条件另核。独显、透视变形截图和临时姿态图不能直接用于接收。

仅对上述自制网格，运行 `& $python -B tests/pinpoint_smoke.py $run "$run/regression"` 可复跑固定坐标回归测试。黑盒测试自动复核固定样例，实际制作须分段审看。
