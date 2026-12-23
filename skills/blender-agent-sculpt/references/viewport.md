# 视口雕刻 0.7.0 · 同一视口试改、刚性跟随与撤回

适用 Windows x64、PowerShell 7 与 Blender 5.3.0 构建 `02f0899d78e3`。Blender 3D 视图侧栏（`雕刻编辑 → 多尺度雕刻`）与命令行 `sculpt viewport` 共用同一套选区、笔刷与撤销实现。命令行无需全局安装扩展；需要手动交互面板时，从发行包安装同版 `agent_sculpt_workflow-0.7.0.zip`。

## 工作流程要点

- **只编辑独立副本。** 检查中性姿态、对称轴、物体缩放、可见修改器与已有形态键。已绑定模型若需先调整静态控制骨，先保存仅控件基型，再分区雕刻并保留独立相对形态键。单骨架拾取在姿态混合控制笼上命中并换算回蒙皮前原笼，不会把姿态烘进形态键。
- **先看范围与布线，再动笔。** 复杂曲面先看 `wire` 线框检查边环间距与极点，再看 `solid` 实体受光。大形选区优先 `linked` / 体积衰减（`surface: false`），薄层或前后贴近面用 `smart` 沿表面衰减（`surface: true`）并按需开启 `stop_sharp`、`stop_seams`、`stop_crease`、`stop_material`、`stop_face_sets`。通过 `require_groups` 取交集、`exclude_groups / exclude_face_sets / exclude_materials` 排除邻区（如手臂或无关附片），排除项在 `mirror_x` 与 `grow` 下保持有效。
- **细部地标用刚性跟随，避免胀大或被硬遮罩拉坑。** 对不想随大形一起胀大、拉伸或抹平的局部结构（皮肤细部、肚脐、纽扣、眼球等），先用 `rigid` 标记（支持当前选区、顶点组通配符、面组或球形半径拾取）。大形笔刷（`scale / grab / inflate / smooth / twist`）运行时，每个连通地标块按外围 1-ring 表面位移和局部 Kabsch 旋转整体刚性跟随，并在外围 `blend` 圈边环内按 C2 五次曲线平滑过渡到周边曲面；独立孤岛（如眼球）按自身锚点刚性平动旋转而不被拉扁。
- **侧视遮挡用非破坏隐藏层。** A 姿手臂遮挡躯干侧视时，直接用 `view_hide` 按顶点组通配符临时隐藏肢体，它独立于 `.sculpt_mask`（不会冲毁雕刻遮罩），`save` 时自动暂撤并在保存后恢复。
- **关细分原笼体检与在线 `audit`。** 表面细分会掩盖原笼波浪和夹捏。定稿前用 `view {"subsurf":false,"shade_flat":true}` 直查原笼平直着色，并用只读 `audit` 检查改动点数、跨键重叠、中线越界（控制笼与求值表面）、左右对称差及原笼二面角/边长比/曲率震荡。
- **全笔刷中线护栏与多模式平滑。** 全部五种笔刷开启 `mirror_x` 时自动锁住 `X=0` 中线缝并禁止顶点越过中线，可设 `midline_clearance` 保留安全间距；单侧非镜像编辑也可显式传 `guard_midline: true` 或 `midline_clearance`。`smooth` 支持 `uniform`、`taubin`（保体积防塌）、`tangential`（纯切平面均化边长）、`delta_diffuse`（仅扩散相对基面的增量，天然保留原有细节与折痕）、`inverse_length` 与 `cotangent`，并支持 `preserve_volume` 与 `symmetrize`。

## 命令行快速示例

以下示例在隔离桌面会话中演示打开、标记刚性跟随、组合排除选区、试笔缩放、在线体检、原笼检视、独立冷重开保存与干净退出：

```powershell
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:TEMP ('sculpt-vp-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $dir | Out-Null
$src = (Resolve-Path -LiteralPath (Read-Host '输入 .blend 工作副本路径')).Path
$sha = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
$obj = Read-Host '输入网格对象的准确名称'

@{
    source = @{ file = $src; expected_sha256 = $sha }
    object = $obj
    layer_name = 'SculptLayer'
    camera = @{ angle = 'front45' }
} | ConvertTo-Json -Depth 10 | Out-File -LiteralPath "$dir/open.json" -Encoding utf8NoBOM

$open = ./blenderctl.ps1 --jobs-dir "$dir/jobs" --compact sculpt viewport open --manifest "$dir/open.json" --window-size 840 | ConvertFrom-Json
if (-not $open.ok) { throw $open.error }
$sid = $open.session

function Invoke-Viewport($action, $params='{}') {
    $reply = ./blenderctl.ps1 --jobs-dir "$dir/jobs" --compact sculpt viewport $action --session $sid --params $params | ConvertFrom-Json
    if (-not $reply.ok) { throw $reply.error }
    $reply
}

# 1. 选区（并集 + 排除邻区）并查看橙色范围图
Invoke-Viewport select '{"groups":["Torso"],"exclude_groups":["Arm.L","Arm.R"],"mirror_x":true}'
# 2. 按顶点组或空间球半径标记细部地标刚性跟随并查看青色范围图
Invoke-Viewport rigid '{"op":"set","groups":["Landmark.*"],"blend":2}'
# 3. 试笔缩放（双侧成对体块用 side_center:true，并保持 5mm 中线间距）
Invoke-Viewport brush '{"kind":"scale","factors":[1.25,1.35,1.25],"side_center":true,"midline_clearance":0.005}'
Invoke-Viewport adjust '{"strength":0.8}'
Invoke-Viewport accept
# 4. 在线只读体检（不截图、不改场景）
Invoke-Viewport audit '{}'
# 5. 保存（独立后台进程冷重开核验）并退出隔离窗口
$saved = Invoke-Viewport save '{}'
Invoke-Viewport close
```

注意：若外层命令环境禁止子进程脱离 Windows Job Object（`open` 返回 `job_isolated: false`），请在同一个常驻终端或单个脚本进程内完成 `open → ... → close`，避免短命令退出时提前回收后台视口进程。

## 命令与参数一览

`open` 清单包含必填的 `source`（`file` 绝对路径与 `expected_sha256`）与 `object`，以及可选的 `camera`、`layer_name`（新增相对形态键名，默认「雕刻调整」，最长 63 字节且不能重名）、`protect_keys`（锁定已有形态键的非零位移顶点，保证新旧层零重叠，配 `protect_keys_tol` 默认 `1e-6`）与 `rigid_groups / rigid_face_sets / rigid_blend`。非 `open` 的任意动作均可附加 `"no_shot": true` 跳过截图加速连续操作。发送写入时可带 `--revision` 防止过期编辑。

| 操作 | 参数与边界 |
| --- | --- |
| `status` | 查询会话激活状态、当前层名、试笔/截面/选区状态、保护键、刚性区顶点数、观察隐藏顶点数与修订版本号。 |
| `view` | `mode` 支持 `solid / weights / wire / mask / face_sets / rigid`。临时检视参数 `subsurf: false`（关细分看原笼）与 `shade_flat: true`（平直着色，保存前自动复原）。`camera.angle` 支持 `front / back / left / right / front45 / front45_left / front45_right / back45 / back45_left / back45_right / top / bottom / three / cut`，或传任意方向向量 `camera.direction: [x,y,z]`。`camera.light` 支持 `flat / studio / matcap`（配 `camera.matcap`），另支持 `camera.cavity`、`camera.shadows`、`focus` 与 `distance`。 |
| `view_hide` | 独立于 `.sculpt_mask` 的非破坏观察隐藏层：`groups`（或 `patterns`）接受精确顶点组名或通配符列表，`threshold` 默认 `0.15`，`op` 支持 `set / add / clear / toggle`。`save` 时自动暂撤并在保存后恢复。 |
| `select` | `pick` 为截图左上角原点的归一化坐标 `[x, y]`。`mode` 支持 `smart / linked / face_set / material / all`（`smart` 支持 `angle`、`stop_sharp`、`stop_seams`、`stop_crease`、`stop_material`、`stop_face_sets`）。`groups` 并集、`require_groups` 交集、`exclude_groups` 排除；`face_sets / materials` 保留、`exclude_face_sets / exclude_materials` 排除；`grow` 扩收、`feather` 向内柔化；`radius / inner / surface / mirror_x` 控制局部衰减。 |
| `rigid` | 标记细部地标刚性跟随区：`op` 支持 `set / add / clear / config`；支持当前选区、`groups / patterns`（含通配符）、`face_sets` 或 `pick / center + radius`（空间拾取默认 `surface: false` 球形取点，避免四边网格帽出现菱形缺角；贴近薄层可显式传 `surface: true`），`blend` 设过渡边环数（0–12，默认 2）。纯内存约束，不污染网格属性。 |
| `faceset / mask / hide` | `faceset` 无参数时将当前选区设为新面组；遮罩 `op` 为 `isolate / protect / invert / smooth / clear`；两者均支持 `{"op":"restore"}` 复原初态。`hide` 的 `op` 为 `masked / inside / outside / show`（保存前需全显）。 |
| `brush / adjust / replace` | `kind` 与参数：`grab + delta`、`scale + factors`、`inflate + distance`、`smooth + iterations`、`twist + axis + angle`（弧度）。`smooth` 支持 `mode`（`uniform / taubin / tangential / delta_diffuse / inverse_length / cotangent`）、`lam`、`mu`、`preserve_volume`、`symmetrize`、`reference_mode`（`base / start`）。镜像下自动开启中线护栏，单侧可用 `guard_midline: true` 或 `midline_clearance` 与 `seam_tol`。支持 `side_center`、`rigid_follow`（单笔开关）、`rigid_blend`、`rigid_rotate`、`rigid_groups`、`rigid_face_sets` 与 `strength`。 |
| `audit` | 只读体检（不截图、不改场景、不增版本号）：返回 `changed_verts`、`max_disp_mm`、`key_overlaps`、`cage_midline_crossings`、`eval_midline_crossings`、`symmetry` 及 `cage_quality`（`dihedral_deg`、`edge_ratio`、`laplacian_osc_mm`）；可选 `tol`、`keys`、`selection_only`。 |
| `section / unsection` | `axis`（X/Y/Z）、`factor`（0–1）、`flip`、`selection_only`、`whole`、`posed`（默认 `true` 显示混合控制笼与单骨架，`false` 看当前活动键原笼）。截面期间只可转动视角，退出后恢复编辑。 |
| `cancel / accept / undo / redo / reset` | 取消试笔、确认试笔、撤回、重做、复位整个会话（`reset` 清空当前编辑与 `dirty`，保留 `layer_name` 与 `protect_keys`）。 |
| `save / close` | 确认编辑后 `save` 写出独立候选并由另一 Blender 进程冷重开核验（返回 `candidate`、`cold_open`、`source_protected`）。全新会话可传 `{"controls":{"控制骨名":[sx,sy,sz]}}` 另存仅控件基型；已确认会话可选传 `{"review_hide":["附件名"]}` 或 `{"fitting":{...}}` 另存审形/定高副本（三者互斥）。`close` 退出并回收临时目录；`close --discard` 丢弃未保存修改。 |

## 手动 3D 视图侧栏

安装 `agent_sculpt_workflow-0.7.0.zip` 后，在物体模式选中目标网格，打开 3D 视图右侧 **N 面板 → 雕刻编辑 → 多尺度雕刻**：

1. 点击「开始可回退编辑」，选择取面模式（智能取面 / 相连表面 / 点取面组 / 点取材质 / 顶点组等），按需开启局部半径与 X 对称，预览橙色影响范围。
2. 在「面组与遮罩」工具栏中，除隔离、保护和隐藏外，可直接将当前选区设为或追加为「刚性跟随地标」，调节「刚性过渡环」并切到「刚性」视图检查青色保护区。
3. 在视口拖动抓取，或在笔刷区选用抓取、轮廓缩放、充气与内收、平滑（含 6 种算法与保体积回补）、扭转，调节「中线间距」「强度」与「刚性跟随地标」开关实时预览；满意后点「确认」，或「撤回试笔 / 撤回上一步 / 重做」。
4. 完成后点击「保留并结束」留下可调相对形态键，或「复原并退出」彻底回退，再手动另存工作副本。
