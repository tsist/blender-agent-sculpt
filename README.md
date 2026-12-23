# Blender Agent Sculpt

在 Blender 5.3.0 的同一实时视口中编辑控制网格，把修改严格限定在指定区域并写入可回退的独立相对形态键。支持细部地标刚性跟随保护、顶点组组合排除筛选、全笔刷中线防越界护栏、多模式保体积平滑、非破坏肢体遮挡隐藏与在线几何体检；另存时由另一个独立的 Blender 进程冷重开核验，原工程保持只读不变。

**v0.7.0** · Windows x64 · Blender 5.3.0，构建 `02f0899d78e3` · PowerShell 7 · [GPL-3.0-or-later](LICENSE) · [English](README.en.md)

[下载发布包](https://github.com/tsist/blender-agent-sculpt/releases/tag/v0.7.0) · [配套技能](skills/blender-agent-sculpt/SKILL.md) · [验证范围](docs/VALIDATION.md) · [版本说明](CHANGELOG.md)

## 选一种入口

| 需要做的事 | 入口 | 可用范围 |
|---|---|---|
| 实时看图划区、细部地标刚性跟随、试笔调强、中线防越界、在线体检与独立形态键保存 | [视口雕刻 0.7.0](skills/blender-agent-sculpt/references/viewport.md) | **默认。** 命令行隔离桌面会话与 Blender 3D 视图侧栏「雕刻编辑 → 多尺度雕刻」共用同一核心；支持带单骨架与相对形态键的角色网格 |
| 同一初态协调多个控制（抓取、滑移、松弛、保形跟随），支持签名预演、重放和按笔撤回 | [批处理 0.2.1](skills/blender-agent-sculpt/references/batch.md) | 静态未绑定控制网格。默认局部 X 对称，内置分离薄层穿层拦截与冷重开校验 |
| 依次对位、沿边松弛、轮廓平滑、调宽或贴面，支持局部重算与恢复 | [常驻会话 0.5.2](skills/blender-agent-sculpt/references/studio.md) | 试用。隔离进程连续编辑静态控制网格，支持中断恢复与异步冷重开 |
| 手调中交出快照，分层预览、调节和人工确认 | [旧版现场交接 0.1.0](skills/blender-agent-sculpt/references/live.md) | 可选，位于侧栏折叠子面板「旧版交接与复核」 |
| 从反馈原图或聊天截图只读定位落点、遮挡与选区预览 | [反馈图定位 view-mark/1](skills/blender-agent-sculpt/references/view-mark.md) | 只读。`./blenderctl.ps1 sculpt pinpoint --manifest <请求.json>`，配合视口报告输出回显与遮挡记录 |

## v0.7.0 主要新能力

- **同窗实时视口雕刻（`sculpt viewport` + 3D 视图侧栏）**：在独立隐藏桌面的真实 Blender 5.3.0 视口中连续选区、试笔、调参、撤回、重做、看线框、剖截面并保存为独立相对形态键，无需手动反复启停。
- **细部地标等比例刚性跟随（`rigid`）**：标记皮肤细部突起、肚脐、小饰件或独立眼球后，大形 `scale / grab / inflate / smooth / twist` 会让每个连通地标块随局部表面位移和 Kabsch 旋转整体跟随，保持原有尺寸与细节不胀大、不抹平，并沿外围边环 C2 平滑过渡到周边曲面；支持青色 `rigid` 预览与单笔临时开关。
- **组合布尔选区筛选**：`select` 新增 `require_groups`（必选交集）、`exclude_groups`、`exclude_face_sets`、`exclude_materials`（跨 `mirror_x` 与 `grow` 保持排除）以及 `smart` 模式的 `stop_crease` 折痕边停止。
- **全笔刷中线防越界护栏**：全部五种笔刷在 `mirror_x` 下自动锁定中线缝并阻止越过 `X=0`，支持可配置 `midline_clearance` 安全间距；非镜像单侧编辑亦可通过 `guard_midline: true` 或 `midline_clearance` 启用。
- **6 种平滑算法与原笼体检**：`smooth` 支持 `uniform / taubin / tangential / delta_diffuse / inverse_length / cotangent` 与 `preserve_volume / symmetrize`；`view` 支持非破坏临时 `subsurf: false` 与 `shade_flat: true` 直看原笼；`view_hide` 独立隐藏遮挡肢体不伤雕刻遮罩；`audit` 只读汇报改动量、跨键重叠、中线越界、左右对称差与原笼凹凸指标；`open` 支持 `protect_keys` 零重叠分层锁定。

## 下载什么

- **首次使用（完整工具包）**：解压 [blender-agent-sculpt-0.7.0.zip](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.7.0/blender-agent-sculpt-0.7.0.zip)，或直接克隆此仓库。包含命令行入口、Blender 扩展源码、配套技能、文档与合成测试。使用命令行无需安装扩展。
- **需要 Blender 侧栏面板**：另取 [agent_sculpt_workflow-0.7.0.zip](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.7.0/agent_sculpt_workflow-0.7.0.zip)，保持压缩状态，在 Blender「偏好设置 → 获取扩展 → 从磁盘安装」中选择它。
- **已有工具，只装代理技能**：解压 [blender-agent-sculpt-skill-0.7.0.zip](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.7.0/blender-agent-sculpt-skill-0.7.0.zip)，将整个 `skills/blender-agent-sculpt` 复制到代理的技能目录，并保留同包许可和声明。
- [SHA256SUMS.txt](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.7.0/SHA256SUMS.txt) 给出三个发布包的 SHA-256，可用 `Get-FileHash -Algorithm SHA256 -LiteralPath <压缩包路径>` 核对。

## 首次运行

在解压后的 `blender-agent-sculpt` 根目录打开 PowerShell 7，指定受信任的 Blender 5.3.0 安装路径。启动器默认使用该安装随附的 Python，环境变量仅对当前进程及子进程生效。

```powershell
$env:BLENDER_EXE = (Resolve-Path -LiteralPath (Read-Host '请输入 blender.exe 的完整路径')).Path
$env:BLENDER_AGENT_SCULPT_ROOT = $PWD.Path
$python = Join-Path (Split-Path $env:BLENDER_EXE) '5.3/python/bin/python.exe'
./blenderctl.ps1 discover --product sculpt --actions
./blenderctl.ps1 sculpt viewport --help
```

确认命令可用后，可运行两个零外部资产依赖的合成实机测试：

```powershell
# 1. 视口雕刻端到端实测（含刚性跟随地标、组排除、中线护栏、delta_diffuse 平滑、在线体检与独立冷重开）
$vpSample = Join-Path $env:TEMP ('sculpt-vp-' + [guid]::NewGuid().ToString('N'))
& $python -B tests/viewport_smoke.py $vpSample
if ($LASTEXITCODE) { throw '请保留测试目录并查看对应回执' }

# 2. 批处理与常驻会话端到端实测（9 顶点网格抬高中点 0.5 mm、错误签名拒绝、重放与撤回）
$batchSample = Join-Path $env:TEMP ('sculpt-batch-' + [guid]::NewGuid().ToString('N'))
& $python -B tests/smoke.py $batchSample
if ($LASTEXITCODE) { throw '请保留测试目录并查看对应回执' }
```

### 可选 Blender 侧栏面板

安装 `agent_sculpt_workflow-0.7.0.zip` 后，在 Blender 物体模式选中本地网格，按 **N** 打开三维视图侧栏 **雕刻编辑 → 多尺度雕刻**，点击「开始可回退编辑」即可交互选区、标记刚性跟随地标、拖动或参数试笔、调中线间距、看截面并保留独立相对形态键。旧版「旧版交接与复核」面板默认折叠于同一标签页下方（交接依赖配置好 `BLENDER_AGENT_SCULPT_ROOT` 与系统标准路径 `%ProgramFiles%\PowerShell\7\pwsh.exe`，详见[旧版交接说明](skills/blender-agent-sculpt/references/live.md)）。

## 本地作业与安全说明

- 只使用受信任的本地工程、清单和工具目录，保留可回退副本。后台开启离线模式、禁用自动执行，但不能作为不可信文件的安全沙箱。工具不会联网或上传作业。
- 作业目录包含绝对路径、网格坐标、截图和候选副本，请保持本地私密，不要提交到版本库。本发行包不携带任何角色模型、参考图或第三方资产。
- 独立冷重开仅证明受检几何与受保护数据满足约定，不能替代真实多角度渲染、动作变形与碰撞检查。详见[验证记录与边界](docs/VALIDATION.md)。

## 测试与构建

在仓库根目录使用 Blender 随附的 Python 或带 NumPy 的 Python 3.11 以上版本运行单元测试与构建脚本（打包仅依赖标准库，输出目录须尚不存在）：

```powershell
& $python -B -m unittest discover -s tests
& $python -B scripts/build_release.py dist
& $env:BLENDER_EXE --background --factory-startup --command extension validate ./dist/agent_sculpt_workflow-0.7.0.zip
```

发行文件清单见 [scripts/release-files.txt](scripts/release-files.txt)，许可与声明见 [NOTICE.md](NOTICE.md)。
