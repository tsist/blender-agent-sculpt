# Blender Agent Sculpt

在已有控制网格上改形，把修改限制在指定区域。默认流程先预演，再用签名生成独立工作副本。另一个 Blender 进程重开文件，核对控制点、受保护数据与求值结果。原工程保持不变。

**首发 v0.2.0** · Windows x64 · Blender 5.3.0，构建 `02f0899d78e3` · PowerShell 7 · [GPL-3.0-or-later](LICENSE) · [English](README.en.md)

[下载发布包](https://github.com/tsist/blender-agent-sculpt/releases/tag/v0.2.0) · [配套技能](skills/blender-agent-sculpt/SKILL.md) · [验证范围](docs/VALIDATION.md) · [版本说明](CHANGELOG.md)

**main 新增 [反馈图定位与回显](skills/blender-agent-sculpt/references/view-mark.md)**。使用当前源码和配套 [blenderctl](https://github.com/tsist/blenderctl) 的真实视口报告。运行 `./blenderctl.ps1 sculpt pinpoint --manifest <请求.json>`，先看原图上的落点与遮挡，再核对雕刻保护区或硬表面控制面。全程只读。下列 v0.2.0 下载包尚无此命令。

## 选一种入口

| 需要做的事 | 入口 | 可用范围 |
|---|---|---|
| 多处抓取、移线、切向松弛、保形跟随 | [批处理 0.2.0](skills/blender-agent-sculpt/references/batch.md) | 默认。同一初态协调多个控制。可重放整批或撤掉选定控制再计算 |
| 依次对位、松弛、沿边平滑、调整宽度或贴面 | [常驻会话 0.5.1](skills/blender-agent-sculpt/references/studio.md) | 试用。隔离进程连续编辑，支持局部重算、异步验证及中断恢复。耗时取决于编辑任务 |
| 手调中交出快照，分层预览、调节和确认 | [Blender 扩展 0.1.0](skills/blender-agent-sculpt/references/live.md) | 可选。保留既有交接流程，使用独立图层候选。批处理结果不能直接送进此面板 |

批处理和常驻会话面向单个可见、本地、单用户、未绑定的静态网格，形态键限无键或仅有一致的相对 Basis。绑定、动作、共用数据或未验证的修改器可能阻止写入。查询会列出原因。不要为消除提示拆掉既有依赖。

## 下载什么

- **首次使用**　解压 [blender-agent-sculpt-0.2.0.zip](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.2.0/blender-agent-sculpt-0.2.0.zip)。包含命令行、插件源码、技能、示例和测试。也可直接克隆此仓库。使用命令行无需安装扩展。
- **需要界面**　另取 [agent_sculpt_workflow-0.1.0.zip](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.2.0/agent_sculpt_workflow-0.1.0.zip)，保持压缩状态，从 Blender 的「偏好设置 → 获取扩展 → 从磁盘安装」选择它。快照交接依赖完整工具包。
- **已有工具，只装技能**　解压 [blender-agent-sculpt-skill-0.2.0.zip](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.2.0/blender-agent-sculpt-skill-0.2.0.zip)，将整个 `skills/blender-agent-sculpt` 复制到代理可发现的技能目录，保留同包的许可和声明。技能不包含 Blender 和命令行。
- [SHA256SUMS.txt](https://github.com/tsist/blender-agent-sculpt/releases/download/v0.2.0/SHA256SUMS.txt) 给出三个文件的 SHA-256。下载后可用 `Get-FileHash -Algorithm SHA256 -LiteralPath <压缩包路径>` 核对。

## Linux x86-64：查询、预演、另存与撤回

在 Linux Blender 5.3.0（`02f0899d78e3`）上直接用 Python 启动，
不用 PowerShell 或安装扩展。使用可信、独立保存的本地工程，指定预期 SHA-256。
Linux 接口开放同步 `sculpt batch` 的 `query`、`preview`、`apply`、`replay` 和 `undo`。预演计算变形、
验证选区并产生签名，但不写 Blend 文件。用原预演签名对无外部依赖的可信工程执行
`apply`，经第二个 Blender 进程重开后才发布新作业中的 `batch-candidate.blend`，
保持原件和已有输出不变。作业目录必须在支持 Linux 文件租约、`O_TMPFILE` 和
`/proc/self/fd` 描述符硬链接的本地文件系统。重放与撤回复用当前工具下核验过的原始回执，
并分别另存独立候选；不改之前的作业。驻留工作台和现场交接仍走 Windows。

```sh
export BLENDER_EXE=/absolute/path/to/blender
python3 -B tools/blenderctl/cli.py discover --product sculpt --actions
python3 -B tests/linux_batch_preview.py /absolute/path/to/new-evidence-directory
```

## 首次运行

在解压后的 `blender-agent-sculpt` 根目录打开 PowerShell 7，选择受信任的 Blender 安装。启动器默认使用该安装随附的 Python。变量仅对当前进程和之后启动的子进程生效。

```powershell
$env:BLENDER_EXE = (Resolve-Path -LiteralPath (Read-Host '请输入 blender.exe 的完整路径')).Path
$env:BLENDER_AGENT_SCULPT_ROOT = $PWD.Path
$python = Join-Path (Split-Path $env:BLENDER_EXE) '5.3/python/bin/python.exe'
./blenderctl.ps1 discover --product sculpt --actions
./blenderctl.ps1 sculpt batch --help
```

确认命令可用后，可用下面的例子做第一次实际编辑。脚本在新目录中生成一个由 9 个顶点、4 个四边面组成的网格，只抬高中点 0.5 毫米，检查签名错误的提交被拒，再验证应用、重放、撤回与常驻提交。可打开输出目录中的 `grid.blend` 和 `jobs` 下的 `batch-candidate.blend` 对照。包含空格的路径可直接使用。

```powershell
$sample = Join-Path $env:TEMP ('sculpt-' + [guid]::NewGuid().ToString('N'))
& $python -B tests/smoke.py $sample
if ($LASTEXITCODE) { throw '请保留测试目录并查看对应回执' }
$sample
```

自己的副本从[读取网格、选区和签名预演](skills/blender-agent-sculpt/references/batch.md)开始。移动前先确认单位、点号、实际显示的层和固定区。已有足够的局部视图就沿用，遮挡或纵深不明时再补对应角度。需要顺序调整时，查看[区域曲线与邻层跟随](skills/blender-agent-sculpt/references/fields.md)。

### 可选面板

安装同版扩展后，在设好以上环境变量的终端执行 `& $env:BLENDER_EXE`，在物体模式选中独立网格，打开三维视图的 **N 面板 → 局部精修**。先「核对目标和选区」，需要交接时才按「交出独立快照」。该操作会把当前工程连同未保存的内容复制到工具根目录的 `runtime/`。操作员需要明确选择预览、复核和确认应用，应用后仍须自行另存。面板查找系统标准位置的 `%ProgramFiles%\PowerShell\7\pwsh.exe`，仅在 PATH 配置便携版 PowerShell 不足以启用交接。详见[交接步骤和限制](skills/blender-agent-sculpt/references/live.md)。

## 本地作业和版本

- 只使用受信任的本地工程、清单和工具目录，保留可回退副本。后台开启离线模式、禁用自动执行，不能隔离恶意文件。工具不会上传作业。
- 作业记录可能含绝对路径、模型坐标、未保存工程和本地图片。保留完整作业目录，避免把它提交到版本库。发布包不携带任何角色文件或第三方模型。
- 预演签名关联实现、源和配方。工具更新、换源或更改配方后重新查询、预演。不要跨版本或跨发行环境复用签名。常驻请求超时先查 `receipt` 和 `status`，不要重复提交。
- 重开只证明受检数据符合约定。最终造型、材质、动作及外部物体碰撞仍需在实际使用条件下观察。[验证记录与边界](docs/VALIDATION.md)列明了已验证和未覆盖的内容。

## 测试与构建

在仓库根目录使用 Blender 随附的 Python 或带 NumPy 的 Python 3.11 以上版本。打包只依赖标准库，输出目录必须尚不存在。

```powershell
& $python -B -m unittest discover -s tests
& $python -B scripts/build_release.py dist
& $env:BLENDER_EXE --background --factory-startup --command extension validate ./dist/agent_sculpt_workflow-0.1.0.zip
```

构建清单在 [scripts/release-files.txt](scripts/release-files.txt)。修改或增补发行文件时同步更新清单。源代码和许可见 [NOTICE.md](NOTICE.md)。
