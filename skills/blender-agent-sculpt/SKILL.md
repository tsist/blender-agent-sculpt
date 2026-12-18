---
name: blender-agent-sculpt
description: 用 Blender 5.3.0 查询控制网格、按参考微调静态基模、分区保护并保持拓扑。适合反馈图定位、回显与选区预览、批量抓取、联动薄层、整理边流、重放与撤回，也可查阅旧版现场交接流程。
---

# Blender 控制网格精修

**反馈图定位**　使用 main 源码的 [sculpt pinpoint](references/view-mark.md)。先看原图和回显，核实命中、遮挡层与共享影响，再用同一请求的核对摘要获取 `selection_preview`。检查核心、过渡、固定、允许与跟随范围。标记和回执均不授予改形权限。

## 开始前

1. 确认目标对象、允许改动的区域和要保留的结构。只做评审时停在查询与观察。工作副本必须包含需要保留的最新修改。有未保存手调时先另存副本，或按[现场交接](references/live.md)处理。
2. 使用 Windows、PowerShell 7 和 Blender 5.3.0 构建 `02f0899d78e3`。在完整仓库的根目录运行下面的命令。后台批处理无需在 Blender 中安装插件。
3. 核实版本、单位、朝向和对象精确名称。先用默认批处理查询，检查 `blocked`、对象和网格的引用、点序、形态键、可见面、遮罩和修改器。不要移除绑定或依赖来通过检查。

```powershell
$env:BLENDER_EXE = (Resolve-Path -LiteralPath (Read-Host '输入 blender.exe 的完整路径')).Path
$env:BLENDER_AGENT_SCULPT_ROOT = $PWD.Path
./blenderctl.ps1 discover --product sculpt --actions
./blenderctl.ps1 sculpt batch --help
```

将技能复制到其他目录时保留完整的仓库，设置 `BLENDER_AGENT_SCULPT_ROOT` 为该可信仓库的绝对路径。仓内脚本可以自行向上查找根目录。下文的 `python` 指带 NumPy 的 Python 3.11 或更高版本，可使用 Blender 随附的 Python。测距脚本需要 Blender 进程，由方案工具调用。

## 选择流程

| 需求 | 入口 | 检查重点 |
| --- | --- | --- |
| 同一初态下协调多个控制，保留重放和撤回能力 | [batch 0.2.0，默认](references/batch.md) | 查询、签名预演、应用、独立重开 |
| 依次对位、松弛、平滑或贴面 | [studio 0.5.1，试用](references/studio.md) | 版本、草案、在途提交和最后一次核准的副本 |
| 按高度改轮廓，让第二层跟随 | [studio 的 field 与 transfer](references/fields.md) | 轴向、过渡、刚性区和配对距离 |
| 对照多视图或辨认遮挡 | [参考分层与观察](references/layer-usage.md) | 同尺度正交、可见层和未参与调整的角度 |
| 在活动窗口交出快照、按层预览 | [冻结的 0.1.0 流程](references/live.md) | 使用匹配的插件，明确人工确认和适用范围 |

batch 与 studio 面向单个本地、独立、静态、未绑定的中性网格。支持无形态键或仅有一个与网格一致的相对 Basis。两种入口的清单、签名和历史不能互换。脚本的输入应来自当前可信作业，保留原始 JSON 回执及其引用的文件。

## 改形和验收

- 从真实网格划分允许区、固定区和过渡带。核对薄层是否共边、是否被修改器隐藏。参考只确定两个投影方向时，保留无法确认的深度。
- 先检查主要轮廓。点距不均时先松弛，弧线折角再局部平滑。保留设计中的棱脊、尖端和不对称。形状变化之后再决定的调整另做一批。
- 预演中区分允许、覆盖和实际移动的点。检查固定区、边长比、翻面、旧缝和新增相交，异常未解释前停止写入。仅对核准的本次签名执行应用。
- 用独立重开结果确认文件可用，再在同角度比较控制线和细分表面。记录实际改动、仍有疑问的部位及未检查的范围。保护控制点仍允许邻近的细分表面变化。后台保存可能改变视口布局，需要另行复核。
