---
name: blender-agent-sculpt
description: 在 Blender 5.3.0 同一视口编辑角色与有机体控制网格，用面组、遮罩、智能取面与顶点组排除限定影响，支持细部地标刚性跟随、全笔刷中线护栏、在线体检、截面观察与独立形态键保存；同时包含批处理、常驻会话与旧版现场交接入口。
---

# Blender 视口雕刻与控制网格精修

## 开始前

1. 确认目标对象、允许改动的区域和需要保留的细部结构。只做评审时停在观察与核对，不写入副本。原工程保持只读，所有修改都在独立工作副本上进行；已有未保存手调时先另存副本，或按[旧版现场交接](references/live.md)处理。
2. 使用 Windows x64、PowerShell 7 与 Blender 5.3.0 构建 `02f0899d78e3`。在完整仓库根目录运行以下初始化命令（仅对当前进程及子进程生效）。使用命令行无需在 Blender 中安装扩展。

```powershell
$env:BLENDER_EXE = (Resolve-Path -LiteralPath (Read-Host '输入 blender.exe 的完整路径')).Path
$env:BLENDER_AGENT_SCULPT_ROOT = $PWD.Path
./blenderctl.ps1 discover --product sculpt --actions
./blenderctl.ps1 sculpt viewport --help
```

将技能复制到其他目录时保留完整仓库，并将 `BLENDER_AGENT_SCULPT_ROOT` 设为该可信仓库的绝对路径。下文的 `python` 指带 NumPy 的 Python 3.11 或更高版本，可直接使用 Blender 随附的 Python。

## 选择入口

| 需求 | 入口 | 检查重点 |
| --- | --- | --- |
| 在同一实时视口看形、划区、试笔调强、保护细部地标并另存独立形态键 | [viewport 0.7.0，默认](references/viewport.md) | 实体/线框/原笼观察、细部刚性跟随、在线体检、独立冷重开 |
| 躯干与软组织大形塑形、粗笼浑圆化、关细分原笼抚平与地标重建 | [软组织塑形要点](references/soft-tissue.md) | 刚性骨骼对齐、分区冻结、全视角圆润度与原笼平直着色体检 |
| 同一初态协调多个静态控制，保留签名预演、重放和按笔撤回 | [batch 0.2.1](references/batch.md) | 查询、签名预演、默认 X 对称、穿层拦截、独立重开 |
| 按顺序对位、沿边松弛、轮廓平滑、调宽或贴面 | [studio 0.5.2，试用](references/studio.md) | 版本、草案、在途提交与最后一次核准副本 |
| 按轴向曲线改轮廓，让邻层跟随 | [studio 的 field 与 transfer](references/fields.md) | 轴向、过渡带、刚性区与配对距离 |
| 对照多视图或辨认前后遮挡 | [参考分层与观察](references/layer-usage.md) | 同尺度正交、可见层与未参与调整的角度 |
| 从反馈原图或聊天截图定位落点、核对遮挡与只读选区预览 | [feedback 定位 view-mark/1](references/view-mark.md) | 原图回显、遮挡层、保护范围与核对摘要（全程只读） |
| 在活动 Blender 窗口交出快照并按层预览 | [冻结的 0.1.0 交接](references/live.md) | 匹配扩展、人工确认与适用范围 |

## 核心编辑原则

- **先看实体与布线，再用画面决定下一笔。** 先在独立副本上检查单位、朝向、原架、修改器与现有形态键。复杂曲面改形前、试笔时和确认后都切一次线框查看边环间距和夹捏，再切回实体看多角度受光；大形定稿前关闭细分并在平直着色下复核原笼。不要用点数、坐标统计或纯 2D 轮廓重合率代替真实三维观察。
- **默认开启局部 X 镜像与中线护栏。** 镜像只对称笔刷影响，保留原模型已有左右差异；成对器官缩放或扭转时开启 `side_center: true` 或显式指定单侧球心。全部五种笔刷在镜像下内置中线防越界护栏，单侧编辑亦可传 `guard_midline: true` 或 `midline_clearance` 保持与 `X=0` 的安全间距。
- **用组合筛选与刚性跟随保护邻区和细部。** 选区支持 `groups` 并集、`require_groups` 交集以及 `exclude_groups / exclude_face_sets / exclude_materials` 排除，且排除在 `mirror_x` 与 `grow` 下保持生效。对于不希望被大形笔刷胀大、拉偏或抹平的细部地标（如皮肤细部突起、肚脐、小饰件、眼球等），先用 `rigid` 标记为刚性跟随区，使其随大形表面平移与旋转而保持原尺度不变，并与周边平滑过渡。
- **分层可回退与独立重开验收。** 视口编辑把改动写入独立相对形态键，可用 `protect_keys` 锁定已验收旧键的顶点实现零重叠分层。每批重要改动经由 `save` 触发另一独立 Blender 进程冷重开核验，确认 `source_protected`、`cold_open` 及归零可复原后再继续下游工序。
