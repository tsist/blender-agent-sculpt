# 版本记录

## v0.7.0 · 2026-12-23

视口雕刻与控制网格精修重大更新。仓库发行版本、命令行版本与 Blender 扩展版本统一至 `0.7.0`。

- **同窗实时视口雕刻（`sculpt viewport 0.7.0` + 3D 视图侧栏「雕刻编辑 → 多尺度雕刻」）**
  - 新增独立隐藏桌面实时视口会话与配套 Blender 3D 视图侧栏，支持在带单骨架与相对形态键的角色网格上即时看图划区、试笔调强、撤回、重做、剖截面与另存独立相对形态键，并由独立后台 Blender 进程冷重开核验。
  - 新增**细部地标刚性跟随保护（`rigid`）**：支持按当前选区、顶点组通配符、面组或空间球半径标记需要保持原始尺寸与细节的细部地标或独立孤岛；在大形 `scale / grab / inflate / smooth / twist` 期间自动按 1-ring 表面锚点计算平移与 Kabsch 局部旋转，保持内部距离不变并以 C2 五次平滑曲线沿外围 `blend` 圈边环过渡到周边曲面；提供青色 `view mode="rigid"` 预览与单笔 `rigid_follow` 开关。
  - 新增**组合布尔选区过滤**：`select` 支持 `require_groups`（必选交集）、`exclude_groups`、`exclude_face_sets`、`exclude_materials`（跨 `mirror_x` 与 `grow` 保持排除）以及 `smart` 模式的 `stop_crease` 折痕边停止。
  - 新增**全笔刷中线防越界护栏**：全部五种笔刷开启 `mirror_x` 时自动锁住中线缝并禁止越过 `X=0`，支持自定义 `midline_clearance` 与 `seam_tol`；单侧非镜像编辑亦可通过 `guard_midline: true` 或 `midline_clearance` 启用，并在侧栏面板暴露「中线间距」与「刚性跟随地标 / 刚性过渡环」。
  - 新增 **6 种平滑算法**（`uniform / taubin / tangential / delta_diffuse / inverse_length / cotangent`）与 `preserve_volume / symmetrize`、**非破坏观察隐藏层（`view_hide`）**、**关细分/平直着色原笼检视**（`subsurf: false` / `shade_flat: true`，保存自动暂撤复原）、**只读在线体检（`audit`）**、`protect_keys` 零重叠分层锁定、成对体块 `side_center: true` 单侧重心缩放/扭转、仅控件基型保存（`controls`）与可选定高审形副本（`fitting`）。
- **批处理 0.2.1 与常驻会话 0.5.2**
  - 批处理与常驻会话默认开启局部 X 对称，增加分离薄层穿层拦截与编辑模式镜像状态冷重开核验。
  - 新增无外部资产依赖的视口端到端测试 `tests/viewport_smoke.py` 及 70 余项选区/笔刷/对称/刚性跟随单元测试。
- **只读反馈图定位（`sculpt pinpoint` / `view-mark/1`）**
  - 完整合入 `main` 分支的 [sculpt pinpoint](skills/blender-agent-sculpt/references/view-mark.md) 能力：从原图或聊天截图生成只读回显、遮挡记录和选区预览，支持细分后末级遮罩的逐角面追溯。
- **配套代理技能更新**
  - 完整更新 `skills/blender-agent-sculpt`（新增 `references/viewport.md` 与 `references/soft-tissue.md`，保留 `references/view-mark.md`，同步 `SKILL.md`、`batch.md`、`studio.md` 与 `agents/openai.yaml`）。

## v0.2.0 · 2026-12-18

首次公开发行。发行标签按默认批处理版本编号，界面扩展与试用会话保留各自的版本。

- **批处理 0.2.0**　从同一控制网格查询区域，协调抓取、滑移、松弛及保形跟随。预演后核对签名，独立保存及重开，可从原批次重放或移除指定控制。
- **常驻会话 0.5.1，试用**　按真实网格边流处理对位、松弛、平滑和宽度。按依赖恢复可用步骤，显式指定时允许在下限内减弱边长冲突。用实际退出时间和验证凭据决定候选是否可交付。
- **扩展 0.1.0，冻结**　保留物体与选区核对、快照、图层预览、人工确认及撤回。为独立发行加入显式工具根路径。旧版仅保留既有能力。
- **独立入口与技能**　提供配套的 PowerShell 启动器、离线作业目录、合成测试和中文操作手册。薄片测距固定使用发行版内置采样器。命令行不提供通用脚本执行服务。
