# 验证范围与边界（v0.7.0）

验证环境为 Windows x64、PowerShell 7、Blender 5.3.0 构建 `02f0899d78e3`。所有公开端到端测试均直接对解压后的独立发行包执行，仅使用脚本生成的合成几何，不依赖任何外部角色或私有资产。

| 环节 | 检查的结果 |
|---|---|
| 单元测试（`python -B -m unittest discover -s tests`） | 142 项全部通过。覆盖选区布尔过滤（`exclude_groups / require_groups / exclude_face_sets / exclude_materials / stop_crease`）、全笔刷中线护栏与安全间距、细部地标刚性跟随（双侧独立、平滑、孤岛、硬锁与零强度复位）、6 模式平滑、反馈图裁切对齐（`test_mark_alignment.py`）、批处理对称/穿层拦截、常驻沿边/区域场与退出凭据 |
| [视口雕刻端到端实测](../tests/viewport_smoke.py) | 原文件保持不变。合成双峰带地标与侧翼网格：`open` 预设 `rigid_groups`、`view mode="rigid"` 渲染青色地标图、`select` 结合 `require_groups` 与 `exclude_groups`（侧翼位移 `0.000 mm`）、双侧 `scale`（`side_center: true`、`midline_clearance: 0.005`）加 `delta_diffuse` 平滑后，地标随主曲面外移 `12.9112 mm` 而内部最大距差仅 `0.000161 mm`；`audit` 控制笼与求值表面中线越界均为 `0`、左右对称差 `0.0 mm`；关细分平直着色态执行 `save` 自动暂撤复原并通过独立进程冷重开；`close` 干净回收会话与临时目录 |
| [批处理与常驻会话端到端实测](../tests/smoke.py) | 原文件保持不变。3×3 共 9 顶点网格抬高中点 0.5 mm：拒绝错误签名且不写盘，应用、重放、撤回与常驻提交均通过独立进程冷重开，控制点与求值摘要与预期一致 |
| [反馈图定位测试](../tests/pinpoint_smoke.py) | 保留 `main` 分支的只读反馈图定位、遮挡记录、选区预览及合成截图裁切测试（`test_mark_alignment.py`） |
| Blender 扩展校验（`extension validate`） | `agent_sculpt_workflow-0.7.0.zip` 通过 Blender 5.3.0 官方扩展校验（`Success parsing TOML`，退出码 0），打包清单为 `scripts/release-files.txt`（全量 UTF-8 LF，生成确定性 `SHA256SUMS.txt`） |

## 如何判断是否成功

1. 检查命令行退出码与返回 JSON 的 `ok` 字段。
2. 视口雕刻 `save` 后核对 `source_protected: true`、`cold_open: true` 与返回的 `candidate`（含 `file` 和 `expected_sha256`）及 `cold_report`，必要时用 `audit` 复核跨键重叠、中线越界与原笼指标。
3. 批处理与常驻会话核对 `report`、`candidate`、`cold_open` 与冷重开报告，将磁盘文件实际 SHA-256 与回执比对，再回到真实视口检查多角度受光与细分结果。

## 已知限制

- 仅在上述 Windows x64 + Blender 5.3.0 构建 `02f0899d78e3` 实测，未验证其他操作系统或其他 Blender 版本。
- 隔离桌面视口会话依赖 Windows `CreateDesktopW`；若外层运行环境通过受限 Job Object 强制随短命令结束回收子进程（`open` 返回 `job_isolated: false`），须在同一个常驻进程或单脚本中顺序执行 `open → ... → close`。
- 独立冷重开仅验证受检控制网格、相对形态键与受保护元数据一致，不能替代最终造型审美、动作变形、跨物体碰撞或渲染材质验收。
- 工具全程离线运行、无自动更新与云端推理，也不作为不可信 `.blend` 或脚本的安全沙箱。请仅在可信本地工作副本上操作，并保持作业目录私密。
