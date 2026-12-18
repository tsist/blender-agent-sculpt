# 区域曲线与邻层跟随

在 [studio](studio.md) 的一次预演里，先用 `field` 让外壳上缘轻微前倾，再用 `transfer` 带动覆盖片。下面是独立的合成示例。两片互不连接的四边形平行 XZ，宽和高均为 10 毫米。第一片在 Y=0，第二片在 Y=−0.5。每片前两点位于 Z=0，后两点位于 Z=10，两片绕序和起点相同。点号只用于说明对应关系。

```json
{
  "config": {
    "regions": {
      "shell":{"ids":[0,1,2,3]},
      "trim":{"ids":[4,5,6,7]},
      "both":{"union":["shell","trim"]}
    },
    "allow":"both",
    "max_mm":0.4,
    "max_stretch":1.1
  },
  "steps":[
    {"id":"lean","kind":"field","region":"shell",
     "knots":[[0,[0,0,0]],[10,[0,-0.25,0]]]},
    {"id":"carry","kind":"transfer",
     "pairs":[[0,4],[1,5],[2,6],[3,7]],"max_gap_mm":0.6}
  ]
}
```

## 形变曲线

区域与保护锁定在批初态，位置按每步开始时的形体计算。隐藏、固定和满遮罩点不动，软遮罩衰减位移。

- `origin_mm` 默认为世界原点，`axis` 默认沿 Z。高度为沿主轴从原点量出的有符号距离。`lateral` 指定横轴，避免与主轴平行。纵深轴由主轴叉乘横轴得到。
- `knots` 逐行给高度和世界位移，`scale` 给高度和横向、纵深两个正倍率。每条曲线用 1 至 64 个严格递增的高度，范围外保持端值。默认线性插值，`curve:"smooth"` 在节点处斜率为零。只想改中段时在两端留零位移或单位倍率。
- `positive` 和 `negative` 可分别给横轴两侧增加位移，格式与 `knots` 相同。`blend_mm` 控制从中线到全量的过渡宽度。`cap_mm` 限制横向缩放的作用臂长。
- `bounds_mm` 和 `fade_mm` 控制沿主轴的范围和淡入。`center_mm` 配合 `radius_mm` 可限定球形或椭球形影响区，三个半径依次对应横向、纵深、主轴。衰减和 `strength`、软保护相乘。两者均省略时没有椭球衰减。
- `smooth_iterations` 平滑相邻点的位移场。要调整几何点距，用 `arc_relax`。将必须整体移动的命名区放入 `rigid`，每组共同使用衰减后位移的平均值，各组须互不重叠且完整可动。保持静止的区域加入 `config.fixed`。

## 薄层配对

明确对应时用 `pairs`，格式为源点与目标点。需要最近点时改用 `"source":"shell","region":"trim"`。两种方式都基于批初态配对。检查 `max_gap_mm`，避免误选背面或另一侧。等距离歧义须重新指定点对。一个源点可带多个目标，目标不能重复、与源重叠或处于软保护中。

跟随位置等于目标批初态加源点本批累计位移。重复传递不会持续累加。目标已有不同位移时先检查冲突，明确需要覆盖时才给 `replace:true`。逐点跟随无法保证整个薄片刚性，也无法保证细分后法向距离不变。复核时检查覆盖、实际移动、层间距和是否穿插。

## 离线试算强度

优先用常驻预演的 `adapt`。需要在不改变草案的情况下比较边长约束时，使用 [fit_strength.py](../scripts/fit_strength.py)。沿用 studio 查询时的 `$dir` 和 `$v`，将上述 JSON 保存为 `field.json`，为这个双层模型单独生成同版本完整回执。输出文件须全新且在会话外。

```powershell
python -B ./skills/blender-agent-sculpt/scripts/fit_strength.py "$dir/mesh.reply.json" "$dir/field.json" "$dir/suggested.json" --version $v --steps lean --minimum 0.7
```

仅按明确点名的 field、align、width、smooth、arc_relax 或 project 尝试减弱。离线试算允许调整 project，改变的是贴面深度，需单独复查间距。只有出现边长超限并产生有效建议时才写出新清单。其他冲突应修改锚点或范围。建议仍须通过正式预演、提交和独立重开。

工具要求同版本、无在途提交、完整有序点面与邻接。材料名和已选状态无法仅从查询重建。使用顶点组时，在查询清单 `regions` 中给出相同的 `group` 与 `threshold`。查询的请求号必须按下面的方式生成，再将原文件通过 `--query-spec $spec` 传给脚本。无顶点组时可省略该选项。

```powershell
$id = 'g' + (Get-FileHash -LiteralPath $spec -Algorithm SHA256).Hash.ToLowerInvariant().Substring(0,32)
```
