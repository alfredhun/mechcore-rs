# MechScript v2 与声明式 JSON 完整参考手册

本文档详细记录 **MechCore-RS v1.5.7** 的增量式脚本语言 **MechScript v2** 以及底层声明式 `AssetDocument` JSON Schema。

---

## 1. 基础约定

- **坐标系**：右手 **Z-up** 坐标系（+X 右，+Y 前/后依视图约定，+Z 上）。
- **默认单位**：毫米（`mm`）；角度单位为度（`deg`）；密度单位为 `g/cm³`。
- **中心点约定**：所有几何图元的 `at=[x, y, z]`（JSON 中为 `center`）默认指向零件**几何中心** `[0, 0, 0]`。
- **颜色格式**：`col=[r, g, b]` 自动兼容 `0..255` 整数与 `0.0..1.0` 归一化浮点 RGB。
- **增量覆盖（Upsert）**：同一 `id` 再次声明会原地替换已有特征或装配节点，适合 AI Agent 与工程师分步迭代。
- **安全执行配额**：表达式最大递归深度 `64`、单循环最多 `10,000` 次迭代、单次求值最多 `50,000` 条语句、宏/代码块嵌套上限 `16` 层。

---

## 2. 控制流、表达式与管道语法

### 2.1 变量、表达式与内置数学函数
支持 `let` 变量绑定、四则运算、字符串拼接（如 `"bolt_" + i`）、列表字面量以及以下内置数学函数（三角函数参数均为**角度制**）：
- `sin(deg)`, `cos(deg)`, `tan(deg)`, `asin(x)`, `acos(x)`
- `sqrt(x)`, `abs(x)`, `min(a, b)`, `max(a, b)`

```text
let n = 8
let bcr = 60
for i in 0..n:
  let a = i * (360 / n)
  cyl("pin_" + i, r=4, h=20, at=[bcr * cos(a), bcr * sin(a), 10], mat="chrome")
```

### 2.2 宏定义（`def`）与缩进块
支持带参数的可复用子装配/零件宏（以缩进定义代码块）：

```text
def mounting_boss(name, x, y, r_out, r_in, h):
  cyl(name + "_hole", r=r_in, h=h + 4, at=[x, y, h / 2])
  cyl(name, r=r_out, h=h, at=[x, y, h / 2], mat="anodized_aluminum") | sub(name + "_hole")

mounting_boss("b1", -30, -20, 10, 4.5, 16)
mounting_boss("b2",  30, -20, 10, 4.5, 16)
```

### 2.3 管道链式语法（`|`）
管道符 `|` 会自动将左侧生成的零件 `id` 绑定为右侧算子的目标输入并原地更新：

```text
cyl("bore", r=15, h=24)
cyl("flange", r=50, h=14, mat="brushed_steel")
  | sub("bore")
  | bevel(w=1.5, sel="top_rim", segs=2)
  | shell(t=3.0, open="bottom")
```

支持在 `|` 管道右侧自动绑定上游 `id` 的修饰算子包括：
`sub` / `subtract` / `union` / `intersect` / `bool` / `bevel` / `shell` / `simplify` / `decimate` / `subdiv` / `mirror` / `array` / `polar`。

---

## 3. 文档与会话控制命令

| 命令 | 语法与参数 | 说明 |
| :--- | :--- | :--- |
| `asset` | `asset("name", mat="brushed_steel")` | 设置 `asset_id` 与全局默认 `material_preset` |
| `del` | `del("id")` | 删除指定 `id` 的几何特征、装配节点及相关断言/接触白名单 |
| `load` | `load("relative/model.json")` | 从工作区沙箱内加载已有 `.json` 特征树替换当前文档（禁止路径穿越） |
| `jig` | `jig("template_name", params='{...}')` | 实例化 7 种内置参数化模板之一并合并其算子与装配节点 |
| `raw_op` | `raw_op('{"type":"SdfField",...}')` | 逃生舱：直接注入任意声明式 `FeatureOp` JSON（如 `SdfField`、`WindingRepair`、`ImportMesh`、`ProfileSweep` 等） |
| `density` | `density("part_id", 0.04)` | 覆盖指定零件的物理计算密度（单位 `g/cm³`），用于质量/质心精确核算 |

---

## 4. 几何图元命令速查

所有几何图元均支持通用可选参数：`at=[x, y, z]`（中心点）、`mat="preset"`（材质）、`col=[r, g, b]`（颜色）。支持跨行括号调用。

| 命令 | 必填参数 | 可选参数与默认值 | 对应 JSON `FeatureOp` |
| :--- | :--- | :--- | :--- |
| `cyl` | `id`, `r=`, `h=` | `segs=48`, `at=[0,0,0]`, `mat`, `col` | `Cylinder` |
| `box` | `id`, `size=[x,y,z]` | `r=0`（`>0` 自动生成圆角盒）, `segs=2`, `at`, `mat`, `col` | `Box` / `RoundedBox` |
| `cone` | `id`, `r0=`, `h=` | `r1=0.0`, `segs=36`, `at`, `mat`, `col` | `Cone` |
| `torus` | `id`, `R=`（或 `major=`）, `r=`（或 `minor=`） | `segs=36`, `tube_segs=18`, `at`, `mat`, `col` | `Torus` |
| `hollow_box` | `id`, `size=[x,y,z]`, `t=` | `open="top"` (`top\|bottom\|left\|right\|front\|back`), `at`, `mat`, `col` | `HollowBox` |
| `gear` | `id`, `m=`, `z=`, `h=` | `pa=20.0`（压力角 deg）, `at`, `mat`, `col` | `InvoluteGear` |
| `coil` | `id`, `R=`, `r=`, `turns=`, `pitch=` | `segs=16`, `at`, `mat`, `col` | `HelixCoil` |
| `extrude` | `id`, `poly=[[x,y],...]`, `h=` | `at`, `mat`, `col` | `Extrude` |
| `tube` | `id`, `pts=[[x,y,z],...]`, `r=` 或 `radii=[...]` | `segs=18`, `sub=8`, `mat`, `col` | `SplineTubeSweep` |
| `rev` | `id`, `prof=[[r,h],...]` | `axis="Z"` (`X\|Y\|Z`), `segs=48`, `at`, `mat`, `col` | `Revolve` |
| `loft` | `id`, `secs=[[x,y,z,rx,ry,exp,"Z"],...]` | `segs=40`, `mat`, `col` | `Loft` (SuperEllipse) |

---

## 5. 特征编辑、布尔与阵列命令

| 命令 | 语法与参数 | 默认值与说明 |
| :--- | :--- | :--- |
| `holes` | `holes("target_id", n=, bcr=, r=, h=, segs=12, bore=)` | 在目标圆柱上生成极坐标通孔阵列与可选中心孔 `bore` |
| `sub` / `subtract` | `sub("id", "target", "tool", consume=1)` | 3D 实体布尔差集（管道中：`\| sub("tool")`） |
| `union` | `union("id", "target", "tool", consume=1)` | 3D 实体布尔并集（管道中：`\| union("tool")`） |
| `intersect` | `intersect("id", "target", "tool", consume=1)` | 3D 实体布尔交集（管道中：`\| intersect("tool")`） |
| `bool` | `bool("id", op="Union\|Subtract\|Intersect", target=, tool=)` | 通用布尔算子（默认 `consume_operands=true`） |
| `bevel` | `bevel("id", src=, w=2.0, sel="top_rim", segs=2, consume=1)` | 参数别名：`width=`/`w=`、`selector=`/`sel=`、`segments=`/`segs=`；`segs=1` 为斜切倒角，`segs>=2` 为圆角 |
| `shell` | `shell("id", src=, t=2.4, open="top", consume=1)` | 参数别名：`thickness=`/`t=`、`open=`/`selector=`；生成水密薄壁空腔 |
| `simplify` / `decimate` | `simplify("id", src=, ratio=0.5, err=0.1, crease=30, keep_boundary=1, consume=1)` | 保拓扑 QEM 网格简化（自动校验 Link Condition 与保护解析曲面边界） |
| `subdiv` | `subdiv("id", src=, levels=1, crease=42)` | 保折痕 Loop 细分平滑（支持 `levels=1..3`） |
| `mirror` | `mirror("id", src=, plane="XY\|XZ\|YZ")` | 对称镜像复制 |
| `array` | `array("id", src=, n=, step=[x,y,z])` | 线性阵列复制（包含原始件在内共 `n` 份） |
| `polar` | `polar("id", src=, n=, axis="Z", at=[0,0,0])` | 环形极坐标阵列复制 |

### 语义选择器（`sel` / `selector` / `open`）
用于 `bevel` 与 `shell` 精准选中拓扑边或面：
- `all`、`top`、`bottom`、`sides`、`top_rim`、`bottom_rim`、`outer_rim`、`vertical`、`horizontal`、`sharp`（默认 `30°`）
- JSON Schema 另支持参数化选择器：`sharp_edges { min_angle_deg }`、`by_normal { dir, tolerance_deg }`、`z_range { min_z, max_z }`，以及带通配符的确定性拓扑边名 `named_edge { name: "*.bore_cyl|*.top" }`。

---

## 6. 装配体、运动学（FK）、配合与断言

### 6.1 锚点与装配节点
- **`anchor("part", "name", [x, y, z], axis=[nx, ny, nz])`**：在零件局部坐标系中注册命名配合锚点与可选方向向量。
- **`node("id", ...)`**：声明层级装配节点，支持共享 `part` 几何实例化：
  - 层级与几何：`parent="parent_id"`、`part="part_id"`
  - 静态位姿与爆炸：`at=[x, y, z]`、`rot=[rx, ry, rz]`（度）、`exp=[dx, dy, dz]`（爆炸位移向量）
  - 旋转关节：`joint="X|Y|Z"`、`deg=0`、`lim=[min_deg, max_deg]`
  - 平动关节：`slide="X|Y|Z"`、`travel=0`、`lim=[min_mm, max_mm]`
  - Mate Connector 配合：`mate=["parent_anchor", "child_anchor"]` 或 `mate=["pa", "ca", "kind"]`，其中 `kind` 支持：
    - `point`（仅点对齐平移）
    - `coaxial`（同轴对齐 `+p_axis`）
    - `coplanar`（面贴面反向对齐 `-p_axis`）
    - `flush`（共面齐平 `+p_axis`）
    - `concentric_seat` / `seat` / `concentric`（同心端面落座）
    - 可搭配 `gap=` / `offset=` 指定沿轴间隙（mm）
  - 内联运动耦合：`driver="driver_node_id"`、`ratio=1.0`、`couple_offset=0.0`

### 6.2 零锚点相对定位（Relational Placement）
无需手工计算坐标，直接基于父/兄弟节点包围盒实现防干涉自动排布：
- **`on("node", "target", face="top|bottom|left|right|front|back", gap=0)`**：将 `node` 贴附于 `target` 的指定面并留出 `gap` 毫米间隙。
- **`align("node", "target", axis="X|Y|Z|XY|XYZ", mode="min|center|max", offset=0)`**：在指定轴向上按最小/中心/最大边界对齐并偏移。

### 6.3 运动传动耦合（`couple`）
- **齿轮比**：`couple("driven", driver="drv", ratio=-0.5, offset=0)`
- **齿轮齿条（度 → mm）**：`couple("rack", driver="pinion", kind="rack_pinion", r=15)`（自动按 `r * π / 180` 换算）
- **丝杠副（度 → mm）**：`couple("nut", driver="screw", kind="screw", pitch=4)`（自动按 `pitch / 360` 换算）

### 6.4 运动包络与几何断言
在 `inspect`、`pose` 或 `eval(..., strict_collision=true)` 时自动沿关节行程采样验证：
- **`assert_no_collision(margin=0.05)`**：全行程禁止零件干涉（可设安全余量 mm）
- **`assert_clearance("part_a", "part_b", min=1.0)`**：强制指定两零件之间在全行程保持最小间隙
- **`assert_connected(gap=0.2)`**：校验装配体各部件连通性，避免悬空脱节
- **`allow_contact("part_a", "part_b")`**：允许指定零件对接触或过盈配合（如过盈销钉、螺纹副）

---

## 7. 声明式 `AssetDocument` JSON 与 27 种 `FeatureOp`

MechScript v2 最终会被编译为标准的 `AssetDocument` JSON；用户也可直接编写 JSON 并通过 `mechcore compile` / `eval` / WASM API 编译。顶层字段包括：

```json
{
  "asset_id": "example_part",
  "units": "mm",
  "coordinate_system": "right_handed_z_up",
  "material_preset": "brushed_steel",
  "explode_factor": 0.0,
  "strict_topology": true,
  "part_anchors": {},
  "part_anchor_axes": {},
  "part_densities": { "insulation_layer": 0.04 },
  "assertions": [],
  "allow_contact": [],
  "ops": [],
  "assembly": []
}
```

> 兼容写法：每个算子对象支持 `"type": "..."` 或 `"op": "..."` 作为类型标签。

### 全部 27 种 `FeatureOp` 清单
1. **基础解析体**：`Cylinder`, `Box`, `Cone`, `Torus`, `RoundedBox`, `HollowBox`
2. **机械与工业放样/扫掠**：`PolarHolePattern`, `Loft`（支持 `SuperEllipse`、`NacaAirfoil` 四位数翼型、`Polygon`）, `Revolve`, `ProfileSweep`, `Extrude`, `InvoluteGear`, `HelixCoil`
3. **布尔与阵列变形**：`Boolean`（`Union` / `Subtract` / `Intersect`）, `Mirror`, `LinearArray`, `PolarArray`
4. **网格拓扑编辑与简化**：`MeshBevel`, `MeshShell`, `Subdivide`, `MeshSimplify`
5. **隐式场与容错修复**：`SdfField`（含 `Sphere`/`Box`/`Cylinder`/`Capsule`/`Torus`/`GyroidLattice`/`Union`/`Subtract`/`Intersect`/`SmoothUnion`/`SmoothSubtract`/`SmoothIntersect`/`Shell`/`Translate`）, `WindingRepair`
6. **外部导入与植物/实例化**：`ImportMesh`（STL/OBJ，自动剥离 UV）, `SplineTubeSweep`, `BotanicalLeafPrototype`, `InstancedScatter`（支持显式实例矩阵或确定性程序化散射 `ProceduralScatter`）
