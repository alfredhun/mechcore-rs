# MechCore-RS

<p align="center">
  <strong>纯 Rust · 零贴图默认 · 零 C/C++ 外部依赖 · 全品类工业 3D 几何编译内核与 AI Agent MCP 引擎</strong>
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-1.5.7-blue.svg" />
  <img alt="Rust" src="https://img.shields.io/badge/Rust-2021%20Edition-orange.svg" />
  <img alt="License" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green.svg" />
  <img alt="MCP" src="https://img.shields.io/badge/MCP-2024--11--05%20stdio-purple.svg" />
  <img alt="WASM" src="https://img.shields.io/badge/WASM-Node.js%20%7C%20Browser%20%7C%20Edge-teal.svg" />
</p>

**MechCore-RS** 是一套面向工程 CAD、工业装配仿真与多模态 AI Agent 的无头（Headless）纯 Rust 3D 几何编译引擎。项目以双精度（`f64`）几何内核为基础，提供声明式 JSON 特征树与增量式脚本语言 **MechScript v2**，支持多引擎自动路由布尔运算、解析曲面重建、装配体正运动学（FK）与运动包络碰撞审计、DFM 可制造性评估，以及一键导出 **10 种工程/可视化格式**（离线交互 `.html`、ISO 10303-21 `.step`、`.3mf`、`.glb`、`.stl`、`.svg` 工程图、`.urdf`、`.mcb`、CPU 4 视图 `.png`、`.json`）。

---

## 目录

- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
  - [Windows x64 构建](#windows-x64-构建)
  - [Linux / macOS 构建](#linux--macos-构建)
  - [WebAssembly 与 Node.js 包构建](#webassembly-与-nodejs-包构建)
  - [一分钟体验](#一分钟体验)
- [MCP Server 接入指南](#mcp-server-接入指南)
  - [客户端配置](#客户端配置)
  - [6 个原生 MCP 工具一览](#6-个原生-mcp-工具一览)
- [CLI 命令行参考](#cli-命令行参考)
- [MechScript v2 快速上手](#mechscript-v2-快速上手)
- [内置工程资源](#内置工程资源)
  - [19 种零贴图工业 PBR 材质与默认密度](#19-种零贴图工业-pbr-材质与默认密度)
  - [7 种参数化夹具模板（Jigs）](#7-种参数化夹具模板jigs)
  - [5 种交互式影棚光照预设](#5-种交互式影棚光照预设)
- [WebAssembly / Node.js / Edge SDK（`mechcore-3d`）](#webassembly--nodejs--edge-sdkmechcore-3d)
- [仓库结构与核心模块](#仓库结构与核心模块)
- [测试与工程验证](#测试与工程验证)
- [安全模型与开源协议](#安全模型与开源协议)
- [进阶文档](#进阶文档)

---

## 核心特性

### 1. 纯 Rust 双精度（`f64`）几何内核与多引擎自动路由
- **全局 `f64` 几何计算**：核心精确布尔、AABB 快速求交、分层 CDT 钻孔与曲面拟合均在 `f64` 双精度（`GeoMesh`）与按模型包围盒自适应的尺度容差下运行，仅在渲染与轻量导出边界收窄至 `f32`。
- **精确计算几何谓词**：内置无堆分配的 Shewchuk 自适应精度浮点扩展谓词（`orient2d` / `orient3d`）与 Attene 隐式间接谓词（`LPI` / `TPI`），彻底消除布尔交点二次舍入导致的翻转退化。
- **多策略布尔管线（Kernel Router）**：根据输入几何特征自动路由至最优算法——正交包围盒解析快路径（`aabb_boolean`）、`spade` 2D 分层约束 Delaunay 钻孔（`profile_cdt`，支持通孔/盲孔/锥孔与沉头孔）、局部曲面钻孔（`curved_drill`）、双精度 `Manifold` 闭体布尔（`solid_boolean`）、自适应八叉树隐式场与 QEF 双重轮廓（`octree_sdf`，支持 `smin` 光滑圆角与 Gyroid 晶格），以及广义绕数（GWN）容错水密修复（`winding` + `winding_tree`）。
- **拓扑谱系与保拓扑简化**：全链路追踪 `FaceId` / `EdgeId` 与语义边名（如 `"part.cyl|part.top"`），支持基于语义选择器的水密倒角/圆角（`MeshBevel`）、抽壳（`MeshShell`）、保折痕 Loop 细分（`Subdivide`）以及严格校验 Link Condition 的 QEM 网格简化（`MeshSimplify`）。

### 2. 零贴图（Zero-UV）架构与多格式工业互操作
- **严格零贴图核心**：核心网格与超紧凑 `.mcb`（`MCB1`）二进制流严格不包含 `TEXCOORD_0`，通过逐顶点 1 字节 `material_id` + 离散曲率（`curvature`）在着色器中实时合成金属拉丝、边缘磨损、清漆、玻璃、碳纤维、保温泡沫等 19 种 PBR 材质。同时提供面向 Blender/Three.js/Unreal 的可选 Box / Cylindrical UV `.glb` 导出（`uv_mode`）。
- **10 种一键导出格式**：
  | 格式 | 说明 |
  | :--- | :--- |
  | `.html` | 单文件离线可交互浏览器查看器（内嵌 Base64 `MCB1` 流、WebGL2 离线回退渲染器、5 种影棚光照、实时剖切与爆炸滑块、BOM/质量/重心 HUD，双击即开无需本地服务器） |
  | `.step` / `.stp` | ISO 10303-21 AP214 工业数模导出：自动解析恢复 `Plane`/`Cylinder`/`Cone`/`Sphere`/`Torus` 与 `Line`/`Circle` 边界曲线，支持 `auto` / `instanced`（大型复用装配体实例化） / `flattened` 模式，任意复杂网格自动回退 `FACETED_BREP` |
  | `.3mf` | 纯 Rust 3MF Core Spec 1.2.3 OPC 归档（内置 Store ZIP + IEEE 802.3 CRC-32） |
  | `.glb` | 多材质 glTF 2.0 二进制模型（默认严格零 UV，可选 `box` / `cylindrical` 展开） |
  | `.stl` | 二进制 STL（面向 3D 打印切片与常规 CAD） |
  | `.svg` | 1200×900 四象限二维工程图（主视图 XZ / 俯视图 XY / 右视图 YZ / 等轴测视图，含轮廓线、中心线、工程尺寸标注箭头与 ISO 标题栏） |
  | `.urdf` | ROS / Gazebo 机器人与机械机构运动学描述 XML（含惯性参数与关节限位） |
  | `.mcb` | 自研 `MCB1` 超紧凑零贴图二进制网格格式（16-bit 量化顶点 + 八面体法线 + 20 字节 GPU 实例记录） |
  | `.png` | 零 GPU、零外部图像压缩库的纯 Rust CPU 4 视图（前/右/顶/等轴测）与任意剖切面渲染图 |
  | `.json` | 人类可读的声明式 `AssetDocument` 特征树文档 |

### 3. 逆向代码化（Photo / CAD / Sketch → 可编辑代码）
- **普通照片代码化（`image2code`）**：读取 `.png` / `.jpg` / `.bmp`，自适应前景分割与影棚光照估测，支持 `revolve`（回转体）、`extrude`（轮廓拉伸）与 `loft`（多截面超椭圆放样）逆向生成可编辑 JSON 与 `.html`。
- **3D 数模与 2D 图纸代码化（`cad2code`）**：零 OpenCascade 依赖的纯文本 `.step`/`.stp` 启发式特征提取，并支持 `.stl`、`.obj` 以及 `.dxf` / `.svg` 2D 矢量草图自动转毫米级特征代码。

### 4. 多级运动学装配、工程审查与安全事务
- **装配 DAG 与 BVH 加速**：分离零件定义（共享 `Arc<CompiledNode>`）与装配实例节点，支持 Revolute（旋转）/ Prismatic（平动）关节、5 种 Mate Connector 配合（`point` / `coaxial` / `coplanar` / `flush` / `concentric_seat`）、零锚点相对定位（`on` / `align`）、运动耦合（齿轮比、齿条齿轮 `rack_pinion`、丝杠 `screw`）以及零几何重算的实时位姿与爆炸图更新。
- **全维度工程审查（`inspect`）**：水密性/非流形/退化面检测、DFM 最小壁厚与悬垂角评估、正交任意截面 2D 切片分析（内外环面积/周长/2D 最小壁厚）、全关节行程扫掠自碰撞与间隙断言审计（含单轴、多关节角点及极值位姿）、MTV 最小平移分离修复向量、完整 BOM 以及基于真实工程密度（含 `pu_foam` 与 `density("part", g_cm3)` 自定义覆盖）的体积、质量与质心计算。
- **AI Agent 友好的安全事务系统**：默认开启 `strict_topology: true`（空布尔或非水密拓扑在提交前自动失败回滚，返回 `offending_tool_id` 与候选修复诊断）、`CompileCache` 子图复用缓存、20 级自动 Undo 栈与命名 Checkpoint 回滚。

---

## 系统架构

```mermaid
flowchart TD
    subgraph Frontend["输入前端"]
        MS["MechScript v2<br/>增量脚本 / 宏 / 循环 / 管道"]
        JSON["声明式 AssetDocument JSON<br/>27 种几何特征算子"]
        REV["逆向代码化<br/>Photo / STEP / STL / OBJ / DXF / SVG"]
        JIGS["内置参数化 Jigs<br/>7 种标准机械与植物模板"]
    end

    subgraph Kernel["mechcore-kernel (纯 Rust f64 核心)"]
        CACHE["CompileCache 子图缓存 + COW 事务回滚"]
        ROUTER["Kernel Router 显式引擎路由"]
        ANA["解析参数化引擎<br/>Cylinder / Loft / Revolve / Gear / Coil / Sweeps"]
        BOOL["多级精确布尔管线 (f64)<br/>AABB -> Profile CDT -> Curved Drill -> Manifold -> BVH/GWN"]
        SDF["自适应八叉树 SDF<br/>QEF 双重轮廓 / Smooth Blend / Gyroid 晶格"]
        MESHOPS["网格算子与拓扑谱系<br/>Bevel / Shell / Subdiv / QEM Simplify / GWN Repair"]
        DAG["Assembly DAG + BVH<br/>FK 关节 / Mate / 耦合 / 爆炸图 / 零重算位姿"]
        AUDIT["Inspect & 工程审查<br/>水密性 / DFM / 2D 截面切片 / 扫掠碰撞 / BOM / 质量质心"]
        REC["Surface Recovery 解析曲面恢复<br/>Plane / Cylinder / Cone / Sphere / Torus"]
    end

    subgraph Outputs["多端分发与多格式导出"]
        EXP["10 种导出格式<br/>HTML / STEP AP214 / 3MF / GLB / STL / SVG / URDF / MCB1 / PNG / JSON"]
        CLI["mechcore-cli<br/>16 个 CLI 子命令 + 6 工具 stdio MCP Server"]
        WASM["mechcore-wasm & packages/mechcore-3d<br/>Node.js / Browser / Stateless Edge Worker"]
    end

    MS --> CACHE
    JSON --> CACHE
    REV --> CACHE
    JIGS --> CACHE
    CACHE --> ROUTER
    ROUTER --> ANA
    ROUTER --> BOOL
    ROUTER --> SDF
    ANA --> MESHOPS
    BOOL --> MESHOPS
    SDF --> MESHOPS
    MESHOPS --> DAG
    DAG --> AUDIT
    DAG --> REC
    REC --> EXP
    AUDIT --> EXP
    Kernel --> CLI
    Kernel --> WASM
```

---

## 快速开始

### 环境要求
- **Rust 工具链**：稳定版 Rust（Edition 2021，建议 `1.80+`）及对应平台链接器（Windows 推荐使用 MSVC `x86_64-pc-windows-msvc` 或 MinGW 工具链）。
- **WebAssembly / Node.js 包（可选）**：Node.js `>= 18.0.0` 与 `wasm-pack`（`cargo install wasm-pack`）。
- **STEP B-Rep 外部校验（可选）**：Python 3 + `cadquery-ocp`（仅运行 `scripts/verify_step_ocp.py` 时需要，主引擎本身**零 C/C++ 依赖**）。

### Windows x64 构建

在仓库根目录运行以下 PowerShell 命令（首次编译将下载 `Cargo.lock` 锁定的纯 Rust 依赖）：

```powershell
# 建议将构建中间目录指向纯英文路径（MinGW 环境下尤为重要）
$env:CARGO_TARGET_DIR = Join-Path $env:TEMP "mechcore-157-target"
cargo build --release --locked -p mechcore-cli
Copy-Item "$env:CARGO_TARGET_DIR\release\mechcore.exe" .\mechcore.exe

# 生成指向当前目录绝对路径的 mcp_config.local.json
.\MCP-Config.cmd
```

> **提示**：若系统的 `%TEMP%` 路径包含中文字符且使用 MinGW 工具链，请将 `$env:CARGO_TARGET_DIR` 指定为任意可写的纯英文绝对路径（例如 `C:\Temp\mechcore-target`）。程序移动目录后，请重新运行 `.\MCP-Config.cmd` 更新路径。

### Linux / macOS 构建

```bash
cargo build --release --locked -p mechcore-cli
./target/release/mechcore --version
```

### WebAssembly 与 Node.js 包构建

使用内置脚本一键同时编译 Node.js 目标（`packages/mechcore-3d/pkg`）与无状态浏览器/Edge Worker 目标（`packages/mechcore-3d/pkg-edge`）：

```powershell
# Windows PowerShell
.\scripts\build_npm_wasm.ps1
```

```bash
# Linux / macOS
bash ./scripts/build_npm_wasm.sh
```

### 一分钟体验

```powershell
# 1. 编译内置 DN50 法兰盘示例 -> 生成离线交互 HTML + 4 视图 PNG
.\mechcore.exe compile .\examples\flange_dn50.json -o flange.html --png flange_4view.png

# 2. 编译 SDF 铸造支架示例（隐式场平滑圆角）
.\mechcore.exe compile .\examples\sdf_cast_bracket.json -o bracket.html

# 3. 实例化内置参数化电机模板并导出 STEP / SVG 工程图
.\mechcore.exe jig electric_motor -o motor.html
.\mechcore.exe export-step .\examples\flange_dn50.json -o flange.step
.\mechcore.exe draw .\examples\flange_dn50.json -o flange_drawing.svg

# 4. 运行 DFM / 物理质量 / 碰撞 / BOM 工程审查
.\mechcore.exe inspect .\examples\washing_machine_assembled.json
```

---

## MCP Server 接入指南

MechCore-RS 内置符合 **MCP `2024-11-05`（JSON-RPC 2.0 over stdio）** 规范的本地服务器，可直接接入 Antigravity、Claude Desktop、Cursor、Windsurf 或任何支持 stdio MCP 的 AI Agent 客户端。

### 客户端配置

在 Windows 上运行 `.\MCP-Config.cmd` 会自动在当前目录生成 `mcp_config.local.json`，也可手动在您的客户端 MCP 配置文件中添加以下内容（请将路径替换为实际可执行文件与工作区目录）：

```json
{
  "mcpServers": {
    "mechcore-rs": {
      "command": "/path/to/mechcore",
      "args": ["mcp"],
      "env": {
        "MECHCORE_WORKSPACE_DIR": "/path/to/your/workspace"
      }
    }
  }
}
```

- `MECHCORE_WORKSPACE_DIR`：定义 MCP 文件读写沙箱根目录（默认回退为进程当前工作目录）。所有相对输出路径均解析于该目录内，越界或路径穿越（`..` / 外部符号链接）将被严格拒绝。

### 6 个原生 MCP 工具一览

| 工具名 | 核心能力 | 关键参数 |
| :--- | :--- | :--- |
| **`eval`** | 有状态增量 MechScript v2 编译器；出错自动回滚并附带诊断信息，每次成功自动压入 20 级 Undo 栈；支持单次调用 `out[]` 一步导出多格式 | `code`（必填）, `reset`, `out[]`, `step_mode` (`auto\|instanced\|flattened`), `uv_mode` (`none\|box\|cylindrical`), `verify_mode` (`fast\|full`), `strict_topology`（默认 `true`）, `strict_collision`, `render_png`, `size_px`, `compact` |
| **`eval_batch`** | 事务性批量执行多步 MechScript v2：支持 `CompileCache` 跨步复用、中间步骤快速校验、导出/严格碰撞自动升级全量校验、COW 原子回滚与 Top-5 候选错误诊断 | `steps[]`（必填：`{name?, code, reset?}`）, `reset`, `commit_before_failure`（默认 `false` 原子回滚）, `verify_mode`, `out[]`, `step_mode`, `uv_mode`, `strict_topology`, `strict_collision`, `render_png`, `compact` |
| **`pose`** | 零几何重算实时调整装配体关节角度/位移、爆炸系数、剖切平面，并导出任意支持格式或截屏 | `joint_values` (`{node_id: val}`), `explode_factor` (`0.0..1.0`), `clip_plane` (`{axis, pos, keep_negative}`), `out[]`, `feature_tree_path`, `feature_tree`, `step_mode`, `uv_mode`, `verify_mode`, `strict_topology`, `strict_collision`, `render_png` |
| **`inspect`** | 对当前会话或指定 JSON 执行全量工程审查：拓扑水密性、DFM 壁厚/悬垂角、2D 正交截面切片、扫掠运动自碰撞、精确间隙矩阵、BOM、体积/质量/质心 | `feature_tree_path`, `feature_tree`, `section_plane` (`{axis, pos, part_id?}`), `include_all_clearances`, `compact` |
| **`import_cad`** | 逆向工程：将本地 `.step`/`.stp`/`.stl`/`.obj`/`.dxf`/`.svg`（或原始文本）及普通照片 `.png`/`.jpg`/`.bmp` 转换为可编辑 MechCore JSON 与交互式 `.html` | `cad_path`, `step_text`, `dxf_text`, `svg_text`, `image_path`, `mode` (`revolve\|extrude\|loft`), `height_mm`, `depth_mm`, `extrude_height_mm`, `asset_id`, `material`, `output_html`, `output_json`, `render_png` |
| **`tx`** | 会话事务管理：保存命名检查点、回滚至指定检查点、多级撤销（最多 20 级）、列出状态或清空会话 | `action` (`checkpoint\|rollback\|undo\|list\|reset`), `name` |

> **说明**：原生 Rust 二进制同时向下兼容早期 v1.x 工具名调度；Node.js WASM 版 `mechcore-mcp`（见 `packages/mechcore-3d/bin/mechcore-mcp.mjs`）提供 `eval`、`pose`、`inspect`、`import_cad`、`tx` 5 个核心工具。

---

## CLI 命令行参考

原生二进制 `mechcore`（Windows 为 `mechcore.exe`）提供完整的命令行子命令：

| 子命令 | 用法与说明 |
| :--- | :--- |
| `eval` | `mechcore eval <script.ms> [-o out.html\|out.mcb] [--urdf out.urdf] [--json out.json] [--png out.png] [--light preset]` — 执行 MechScript v2 脚本 |
| `compile` | `mechcore compile <input.json> [-o out.html\|out.mcb] [--mcb out.mcb] [--png out.png] [--size 384] [--light preset]` — 编译声明式 JSON |
| `image2code` | `mechcore image2code <img.png\|jpg\|bmp> [--mode revolve\|extrude\|loft] [--height 200] [--depth 40] [--material name] [-o out.html] [--json out.json] [--png out.png]` |
| `cad2code` | `mechcore cad2code <model.step\|stp\|stl\|obj\|dxf\|svg> [--material name] [-o out.html] [--json out.json] [--png out.png]` |
| `inspect` | `mechcore inspect <input.json>` — 输出拓扑、DFM、碰撞、BOM 与物理质量 JSON 报告 |
| `render` | `mechcore render <input.json> -o <preview.png> [--size 384]` — CPU 零 GPU 4 视图渲染 |
| `export-stl` | `mechcore export-stl <input.json> -o <output.stl>` — 导出 Binary STL |
| `export-glb` | `mechcore export-glb <input.json> -o <output.glb>` — 导出零 UV glTF 2.0 `.glb` |
| `export-3mf` | `mechcore export-3mf <input.json> -o <output.3mf>` — 导出 3MF 1.2.3 归档 |
| `export-step` | `mechcore export-step <input.json> -o <output.step>` — 导出 ISO 10303-21 STEP AP214 |
| `export-urdf` | `mechcore export-urdf <input.json> -o <output.urdf>` — 导出 ROS/Gazebo URDF XML |
| `draw` | `mechcore draw <input.json> -o <output.svg>` — 导出四象限二维尺寸工程图 SVG |
| `assembly` | `mechcore assembly <input.json> [--explode F] [--joints '{...}'] [-o out.html] [--mcb out.mcb] [--png out.png]` — 位姿解算与爆炸图编译 |
| `jig` | `mechcore jig list` 或 `mechcore jig <name> [--params '{...}'] [-o out.html] [--png out.png]` — 实例化内置模板 |
| `bench` | `mechcore bench <input.json> [--iters N]` — 几何编译性能基准测试 |
| `mcp` | `mechcore mcp` — 启动 JSON-RPC 2.0 stdio MCP Server |

---

## MechScript v2 快速上手

- **坐标系与单位**：右手 **Z-up** 坐标系，单位为毫米（`mm`），`at=[x, y, z]` 表示零件几何中心（默认 `[0, 0, 0]`）。
- **增量更新**：重复声明相同 `id` 会原地更新该特征或装配节点。
- **管道语法 `|`**：自动将上游输出的 `id` 绑定到下游算子，支持 `sub` / `subtract` / `union` / `intersect` / `bool` / `bevel` / `shell` / `simplify` / `decimate` / `subdiv` / `mirror` / `array` / `polar`。

### 示例 1：带圆角与螺栓孔阵列的管道法兰

```text
asset("dn50_flange", mat="brushed_steel")
let outer_r = 82.5
let thickness = 18

cyl("bore", r=25, h=30)
cyl("body", r=outer_r, h=thickness) | sub("bore") | bevel(w=1.5, sel="top_rim", segs=2)
holes("body", n=6, bcr=62.5, r=9, h=24)
```

### 示例 2：带宏、循环、配合与运动包络断言的齿轮副装配

```text
asset("gear_pair_demo", mat="anodized_aluminum")

def make_gear(name, z, mat_name):
  cyl(name + "_bore", r=8, h=30)
  gear(name, m=3, z=z, h=16, mat=mat_name) | sub(name + "_bore")

make_gear("g1", 16, "brushed_steel")
make_gear("g2", 32, "brass")
density("g2", 8.50)

box("base", size=[140, 80, 12], r=2, at=[0, 0, -14], mat="cast_iron")

node("n_base", part="base")
node("n_g1", parent="n_base", part="g1", at=[-24, 0, 0], joint="Z", deg=0, lim=[-180, 180], exp=[-20, 0, 20])
node("n_g2", parent="n_base", part="g2", at=[48, 0, 0], joint="Z", deg=0, lim=[-90, 90], exp=[20, 0, 20])
couple("n_g2", driver="n_g1", ratio=-0.5)

assert_no_collision(margin=0.05)
```

> 完整的语法、全部 27 种特征算子、语义选择器与 JSON Schema 请查阅 [MechScript v2 与声明式 JSON 完整参考手册](docs/MECHSCRIPT_REFERENCE.md)。

---

## 内置工程资源

### 19 种零贴图工业 PBR 材质与默认密度

支持在任意零件上指定 `mat="..."`，并可通过 MechScript `density("part_id", g_cm3)` 或 JSON `part_densities` 对单个零件覆盖自定义物理密度（单位 `g/cm³`）：

| ID | 材质预设名 | 常用别名 | 默认 RGB | 默认密度 (`g/cm³`) |
| :---: | :--- | :--- | :---: | :---: |
| `0` | `brushed_steel` | `stainless_steel`, `steel` | `[186, 192, 198]` | `7.85` |
| `1` | `car_paint_clearcoat` | `car_paint`, `clearcoat` | `[32, 92, 178]` | `2.70` |
| `2` | `tinted_glass` | `glass`, `cockpit_glass` | `[24, 34, 46]` | `2.50` |
| `3` | `matte_rubber` | `rubber`, `tire` | `[36, 38, 42]` | `1.20` |
| `4` | `anodized_aluminum` | `aluminum`, `aircraft_skin` | `[214, 220, 226]` | `2.70` |
| `5` | `chrome` | `polished_chrome` | `[232, 236, 240]` | `7.85` |
| `6` | `dark_carbon` | `carbon`, `cfrp` | `[50, 54, 60]` | `1.55` |
| `7` | `emissive_led` | `led`, `headlight`, `taillight` | `[255, 242, 210]` | `1.20` |
| `8` | `copper` | `pure_copper`, `busbar` | `[206, 118, 76]` | `8.96` |
| `9` | `brass` | `bronze` | `[212, 178, 88]` | `8.50` |
| `10` | `titanium` | `ti_alloy`, `titanium_ti6al4v` | `[164, 162, 156]` | `4.51` |
| `11` | `abs_plastic` | `plastic`, `polymer`, `nylon` | `[216, 220, 224]` | `1.05` |
| `12` | `cast_iron` | `dark_steel`, `iron` | `[74, 78, 84]` | `7.20` |
| `13` | `ceramic` | `ceramic_pot`, `porcelain`, `terracotta`, `insulator` | `[242, 240, 234]` | `3.95` |
| `14` | `pcb_green` | `pcb`, `fr4` | `[32, 118, 64]` | `1.85` |
| `15` | `safety_yellow` | `machinery_yellow`, `industrial_yellow` | `[242, 190, 24]` | `7.85` |
| `16` | `wood_bark` | `wood`, `bonsai_organic`, `oak`, `walnut`, `pine`, `timber`, `hardwood` | `[110, 82, 58]` | `0.72` |
| `17` | `foliage_leaf` | `leaf`, `foliage` | `[64, 138, 56]` | `0.65` |
| `18` | `pu_foam` | `foam`, `polyurethane_foam`, `insulation_foam` | `[244, 238, 214]` | `0.04` |

### 7 种参数化夹具模板（Jigs）

可通过 `mechcore jig <name>`、MechScript `jig("name", params='{...}')` 或 WASM `instantiateJig()` 调用：

| 模板名称 | 说明 | 主要可调参数 |
| :--- | :--- | :--- |
| `pipe_flange` | DIN/EN 圆形管道法兰（极坐标螺栓孔、中心通孔、凸面密封环） | `outer_radius`, `bore_radius`, `thickness`, `bolt_count`, `bolt_circle_radius`, `bolt_hole_radius`, `with_raised_face` |
| `mounting_bracket` | L 型机加工安装支架（相对贴附无干涉立筋与凸台） | `width`, `depth`, `base_thickness`, `wall_height`, `wall_thickness`, `boss_radius`, `boss_height` |
| `electric_motor` | 工业交流/伺服电机（极坐标径向散热翅片、端盖、输出轴、接线盒） | `body_radius`, `body_length`, `fin_count`, `shaft_radius`, `shaft_length` |
| `industrial_enclosure` | 薄壁空心电控/储能机柜（倒角顶盖、深色玻璃观察窗、散热片、状态 LED） | `width`, `depth`, `height`, `wall_thickness` |
| `spur_gear` | 标准渐开线直齿轮（含 CSG 布尔中心轴孔） | `module`, `teeth`, `thickness`, `bore_radius` |
| `robot_arm_link` | 工业 6 轴机械臂连杆（双关节座 + 超椭圆放样结构臂） | `length`, `joint_radius`, `joint_width` |
| `bonsai_tree` | 多级 Catmull-Rom 样条树干与枝条 + GPU 实例化锯齿叶片树冠 | `scale`, `leaf_count`, `seed`, `leaf_color`, `bark_color` |

### 5 种交互式影棚光照预设

可通过 CLI `--light <preset>` 或 HTML 查看器界面实时切换：
- `industrial_studio`（工业影棚，默认）
- `automotive_showroom`（汽车展厅）
- `outdoor_sun`（户外日光）
- `interior_warm`（室内暖光）
- `dramatic_rim`（轮廓硬光）

---

## WebAssembly / Node.js / Edge SDK（`mechcore-3d`）

`packages/mechcore-3d` 基于 `crates/mechcore-wasm` 提供零本地编译的 JavaScript / TypeScript SDK（Node.js `>= 18`），并同时提供无 `node:*` 依赖的浏览器与 Edge Worker 入口（`mechcore-3d/edge`）。

### Node.js 示例

```js
import {
  evalMechScript,
  compileToHtml,
  exportToStep,
  compileToGlbWithUv,
  inspectScene,
  sliceSection,
  auditSweptMotion,
} from "mechcore-3d";

const docJson = evalMechScript(`
  asset("flange", mat="brushed_steel")
  cyl("bore", r=15, h=20)
  cyl("body", r=45, h=12) | sub("bore") | bevel(w=1.5, sel="top_rim")
  holes("body", n=6, bcr=32, r=4, h=16)
`);

const report = inspectScene(docJson);
const section = sliceSection(docJson, "Z", 0.0, "");
const stepText = exportToStep(docJson);
const glbWithUv = compileToGlbWithUv(docJson, "box");
const html = compileToHtml(docJson, "industrial_studio");
```

### Browser / Cloudflare Worker 无状态 Edge 示例

```js
import { initEdge, evalMechScript, compileBuffers } from "mechcore-3d/edge";
import wasmModule from "mechcore-3d/mechcore.wasm";

await initEdge(wasmModule);
const docJson = evalMechScript('cyl("pin", r=10, h=40, mat="titanium")');
const buffers = compileBuffers(docJson);
// 可直接绑定至 Three.js BufferGeometry / WebGPU VertexBuffer（positions, normals, colors, curvatures, material_ids, indices）
buffers.free();
```

详细 API 与类型定义请参阅 [packages/mechcore-3d/README.md](packages/mechcore-3d/README.md) 与 [index.d.ts](packages/mechcore-3d/src/index.d.ts)。

---

## 仓库结构与核心模块

```text
mechcore-rs/
├── Cargo.toml                       # Rust Workspace（v1.5.7, Edition 2021）
├── Cargo.lock                       # 锁定的纯 Rust 依赖树
├── crates/
│   ├── mechcore-kernel/             # 核心双精度几何内核与工程导出库
│   │   ├── src/
│   │   │   ├── lib.rs               # 主编译流水线、事务回滚与统一对外 API
│   │   │   ├── schema.rs            # AssetDocument 与 27 种 FeatureOp 声明式模型
│   │   │   ├── script.rs            # MechScript v2 增量脚本解析器与宏/循环执行器
│   │   │   ├── router.rs            # Kernel Router 显式几何引擎路由器
│   │   │   ├── geo_kernel.rs        # f64 双精度 GeoMesh 与自适应容差
│   │   │   ├── predicates.rs        # Shewchuk 自适应精度几何谓词 (orient2d/orient3d)
│   │   │   ├── implicit_predicates.rs # Attene 隐式间接谓词 (LPI/TPI)
│   │   │   ├── boolean.rs           # 多级布尔统一调度（CDT/Manifold/有理安排/BVH-GWN）
│   │   │   ├── aabb_boolean.rs      # f64 轴对齐正交盒解析布尔快路径
│   │   │   ├── profile_cdt.rs       # spade 2D 分层 CDT 通孔/盲孔/沉头锥孔钻削
│   │   │   ├── curved_drill.rs      # 曲面局部多边形钻孔
│   │   │   ├── solid_boolean.rs     # 双精度 MeshGL64 Manifold 闭体布尔与批量缓存
│   │   │   ├── octree_sdf.rs        # 自适应八叉树窄带 SDF + QEF 双重轮廓
│   │   │   ├── sdf.rs / marching_tets.rs # 隐式场原语与 Marching Tetrahedra
│   │   │   ├── winding.rs / winding_tree.rs # 广义绕数水密修复与加速树
│   │   │   ├── primitives.rs / industrial.rs / mechanical_ext.rs / botanical.rs # 全品类建模算子
│   │   │   ├── mesh_ops.rs / qem_simplify.rs # 语义倒角/抽壳与保拓扑 QEM 简化
│   │   │   ├── topo_lineage.rs / surface_recovery.rs # 持久化拓扑谱系与解析曲面拟合
│   │   │   ├── compile_cache.rs     # COW 子图编译缓存与候选诊断
│   │   │   ├── assembly.rs / assembly_dag.rs / assembly_bvh.rs # 多级 FK 装配、DAG 与 BVH
│   │   │   ├── inspect.rs / section.rs # 拓扑/DFM/碰撞/BOM/质量与 2D 截面切片
│   │   │   ├── cad_export.rs / cad_export/torus_cut.rs # STEP AP214（解析曲面+实例化）与 3MF
│   │   │   ├── drawing.rs / html_exporter.rs / preview.rs # SVG 工程图、离线 HTML 与 CPU 4 视图 PNG
│   │   │   ├── io_formats.rs / stl.rs / serializer.rs / uv.rs # GLB/STL/OBJ/MCB1 与可选 UV
│   │   │   ├── image_to_code.rs / cad_to_code.rs / sketch_to_code.rs # 照片/数模/图纸逆向代码化
│   │   │   └── jigs.rs              # 7 种内置参数化夹具模板
│   │   └── tests/                   # 缓存语义、DAG/BVH、运动包络与压测集成套件
│   ├── mechcore-cli/                # 原生命令行入口与 stdio MCP Server
│   └── mechcore-wasm/               # wasm-bindgen WebAssembly 绑定层
├── packages/mechcore-3d/            # Node.js / Edge WASM SDK 与 CLI/MCP 包装器
├── examples/                        # 官方声明式 JSON 示例（法兰、齿轮、机柜、飞机、洗衣机、盆景等）
├── scripts/                         # WASM 构建脚本、STEP OpenCASCADE 外部校验与 MCP 测试脚本
├── docs/                            # 架构白皮书与 MechScript v2 完整参考手册
├── third-party/                     # 全部 67 个上游 Rust Crate 许可证归档
├── MCP-Config.cmd                   # Windows 一键生成本地 MCP 配置文件脚本
├── SKILL.md                         # AI Agent 直接执行技能说明
├── plugin.json / plugin.yaml        # 插件元数据清单
├── LICENSE-MIT / LICENSE-APACHE     # 双重开源协议
└── README.md
```

---

## 测试与工程验证

### 1. 运行全量 Rust 单元测试与集成测试

```powershell
# 运行所有 crate 与 kernel 压力/缓存/DAG/运动学集成测试
cargo test --release --locked
```

测试覆盖范围包括：
- `crates/mechcore-kernel/tests/assembly_motion_tests.rs` — 多级 FK、Mate Connector、耦合传动与扫掠碰撞断言测试
- `crates/mechcore-kernel/tests/phase1_cache_semantics_tests.rs` — `CompileCache` 子图缓存一致性与语义选择器回退诊断
- `crates/mechcore-kernel/tests/phase2_dag_bvh_export_tests.rs` — `AssemblyDag`、`AssemblyBvh` 增量刷新与实例化 STEP 导出
- `crates/mechcore-kernel/tests/phase3_hardening_and_verify_tests.rs` — `strict_topology` 事务回滚、DFM、截面切片与硬化测试
- `crates/mechcore-kernel/tests/e2e_stress_suite.rs` — 复杂多部件布尔与装配端到端压测
- `crates/mechcore-cli/src/mcp_server.rs` 内置测试 — JSON-RPC 2.0 协议、`eval` / `eval_batch` / `pose` / `inspect` / `tx` 端到端测试

### 2. 独立 OpenCASCADE（OCP）STEP AP214 几何有效性校验

导出的 `.step` 文件可使用独立第三方内核（OpenCASCADE）进行回读与 `BRepCheck_Analyzer` 严格拓扑校验：

```bash
python scripts/verify_step_ocp.py output/flange.step output/assembly.step
```

---

## 安全模型与开源协议

### 安全设计
- **路径沙箱隔离**：MCP 服务与 `load()` / `ImportMesh` 文件操作严格限定在 `MECHCORE_WORKSPACE_DIR`（默认当前工作目录）内部，在词法层与 `canonicalize()` 真实路径层双重阻断 `..` 目录穿越及外部符号链接逃逸。
- **输入与资源边界**：stdio JSON-RPC 单行限制最大 `16 MiB`；MechScript v2 内置表达式深度（64）、单循环次数（10,000）、总语句数（50,000）与宏嵌套深度（16）上限；网格细分段数、阵列数量与环面规模均设安全上限。
- **零外部 C/C++ 依赖**：全仓库纯 Rust 实现，无 OpenCASCADE / CGAL 等原生动态库依赖。

### 开源协议
本项目采用 **MIT OR Apache-2.0** 双重协议授权：
- [LICENSE-MIT](LICENSE-MIT)
- [LICENSE-APACHE](LICENSE-APACHE)
- 第三方上游 Rust Crate 的完整许可声明归档于 [`third-party/`](third-party/) 目录。

---

## 进阶文档

- [MechScript v2 与声明式 JSON 完整参考手册](docs/MECHSCRIPT_REFERENCE.md)
- [内核工程架构、核心算法与 MCB1 二进制规范](docs/ARCHITECTURE.md)
- [Node.js / Browser / Edge WASM SDK 文档](packages/mechcore-3d/README.md)
- [AI Agent 零探索直出指令集（SKILL.md）](SKILL.md)
