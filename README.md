# MechCore-RS v1.1.0

纯 Rust、零贴图（严格禁止 `TEXCOORD_0`）、零 C/C++ 外部依赖（100% MIT/Apache-2.0 Crate）全品类工业 3D 几何编译引擎与 AI Agent MCP 插件。

## v1.1.0 核心特性
- **默认输出独立可交互浏览器 `.html` 文件（`.png` 预览图可选）**：内置 Base64 编码的 `MCB1` 超紧凑二进制流 + 纯 JS 解码器、16 种零贴图工业 PBR 材质、5 种影棚灯光预设、实时 Y 轴剖切滑块、线框切换、质量/体积/重心/BOM HUD 面板。双击 `.html` 即可在浏览器中 360° 交互查看，内置零 CDN 纯离线 WebGL2 回退渲染器与实时爆炸图滑块，断网也能双击即开。
- **普通图片代码化 (`image2code` / MCP `image_to_code`)**：纯 Rust `image` Crate 直接读取 `.png`/`.jpg`/`.bmp`，边界中值自适应前景分割 + 影棚光照自动估测，支持 `revolve`（回转体）、`extrude`（轮廓拉伸）、`loft`（多截面超椭圆放样）三种模式，直接生成可编辑 MechCore-RS 声明式 JSON 代码 + 默认 `.html`（可选 `--png`）。
- **3D 数模代码化 (`cad2code` / MCP `cad_to_code`)**：零 OpenCascade C++ 依赖的纯文本 ISO 10303-21 `.step`/`.stp` 解析器（提取 `CARTESIAN_POINT`/`CYLINDRICAL_SURFACE`/`CIRCLE` 逆向生成 `Cylinder`/`PolarHolePattern`/`Box` 声明式代码），同时支持 `.stl`/`.obj`/`.dxf`/`.svg` 二维图纸与三维数模 代码化并默认输出交互 `.html`。
- **完整几何内核**：23 个工业与植物算子（新增 `WindingRepair` 广义绕数容错修复 + 显式 Kernel Router + SDF 两级窄带加速）（含 `SdfField` 隐式场 + QEF 双重轮廓光滑圆角/Gyroid 晶格）、16 种工业材质与真实工程密度、Manifold 方向符号微扰 + `Arc<Mesh>` 事务回滚（`strict_topology`）的稳健 3D 布尔引擎、多级 FK 运动学装配（爆炸图 + BOM + URDF）、物理质量/重心与 MTV 碰撞自愈、Binary STL 与零 UV glTF 2.0 `.glb` 导出、10 个标准 MCP 工具。

## Windows 快速编译与使用（PowerShell）

```powershell
# 1. 编译原生 Release 版本 (< 2 MB)
cargo build --release -p mechcore-cli

# 2. 运行全部 18 项内核与 v1.0 集成测试
cargo test --release -- --nocapture

# 3. 编译 JSON -> 默认输出独立可交互 HTML（PNG 可选加 --png）
.\target\release\mechcore.exe compile .\examples\sdf_cast_bracket.json
.\target\release\mechcore.exe compile .\examples\flange_dn50.json -o flange.html --png flange_4view.png

# 4. 普通图片 -> 可编辑 JSON 代码 + 默认可交互 HTML（PNG 可选）
.\target\release\mechcore.exe image2code .\photo.png --mode revolve --height 200 -o bottle.html --json bottle.json

# 5. 数模 STEP / STL / OBJ -> 可编辑 JSON 代码 + 默认可交互 HTML（PNG 可选）
.\target\release\mechcore.exe cad2code .\part.step -o part.html --json part.json

# 6. 验证全部 10 个 MCP 工具
python .\scripts\test_mcp.py
```

## 10 个 MCP 工具一览
`compile_feature_tree` · `validate_schema` · `inspect_scene` · `instantiate_jig` · `render_preview` · `export_stl` · `evaluate_assembly` · `export_glb` · `image_to_code` · `cad_to_code`
