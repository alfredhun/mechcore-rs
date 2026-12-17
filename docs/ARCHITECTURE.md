# MechCore-RS v1.5.7 工程架构与核心算法白皮书

本文档深入介绍 `mechcore-kernel` 的内部数据流、双精度几何内核、多策略布尔管线、解析曲面恢复、装配 DAG/BVH、工程审查引擎以及 `MCB1` 超紧凑零贴图二进制规范。

---

## 1. 设计原则

1. **纯 Rust 零 C/C++ 外部依赖**：全部算法基于标准 Rust Crate（MIT / Apache-2.0），天然具备跨平台一致性，原生 CPU 与 `wasm32-unknown-unknown` 共享同一几何内核。
2. **内核 `f64` 双精度、边界 `f32` 收窄**：所有精确布尔求交、谓词判定、分层 CDT 钻削、解析曲面拟合与简化均在 `f64`（`GeoMesh`）上执行，并基于模型包围盒对角线动态计算尺度自适应容差，消除大尺寸装配体（如米级储能机柜）上的浮点精度崩塌。
3. **严格零贴图核心（Zero-Texture Mandate）**：核心 `Mesh` 与 `.mcb` 二进制格式严禁写入 `TEXCOORD_0`，采用逐顶点 `material_id`（1 字节）+ 离散曲率（`curvature`）实现程序化 PBR 外观；仅在调用 `export_glb_with_uv` / `uv_mode` 时按需为外部 DCC 渲染器生成 Box 或 Cylindrical 展开 UV。
4. **Fail-Closed 事务安全**：在默认 `strict_topology: true` 模式下，任何产生空结果、开放边、非流形边或退化三角形的布尔操作都会在提交状态前被原子回滚，并携带精确的 `offending_tool_id` 与修复建议。

---

## 2. Kernel Router 与多级布尔管线

`router.rs` 会扫描统一中间表示 `AssetDocument`，并将每个算子路由至四类专用内核：
- **`AnalyticalParametric`**：圆柱、极坐标孔系、渐开线齿轮、NACA 翼型/超椭圆放样、空心箱体等参数化解析生成。
- **`ImplicitSdf`**：`octree_sdf.rs` 自适应八叉树窄带剪枝 + QEF 锐特征双重轮廓（Dual Contouring），对有歧义体素叶节点自动回退至一致性四面体划分，用于平滑圆角融合（`SmoothUnion`/`SmoothSubtract`）与 TPMS Gyroid 晶格。
- **`RobustBoolean`**：由 `boolean.rs` 按输入几何特性分级路由：
  1. **AABB 正交快路径（`aabb_boolean.rs`）**：纯 `f64` 处理轴对齐盒子的并/差/交（含共面贴合与重合抵消），无 `MeshGL` 封送开销、零 T-junction，单盒结果自动折叠为 12 个三角形。
  2. **2D 分层 CDT 钻削（`profile_cdt.rs`）**：基于 `spade` 约束 Delaunay 三角化处理 Z 轴通孔、顶/底盲孔、多孔阵列及锥形/沉头孔，复用原始未切割侧壁三角形，保真保留刀具颜色与材质。
  3. **曲面局部钻孔（`curved_drill.rs`）**：面向分离式垂直多边形钻具的局部投影裁剪，遇歧义投影或局部台阶自动交接至 Manifold。
  4. **双精度闭体布尔（`solid_boolean.rs`）**：通过原生 `f64`（`MeshGL64`）桥接硬边、多属性分离网格至 `manifold-rust` 闭体布尔，支持 `CachedSolid` 持久化句柄与链式 `batch_boolean`。
  5. **自适应精确谓词与广义绕数回退（`predicates.rs` + `implicit_predicates.rs` + `winding_tree.rs`）**：对非闭体/复杂网格，采用栈分配零堆开销的 Shewchuk `orient2d`/`orient3d` 与 Attene 隐式交点间接谓词（`LPI`/`TPI`），配合精确边界扇形闭合的 `WindingTree` 进行稳定内外分类。
- **`WindingNumberRepair`**：结合局部拓扑清理（`meshrepair`）与双精度 Van Oosterom & Strackee (1983) 立体角广义绕数场（Jacobson et al. 2013）重建水密闭壳。

---

## 3. 拓扑谱系、曲面重建与 STEP AP214 导出

### 3.1 持久化拓扑谱系（`topo_lineage.rs`）
每个核心网格面片和特征边均可关联持久化标识（`FaceId`、`EdgeId`）、语义历史名称（`<part>.<role>` 与规范边名 `"faceA|faceB"`）、几何决胜签名（`GeoSignature`）、实体级拟合容差与布尔来源追踪（`BooleanOrigin`）。这使得跨编辑步骤的 `NamedEdge` 选择器（如 `"*.bore_cyl|*.top"`）与 QEM 简化（`qem_simplify.rs`）能够准确锁定特征边界与三面角点。

### 3.2 解析曲面与边界曲线恢复（`surface_recovery.rs`）
在导出 STEP 前，引擎对 `GeoMesh` 自动拟合解析曲面与 3D 边界曲线：
- **曲面类型**：`Plane`、`Cylinder`、`Cone`、`Sphere`、`Torus`（非线性二次曲面与环面采用 Huber 加权阻尼 Gauss-Newton / Levenberg-Marquardt 精修）
- **曲线类型**：`Line`、`Circle`（闭合整圆与圆弧段）
- 环面切割边界专门由 `cad_export/torus_cut.rs` 精确处理。

### 3.3 STEP AP214 导出策略（`cad_export.rs`）
- **解析 B-Rep 优先**：对箱体、圆柱（含 `PolarHolePattern` 内环孔）、圆锥、环面及成功拟合的解析面片直接输出标准 ISO 10303-21 AP214 `ADVANCED_FACE` 解析 B-Rep；对自由曲面或复杂拓扑回退为合法水密 `FACETED_BREP`。
- **实例化导出模式（`step_mode`）**：
  - `auto`（默认）：单零件使用扁平模式；大型或存在复用零件的装配体自动启用 AP214 装配实例化（`NEXT_ASSEMBLY_USAGE_OCCURRENCE`），显著缩小 STEP 文件体积并保留装配树结构。
  - `instanced` / `flattened`：支持显式强制指定。
- **内置 Roundtrip 与外部 OCP 验证**：提供内置 `verify_step_roundtrip` 与独立 OpenCASCADE 脚本 `scripts/verify_step_ocp.py`（调用 `BRepCheck_Analyzer` 校验实体有效性、体积与包围盒）。

---

## 4. 增量缓存、装配 DAG 与 BVH 加速

```mermaid
flowchart LR
    OP["FeatureOp / MechScript 增量变更"] --> KEY["FNV-1a 结构化键 (CompileCacheKey)"]
    KEY -->|命中| NODE["复用 Arc<CompiledNode>"]
    KEY -->|未命中| BUILD["编译几何并写入 CompileCache"]
    BUILD --> NODE
    NODE --> DAG["AssemblyDag<br/>PartDefinition (共享) + InstanceNode (变换)"]
    DAG -->|仅位姿/关节变更| POSE["零几何重算更新 world_transform"]
    POSE --> BVH["AssemblyBvh O(k log N) 增量 refit"]
    BVH --> QUERY["宽相重叠对检测 -> 精确窄相碰撞/间隙查询"]
```

- **`CompileCache`（`compile_cache.rs`）**：缓存完整 `CompiledNode`（包含 `Arc<Mesh>`、`Option<Arc<GeoMesh>>`、`TopoMap`、语义区域与 AABB），支持 COW（Copy-on-Write）快速快照与事务回滚；当选择器未命中时提供按相关度排序的 Top-5 候选诊断（`SelectorMiss`）。
- **`AssemblyDag`（`assembly_dag.rs`）**：将零件定义与装配实例彻底解耦，维护两类脏标记（几何脏 / 变换脏），调整关节角度或爆炸系数时实现**零几何重算**。
- **`AssemblyBvh`（`assembly_bvh.rs`）**：基于稳定 `InstanceId` 叶节点的装配级包围盒层次结构，支持 $O(k \log N)$ 增量 refit 与超阈值自动全量重建。

---

## 5. 工程审查、2D 截面与运动包络验证

- **物理属性（`inspect.rs`）**：通过散度定理在 `f64` 下对闭体网格精确计算有向体积与质心，结合 19 种内置材质密度与 `part_densities` 自定义覆盖输出逐零件与总装配的质量与质心。
- **DFM 可制造性审查**：计算总表面积、最小/中位壁厚、薄壁特征计数、悬垂面数量与最大悬垂角、自动孔径/孔深识别（`DetectedBore`）及告警清单。
- **2D 正交截面切片（`section.rs`）**：采用 Simulation of Simplicity（SoS）半空间扰动消除共面与顶点落面退化，拼接有向交线段为闭合 2D 轮廓环，输出外环/内孔数量、净面积、周长、开放线段数（水密判定）与 2D 最小壁厚。
- **扫掠运动包络审计（`audit_swept_motion`）**：自动在单轴采样点、多关节角点及 6-DOF 极值位姿下检验 `NoCollision`、`MinClearance` 与 `Connected` 断言，违例时返回精确的最小平移分离修复向量 `fix_delta_mm`（MTV）。

---

## 6. `MCB1` 超紧凑零贴图二进制规范（`serializer.rs`）

`.mcb` 用于在单文件 `.html`（Base64 嵌入）及 WASM/WebGL 管线间高速传输紧凑工业网格，采用小端序（Little-Endian）：

| 区段 | 大小 | 字段与编码说明 |
| :--- | :--- | :--- |
| **Header** | 固定 `48` 字节 | `magic = "MCB1"` (4B), `version = 1` (u16), `flags` (u16: bit0=`INDEX_U16`, bit1=`HAS_PROTOTYPES`, bit2=`HAS_MATERIAL_ID`, bit15=`HAS_UV` **恒为 0**), `vertex_count` (u32), `index_count` (u32), `instance_count` (u32), `prototype_count` (u32), `aabb_min` (`[f32; 3]`), `aabb_max` (`[f32; 3]`) |
| **Prototype Slices** | `prototype_count × 16` B | `vertex_offset`, `vertex_count`, `index_offset`, `index_count` (均为 `u32`) |
| **Positions** | `vertex_count × 6` B | `[i16; 3]` 相对 `aabb_min..aabb_max` 线性量化 |
| **Octahedral Normals** | `vertex_count × 2` B | `[i8; 2]` 八面体法线压缩 |
| **Curvatures** | `vertex_count × 1` B | `u8` 离散曲率（驱动边缘磨损/折痕高光着色） |
| **Vertex Colors** | `vertex_count × 3` B | `[u8; 3]` sRGB 顶点色 |
| **Material IDs** | `vertex_count × 1` B | `u8`（当 `FLAG_HAS_MATERIAL_ID` 置位时存在，索引 19 种程序化 PBR 材质） |
| **Indices** | `index_count × 2` 或 `4` B | 顶点数允许时自动启用 `u16` 紧凑索引，否则 `u32` |
| **GPU Instances** | `instance_count × 20` B | `position` (`[i16; 3]` 6B), `rotation` (`[i8; 4]` 单位四元数 ×127, 4B), `scale` (`[u16; 3]` 定点 ×1024, 6B), `color` (`[u8; 3]` 3B), `prototype_index` (`u8` 1B) |
