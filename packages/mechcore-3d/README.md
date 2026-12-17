# `mechcore-3d` v1.5.7

**MechCore-RS** 的零编译 WebAssembly JavaScript / TypeScript 绑定包，同时提供 **Node.js 18+ CLI / stdio MCP Server** 以及零 `node:*` 依赖的 **Browser / Cloudflare Worker / Edge Runtime** 入口。

---

## 构建 WASM 产物

在仓库根目录安装 `wasm-pack`（`cargo install wasm-pack`）后执行对应平台脚本，将同时生成 `pkg/`（Node.js 目标）与 `pkg-edge/`（Web / Stateless Edge 目标）：

```powershell
# Windows PowerShell
.\scripts\build_npm_wasm.ps1
```

```bash
# Linux / macOS
bash ./scripts/build_npm_wasm.sh
```

---

## 导出入口

| 入口路径 | 适用环境 | 说明 |
| :--- | :--- | :--- |
| `mechcore-3d` | Node.js `>= 18.0.0` | 自动加载 `pkg/` WASM 模块，开箱即用 |
| `mechcore-3d/edge` | Browser / Cloudflare Workers / Deno / Edge | 零 `node:*` 导入，调用一次 `await initEdge(wasmModule)` 即可无状态运行 |
| `mechcore-3d/mechcore.wasm` | Edge / Bundler | 指向 `pkg-edge/mechcore_wasm_bg.wasm` 二进制资产 |

### 内置 CLI 与 MCP 可执行命令
- `mechcore`（`./bin/mechcore.mjs`）：支持 `eval`、`compile`、`inspect`、`export-stl`、`export-glb`、`export-3mf`、`export-step`、`export-urdf`、`draw`、`jig`、`mcp`
- `mechcore-mcp`（`./bin/mechcore-mcp.mjs`）：基于 WASM 的 stdio MCP Server（提供 `eval`、`pose`、`inspect`、`import_cad`、`tx` 5 个工具）

---

## 核心 API 一览

- **脚本文档与校验**：`version()`, `evalMechScript(code)`, `validateSchema(doc)`, `instantiateJig(name, params)`, `routeKernels(doc)`
- **实时渲染缓冲（Zero-UV）**：`compileBuffers(doc)`, `compileAssemblyWithPose(doc, joints, explodeFactor)` — 返回 `CompiledBuffers`（`positions`, `normals`, `colors`, `curvatures`, `material_ids`, `indices`, `instance_matrices`, `mcb_bytes`，使用完毕请调用 `buffers.free()`）
- **多格式导出**：
  - `compileToHtml(doc, lightingPreset?)`
  - `compileToGlb(doc)`（严格零 UV）
  - `compileToGlbWithUv(doc, "none" | "box" | "cylindrical")`（按需生成 `TEXCOORD_0`）
  - `compileToStl(doc)` / `compileTo3mf(doc)` / `exportToStep(doc)` / `compileToSvgDrawing(doc)` / `exportToUrdf(doc)`
- **工程审查与截面切片**：
  - `inspectScene(doc)` — 拓扑、DFM（最小壁厚/悬垂角）、BOM、体积/质量/质心与间隙报告
  - `sliceSection(doc, "X" | "Y" | "Z", posMm, partId?)` — 2D 正交截面内外环面积、周长、`open_segments` 与 2D 最小壁厚
  - `auditSweptCollisions(doc)` / `auditSweptMotion(doc)` — 全关节行程与极值位姿运动包络碰撞审计
- **逆向代码化**：`stepTextToJson(stepText, assetId?)`, `dxfTextToJson(dxfText, assetId?, extrudeHeightMm?)`, `svgTextToJson(svgText, assetId?, extrudeHeightMm?)`

---

## 快速示例

### Node.js

```js
import { evalMechScript, inspectScene, sliceSection, exportToStep } from "mechcore-3d";

const doc = evalMechScript(`
  asset("spacer", mat="anodized_aluminum")
  cyl("bore", r=10, h=30)
  cyl("body", r=28, h=20) | sub("bore") | bevel(w=1.5, sel="top_rim")
`);

console.log(inspectScene(doc).physical);
console.log(sliceSection(doc, "Z", 0.0, ""));
const step = exportToStep(doc);
```

### Stateless Edge / Browser

```js
import { initEdge, evalMechScript, compileToGlbWithUv } from "mechcore-3d/edge";
import wasmModule from "mechcore-3d/mechcore.wasm";

await initEdge(wasmModule);
const doc = evalMechScript('box("block", size=[40, 30, 20], r=2, mat="titanium")');
const glbBytes = compileToGlbWithUv(doc, "box");
```

完整 TypeScript 类型声明见 [`src/index.d.ts`](src/index.d.ts) 与 [`src/edge.d.ts`](src/edge.d.ts)。
