#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import {
  compileTo3mf,
  compileToGlb,
  compileToHtml,
  compileToStl,
  compileToSvgDrawing,
  evalMechScript,
  exportToStep,
  exportToUrdf,
  inspectScene,
  instantiateJig,
  version,
} from "../src/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function printUsage() {
  let ver = "1.5.7";
  try {
    ver = version();
  } catch {
    // WASM bundle not built yet
  }
  console.error(
    `MechCore-3D v${ver} (Zero-Compile Node.js WASM CLI)\n\n` +
      `USAGE:\n` +
      `  mechcore eval        <script.ms> [-o out.html] [--json out.json] [--urdf out.urdf] [--3mf out.3mf] [--step out.step] [--svg out.svg] [--light preset]\n` +
      `  mechcore compile     <input.json> [-o out.html] [--light preset]\n` +
      `  mechcore inspect     <input.json>\n` +
      `  mechcore export-stl  <input.json> -o <output.stl>\n` +
      `  mechcore export-glb  <input.json> -o <output.glb>\n` +
      `  mechcore export-3mf  <input.json> -o <output.3mf>\n` +
      `  mechcore export-step <input.json> -o <output.step>\n` +
      `  mechcore export-urdf <input.json> -o <output.urdf>\n` +
      `  mechcore draw        <input.json> -o <output.svg>\n` +
      `  mechcore jig         list\n` +
      `  mechcore jig         <name> [--params '{...}'] [-o out.html]\n` +
      `  mechcore mcp\n` +
      `  mechcore --version`
  );
}

function stemOf(filePath) {
  return path.parse(filePath).name || "mechcore_output";
}

function parseFlags(args, valueFlags) {
  const positional = [];
  const opts = {};
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (valueFlags.has(arg)) {
      if (i + 1 >= args.length) {
        throw new Error(`missing value after ${arg}`);
      }
      opts[arg] = args[++i];
    } else if (arg.startsWith("-")) {
      throw new Error(`unknown argument: ${arg}`);
    } else {
      positional.push(arg);
    }
  }
  return { positional, opts };
}

function main() {
  const argv = process.argv.slice(2);
  if (argv.length === 0) {
    printUsage();
    process.exit(1);
  }

  const cmd = argv[0];
  const rest = argv.slice(1);

  if (cmd === "--help" || cmd === "-h") {
    printUsage();
    return;
  }
  if (cmd === "--version" || cmd === "-V") {
    console.log(`mechcore-3d ${version()}`);
    return;
  }
  if (cmd === "mcp") {
    const mcpEntry = path.resolve(__dirname, "./mechcore-mcp.mjs");
    const res = spawnSync(process.execPath, [mcpEntry, ...rest], {
      stdio: "inherit",
    });
    process.exit(res.status ?? 0);
  }

  if (cmd === "eval") {
    const { positional, opts } = parseFlags(
      rest,
      new Set(["-o", "--output", "--json", "--urdf", "--3mf", "--step", "--svg", "--light"])
    );
    if (positional.length === 0) {
      throw new Error("missing <script.ms> argument");
    }
    const scriptPath = positional[0];
    const code = fs.readFileSync(scriptPath, "utf8");
    const docJson = evalMechScript(code);
    const lighting = opts["--light"] ?? "industrial_studio";
    const outHtml = opts["-o"] ?? opts["--output"] ?? `${stemOf(scriptPath)}.html`;
    fs.writeFileSync(outHtml, compileToHtml(docJson, lighting), "utf8");
    if (opts["--json"]) {
      fs.writeFileSync(opts["--json"], docJson, "utf8");
    }
    if (opts["--urdf"]) {
      fs.writeFileSync(opts["--urdf"], exportToUrdf(docJson), "utf8");
    }
    if (opts["--3mf"]) {
      fs.writeFileSync(opts["--3mf"], Buffer.from(compileTo3mf(docJson)));
    }
    if (opts["--step"]) {
      fs.writeFileSync(opts["--step"], exportToStep(docJson), "utf8");
    }
    if (opts["--svg"]) {
      fs.writeFileSync(opts["--svg"], compileToSvgDrawing(docJson), "utf8");
    }
    console.log(`Evaluated '${scriptPath}' -> '${outHtml}'`);
    return;
  }

  if (cmd === "compile") {
    const { positional, opts } = parseFlags(rest, new Set(["-o", "--output", "--light"]));
    if (positional.length === 0) {
      throw new Error("missing <input.json> argument");
    }
    const inputPath = positional[0];
    const jsonStr = fs.readFileSync(inputPath, "utf8");
    const outHtml = opts["-o"] ?? opts["--output"] ?? `${stemOf(inputPath)}.html`;
    const lighting = opts["--light"] ?? "industrial_studio";
    const html = compileToHtml(jsonStr, lighting);
    fs.writeFileSync(outHtml, html, "utf8");
    console.log(`Compiled '${inputPath}' -> '${outHtml}' (${html.length} B)`);
    return;
  }

  if (cmd === "inspect") {
    if (rest.length === 0) {
      throw new Error("missing <input.json> argument");
    }
    const jsonStr = fs.readFileSync(rest[0], "utf8");
    const report = inspectScene(jsonStr);
    console.log(JSON.stringify(report, null, 2));
    return;
  }

  if (
    cmd === "export-stl" ||
    cmd === "export-glb" ||
    cmd === "export-3mf" ||
    cmd === "export-step" ||
    cmd === "export-urdf" ||
    cmd === "draw"
  ) {
    const { positional, opts } = parseFlags(rest, new Set(["-o", "--output"]));
    if (positional.length === 0) {
      throw new Error("missing <input.json> argument");
    }
    const inputPath = positional[0];
    const jsonStr = fs.readFileSync(inputPath, "utf8");
    const extMap = {
      "export-stl": "stl",
      "export-glb": "glb",
      "export-3mf": "3mf",
      "export-step": "step",
      "export-urdf": "urdf",
      draw: "svg",
    };
    const outFile = opts["-o"] ?? opts["--output"] ?? `${stemOf(inputPath)}.${extMap[cmd]}`;
    if (cmd === "export-stl") {
      const bytes = Buffer.from(compileToStl(jsonStr));
      fs.writeFileSync(outFile, bytes);
      console.log(`Exported Binary STL '${inputPath}' -> '${outFile}' (${bytes.length} B)`);
    } else if (cmd === "export-glb") {
      const bytes = Buffer.from(compileToGlb(jsonStr));
      fs.writeFileSync(outFile, bytes);
      console.log(`Exported Zero-UV GLB '${inputPath}' -> '${outFile}' (${bytes.length} B)`);
    } else if (cmd === "export-3mf") {
      const bytes = Buffer.from(compileTo3mf(jsonStr));
      fs.writeFileSync(outFile, bytes);
      console.log(`Exported 3MF '${inputPath}' -> '${outFile}' (${bytes.length} B)`);
    } else if (cmd === "export-step") {
      const step = exportToStep(jsonStr);
      fs.writeFileSync(outFile, step, "utf8");
      console.log(`Exported STEP AP214 '${inputPath}' -> '${outFile}' (${step.length} B)`);
    } else if (cmd === "export-urdf") {
      const urdf = exportToUrdf(jsonStr);
      fs.writeFileSync(outFile, urdf, "utf8");
      console.log(`Exported URDF '${inputPath}' -> '${outFile}' (${urdf.length} B)`);
    } else if (cmd === "draw") {
      const svg = compileToSvgDrawing(jsonStr);
      fs.writeFileSync(outFile, svg, "utf8");
      console.log(`Exported 3-view SVG Drawing '${inputPath}' -> '${outFile}' (${svg.length} B)`);
    }
    return;
  }

  if (cmd === "jig") {
    if (rest.length === 0 || rest[0] === "list") {
      console.log(instantiateJig("list", "{}"));
      return;
    }
    const jigName = rest[0];
    const { opts } = parseFlags(
      rest.slice(1),
      new Set(["--params", "-p", "-o", "--output", "--light"])
    );
    const params = opts["--params"] ?? opts["-p"] ?? "{}";
    const docJson = instantiateJig(jigName, params);
    const outFile = opts["-o"] ?? opts["--output"];
    if (outFile) {
      const lighting = opts["--light"] ?? "industrial_studio";
      fs.writeFileSync(outFile, compileToHtml(docJson, lighting), "utf8");
      console.log(`Jig '${jigName}' compiled -> '${outFile}'`);
    } else {
      console.log(docJson);
    }
    return;
  }

  throw new Error(`unknown subcommand '${cmd}'. Run \`mechcore --help\`.`);
}

try {
  main();
} catch (err) {
  console.error(`error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
}
