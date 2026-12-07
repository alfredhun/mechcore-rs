//! MechCore-RS v1.0 Native CLI + stdio MCP Server.
//!
//! Default output is a self-contained interactive browser `.html` file; `.png` preview is optional.
//!
//! Subcommands:
//! - `mechcore compile    <input.json> [-o out.html] [--mcb out.mcb] [--png out.png] [--light preset]`
//! - `mechcore image2code <img.png|jpg|bmp> [--mode revolve|extrude|loft] [--height 200] [--depth 40] [-o out.html] [--json out.json] [--png out.png]`
//! - `mechcore cad2code   <model.step|stp|stl|obj> [--material preset] [-o out.html] [--json out.json] [--png out.png]`
//! - `mechcore inspect    <input.json>`
//! - `mechcore render     <input.json> -o <preview.png> [--size 384]`
//! - `mechcore export-stl <input.json> -o <output.stl>`
//! - `mechcore export-glb <input.json> -o <output.glb>`
//! - `mechcore assembly   <input.json> [--explode F] [--joints '{...}'] [-o out.html] [--mcb out.mcb] [--png out.png]`
//! - `mechcore jig        <list | name> [--params '{...}'] [-o out.html] [--png out.png]`
//! - `mechcore bench      <input.json> [--iters N]`
//! - `mechcore mcp`

mod mcp_server;

use mechcore_kernel::cad_to_code::cad_file_to_code;
use mechcore_kernel::html_exporter::export_standalone_html;
use mechcore_kernel::image_to_code::image_file_to_code;
use mechcore_kernel::inspect::inspect_scene;
use mechcore_kernel::jigs::{instantiate_jig, list_jigs};
use mechcore_kernel::preview::render_four_view_png;
use mechcore_kernel::schema::AssetDocument;
use mechcore_kernel::serializer::serialize_mcb;
use mechcore_kernel::{
    compile_document, compile_document_with_pose, compile_json_to_mcb, export_json_to_glb,
    export_json_to_stl, inspect_json, render_json_preview_png,
};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "MechCore-RS v{} — Zero-Texture Procedural 3D Geometry Compiler (Default HTML + Optional PNG)\n\
         \n\
         USAGE:\n\
         \tmechcore compile    <input.json> [-o out.html] [--mcb out.mcb] [--png out.png] [--light preset]\n\
         \tmechcore image2code <img.png|jpg|bmp> [--mode revolve|extrude|loft] [--height 200] [--depth 40] [--material name] [-o out.html] [--json out.json] [--png out.png]\n\
         \tmechcore cad2code   <model.step|stp|stl|obj> [--material name] [-o out.html] [--json out.json] [--png out.png]\n\
         \tmechcore inspect    <input.json>\n\
         \tmechcore render     <input.json> -o <preview.png> [--size 384]\n\
         \tmechcore export-stl <input.json> -o <output.stl>\n\
         \tmechcore export-glb <input.json> -o <output.glb>\n\
         \tmechcore assembly   <input.json> [--explode F] [--joints '{{...}}'] [-o out.html] [--mcb out.mcb] [--png out.png]\n\
         \tmechcore jig        list\n\
         \tmechcore jig        <name> [--params '{{...}}'] [-o out.html] [--png out.png]\n\
         \tmechcore bench      <input.json> [--iters N]\n\
         \tmechcore mcp\n\
         \tmechcore --version",
        env!("CARGO_PKG_VERSION")
    );
}

fn stem_of(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "mechcore_output".to_string())
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <input.json> argument".to_string());
    }
    let input_path = &args[0];
    let mut output_path: Option<String> = None;
    let mut out_mcb: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut lighting = "industrial_studio".to_string();
    let mut png_size: u32 = 384;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after -o/--output".to_string())?;
                output_path = Some(val.clone());
                i += 2;
            }
            "--mcb" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --mcb".to_string())?;
                out_mcb = Some(val.clone());
                i += 2;
            }
            "--png" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --png".to_string())?;
                out_png = Some(val.clone());
                i += 2;
            }
            "--light" => {
                lighting = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --light".to_string())?
                    .clone();
                i += 2;
            }
            "--size" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --size".to_string())?;
                png_size = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --size value: {raw}"))?;
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let json_str = fs::read_to_string(input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let doc: AssetDocument =
        serde_json::from_str(&json_str).map_err(|e| format!("JSON parse error: {e}"))?;

    let t0 = Instant::now();
    let scene = compile_document(&doc)?;
    let report = inspect_scene(&scene);
    let mcb = serialize_mcb(&scene);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let default_html = if let Some(stem) = input_path.strip_suffix(".json") {
        format!("{stem}.html")
    } else {
        format!("{input_path}.html")
    };

    // Default output is standalone interactive HTML; if user explicitly gave `-o foo.mcb`, honor `.mcb`.
    let primary_out = output_path.unwrap_or(default_html);
    if primary_out.to_ascii_lowercase().ends_with(".mcb") {
        fs::write(&primary_out, &mcb)
            .map_err(|e| format!("failed to write '{primary_out}': {e}"))?;
    } else {
        let html = export_standalone_html(&scene, &report, &lighting);
        fs::write(&primary_out, html.as_bytes())
            .map_err(|e| format!("failed to write '{primary_out}': {e}"))?;
    }

    if let Some(ref mcb_path) = out_mcb {
        fs::write(mcb_path, &mcb).map_err(|e| format!("failed to write '{mcb_path}': {e}"))?;
    }
    if let Some(ref png_path) = out_png {
        let png = render_four_view_png(&scene, png_size);
        fs::write(png_path, &png).map_err(|e| format!("failed to write '{png_path}': {e}"))?;
    }

    println!(
        "Compiled '{}' -> '{}' | MCB={} B ({:.2} KB) | verts={} | tris={} | instances={} | uv=0 | png={} | time={:.3} ms",
        input_path,
        primary_out,
        mcb.len(),
        (mcb.len() as f64) / 1024.0,
        scene.mesh.vertex_count(),
        scene.mesh.triangle_count(),
        scene.instances.len(),
        out_png.as_deref().unwrap_or("none(optional)"),
        elapsed_ms
    );
    Ok(())
}

fn cmd_image2code(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <image.png|jpg|bmp> argument".to_string());
    }
    let image_path = &args[0];
    let mut mode = "revolve".to_string();
    let mut height_mm: f32 = 200.0;
    let mut depth_mm: f32 = 40.0;
    let mut material: Option<String> = None;
    let mut out_html: Option<String> = None;
    let mut out_json: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut light_override: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = args.get(i + 1).ok_or("missing value after --mode")?.clone();
                i += 2;
            }
            "--height" => {
                let raw = args.get(i + 1).ok_or("missing value after --height")?;
                height_mm = raw.parse::<f32>().map_err(|_| format!("invalid --height: {raw}"))?;
                i += 2;
            }
            "--depth" => {
                let raw = args.get(i + 1).ok_or("missing value after --depth")?;
                depth_mm = raw.parse::<f32>().map_err(|_| format!("invalid --depth: {raw}"))?;
                i += 2;
            }
            "--material" => {
                material = Some(args.get(i + 1).ok_or("missing value after --material")?.clone());
                i += 2;
            }
            "-o" | "--output" | "--html" => {
                out_html = Some(args.get(i + 1).ok_or("missing path after -o")?.clone());
                i += 2;
            }
            "--json" => {
                out_json = Some(args.get(i + 1).ok_or("missing path after --json")?.clone());
                i += 2;
            }
            "--png" => {
                out_png = Some(args.get(i + 1).ok_or("missing path after --png")?.clone());
                i += 2;
            }
            "--light" => {
                light_override = Some(args.get(i + 1).ok_or("missing value after --light")?.clone());
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let t0 = Instant::now();
    let res = image_file_to_code(
        Path::new(image_path),
        None,
        &mode,
        height_mm,
        depth_mm,
        material,
    )?;
    let lighting = light_override.unwrap_or_else(|| res.lighting_preset.clone());
    let scene = compile_document(&res.document)?;
    let report = inspect_scene(&scene);
    let html = export_standalone_html(&scene, &report, &lighting);
    let json_pretty = serde_json::to_string_pretty(&res.document)
        .map_err(|e| format!("failed to serialize JSON: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let stem = stem_of(image_path);
    let html_file = out_html.unwrap_or_else(|| format!("{stem}_code.html"));
    let json_file = out_json.unwrap_or_else(|| format!("{stem}_code.json"));

    fs::write(&html_file, html.as_bytes())
        .map_err(|e| format!("failed to write '{html_file}': {e}"))?;
    fs::write(&json_file, json_pretty.as_bytes())
        .map_err(|e| format!("failed to write '{json_file}': {e}"))?;

    if let Some(ref png_path) = out_png {
        let png = render_four_view_png(&scene, 384);
        fs::write(png_path, &png).map_err(|e| format!("failed to write '{png_path}': {e}"))?;
    }

    println!(
        "Image2Code '{}' (mode={}) -> HTML='{}' | JSON='{}' | light={} | rgb={:?} | verts={} | tris={} | png={} | time={:.3} ms",
        image_path,
        mode,
        html_file,
        json_file,
        lighting,
        res.dominant_rgb,
        scene.mesh.vertex_count(),
        scene.mesh.triangle_count(),
        out_png.as_deref().unwrap_or("none(optional)"),
        elapsed_ms
    );
    Ok(())
}

fn cmd_cad2code(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <model.step|stp|stl|obj> argument".to_string());
    }
    let cad_path = &args[0];
    let mut material: Option<String> = None;
    let mut out_html: Option<String> = None;
    let mut out_json: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut lighting = "industrial_studio".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--material" => {
                material = Some(args.get(i + 1).ok_or("missing value after --material")?.clone());
                i += 2;
            }
            "-o" | "--output" | "--html" => {
                out_html = Some(args.get(i + 1).ok_or("missing path after -o")?.clone());
                i += 2;
            }
            "--json" => {
                out_json = Some(args.get(i + 1).ok_or("missing path after --json")?.clone());
                i += 2;
            }
            "--png" => {
                out_png = Some(args.get(i + 1).ok_or("missing path after --png")?.clone());
                i += 2;
            }
            "--light" => {
                lighting = args.get(i + 1).ok_or("missing value after --light")?.clone();
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let t0 = Instant::now();
    let res = cad_file_to_code(Path::new(cad_path), None, material)?;
    let scene = compile_document(&res.document)?;
    let report = inspect_scene(&scene);
    let html = export_standalone_html(&scene, &report, &lighting);
    let json_pretty = serde_json::to_string_pretty(&res.document)
        .map_err(|e| format!("failed to serialize JSON: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let stem = stem_of(cad_path);
    let html_file = out_html.unwrap_or_else(|| format!("{stem}_code.html"));
    let json_file = out_json.unwrap_or_else(|| format!("{stem}_code.json"));

    fs::write(&html_file, html.as_bytes())
        .map_err(|e| format!("failed to write '{html_file}': {e}"))?;
    fs::write(&json_file, json_pretty.as_bytes())
        .map_err(|e| format!("failed to write '{json_file}': {e}"))?;

    if let Some(ref png_path) = out_png {
        let png = render_four_view_png(&scene, 384);
        fs::write(png_path, &png).map_err(|e| format!("failed to write '{png_path}': {e}"))?;
    }

    println!(
        "CAD2Code '{}' ({}) -> HTML='{}' | JSON='{}' | entities={} | cyls={} | circles={} | verts={} | tris={} | png={} | time={:.3} ms",
        cad_path,
        res.source_format,
        html_file,
        json_file,
        res.detected_entities,
        res.detected_cylinders,
        res.detected_circles,
        scene.mesh.vertex_count(),
        scene.mesh.triangle_count(),
        out_png.as_deref().unwrap_or("none(optional)"),
        elapsed_ms
    );
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <input.json> argument".to_string());
    }
    let json_str = fs::read_to_string(&args[0])
        .map_err(|e| format!("failed to read '{}': {e}", args[0]))?;
    let report = inspect_json(&json_str)?;
    let pretty = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to format report: {e}"))?;
    println!("{pretty}");
    Ok(())
}

fn cmd_render(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <input.json> argument".to_string());
    }
    let input_path = &args[0];
    let mut output_path: Option<String> = None;
    let mut size_px: u32 = 384;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after -o/--output".to_string())?;
                output_path = Some(val.clone());
                i += 2;
            }
            "--size" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --size".to_string())?;
                size_px = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --size value: {raw}"))?;
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let out_file = output_path.unwrap_or_else(|| "preview.png".to_string());
    let json_str = fs::read_to_string(input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;

    let t0 = Instant::now();
    let png_bytes = render_json_preview_png(&json_str, size_px)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    fs::write(&out_file, &png_bytes).map_err(|e| format!("failed to write '{out_file}': {e}"))?;
    println!(
        "Rendered 4-view PNG '{}' -> '{}' ({}x{}, {} B, {:.3} ms, zero-GPU)",
        input_path,
        out_file,
        size_px,
        size_px,
        png_bytes.len(),
        elapsed_ms
    );
    Ok(())
}

fn cmd_jig(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args[0] == "list" {
        let pretty = serde_json::to_string_pretty(&list_jigs())
            .map_err(|e| format!("serialize error: {e}"))?;
        println!("{pretty}");
        return Ok(());
    }

    let jig_name = &args[0];
    let mut params_str = "{}".to_string();
    let mut out_path: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut lighting = "industrial_studio".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--params" | "-p" => {
                params_str = args
                    .get(i + 1)
                    .ok_or_else(|| "missing JSON after --params".to_string())?
                    .clone();
                i += 2;
            }
            "-o" | "--output" => {
                out_path = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "missing path after -o".to_string())?
                        .clone(),
                );
                i += 2;
            }
            "--png" => {
                out_png = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "missing path after --png".to_string())?
                        .clone(),
                );
                i += 2;
            }
            "--light" => {
                lighting = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --light".to_string())?
                    .clone();
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let params: serde_json::Value =
        serde_json::from_str(&params_str).map_err(|e| format!("invalid --params JSON: {e}"))?;
    let doc = instantiate_jig(jig_name, &params)?;

    if let Some(path) = out_path {
        let t0 = Instant::now();
        let scene = compile_document(&doc)?;
        let report = inspect_scene(&scene);
        let mcb = serialize_mcb(&scene);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if path.to_ascii_lowercase().ends_with(".mcb") {
            fs::write(&path, &mcb).map_err(|e| format!("failed to write '{path}': {e}"))?;
        } else {
            let html = export_standalone_html(&scene, &report, &lighting);
            fs::write(&path, html.as_bytes())
                .map_err(|e| format!("failed to write '{path}': {e}"))?;
        }
        if let Some(ref png_path) = out_png {
            let png = render_four_view_png(&scene, 384);
            fs::write(png_path, &png).map_err(|e| format!("failed to write '{png_path}': {e}"))?;
        }
        println!(
            "Jig '{}' compiled -> '{}' | MCB={} B ({:.2} KB) | verts={} | tris={} | instances={} | time={:.3} ms",
            jig_name,
            path,
            mcb.len(),
            (mcb.len() as f64) / 1024.0,
            scene.mesh.vertex_count(),
            scene.mesh.triangle_count(),
            scene.instances.len(),
            elapsed_ms
        );
    } else {
        let pretty =
            serde_json::to_string_pretty(&doc).map_err(|e| format!("serialize error: {e}"))?;
        println!("{pretty}");
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <input.json> argument".to_string());
    }
    let input_path = &args[0];
    let mut iters: usize = 50;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" | "-n" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --iters".to_string())?;
                iters = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters value: {raw}"))?
                    .max(1);
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let json_str = fs::read_to_string(input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;

    let (_mcb, stats) = compile_json_to_mcb(&json_str)?;

    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let (_mcb, _s) = compile_json_to_mcb(&json_str)?;
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let min_ms = times_ms[0];
    let avg_ms = times_ms.iter().sum::<f64>() / (times_ms.len() as f64);
    let p95_idx = ((times_ms.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(times_ms.len() - 1);
    let p95_ms = times_ms[p95_idx];

    println!(
        "Bench '{}' ({} iters) | MCB={} B ({:.2} KB) | verts={} | tris={} | instances={} | min={:.3} ms | avg={:.3} ms | p95={:.3} ms",
        input_path,
        iters,
        stats.mcb_bytes,
        (stats.mcb_bytes as f64) / 1024.0,
        stats.vertex_count,
        stats.triangle_count,
        stats.instance_count,
        min_ms,
        avg_ms,
        p95_ms
    );
    Ok(())
}

fn cmd_export_stl(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <input.json> argument".to_string());
    }
    let input_path = &args[0];
    let mut output_path: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                output_path = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "missing value after -o/--output".to_string())?
                        .clone(),
                );
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    let out_file = output_path.unwrap_or_else(|| "output.stl".to_string());
    let json_str = fs::read_to_string(input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let t0 = Instant::now();
    let stl = export_json_to_stl(&json_str)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    fs::write(&out_file, &stl).map_err(|e| format!("failed to write '{out_file}': {e}"))?;
    let tris = if stl.len() >= 84 {
        u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]])
    } else {
        0
    };
    println!(
        "Exported Binary STL '{}' -> '{}' | {} tris | {} B ({:.2} KB) | time={:.3} ms",
        input_path,
        out_file,
        tris,
        stl.len(),
        (stl.len() as f64) / 1024.0,
        elapsed_ms
    );
    Ok(())
}

fn cmd_assembly(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <input.json> argument".to_string());
    }
    let input_path = &args[0];
    let mut explode: Option<f32> = None;
    let mut joints_str = "{}".to_string();
    let mut out_path: Option<String> = None;
    let mut out_mcb: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut lighting = "industrial_studio".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--explode" => {
                let raw = args.get(i + 1).ok_or("missing value after --explode")?;
                explode = Some(raw.parse::<f32>().map_err(|_| format!("invalid --explode: {raw}"))?);
                i += 2;
            }
            "--joints" => {
                joints_str = args.get(i + 1).ok_or("missing JSON after --joints")?.clone();
                i += 2;
            }
            "-o" | "--output" => {
                out_path = Some(args.get(i + 1).ok_or("missing path after -o")?.clone());
                i += 2;
            }
            "--mcb" => {
                out_mcb = Some(args.get(i + 1).ok_or("missing path after --mcb")?.clone());
                i += 2;
            }
            "--png" => {
                out_png = Some(args.get(i + 1).ok_or("missing path after --png")?.clone());
                i += 2;
            }
            "--light" => {
                lighting = args.get(i + 1).ok_or("missing value after --light")?.clone();
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let json_str = fs::read_to_string(input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let doc: AssetDocument = serde_json::from_str(&json_str)
        .map_err(|e| format!("JSON parse error: {e}"))?;
    let overrides: HashMap<String, f32> = serde_json::from_str(&joints_str)
        .map_err(|e| format!("invalid --joints JSON: {e}"))?;

    let t0 = Instant::now();
    let scene = compile_document_with_pose(&doc, &overrides, explode)?;
    let report = inspect_scene(&scene);
    let mcb = serialize_mcb(&scene);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let primary_out = out_path.unwrap_or_else(|| format!("{}.html", stem_of(input_path)));
    if primary_out.to_ascii_lowercase().ends_with(".mcb") {
        fs::write(&primary_out, &mcb)
            .map_err(|e| format!("failed to write '{primary_out}': {e}"))?;
    } else {
        let html = export_standalone_html(&scene, &report, &lighting);
        fs::write(&primary_out, html.as_bytes())
            .map_err(|e| format!("failed to write '{primary_out}': {e}"))?;
    }
    if let Some(ref path) = out_mcb {
        fs::write(path, &mcb).map_err(|e| format!("failed to write '{path}': {e}"))?;
    }
    if let Some(ref path) = out_png {
        let png = render_four_view_png(&scene, 384);
        fs::write(path, &png).map_err(|e| format!("failed to write '{path}': {e}"))?;
    }
    println!(
        "Assembly '{}' solved -> '{}' | parts={} | bom_types={} | MCB={} B | png={} | time={:.3} ms",
        scene.asset_id,
        primary_out,
        report.parts.len(),
        report.bom.len(),
        mcb.len(),
        out_png.as_deref().unwrap_or("none(optional)"),
        elapsed_ms
    );
    Ok(())
}

fn cmd_export_glb(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <input.json> argument".to_string());
    }
    let input_path = &args[0];
    let mut output_path: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                output_path = Some(args.get(i + 1).ok_or("missing value after -o")?.clone());
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    let out_file = output_path.unwrap_or_else(|| "output.glb".to_string());
    let json_str = fs::read_to_string(input_path)
        .map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let t0 = Instant::now();
    let glb = export_json_to_glb(&json_str)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    fs::write(&out_file, &glb).map_err(|e| format!("failed to write '{out_file}': {e}"))?;
    println!(
        "Exported Zero-UV GLB '{}' -> '{}' | {} B ({:.2} KB) | time={:.3} ms",
        input_path,
        out_file,
        glb.len(),
        (glb.len() as f64) / 1024.0,
        elapsed_ms
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(1);
    }

    let res = match args[0].as_str() {
        "compile" => cmd_compile(&args[1..]),
        "image2code" => cmd_image2code(&args[1..]),
        "cad2code" => cmd_cad2code(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "render" => cmd_render(&args[1..]),
        "export-stl" => cmd_export_stl(&args[1..]),
        "export-glb" => cmd_export_glb(&args[1..]),
        "assembly" => cmd_assembly(&args[1..]),
        "jig" => cmd_jig(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "mcp" => mcp_server::run_stdio_server().map_err(|e| format!("MCP I/O error: {e}")),
        "--version" | "-V" => {
            println!("mechcore {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'. Run `mechcore --help`.")),
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
