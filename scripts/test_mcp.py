#!/usr/bin/env python3
"""End-to-end JSON-RPC 2.0 stdio MCP test script for MechCore-RS v1.0.

Usage:
    python scripts/test_mcp.py [path/to/mechcore(.exe)]
"""

import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_binary() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    candidates = [
        ROOT / "mechcore.exe",
        ROOT / "mechcore",
        ROOT / "target" / "release" / "mechcore.exe",
        ROOT / "target" / "release" / "mechcore",
        ROOT / "target" / "debug" / "mechcore.exe",
        ROOT / "target" / "debug" / "mechcore",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "mechcore binary not found. Run `cargo build --release -p mechcore-cli` first."
    )


def send_rpc(proc: subprocess.Popen, payload: dict, expect_reply: bool = True):
    line = json.dumps(payload, separators=(",", ":")) + "\n"
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(line)
    proc.stdin.flush()
    if not expect_reply:
        return None
    resp_line = proc.stdout.readline()
    if not resp_line:
        stderr = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"MCP server closed stdout unexpectedly. stderr:\n{stderr}")
    return json.loads(resp_line)


def main():
    binary = find_binary()
    out_dir = ROOT / "target"
    out_dir.mkdir(exist_ok=True)
    print(f"[MCP Test] Launching: {binary} mcp")
    proc = subprocess.Popen(
        [str(binary), "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    try:
        # 1. initialize
        r1 = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "mechcore-test", "version": "1.0.0"},
                },
            },
        )
        assert r1["result"]["serverInfo"]["name"] == "mechcore-rs", r1
        print("[PASS] initialize ->", r1["result"]["serverInfo"])

        # 2. notifications/initialized
        send_rpc(
            proc,
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            expect_reply=False,
        )

        # 3. tools/list (all 10 v1.0 tools)
        r2 = send_rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in r2["result"]["tools"]]
        expected = {
            "compile_feature_tree",
            "validate_schema",
            "inspect_scene",
            "instantiate_jig",
            "render_preview",
            "export_stl",
            "evaluate_assembly",
            "export_glb",
            "image_to_code",
            "cad_to_code",
        }
        assert expected.issubset(set(tool_names)), tool_names
        print("[PASS] tools/list (10 tools) ->", tool_names)

        # 4. inspect_scene on flange_dn50.json
        flange_doc = json.loads((ROOT / "examples" / "flange_dn50.json").read_text("utf-8"))
        r3 = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "inspect_scene",
                    "arguments": {"feature_tree": flange_doc},
                },
            },
        )
        assert not r3["result"]["isError"], r3
        insp = json.loads(r3["result"]["content"][0]["text"])
        assert insp["checks_passed"] is True and insp["topology"]["has_uv"] is False
        print("[PASS] inspect_scene ->", insp["topology"])

        # 5. compile_feature_tree -> default standalone interactive HTML (no PNG unless requested)
        out_html = out_dir / "mcp_test_flange.html"
        r4 = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "compile_feature_tree",
                    "arguments": {
                        "feature_tree": flange_doc,
                        "output_html": str(out_html),
                        "render_png": False,
                    },
                },
            },
        )
        assert not r4["result"]["isError"], r4
        assert len(r4["result"]["content"]) == 1, "PNG should be omitted when render_png=false"
        c_payload = json.loads(r4["result"]["content"][0]["text"])
        assert out_html.exists() and out_html.stat().st_size > 10000
        print("[PASS] compile_feature_tree (default HTML, optional PNG=false) ->", c_payload["output_html"])

        # 6. render_preview (optional zero-GPU 4-view PNG)
        out_png = out_dir / "mcp_flange_preview.png"
        r5 = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "render_preview",
                    "arguments": {
                        "feature_tree": flange_doc,
                        "size_px": 256,
                        "output_path": str(out_png),
                    },
                },
            },
        )
        assert not r5["result"]["isError"], r5
        img_block = r5["result"]["content"][1]
        assert img_block["type"] == "image" and img_block["mimeType"] == "image/png"
        png_bytes = base64.b64decode(img_block["data"])
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        print("[PASS] render_preview (optional PNG) ->", f"{len(png_bytes)} B")

        # 7. cad_to_code (ISO 10303-21 STEP text -> editable JSON + default HTML)
        step_html = out_dir / "mcp_test_step_flange.html"
        step_snippet = """ISO-10303-21;
DATA;
#10 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#11 = CARTESIAN_POINT('',(80.0,80.0,20.0));
#12 = CARTESIAN_POINT('',(-80.0,-80.0,0.0));
#20 = CYLINDRICAL_SURFACE('',#10,75.0);
#21 = CIRCLE('',#10,20.0);
#22 = CIRCLE('',#10,8.0);
#23 = CIRCLE('',#10,8.0);
#24 = CIRCLE('',#10,8.0);
#25 = CIRCLE('',#10,8.0);
ENDSEC;
END-ISO-10303-21;"""
        r6 = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "cad_to_code",
                    "arguments": {
                        "step_text": step_snippet,
                        "asset_id": "mcp_step_flange",
                        "output_html": str(step_html),
                        "render_png": False,
                    },
                },
            },
        )
        assert not r6["result"]["isError"], r6
        cad_res = json.loads(r6["result"]["content"][0]["text"])
        assert cad_res["source_format"] == "STEP" and step_html.exists()
        print("[PASS] cad_to_code (STEP -> JSON + HTML) ->", cad_res["output_html"])

        # 7b. cad_to_code (DXF 2D sketch -> editable JSON + kernel_routing + default HTML)
        dxf_html = out_dir / "mcp_test_dxf_plate.html"
        dxf_snippet = "0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n10\n0\n20\n0\n10\n50\n20\n0\n10\n50\n20\n25\n10\n0\n20\n25\n0\nENDSEC\n0\nEOF\n"
        r6b = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 60,
                "method": "tools/call",
                "params": {
                    "name": "cad_to_code",
                    "arguments": {
                        "dxf_text": dxf_snippet,
                        "asset_id": "mcp_dxf_plate",
                        "extrude_height_mm": 8.0,
                        "output_html": str(dxf_html),
                        "render_png": False,
                    },
                },
            },
        )
        assert not r6b["result"]["isError"], r6b
        dxf_res = json.loads(r6b["result"]["content"][0]["text"])
        assert dxf_res["source_format"] == "DXF" and dxf_html.exists()
        assert "kernel_routing" in dxf_res and dxf_res["kernel_routing"]["analytical_count"] >= 1
        print("[PASS] cad_to_code (DXF + kernel_routing -> JSON + HTML) ->", dxf_res["output_html"])

        # 8. export_stl + export_glb
        ev_doc = json.loads((ROOT / "examples" / "ev_coupe.json").read_text("utf-8"))
        out_stl = out_dir / "mcp_test_ev_coupe.stl"
        out_glb = out_dir / "mcp_test_ev_coupe.glb"
        r7 = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "export_stl",
                    "arguments": {"feature_tree": ev_doc, "output_path": str(out_stl)},
                },
            },
        )
        assert not r7["result"]["isError"] and out_stl.exists(), r7
        r8 = send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "export_glb",
                    "arguments": {"feature_tree": ev_doc, "output_path": str(out_glb)},
                },
            },
        )
        assert not r8["result"]["isError"] and out_glb.exists(), r8
        print("[PASS] export_stl & export_glb -> OK")

        print("\nAll MechCore-RS v1.1 MCP stdio JSON-RPC 2.0 checks PASSED.")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
