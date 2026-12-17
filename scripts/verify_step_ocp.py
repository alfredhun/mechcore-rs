#!/usr/bin/env python3
"""Independent OpenCASCADE (OCP) STEP AP214 readback & B-Rep geometric validity verifier."""
import json
import os
import sys
import time

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer


def verify_step_file(path: str) -> dict:
    t0 = time.perf_counter()
    reader = STEPControl_Reader()
    status = reader.ReadFile(path)
    if status != IFSelect_RetDone:
        return {
            "path": path,
            "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
            "read_ok": False,
            "valid_brep": False,
            "error": f"STEPControl_Reader failed with status {status}",
        }
    n_roots = reader.TransferRoots()
    shape = reader.OneShape()

    def count_topo(kind):
        exp = TopExp_Explorer(shape, kind)
        cnt = 0
        while exp.More():
            cnt += 1
            exp.Next()
        return cnt

    solids = count_topo(TopAbs_SOLID)
    shells = count_topo(TopAbs_SHELL)
    faces = count_topo(TopAbs_FACE)

    analyzer = BRepCheck_Analyzer(shape, True)
    valid_brep = bool(analyzer.IsValid())

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    vol_mm3 = float(props.Mass())

    bbox = Bnd_Box()
    BRepBndLib.Add_s(shape, bbox)
    if bbox.IsVoid():
        bbox_size = [0.0, 0.0, 0.0]
    else:
        pmin = bbox.CornerMin()
        pmax = bbox.CornerMax()
        bbox_size = [
            round(pmax.X() - pmin.X(), 3),
            round(pmax.Y() - pmin.Y(), 3),
            round(pmax.Z() - pmin.Z(), 3),
        ]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "path": os.path.basename(path),
        "bytes": os.path.getsize(path),
        "read_ok": True,
        "roots_transferred": int(n_roots),
        "solids": solids,
        "shells": shells,
        "faces": faces,
        "valid_brep": valid_brep,
        "volume_cm3": round(abs(vol_mm3) / 1000.0, 4),
        "bbox_size_mm": bbox_size,
        "ocp_elapsed_ms": round(elapsed_ms, 2),
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: verify_step_ocp.py <file1.step> [file2.step ...]", file=sys.stderr)
        sys.exit(2)
    results = [verify_step_file(p) for p in sys.argv[1:]]
    print(json.dumps(results, indent=2))
    if any((not r["read_ok"]) or (not r["valid_brep"]) or r["solids"] == 0 for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
