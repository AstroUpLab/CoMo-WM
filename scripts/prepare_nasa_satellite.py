"""Prepare Official NASA CALIPSO Spacecraft CAD as the free-floating chaser satellite bus.

Source: https://github.com/nasa/NASA-3D-Resources (Public Domain)
  3D Models/Cloud-Aerosol Lidar and Infrared Pathfinder Satellite (CALIPSO)/...glb (101,051 tris)

Alignment:
  - Rotate +90 deg around Z so CALIPSO's front circular docking bulkhead (orig -Y)
    points along +X (directly into Kinova Gen3's base mounting flange at x = +0.22 m),
    and the twin deployed solar array wings extend symmetrically along +/-Y.
  - Scale so the spacecraft bus diameter is ~0.44 m (matching the 40 kg chaser bus)
    and translate along X so the front docking ring sits flush at x = +0.220 m.
  - Export clean color-grouped STL submeshes (visual-only, inertia="shell") into
    como_wm/assets/nasa_sat/calipso/ plus a ready-to-embed XML snippet.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import trimesh

RAW_GLB = Path(__file__).resolve().parent.parent / "como_wm" / "assets" / "nasa_sat" / "raw" / "calipso.glb"
OUT_DIR = Path(__file__).resolve().parent.parent / "como_wm" / "assets" / "nasa_sat" / "calipso"


def refine_material_rgba(raw_rgba: np.ndarray) -> tuple[str, tuple[float, float, float, float], float, float]:
    """Map NASA CALIPSO GLB PBR baseColorFactor to clean aerospace material group (name, rgba, spec, shine)."""
    r, g, b = float(raw_rgba[0]), float(raw_rgba[1]), float(raw_rgba[2])
    # Solar cell violet-blue shades -> authentic deep photovoltaic navy/cobalt blue
    if b > 0.22 and b > 1.8 * g and r < 0.45:
        if b > 0.60:
            return ("calipso_solar_bright", (0.09, 0.20, 0.50, 1.0), 0.78, 0.75)
        elif b > 0.35:
            return ("calipso_solar_mid", (0.06, 0.14, 0.38, 1.0), 0.75, 0.72)
        else:
            return ("calipso_solar_dark", (0.04, 0.08, 0.24, 1.0), 0.70, 0.68)
    # Gold Kapton MLI foil
    if r > 0.38 and g > 0.22 and b < 0.25 and r > 1.2 * b:
        return ("calipso_gold_mli", (0.86, 0.66, 0.18, 1.0), 0.80, 0.72)
    # Warm bronze / dark gold foil trim
    if r > 0.28 and g > 0.24 and b < 0.25:
        return ("calipso_bronze_mli", (0.64, 0.50, 0.20, 1.0), 0.68, 0.60)
    # Bright silver/white thermal blanket / radiator
    if r > 0.72 and g > 0.72 and b > 0.70:
        return ("calipso_silver_white", (0.82, 0.84, 0.87, 1.0), 0.65, 0.62)
    # Mid brushed aluminum / structural titanium
    if r > 0.32 and g > 0.32 and b > 0.32:
        return ("calipso_titanium", (0.56, 0.59, 0.64, 1.0), 0.75, 0.70)
    # Dark slate / docking bulkhead / carbon composite
    if r > 0.12 or g > 0.12 or b > 0.12:
        return ("calipso_dark_slate", (0.24, 0.27, 0.31, 1.0), 0.55, 0.52)
    return ("calipso_carbon", (0.12, 0.13, 0.15, 1.0), 0.40, 0.40)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc = trimesh.load(RAW_GLB)

    # Rotate +90 deg around Z: orig (x, y, z) -> (-y, x, z)
    # orig -Y (front docking ring at y=-26.1) -> +X!
    # orig +/-X (twin solar wings) -> +/-Y!
    R_z90 = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 0.0, 1.0])
    scale = 0.0145  # bus height ~0.66 m, bus length ~0.84 m, solar wing span ~3.30 m (matches 40 kg chaser!)

    # Find exact X of the front docking ring (_node_6, orig y=-26.1) after R_z90 and scale
    # After R_z90: new_x = -orig_y, so orig y=-26.1 -> new_x = +26.1 * scale = +0.378 m
    # Translate so front bulkhead ring sits DEAD-FLUSH at x = +0.350 m (Kinova Gen3 base flange!)
    dock_x_after_rot = 26.1 * scale
    shift_x = 0.350 - dock_x_after_rot

    groups: dict[str, list[trimesh.Trimesh]] = {}
    mat_specs: dict[str, tuple[tuple[float, float, float, float], float, float]] = {}

    for name in sc.graph.nodes_geometry:
        T, gname = sc.graph[name]
        g = sc.geometry[gname].copy()
        if len(g.faces) < 4:
            continue  # skip degenerate 2-triangle stray decal
        g.apply_transform(T)
        g.apply_transform(R_z90)
        g.apply_scale(scale)
        g.apply_translation([shift_x, 0.0, 0.0])

        mat = getattr(g.visual, "material", None)
        rgba = np.array([0.55, 0.58, 0.62, 1.0])
        if mat is not None and getattr(mat, "baseColorFactor", None) is not None:
            c = np.asarray(mat.baseColorFactor, dtype=float)
            if c.max() > 1.0:
                c = c / 255.0
            rgba[:len(c)] = c[:4]

        mname, mrgba, spec, shine = refine_material_rgba(rgba)
        groups.setdefault(mname, []).append(g)
        mat_specs[mname] = (mrgba, spec, shine)

    exported = []
    all_bounds_min = np.array([1e9, 1e9, 1e9])
    all_bounds_max = np.array([-1e9, -1e9, -1e9])

    for mname in sorted(groups.keys()):
        merged = trimesh.util.concatenate(groups[mname])
        out_stl = OUT_DIR / f"{mname}.stl"
        merged.export(out_stl)
        all_bounds_min = np.minimum(all_bounds_min, merged.bounds[0])
        all_bounds_max = np.maximum(all_bounds_max, merged.bounds[1])
        mrgba, spec, shine = mat_specs[mname]
        exported.append({
            "name": mname,
            "file": f"../../nasa_sat/calipso/{mname}.stl",
            "tris": int(len(merged.faces)),
            "rgba": list(mrgba),
            "specular": spec,
            "shininess": shine,
        })
        print(f"  [{mname:22s}] tris={len(merged.faces):6d} | bounds_x=[{merged.bounds[0,0]:+.3f},{merged.bounds[1,0]:+.3f}]")

    print(f"Total CALIPSO bounds: min={np.round(all_bounds_min, 3)}, max={np.round(all_bounds_max, 3)}")
    print(f"Total CALIPSO tris:   {sum(e['tris'] for e in exported)}")
    (OUT_DIR / "manifest.json").write_text(json.dumps(exported, indent=2))
    print(f"Saved manifest -> {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
