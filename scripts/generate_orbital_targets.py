"""Generate high-resolution watertight 3D STL meshes for realistic orbital manipulation targets.

Creates meshes in como_wm/assets/targets/:
  1. meteorite.stl       : Cratered rocky chondrite asteroid / meteorite fragment with graspable ridge
  2. thruster_bell.stl   : Bell-shaped rocket nozzle / upper-stage debris fragment
  3. hex_flange.stl      : Machined hexagonal aerospace refueling valve flange
  4. cubesat_frame.stl   : Slotted 3U CubeSat rail chassis (combined with solar/antenna details in MJCF)
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def write_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray):
    """Write a watertight binary STL file from (V, 3) float32 vertices and (F, 3) int32 triangle indices."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-12)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        header = b"CoMo-WM Procedural Orbital Target STL".ljust(80, b"\x00")
        f.write(header)
        f.write(struct.pack("<I", len(faces)))
        for i in range(len(faces)):
            f.write(
                struct.pack(
                    "<12fH",
                    float(normals[i, 0]), float(normals[i, 1]), float(normals[i, 2]),
                    float(v0[i, 0]), float(v0[i, 1]), float(v0[i, 2]),
                    float(v1[i, 0]), float(v1[i, 1]), float(v1[i, 2]),
                    float(v2[i, 0]), float(v2[i, 1]), float(v2[i, 2]),
                    0,
                )
            )


def _icosphere(subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean subdivided icosphere."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=-1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )

    for _ in range(subdivisions):
        edge_map: dict[tuple[int, int], int] = {}
        new_verts = list(verts)
        new_faces = []

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in edge_map:
                v = 0.5 * (new_verts[a] + new_verts[b])
                v /= np.linalg.norm(v)
                edge_map[key] = len(new_verts)
                new_verts.append(v)
            return edge_map[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)
    return verts, faces


def make_meteorite_stl(out_path: Path):
    """Sculpt a sharp, jagged, deeply cratered rocky chondrite meteorite with an integrated pinchable rock ridge."""
    dirs, faces = _icosphere(subdivisions=3)  # 642 verts, 1280 faceted rock tris
    rng = np.random.default_rng(2029)

    # Sharp multi-octave rocky planes (abs-folded waves create crisp angular stone facets!)
    r = np.ones(len(dirs), dtype=np.float64)
    for freq, amp, n_waves in [(2.2, 0.22, 6), (4.5, 0.16, 8), (8.5, 0.10, 10), (14.0, 0.055, 8)]:
        axes = rng.normal(size=(n_waves, 3))
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        phases = rng.uniform(0, 2 * np.pi, size=n_waves)
        for a, ph in zip(axes, phases):
            # Sharp ridge/crevice folding for authentic fractured meteorite rock look
            r += amp * (np.abs(np.sin(freq * (dirs @ a) + ph)) - 0.5) / (n_waves * 0.45)

    # Carve 10 distinct deep impact craters with crisp raised rims
    crater_dirs = rng.normal(size=(10, 3))
    crater_dirs /= np.linalg.norm(crater_dirs, axis=-1, keepdims=True)
    crater_radii = rng.uniform(0.24, 0.46, size=10)
    crater_depths = rng.uniform(0.16, 0.28, size=10)
    for cd, cr, depth in zip(crater_dirs, crater_radii, crater_depths):
        ang = np.arccos(np.clip(dirs @ cd, -1.0, 1.0))
        bowl = np.where(ang < cr, -depth * (1.0 - (ang / cr) ** 2), 0.0)
        rim = np.where(
            (ang >= cr * 0.85) & (ang < cr * 1.30),
            0.35 * depth * np.sin(np.pi * (ang - 0.85 * cr) / (0.45 * cr)),
            0.0,
        )
        r += bowl + rim

    r = np.clip(r, 0.55, 1.45)
    verts = dirs * r[:, None]
    verts[:, 0] *= 0.145
    verts[:, 1] *= 0.105
    verts[:, 2] *= 0.115

    # Taper the -X end into a natural pinchable rocky neck/ridge around x = -0.155
    nose_mask = np.clip((-verts[:, 0] - 0.045) / 0.095, 0.0, 1.0)
    verts[:, 1] *= 1.0 - 0.74 * nose_mask
    verts[:, 2] *= 1.0 - 0.28 * nose_mask
    verts[:, 0] -= 0.018

    # Duplicate vertices per face so MuJoCo renders crisp angular flat rock facets (not smooth plastic!)
    flat_verts = verts[faces.reshape(-1)].astype(np.float32)
    flat_faces = np.arange(len(flat_verts), dtype=np.int32).reshape(-1, 3)
    write_binary_stl(out_path, flat_verts, flat_faces)
    print(f"Generated faceted {out_path.name}: {len(flat_verts)} verts, {len(flat_faces)} tris")


def make_thruster_bell_stl(out_path: Path):
    """Generate a parabolic rocket engine nozzle bell (surface of revolution along +X)."""
    n_u, n_v = 20, 32
    xs = np.linspace(-0.08, 0.14, n_u)
    # Converging-diverging rocket nozzle profile (throat at x=-0.04, wide bell exit at x=+0.14)
    radii = 0.036 + 0.095 * np.maximum((xs + 0.04) / 0.18, 0.0) ** 0.72 + 0.018 * np.maximum((-0.04 - xs) / 0.04, 0.0) ** 1.2
    thickness = 0.008

    angles = np.linspace(0, 2 * np.pi, n_v, endpoint=False)
    verts = []
    # Outer wall rings (0..n_u-1) + Inner wall rings (n_u..2*n_u-1)
    for x, rad in zip(xs, radii):
        for th in angles:
            verts.append([x, rad * np.cos(th), rad * np.sin(th)])
    for x, rad in zip(xs, radii):
        ir = max(rad - thickness, 0.015)
        for th in angles:
            verts.append([x, ir * np.cos(th), ir * np.sin(th)])
    verts = np.asarray(verts, dtype=np.float32)

    faces = []
    # Outer surface
    for i in range(n_u - 1):
        for j in range(n_v):
            jn = (j + 1) % n_v
            a, b = i * n_v + j, i * n_v + jn
            c, d = (i + 1) * n_v + jn, (i + 1) * n_v + j
            faces.extend([[a, b, c], [a, c, d]])
    # Inner surface (reversed winding)
    off = n_u * n_v
    for i in range(n_u - 1):
        for j in range(n_v):
            jn = (j + 1) % n_v
            a, b = off + i * n_v + j, off + i * n_v + jn
            c, d = off + (i + 1) * n_v + jn, off + (i + 1) * n_v + j
            faces.extend([[a, c, b], [a, d, c]])
    # Front & back lip caps
    for j in range(n_v):
        jn = (j + 1) % n_v
        # Back cap (i=0)
        faces.extend([[j, off + j, off + jn], [j, off + jn, jn]])
        # Front bell rim (i=n_u-1)
        o0 = (n_u - 1) * n_v
        i0 = off + (n_u - 1) * n_v
        faces.extend([[o0 + j, o0 + jn, i0 + jn], [o0 + j, i0 + jn, i0 + j]])

    write_binary_stl(out_path, verts, np.asarray(faces, dtype=np.int32))
    print(f"Generated {out_path.name}: {len(verts)} verts, {len(faces)} tris")


def make_hex_flange_stl(out_path: Path):
    """Generate a machined hexagonal spacecraft refueling flange / nut collar along X."""
    n_sides = 6
    angles = np.linspace(0, 2 * np.pi, n_sides, endpoint=False)
    r_out = 0.088
    x0, x1 = -0.028, 0.028
    verts = [[x0, 0.0, 0.0], [x1, 0.0, 0.0]]  # center caps 0, 1
    for th in angles:
        verts.append([x0, r_out * np.cos(th), r_out * np.sin(th)])
    for th in angles:
        verts.append([x1, r_out * np.cos(th), r_out * np.sin(th)])
    verts = np.asarray(verts, dtype=np.float32)

    faces = []
    for j in range(n_sides):
        jn = (j + 1) % n_sides
        b0, b1 = 2 + j, 2 + jn
        f0, f1 = 2 + n_sides + j, 2 + n_sides + jn
        faces.append([0, b1, b0])
        faces.append([1, f0, f1])
        faces.extend([[b0, b1, f1], [b0, f1, f0]])

    write_binary_stl(out_path, verts, np.asarray(faces, dtype=np.int32))
    print(f"Generated {out_path.name}: {len(verts)} verts, {len(faces)} tris")


def main():
    out_dir = Path(__file__).resolve().parent.parent / "como_wm" / "assets" / "targets"
    make_meteorite_stl(out_dir / "meteorite.stl")
    make_thruster_bell_stl(out_dir / "thruster_bell.stl")
    make_hex_flange_stl(out_dir / "hex_flange.stl")


if __name__ == "__main__":
    main()
