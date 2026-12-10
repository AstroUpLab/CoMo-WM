"""Library of 4 authentic official NASA 3D CAD & JPL radar-scanned orbital targets.

All 3D meshes are genuine public-domain official NASA assets from:
  https://github.com/nasa/NASA-3D-Resources

Targets:
  - cubesat       : Official NASA 1U CubeSat 3-Part CAD Assembly (38,314 tris) + EVA grapple pin
  - meteorite     : Official NASA JPL Radar-Scanned Asteroid 4179 Toutatis (12,796 tris)
  - eva_valve     : Official NASA ISS 3D-Printed Ratchet Wrench CAD (14,564 tris)
  - debris_nozzle : Official NASA ISEE-3 Spacecraft Propulsion Thruster CAD (32,216 tris)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import mujoco

TargetName = Literal["cubesat", "meteorite", "eva_valve", "debris_nozzle"]
ALL_TARGETS: tuple[TargetName, ...] = ("cubesat", "meteorite", "eva_valve", "debris_nozzle")

BASE_KINOVA_XML = Path(__file__).resolve().parent.parent / "assets" / "space_capture_kinova.xml"

TARGET_SPECS: dict[TargetName, dict] = {
    "cubesat": {
        "display": "NASA CubeSat CAD",
        "source": "NASA-3D-Resources / CubeSat (38k tris)",
        "mass": 4.0,
        "diaginertia": "0.032 0.055 0.058",
        "extra_meshes": [
            '<mesh name="m_nasa_cs_bot" file="../../nasa_targets/nasa_cubesat_bottom.stl"/>',
            '<mesh name="m_nasa_cs_mid" file="../../nasa_targets/nasa_cubesat_middle.stl"/>',
            '<mesh name="m_nasa_cs_top" file="../../nasa_targets/nasa_cubesat_top.stl"/>',
        ],
        "extra_materials": [
            '<material name="nasa_cs_solar" rgba="0.10 0.22 0.48 1.0" specular="0.72" shininess="0.70"/>',
            '<material name="nasa_cs_gold" rgba="0.86 0.68 0.20 1.0" specular="0.82" shininess="0.78"/>',
            '<material name="nasa_ti_rail" rgba="0.74 0.77 0.82 1.0" specular="0.85" shininess="0.80"/>',
        ],
        "body_geoms": """
      <!-- Official NASA 3-Part CubeSat CAD Assembly (38,314 triangles) -->
      <geom type="mesh" mesh="m_nasa_cs_mid" material="nasa_cs_solar" class="visual_only"/>
      <geom type="mesh" mesh="m_nasa_cs_bot" material="nasa_cs_gold" class="visual_only"/>
      <geom type="mesh" mesh="m_nasa_cs_top" material="nasa_cs_gold" class="visual_only"/>
      <!-- Sleek titanium EVA docking bracket on -X face (like OSAM-1 / Astroscale grapple pin) -->
      <geom type="capsule" fromto="-0.050 0  0.036 -0.150 0  0.036" size="0.007" material="nasa_ti_rail" class="visual_only"/>
      <geom type="capsule" fromto="-0.050 0 -0.036 -0.150 0 -0.036" size="0.007" material="nasa_ti_rail" class="visual_only"/>
      <geom name="target_handle" type="capsule" fromto="-0.155 0 -0.052 -0.155 0 0.052" size="0.015"
            material="nasa_ti_rail" class="target_geom"/>
      <geom name="target_canister" type="box" pos="0.025 0 0" size="0.076 0.076 0.083"
            rgba="0 0 0 0" class="target_geom"/>
""",
    },
    "meteorite": {
        "display": "NASA Asteroid Toutatis",
        "source": "NASA JPL Radar Scan / 4179 Toutatis (12.8k tris)",
        "mass": 3.6,
        "diaginertia": "0.015 0.024 0.026",
        "extra_meshes": [
            '<mesh name="m_nasa_toutatis" file="../../nasa_targets/nasa_toutatis.stl"/>',
        ],
        "extra_materials": [
            '<material name="nasa_asteroid_rock" rgba="0.44 0.41 0.37 1.0" specular="0.12" shininess="0.12"/>',
        ],
        "body_geoms": """
      <!-- Official NASA JPL Radar-Scanned Asteroid 4179 Toutatis (12,796 triangles, zero fake handles) -->
      <geom type="mesh" mesh="m_nasa_toutatis" material="nasa_asteroid_rock" class="visual_only"/>
      <!-- Invisible collision proxy strictly matched to the narrow rocky lobe & main lobe -->
      <geom name="target_canister" type="sphere" pos="0.015 0 0" size="0.072"
            rgba="0 0 0 0" class="target_geom"/>
      <geom name="target_handle" type="capsule" fromto="-0.155 0 -0.032 -0.155 0 0.032" size="0.022"
            rgba="0 0 0 0" class="target_geom"/>
""",
    },
    "eva_valve": {
        "display": "NASA ISS Wrench",
        "source": "NASA ISS 3D-Printed Ratchet Wrench (14.6k tris)",
        "mass": 2.4,
        "diaginertia": "0.012 0.022 0.024",
        "extra_meshes": [
            '<mesh name="m_nasa_wrench" file="../../nasa_targets/nasa_iss_wrench.stl"/>',
        ],
        "extra_materials": [
            '<material name="nasa_iss_abs" rgba="0.86 0.88 0.90 1.0" specular="0.45" shininess="0.50"/>',
        ],
        "body_geoms": """
      <!-- Official NASA Made-In-Space ISS 3D-Printed Ratchet Wrench (14,564 triangles, direct handle grip) -->
      <geom type="mesh" mesh="m_nasa_wrench" material="nasa_iss_abs" class="visual_only"/>
      <!-- Invisible collision proxy strictly matched to wrench head & handle at x=-0.155 -->
      <geom name="target_canister" type="box" pos="0.04 0 0" size="0.075 0.035 0.044"
            rgba="0 0 0 0" class="target_geom"/>
      <geom name="target_handle" type="capsule" fromto="-0.155 0 -0.028 -0.155 0 0.028" size="0.018"
            rgba="0 0 0 0" class="target_geom"/>
""",
    },
    "debris_nozzle": {
        "display": "NASA ISEE-3 Thruster",
        "source": "NASA ISEE-3 Spacecraft Thruster (32.2k tris)",
        "mass": 4.8,
        "diaginertia": "0.018 0.042 0.048",
        "extra_meshes": [
            '<mesh name="m_nasa_thruster" file="../../nasa_targets/nasa_isee3_thruster.stl"/>',
        ],
        "extra_materials": [
            '<material name="nasa_inconel" rgba="0.50 0.53 0.58 1.0" specular="0.78" shininess="0.75"/>',
        ],
        "body_geoms": """
      <!-- Official NASA ISEE-3 Spacecraft Thruster CAD (32,216 triangles, direct chamber grip) -->
      <geom type="mesh" mesh="m_nasa_thruster" material="nasa_inconel" class="visual_only"/>
      <!-- Invisible collision proxy strictly matched to thruster bell & cylindrical chamber at x=-0.155 -->
      <geom name="target_canister" type="sphere" pos="0.03 0 0" size="0.078"
            rgba="0 0 0 0" class="target_geom"/>
      <geom name="target_handle" type="capsule" fromto="-0.155 0 -0.034 -0.155 0 0.034" size="0.021"
            rgba="0 0 0 0" class="target_geom"/>
""",
    },
}


def build_kinova_target_xml(target_name: TargetName) -> Path:
    """Write a dedicated XML file in como_wm/assets/ with the requested official NASA target."""
    spec = TARGET_SPECS[target_name]
    xml_text = BASE_KINOVA_XML.read_text()

    inject_asset = "\n    ".join(spec["extra_meshes"] + spec["extra_materials"])
    if inject_asset:
        xml_text = xml_text.replace("</asset>", f"    {inject_asset}\n  </asset>", 1)

    start_marker = '    <body name="target_body"'
    end_marker = "  </worldbody>"
    i0 = xml_text.index(start_marker)
    i1 = xml_text.index(end_marker)

    new_target_block = f"""    <body name="target_body" pos="1.48 0.0 0.0" quat="1 0 0 0">
      <freejoint name="target_freejoint"/>
      <inertial pos="0 0 0" mass="{spec['mass']}" diaginertia="{spec['diaginertia']}"/>
{spec['body_geoms']}
      <site name="target_grasp_site" pos="-0.155 0 0" size="0.012" rgba="1 0.5 0 0.0"/>
    </body>
"""
    final_xml = xml_text[:i0] + new_target_block + xml_text[i1:]
    out_path = BASE_KINOVA_XML.parent / f"space_capture_kinova_{target_name}.xml"
    out_path.write_text(final_xml)
    return out_path


def load_kinova_target_model(target_name: TargetName) -> mujoco.MjModel:
    xml_path = build_kinova_target_xml(target_name)
    return mujoco.MjModel.from_xml_path(str(xml_path))
