"""HKU-SH pitch (hku_sh_full/scene.xml + OBJs) -> public/assets/hku_field.glb for the page's three.js view.

NOTE: the raw scene (hku_sh_full: MuJoCo scene.xml, OBJ meshes, textures) is NOT distributed with this
repository; only the compiled public/assets/hku_field.glb is. This script documents how the GLB was made
and can be pointed at a scene with the same layout. Without hku_field.glb the page draws a plain pitch.

Placement: the HKU +x (screen) end is our goal end, field frame
x = 29.4 - x_hku, y = -y_hku, z up (render.js adds it under the MuJoCo-space group). Dropped: the full-size goal
at our end (our 2.8 m PVC goal stands on its line), physics proxies, the ball. Trees are instanced (one mesh,
31 nodes). Textures are re-encoded as JPEG (max 2048 px). Normals are not
written (the baked meshes are drawn unlit; render.js computes normals for the turf, which receives shadows).

  python -I web_demo/tools/build_hku_glb.py --src <dir with scene.xml + meshes>
"""
import argparse
import io
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

HOME = 29.4
SKIP = {"goal_screen"}


def quat_mat(q):
  w, x, y, z = q / np.linalg.norm(q)
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True, help="raw scene directory (scene.xml + OBJ/texture files; not distributed)")
  ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "public/assets/hku_field.glb"))
  a = ap.parse_args()
  src = Path(a.src)
  root = ET.parse(src / "scene.xml").getroot()
  asset = root.find("asset")
  mesh_file = {m.get("name"): m.get("file") for m in asset.iter("mesh")}
  tex_file = {t.get("name"): t.get("file") for t in asset.iter("texture") if t.get("type") == "2d"}
  mat = {m.get("name"): m for m in asset.iter("material")}
  field = np.eye(4)
  field[:3, :3] = np.diag((-1.0, -1.0, 1.0))
  field[0, 3] = HOME
  scene = trimesh.Scene()
  geoms, images = {}, {}
  for g in root.find("worldbody").iter("geom"):
    if g.get("type") != "mesh" or g.get("group") != "2":
      continue
    mname = g.get("mesh")
    if mname in SKIP:
      continue
    if mname not in geoms:
      tm = trimesh.load(src / mesh_file[mname], force="mesh", process=False)
      m = mat[g.get("material")]
      tname = m.get("texture")
      if tname:
        if tname not in images:
          im = Image.open(src / tex_file[tname]).convert("RGB")
          im.thumbnail((2048, 2048))
          buf = io.BytesIO()
          im.save(buf, "JPEG", quality=88)
          images[tname] = Image.open(io.BytesIO(buf.getvalue()))
        pbr = trimesh.visual.material.PBRMaterial(name=mname, baseColorTexture=images[tname], metallicFactor=0.0, roughnessFactor=1.0)
        tm.visual = trimesh.visual.TextureVisuals(uv=tm.visual.uv, material=pbr)
      else:
        rgba = [float(c) for c in (m.get("rgba") or "1 1 1 1").split()]
        tm.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
          name=mname, baseColorFactor=[int(255 * c) for c in rgba], metallicFactor=0.0, roughnessFactor=1.0))
      geoms[mname] = tm
    T = np.eye(4)
    T[:3, :3] = quat_mat(np.array([float(v) for v in (g.get("quat") or "1 0 0 0").split()]))
    T[:3, 3] = [float(v) for v in (g.get("pos") or "0 0 0").split()]
    scene.add_geometry(geoms[mname], geom_name=mname, node_name=g.get("name"), transform=field @ T)
  glb = trimesh.exchange.gltf.export_glb(scene, include_normals=False)
  Path(a.out).write_bytes(glb)
  print(f"{a.out}: {len(glb) / 1e6:.1f} MB, {len(geoms)} meshes, {len(scene.graph.nodes_geometry)} nodes")


if __name__ == "__main__":
  main()
