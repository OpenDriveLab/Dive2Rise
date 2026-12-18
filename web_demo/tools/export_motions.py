"""Export the reference-motion databases for the web demo.

getup_db.bin  the 6 BONES get-up clips (the clips the ``bones6_official_55k`` tracker was trained on)
walk_db.bin   the walk motion-matching database of the MM teacher (``supermimic_k1/mm_k1.py``:
              lafan_walk + its mirror + the stand clips), with the MM features computed by the
              original ``MMDB`` class (``w_traj=3, switch_margin=2``, as in
              the teacher setting used for the walk demo), so the JS port only has to do the search.

Both use the mjlab_research ``MotionLoader`` + ``ForwardKinematics`` of the SuperMimic K1 env,
i.e. exactly the reference the trackers saw in training.

Binary layout: a JSON header (``<db>.json``) lists the arrays (name, dtype, shape, byte offset)
inside the ``.bin`` blob.

  python web_demo/tools/export_motions.py [--walk-sets lafan_walk,lafan_walk_mirror,lafan_walk_stand]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
SMK = REPO / "supermimic_k1"
OUT = REPO / "web_demo/public/assets"
sys.path.insert(0, str(SMK))


def write_db(name: str, arrays: dict[str, np.ndarray], meta: dict) -> None:
  blob = bytearray()
  index = []
  for k, a in arrays.items():
    a = np.ascontiguousarray(a)
    while len(blob) % 8:
      blob.append(0)
    index.append({"name": k, "dtype": str(a.dtype), "shape": list(a.shape), "offset": len(blob)})
    blob += a.tobytes()
  (OUT / f"{name}.bin").write_bytes(bytes(blob))
  (OUT / f"{name}.json").write_text(json.dumps({"arrays": index, **meta}, indent=1))
  print(f"wrote {name}.bin: {len(blob) / 1e6:.1f} MB")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--walk-sets", default="lafan_walk,lafan_walk_mirror,lafan_walk_stand")
  ap.add_argument("--mm", default="w_traj=3,switch_margin=2")
  a = ap.parse_args()

  import k1_task
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.tasks.tracking.mdp.commands import MotionLoader
  from supermimic.scripts.train_utils import create_env

  from mm_k1 import FEET, SEL, MMCfg, MMDB

  cfg = load_env_cfg("SuperMimic-GenCoord-K1", play=True)
  cfg.commands["motion"].motion_file = k1_task.DEFAULT_MOTION
  env = create_env(cfg, 1, "cpu")
  cmd = env.unwrapped.command_manager.get_term("motion")
  fk = cmd.motion.fk
  names = tuple(k1_task.TRACKED_BODIES)
  print("fk joints:", fk.joint_names)

  # ---------------------------------------------------------------- get-up (bones6)
  files = sorted(glob.glob(str(SMK / "motions/bones6/*.npz")))
  m = MotionLoader(files, fk, device="cpu")
  T = m.time_step_total
  p, q, v, w = m.body_state(torch.arange(T))
  arrays = {
    "joint_pos": m.joint_pos.numpy().astype(np.float32),
    "joint_vel": m.joint_vel.numpy().astype(np.float32),
    "root_pos": m.root_pos_w.numpy().astype(np.float32),
    "root_quat": m.root_quat_w.numpy().astype(np.float32),
    "root_lin_vel": m.root_lin_vel_w.numpy().astype(np.float32),
    "root_ang_vel": m.root_ang_vel_w.numpy().astype(np.float32),
    "body_pos": p.numpy().astype(np.float32),     # (T, 14, 3) tracked bodies, world
    "body_quat": q.numpy().astype(np.float32),
    "motion_ends": m.motion_ends.numpy().astype(np.int32),
  }
  write_db("getup_db", arrays, {
    "clips": [Path(f).stem for f in files], "fps": 50, "body_names": list(names),
    "joint_names": list(fk.joint_names)})

  # ---------------------------------------------------------------- walk MM database
  files = []
  for s in a.walk_sets.split(","):
    files += sorted(glob.glob(str(SMK / f"motions/{s}/*.npz")))
  m = MotionLoader(files, fk, device="cpu")
  mmcfg = MMCfg(**{k: type(getattr(MMCfg, k))(v) for k, v in (kv.split("=") for kv in a.mm.split(",") if kv)})
  db = MMDB(m, names, mmcfg, "cpu")
  print("walk MM db:", json.dumps(db.stats()))
  ends = m.motion_ends.numpy()
  arrays = {
    # tracker goal window (fp16: < 2e-3 rad / 8e-3 rad/s quantisation, far below the noise the
    # tracker was trained with)
    "joint_pos": m.joint_pos.numpy().astype(np.float16),
    "joint_vel": m.joint_vel.numpy().astype(np.float16),
    "root_quat": m.root_quat_w.numpy().astype(np.float32),
    "root_z": m.root_pos_w[:, 2].numpy().astype(np.float32),  # only for the ghost view
    "yaw": db.yaw.numpy().astype(np.float32),
    # MM search
    "feat": db.feat.numpy().astype(np.float32),       # (T, 33) already scaled
    "scale": db.scale.numpy().astype(np.float32),     # (33,)
    "cand": db.cand.numpy().astype(np.int32),
    "clip": db.clip.numpy().astype(np.int32),
    "last": db.last.numpy().astype(np.int32),
    "has_future": db.has_future.numpy().astype(np.uint8),
    "motion_ends": ends.astype(np.int32),
  }
  stand0 = None
  for i, f in enumerate(files):
    if "lafan_walk_stand" in f:
      stand0 = int(0 if i == 0 else ends[i - 1])
      break
  write_db("walk_db", arrays, {
    "sets": a.walk_sets.split(","), "n_clips": len(files), "fps": 50, "fwd": db.fwd,
    "mm_cfg": {k: getattr(mmcfg, k) for k in mmcfg.__dataclass_fields__}, "stand_frame0": stand0,
    "sel_bodies": list(SEL), "feet": list(FEET), "pose_dim": db.pose_dim,
  })


if __name__ == "__main__":
  main()
