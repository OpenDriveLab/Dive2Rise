#!/usr/bin/env python3
"""Retarget every human source to K1 with the v2 solver.

  python run.py [--lib fapesp,100style,lafan1,gvhmr] [--only NAME] [--device cuda|cpu]

Reads the raw human data from $K1_RAW_DATA (default <repo>/retarget_source_data, layout in
README.md) and writes $K1_MOTION_ROOT/<lib>/<name>.npz (default retarget_v2/out; fps,
joint_names [MJCF order], joint_pos, root_pos, root_quat_wxyz, human_kp [scaled], contact, ...)
plus <name>.json (report). These are the AMP reference libraries of the save task.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from k1_model import K1
from solve import retarget
from sources import (FAPESP_DIR, RAW, Human, load_bvh, load_fapesp, load_gvhmr, resample)

OUT = Path(os.environ.get("K1_MOTION_ROOT", Path(__file__).resolve().parent / "out")).expanduser()
STYLE_DIR = RAW / "100style"
LAFAN_DIR = RAW / "lafan1"
GV_DIR = RAW / "gvhmr"

# GVHMR frame rate: the cuts are 24 fps video. Slow-motion replays: speed factor estimated
# from the ratio of joint angular speeds to the real-time clip of the same save (GVHMR's
# global height is not ballistic, so no gravity fit). jump replay 2.8x (6 s replay of a
# ~2 s event agrees); "hug" replay only ~1.1x -> label probably wrong, flagged.
GVHMR_JOBS = [
  # "jump_right" in the video title is the screen side: the keeper dives to their own LEFT
  # (same handedness convention as the old GMR pipeline, checked on step_and_dive/jump).
  (GV_DIR / "jump_right_save", "jump_right_save", 24.0,
   {"side": "left", "note": "video title 'right' = screen side; keeper dives to own left"}),
  (GV_DIR / "jump_right_save_replay", "jump_right_save_replay", 24.0 * 2.8,
   {"side": "left", "slowmo_factor": 2.8, "note": "video title 'right' = screen side; keeper dives to own left"}),
  (GV_DIR / "fall_hug_left", "fall_hug_left", 24.0, {"side": "left"}),
  (GV_DIR / "fall_hug_left_replay", "fall_hug_left_replay", 24.0 * 1.13,
   {"side": "left", "slowmo_factor": 1.13, "note": "slow-mo factor uncertain; frames 0-4 are a different shot (cut)",
    "start": 5}),
  (GV_DIR / "step_and_dive", "step_and_dive", 30.0, {"side": "right"}),
  (GV_DIR / "step_and_jump", "step_and_jump", 30.0, {"side": "left"}),
]


def style_jobs(seconds: float = 8.0):
  cuts = {}
  with open(STYLE_DIR / "Frame_Cuts.csv") as f:
    for row in csv.DictReader(f):
      cuts[row["STYLE_NAME"]] = row
  jobs = []
  for bvh in sorted(STYLE_DIR.glob("*.bvh")):
    style, kind = bvh.stem.rsplit("_", 1)
    start = int(cuts[style][f"{kind}_START"]) - 1
    stop = min(int(cuts[style][f"{kind}_STOP"]), start + int(seconds * 60))
    jobs.append((bvh, bvh.stem, start, stop))
  return jobs


def load_jobs(libs, only):
  jobs = []
  if "fapesp" in libs:
    for f in sorted(FAPESP_DIR.glob("*.3d")):
      jobs.append(("fapesp", f.stem, lambda f=f: load_fapesp(f)))
  if "100style" in libs:
    for bvh, name, a, b in style_jobs():
      jobs.append(("100style", name, lambda bvh=bvh, name=name, a=a, b=b: load_bvh(bvh, "100style", name, a, b, 2)))
  if "lafan1" in libs:
    bvh = LAFAN_DIR / "walk3_subject5.bvh"
    jobs.append(("lafan1", "walk3_subject5_crossover", lambda: load_bvh(
      bvh, "lafan1", "walk3_subject5_crossover", 2070, 2310, 1, {"note": "crossover steps"})))
  if "gvhmr" in libs:
    for d, name, fps, meta in GVHMR_JOBS:
      jobs.append(("gvhmr", name, lambda d=d, name=name, fps=fps, meta=meta: load_gvhmr(
        d / "hmr4d_results.pt", name, fps, meta, start=meta.get("start", 0))))
  if only:
    jobs = [j for j in jobs if j[1] in only]
  return jobs


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--lib", default="fapesp,100style,lafan1,gvhmr")
  ap.add_argument("--only", default="")
  ap.add_argument("--iters", type=int, default=1500)
  ap.add_argument("--device", default="cuda")
  args = ap.parse_args()
  k1 = K1(args.device)
  for lib, name, load in load_jobs(args.lib.split(","), [s for s in args.only.split(",") if s]):
    t0 = time.time()
    h: Human = load()
    if lib in ("100style",):
      h = resample(h, 30.0)
    r = retarget(h, k1, iters=args.iters)
    out = OUT / lib
    out.mkdir(parents=True, exist_ok=True)
    rep = {"lib": lib, "name": name, "fps": h.fps, "frames": h.T, "scale": r["scale"], "meta": h.meta,
           "loss": r["loss"], "seg_err_deg": r["seg_err_deg"], "runtime_s": round(time.time() - t0, 1)}
    np.savez_compressed(out / f"{name}.npz", **{k: v for k, v in r.items() if isinstance(v, np.ndarray)},
                        fps=np.float32(h.fps), meta=json.dumps(rep))
    (out / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"{lib}/{name}: T={h.T} fps={h.fps:.1f} seg_err_mean={np.mean(list(r['seg_err_deg'].values())):.1f} deg "
          f"({rep['runtime_s']} s)", flush=True)


if __name__ == "__main__":
  main()
