# retarget_v2: human motion → Booster K1 (training data builders)

Everything here turns third-party human motion data into K1 motion clips used for training:

| output | used by | built with |
|---|---|---|
| AMP reference libraries `out/{fapesp,gvhmr,100style,lafan1}/*.npz` | style reward of the save tasks (`k1_goalkeeper_mjlab`) | `run.py` (whole-trajectory IK in this directory) |
| get-up clips `out/getup/bones/bones_0*_50hz.npz` → `supermimic_k1/motions/bones6/` | get-up teacher / student (`supermimic_k1`) | GMR retarget of BONES-SEED → `import_bones_getup.py` → `convert_motion.py` |
| walk segments `out/lafan_walk_seg/*.npz` → `supermimic_k1/motions/lafan_walk/` | walk tracker of the web demo | GMR retarget of LAFAN1 → `import_lafan_walk.py` → `segment_lafan_walk.py` → `convert_motion.py` |

None of the datasets or their derived clips are redistributed here. The steps below rebuild them.
Our runs of the BONES-SEED and LAFAN-walk steps reproduce the training clips bit for bit (up to
float32 rounding, ≤ 1e-9).

## Getting the data

Commands run from `retarget_v2/` with the Python environment of
[`k1_goalkeeper_mjlab`](../k1_goalkeeper_mjlab/README.md#install) (numpy, torch, mujoco).
Paths can be overridden: raw human data `K1_RAW_DATA` (default `<repo>/retarget_source_data`),
retargeted AMP libraries `K1_MOTION_ROOT` (default `retarget_v2/out`; the training code reads the
same variable).

### 1. AMP reference libraries (save policy)

Expected raw layout:

```text
$K1_RAW_DATA/
├─ fapesp/      A02E.3d A06E.3d A11D.3d A19E.3d H03E.3d H12D.3d K10D.3d K16E.3d L11E.3d L14D.3d M07D.3d
│               M16E.3d N01D.3d N04E.3d N05D.3d O03D.3d O04D.3d O05E.3d O08D.3d O11D.3d O12E.3d V03E.3d V13D.3d
├─ 100style/    {CrossOver_SR,CrossOver_SW,CrossOver_TR1,Crouched_ID,Crouched_SR,Crouched_SW,Crouched_TR1,
│               OnToesCrouched_ID,OnToesCrouched_SR,OnToesCrouched_SW,OnToesCrouched_TR1,SlideFeet_ID,
│               SlideFeet_SR,SlideFeet_SW,SlideFeet_TR1,StartStop_ID,StartStop_SR,StartStop_SW,StartStop_TR1}.bvh
│               Frame_Cuts.csv
├─ lafan1/      walk3_subject5.bvh
└─ gvhmr/       {jump_right_save,jump_right_save_replay,fall_hug_left,fall_hug_left_replay,
                step_and_dive,step_and_jump}/hmr4d_results.pt
```

| dataset | where to get it | licence (check before use) | what to copy |
|---|---|---|---|
| **FAPESP goalkeeper penalty dives** (Monteiro et al., *Sci. Rep.* 2024; FAPESP grant 2020/14845-6) | GitHub [rafaellmmonteiro/FAPESP_2020-14845-6-Instructional_video_goalkeeper](https://github.com/rafaellmmonteiro/FAPESP_2020-14845-6-Instructional_video_goalkeeper), also on [Figshare](https://figshare.com/articles/dataset/Data_Kinematic_analysis_of_soccer_goalkeeper_s_diving_save_in_penalty_effect_of_instructional_video_and_laterality_on_performance/23507793) | see the repository / Figshare record | the 23 listed `.3d` files from its `working3d` directory (OpenPose BODY_25 3D, 120 Hz; `D` = dive to the right, `E` = to the left) |
| **100STYLE** (Mason et al. 2022) | [ianxmason.com/100style](https://www.ianxmason.com/100style/) (Zenodo) | CC BY 4.0 | the 19 listed BVH files (60 fps) and `Frame_Cuts.csv`; each clip is cut to the first 8 s after its Frame_Cuts start |
| **LAFAN1** (Harvey et al. 2020) | [ubisoft/ubisoft-laforge-animation-dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | CC BY-NC-ND 4.0 (non-commercial) | `walk3_subject5.bvh` (frames 2070–2310, cross-over steps) |
| **GVHMR goalkeeper dives** | not distributed: run [GVHMR](https://github.com/zju3dv/GVHMR) on your own goalkeeper video cuts (one cut per directory; 24 fps cuts for the first four, 30 fps for `step_and_*`; slow-motion factors and dive sides are in `run.py: GVHMR_JOBS`) | depends on your videos | `hmr4d_results.pt` per cut |

```bash
python run.py                                    # all libraries (GPU; ~25 min when run as 3 parallel --lib processes)
python run.py --lib fapesp,100style,lafan1       # without the video clips
python run.py --lib fapesp --only A02E,N05D --device cpu
```

Output per clip: `out/<lib>/<name>.npz` (`fps`, `joint_names` in MJCF order, `joint_pos`,
`root_pos`, `root_quat_wxyz`, `human_kp` scaled by leg length, `contact` for left toe / left heel
/ right toe / right heel, `meta`) and `<name>.json` (fit report). The save tasks use all four
libraries (weights in `k1_goalkeeper_mjlab/.../k1/arms.py`). The IK is a numerical optimisation,
so a rebuilt library matches ours closely but not bit for bit. Without the GVHMR clips, remove
`v2gvhmr` from `V2_LOCO` / `STEP_CLIPS` in `arms.py` (a different recipe).

### 2. BONES-SEED get-up clips (get-up teacher and student)

1. Obtain **BONES-SEED** (Bones Studio's motion-capture dataset, SOMA skeleton BVH at 120 Hz)
   from its official distribution and accept its licence. The six clips are
   `stand_up_lying_stomach_R_002__A474`, `stand_up_lying_stomach_R_002__A475`,
   `stand_up_lying_R_002__A472`, `stand_up_lying_stomach_R_002__A473`,
   `stand_up_lying_R_002__A475`, `stand_up_lying_stomach_R_002__A472` (in this order: files
   `01_…` to `06_…`).
2. Retarget them to K1 with [GMR](https://github.com/YanjieZe/GMR) (General Motion Retargeting)
   using a SOMA → K1 mapping (body correspondences and weights from GMR's SMPL-X → K1 table),
   ground correction off, 30 Hz output (every 4th source frame), followed by a per-frame contact
   refinement (all mesh vertices at z ≥ 0, joints inside limits, hands / knees / feet that touch
   the floor in the human pulled to the floor). Save one file per clip:
   `motions/NN_<clip>.npz` with `qpos` (T, 29) = free root `[x y z qw qx qy qz]` (z up, wxyz) +
   22 hinge angles in GMR `K1_serial.xml` order, `timestamps` (s) and `joint_names`.
3. Convert:

```bash
python import_bones_getup.py <package>/motions out/getup/bones       # 50 Hz, re-grounded on K1_22dof.xml
python ../supermimic_k1/convert_motion.py ../supermimic_k1/motions/bones6 out/getup/bones/bones_0*_50hz.npz
```

`import_bones_getup.py` re-grounds every frame because GMR's `K1_serial.xml` has 1.5 cm shorter
legs than `K1_22dof.xml` (the feet would end ~2.7 cm under the floor).

### 3. LAFAN1 walk clips (walk tracker of the web demo)

1. Download **LAFAN1** (link above, CC BY-NC-ND 4.0) and retarget these 12 BVH files to K1 with
   GMR (its LAFAN1 BVH → robot pipeline, robot `booster_k1`, 30 Hz):
   `walk1_subject{1,2,5}`, `walk2_subject{1,3,4}`, `walk3_subject{1,2,3,4,5}`, `walk4_subject1`.
   Save `lafan_<clip>.npz` (`qpos` (T, 29), `timestamps`) into one directory together with a
   `qpos_layout.json` that lists the joints (`{"nq": 29, "joints": [{"joint": name, "type":
   "free"|"hinge", "qpos_start": i}, ...]}`).
2. Convert, cut into the 119 training segments of 20 s, and convert to the SuperMimic format:

```bash
python import_lafan_walk.py <package_dir> out/lafan_walk
python segment_lafan_walk.py out/lafan_walk out/lafan_walk_seg
python ../supermimic_k1/convert_motion.py ../supermimic_k1/motions/lafan_walk out/lafan_walk_seg/*.npz
python ../supermimic_k1/make_mirror_clips.py ../supermimic_k1/motions/lafan_walk ../supermimic_k1/motions/lafan_walk_mirror
python ../supermimic_k1/make_stand_clips.py
```

## Files

| file | what |
|---|---|
| `k1_model.py` | differentiable K1 forward kinematics in torch, built from `K1_22dof.xml` (matches MuJoCo to 1e-16); keypoint map, sole corners, ground probes, self-collision spheres |
| `sources.py` | sources → canonical keypoints (z up, right-handed, metres): FAPESP BODY_25, BVH (100STYLE / LAFAN1), GVHMR (SMPL) |
| `solve.py` | whole-trajectory IK |
| `run.py` | batch retarget of the AMP libraries |
| `export_mjlab_motion.py` | root pose + joints → 50 Hz mjlab tracking npz with all K1 bodies by FK (optional per-frame re-grounding) |
| `import_bones_getup.py`, `import_lafan_walk.py`, `segment_lafan_walk.py` | GMR packages → training clips |

## How the IK retarget works (`run.py`)

* **Variables:** the whole trajectory at once: root position, root orientation (6D), 22 joint
  angles mapped through a sigmoid into the joint limits with a 2 % margin (hard limits); the two
  head joints stay at 0.
* **Segment directions:** torso up, hip line, shoulder line, thighs, shanks, feet, upper arms,
  forearms. K1's proportions differ a lot from a human's (relative forearm length about 1/3), so
  only directions are matched, not positions.
* **Root:** K1's pelvis follows the human pelvis, scaled by the leg-length ratio (~0.52).
* **Contacts:** when a human toe or heel is on the ground (height < 5 cm and speed < 0.6 m/s),
  the matching K1 sole corner must stay on the floor without sliding.
* **Ground:** no corner of any collision box (160 probes) below the floor.
* **Self-collision:** forearms vs legs and trunk, left vs right foot, left vs right shank (spheres).
* **Velocity limits:** legs 80 % of the actuator limit, arms 15 rad/s. The limit avoids the
  singularity near 90° shoulder roll, where the upper arm is nearly aligned with the pitch axis
  and the IK would otherwise spin the shoulder.
* **Smoothness and prior:** joint / root velocity and acceleration penalties; a weak pull to the
  ready pose, stronger for upper-arm twist and ankle roll, which directions do not determine.

K1 arm note: the joint named `Elbow_Pitch` sits 4.4 cm from the shoulder and twists the upper arm;
the real elbow flexion is `Elbow_Yaw` at `hand_link`, 16.6 cm from the shoulder. The human
shoulder→elbow segment therefore maps to `Arm_2`→`hand_link`, elbow→wrist to `hand_link`→hand tip.

Source notes:

* **FAPESP** (23 clips): real goalkeepers' penalty dives, 3D reconstruction captured at 120 Hz.
  The source is left-handed; y is flipped on load.
* **100STYLE** (19 clips, 60 → 30 fps): 8 s after each Frame_Cuts start. SR = sidestep run,
  SW = sidestep walk, ID = idle, TR1 = transition.
* **LAFAN1:** `walk3_subject5` frames 2070–2310 (cross-over steps).
* **GVHMR** (6 clips): no SMPL model file is needed; the rest skeleton is the SMPL neutral
  mean-shape joint template (zero betas, ~1–2 cm error, irrelevant for direction matching).
  Slow-motion replays are rescaled by the ratio of joint angular speeds to the real-time clip of
  the same save (jump replay ~2.8×; hug replay ~1.1×, uncertain). GVHMR's global height is not
  ballistic, so the frame rate cannot be fitted from gravity. `fall_hug_left_replay` frames 0–4
  are a different shot and are cut. In `jump_right_*`, "right" is the screen side: the keeper
  dives to their own left.
