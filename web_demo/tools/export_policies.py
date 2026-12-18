"""Export the three policies to ONNX for onnxruntime-web, and check each export against the
original torch module on random inputs.

goalkeeper.onnx  obs (1, 780) -> action (1, 22)
    ``Mjlab-Goalkeeper-SaveDR-K1`` save_dr model_14500 (RegionMoEActorIntercept; the backup
    ``goalkeeper_oneshot2.onnx`` is oneshot2 model_12999, same architecture). The obs is
    the 78-D frame x 10 history, term-major (see ``web_demo/public/js/goalkeeper.js``).
getup.onnx / walk.onnx  (rep_state (1,54), content (1,440), root_quat (1,4), target_quat (1,10,4))
    -> action (1, 22)
    Official SuperMimic MultiEncoderAE (actor_obs = rep_state, history 1, motion task). The
    anchor-window relative orientation (rot6d of q_root^-1 q_target, the only part of the
    actor goal that depends on the robot) is computed inside the graph, so JS only supplies
    the reference window and the raw root quaternion.

  python web_demo/tools/export_policies.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "web_demo/public/assets"
GK_CKPT = REPO / "k1_goalkeeper_mjlab/checkpoints/save_dr_14500/model_14500.pt"  # main; backup: checkpoints/oneshot2_12999/model_12999.pt
SM_CKPTS = {
  "getup": REPO / "supermimic_k1/checkpoints/bones6_official_55k/actor.pt",
  "walk": REPO / "supermimic_k1/checkpoints/lafan_walk_official_100k/actor.pt",
}


# --------------------------------------------------------------------------- goalkeeper

class GoalkeeperOnnx(nn.Module):
  """Deterministic RegionMoEActorIntercept: normalizer -> 2 ELU experts mixed by the gate."""

  def __init__(self, sd: dict):
    super().__init__()
    self.register_buffer("mean", sd["obs_normalizer._mean"].clone())
    self.register_buffer("std", sd["obs_normalizer._std"].clone())
    self.eps = 1e-2

    def mlp(prefix):
      layers, i = [], 0
      while f"{prefix}.{i}.weight" in sd:
        w = sd[f"{prefix}.{i}.weight"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(sd[f"{prefix}.{i}.bias"])
        layers.append(lin)
        if f"{prefix}.{i + 2}.weight" in sd:
          layers.append(nn.ELU())
        i += 2
      return nn.Sequential(*layers)

    self.experts = nn.ModuleList([mlp("experts.0"), mlp("experts.1")])
    self.router = mlp("router")
    self.router_scale = 0.25

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    latent = (obs - self.mean) / (self.std + self.eps)
    inter = obs[:, -3:]  # newest (y*, z*, t*)
    left = (inter[:, 0] >= 0.0).float()
    active = inter[:, 2] > 0.0
    onehot = torch.stack([left, 1.0 - left], -1)
    onehot = torch.where(active[:, None], onehot, torch.tensor([1.0, 0.0]))
    analytic = torch.log(torch.clamp(onehot, min=1.0e-6))
    logits = torch.where(active[:, None], analytic + self.router_scale * self.router(latent), analytic)
    w = torch.softmax(logits, -1)
    out = torch.stack([e(latent) for e in self.experts], 1)
    return (out * w[..., None]).sum(1)


def reference_goalkeeper(sd_full: dict):
  """The training class itself (rsl_rl MLPModel subclass), for the equivalence check."""
  from tensordict import TensorDict

  from k1_goalkeeper_mjlab.rl.moe import RegionMoEActorIntercept
  obs = TensorDict({"actor": torch.zeros(1, 780)}, batch_size=[1])
  m = RegionMoEActorIntercept(
    obs, {"actor": ["actor"]}, "actor", 22, hidden_dims=(512, 256, 128), activation="elu",
    obs_normalization=True,
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.4, "std_type": "scalar"},
  )
  m.load_state_dict(sd_full)
  m.eval()
  return m


def export_goalkeeper(ckpt: Path | None = None, out: Path | None = None) -> None:
  ck = torch.load(ckpt or GK_CKPT, map_location="cpu", weights_only=False)
  sd = ck["actor_state_dict"]
  mine = GoalkeeperOnnx(sd).eval()
  ref = reference_goalkeeper(sd)
  from tensordict import TensorDict
  g = torch.Generator().manual_seed(0)
  x = torch.randn(256, 780, generator=g) * sd["obs_normalizer._std"] + sd["obs_normalizer._mean"]
  # Make half of the rows "idle" (t* = 0) and half active with both signs of y*.
  x[:64, -3:] = 0.0
  x[64:128, -1] = -0.1
  with torch.no_grad():
    a = mine(x)
    b = ref(TensorDict({"actor": x}, batch_size=[x.shape[0]]))
  err = (a - b).abs().max().item()
  print(f"[goalkeeper] torch re-impl vs RegionMoEActorIntercept: max|diff| = {err:.3e}")
  assert err < 1e-5
  path = Path(out) if out else OUT / "goalkeeper.onnx"
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(mine, (x[:1],), str(path), input_names=["obs"], output_names=["action"],
                    opset_version=17, dynamo=False)
  check_onnx(path, {"obs": x.numpy()}, a.numpy())


# --------------------------------------------------------------------------- supermimic

def mat_from_quat(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  two_s = 2.0 / (q * q).sum(-1)
  o = torch.stack((
    1 - two_s * (y * y + z * z), two_s * (x * y - z * w), two_s * (x * z + y * w),
    two_s * (x * y + z * w), 1 - two_s * (x * x + z * z), two_s * (y * z - x * w),
    two_s * (x * z - y * w), two_s * (y * z + x * w), 1 - two_s * (x * x + y * y),
  ), -1)
  return o.reshape(q.shape[:-1] + (3, 3))


class TrackerOnnx(nn.Module):
  """MultiEncoderAE (motion encoder only) + the actor-goal assembly."""

  def __init__(self, actor):
    super().__init__()
    self.obs_norm = actor.obs_normalizer
    self.goal_norm = actor.goal_normalizers["motion"]
    self.enc = actor.encoders["motion"]
    self.dec = actor.decoder

  def forward(self, rep_state, content, root_quat, target_quat):
    n = target_quat.shape[1]
    rq = root_quat[:, None, :].expand(-1, n, -1)
    inv = rq * torch.tensor([1.0, -1.0, -1.0, -1.0])
    # quat_mul(inv(root), target)
    w1, x1, y1, z1 = inv.unbind(-1)
    w2, x2, y2, z2 = target_quat.unbind(-1)
    rel = torch.stack((
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), -1)
    rel = rel / torch.linalg.vector_norm(rel, dim=-1, keepdim=True)
    rot6d = mat_from_quat(rel)[..., :2].flatten(-2, -1).reshape(rel.shape[0], -1)
    goal = torch.cat([content, rot6d], -1)
    z = torch.tanh(self.enc(self.goal_norm(goal)))
    h = self.obs_norm(rep_state)
    return self.dec(torch.cat([z, h], -1))


def build_sm_actor():
  """The official actor class with the K1 dims (54-D rep_state, 500-D goal, 22 actions)."""
  from supermimic.models import MultiEncoderAE
  from supermimic.tasks.task_spec import TaskSpec
  specs = [TaskSpec(name="motion", goal_dim=500, extract_training_goal=None),
           TaskSpec(name="velocity", goal_dim=3, extract_training_goal=None)]
  return MultiEncoderAE(obs_dim=54, action_dim=22, task_specs=specs, slot_mix={"motion": 1.0},
                        latent_dim=32, hidden_dims=(2048, 1024, 512, 256), latent_bc_weight=0.0,
                        history_length=1)


def export_tracker(name: str, ckpt: Path) -> None:
  from supermimic.representations import _assemble_goal
  from supermimic.tasks.task_spec import build_actor_obs_td
  actor = build_sm_actor()
  actor.load_state_dict(torch.load(ckpt, map_location="cpu"))
  actor.eval()
  mine = TrackerOnnx(actor).eval()
  g = torch.Generator().manual_seed(1)
  B = 64
  rep = torch.randn(B, 54, generator=g) * actor.obs_normalizer._std + actor.obs_normalizer._mean
  content = (torch.randn(B, 440, generator=g) * actor.goal_normalizers["motion"]._std[:, :440]
             + actor.goal_normalizers["motion"]._mean[:, :440])
  rq = torch.randn(B, 4, generator=g)
  rq = rq / rq.norm(dim=-1, keepdim=True)
  tq = torch.randn(B, 10, 4, generator=g)
  tq = tq / tq.norm(dim=-1, keepdim=True)
  rp = torch.randn(B, 3, generator=g)
  tp = torch.randn(B, 10, 3, generator=g)
  with torch.no_grad():
    _, goal = _assemble_goal(content, rp, rq, tp, tq)
    ref = actor(build_actor_obs_td({"motion": goal}, rep.unsqueeze(1)))
    a = mine(rep, content, rq, tq)
  err = (a - ref).abs().max().item()
  print(f"[{name}] torch re-impl vs MultiEncoderAE: max|diff| = {err:.3e}")
  assert err < 1e-4
  path = OUT / f"{name}.onnx"
  torch.onnx.export(mine, (rep[:1], content[:1], rq[:1], tq[:1]), str(path),
                    input_names=["rep_state", "content", "root_quat", "target_quat"],
                    output_names=["action"], opset_version=17, dynamo=False)
  check_onnx(path, {"rep_state": rep.numpy(), "content": content.numpy(), "root_quat": rq.numpy(),
                    "target_quat": tq.numpy()}, a.numpy(), batch1=True)


def check_onnx(path: Path, feeds: dict, expect: np.ndarray, batch1: bool = True) -> None:
  sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  n = expect.shape[0]
  worst = 0.0
  for i in range(0, n, max(1, n // 16)):
    out = sess.run(None, {k: v[i:i + 1].astype(np.float32) for k, v in feeds.items()})[0]
    worst = max(worst, float(np.abs(out - expect[i:i + 1]).max()))
  print(f"   onnx {path.name}: {path.stat().st_size / 1e6:.1f} MB, max|onnx - torch| = {worst:.3e}")
  assert worst < 1e-4


def main() -> None:
  import argparse

  ap = argparse.ArgumentParser(description="export the web-demo / gk_robot policies to ONNX")
  ap.add_argument("--gk-ckpt", type=Path, help="goalkeeper checkpoint (default: checkpoints/save_dr_14500/model_14500.pt; backup checkpoints/oneshot2_12999/model_12999.pt)")
  ap.add_argument("--gk-out", type=Path, help="write the goalkeeper ONNX here instead of the assets dir")
  ap.add_argument("--gk-only", action="store_true", help="skip the two SuperMimic trackers")
  a = ap.parse_args()
  gk_ckpt = a.gk_ckpt or GK_CKPT
  # check every input BEFORE writing anything (a missing checkpoint must not leave half-replaced assets)
  if not gk_ckpt.exists():
    raise SystemExit(f"goalkeeper checkpoint not found: {gk_ckpt}")
  trackers = {} if a.gk_only else {k: v for k, v in SM_CKPTS.items() if v.exists()}
  for name in sorted(set(SM_CKPTS) - set(trackers) - (set(SM_CKPTS) if a.gk_only else set())):
    print(f"skipping {name}.onnx: checkpoint {SM_CKPTS[name].relative_to(REPO)} not found "
          f"(the shipped {name}.onnx is kept)")
  OUT.mkdir(parents=True, exist_ok=True)
  export_goalkeeper(gk_ckpt, a.gk_out)
  if a.gk_only:
    return
  for name, ck in trackers.items():
    export_tracker(name, ck)
  pj = OUT / "policies.json"
  info = json.loads(pj.read_text()) if pj.exists() else {}  # keep the entries of trackers that were skipped
  if a.gk_out is None:
    info["goalkeeper"] = {"ckpt": str(gk_ckpt.resolve().relative_to(REPO)) if gk_ckpt.resolve().is_relative_to(REPO) else str(gk_ckpt),
                          "task": "Mjlab-Goalkeeper-SaveDR-K1"}
  info.update({k: {"ckpt": str(v.relative_to(REPO)), "task": "SuperMimic-GenCoord-K1"} for k, v in trackers.items()})
  pj.write_text(json.dumps(info, indent=1))

if __name__ == "__main__":
  main()
