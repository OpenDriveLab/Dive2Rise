"""Export the reference-free get-up policy (Mjlab-Getup-K1-Static-NoHands, static_nohands_v3
model_10248) to ONNX for the robot program, and check ONNX against the torch MLP.

  python -m gk_robot.export_getup [--ckpt <model.pt>]

getup_static.onnx: obs (1, 72) -> action (1, 22)
  obs = [base_ang_vel 3, projected_gravity 3, joint_pos - default 22, joint_vel 22, last_action 22]
  (sensor-only, single frame, no normaliser). Action: joint target = current q + 0.15 * a,
  re-evaluated every physics sub-step in training (see getup.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CKPT = HERE.parent / "k1_goalkeeper_mjlab/checkpoints/getup_static_nohands_10248/model_10248.pt"


class Actor(torch.nn.Module):
  def __init__(self, sd):
    super().__init__()
    layers = []
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    for j, i in enumerate(idx):
      w, b = sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]
      lin = torch.nn.Linear(w.shape[1], w.shape[0])
      lin.weight.data.copy_(w)
      lin.bias.data.copy_(b)
      layers.append(lin)
      if j < len(idx) - 1:
        layers.append(torch.nn.ELU())
    self.net = torch.nn.Sequential(*layers)

  def forward(self, obs):
    return self.net(obs)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--ckpt", type=Path, default=CKPT)
  ap.add_argument("--out", type=Path, default=HERE / "assets" / "getup_static.onnx")
  a = ap.parse_args()
  sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
  actor = Actor(sd).eval()
  x = torch.randn(256, 72) * 0.5
  with torch.no_grad():
    y = actor(x)
  torch.onnx.export(actor, (x[:1],), str(a.out), input_names=["obs"], output_names=["action"],
                    dynamic_axes=None, opset_version=17, dynamo=False)
  import onnxruntime as ort
  s = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
  worst = max(float(np.abs(s.run(["action"], {"obs": x[i:i + 1].numpy()})[0] - y[i:i + 1].numpy()).max()) for i in range(len(x)))
  print(f"{a.out.name}: {a.out.stat().st_size / 1e6:.2f} MB, max|onnx - torch| = {worst:.2e} (from {a.ckpt})")


if __name__ == "__main__":
  main()
