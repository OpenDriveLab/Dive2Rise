"""Read-only: which booster SDK Python binding is loaded, what it offers, and the robot's mode.
Sends no motion command and never calls ChangeMode.

  source /opt/booster/BoosterRos2Interface/install/setup.bash
  python3 -m gk_robot.sdk_probe [--net 127.0.0.1] [--find]
"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--net", default="127.0.0.1")
ap.add_argument("--find", action="store_true", help="also list every booster_robotics_sdk_python*.so on disk")
a = ap.parse_args()

import booster_robotics_sdk_python as sdk  # noqa: E402

print("python      :", sys.executable, sys.version.split()[0])
print("loaded from :", sdk.__file__)
print("B1LocoClient:", [m for m in dir(sdk.B1LocoClient) if not m.startswith("_")])
print("RobotMode   :", {k: int(getattr(sdk.RobotMode, k)) for k in dir(sdk.RobotMode) if k.startswith("k")})
print("responses   :", [n for n in dir(sdk) if "Response" in n])
if a.find:
  out = subprocess.run("find / -name 'booster_robotics_sdk_python*.so' 2>/dev/null", shell=True,
                       capture_output=True, text=True, timeout=120).stdout
  print("on disk     :\n  " + "\n  ".join(out.split()))

sdk.ChannelFactory.Instance().Init(0, a.net)
c = sdk.B1LocoClient()
c.Init()
for fn, resp, field in (("GetMode", "GetModeResponse", "mode"), ("GetStatus", "GetStatusResponse", "current_mode")):
  f, cls = getattr(c, fn, None), getattr(sdk, resp, None)
  if f is None:
    print(f"{fn:9s}: not in this binding")
    continue
  try:
    try:
      r = f()  # SDK >= 1.7: no argument, returns the response
      print(f"{fn:9s}: {field}={getattr(r, field, '?')}"
            + (f" body_control={r.current_body_control}" if hasattr(r, "current_body_control") else ""))
    except TypeError:
      r = cls()  # older bindings: fill a response object, return rc
      rc = f(r)
      print(f"{fn:9s}: rc={rc} {field}={getattr(r, field, '?')}")
  except Exception as e:  # noqa: BLE001
    print(f"{fn:9s}: failed {e!r}")
